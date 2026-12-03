#include "../utils/graph-io.hpp"
// Manual NPU oracle: interleaved T/H/W frequencies, including the partial
// rotary width used by Qwen3.5, must match independent scalar arithmetic.
#include "../models/qwen3.5/model-qwen3.5.hpp"
#include <array>
#include <iostream>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: test_qwen35_mrope MODEL_DIR\n";
    return 2;
  }
  auto config = finer::models::qwen35::Qwen35Config::from_huggingface(argv[1]);
  config.multimodal = true;
  finer::models::qwen35::Qwen35RotaryEmbedding rope(config);
  auto              device = forch::AscendDevice::from_env();
  forch::GEBackend  backend(device);
  constexpr int64_t rows = 4;
  auto [cos, sin]        = rope.multimodal_forward(rows);
  auto graph             = backend.build(
    forch::Graph({(cos | forch::op::cast(forch::DType::FP32)).set_name("cos"),
                  (sin | forch::op::cast(forch::DType::FP32)).set_name("sin")}),
    {.precision_mode =
                    forch::GEBackend::GEBuildOptions::PrecisionMode::Origin});
  graph.compile();
  finer::utils::load_graphs(
    device, std::array<forch::Backend::Graph *, 1>{&graph});
  std::vector<std::vector<int64_t>> positions{
    {0, 17, 23, 83}, {0, 17, 29, 91}, {0, 17, 37, 101}};
  forch::TensorList inputs;
  for (int axis = 0; axis < 3; ++axis)
    inputs.push_back(
      forch::op::load_from_vector(std::vector<int64_t>(positions[axis]), {rows})
        .set_name("mrope_" + std::to_string(axis)));
  auto outputs = graph.run(inputs);
  for (const auto &name : {"cos", "sin"}) {
    auto tensor  = outputs.get(name) | forch::to_host(backend);
    auto runtime = dynamic_cast<const forch::op::Runtime *>(tensor.get_op());
    if (!runtime)
      throw std::runtime_error("missing MRoPE output");
    auto data = reinterpret_cast<const float *>(runtime->get_data());
    for (int64_t row = 0; row < rows; ++row)
      for (int64_t dim = 0; dim < config.rotary_dim; ++dim) {
        auto column = dim % (config.rotary_dim / 2);
        int  axis   = 0;
        for (int a = 1; a < 3; ++a)
          for (int64_t i = 0; i < config.mrope_section[a]; ++i)
            if (column == a + 3 * i)
              axis = a;
        double angle = positions[axis][row]
          / std::pow(config.rope_theta, double(2 * column) / config.rotary_dim);
        double expected =
          std::string(name) == "cos" ? std::cos(angle) : std::sin(angle);
        if (std::abs(data[row * config.rotary_dim + dim] - expected) > 0.004)
          throw std::runtime_error("MRoPE frequency mismatch");
      }
  }
  std::cout << "Qwen3.5 MRoPE scalar oracle passed\n";
}
