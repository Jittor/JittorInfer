#include "forch/backend/forch-ge.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mat_mul.hpp"
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
  try {
    using namespace forch;
    const int workers = argc > 1 ? std::stoi(argv[1]) : 8;
    if (workers < 1 || workers > 32)
      throw std::runtime_error("workers must be in [1,32]");
    auto               device = AscendDevice::from_env();
    GEBackend          backend(device);
    std::vector<float> identity(64 * 64, 0);
    for (int i = 0; i < 64; ++i)
      identity[i * 64 + i] = 1;
    // All graph builders visit the same immutable weight Tensor concurrently.
    const auto weight = op::load_from_vector(std::move(identity), {64, 64});
    std::promise<void> start_signal;
    auto               start = start_signal.get_future().share();
    std::vector<std::future<GEBackend::GEGraph>> pending;
    auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < workers; ++i) {
      pending.push_back(std::async(std::launch::async, [&, i] {
        start.get();
        auto x     = op::create_input({i + 1, 64}, DType::FP32).set_name("x");
        auto y     = op::mat_mul()(x, weight).set_name("y");
        auto graph = backend.build(
          Graph({y}).set_name("parallel_" + std::to_string(i)), {});
        graph.compile();
        return graph;
      }));
    }
    start_signal.set_value();
    std::vector<GEBackend::GEGraph> graphs;
    for (auto &result : pending)
      graphs.push_back(result.get());
    std::printf("build_compile workers=%d seconds=%.3f\n", workers,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
        .count());
    size_t input_capacity = 0, output_capacity = 0;
    for (auto &graph : graphs) {
      auto sizes      = graph.memory_requirements();
      input_capacity  = std::max(input_capacity, sizes.input_bytes);
      output_capacity = std::max(output_capacity, sizes.output_bytes);
    }
    auto input_buffer =
      std::make_shared<Device::Buffer>(device.allocate(input_capacity));
    auto output_buffer =
      std::make_shared<Device::Buffer>(device.allocate(output_capacity));
    for (auto &graph : graphs)
      graph.load(input_buffer, output_buffer);
    for (int round = 0; round < 2; ++round) {
      for (int i = workers - 1; i >= 0; --i) {
        const float value = float(i + round + 1);
        auto        input = op::load_from_vector(
          std::vector<float>((i + 1) * 64, value), {i + 1, 64})
                       .set_name("x");
        auto output = graphs[i].run({input}).get("y") | to_host(backend);
        for (int j = 0; j < (i + 1) * 64; ++j)
          if (static_cast<const float *>(output.get_data())[j] != value)
            throw std::runtime_error("parallel graph output mismatch");
      }
    }
    std::puts("parallel_build: PASS");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
