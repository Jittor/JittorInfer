#include "forch/ops/gelu.hpp"
#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"

#include <cmath>
#include <iostream>
#include <numbers>
#include <random>
#include <string>
#include <vector>

using namespace forch;

static size_t numel(const Shape &shape) {
  size_t n = 1;
  for (auto d : shape) {
    n *= static_cast<size_t>(d);
  }
  return n;
}

static float gelu_erf(float x) {
  return 0.5F * x * (1.0F + std::erf(x / std::sqrt(2.0F)));
}

static float gelu_tanh(float x) {
  const float x3 = x * x * x;
  const float tanh_arg =
    std::sqrt(2.0F / std::numbers::pi_v<float>) * (x + 0.044715F * x3);
  return 0.5F * x * (1.0F + std::tanh(tanh_arg));
}

static bool almost_equal(
  const float *a, const float *b, size_t n, float tol = 1e-5F) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])
      || std::fabs(a[i] - b[i]) > tol) {
      return false;
    }
  }
  return true;
}

// Run one gelu mode on device and compare against the corresponding CPU
// reference formula.
static int run_gelu_case(const Device &device, Backend &backend,
  op::Gelu::Approximate approximate, const char *case_name) {
  const Shape                           shape = {8, 16};
  std::vector<float>                    data(numel(shape));
  std::mt19937                          gen(42);
  std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
  for (auto &v : data) {
    v = dist(gen);
  }

  auto        input_name = std::string(case_name) + "_input";
  auto        input = op::create_input(shape, DType::FP32).set_name(input_name);
  auto        out   = op::gelu(approximate)(input);
  std::string out_name = std::string(case_name) + "_output";
  out.set_name(out_name);

  if (out.shape() != shape) {
    std::cerr << case_name << ": output shape mismatch" << std::endl;
    return 1;
  }

  forch::Graph graph_ir({out});
  graph_ir.set_name(case_name);
  auto graph = backend.build(graph_ir);
  try {
    graph.compile();
    graph.load(std::make_shared<forch::Device::Buffer>(
                 device.allocate(graph.memory_requirements().input_bytes)),
      std::make_shared<forch::Device::Buffer>(
        device.allocate(graph.memory_requirements().output_bytes)));
  } catch (const std::exception &e) {
    std::cerr << case_name << ": compile/load failed: " << e.what()
              << std::endl;
    return 2;
  }

  std::vector<float> expected(data.size());
  const bool         is_tanh = approximate == op::Gelu::Approximate::Tanh;
  for (size_t i = 0; i < data.size(); ++i) {
    expected[i] = is_tanh ? gelu_tanh(data[i]) : gelu_erf(data[i]);
  }

  auto in_tensor =
    op::load_from_vector(std::vector<float>(data), shape).set_name(input_name);
  auto outputs = graph.run({in_tensor});
  if (outputs.empty()) {
    return 3;
  }

  auto out_tensor = outputs.get(out_name) | to_host(backend);
  if (out_tensor.shape() != shape) {
    std::cerr << case_name << ": runtime shape mismatch" << std::endl;
    return 4;
  }

  const float *out_ptr = reinterpret_cast<const float *>(out_tensor.get_data());
  constexpr float tol  = 1e-3F;
  if (!almost_equal(out_ptr, expected.data(), expected.size(), tol)) {
    std::cerr << case_name << ": values differ from "
              << (is_tanh ? "tanh" : "erf") << " reference" << std::endl;
    for (size_t i = 0; i < data.size(); ++i) {
      if (!std::isfinite(out_ptr[i])
        || std::fabs(out_ptr[i] - expected[i]) > tol) {
        std::cerr << "first mismatch at " << i << ": out=" << out_ptr[i]
                  << ", expected=" << expected[i] << std::endl;
        break;
      }
    }
    return 5;
  }

  std::cout << case_name << ": values match " << (is_tanh ? "tanh" : "erf")
            << " reference (tol " << tol << ")" << std::endl;
  return 0;
}

int main() {
  auto      device = AscendDevice::from_env();
  GEBackend backend_impl(device);
  Backend   backend = backend_impl;

  int r =
    run_gelu_case(device, backend, op::Gelu::Approximate::None, "gelu_none");
  if (r != 0) {
    return r;
  }

  r = run_gelu_case(device, backend, op::Gelu::Approximate::Tanh, "gelu_tanh");
  if (r != 0) {
    return r + 10;
  }

  std::cout << "Gelu tests passed." << std::endl;
  return 0;
}
