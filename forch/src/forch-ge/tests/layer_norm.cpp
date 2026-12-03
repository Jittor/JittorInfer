#include "forch/ops/layer_norm.hpp"
#include "forch/backend/forch-ge.hpp"
#include "forch/exception.hpp"
#include "forch/forch.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"

#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace forch;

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

static size_t numel(const Shape &shape) {
  size_t n = 1;
  for (auto d : shape) {
    n *= static_cast<size_t>(d);
  }
  return n;
}

// forch::exception embeds a stack trace after the first line; keep the
// message only.
static std::string first_line_of(const std::exception &e) {
  const std::string msg = e.what();
  return msg.substr(0, msg.find('\n'));
}

static std::vector<float> layernorm_reference(const std::vector<float> &input,
  int64_t rows, int64_t cols, const std::vector<float> &gamma,
  const std::vector<float> &beta, float eps) {
  std::vector<float> out(input.size());
  for (int64_t r = 0; r < rows; ++r) {
    float mean = 0.0F;
    for (int64_t c = 0; c < cols; ++c) {
      mean += input[static_cast<size_t>(r) * cols + c];
    }
    mean /= static_cast<float>(cols);

    float var = 0.0F;
    for (int64_t c = 0; c < cols; ++c) {
      const float diff = input[static_cast<size_t>(r) * cols + c] - mean;
      var += diff * diff;
    }
    var /= static_cast<float>(cols);

    const float stddev = std::sqrt(var + eps);
    for (int64_t c = 0; c < cols; ++c) {
      const size_t idx = static_cast<size_t>(r) * cols + c;
      out[idx]         = (input[idx] - mean) / stddev * gamma[c] + beta[c];
    }
  }
  return out;
}

int test_layernorm_correctness(const Device &device, Backend &backend) {
  const int64_t   rows  = 4;
  const int64_t   cols  = 32;
  const Shape     shape = {rows, cols};
  constexpr float eps   = 1e-5F;

  std::mt19937                          gen(42);
  std::uniform_real_distribution<float> x_dist(-2.0F, 2.0F);
  std::uniform_real_distribution<float> gamma_dist(0.5F, 1.5F);
  std::uniform_real_distribution<float> beta_dist(-0.5F, 0.5F);

  std::vector<float> x_data(numel(shape));
  std::vector<float> gamma_data(cols);
  std::vector<float> beta_data(cols);
  for (auto &v : x_data) {
    v = x_dist(gen);
  }
  for (auto &v : gamma_data) {
    v = gamma_dist(gen);
  }
  for (auto &v : beta_data) {
    v = beta_dist(gen);
  }

  auto input_name = "layernorm_input";
  auto input      = op::create_input(shape, DType::FP32).set_name(input_name);
  auto gamma      = op::load_from_vector(std::vector<float>(gamma_data), {cols})
                 .set_name("layernorm_gamma");
  auto beta = op::load_from_vector(std::vector<float>(beta_data), {cols})
                .set_name("layernorm_beta");
  auto        out      = op::layer_norm(cols, eps)(input, gamma, beta);
  std::string out_name = "layernorm_output";
  out.set_name(out_name);

  if (out.shape() != shape) {
    std::cerr << "layernorm: output shape mismatch" << std::endl;
    return 1;
  }

  forch::Graph graph_ir({out});
  graph_ir.set_name("test_layernorm");
  auto graph = backend.build(graph_ir);
  try {
    graph.compile();
    graph.load(std::make_shared<forch::Device::Buffer>(
                 device.allocate(graph.memory_requirements().input_bytes)),
      std::make_shared<forch::Device::Buffer>(
        device.allocate(graph.memory_requirements().output_bytes)));
  } catch (const std::exception &e) {
    std::cerr << "layernorm: compile/load failed: " << e.what() << std::endl;
    return 2;
  }

  auto expected =
    layernorm_reference(x_data, rows, cols, gamma_data, beta_data, eps);
  auto in_tensor = op::load_from_vector(std::vector<float>(x_data), shape)
                     .set_name(input_name);
  auto outputs = graph.run({in_tensor});
  if (outputs.empty()) {
    return 3;
  }

  auto out_tensor = outputs.get(out_name) | to_host(backend);
  if (out_tensor.shape() != shape) {
    std::cerr << "layernorm: runtime shape mismatch" << std::endl;
    return 4;
  }

  const float *out_ptr = reinterpret_cast<const float *>(out_tensor.get_data());
  constexpr float tol  = 1e-3F;
  if (!almost_equal(out_ptr, expected.data(), expected.size(), tol)) {
    std::cerr << "layernorm: values differ" << std::endl;
    for (size_t i = 0; i < expected.size(); ++i) {
      if (!std::isfinite(out_ptr[i])
        || std::fabs(out_ptr[i] - expected[i]) > tol) {
        std::cerr << "first mismatch at " << i << ": out=" << out_ptr[i]
                  << ", expected=" << expected[i] << std::endl;
        break;
      }
    }
    return 5;
  }

  std::cout << "layernorm_4x32: values match CPU reference (tol " << tol << ")"
            << std::endl;

  return 0;
}

// Expect op::layer_norm(...) to throw forch::exception at op construction.
template <class Fn>
static int expect_throw(Fn &&fn, const char *case_name) {
  try {
    fn();
  } catch (const forch::exception &e) {
    std::cout << case_name << ": threw as expected: " << first_line_of(e)
              << std::endl;
    return 0;
  }
  std::cerr << case_name << ": expected forch::exception but none was thrown"
            << std::endl;
  return 1;
}

int test_layernorm_validation() {
  auto x       = op::create_input({4, 32}, DType::FP32);
  auto gamma32 = op::load_from_vector(std::vector<float>(32, 1.0F), {32});
  auto beta32  = op::load_from_vector(std::vector<float>(32, 0.0F), {32});

  int r = 0;

  // gamma shape mismatch ({16} vs normalized_shape=32)
  {
    auto gamma_bad = op::load_from_vector(std::vector<float>(16, 1.0F), {16});
    r |= expect_throw([&] { op::layer_norm(32)(x, gamma_bad, beta32); },
      "layernorm_gamma_shape_mismatch");
  }

  // last dim of x (16) != normalized_shape (32)
  {
    auto x_bad = op::create_input({4, 16}, DType::FP32);
    r |= expect_throw([&] { op::layer_norm(32)(x_bad, gamma32, beta32); },
      "layernorm_x_last_dim_mismatch");
  }

  // normalized_shape <= 0
  {
    auto x16     = op::create_input({4, 16}, DType::FP32);
    auto gamma16 = op::load_from_vector(std::vector<float>(16, 1.0F), {16});
    auto beta16  = op::load_from_vector(std::vector<float>(16, 0.0F), {16});
    r |= expect_throw([&] { op::layer_norm(0)(x16, gamma16, beta16); },
      "layernorm_nonpositive_normalized_shape");
  }

  return r;
}

int main() {
  auto      device = AscendDevice::from_env();
  GEBackend backend_impl(device);
  Backend   backend = backend_impl;

  int r = test_layernorm_correctness(device, backend);
  if (r != 0) {
    return r;
  }

  r = test_layernorm_validation();
  if (r != 0) {
    return r + 10;
  }

  std::cout << "LayerNorm tests passed." << std::endl;
  return 0;
}
