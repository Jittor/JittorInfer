#include "forch/ops/conv2d.hpp"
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

static size_t numel(const Shape &shape) {
  size_t n = 1;
  for (auto d : shape) {
    n *= static_cast<size_t>(d);
  }
  return n;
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

// forch::exception embeds a stack trace after the first line; keep the
// message only.
static std::string first_line_of(const std::exception &e) {
  const std::string msg = e.what();
  return msg.substr(0, msg.find('\n'));
}

// Naive NCHW conv2d reference with symmetric padding.
static std::vector<float> conv2d_reference(const std::vector<float> &x,
  const Shape &x_shape, const std::vector<float> &w,
  const std::vector<float> &b, int64_t out_channels, int64_t kernel_size,
  int64_t stride, int64_t padding) {
  const bool    has_batch = x_shape.size() == 4;
  const int64_t N         = has_batch ? x_shape[0] : 1;
  const int64_t C         = has_batch ? x_shape[1] : x_shape[0];
  const int64_t H         = has_batch ? x_shape[2] : x_shape[1];
  const int64_t W         = has_batch ? x_shape[3] : x_shape[2];
  const int64_t H_out     = (H + 2 * padding - kernel_size) / stride + 1;
  const int64_t W_out     = (W + 2 * padding - kernel_size) / stride + 1;

  const auto at = [&](int64_t n, int64_t c, int64_t h, int64_t w) {
    return x[(((n * C) + c) * H + h) * W + w];
  };
  const auto wat = [&](int64_t oc, int64_t ic, int64_t kh, int64_t kw) {
    return w[(((oc * C) + ic) * kernel_size + kh) * kernel_size + kw];
  };

  std::vector<float> out(numel(has_batch ? Shape{N, out_channels, H_out, W_out}
                                         : Shape{out_channels, H_out, W_out}));
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t oc = 0; oc < out_channels; ++oc) {
      for (int64_t oh = 0; oh < H_out; ++oh) {
        for (int64_t ow = 0; ow < W_out; ++ow) {
          float sum = b[oc];
          for (int64_t ic = 0; ic < C; ++ic) {
            for (int64_t kh = 0; kh < kernel_size; ++kh) {
              for (int64_t kw = 0; kw < kernel_size; ++kw) {
                const int64_t h = oh * stride - padding + kh;
                const int64_t w = ow * stride - padding + kw;
                if (h >= 0 && h < H && w >= 0 && w < W) {
                  sum += at(n, ic, h, w) * wat(oc, ic, kh, kw);
                }
              }
            }
          }
          const size_t idx = has_batch
            ? (((n * out_channels) + oc) * H_out + oh) * W_out + ow
            : ((oc * H_out) + oh) * W_out + ow;
          out[idx]         = sum;
        }
      }
    }
  }
  return out;
}

// Functional test: run conv2d on device (4D NCHW input) and compare with
// the CPU reference.
static int run_conv2d_case(
  const Device &device, Backend &backend, const char *case_name) {
  constexpr int64_t in_channels    = 3;
  constexpr int64_t out_channels   = 4;
  constexpr int64_t kernel_size    = 3;
  constexpr int64_t stride         = 1;
  constexpr int64_t padding        = 1;
  const Shape       input_shape    = {2, 3, 8, 8};
  const Shape       expected_shape = {2, out_channels, 8, 8};

  std::mt19937                          gen(42);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

  std::vector<float> x_data(numel(input_shape));
  std::vector<float> w_data(
    numel({out_channels, in_channels, kernel_size, kernel_size}));
  std::vector<float> b_data(out_channels);
  for (auto &v : x_data) {
    v = dist(gen);
  }
  for (auto &v : w_data) {
    v = dist(gen);
  }
  for (auto &v : b_data) {
    v = dist(gen);
  }

  auto input_name = std::string(case_name) + "_input";
  auto input  = op::create_input(input_shape, DType::FP32).set_name(input_name);
  auto weight = op::load_from_vector(std::vector<float>(w_data),
    {out_channels, in_channels, kernel_size, kernel_size})
                  .set_name("conv2d_weight");
  auto bias = op::load_from_vector(std::vector<float>(b_data), {out_channels})
                .set_name("conv2d_bias");
  auto out = op::conv2d(in_channels, out_channels, kernel_size, stride, padding,
    true)(weight, input, bias);
  std::string out_name = std::string(case_name) + "_output";
  out.set_name(out_name);

  if (out.shape() != expected_shape) {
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
    std::cerr << case_name << ": compile/load failed: " << first_line_of(e)
              << std::endl;
    return 2;
  }

  auto expected  = conv2d_reference(x_data, input_shape, w_data, b_data,
     out_channels, kernel_size, stride, padding);
  auto in_tensor = op::load_from_vector(std::vector<float>(x_data), input_shape)
                     .set_name(input_name);
  auto outputs = graph.run({in_tensor});
  if (outputs.empty()) {
    return 3;
  }

  auto out_tensor = outputs.get(out_name) | to_host(backend);
  if (out_tensor.shape() != expected_shape) {
    std::cerr << case_name << ": runtime shape mismatch" << std::endl;
    return 4;
  }

  const float *out_ptr = reinterpret_cast<const float *>(out_tensor.get_data());
  constexpr float tol  = 1e-2F;
  if (!almost_equal(out_ptr, expected.data(), expected.size(), tol)) {
    std::cerr << case_name << ": values differ" << std::endl;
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

  std::cout << case_name << ": values match CPU reference (tol " << tol << ")"
            << std::endl;
  return 0;
}

// Shape inference tests (frontend only; GE only accepts 4D inputs).
static int expect_shape(
  const Shape &input_shape, const Shape &expected, const char *case_name) {
  constexpr int64_t in_channels  = 3;
  constexpr int64_t out_channels = 4;
  constexpr int64_t kernel_size  = 3;
  constexpr int64_t stride       = 1;
  constexpr int64_t padding      = 1;

  auto weight = op::load_from_vector(
    std::vector<float>(
      numel({out_channels, in_channels, kernel_size, kernel_size}), 1.0F),
    {out_channels, in_channels, kernel_size, kernel_size});
  auto input = op::create_input(input_shape, DType::FP32);
  auto bias =
    op::load_from_vector(std::vector<float>(out_channels), {out_channels});
  auto out = op::conv2d(in_channels, out_channels, kernel_size, stride, padding,
    true)(weight, input, bias);

  if (out.shape() != expected) {
    std::cerr << case_name << ": shape mismatch, expected ";
    for (auto d : expected) {
      std::cerr << d << " ";
    }
    std::cerr << "got ";
    for (auto d : out.shape()) {
      std::cerr << d << " ";
    }
    std::cerr << std::endl;
    return 1;
  }
  std::cout << case_name << ": shape ok" << std::endl;
  return 0;
}

// Expect op::conv2d(...) to throw forch::exception at op construction.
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

static int test_conv2d_shapes() {
  // 3D input (C,H,W) -> (out_channels, H_out, W_out)
  int r = expect_shape({3, 8, 8}, {4, 8, 8}, "conv2d_3d_shape");
  if (r != 0) {
    return r;
  }

  // 4D input (N,C,H,W) -> (N, out_channels, H_out, W_out)
  // Regression for the dropped batch-dim bug.
  r = expect_shape({2, 3, 8, 8}, {2, 4, 8, 8}, "conv2d_4d_shape");
  if (r != 0) {
    return r + 10;
  }

  return 0;
}

static int test_conv2d_validation() {
  auto weight =
    op::load_from_vector(std::vector<float>(4 * 3 * 3 * 3, 1.0F), {4, 3, 3, 3});
  auto bias = op::load_from_vector(std::vector<float>(4, 0.0F), {4});
  int  r    = 0;

  // 5D input -> rank validation
  r |= expect_throw(
    [&] {
      auto input = op::create_input({2, 2, 3, 8, 8}, DType::FP32);
      op::conv2d(3, 4, 3, 1, 1, true)(weight, input, bias);
    },
    "conv2d_rank_validation");

  // weight shape mismatch
  r |= expect_throw(
    [&] {
      auto bad_weight = op::load_from_vector(
        std::vector<float>(4 * 3 * 5 * 5, 1.0F), {4, 3, 5, 5});
      auto input = op::create_input({2, 3, 8, 8}, DType::FP32);
      op::conv2d(3, 4, 3, 1, 1, true)(bad_weight, input, bias);
    },
    "conv2d_weight_shape_validation");

  // stride <= 0
  r |= expect_throw(
    [&] {
      auto input = op::create_input({2, 3, 8, 8}, DType::FP32);
      op::conv2d(3, 4, 3, 0, 1, true)(weight, input, bias);
    },
    "conv2d_stride_validation");

  return r;
}

int main() {
  auto      device = AscendDevice::from_env();
  GEBackend backend_impl(device);
  Backend   backend = backend_impl;

  // Functional test on device.
  int r = run_conv2d_case(device, backend, "conv2d_4d_functional");
  if (r != 0) {
    return r;
  }

  r = test_conv2d_shapes();
  if (r != 0) {
    return r + 10;
  }

  r = test_conv2d_validation();
  if (r != 0) {
    return r + 20;
  }

  std::cout << "Conv2d tests passed." << std::endl;
  return 0;
}
