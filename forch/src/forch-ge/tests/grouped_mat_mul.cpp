// GroupedMatmul probe — one operator, both weight forms x both transpose
// flags. M=8, K=4, E=4 groups, N=3. x [8, 4] rows pre-sorted into
// per-expert segments; group_list = cumulative end offsets
// (group_list_type=0, last == M). y [8, 3] = per-segment x @ W[g], in the
// same row order as x (what MoeFinalizeRouting consumes).
//   stacked: weights = one [E, N, K] tensor (transpose_weight=true, HF
//            layout [E, inter, D]) or [E, K, N] (false)
//   list:    weights = E separate [N, K] / [K, N] tensors (native HF
//            per-expert layout)
#include "forch/ops/grouped_mat_mul.hpp"
#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/dynamic_block_quant.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mxfp8_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace forch;

static bool floats_equal(const float *a, const float *b, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (std::fabs(a[i] - b[i]) > 1e-4F)
      return false;
  return true;
}

/// Reference (per op docs, split_item=2, group_list_type=0): y = concat
/// over groups g of (x[group g rows] @ W[g]). group_list holds CUMULATIVE
/// end offsets (cumsum): group g covers rows [gl[g-1], gl[g]) (g=0:
/// [0, gl[0])). experts[e] is [N, K] when transpose_weight=true (y = x @
/// W^T) or [K, N] when false (y = x @ W). y rows keep x's order.
static std::vector<float> reference(const std::vector<float> &x,
  const std::vector<std::vector<float>> &experts, int64_t k, int64_t n,
  const std::vector<int64_t> &group_list, bool transpose_weight) {
  int64_t            total = group_list.back();
  std::vector<float> y(static_cast<size_t>(total) * n, 0.0F);
  for (size_t g = 0; g < group_list.size(); ++g) {
    const std::vector<float> &w     = experts[g];
    int64_t                   start = g == 0 ? 0 : group_list[g - 1];
    for (int64_t i = start; i < group_list[g]; ++i) {
      for (int64_t j = 0; j < n; ++j) {
        float acc = 0.0F;
        for (int64_t kk = 0; kk < k; ++kk) {
          // transpose_weight=true: W[j, kk] at w[j*k + kk];
          // false: W[kk, j] at w[kk*n + j]
          acc +=
            x[i * k + kk] * (transpose_weight ? w[j * k + kk] : w[kk * n + j]);
        }
        y[i * n + j] = acc;
      }
    }
  }
  return y;
}

static int run_case(Backend &backend, const char *case_name, bool stacked,
  bool transpose_weight, const Shape &w_shape) {
  constexpr int64_t M = 8, K = 4, E = 4, N = 3;

  // x [8, 4], group_list [4] INT64 cumsum with an EMPTY group (model: 64
  // experts, ~6 routed -> most groups have M=0): boundary [2, 2, 5, 8] ->
  // group1 = [2,2) has 0 tokens.
  auto       in_x = op::create_input({M, K}, DType::FP32).set_name("x");
  TensorList in_ws;
  if (stacked) {
    in_ws.push_back(op::create_input({E, w_shape[0], w_shape[1]}, DType::FP32)
                      .set_name("weight"));
  } else {
    for (int64_t e = 0; e < E; ++e) {
      in_ws.push_back(op::create_input(w_shape, DType::FP32)
                        .set_name("weight_" + std::to_string(e)));
    }
  }
  auto in_gl = op::create_input({E}, DType::INT64).set_name("group_list");

  auto out = stacked
    ? op::grouped_mat_mul(transpose_weight)(in_x, in_ws[0], in_gl)
    : op::grouped_mat_mul(transpose_weight)(in_x, in_ws, in_gl);
  out.set_name("y");
  if (out.shape() != Shape{M, N}) {
    std::cerr << case_name << ": shape mismatch: expected [" << M << "," << N
              << "], got ";
    for (auto d : out.shape())
      std::cerr << d << ",";
    std::cerr << std::endl;
    return 1;
  }

  Graph graph_ir({out});
  graph_ir.set_name(case_name);
  auto graph = backend.build(graph_ir);
  try {
    graph.compile();
    graph.load();
    std::cout << case_name << " compiled" << std::endl;
  } catch (const std::exception &err) {
    std::cerr << case_name << " compile/load failed: " << err.what()
              << std::endl;
    return 2;
  }

  // x rows 0..7: row i = [i+1, (i+1)*2, (i+1)*3, (i+1)*4]
  std::vector<float> x(static_cast<size_t>(M) * K);
  for (int64_t i = 0; i < M; ++i)
    for (int64_t j = 0; j < K; ++j)
      x[i * K + j] = static_cast<float>((i + 1) * (j + 1));
  // Four distinct [N=3, K=4] experts so group indexing and the empty group
  // are verifiable:
  //   W0 = [[1,2,3,4],[5,6,7,8],[9,10,11,12]]
  //   W1 = [[1,0,0,1],[0,1,0,1],[0,0,1,1]]
  //   W2 = [[1,1,1,1],[1,1,1,1],[1,1,1,1]]
  //   W3 = [[2,0,0,0],[0,2,0,0],[0,0,2,0]]
  std::vector<std::vector<float>> experts = {
    {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
    {1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
    {2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0}};
  // transpose_weight=false stores [K, N] (row-major transposes of the above)
  if (!transpose_weight) {
    for (auto &w : experts) {
      std::vector<float> t(w.size());
      for (int64_t i = 0; i < N; ++i)
        for (int64_t j = 0; j < K; ++j)
          t[j * N + i] = w[i * K + j];
      w = std::move(t);
    }
  }
  // cumsum boundaries: group0=[0,2) W0, group1=[2,2) EMPTY, group2=[2,5)
  // W2, group3=[5,8) W3
  std::vector<int64_t> gl = {2, 2, 5, 8};
  auto expected           = reference(x, experts, K, N, gl, transpose_weight);

  TensorList run_inputs{
    op::load_from_vector(std::move(x), {M, K}).set_name("x")};
  if (stacked) {
    std::vector<float> w_all;
    w_all.reserve(static_cast<size_t>(E) * N * K);
    for (const auto &w : experts)
      w_all.insert(w_all.end(), w.begin(), w.end());
    run_inputs.push_back(
      op::load_from_vector(std::move(w_all), {E, w_shape[0], w_shape[1]})
        .set_name("weight"));
  } else {
    for (int64_t e = 0; e < E; ++e) {
      run_inputs.push_back(op::load_from_vector(std::move(experts[e]), w_shape)
                             .set_name("weight_" + std::to_string(e)));
    }
  }
  run_inputs.push_back(
    op::load_from_vector(std::move(gl), {E}).set_name("group_list"));
  auto outputs = graph.run(run_inputs);

  const float *py =
    reinterpret_cast<const float *>(outputs.get("y").get_data());
  std::cout << case_name << " y:" << std::endl;
  for (int64_t i = 0; i < M; ++i) {
    std::cout << "  [";
    for (int64_t j = 0; j < N; ++j)
      std::cout << py[i * N + j] << " ";
    std::cout << "]" << std::endl;
  }

  if (!floats_equal(py, expected.data(), expected.size())) {
    std::cerr << case_name << ": values differ; expected:" << std::endl;
    for (int64_t i = 0; i < M; ++i) {
      std::cerr << "  [";
      for (int64_t j = 0; j < N; ++j)
        std::cerr << expected[i * N + j] << " ";
      std::cerr << "]" << std::endl;
    }
    return 3;
  }
  return 0;
}

int main() {
  GEBackend backend_impl(AscendDevice::from_env());
  Backend   backend = backend_impl;

  // stacked × HF layout [E, N, K] (transpose_weight=true)
  int rc = run_case(backend, "grouped_mat_mul_stacked_t", true, true, {3, 4});
  if (rc != 0) {
    return rc;
  }
  // stacked × kernel-native layout [E, K, N]
  rc = run_case(backend, "grouped_mat_mul_stacked_nt", true, false, {4, 3});
  if (rc != 0) {
    return rc;
  }
  // list × per-expert [N, K] (transpose_weight=true)
  rc = run_case(backend, "grouped_mat_mul_list_t", false, true, {3, 4});
  if (rc != 0) {
    return rc;
  }
  // list × per-expert [K, N]
  rc = run_case(backend, "grouped_mat_mul_list_nt", false, false, {4, 3});
  if (rc != 0) {
    return rc;
  }

  // Test QuantGroupedMatMul: Block128 FP8 and MXFP8 on Qwen4 MoE shapes
  {
    const int64_t E = 256, N = 1024, K = 2048, M = 16;
    std::mt19937                          rng(42);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    auto f32_to_bf16 = [](float v) {
      uint32_t u = 0;
      std::memcpy(&u, &v, 4);
      return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) {
      uint32_t u = static_cast<uint32_t>(b) << 16;
      float    v = 0;
      std::memcpy(&v, &u, 4);
      return v;
    };
    // Build FP8 E4M3 LUT
    float fp8_lut[256];
    for (int i = 0; i < 256; ++i) {
      int s = (i >> 7) & 1, e = (i >> 3) & 0xF, m = i & 7;
      float v = (e == 15 && m == 7) ? 0.0F
        : (e == 0 ? std::ldexp(static_cast<float>(m), -9)
                  : std::ldexp(1.0F + m * 0.125F, e - 7));
      fp8_lut[i] = s ? -v : v;
    }

    std::vector<uint8_t> w_fp8(static_cast<size_t>(E * N * K), 0);
    std::vector<float>   s_f32(static_cast<size_t>(E * (N / 128) * (K / 128)), 0.02F);
    for (int64_t e = 0; e < E; ++e) {
      for (int64_t nb = 0; nb < N / 128; ++nb) {
        for (int64_t kb = 0; kb < K / 128; ++kb) {
          s_f32[(e * (N / 128) + nb) * (K / 128) + kb] =
            0.01F + 0.03F * float(nb) + 0.004F * float(kb) + 0.002F * float(e % 5);
        }
      }
    }
    for (size_t i = 0; i < w_fp8.size(); ++i) {
      // Deterministic valid non-NaN FP8 bytes in [-1.5, 1.5]
      int code = static_cast<int>((i * 131 + 17) % 112);
      w_fp8[i] = static_cast<uint8_t>((i & 1) ? (0x80 | code) : code);
    }
    std::vector<float> x_f32(static_cast<size_t>(M * K));
    for (auto &v : x_f32)
      v = dist(rng);
    // Activate 8 experts with 2 rows each
    std::vector<int64_t> gl(E, 0);
    int64_t              acc = 0;
    for (int64_t e = 0; e < E; ++e) {
      if (e % 32 == 5)
        acc += 2;
      gl[e] = acc;
    }

    // CPU reference
    std::vector<float> ref(static_cast<size_t>(M * N), 0.0F);
    int64_t            row0 = 0;
    for (int64_t e = 0; e < E; ++e) {
      int64_t row1 = gl[e];
      for (int64_t m = row0; m < row1; ++m) {
        for (int64_t n = 0; n < N; ++n) {
          float sum = 0.0F;
          for (int64_t k = 0; k < K; ++k) {
            float sc = s_f32[(e * (N / 128) + n / 128) * (K / 128) + k / 128];
            float wv = fp8_lut[w_fp8[(e * N + n) * K + k]] * sc;
            sum += x_f32[m * K + k] * wv;
          }
          ref[m * N + n] = sum;
        }
      }
      row0 = row1;
    }

    auto test_quant_gmm = [&](const char *tag, bool use_mx) -> int {
      auto in_x  = op::create_input({M, K}, DType::FP32).set_name("x");
      auto in_gl = op::create_input({E}, DType::INT64).set_name("gl");
      auto x_bf  = in_x | op::cast(DType::BF16);
      Tensor y_bf = [&]() {
        if (!use_mx) {
          auto w_ref = backend_impl.upload_device_const(
            w_fp8.data(), w_fp8.size(), {E, N, K}, DType::FP8_E4M3);
          auto s_ref = backend_impl.upload_device_const(
            s_f32.data(), s_f32.size() * sizeof(float), {E, N / 128, K / 128},
            DType::FP32);
          auto qx = op::dynamic_block_quant(1, 128)(x_bf);
          return op::quant_grouped_mat_mul(
            qx.y, w_ref, qx.scale, s_ref, in_gl, DType::BF16, true);
        }
        auto [w_mx, s_mx] = backend_impl.upload_mxfp8_3d_from_block128(
          w_fp8.data(), s_f32.data(), E, N, K);
        auto qx = op::dynamic_mx_quant(32, DType::FP8_E4M3)(x_bf);
        return op::quant_grouped_mat_mul(
          qx.y, w_mx, qx.mxscale, s_mx, in_gl, DType::BF16, true);
      }();
      auto y_f32 = (y_bf | op::cast(DType::FP32)).set_name("y");
      auto g     = backend_impl.build(Graph({y_f32}).set_name(tag),
            {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
      g.compile();
      g.load();
      auto feed = TensorList{
        op::load_from_vector(std::vector<float>(x_f32), {M, K}).set_name("x"),
        op::load_from_vector(std::vector<int64_t>(gl), {E}).set_name("gl"),
      };
      auto out = g.run(feed);
      for (int i = 0; i < 5; ++i)
        out = g.run(feed);
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i)
        out = g.run(feed);
      auto t1 = std::chrono::steady_clock::now();
      double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 20.0;
      const float *py = reinterpret_cast<const float *>(out.get("y").get_data());
      float max_abs = 0.0F, max_ref = 0.0F;
      for (size_t i = 0; i < ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(py[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
      }
      std::cout << "[" << tag << "] M=" << M << " E=" << E << " N=" << N
                << " K=" << K << " max_abs=" << max_abs
                << " rel=" << (max_abs / std::max(max_ref, 1e-6F))
                << " avg=" << us << " us" << std::endl;
      if (max_abs / std::max(max_ref, 1e-6F) > 0.08F) {
        std::cerr << tag << " FAILED accuracy check!" << std::endl;
        return 10;
      }
      return 0;
    };

    rc = test_quant_gmm("quant_gmm_block128_fp8", false);
    if (rc != 0)
      return rc;
    rc = test_quant_gmm("quant_gmm_mxfp8", true);
    if (rc != 0)
      return rc;
  }

  std::cout << "GroupedMatmul tests passed." << std::endl;
  return 0;
}
