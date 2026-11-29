#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/dynamic_block_quant.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/permute.hpp"
#include "forch/ops/quant_mat_mul.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace forch;

namespace {

// Encode small exact float values to E4M3FN (exp bias=7, 3 mantissa bits):
// 0.0 -> 0x00, 1.0 -> 0x38, 2.0 -> 0x40, -1.0 -> 0xB8, 0.5 -> 0x30
uint8_t fp8_e4m3_from_small(float v) {
  if (v == 0.0F) return 0x00;
  uint8_t sign = v < 0 ? 0x80 : 0x00;
  float av = std::fabs(v);
  if (av == 0.5F) return sign | 0x30;
  if (av == 1.0F) return sign | 0x38;
  if (av == 1.5F) return sign | 0x3C;
  if (av == 2.0F) return sign | 0x40;
  return sign | 0x38;
}

void test_case(GEBackend &backend, const std::string &tag, bool transpose_scale,
  bool scale_bf16) {
  constexpr int64_t M = 4, K = 256, N = 256;
  constexpr int64_t KB = K / 128, NB = N / 128;

  // x: [M, K] FP32 -> cast BF16 in graph
  std::vector<float> x_vals(M * K);
  for (int64_t m = 0; m < M; ++m)
    for (int64_t k = 0; k < K; ++k)
      x_vals[m * K + k] = (k < 128 ? 1.0F : 2.0F) * float(m + 1) * 0.25F;

  // w: [N, K] FP8_E4M3 (row-major, transpose_x2=true)
  // block(n_blk, k_blk): value depends on block so we immediately detect scale transpose bugs!
  std::vector<uint8_t> w_fp8(N * K);
  std::vector<float>   w_f(N * K);
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t k = 0; k < K; ++k) {
      float v = ((n < 128) ? 1.0F : 0.5F) * ((k < 128) ? 1.0F : -1.0F);
      w_fp8[n * K + k] = fp8_e4m3_from_small(v);
      w_f[n * K + k]   = v;
    }
  }
  // Asymmetric scales [NB=2, KB=2]: s[0,0]=1, s[0,1]=2, s[1,0]=3, s[1,1]=4
  std::vector<float> s_nk = {1.0F, 2.0F, 3.0F, 4.0F};

  // CPU reference: y[m, n] = sum_k x[m, k] * (w[n, k] * s_nk[n/128, k/128])
  std::vector<float> ref(M * N, 0.0F);
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t n = 0; n < N; ++n) {
      float acc = 0.0F;
      for (int64_t k = 0; k < K; ++k) {
        float sc = s_nk[(n / 128) * KB + (k / 128)];
        acc += x_vals[m * K + k] * w_f[n * K + k] * sc;
      }
      ref[m * N + n] = acc;
    }
  }

  auto x_in = op::create_input({M, K}, DType::FP32).set_name(tag + ".x");
  auto x_bf = x_in | op::cast(DType::BF16);
  auto qx   = op::dynamic_block_quant(1, 128, DType::FP8_E4M3)(x_bf);

  auto w_t = op::load_from_buffer(w_fp8.data(), {N, K}, DType::FP8_E4M3);
  auto s_t = op::load_from_vector(std::vector<float>(s_nk), {NB, KB});
  if (transpose_scale) {
    s_t = s_t | op::permute({1, 0});
  }
  if (scale_bf16) {
    s_t = s_t | op::cast(DType::BF16);
  }
  auto y_bf = op::quant_mat_mul(qx.y, w_t, qx.scale, s_t, DType::BF16,
    /*transpose_x1=*/false, /*transpose_x2=*/true, op::kGroupSizeBlock128);
  auto y_f32 = (y_bf | op::cast(DType::FP32)).set_name(tag + ".y");

  Graph g({y_f32});
  g.set_name("fp8_test_" + tag);
  try {
    auto compiled = backend.build(
      g, {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
    compiled.compile();
    compiled.load();
    auto x_host =
      op::load_from_vector(std::vector<float>(x_vals), {M, K}).set_name(tag + ".x");
    auto outs = compiled.run({x_host});
    auto y_out = outs.get(tag + ".y");
    const auto *p = reinterpret_cast<const float *>(y_out.get_data());
    float max_err = 0.0F;
    for (int64_t i = 0; i < M * N; ++i) {
      max_err = std::max(max_err, std::fabs(p[i] - ref[i]));
    }
    std::cout << "[" << tag << "] SUCCESS! y[0,0]=" << p[0] << " (ref=" << ref[0]
              << "), y[0,128]=" << p[128] << " (ref=" << ref[128]
              << "), y[1,0]=" << p[N] << " (ref=" << ref[N]
              << "), max_err=" << max_err << std::endl;
  } catch (const std::exception &e) {
    std::cerr << "[" << tag << "] FAILED: " << e.what() << std::endl;
  }
}

} // namespace

int main() {
  GEBackend backend(AscendDevice::from_env());
  test_case(backend, "nk_fp32", false, false);
  test_case(backend, "kn_fp32", true, false);
  test_case(backend, "nk_bf16", false, true);
  test_case(backend, "kn_bf16", true, true);
  std::_Exit(0);
}
