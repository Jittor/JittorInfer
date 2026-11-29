#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/custom_ops_950.hpp"
#include "forch/ops/dynamic_block_quant.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mxfp8_ops.hpp"
#include "forch/ops/quant_mat_mul.hpp"
#include "forch/ops/reshape.hpp"
#include "forch/ops/rms_norm.hpp"
#include "forch/ops/runtime.hpp"
#include "forch/ops/swiglu.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace forch;

static uint16_t f32_to_bf16(float v) {
  uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  uint32_t lsb = (b >> 16U) & 1U;
  return static_cast<uint16_t>((b + 0x7FFFU + lsb) >> 16U);
}

int main() {
  GEBackend backend(AscendDevice::from_env());

  // 1. Test upload_mxfp8_from_block128 + DynamicMxQuant + QuantBatchMatmulV3(MXFP8)
  //    against Block128 QuantBatchMatmulV3!
  {
    const int64_t M = 64, K = 512, N = 256;
    std::mt19937                          rng(123);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);

    std::vector<uint16_t> x_bf16(M * K);
    for (auto &v : x_bf16)
      v = f32_to_bf16(dist(rng));

    // Create a valid Block128 FP8 weight + BF16 scale
    std::vector<uint8_t>  w_fp8(N * K);
    std::vector<uint16_t> s_bf16((N / 128) * (K / 128));
    for (size_t i = 0; i < w_fp8.size(); ++i) {
      // Valid non-NaN E4M3FN bytes
      uint8_t b = static_cast<uint8_t>(rng() & 0xFFU);
      if ((b & 0x7FU) == 0x7FU)
        b ^= 1U;
      w_fp8[i] = b;
    }
    for (auto &s : s_bf16)
      s = f32_to_bf16(0.01F + 0.02F * std::fabs(dist(rng)));

    auto w_b128 = op::load_from_buffer(
      reinterpret_cast<Buffer>(w_fp8.data()), {N, K}, DType::FP8_E4M3);
    auto s_b128 = op::load_from_buffer(
      reinterpret_cast<Buffer>(s_bf16.data()), {N / 128, K / 128}, DType::BF16);

    auto [w_mx, s_mx] = backend.upload_mxfp8_from_block128(w_b128, s_b128);

    auto x_in = op::create_input({M, K}, DType::BF16).set_name("x");

    // Reference Block128
    auto qb128 = op::dynamic_block_quant(1, 128, DType::FP8_E4M3)(x_in);
    auto y_ref = op::quant_mat_mul(qb128.y, w_b128, qb128.scale,
                   s_b128 | op::cast(DType::FP32), DType::BF16, false, true,
                   op::kGroupSizeBlock128)
      | op::cast(DType::FP32);
    y_ref.set_name("y_ref");

    // MXFP8
    auto qmx = op::dynamic_mx_quant(32, DType::FP8_E4M3)(x_in);
    auto y_mx = op::quant_mat_mul(qmx.y, w_mx, qmx.mxscale, s_mx, DType::BF16,
                  false, true, op::kGroupSizeMxFp8)
      | op::cast(DType::FP32);
    y_mx.set_name("y_mx");

    auto g =
      backend.build(Graph(TensorList{y_ref, y_mx}).set_name("test_mxfp8_gemm"));
    g.compile();
    g.load();
    auto outs = g.run({op::load_from_buffer(
      reinterpret_cast<Buffer>(x_bf16.data()), {M, K}, DType::BF16)
        .set_name("x")});
    const auto *ref = reinterpret_cast<const float *>(
      dynamic_cast<const op::Runtime *>(outs.get("y_ref").get_op())->get_data());
    const auto *mx = reinterpret_cast<const float *>(
      dynamic_cast<const op::Runtime *>(outs.get("y_mx").get_op())->get_data());
    double dot = 0, n1 = 0, n2 = 0, max_err = 0;
    for (int64_t i = 0; i < M * N; ++i) {
      dot += double(ref[i]) * double(mx[i]);
      n1 += double(ref[i]) * double(ref[i]);
      n2 += double(mx[i]) * double(mx[i]);
      max_err = std::max(max_err, std::fabs(double(ref[i]) - double(mx[i])));
    }
    double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
    std::cout << "[Test 1: MXFP8 GEMM] cos_sim=" << cos_sim
              << " max_err=" << max_err << std::endl;
    if (cos_sim < 0.995) {
      std::cerr << "FAILED MXFP8 GEMM accuracy!\n";
      return 1;
    }
  }

  // 2. Test AddRmsNormDynamicMxQuant + SwigluMxQuant vs reference
  {
    const int64_t M = 32, H = 512;
    std::mt19937                          rng(456);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<uint16_t> x1(M * H), x2(M * H), g_w(H), x_swi(M * 2 * H);
    for (auto &v : x1)
      v = f32_to_bf16(dist(rng));
    for (auto &v : x2)
      v = f32_to_bf16(dist(rng));
    for (auto &v : g_w)
      v = f32_to_bf16(0.5F + std::fabs(dist(rng)));
    for (auto &v : x_swi)
      v = f32_to_bf16(dist(rng));

    // Identity-like MXFP8 weight to verify quant outputs numerically via GEMM
    std::vector<uint8_t>  w_fp8(H * H, 0);
    std::vector<uint16_t> s_bf16((H / 128) * (H / 128), f32_to_bf16(1.0F));
    for (int64_t i = 0; i < H; ++i)
      w_fp8[i * H + i] = 0x38; // 1.0 in E4M3FN
    auto [w_mx, s_mx] = backend.upload_mxfp8_from_block128(
      op::load_from_buffer(
        reinterpret_cast<Buffer>(w_fp8.data()), {H, H}, DType::FP8_E4M3),
      op::load_from_buffer(
        reinterpret_cast<Buffer>(s_bf16.data()), {H / 128, H / 128}, DType::BF16));

    auto in_x1  = op::create_input({M, H}, DType::BF16).set_name("x1");
    auto in_x2  = op::create_input({M, H}, DType::BF16).set_name("x2");
    auto in_g   = op::create_input({H}, DType::BF16).set_name("g");
    auto in_swi = op::create_input({M, 2 * H}, DType::BF16).set_name("x_swi");

    auto anq = op::add_rms_norm_dynamic_mx_quant(1e-6F)(in_x1, in_x2, in_g);
    auto anq_ref = op::rms_norm(1e-6F)(op::add(in_x1, in_x2), in_g)
      | op::cast(DType::FP32);
    auto anq_out = op::quant_mat_mul(anq.y, w_mx, anq.mxscale, s_mx,
                     DType::BF16, false, true, op::kGroupSizeMxFp8)
      | op::cast(DType::FP32);
    auto res_ref = op::add(in_x1, in_x2) | op::cast(DType::FP32);
    auto res_out = anq.res_out | op::cast(DType::FP32);

    auto swq = op::swiglu_mx_quant(/*activate_left=*/true)(in_swi);
    auto swq_ref = (in_swi | op::swiglu(-1)) | op::cast(DType::FP32);
    auto swq_out = op::quant_mat_mul(swq.y, w_mx, swq.mxscale, s_mx,
                     DType::BF16, false, true, op::kGroupSizeMxFp8)
      | op::cast(DType::FP32);

    // 2d: RmsNormGatedMxQuant950 ([M, 4, 128] -> [M, 512]) with fresh inputs
    auto in_rx1  = op::create_input({M, H}, DType::BF16).set_name("rx1");
    auto in_rx2  = op::create_input({M, H}, DType::BF16).set_name("rx2");
    auto in_g128 = op::create_input({128}, DType::BF16).set_name("g128");
    auto x1_3d   = in_rx1 | op::reshape({M, H / 128, 128});
    auto x2_3d   = in_rx2 | op::reshape({M, H / 128, 128});
    auto rng_ref_bf =
      op::mul(op::rms_norm(1e-6F)(x1_3d, in_g128), op::silu(x2_3d))
      | op::reshape({M, H});
    auto rng_ref = rng_ref_bf | op::cast(DType::FP32);
    auto rng_q   = op::rms_norm_gated_mx_quant950(1e-6F)(x1_3d, x2_3d, in_g128);
    auto rng_out = op::quant_mat_mul(rng_q.y, w_mx, rng_q.mxscale, s_mx,
                     DType::BF16, false, true, op::kGroupSizeMxFp8)
      | op::cast(DType::FP32);

    anq_ref.set_name("anq_ref");
    anq_out.set_name("anq_out");
    res_ref.set_name("res_ref");
    res_out.set_name("res_out");
    swq_ref.set_name("swq_ref");
    swq_out.set_name("swq_out");
    rng_ref.set_name("rng_ref");
    rng_out.set_name("rng_out");
    auto rng_y_out = rng_q.y;
    auto rng_s_out = rng_q.mxscale;
    rng_y_out.set_name("rng_y");
    rng_s_out.set_name("rng_s");

    auto g = backend.build(
      Graph(TensorList{anq_ref, anq_out, res_ref, res_out, swq_ref, swq_out,
              rng_ref, rng_out, rng_y_out, rng_s_out})
        .set_name("test_mxfp8_fused"));
    g.compile();
    g.load();
    auto outs = g.run({
      op::load_from_buffer(reinterpret_cast<Buffer>(x1.data()), {M, H}, DType::BF16).set_name("x1"),
      op::load_from_buffer(reinterpret_cast<Buffer>(x2.data()), {M, H}, DType::BF16).set_name("x2"),
      op::load_from_buffer(reinterpret_cast<Buffer>(g_w.data()), {H}, DType::BF16).set_name("g"),
      op::load_from_buffer(reinterpret_cast<Buffer>(x_swi.data()), {M, 2 * H}, DType::BF16).set_name("x_swi"),
      op::load_from_buffer(reinterpret_cast<Buffer>(x1.data()), {M, H}, DType::BF16).set_name("rx1"),
      op::load_from_buffer(reinterpret_cast<Buffer>(x2.data()), {M, H}, DType::BF16).set_name("rx2"),
      op::load_from_buffer(reinterpret_cast<Buffer>(g_w.data()), {128}, DType::BF16).set_name("g128"),
    });
    auto check_cos = [&](const char *tag, const char *ra, const char *rb) {
      const auto *a = reinterpret_cast<const float *>(
        dynamic_cast<const op::Runtime *>(outs.get(ra).get_op())->get_data());
      const auto *b = reinterpret_cast<const float *>(
        dynamic_cast<const op::Runtime *>(outs.get(rb).get_op())->get_data());
      double dot = 0, n1 = 0, n2 = 0, me = 0;
      int    nans = 0;
      for (int64_t i = 0; i < M * H; ++i) {
        if (!std::isfinite(b[i]))
          ++nans;
        dot += double(a[i]) * double(b[i]);
        n1 += double(a[i]) * double(a[i]);
        n2 += double(b[i]) * double(b[i]);
        me = std::max(me, std::fabs(double(a[i]) - double(b[i])));
      }
      double cs = dot / (std::sqrt(n1 * n2) + 1e-12);
      std::cout << "[" << tag << "] cos_sim=" << cs << " max_err=" << me
                << " nans=" << nans << " a0..3=(" << a[0] << "," << a[1] << ","
                << a[2] << "," << a[3] << ") b0..3=(" << b[0] << "," << b[1]
                << "," << b[2] << "," << b[3] << ")" << std::endl;
      return cs;
    };
    double c1 = check_cos("Test 2a: AddRmsNormDynamicMxQuant", "anq_ref", "anq_out");
    double c2 = check_cos("Test 2b: AddRmsNormDynamicMxQuant res_out", "res_ref", "res_out");
    double c3 = check_cos("Test 2c: SwigluMxQuant(activate_left=true)", "swq_ref", "swq_out");
    double c4 = check_cos("Test 2d: RmsNormGatedMxQuant950", "rng_ref", "rng_out");
    int y_nan = 0, s_nan = 0;
    {
      const auto *ys = reinterpret_cast<const uint8_t *>(
        dynamic_cast<const op::Runtime *>(outs.get("rng_y").get_op())->get_data());
      const auto *ss = reinterpret_cast<const uint8_t *>(
        dynamic_cast<const op::Runtime *>(outs.get("rng_s").get_op())->get_data());
      for (int64_t i = 0; i < M * H; ++i)
        if ((ys[i] & 0x7FU) == 0x7FU)
          ++y_nan;
      for (int64_t i = 0; i < M * (H / 32); ++i)
        if (ss[i] == 0xFFU)
          ++s_nan;
    }
    if (!(c1 >= 0.99) || !(c2 >= 0.9999) || !(c3 >= 0.99) || !(c4 >= 0.99)
        || y_nan != 0 || s_nan != 0) {
      std::cerr << "FAILED fused MXFP8 test (y_nan=" << y_nan
                << " s_nan=" << s_nan << ")!\n";
      return 1;
    }
  }

  std::cout << "ALL MXFP8 TESTS PASSED!" << std::endl;
  return 0;
}
