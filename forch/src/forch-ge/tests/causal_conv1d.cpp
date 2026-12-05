#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/causal_conv1d.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/recurrent_gated_delta_rule.hpp"
#include "forch/ops/reshape.hpp"
#include "forch/ops/slice.hpp"
#include "forch/ops/swiglu.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace forch;

namespace {

float silu(float x) {
  return x / (1.0F + std::exp(-x));
}

void cpu_causal_conv1d(int64_t B, int64_t D, int64_t W, int64_t state_len,
  const std::vector<float> &x, const std::vector<float> &w,
  std::vector<float> &state, const std::vector<int32_t> &qsl,
  const std::vector<int32_t> &cidx, int32_t null_id, std::vector<float> &y) {
  const int64_t hist_off = state_len - (W - 1);
  for (int64_t b = 0; b < B; ++b) {
    int32_t slot = cidx[b];
    if (slot == null_id) continue;
    int32_t s0 = qsl[b], s1 = qsl[b + 1];
    int32_t len = s1 - s0;
    if (len <= 0) continue;
    // Build [W-1 + len, D] sequence
    std::vector<float> seq((W - 1 + len) * D, 0.0F);
    for (int64_t k = 0; k < W - 1; ++k) {
      for (int64_t d = 0; d < D; ++d) {
        seq[k * D + d] = state[(slot * state_len + hist_off + k) * D + d];
      }
    }
    for (int32_t t = 0; t < len; ++t) {
      for (int64_t d = 0; d < D; ++d) {
        seq[(W - 1 + t) * D + d] = x[(s0 + t) * D + d];
      }
    }
    for (int32_t t = 0; t < len; ++t) {
      for (int64_t d = 0; d < D; ++d) {
        float acc = 0.0F;
        for (int64_t k = 0; k < W; ++k) {
          acc += seq[(t + k) * D + d] * w[k * D + d];
        }
        y[(s0 + t) * D + d] = silu(acc);
      }
    }
    // Update state with last W-1 rows
    for (int64_t k = 0; k < W - 1; ++k) {
      for (int64_t d = 0; d < D; ++d) {
        state[(slot * state_len + hist_off + k) * D + d] =
          seq[(len + k) * D + d];
      }
    }
  }
}

} // namespace

int main() {
  GEBackend backend(AscendDevice::from_env());
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);

  // 1) Test SwiGlu
  {
    constexpr int64_t T = 32, I = 1024;
    std::vector<float> x(T * 2 * I);
    for (auto &v : x) v = dist(rng);
    auto x_in = op::create_input({T, 2 * I}, DType::FP32).set_name("x");
    auto y    = (op::swiglu(-1)(x_in | op::cast(DType::BF16)) | op::cast(DType::FP32)).set_name("y");
    auto g = backend.build(Graph({y}).set_name("test_swiglu"),
      {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
    g.compile();
    g.load();
    auto outs = g.run({op::load_from_vector(std::vector<float>(x), {T, 2 * I}).set_name("x")});
    const auto *got = reinterpret_cast<const float *>(outs.get("y").get_data());
    float max_err = 0.0F;
    for (int64_t t = 0; t < T; ++t)
      for (int64_t i = 0; i < I; ++i) {
        float ref = silu(x[t * 2 * I + i]) * x[t * 2 * I + I + i];
        max_err = std::max(max_err, std::fabs(got[t * I + i] - ref));
      }
    std::cout << "[SwiGlu] max_err=" << max_err << "\n";
    if (max_err > 0.02F) std::_Exit(1);
  }

  // 2) Test CausalConv1d prefill (varlen) + decode (batch) sharing ONE persistent HBM state buffer (in-place!)
  {
    constexpr int64_t B = 4, T = 256, D = 10240, W = 4, SL = 3;
    std::vector<float> w_f(W * D), x_pf(T * D), x_dec(B * D);
    for (auto &v : w_f) v = dist(rng);
    for (auto &v : x_pf) v = dist(rng);
    for (auto &v : x_dec) v = dist(rng);

    std::vector<float> ref_state(B * SL * D, 0.0F);
    // Seed slot 1 with non-zero state to verify null_block_id=-1 preserves it!
    for (int64_t i = 0; i < SL * D; ++i) ref_state[1 * SL * D + i] = 0.25F;

    // Persistent HBM pool tensor (BF16 [B, SL, D])
    std::vector<uint16_t> init_bf16(B * SL * D, 0);
    // 0.25f in BF16 is 0x3e80
    for (int64_t i = 0; i < SL * D; ++i) init_bf16[1 * SL * D + i] = 0x3e80;
    auto pool_host = op::load_from_buffer(
      reinterpret_cast<Buffer>(init_bf16.data()), {B, SL, D}, DType::BF16).set_name("conv_pool");
    auto pool_dev = pool_host | to_device(backend);

    auto w_const = op::load_from_vector(std::vector<float>(w_f), {W, D}) | op::cast(DType::BF16);

    // Graph A: Varlen Prefill [T, D]
    auto pf_x    = op::create_input({T, D}, DType::FP32).set_name("x");
    auto pf_st   = op::create_input({B, SL, D}, DType::BF16).set_name("conv_pool");
    auto pf_qsl  = op::create_input({B + 1}, DType::INT32).set_name("qsl");
    auto pf_cidx = op::create_input({B}, DType::INT32).set_name("cidx");
    auto pf_init = op::create_input({B}, DType::INT32).set_name("init");
    auto pf_out  = op::causal_conv1d("silu", -1)(
      pf_x | op::cast(DType::BF16), w_const, pf_st, pf_qsl, pf_cidx, pf_init);
    auto pf_y    = (pf_out.y | op::cast(DType::FP32)).set_name("y");
    // 1-element tracker slice to keep in-place conv_states live without copying full pool!
    auto pf_tr   = (pf_out.conv_states
      | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}})
      | op::cast(DType::FP32)).set_name("tr");
    auto g_pf = backend.build(Graph({pf_y, pf_tr}).set_name("test_cc1d_pf"),
      {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
    g_pf.compile();
    g_pf.load();

    // Graph B: Decode [B, 1, D]
    auto dec_x    = op::create_input({B, 1, D}, DType::FP32).set_name("x");
    auto dec_st   = op::create_input({B, SL, D}, DType::BF16).set_name("conv_pool");
    auto dec_cidx = op::create_input({B}, DType::INT32).set_name("cidx");
    auto dec_out  = op::causal_conv1d("silu", -1)(
      dec_x | op::cast(DType::BF16), w_const, dec_st, std::nullopt, dec_cidx, std::nullopt);
    auto dec_y    = (dec_out.y | op::cast(DType::FP32)).set_name("y");
    auto dec_st_f = (dec_out.conv_states | op::cast(DType::FP32)).set_name("st");
    auto g_dec = backend.build(Graph({dec_y, dec_st_f}).set_name("test_cc1d_dec"),
      {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
    g_dec.compile();
    g_dec.load();

    // Run Prefill: lens=[130, 0, 1, 65] -> qsl=[0, 130, 130, 131, 196], cidx=[0, -1, 2, 3], init=[1, 1, 1, 1]
    std::vector<int32_t> qsl  = {0, 130, 130, 131, 196};
    std::vector<int32_t> cidx = {0, -1, 2, 3};
    std::vector<int32_t> init = {1, 1, 1, 1};
    std::vector<float> ref_y_pf(T * D, 0.0F);
    cpu_causal_conv1d(B, D, W, SL, x_pf, w_f, ref_state, qsl, cidx, -1, ref_y_pf);

    auto pf_res = g_pf.run({
      op::load_from_vector(std::vector<float>(x_pf), {T, D}).set_name("x"),
      pool_dev,
      op::load_from_vector(std::vector<int32_t>(qsl), {B + 1}).set_name("qsl"),
      op::load_from_vector(std::vector<int32_t>(cidx), {B}).set_name("cidx"),
      op::load_from_vector(std::vector<int32_t>(init), {B}).set_name("init"),
    });
    const auto *got_pf = reinterpret_cast<const float *>(pf_res.get("y").get_data());
    float pf_err = 0.0F;
    for (int64_t i = 0; i < 196 * D; ++i)
      pf_err = std::max(pf_err, std::fabs(got_pf[i] - ref_y_pf[i]));
    std::cout << "[CausalConv1d Prefill] max_err=" << pf_err << "\n";

    // Now run Decode immediately on the SAME pool_dev (verifies in-place update persisted from Prefill!)
    std::vector<int32_t> dec_qsl    = {0, 1, 2, 3, 4};
    std::vector<int32_t> dec_cidx_v = {0, -1, 2, 3};
    std::vector<float> ref_y_dec(B * D, 0.0F);
    cpu_causal_conv1d(B, D, W, SL, x_dec, w_f, ref_state, dec_qsl, dec_cidx_v, -1, ref_y_dec);

    auto dec_res = g_dec.run({
      op::load_from_vector(std::vector<float>(x_dec), {B, 1, D}).set_name("x"),
      pool_dev,
      op::load_from_vector(std::vector<int32_t>(dec_cidx_v), {B}).set_name("cidx"),
    });
    const auto *got_dec = reinterpret_cast<const float *>(dec_res.get("y").get_data());
    const auto *got_st  = reinterpret_cast<const float *>(dec_res.get("st").get_data());
    float dec_err = 0.0F, st_err[B] = {0, 0, 0, 0};
    for (int64_t b = 0; b < B; ++b) {
      if (dec_cidx_v[b] != -1) {
        for (int64_t d = 0; d < D; ++d)
          dec_err = std::max(dec_err, std::fabs(got_dec[b * D + d] - ref_y_dec[b * D + d]));
      }
      for (int64_t i = 0; i < SL * D; ++i)
        st_err[b] = std::max(st_err[b], std::fabs(got_st[b * SL * D + i] - ref_state[b * SL * D + i]));
    }
    std::cout << "[CausalConv1d Decode+InPlace] dec_err=" << dec_err
              << " state_err=[" << st_err[0] << ", " << st_err[1]
              << ", " << st_err[2] << ", " << st_err[3] << "]\n";
    if (pf_err > 0.02F || dec_err > 0.02F || st_err[0] > 0.02F || st_err[1] > 0.001F
      || st_err[2] > 0.02F || st_err[3] > 0.02F) {
      std::cerr << "[CausalConv1d] FAILED!\n";
      std::_Exit(1);
    }
  }

  // 3) Test RecurrentGatedDeltaRule in-place HBM state mutation WITHOUT ScatterUpdate!
  {
    constexpr int64_t B = 2, Nk = 2, Nv = 4, Dk = 32, Dv = 32;
    std::vector<uint16_t> zeros(B * Nv * Dv * Dk, 0);
    auto st_dev = op::load_from_buffer(
      reinterpret_cast<Buffer>(zeros.data()), {B, Nv * Dv * Dk}, DType::BF16)
      .set_name("rgdr_pool") | to_device(backend);

    auto q = op::load_from_vector(std::vector<float>(B * Nk * Dk, 0.1F), {B, Nk, Dk}) | op::cast(DType::BF16);
    auto k = op::load_from_vector(std::vector<float>(B * Nk * Dk, 0.1F), {B, Nk, Dk}) | op::cast(DType::BF16);
    auto v = op::load_from_vector(std::vector<float>(B * Nv * Dv, 0.5F), {B, Nv, Dv}) | op::cast(DType::BF16);
    auto beta = op::load_from_vector(std::vector<float>(B * Nv, 0.5F), {B, Nv}) | op::cast(DType::BF16);
    auto g = op::load_from_vector(std::vector<float>(B * Nv, -0.1F), {B, Nv});
    auto lens = op::load_from_vector(std::vector<int32_t>{1, 1}, {B});
    auto idx  = op::load_from_vector(std::vector<int32_t>{0, 1}, {B});

    auto st_in = op::create_input({B, Nv * Dv * Dk}, DType::BF16).set_name("rgdr_pool");
    auto st4   = st_in | op::reshape({B, Nv, Dv, Dk});
    auto pair  = op::recurrent_gated_delta_rule(0.17677F, true)(q, k, v, beta, st4, lens, idx, g);
    auto out_f = (pair.out | op::cast(DType::FP32)).set_name("out");
    auto tr    = (pair.ref_state | op::reshape({B, Nv * Dv * Dk})
      | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}})
      | op::cast(DType::FP32)).set_name("tr");

    auto gr = backend.build(Graph({out_f, tr}).set_name("test_rgdr_inplace"),
      {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
    gr.compile();
    gr.load();

    auto r1 = gr.run({st_dev});
    auto r2 = gr.run({st_dev});
    float o1 = reinterpret_cast<const float *>(r1.get("out").get_data())[0];
    float o2 = reinterpret_cast<const float *>(r2.get("out").get_data())[0];
    std::cout << "[RGDR InPlace] step1_out=" << o1 << " step2_out=" << o2 << "\n";
    // If state persisted in-place on HBM, step2_out MUST differ from step1_out!
    if (std::fabs(o2 - o1) < 1e-3F) {
      std::cerr << "[RGDR InPlace] FAILED: state did NOT persist in-place!\n";
      std::_Exit(1);
    }
  }

  std::cout << "ALL NEW OPS & IN-PLACE TESTS PASSED!\n";
  std::_Exit(0);
}
