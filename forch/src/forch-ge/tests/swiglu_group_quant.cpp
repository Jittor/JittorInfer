#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/dynamic_block_quant.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/recurrent_gated_delta_rule.hpp"
#include "forch/ops/split.hpp"
#include "forch/ops/swiglu.hpp"
#include "forch/ops/swiglu_group_quant.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace forch;

int main() {
  GEBackend backend(AscendDevice::from_env());

  // 1. Test SplitD + SplitV
  {
    constexpr int64_t M = 32, K = 16384;
    std::vector<float> host(M * K);
    for (int64_t i = 0; i < M * K; ++i) host[i] = static_cast<float>((i % 97) - 48) * 0.1F;
    auto x  = op::create_input({M, K}, DType::FP32).set_name("x") | op::cast(DType::BF16);
    auto sv = op::split_v(x, {10240, 6144}, -1);
    auto sd = op::split_d(sv[1], 2, -1);
    auto o0 = (sv[0] | op::cast(DType::FP32)).set_name("o0");
    auto o1 = (sd[0] | op::cast(DType::FP32)).set_name("o1");
    auto o2 = (sd[1] | op::cast(DType::FP32)).set_name("o2");
    auto g  = backend.build(Graph({o0, o1, o2}).set_name("test_split"));
    g.compile();
    g.load();
    auto res = g.run({op::load_from_vector(std::vector<float>(host), {M, K}).set_name("x")});
    const auto *p0 = reinterpret_cast<const float *>(res.get("o0").get_data());
    const auto *p1 = reinterpret_cast<const float *>(res.get("o1").get_data());
    const auto *p2 = reinterpret_cast<const float *>(res.get("o2").get_data());
    float err = 0.0F;
    for (int64_t r = 0; r < M; ++r) {
      for (int64_t c = 0; c < 10240; ++c)
        err = std::max(err, std::fabs(p0[r * 10240 + c] - host[r * K + c]));
      for (int64_t c = 0; c < 3072; ++c) {
        err = std::max(err, std::fabs(p1[r * 3072 + c] - host[r * K + 10240 + c]));
        err = std::max(err, std::fabs(p2[r * 3072 + c] - host[r * K + 10240 + 3072 + c]));
      }
    }
    std::cout << "[SplitV/SplitD] max_err=" << err << "\n";
    if (err > 0.05F) std::_Exit(1);
  }

  // 2. Test RGDR with front-packed active slots + trailing 0 lengths (compact decode!)
  {
    constexpr int64_t B_pool = 8, D = 4, Nk = 16, Nv = 48, Hd = 128;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.2F, 0.2F);
    std::vector<float> q(D * Nk * Hd), k(D * Nk * Hd), v(D * Nv * Hd);
    std::vector<float> beta(D * Nv, 0.25F), g(D * Nv, -0.1F);
    std::vector<float> st(B_pool * Nv * Hd * Hd);
    for (auto &x : q) x = dist(rng);
    for (auto &x : k) x = dist(rng);
    for (auto &x : v) x = dist(rng);
    for (auto &x : st) x = dist(rng);

    auto q_in  = op::create_input({D, Nk, Hd}, DType::FP32).set_name("q") | op::cast(DType::BF16);
    auto k_in  = op::create_input({D, Nk, Hd}, DType::FP32).set_name("k") | op::cast(DType::BF16);
    auto v_in  = op::create_input({D, Nv, Hd}, DType::FP32).set_name("v") | op::cast(DType::BF16);
    auto b_in  = op::create_input({D, Nv}, DType::FP32).set_name("b") | op::cast(DType::BF16);
    auto g_in  = op::create_input({D, Nv}, DType::FP32).set_name("g");
    auto l_in  = op::create_input({D}, DType::INT32).set_name("l");
    auto i_in  = op::create_input({D}, DType::INT32).set_name("idx");
    auto s_in  = op::create_input({B_pool, Nv, Hd, Hd}, DType::BF16).set_name("state");

    // Test WITHOUT exposing ref_state as output -> verify in-place HBM mutation!
    auto pair = op::recurrent_gated_delta_rule(scale, true)(
      q_in, k_in, v_in, b_in, s_in, l_in, i_in, g_in);
    auto out = (pair.out | op::cast(DType::FP32)).set_name("out");
    auto gr  = backend.build(Graph({out}).set_name("test_rgdr_compact"));
    gr.compile();
    gr.load();

    // Persistent device pool (convert float->bf16 on host so load_from_buffer works)
    std::vector<uint16_t> st_bf16(st.size());
    for (size_t j = 0; j < st.size(); ++j) {
      uint32_t bits = 0;
      std::memcpy(&bits, &st[j], 4);
      st_bf16[j] = static_cast<uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
    }
    auto pool_dev =
      op::load_from_buffer(reinterpret_cast<Buffer>(st_bf16.data()),
        {B_pool, Nv, Hd, Hd}, DType::BF16)
      | to_device(backend);
    pool_dev.set_name("state");

    // Active slots: slot 5 and slot 2 (2 active, 2 pad)
    std::vector<int32_t> lens = {1, 1, 0, 0};
    std::vector<int32_t> idx  = {5, 2, 0, 0};
    gr.run({
      op::load_from_vector(std::vector<float>(q), {D, Nk, Hd}).set_name("q"),
      op::load_from_vector(std::vector<float>(k), {D, Nk, Hd}).set_name("k"),
      op::load_from_vector(std::vector<float>(v), {D, Nv, Hd}).set_name("v"),
      op::load_from_vector(std::vector<float>(beta), {D, Nv}).set_name("b"),
      op::load_from_vector(std::vector<float>(g), {D, Nv}).set_name("g"),
      op::load_from_vector(std::vector<int32_t>(lens), {D}).set_name("l"),
      op::load_from_vector(std::vector<int32_t>(idx), {D}).set_name("idx"),
      pool_dev,
    });
    // Read back pool_dev via a read graph
    auto rd_g = backend.build(Graph({(op::create_input({B_pool, Nv, Hd, Hd}, DType::BF16).set_name("state") | op::cast(DType::FP32)).set_name("s_out")}).set_name("read_st"));
    rd_g.compile();
    rd_g.load();
    auto rd_res = rd_g.run({pool_dev});
    const auto *after = reinterpret_cast<const float *>(rd_res.get("s_out").get_data());
    const int64_t slot_n = Nv * Hd * Hd;
    std::cout << "[RGDR Compact + No-Tracker In-Place] per-slot max_diff:\n";
    for (int64_t b = 0; b < B_pool; ++b) {
      float mx = 0.0F;
      for (int64_t j = 0; j < slot_n; ++j)
        mx = std::max(mx, std::fabs(after[b * slot_n + j] - st[b * slot_n + j]));
      std::cout << "  slot " << b << ": diff=" << mx << ((b == 2 || b == 5) ? " (ACTIVE)" : " (IDLE)") << "\n";
      if ((b != 2 && b != 5) && mx > 0.01F) {
        std::cerr << "FAIL: idle slot " << b << " was corrupted!\n";
        std::_Exit(1);
      }
      if ((b == 2 || b == 5) && mx < 1e-4F) {
        std::cerr << "FAIL: active slot " << b << " was NOT updated in-place without tracker!\n";
        std::_Exit(1);
      }
    }
  }

  // 3. Test SwigluGroupQuant vs SwiGlu + DynamicBlockQuant
  for (int64_t T : {int64_t{32}, int64_t{2048}}) {
    constexpr int64_t D2 = 34816;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    std::vector<float> xh(T * D2);
    for (auto &v : xh) v = dist(rng);

    auto x_in = op::create_input({T, D2}, DType::FP32).set_name("x") | op::cast(DType::BF16);
    auto ref_s = x_in | op::swiglu(-1);
    auto ref_q = op::dynamic_block_quant(1, 128, DType::FP8_E4M3)(ref_s);
    auto fused_q = op::swiglu_group_quant(128, DType::FP8_E4M3, 0, 448.0F)(x_in);

    auto g_ref = backend.build(Graph({
      (ref_q.y | op::cast(DType::FP32)).set_name("ry"),
      ref_q.scale.set_name("rs"),
    }).set_name("ref_sgq_" + std::to_string(T)));
    g_ref.compile();
    g_ref.load();

    auto g_fused = backend.build(Graph({
      (fused_q.y | op::cast(DType::FP32)).set_name("fy"),
      fused_q.scale.set_name("fs"),
    }).set_name("fused_sgq_" + std::to_string(T)));
    g_fused.compile();
    g_fused.load();

    auto x_t = op::load_from_vector(std::vector<float>(xh), {T, D2}).set_name("x");
    auto r_out = g_ref.run({x_t});
    auto f_out = g_fused.run({x_t});

    const auto *ry = reinterpret_cast<const float *>(r_out.get("ry").get_data());
    const auto *rs = reinterpret_cast<const float *>(r_out.get("rs").get_data());
    const auto *fy = reinterpret_cast<const float *>(f_out.get("fy").get_data());
    const auto *fs = reinterpret_cast<const float *>(f_out.get("fs").get_data());
    float max_dq = 0.0F, sum_dq = 0.0F;
    const int64_t D = D2 / 2, nb = D / 128;
    for (int64_t r = 0; r < T; ++r) {
      for (int64_t c = 0; c < D; ++c) {
        float vr = ry[r * D + c] * rs[r * nb + c / 128];
        float vf = fy[r * D + c] * fs[r * nb + c / 128];
        float d  = std::fabs(vr - vf);
        max_dq = std::max(max_dq, d);
        sum_dq += d;
      }
    }
    std::cout << "[SwigluGroupQuant T=" << T << "] max_dq_err=" << max_dq
              << " mean_dq_err=" << (sum_dq / static_cast<float>(T * D))
              << " rs[0]=" << rs[0] << " fs[0]=" << fs[0] << "\n";

    // Benchmark pure op without FP32 input/output cast
    auto xb = op::create_input({T, D2}, DType::BF16).set_name("xb");
    auto rb = op::dynamic_block_quant(1, 128, DType::FP8_E4M3)(xb | op::swiglu(-1));
    auto fb = op::swiglu_group_quant(128, DType::FP8_E4M3, 0, 448.0F)(xb);
    auto gb_ref = backend.build(Graph({rb.y.set_name("y"), rb.scale.set_name("s")}).set_name("bench_r_" + std::to_string(T)));
    gb_ref.compile(); gb_ref.load();
    auto gb_fus = backend.build(Graph({fb.y.set_name("y"), fb.scale.set_name("s")}).set_name("bench_f_" + std::to_string(T)));
    gb_fus.compile(); gb_fus.load();

    std::vector<uint8_t> zeros(static_cast<size_t>(T * D2) * 2, 0);
    auto xb_dev = op::load_from_buffer(zeros.data(), {T, D2}, DType::BF16) | to_device(backend);
    xb_dev.set_name("xb");
    TensorList bench_in{xb_dev};
    for (int i = 0; i < 5; ++i) { gb_ref.run(bench_in); gb_fus.run(bench_in); }
    int iters = (T <= 32) ? 50 : 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) gb_ref.run(bench_in);
    double us_r = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) gb_fus.run(bench_in);
    double us_f = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::cout << "[Bench T=" << T << "] SwiGlu+DynBlkQuant=" << us_r << " us | SwigluGroupQuant=" << us_f << " us\n";
  }

  std::_Exit(0);
}
