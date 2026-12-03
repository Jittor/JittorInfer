#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/custom_ops_950.hpp"
#include "forch/ops/dynamic_block_quant.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/recurrent_gated_delta_rule.hpp"
#include "forch/ops/reshape.hpp"
#include "forch/ops/rms_norm.hpp"
#include "forch/ops/sigmoid.hpp"
#include "forch/ops/slice.hpp"
#include "forch/ops/softplus.hpp"
#include "forch/ops/split.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace forch;

namespace {
uint16_t f32_to_bf16(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  return static_cast<uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
}
std::vector<uint16_t> to_bf16_vec(const std::vector<float> &v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
  return out;
}
} // namespace

int main() {
  GEBackend backend(AscendDevice::from_env());

  // 1. Accuracy test: GdnDecodeFused950 vs CANN RecurrentGatedDeltaRule + Split + L2Norm + Gating
  {
    constexpr int64_t B_pool = 8, D = 4, Nk = 16, Nv = 48, Hd = 128;
    constexpr int64_t QkvDim = (2 * Nk + Nv) * Hd;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<float> qkv(D * QkvDim), ba(D * 2 * Nv), neg_ea(Nv), dt_b(Nv), st(B_pool * Nv * Hd * Hd);
    for (auto &x : qkv) x = dist(rng);
    for (auto &x : ba) x = dist(rng);
    for (auto &x : neg_ea) x = -std::exp(dist(rng));
    for (auto &x : dt_b) x = dist(rng);
    for (auto &x : st) x = dist(rng) * 0.25F;

    // Reference graph using CANN built-ins
    auto qkv_in = op::create_input({D, QkvDim}, DType::BF16).set_name("qkv");
    auto ba_in  = op::create_input({D, 2 * Nv}, DType::BF16).set_name("ba");
    auto nea_in = op::create_input({Nv}, DType::FP32).set_name("nea");
    auto dtb_in = op::create_input({Nv}, DType::FP32).set_name("dtb");
    auto st_in  = op::create_input({B_pool, Nv, Hd, Hd}, DType::BF16).set_name("st");
    auto l_in   = op::create_input({D}, DType::INT32).set_name("l");
    auto i_in   = op::create_input({D}, DType::INT32).set_name("i");

    // Reference path
    auto parts = op::split_v(qkv_in, {Nk * Hd, Nk * Hd, Nv * Hd}, -1);
    auto q_r = parts[0] | op::reshape({D, Nk, Hd});
    auto k_r = parts[1] | op::reshape({D, Nk, Hd});
    auto v_r = parts[2] | op::reshape({D, Nv, Hd});
    std::vector<uint16_t> inv_sqrt_bf(Hd, f32_to_bf16(1.0F / std::sqrt(float(Hd))));
    auto gamma = op::load_from_buffer(reinterpret_cast<Buffer>(inv_sqrt_bf.data()), {Hd}, DType::BF16);
    q_r = op::rms_norm(1e-6F / float(Hd))(q_r, gamma);
    k_r = op::rms_norm(1e-6F / float(Hd))(k_r, gamma);
    auto ba_p = op::split_d(ba_in, 2, -1);
    auto beta_r = op::sigmoid()(ba_p[0]);
    auto g_r = op::mul(nea_in, op::softplus()(op::add(ba_p[1] | op::cast(DType::FP32), dtb_in)));
    auto ref_pair = op::recurrent_gated_delta_rule(scale, true)(q_r, k_r, v_r, beta_r, st_in, l_in, i_in, g_r);
    auto g_ref = backend.build(Graph({
      (ref_pair.out | op::cast(DType::FP32)).set_name("out"),
      (ref_pair.ref_state | op::cast(DType::FP32)).set_name("st_out"),
    }).set_name("ref_gdn"));
    g_ref.compile(); g_ref.load();

    // Custom 950 fused op
    auto f_out = op::gdn_decode_fused950(scale, Nk, Nv, Hd, 1e-6F)(
      qkv_in, ba_in, nea_in, dtb_in, st_in, l_in, i_in);
    auto g_fus = backend.build(Graph({
      (f_out | op::cast(DType::FP32)).set_name("out"),
    }).set_name("fus_gdn"));
    g_fus.compile(); g_fus.load();

    auto qkv_bf = to_bf16_vec(qkv);
    auto ba_bf  = to_bf16_vec(ba);
    auto st_bf1 = to_bf16_vec(st);
    auto st_bf2 = st_bf1;
    auto st_dev1 = (op::load_from_buffer(reinterpret_cast<Buffer>(st_bf1.data()), {B_pool, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");
    auto st_dev2 = (op::load_from_buffer(reinterpret_cast<Buffer>(st_bf2.data()), {B_pool, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");

    std::vector<int32_t> lens = {1, 1, 0, 0};
    std::vector<int32_t> idx  = {5, 2, 0, 0};
    auto make_in = [&](Tensor st_d) {
      return TensorList{
        op::load_from_buffer(reinterpret_cast<Buffer>(qkv_bf.data()), {D, QkvDim}, DType::BF16).set_name("qkv"),
        op::load_from_buffer(reinterpret_cast<Buffer>(ba_bf.data()), {D, 2 * Nv}, DType::BF16).set_name("ba"),
        op::load_from_vector(std::vector<float>(neg_ea), {Nv}).set_name("nea"),
        op::load_from_vector(std::vector<float>(dt_b), {Nv}).set_name("dtb"),
        st_d,
        op::load_from_vector(std::vector<int32_t>(lens), {D}).set_name("l"),
        op::load_from_vector(std::vector<int32_t>(idx), {D}).set_name("i"),
      };
    };

    auto r_res = g_ref.run(make_in(st_dev1));
    auto f_res = g_fus.run(make_in(st_dev2));

    // Read back mutated st_dev2
    auto rd_g = backend.build(Graph({(op::create_input({B_pool, Nv, Hd, Hd}, DType::BF16).set_name("st") | op::cast(DType::FP32)).set_name("s")}).set_name("rd_st"));
    rd_g.compile(); rd_g.load();
    auto s2_res = rd_g.run({st_dev2});

    const auto *ro = reinterpret_cast<const float *>(r_res.get("out").get_data());
    const auto *fo = reinterpret_cast<const float *>(f_res.get("out").get_data());
    float max_o = 0.0F;
    for (int64_t i = 0; i < 2 * Nv * Hd; ++i) // active rows 0, 1
      max_o = std::max(max_o, std::fabs(ro[i] - fo[i]));

    const auto *rs = reinterpret_cast<const float *>(r_res.get("st_out").get_data());
    const auto *fs = reinterpret_cast<const float *>(s2_res.get("s").get_data());
    float max_s_act = 0.0F, max_s_idle = 0.0F;
    const int64_t slot_n = Nv * Hd * Hd;
    for (int64_t b = 0; b < B_pool; ++b) {
      for (int64_t j = 0; j < slot_n; ++j) {
        float d = std::fabs(rs[b * slot_n + j] - fs[b * slot_n + j]);
        if (b == 2 || b == 5) max_s_act = std::max(max_s_act, d);
        else max_s_idle = std::max(max_s_idle, d);
      }
    }
    std::cout << "[GdnDecodeFused950] max_out_err=" << max_o
              << " max_state_act_err=" << max_s_act
              << " max_state_idle_err=" << max_s_idle << "\n";
    if (max_o > 0.02F || max_s_act > 0.02F || max_s_idle > 1e-5F) {
      std::cerr << "FAIL: GdnDecodeFused950 accuracy mismatch!\n";
      std::_Exit(1);
    }
  }

  // 2. Speed benchmark: 16-layer chained GdnDecodeFused950 at D=1, 8, 32 (amortizes D2H)
  for (int64_t D : {int64_t{1}, int64_t{8}, int64_t{32}}) {
    constexpr int64_t B_pool = 32, Nk = 16, Nv = 48, Hd = 128, L = 16;
    constexpr int64_t QkvDim = (2 * Nk + Nv) * Hd;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    auto qkv_in = op::create_input({D, QkvDim}, DType::BF16).set_name("qkv");
    auto ba_in  = op::create_input({D, 2 * Nv}, DType::BF16).set_name("ba");
    auto nea_in = op::create_input({Nv}, DType::FP32).set_name("nea");
    auto dtb_in = op::create_input({Nv}, DType::FP32).set_name("dtb");
    auto st_in  = op::create_input({B_pool, Nv, Hd, Hd}, DType::BF16).set_name("st");
    auto l_in   = op::create_input({D}, DType::INT32).set_name("l");
    auto i_in   = op::create_input({D}, DType::INT32).set_name("i");

    // Chain L invocations summing 1 element so GE runs all L kernels and D2H is 2 bytes!
    std::optional<Tensor> acc;
    for (int64_t k = 0; k < L; ++k) {
      auto o = op::gdn_decode_fused950(scale, Nk, Nv, Hd, 1e-6F)(
        qkv_in, ba_in, nea_in, dtb_in, st_in, l_in, i_in);
      auto s1 = o | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}});
      acc = acc ? op::add(*acc, s1) : s1;
    }
    auto g = backend.build(Graph({acc->set_name("s1")}).set_name("bench_gdn_" + std::to_string(D)));
    g.compile(); g.load();

    std::vector<uint8_t> z_qkv(D * QkvDim * 2, 0), z_ba(D * 2 * Nv * 2, 0), z_st(B_pool * Nv * Hd * Hd * 2, 0);
    std::vector<float> z_f(Nv, -0.1F);
    std::vector<int32_t> lens(D, 1), idx(D);
    for (int64_t j = 0; j < D; ++j) idx[j] = static_cast<int32_t>(j);
    TensorList ins{
      (op::load_from_buffer(z_qkv.data(), {D, QkvDim}, DType::BF16) | to_device(backend)).set_name("qkv"),
      (op::load_from_buffer(z_ba.data(), {D, 2 * Nv}, DType::BF16) | to_device(backend)).set_name("ba"),
      (op::load_from_vector(std::vector<float>(z_f), {Nv}) | to_device(backend)).set_name("nea"),
      (op::load_from_vector(std::vector<float>(z_f), {Nv}) | to_device(backend)).set_name("dtb"),
      (op::load_from_buffer(z_st.data(), {B_pool, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st"),
      (op::load_from_vector(std::vector<int32_t>(lens), {D}) | to_device(backend)).set_name("l"),
      (op::load_from_vector(std::vector<int32_t>(idx), {D}) | to_device(backend)).set_name("i"),
    };
    for (int w = 0; w < 5; ++w) g.run(ins);
    int iters = 30;
    auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < iters; ++w) g.run(ins);
    double us_per_layer = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters * L);
    std::cout << "[Bench GdnDecodeFused950 D=" << D << "] " << us_per_layer
              << " us/L (" << (us_per_layer * 48.0 / 1000.0) << " ms/48L)\n";
  }

  // 3. Accuracy & Speed test: RmsNormGatedBlockQuant950 vs RmsNorm + SiLU + Mul + DynamicBlockQuant
  {
    constexpr int64_t T = 32, Nv = 48, Hd = 128;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    std::vector<float> xv(T * Nv * Hd), zv(T * Nv * Hd), wv(Hd);
    for (auto &a : xv) a = dist(rng);
    for (auto &a : zv) a = dist(rng);
    for (auto &a : wv) a = dist(rng);
    auto xbf = to_bf16_vec(xv), zbf = to_bf16_vec(zv), wbf = to_bf16_vec(wv);

    auto x_in = op::create_input({T, Nv, Hd}, DType::BF16).set_name("x");
    auto z_in = op::create_input({T, Nv, Hd}, DType::BF16).set_name("z");
    auto w_in = op::create_input({Hd}, DType::BF16).set_name("w");

    auto ref_n = op::rms_norm(1e-6F)(x_in, w_in);
    auto ref_g = op::mul(ref_n, op::silu(z_in)) | op::reshape({T, Nv * Hd});
    auto ref_q = op::dynamic_block_quant(1, 128, DType::FP8_E4M3)(ref_g);
    auto g_ref = backend.build(Graph({
      (ref_q.y | op::cast(DType::FP32)).set_name("y"),
      ref_q.scale.set_name("s"),
    }).set_name("ref_rngq"));
    g_ref.compile(); g_ref.load();

    auto fus_q = op::rms_norm_gated_block_quant950(1e-6F, 448.0F)(x_in, z_in, w_in);
    auto g_fus = backend.build(Graph({
      (fus_q.y | op::cast(DType::FP32)).set_name("y"),
      fus_q.scale.set_name("s"),
    }).set_name("fus_rngq"));
    g_fus.compile(); g_fus.load();

    TensorList ins{
      op::load_from_buffer(reinterpret_cast<Buffer>(xbf.data()), {T, Nv, Hd}, DType::BF16).set_name("x"),
      op::load_from_buffer(reinterpret_cast<Buffer>(zbf.data()), {T, Nv, Hd}, DType::BF16).set_name("z"),
      op::load_from_buffer(reinterpret_cast<Buffer>(wbf.data()), {Hd}, DType::BF16).set_name("w"),
    };
    auto rr = g_ref.run(ins);
    auto fr = g_fus.run(ins);
    const auto *ry = reinterpret_cast<const float *>(rr.get("y").get_data());
    const auto *rs = reinterpret_cast<const float *>(rr.get("s").get_data());
    const auto *fy = reinterpret_cast<const float *>(fr.get("y").get_data());
    const auto *fs = reinterpret_cast<const float *>(fr.get("s").get_data());
    float max_dq = 0.0F, sum_dq = 0.0F;
    for (int64_t r = 0; r < T * Nv; ++r) {
      for (int64_t c = 0; c < Hd; ++c) {
        float vr = ry[r * Hd + c] * rs[r];
        float vf = fy[r * Hd + c] * fs[r];
        float d  = std::fabs(vr - vf);
        max_dq = std::max(max_dq, d);
        sum_dq += d;
      }
    }
    std::cout << "[RmsNormGatedBlockQuant950 T=32] max_dq_err=" << max_dq
              << " mean_dq_err=" << (sum_dq / float(T * Nv * Hd))
              << " rs[0]=" << rs[0] << " fs[0]=" << fs[0] << "\n";
    if (sum_dq / float(T * Nv * Hd) > 0.01F) {
      std::cerr << "FAIL: RmsNormGatedBlockQuant950 accuracy mismatch!\n";
      std::_Exit(1);
    }
  }

  // 4. Speed benchmark: 16-layer chained RmsNormGatedBlockQuant950 at T=1, 32, 2048
  for (int64_t T : {int64_t{1}, int64_t{32}, int64_t{2048}}) {
    constexpr int64_t Nv = 48, Hd = 128, L = 16;
    auto x_in = op::create_input({T, Nv, Hd}, DType::BF16).set_name("x");
    auto z_in = op::create_input({T, Nv, Hd}, DType::BF16).set_name("z");
    auto w_in = op::create_input({Hd}, DType::BF16).set_name("w");
    std::optional<Tensor> acc;
    for (int64_t k = 0; k < L; ++k) {
      auto q = op::rms_norm_gated_block_quant950(1e-6F, 448.0F)(x_in, z_in, w_in);
      auto s1 = q.scale | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}});
      acc = acc ? op::add(*acc, s1) : s1;
    }
    auto g = backend.build(Graph({acc->set_name("s1")}).set_name("bench_rngq_" + std::to_string(T)));
    g.compile(); g.load();
    std::vector<uint8_t> zx(T * Nv * Hd * 2, 0), zw(Hd * 2, 0);
    TensorList ins{
      (op::load_from_buffer(zx.data(), {T, Nv, Hd}, DType::BF16) | to_device(backend)).set_name("x"),
      (op::load_from_buffer(zx.data(), {T, Nv, Hd}, DType::BF16) | to_device(backend)).set_name("z"),
      (op::load_from_buffer(zw.data(), {Hd}, DType::BF16) | to_device(backend)).set_name("w"),
    };
    for (int w = 0; w < 5; ++w) g.run(ins);
    int iters = (T <= 32) ? 30 : 15;
    auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < iters; ++w) g.run(ins);
    double us_per_layer = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters * L);
    std::cout << "[Bench RmsNormGatedBlockQuant950 T=" << T << "] " << us_per_layer
              << " us/L (" << (us_per_layer * 48.0 / 1000.0) << " ms/48L)\n";
  }

  // 5. Accuracy & Speed test: AddRmsNormBlockQuant950 vs Add + RmsNorm + DynamicBlockQuant
  {
    constexpr int64_t T = 32, H = 5120, NB = H / 128;
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    std::vector<float> xv(T * H), rv(T * H), wv(H);
    for (auto &a : xv) a = dist(rng);
    for (auto &a : rv) a = dist(rng);
    for (auto &a : wv) a = dist(rng);
    auto xbf = to_bf16_vec(xv), rbf = to_bf16_vec(rv), wbf = to_bf16_vec(wv);

    auto x_in = op::create_input({T, H}, DType::BF16).set_name("x");
    auto r_in = op::create_input({T, H}, DType::BF16).set_name("r");
    auto w_in = op::create_input({H}, DType::BF16).set_name("w");

    auto ref_sum = op::add(x_in, r_in);
    auto ref_n   = op::rms_norm(1e-6F)(ref_sum, w_in);
    auto ref_q   = op::dynamic_block_quant(1, 128, DType::FP8_E4M3)(ref_n);
    auto g_ref   = backend.build(Graph({
      (ref_q.y | op::cast(DType::FP32)).set_name("y"),
      ref_q.scale.set_name("s"),
      (ref_sum | op::cast(DType::FP32)).set_name("ro"),
    }).set_name("ref_arnbq"));
    g_ref.compile(); g_ref.load();

    auto fus_q = op::add_rms_norm_block_quant950(1e-6F, 448.0F)(x_in, r_in, w_in);
    auto g_fus = backend.build(Graph({
      (fus_q.y | op::cast(DType::FP32)).set_name("y"),
      fus_q.scale.set_name("s"),
      (fus_q.res_out | op::cast(DType::FP32)).set_name("ro"),
    }).set_name("fus_arnbq"));
    g_fus.compile(); g_fus.load();

    TensorList ins{
      op::load_from_buffer(reinterpret_cast<Buffer>(xbf.data()), {T, H}, DType::BF16).set_name("x"),
      op::load_from_buffer(reinterpret_cast<Buffer>(rbf.data()), {T, H}, DType::BF16).set_name("r"),
      op::load_from_buffer(reinterpret_cast<Buffer>(wbf.data()), {H}, DType::BF16).set_name("w"),
    };
    auto rr = g_ref.run(ins);
    auto fr = g_fus.run(ins);
    const auto *ry = reinterpret_cast<const float *>(rr.get("y").get_data());
    const auto *rs = reinterpret_cast<const float *>(rr.get("s").get_data());
    const auto *rro = reinterpret_cast<const float *>(rr.get("ro").get_data());
    const auto *fy = reinterpret_cast<const float *>(fr.get("y").get_data());
    const auto *fs = reinterpret_cast<const float *>(fr.get("s").get_data());
    const auto *fro = reinterpret_cast<const float *>(fr.get("ro").get_data());
    float max_ro = 0.0F, sum_dq = 0.0F;
    for (int64_t i = 0; i < T * H; ++i) {
      max_ro = std::max(max_ro, std::fabs(rro[i] - fro[i]));
      int64_t b = i / 128;
      sum_dq += std::fabs(ry[i] * rs[b] - fy[i] * fs[b]);
    }
    std::cout << "[AddRmsNormBlockQuant950 T=32] max_res_err=" << max_ro
              << " mean_dq_err=" << (sum_dq / float(T * H))
              << " rs[0]=" << rs[0] << " fs[0]=" << fs[0] << "\n";
    if (max_ro > 0.05F || sum_dq / float(T * H) > 0.01F) {
      std::cerr << "FAIL: AddRmsNormBlockQuant950 accuracy mismatch!\n";
      std::_Exit(1);
    }
  }

  for (int64_t T : {int64_t{1}, int64_t{32}, int64_t{2048}}) {
    constexpr int64_t H = 5120, L = 16;
    auto x_in = op::create_input({T, H}, DType::BF16).set_name("x");
    auto r_in = op::create_input({T, H}, DType::BF16).set_name("r");
    auto w_in = op::create_input({H}, DType::BF16).set_name("w");
    std::optional<Tensor> acc;
    for (int64_t k = 0; k < L; ++k) {
      auto q = op::add_rms_norm_block_quant950(1e-6F, 448.0F)(x_in, r_in, w_in);
      auto s1 = q.scale | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}});
      acc = acc ? op::add(*acc, s1) : s1;
    }
    auto g = backend.build(Graph({acc->set_name("s1")}).set_name("bench_arnbq_" + std::to_string(T)));
    g.compile(); g.load();
    std::vector<uint8_t> zx(T * H * 2, 0), zw(H * 2, 0);
    TensorList ins{
      (op::load_from_buffer(zx.data(), {T, H}, DType::BF16) | to_device(backend)).set_name("x"),
      (op::load_from_buffer(zx.data(), {T, H}, DType::BF16) | to_device(backend)).set_name("r"),
      (op::load_from_buffer(zw.data(), {H}, DType::BF16) | to_device(backend)).set_name("w"),
    };
    for (int w = 0; w < 5; ++w) g.run(ins);
    int iters = (T <= 32) ? 30 : 15;
    auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < iters; ++w) g.run(ins);
    double us_per_layer = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters * L);
    std::cout << "[Bench AddRmsNormBlockQuant950 T=" << T << "] " << us_per_layer
              << " us/L (" << (us_per_layer * 80.0 / 1000.0) << " ms/80L)\n";
  }

  // 6. Accuracy & Speed test: CausalConv1dVerify950 (M=4) vs 4 sequential steps
  {
    constexpr int64_t B = 4, D = 3, M = 4, C = 1024, K = 4, S = 3;
    std::mt19937 rng(314);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> xv(D * M * C), wv(K * C), stv(M * B * S * C);
    for (auto &a : xv) a = dist(rng);
    for (auto &a : wv) a = dist(rng) * 0.5F;
    for (auto &a : stv) a = dist(rng) * 0.5F;
    auto xbf = to_bf16_vec(xv), wbf = to_bf16_vec(wv), stbf = to_bf16_vec(stv);

    // CPU reference (BF16-quantized inputs, FP32 conv + SiLU)
    auto bf2f = [](uint16_t b) {
      uint32_t u = uint32_t(b) << 16U; float f; std::memcpy(&f, &u, 4); return f;
    };
    std::vector<int32_t> in_slots = {2 * B + 1, 0 * B + 3, -1}; // active d=0 (sid=1, snap=2), d=1 (sid=3, snap=0), d=2 idle
    std::vector<int32_t> out_sids = {1, 3, 0};
    std::vector<float> ref_y(D * M * C, 0.0F);
    std::vector<float> ref_st(M * B * S * C);
    for (size_t i = 0; i < stbf.size(); ++i) ref_st[i] = bf2f(stbf[i]);
    for (int64_t d = 0; d < D; ++d) {
      if (in_slots[d] < 0) continue;
      int64_t in_sl = in_slots[d], sid = out_sids[d];
      for (int64_t c = 0; c < C; ++c) {
        float h0 = bf2f(stbf[(in_sl * S + 0) * C + c]);
        float h1 = bf2f(stbf[(in_sl * S + 1) * C + c]);
        float h2 = bf2f(stbf[(in_sl * S + 2) * C + c]);
        float ww0 = bf2f(wbf[0 * C + c]), ww1 = bf2f(wbf[1 * C + c]);
        float ww2 = bf2f(wbf[2 * C + c]), ww3 = bf2f(wbf[3 * C + c]);
        for (int64_t m = 0; m < M; ++m) {
          float xm = bf2f(xbf[(d * M + m) * C + c]);
          float a  = h0 * ww0 + h1 * ww1 + h2 * ww2 + xm * ww3;
          float y  = a / (1.0F + std::exp(-a));
          ref_y[(d * M + m) * C + c] = y;
          int64_t o_sl = m * B + sid;
          ref_st[(o_sl * S + 0) * C + c] = h1;
          ref_st[(o_sl * S + 1) * C + c] = h2;
          ref_st[(o_sl * S + 2) * C + c] = xm;
          h0 = h1; h1 = h2; h2 = xm;
        }
      }
    }

    auto x_in  = op::create_input({D, M, C}, DType::BF16).set_name("x");
    auto w_in  = op::create_input({K, C}, DType::BF16).set_name("w");
    auto st_in = op::create_input({M * B, S, C}, DType::BF16).set_name("st");
    auto is_in = op::create_input({D}, DType::INT32).set_name("is");
    auto os_in = op::create_input({D}, DType::INT32).set_name("os");
    auto y_out = op::causal_conv1d_verify950(B)(x_in, w_in, st_in, is_in, os_in);
    auto g     = backend.build(Graph({(y_out | op::cast(DType::FP32)).set_name("y")}).set_name("test_ccv"));
    g.compile(); g.load();

    auto st_dev = (op::load_from_buffer(reinterpret_cast<Buffer>(stbf.data()), {M * B, S, C}, DType::BF16) | to_device(backend)).set_name("st");
    auto res = g.run({
      op::load_from_buffer(reinterpret_cast<Buffer>(xbf.data()), {D, M, C}, DType::BF16).set_name("x"),
      op::load_from_buffer(reinterpret_cast<Buffer>(wbf.data()), {K, C}, DType::BF16).set_name("w"),
      st_dev,
      op::load_from_vector(std::vector<int32_t>(in_slots), {D}).set_name("is"),
      op::load_from_vector(std::vector<int32_t>(out_sids), {D}).set_name("os"),
    });
    auto rd_g = backend.build(Graph({(op::create_input({M * B, S, C}, DType::BF16).set_name("st") | op::cast(DType::FP32)).set_name("s")}).set_name("rd_ccv"));
    rd_g.compile(); rd_g.load();
    auto sres = rd_g.run({st_dev});
    const auto *fy = reinterpret_cast<const float *>(res.get("y").get_data());
    const auto *fs = reinterpret_cast<const float *>(sres.get("s").get_data());
    float max_y = 0.0F, max_s = 0.0F;
    for (int64_t i = 0; i < D * M * C; ++i) max_y = std::max(max_y, std::fabs(fy[i] - ref_y[i]));
    for (int64_t i = 0; i < M * B * S * C; ++i) max_s = std::max(max_s, std::fabs(fs[i] - ref_st[i]));
    std::cout << "[CausalConv1dVerify950] max_y_err=" << max_y << " max_state_err=" << max_s << "\n";
    if (max_y > 0.03F || max_s > 1e-4F) {
      std::cerr << "FAIL: CausalConv1dVerify950 accuracy mismatch!\n";
      std::_Exit(1);
    }
  }

  // 7. Multi-step Lazy-Commit Accuracy test: GdnVerifyFused950 (M=4, 2-bank + replay)
  //    over 3 consecutive steps with mixed full & partial accepts (a=2->1->4 and a=4->3->2)
  //    vs sequential GdnDecodeFused950 reference!
  {
    constexpr int64_t B = 4, D = 3, M = 4, Nk = 16, Nv = 48, Hd = 128;
    constexpr int64_t QkvDim = (2 * Nk + Nv) * Hd;
    constexpr int64_t RepStride = 2 * Hd + 16;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<float> nea(Nv), dtb(Nv), st(2 * B * Nv * Hd * Hd);
    for (auto &a : nea) a = -std::exp(dist(rng));
    for (auto &a : dtb) a = dist(rng);
    for (auto &a : st) a = dist(rng) * 0.25F;
    auto st_bf = to_bf16_vec(st);
    std::vector<uint16_t> rep_zero(B * Nv * (M - 1) * RepStride, 0);

    auto st_ref  = (op::load_from_buffer(reinterpret_cast<Buffer>(st_bf.data()), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");
    auto st_ver  = (op::load_from_buffer(reinterpret_cast<Buffer>(st_bf.data()), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");
    auto rep_ver = (op::load_from_buffer(reinterpret_cast<Buffer>(rep_zero.data()), {B, Nv, M - 1, RepStride}, DType::BF16) | to_device(backend)).set_name("rep");

    auto qkv1   = op::create_input({D, QkvDim}, DType::BF16).set_name("qkv");
    auto ba1    = op::create_input({D, 2 * Nv}, DType::BF16).set_name("ba");
    auto nea_in = op::create_input({Nv}, DType::FP32).set_name("nea");
    auto dtb_in = op::create_input({Nv}, DType::FP32).set_name("dtb");
    auto st_in  = op::create_input({2 * B, Nv, Hd, Hd}, DType::BF16).set_name("st");
    auto rep_in = op::create_input({B, Nv, M - 1, RepStride}, DType::BF16).set_name("rep");
    auto l_in   = op::create_input({D}, DType::INT32).set_name("l");
    auto i_in   = op::create_input({D}, DType::INT32).set_name("i");
    auto g_dec  = backend.build(Graph({(op::gdn_decode_fused950(scale, Nk, Nv, Hd, 1e-6F)(qkv1, ba1, nea_in, dtb_in, st_in, l_in, i_in) | op::cast(DType::FP32)).set_name("out")}).set_name("ref_dec4"));
    g_dec.compile(); g_dec.load();

    auto qkv3  = op::create_input({D, M, QkvDim}, DType::BF16).set_name("qkv");
    auto ba3   = op::create_input({D, M, 2 * Nv}, DType::BF16).set_name("ba");
    auto is_in = op::create_input({D}, DType::INT32).set_name("is");
    auto os_in = op::create_input({D}, DType::INT32).set_name("os");
    auto rc_in = op::create_input({D}, DType::INT32).set_name("rc");
    auto g_ver = backend.build(Graph({(op::gdn_verify_fused950(scale, Nk, Nv, Hd, B, 1e-6F)(qkv3, ba3, nea_in, dtb_in, st_in, rep_in, is_in, os_in, rc_in) | op::cast(DType::FP32)).set_name("out")}).set_name("ver_gdn4"));
    g_ver.compile(); g_ver.load();

    auto rd_st = backend.build(Graph({(op::create_input({2 * B, Nv, Hd, Hd}, DType::BF16).set_name("st") | op::cast(DType::FP32)).set_name("s")}).set_name("rd_gdnv"));
    rd_st.compile(); rd_st.load();

    // 2 active slots (sid=1, sid=3) + 1 idle slot; simulate 3 verify steps:
    //   step 0: accepts = (2, 4) -> next step replay = (2, 0), banks = (0, 1)
    //   step 1: accepts = (1, 3) -> next step replay = (1, 3), banks = (0, 1)
    //   step 2: accepts = (4, 4) -> final states in bank (1, 0)
    const int32_t sids[2] = {1, 3};
    int32_t banks[2]      = {0, 0};
    int32_t rep_lens[2]   = {0, 0};
    const int32_t acc_plan[3][2] = {{2, 4}, {1, 3}, {4, 4}};
    std::vector<uint16_t> ref_state_cur = st_bf;
    float max_o = 0.0F, max_s_act = 0.0F;
    const int64_t slot_n = Nv * Hd * Hd;

    for (int step = 0; step < 3; ++step) {
      std::vector<float> qkv(D * M * QkvDim), ba(D * M * 2 * Nv);
      for (auto &a : qkv) a = dist(rng);
      for (auto &a : ba) a = dist(rng);
      auto qkv_bf = to_bf16_vec(qkv), ba_bf = to_bf16_vec(ba);

      // Reference: run M sequential GdnDecodeFused950 calls starting from committed ref_state_cur
      // into st_ref, saving committed snapshot at acc_plan[step][d] - 1 for next step!
      auto st_ref_step = (op::load_from_buffer(reinterpret_cast<Buffer>(ref_state_cur.data()), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");
      std::vector<int32_t> dec_lens = {1, 1, 0};
      std::vector<int32_t> dec_idx  = {sids[0], sids[1], 0};
      std::vector<float>   ref_out(D * M * Nv * Hd, 0.0F);
      std::vector<std::vector<float>> ref_snaps(M);
      for (int64_t m = 0; m < M; ++m) {
        std::vector<uint16_t> qkv_m(D * QkvDim), ba_m(D * 2 * Nv);
        for (int64_t d = 0; d < D; ++d) {
          std::copy_n(&qkv_bf[(d * M + m) * QkvDim], QkvDim, &qkv_m[d * QkvDim]);
          std::copy_n(&ba_bf[(d * M + m) * 2 * Nv], 2 * Nv, &ba_m[d * 2 * Nv]);
        }
        auto rr = g_dec.run({
          op::load_from_buffer(reinterpret_cast<Buffer>(qkv_m.data()), {D, QkvDim}, DType::BF16).set_name("qkv"),
          op::load_from_buffer(reinterpret_cast<Buffer>(ba_m.data()), {D, 2 * Nv}, DType::BF16).set_name("ba"),
          op::load_from_vector(std::vector<float>(nea), {Nv}).set_name("nea"),
          op::load_from_vector(std::vector<float>(dtb), {Nv}).set_name("dtb"),
          st_ref_step,
          op::load_from_vector(std::vector<int32_t>(dec_lens), {D}).set_name("l"),
          op::load_from_vector(std::vector<int32_t>(dec_idx), {D}).set_name("i"),
        });
        const auto *ro = reinterpret_cast<const float *>(rr.get("out").get_data());
        for (int64_t d = 0; d < D; ++d)
          std::copy_n(&ro[d * Nv * Hd], Nv * Hd, &ref_out[(d * M + m) * Nv * Hd]);
        auto sr = rd_st.run({st_ref_step});
        const auto *sp = reinterpret_cast<const float *>(sr.get("s").get_data());
        ref_snaps[m].assign(sp, sp + 2 * B * slot_n);
      }

      // Lazy-Commit GdnVerifyFused950!
      std::vector<int32_t> in_slots  = {banks[0] * int32_t(B) + sids[0], banks[1] * int32_t(B) + sids[1], -1};
      std::vector<int32_t> out_slots = {(1 - banks[0]) * int32_t(B) + sids[0], (1 - banks[1]) * int32_t(B) + sids[1], 0};
      std::vector<int32_t> rep_cnts  = {rep_lens[0], rep_lens[1], 0};
      auto vr = g_ver.run({
        op::load_from_buffer(reinterpret_cast<Buffer>(qkv_bf.data()), {D, M, QkvDim}, DType::BF16).set_name("qkv"),
        op::load_from_buffer(reinterpret_cast<Buffer>(ba_bf.data()), {D, M, 2 * Nv}, DType::BF16).set_name("ba"),
        op::load_from_vector(std::vector<float>(nea), {Nv}).set_name("nea"),
        op::load_from_vector(std::vector<float>(dtb), {Nv}).set_name("dtb"),
        st_ver,
        rep_ver,
        op::load_from_vector(std::vector<int32_t>(in_slots), {D}).set_name("is"),
        op::load_from_vector(std::vector<int32_t>(out_slots), {D}).set_name("os"),
        op::load_from_vector(std::vector<int32_t>(rep_cnts), {D}).set_name("rc"),
      });
      auto sv = rd_st.run({st_ver});
      const auto *vo = reinterpret_cast<const float *>(vr.get("out").get_data());
      const auto *vs = reinterpret_cast<const float *>(sv.get("s").get_data());
      for (int64_t i = 0; i < D * M * Nv * Hd; ++i)
        max_o = std::max(max_o, std::fabs(vo[i] - ref_out[i]));
      for (int d = 0; d < 2; ++d) {
        int64_t ref_sl = sids[d], ver_sl = out_slots[d];
        for (int64_t j = 0; j < slot_n; ++j)
          max_s_act = std::max(max_s_act, std::fabs(vs[ver_sl * slot_n + j] - ref_snaps[M - 1][ref_sl * slot_n + j]));
      }

      // Advance reference committed state to acc_plan[step][d] - 1 and update lazy banks/replays
      for (int d = 0; d < 2; ++d) {
        const int a = acc_plan[step][d];
        std::vector<float> sl_f32(&ref_snaps[a - 1][sids[d] * slot_n], &ref_snaps[a - 1][(sids[d] + 1) * slot_n]);
        auto sl_bf = to_bf16_vec(sl_f32);
        std::copy_n(sl_bf.data(), slot_n, &ref_state_cur[sids[d] * slot_n]);
        if (a == M) {
          banks[d] ^= 1;
          rep_lens[d] = 0;
        } else {
          rep_lens[d] = a;
        }
      }
    }
    std::cout << "[GdnVerifyFused950 Lazy-Commit 3-Step M=4] max_out_err=" << max_o
              << " max_final_state_err=" << max_s_act << "\n";
    if (max_o > 0.015F || max_s_act > 0.015F) {
      std::cerr << "FAIL: GdnVerifyFused950 accuracy mismatch!\n";
      std::_Exit(1);
    }
  }

  // 8. Speed benchmark: GdnVerifyFused950 Lazy-Commit (M=4) at D=1, 8, 32, 64 (realistic 60% r=0, 40% r=1..3)
  for (int64_t D : {int64_t{1}, int64_t{8}, int64_t{32}, int64_t{64}}) {
    constexpr int64_t B = 64, M = 4, Nk = 16, Nv = 48, Hd = 128, L = 8;
    constexpr int64_t QkvDim = (2 * Nk + Nv) * Hd;
    constexpr int64_t RepStride = 2 * Hd + 16;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    auto qkv_in = op::create_input({D, M, QkvDim}, DType::BF16).set_name("qkv");
    auto ba_in  = op::create_input({D, M, 2 * Nv}, DType::BF16).set_name("ba");
    auto nea_in = op::create_input({Nv}, DType::FP32).set_name("nea");
    auto dtb_in = op::create_input({Nv}, DType::FP32).set_name("dtb");
    auto st_in  = op::create_input({2 * B, Nv, Hd, Hd}, DType::BF16).set_name("st");
    auto rep_in = op::create_input({B, Nv, M - 1, RepStride}, DType::BF16).set_name("rep");
    auto is_in  = op::create_input({D}, DType::INT32).set_name("is");
    auto os_in  = op::create_input({D}, DType::INT32).set_name("os");
    auto rc_in  = op::create_input({D}, DType::INT32).set_name("rc");
    std::optional<Tensor> acc;
    for (int64_t k = 0; k < L; ++k) {
      auto o = op::gdn_verify_fused950(scale, Nk, Nv, Hd, B, 1e-6F)(
        qkv_in, ba_in, nea_in, dtb_in, st_in, rep_in, is_in, os_in, rc_in);
      auto s1 = o | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}});
      acc = acc ? op::add(*acc, s1) : s1;
    }
    auto g = backend.build(Graph({acc->set_name("s1")}).set_name("bench_gdnv_" + std::to_string(D)));
    g.compile(); g.load();
    std::vector<uint8_t> z_qkv(D * M * QkvDim * 2, 0), z_ba(D * M * 2 * Nv * 2, 0),
      z_st(2 * B * Nv * Hd * Hd * 2, 0), z_rep(B * Nv * (M - 1) * RepStride * 2, 0);
    std::vector<float> z_f(Nv, -0.1F);
    std::vector<int32_t> is_v(D), os_v(D), rc_v(D);
    for (int64_t j = 0; j < D; ++j) {
      is_v[j] = int32_t(j);
      os_v[j] = int32_t(B + j);
      // 60% full accept (r=0), 40% partial accept (r=1,2,3) -> realistic mean_accept ~3.0/4
      rc_v[j] = (j % 5 < 3) ? 0 : int32_t(1 + (j % 3));
    }
    TensorList ins{
      (op::load_from_buffer(z_qkv.data(), {D, M, QkvDim}, DType::BF16) | to_device(backend)).set_name("qkv"),
      (op::load_from_buffer(z_ba.data(), {D, M, 2 * Nv}, DType::BF16) | to_device(backend)).set_name("ba"),
      (op::load_from_vector(std::vector<float>(z_f), {Nv}) | to_device(backend)).set_name("nea"),
      (op::load_from_vector(std::vector<float>(z_f), {Nv}) | to_device(backend)).set_name("dtb"),
      (op::load_from_buffer(z_st.data(), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st"),
      (op::load_from_buffer(z_rep.data(), {B, Nv, M - 1, RepStride}, DType::BF16) | to_device(backend)).set_name("rep"),
      (op::load_from_vector(std::vector<int32_t>(is_v), {D}) | to_device(backend)).set_name("is"),
      (op::load_from_vector(std::vector<int32_t>(os_v), {D}) | to_device(backend)).set_name("os"),
      (op::load_from_vector(std::vector<int32_t>(rc_v), {D}) | to_device(backend)).set_name("rc"),
    };
    for (int w = 0; w < 3; ++w) g.run(ins);
    int iters = 15;
    auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < iters; ++w) g.run(ins);
    double us_per_layer = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters * L);
    std::cout << "[Bench GdnVerifyFused950 Lazy(60/40) M=4 D=" << D << "] " << us_per_layer
              << " us/L (" << (us_per_layer * 48.0 / 1000.0) << " ms/48L)\n";
  }

  // 9. Multi-step Lazy-Commit Accuracy test: GdnVerifyFused950 (M=8, D=8 all active,
  //    nSub=7 tasks/core -> stresses multi-task split 2-pass prefetch & sync!)
  {
    constexpr int64_t B = 8, D = 8, M = 8, Nk = 16, Nv = 48, Hd = 128;
    constexpr int64_t QkvDim = (2 * Nk + Nv) * Hd;
    constexpr int64_t RepStride = 2 * Hd + 16;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<float> nea(Nv), dtb(Nv), st(2 * B * Nv * Hd * Hd);
    for (auto &a : nea) a = -std::exp(dist(rng));
    for (auto &a : dtb) a = dist(rng);
    for (auto &a : st) a = dist(rng) * 0.25F;
    auto st_bf = to_bf16_vec(st);
    std::vector<uint16_t> rep_zero(B * Nv * (M - 1) * RepStride, 0);

    auto st_ver  = (op::load_from_buffer(reinterpret_cast<Buffer>(st_bf.data()), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");
    auto rep_ver = (op::load_from_buffer(reinterpret_cast<Buffer>(rep_zero.data()), {B, Nv, M - 1, RepStride}, DType::BF16) | to_device(backend)).set_name("rep");

    auto qkv1   = op::create_input({D, QkvDim}, DType::BF16).set_name("qkv");
    auto ba1    = op::create_input({D, 2 * Nv}, DType::BF16).set_name("ba");
    auto nea_in = op::create_input({Nv}, DType::FP32).set_name("nea");
    auto dtb_in = op::create_input({Nv}, DType::FP32).set_name("dtb");
    auto st_in  = op::create_input({2 * B, Nv, Hd, Hd}, DType::BF16).set_name("st");
    auto rep_in = op::create_input({B, Nv, M - 1, RepStride}, DType::BF16).set_name("rep");
    auto l_in   = op::create_input({D}, DType::INT32).set_name("l");
    auto i_in   = op::create_input({D}, DType::INT32).set_name("i");
    auto g_dec  = backend.build(Graph({(op::gdn_decode_fused950(scale, Nk, Nv, Hd, 1e-6F)(qkv1, ba1, nea_in, dtb_in, st_in, l_in, i_in) | op::cast(DType::FP32)).set_name("out")}).set_name("ref_dec8"));
    g_dec.compile(); g_dec.load();

    auto qkv3  = op::create_input({D, M, QkvDim}, DType::BF16).set_name("qkv");
    auto ba3   = op::create_input({D, M, 2 * Nv}, DType::BF16).set_name("ba");
    auto is_in = op::create_input({D}, DType::INT32).set_name("is");
    auto os_in = op::create_input({D}, DType::INT32).set_name("os");
    auto rc_in = op::create_input({D}, DType::INT32).set_name("rc");
    auto g_ver = backend.build(Graph({(op::gdn_verify_fused950(scale, Nk, Nv, Hd, B, 1e-6F)(qkv3, ba3, nea_in, dtb_in, st_in, rep_in, is_in, os_in, rc_in) | op::cast(DType::FP32)).set_name("out")}).set_name("ver_gdn8"));
    g_ver.compile(); g_ver.load();

    auto rd_st = backend.build(Graph({(op::create_input({2 * B, Nv, Hd, Hd}, DType::BF16).set_name("st") | op::cast(DType::FP32)).set_name("s")}).set_name("rd_gdnv8"));
    rd_st.compile(); rd_st.load();

    int32_t banks[D]    = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t rep_lens[D] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int32_t acc_plan[4][D] = {
      {3, 1, 5, 7, 2, 4, 6, 8},
      {1, 6, 3, 2, 7, 5, 4, 1},
      {7, 4, 8, 3, 1, 6, 2, 5},
      {8, 8, 8, 8, 8, 8, 8, 8},
    };
    std::vector<uint16_t> ref_state_cur = st_bf;
    float max_o = 0.0F, max_s_act = 0.0F;
    const int64_t slot_n = Nv * Hd * Hd;

    for (int step = 0; step < 4; ++step) {
      std::vector<float> qkv(D * M * QkvDim), ba(D * M * 2 * Nv);
      for (auto &a : qkv) a = dist(rng);
      for (auto &a : ba) a = dist(rng);
      auto qkv_bf = to_bf16_vec(qkv), ba_bf = to_bf16_vec(ba);

      auto st_ref_step = (op::load_from_buffer(reinterpret_cast<Buffer>(ref_state_cur.data()), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st");
      std::vector<int32_t> dec_lens(D, 1), dec_idx(D);
      for (int64_t d = 0; d < D; ++d) dec_idx[d] = int32_t(d);
      std::vector<float>   ref_out(D * M * Nv * Hd, 0.0F);
      std::vector<std::vector<float>> ref_snaps(M);
      for (int64_t m = 0; m < M; ++m) {
        std::vector<uint16_t> qkv_m(D * QkvDim), ba_m(D * 2 * Nv);
        for (int64_t d = 0; d < D; ++d) {
          std::copy_n(&qkv_bf[(d * M + m) * QkvDim], QkvDim, &qkv_m[d * QkvDim]);
          std::copy_n(&ba_bf[(d * M + m) * 2 * Nv], 2 * Nv, &ba_m[d * 2 * Nv]);
        }
        auto rr = g_dec.run({
          op::load_from_buffer(reinterpret_cast<Buffer>(qkv_m.data()), {D, QkvDim}, DType::BF16).set_name("qkv"),
          op::load_from_buffer(reinterpret_cast<Buffer>(ba_m.data()), {D, 2 * Nv}, DType::BF16).set_name("ba"),
          op::load_from_vector(std::vector<float>(nea), {Nv}).set_name("nea"),
          op::load_from_vector(std::vector<float>(dtb), {Nv}).set_name("dtb"),
          st_ref_step,
          op::load_from_vector(std::vector<int32_t>(dec_lens), {D}).set_name("l"),
          op::load_from_vector(std::vector<int32_t>(dec_idx), {D}).set_name("i"),
        });
        const auto *ro = reinterpret_cast<const float *>(rr.get("out").get_data());
        for (int64_t d = 0; d < D; ++d)
          std::copy_n(&ro[d * Nv * Hd], Nv * Hd, &ref_out[(d * M + m) * Nv * Hd]);
        auto sr = rd_st.run({st_ref_step});
        const auto *sp = reinterpret_cast<const float *>(sr.get("s").get_data());
        ref_snaps[m].assign(sp, sp + 2 * B * slot_n);
      }

      std::vector<int32_t> in_slots(D), out_slots(D), rep_cnts(D);
      for (int64_t d = 0; d < D; ++d) {
        in_slots[d]  = banks[d] * int32_t(B) + int32_t(d);
        out_slots[d] = (1 - banks[d]) * int32_t(B) + int32_t(d);
        rep_cnts[d]  = rep_lens[d];
      }
      auto vr = g_ver.run({
        op::load_from_buffer(reinterpret_cast<Buffer>(qkv_bf.data()), {D, M, QkvDim}, DType::BF16).set_name("qkv"),
        op::load_from_buffer(reinterpret_cast<Buffer>(ba_bf.data()), {D, M, 2 * Nv}, DType::BF16).set_name("ba"),
        op::load_from_vector(std::vector<float>(nea), {Nv}).set_name("nea"),
        op::load_from_vector(std::vector<float>(dtb), {Nv}).set_name("dtb"),
        st_ver,
        rep_ver,
        op::load_from_vector(std::vector<int32_t>(in_slots), {D}).set_name("is"),
        op::load_from_vector(std::vector<int32_t>(out_slots), {D}).set_name("os"),
        op::load_from_vector(std::vector<int32_t>(rep_cnts), {D}).set_name("rc"),
      });
      auto sv = rd_st.run({st_ver});
      const auto *vo = reinterpret_cast<const float *>(vr.get("out").get_data());
      const auto *vs = reinterpret_cast<const float *>(sv.get("s").get_data());
      for (int64_t i = 0; i < D * M * Nv * Hd; ++i)
        max_o = std::max(max_o, std::fabs(vo[i] - ref_out[i]));
      for (int64_t d = 0; d < D; ++d) {
        int64_t ref_sl = d, ver_sl = out_slots[d];
        for (int64_t j = 0; j < slot_n; ++j)
          max_s_act = std::max(max_s_act, std::fabs(vs[ver_sl * slot_n + j] - ref_snaps[M - 1][ref_sl * slot_n + j]));
      }

      for (int64_t d = 0; d < D; ++d) {
        const int a = acc_plan[step][d];
        std::vector<float> sl_f32(&ref_snaps[a - 1][d * slot_n], &ref_snaps[a - 1][(d + 1) * slot_n]);
        auto sl_bf = to_bf16_vec(sl_f32);
        std::copy_n(sl_bf.data(), slot_n, &ref_state_cur[d * slot_n]);
        if (a == M) {
          banks[d] ^= 1;
          rep_lens[d] = 0;
        } else {
          rep_lens[d] = a;
        }
      }
    }
    std::cout << "[GdnVerifyFused950 Lazy-Commit 4-Step M=8 D=8] max_out_err=" << max_o
              << " max_final_state_err=" << max_s_act << "\n";
    if (max_o > 0.025F || max_s_act > 0.025F) {
      std::cerr << "FAIL: GdnVerifyFused950 M=8 D=8 accuracy mismatch!\n";
      std::_Exit(1);
    }
  }

  // 10. Speed benchmark: GdnVerifyFused950 Lazy-Commit (M=8) at D=1, 8, 32, 64 (DSpark2 ~25% r=0, 75% r=1..7)
  for (int64_t D : {int64_t{1}, int64_t{8}, int64_t{32}, int64_t{64}}) {
    constexpr int64_t B = 64, M = 8, Nk = 16, Nv = 48, Hd = 128, L = 8;
    constexpr int64_t QkvDim = (2 * Nk + Nv) * Hd;
    constexpr int64_t RepStride = 2 * Hd + 16;
    const float scale = 1.0F / std::sqrt(static_cast<float>(Hd));
    auto qkv_in = op::create_input({D, M, QkvDim}, DType::BF16).set_name("qkv");
    auto ba_in  = op::create_input({D, M, 2 * Nv}, DType::BF16).set_name("ba");
    auto nea_in = op::create_input({Nv}, DType::FP32).set_name("nea");
    auto dtb_in = op::create_input({Nv}, DType::FP32).set_name("dtb");
    auto st_in  = op::create_input({2 * B, Nv, Hd, Hd}, DType::BF16).set_name("st");
    auto rep_in = op::create_input({B, Nv, M - 1, RepStride}, DType::BF16).set_name("rep");
    auto is_in  = op::create_input({D}, DType::INT32).set_name("is");
    auto os_in  = op::create_input({D}, DType::INT32).set_name("os");
    auto rc_in  = op::create_input({D}, DType::INT32).set_name("rc");
    std::optional<Tensor> acc;
    for (int64_t k = 0; k < L; ++k) {
      auto o = op::gdn_verify_fused950(scale, Nk, Nv, Hd, B, 1e-6F)(
        qkv_in, ba_in, nea_in, dtb_in, st_in, rep_in, is_in, os_in, rc_in);
      auto s1 = o | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}});
      acc = acc ? op::add(*acc, s1) : s1;
    }
    auto g = backend.build(Graph({acc->set_name("s1")}).set_name("bench_gdnv8_" + std::to_string(D)));
    g.compile(); g.load();
    std::vector<uint8_t> z_qkv(D * M * QkvDim * 2, 0), z_ba(D * M * 2 * Nv * 2, 0),
      z_st(2 * B * Nv * Hd * Hd * 2, 0), z_rep(B * Nv * (M - 1) * RepStride * 2, 0);
    std::vector<float> z_f(Nv, -0.1F);
    std::vector<int32_t> is_v(D), os_v(D), rc_v(D);
    for (int64_t j = 0; j < D; ++j) {
      is_v[j] = int32_t(j);
      os_v[j] = int32_t(B + j);
      rc_v[j] = (j % 4 == 0) ? 0 : int32_t(1 + (j % 7));
    }
    TensorList ins{
      (op::load_from_buffer(z_qkv.data(), {D, M, QkvDim}, DType::BF16) | to_device(backend)).set_name("qkv"),
      (op::load_from_buffer(z_ba.data(), {D, M, 2 * Nv}, DType::BF16) | to_device(backend)).set_name("ba"),
      (op::load_from_vector(std::vector<float>(z_f), {Nv}) | to_device(backend)).set_name("nea"),
      (op::load_from_vector(std::vector<float>(z_f), {Nv}) | to_device(backend)).set_name("dtb"),
      (op::load_from_buffer(z_st.data(), {2 * B, Nv, Hd, Hd}, DType::BF16) | to_device(backend)).set_name("st"),
      (op::load_from_buffer(z_rep.data(), {B, Nv, M - 1, RepStride}, DType::BF16) | to_device(backend)).set_name("rep"),
      (op::load_from_vector(std::vector<int32_t>(is_v), {D}) | to_device(backend)).set_name("is"),
      (op::load_from_vector(std::vector<int32_t>(os_v), {D}) | to_device(backend)).set_name("os"),
      (op::load_from_vector(std::vector<int32_t>(rc_v), {D}) | to_device(backend)).set_name("rc"),
    };
    for (int w = 0; w < 3; ++w) g.run(ins);
    int iters = 15;
    auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < iters; ++w) g.run(ins);
    double us_per_layer = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (iters * L);
    std::cout << "[Bench GdnVerifyFused950 Lazy(25/75) M=8 D=" << D << "] " << us_per_layer
              << " us/L (" << (us_per_layer * 48.0 / 1000.0) << " ms/48L)\n";
  }

  // 11. Accuracy & Speed test: AddArgMax950 (DSpark2 fused Slice+Add+ArgMax)
  for (int64_t D : {int64_t{1}, int64_t{8}, int64_t{16}, int64_t{32}, int64_t{64}}) {
    constexpr int64_t G = 7, V = 248320, StepIdx = 3;
    auto base_in = op::create_input({G, D, V}, DType::BF16).set_name("base");
    auto bias_in = op::create_input({D, V}, DType::BF16).set_name("bias");
    auto out_t   = op::add_argmax950(StepIdx)(base_in, bias_in).set_name("idx");
    auto g = backend.build(Graph({out_t}).set_name("test_aam_" + std::to_string(D)));
    g.compile(); g.load();

    std::mt19937 rng(950 + int(D));
    std::uniform_real_distribution<float> dist(-3.0F, 3.0F);
    std::vector<uint16_t> base_bf(G * D * V, 0), bias_bf(D * V, 0);
    auto f2bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U); };
    auto bf2f = [](uint16_t b) { uint32_t u = uint32_t(b) << 16U; float f; std::memcpy(&f, &u, 4); return f; };
    std::vector<int64_t> ref_idx(D, 0);
    for (int64_t d = 0; d < D; ++d) {
      float best = -1e30F;
      int64_t bi = 0;
      for (int64_t v = 0; v < V; ++v) {
        uint16_t a = f2bf(dist(rng)), b = f2bf(dist(rng));
        base_bf[(StepIdx * D + d) * V + v] = a;
        bias_bf[d * V + v]                 = b;
        float s = bf2f(a) + bf2f(b);
        if (s > best) { best = s; bi = v; }
      }
      ref_idx[d] = bi;
    }
    auto base_dev = (op::load_from_buffer(reinterpret_cast<Buffer>(base_bf.data()), {G, D, V}, DType::BF16) | to_device(backend)).set_name("base");
    auto bias_dev = (op::load_from_buffer(reinterpret_cast<Buffer>(bias_bf.data()), {D, V}, DType::BF16) | to_device(backend)).set_name("bias");
    TensorList aam_ins{base_dev, bias_dev};
    auto res = g.run(aam_ins);
    const auto *got = reinterpret_cast<const int64_t *>(res.get("idx").get_data());
    for (int64_t d = 0; d < D; ++d) {
      if (got[d] != ref_idx[d]) {
        std::cerr << "FAIL: AddArgMax950 D=" << D << " row=" << d
                  << " got=" << got[d] << " ref=" << ref_idx[d] << "\n";
        std::_Exit(1);
      }
    }
    // Speed benchmark (7 consecutive steps chained in one graph)
    std::optional<Tensor> acc;
    for (int64_t s = 0; s < G; ++s) {
      auto o = op::add_argmax950(s)(base_in, bias_in);
      acc = acc ? op::add(*acc, o) : o;
    }
    auto gb = backend.build(Graph({acc->set_name("sum")}).set_name("bench_aam_" + std::to_string(D)));
    gb.compile(); gb.load();
    for (int w = 0; w < 5; ++w) gb.run(aam_ins);
    int iters = 30;
    auto t0 = std::chrono::steady_clock::now();
    for (int w = 0; w < iters; ++w) gb.run(aam_ins);
    double us_7 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::cout << "[AddArgMax950 D=" << D << " V=" << V << "] EXACT MATCH | 7 steps=" << us_7
              << " us (" << (us_7 / G) << " us/step)\n";
  }

  std::cout << "ALL CUSTOM ASCEND 950 OP TESTS PASSED!\n";
  std::_Exit(0);
}
