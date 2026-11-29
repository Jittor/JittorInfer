#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/chunk_gated_delta_rule.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/select.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace forch;

namespace {

// Pure FP32 reference for Gated Delta Rule:
//   S = S * exp(g[t, h])
//   v_hat = S @ k[t, h_k]     (S is [Dv, Dk], k is [Dk])
//   delta = beta[t, h] * (v[t, h] - v_hat)
//   S = S + outer(delta, k[t, h_k])
//   out[t, h] = scale * (S @ q[t, h_k])
void cpu_gdr_ref(int64_t B, int64_t Nk, int64_t Nv, int64_t Dk, int64_t Dv,
  float scale, const std::vector<float> &q, const std::vector<float> &k,
  const std::vector<float> &v, const std::vector<float> &beta,
  const std::vector<float> &g, const std::vector<float> &init_state,
  const std::vector<int32_t> &lens, std::vector<float> &out,
  std::vector<float> &final_state) {
  final_state = init_state;
  const int64_t rep = Nv / Nk;
  int64_t       pos = 0;
  for (int64_t b = 0; b < B; ++b) {
    for (int32_t s = 0; s < lens[b]; ++s, ++pos) {
      for (int64_t hv = 0; hv < Nv; ++hv) {
        const int64_t hk = hv / rep;
        const float   bt = beta[pos * Nv + hv];
        const float   gt = std::exp(g[pos * Nv + hv]);
        const float  *qp = &q[(pos * Nk + hk) * Dk];
        const float  *kp = &k[(pos * Nk + hk) * Dk];
        const float  *vp = &v[(pos * Nv + hv) * Dv];
        float        *sp = &final_state[((b * Nv + hv) * Dv) * Dk];
        float        *op = &out[(pos * Nv + hv) * Dv];
        for (int64_t i = 0; i < Dv; ++i) {
          float *row = sp + i * Dk;
          float  dot = 0.0F;
          for (int64_t j = 0; j < Dk; ++j) {
            row[j] *= gt;
            dot += row[j] * kp[j];
          }
          const float delta = bt * (vp[i] - dot);
          float       o_val = 0.0F;
          for (int64_t j = 0; j < Dk; ++j) {
            row[j] += delta * kp[j];
            o_val += row[j] * qp[j];
          }
          op[i] = scale * o_val;
        }
      }
    }
  }
}

} // namespace

int main() {
  // Use exact Qwen3.8-27B head dims: Nk=16, Nv=48, Dk=128, Dv=128!
  // Test mixed batch with trailing padding (sum=196 < T=256) and empty slot (len=0).
  constexpr int64_t T = 256, B = 4, Nk = 16, Nv = 48, Dk = 128, Dv = 128;
  const float       scale = 1.0F / std::sqrt(static_cast<float>(Dk));
  const std::vector<int32_t> lens = {130, 0, 1, 65}; // sum=196 < T=256

  std::mt19937                          rng(1234);
  std::uniform_real_distribution<float> dist(-0.2F, 0.2F);
  std::uniform_real_distribution<float> bdist(0.05F, 0.5F);
  std::uniform_real_distribution<float> gdist(-0.5F, -0.01F);

  std::vector<float> q(T * Nk * Dk), k(T * Nk * Dk), v(T * Nv * Dv);
  std::vector<float> beta(T * Nv), g(T * Nv), init_state(B * Nv * Dv * Dk);
  for (auto &x : q) x = dist(rng);
  for (auto &x : k) x = dist(rng);
  for (auto &x : v) x = dist(rng);
  // L2-normalize q and k per head so state stays well-conditioned (like Qwen3.5)
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t h = 0; h < Nk; ++h) {
      float sq = 1e-6F, sk = 1e-6F;
      for (int64_t d = 0; d < Dk; ++d) {
        float qv = q[(t * Nk + h) * Dk + d];
        float kv = k[(t * Nk + h) * Dk + d];
        sq += qv * qv;
        sk += kv * kv;
      }
      float iq = 1.0F / std::sqrt(sq), ik = 1.0F / std::sqrt(sk);
      for (int64_t d = 0; d < Dk; ++d) {
        q[(t * Nk + h) * Dk + d] *= iq;
        k[(t * Nk + h) * Dk + d] *= ik;
      }
    }
  }
  for (auto &x : beta) x = bdist(rng);
  for (auto &x : g) x = gdist(rng);
  for (auto &x : init_state) x = dist(rng) * 0.5F;

  std::vector<float> ref_out(T * Nv * Dv, 0.0F), ref_state;
  cpu_gdr_ref(B, Nk, Nv, Dk, Dv, scale, q, k, v, beta, g, init_state, lens,
    ref_out, ref_state);

  GEBackend backend(AscendDevice::from_env());

  auto q_in  = op::create_input({T, Nk, Dk}, DType::FP32).set_name("q");
  auto k_in  = op::create_input({T, Nk, Dk}, DType::FP32).set_name("k");
  auto v_in  = op::create_input({T, Nv, Dv}, DType::FP32).set_name("v");
  auto b_in  = op::create_input({T, Nv}, DType::FP32).set_name("beta");
  auto s_in  = op::create_input({B, Nv, Dv, Dk}, DType::FP32).set_name("state");
  auto l_in  = op::create_input({B}, DType::INT32).set_name("lens");
  auto g_in  = op::create_input({T, Nv}, DType::FP32).set_name("g");
  auto a_in  = op::create_input({B, 1, 1, 1}, DType::BOOL).set_name("active");

  auto s_bf = s_in | op::cast(DType::BF16);
  auto cgdr = op::chunk_gated_delta_rule(scale, true)(q_in | op::cast(DType::BF16),
    k_in | op::cast(DType::BF16), v_in | op::cast(DType::BF16),
    b_in | op::cast(DType::BF16), s_bf, l_in, g_in);
  auto final_s = op::select()(a_in, cgdr.final_state, s_bf);

  auto out_f32   = (cgdr.out | op::cast(DType::FP32)).set_name("out");
  auto state_f32 = (final_s | op::cast(DType::FP32)).set_name("final_state");

  Graph graph_ir({out_f32, state_f32});
  graph_ir.set_name("test_cgdr");
  auto compiled = backend.build(
    graph_ir, {.precision_mode = GEBackend::GEBuildOptions::PrecisionMode::Origin});
  compiled.compile();
  compiled.load();

  uint8_t active_bytes[B] = {1, 0, 1, 1};
  TensorList inputs = {
    op::load_from_vector(std::vector<float>(q), {T, Nk, Dk}).set_name("q"),
    op::load_from_vector(std::vector<float>(k), {T, Nk, Dk}).set_name("k"),
    op::load_from_vector(std::vector<float>(v), {T, Nv, Dv}).set_name("v"),
    op::load_from_vector(std::vector<float>(beta), {T, Nv}).set_name("beta"),
    op::load_from_vector(std::vector<float>(init_state), {B, Nv, Dv, Dk}).set_name("state"),
    op::load_from_vector(std::vector<int32_t>(lens), {B}).set_name("lens"),
    op::load_from_vector(std::vector<float>(g), {T, Nv}).set_name("g"),
    op::load_from_buffer(active_bytes, {B, 1, 1, 1}, DType::BOOL).set_name("active"),
  };

  auto outs = compiled.run(inputs);
  // Warmup + time 20 runs
  for (int i = 0; i < 3; ++i) outs = compiled.run(inputs);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 20; ++i) outs = compiled.run(inputs);
  double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0)
                .count()
    / 20.0;

  const auto *got_out   = reinterpret_cast<const float *>(outs.get("out").get_data());
  const auto *got_state = reinterpret_cast<const float *>(outs.get("final_state").get_data());

  // Check active rows [0, 196)
  float max_out_err = 0.0F;
  for (int64_t i = 0; i < 196 * Nv * Dv; ++i) {
    max_out_err = std::max(max_out_err, std::fabs(got_out[i] - ref_out[i]));
  }
  float max_state_err[B] = {0, 0, 0, 0};
  const int64_t slot_elems = Nv * Dv * Dk;
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t i = 0; i < slot_elems; ++i) {
      max_state_err[b] = std::max(max_state_err[b],
        std::fabs(got_state[b * slot_elems + i] - ref_state[b * slot_elems + i]));
    }
  }
  std::cout << "[CGDR] PASS! avg_ms=" << ms
            << " max_out_err=" << max_out_err
            << " state_err=[" << max_state_err[0] << ", " << max_state_err[1]
            << ", " << max_state_err[2] << ", " << max_state_err[3] << "]\n";
  if (max_out_err > 0.05F || max_state_err[0] > 0.05F || max_state_err[1] > 0.01F
    || max_state_err[2] > 0.05F || max_state_err[3] > 0.05F) {
    std::cerr << "[CGDR] ACCURACY CHECK FAILED!\n";
    std::_Exit(1);
  }
  std::_Exit(0);
}
