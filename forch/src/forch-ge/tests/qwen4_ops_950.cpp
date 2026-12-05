#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/custom_ops_950.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mxfp8_ops.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using namespace forch;

namespace {

uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  u += 0x7FFFU + ((u >> 16U) & 1U);
  return static_cast<uint16_t>(u >> 16U);
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16U;
  float    f = 0.0F;
  std::memcpy(&f, &u, 4);
  return f;
}

std::vector<uint16_t> to_bf16(const std::vector<float> &v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
  return out;
}

} // namespace

int main() {
  GEBackend backend(AscendDevice::from_env());
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);

  // 1. Test PleGatherFp8950 + upload_device_const_chunked
  {
    constexpr int64_t N = 65536, D = 128, T = 32, H_ng = 16;
    std::vector<uint8_t> table(static_cast<size_t>(N * D));
    for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);

    std::vector<uint16_t> lut(256);
    for (int i = 0; i < 256; ++i) lut[static_cast<size_t>(i)] = f32_to_bf16((i - 128) * 0.005F);

    std::vector<int64_t> idx(static_cast<size_t>(T * H_ng));
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int64_t>((i * 997 + 13) % N);

    auto table_ref = backend.upload_device_const_chunked(
      table.size(), {N, D}, DType::FP8_E4M3,
      [&](const auto &write_chunk) {
        write_chunk(0, table.data(), table.size() / 2);
        write_chunk(table.size() / 2, table.data() + table.size() / 2, table.size() / 2);
      });
    auto lut_ref = backend.upload_device_const(lut.data(), lut.size() * 2, {256}, DType::BF16);
    auto in_idx  = op::create_input({T, H_ng}, DType::INT64).set_name("idx");
    auto out_bf  = op::ple_gather_fp8950()(table_ref, in_idx, lut_ref);
    auto out_f32 = (out_bf | op::cast(DType::FP32)).set_name("out");
    auto g = backend.build(Graph(TensorList{out_f32}).set_name("test_ple_gather"));
    g.compile(); g.load();

    auto res = g.run({op::load_from_vector(std::vector<int64_t>(idx), {T, H_ng}).set_name("idx")});
    const float *got = reinterpret_cast<const float *>(res.get("out").get_data());
    float max_err = 0.0F;
    for (int64_t i = 0; i < T * H_ng; ++i) {
      int64_t row = idx[static_cast<size_t>(i)];
      for (int64_t d = 0; d < D; ++d) {
        float ref = bf16_to_f32(lut[table[static_cast<size_t>(row * D + d)]]);
        max_err = std::max(max_err, std::fabs(got[i * D + d] - ref));
      }
    }
    std::cout << "[PleGatherFp8950 T=" << T << "] max_err=" << max_err << "\n";
    if (max_err > 1e-6F) { std::cerr << "FAIL PleGatherFp8950!\n"; std::_Exit(1); }
  }

  // 2. Test HcMixPost950 (T=1 and T=32, hc=4, H=2048)
  for (int64_t T : {int64_t{1}, int64_t{32}}) {
    constexpr int64_t HC = 4, H = 2048;
    std::vector<float> wf(static_cast<size_t>(T * HC * H)), hf(static_cast<size_t>(T * HC * H));
    for (auto &v : wf) v = dist(rng);
    for (auto &v : hf) v = dist(rng);
    auto wbf = to_bf16(wf), hbf = to_bf16(hf);

    std::vector<float> ref(static_cast<size_t>(T * H), 0.0F);
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t j = 0; j < H; ++j) {
        float acc = 0.0F;
        for (int64_t c = 0; c < HC; ++c) {
          float w = bf16_to_f32(wbf[static_cast<size_t>((t * HC + c) * H + j)]);
          float h = bf16_to_f32(hbf[static_cast<size_t>((t * HC + c) * H + j)]);
          acc += (1.0F / (1.0F + std::exp(-w))) * h;
        }
        ref[static_cast<size_t>(t * H + j)] = acc * 0.25F;
      }
    }

    auto wi = op::create_input({T, HC * H}, DType::BF16).set_name("w");
    auto hi = op::create_input({T, HC * H}, DType::BF16).set_name("h");
    auto yo = (op::hc_mix_post950(HC, H)(wi, hi) | op::cast(DType::FP32)).set_name("y");
    auto g = backend.build(Graph({yo}).set_name("test_hc_mix_" + std::to_string(T)));
    g.compile(); g.load();

    auto wd = (op::load_from_buffer(reinterpret_cast<Buffer>(wbf.data()), {T, HC * H}, DType::BF16) | to_device(backend)).set_name("w");
    auto hd = (op::load_from_buffer(reinterpret_cast<Buffer>(hbf.data()), {T, HC * H}, DType::BF16) | to_device(backend)).set_name("h");
    auto res = g.run(TensorList{wd, hd});
    const float *got = reinterpret_cast<const float *>(res.get("y").get_data());
    float max_err = 0.0F;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
    std::cout << "[HcMixPost950 T=" << T << "] max_err=" << max_err << "\n";
    if (max_err > 0.02F) { std::cerr << "FAIL HcMixPost950!\n"; std::_Exit(1); }
  }

  // 3. Test HcCombineNorm950 (T=1 and T=32, emit_norm=1)
  for (int64_t T : {int64_t{1}, int64_t{32}}) {
    constexpr int64_t HC = 4, H = 2048;
    constexpr float EPS = 1e-6F;
    std::vector<float> bf(static_cast<size_t>(T * H)), rf(static_cast<size_t>(T * HC * H));
    std::vector<float> inf(static_cast<size_t>(T * HC)), wf(static_cast<size_t>(HC * H));
    for (auto &v : bf) v = dist(rng);
    for (auto &v : rf) v = dist(rng);
    for (auto &v : inf) v = dist(rng) * 0.5F;
    for (auto &v : wf) v = 1.0F + dist(rng) * 0.2F;
    auto bbf = to_bf16(bf), rbf = to_bf16(rf), inbf = to_bf16(inf), wbf = to_bf16(wf);

    std::vector<float> ref_r(static_cast<size_t>(T * HC * H)), ref_n(static_cast<size_t>(T * HC * H));
    for (int64_t t = 0; t < T; ++t) {
      for (int64_t c = 0; c < HC; ++c) {
        float inj = bf16_to_f32(inbf[static_cast<size_t>(t * HC + c)]);
        float gv  = 2.0F / (1.0F + std::exp(-inj));
        float ssq = 0.0F;
        for (int64_t j = 0; j < H; ++j) {
          float rv = bf16_to_f32(rbf[static_cast<size_t>((t * HC + c) * H + j)]);
          float bv = bf16_to_f32(bbf[static_cast<size_t>(t * H + j)]);
          float nr = bf16_to_f32(f32_to_bf16(rv + gv * bv));
          ref_r[static_cast<size_t>((t * HC + c) * H + j)] = nr;
          ssq += nr * nr;
        }
        float inv_rms = 1.0F / std::sqrt(ssq / float(H) + EPS);
        for (int64_t j = 0; j < H; ++j) {
          float nr = ref_r[static_cast<size_t>((t * HC + c) * H + j)];
          float wv = bf16_to_f32(wbf[static_cast<size_t>(c * H + j)]);
          ref_n[static_cast<size_t>((t * HC + c) * H + j)] = bf16_to_f32(f32_to_bf16(nr * inv_rms * wv));
        }
      }
    }

    auto bi  = op::create_input({T, H}, DType::BF16).set_name("b");
    auto ri  = op::create_input({T, HC * H}, DType::BF16).set_name("r");
    auto ini = op::create_input({T, HC}, DType::BF16).set_name("in");
    auto wi  = op::create_input({HC * H}, DType::BF16).set_name("w");
    auto out = op::hc_combine_norm950(HC, H, EPS, 1)(bi, ri, ini, wi);
    auto orf = (out.new_residual | op::cast(DType::FP32)).set_name("nr");
    auto onf = (out.next_h_norm | op::cast(DType::FP32)).set_name("nh");
    auto g = backend.build(Graph({orf, onf}).set_name("test_hc_comb_" + std::to_string(T)));
    g.compile(); g.load();

    auto bd  = (op::load_from_buffer(reinterpret_cast<Buffer>(bbf.data()), {T, H}, DType::BF16) | to_device(backend)).set_name("b");
    auto rd  = (op::load_from_buffer(reinterpret_cast<Buffer>(rbf.data()), {T, HC * H}, DType::BF16) | to_device(backend)).set_name("r");
    auto ind = (op::load_from_buffer(reinterpret_cast<Buffer>(inbf.data()), {T, HC}, DType::BF16) | to_device(backend)).set_name("in");
    auto wd  = (op::load_from_buffer(reinterpret_cast<Buffer>(wbf.data()), {HC * H}, DType::BF16) | to_device(backend)).set_name("w");
    auto res = g.run(TensorList{bd, rd, ind, wd});
    const float *gr = reinterpret_cast<const float *>(res.get("nr").get_data());
    const float *gn = reinterpret_cast<const float *>(res.get("nh").get_data());
    float er = 0.0F, en = 0.0F;
    for (size_t i = 0; i < ref_r.size(); ++i) {
      er = std::max(er, std::fabs(gr[i] - ref_r[i]));
      en = std::max(en, std::fabs(gn[i] - ref_n[i]));
    }
    std::cout << "[HcCombineNorm950 T=" << T << "] max_res_err=" << er << " max_norm_err=" << en << "\n";
    if (er > 0.03F || en > 0.05F) { std::cerr << "FAIL HcCombineNorm950!\n"; std::_Exit(1); }
  }

  // 4. Test RmsNormGatedMxQuant950 with gate_type=1 (sigmoid)
  {
    constexpr int64_t T = 4, NV = 32, HD = 128;
    std::vector<float> xf(T * NV * HD), zf(T * NV * HD), wf(HD);
    for (auto &v : xf) v = dist(rng);
    for (auto &v : zf) v = dist(rng);
    for (auto &v : wf) v = 0.9F + 0.1F * dist(rng);
    auto xbf = to_bf16(xf), zbf = to_bf16(zf), wbf = to_bf16(wf);

    auto xi = op::create_input({T, NV, HD}, DType::BF16).set_name("x");
    auto zi = op::create_input({T, NV, HD}, DType::BF16).set_name("z");
    auto wi = op::create_input({HD}, DType::BF16).set_name("w");
    auto q  = op::rms_norm_gated_mx_quant950(1e-6F, /*gate_type=*/1)(xi, zi, wi);
    auto yf = (q.y | op::cast(DType::FP32)).set_name("y");
    auto sf = q.mxscale.set_name("s");
    auto g  = backend.build(Graph({yf, sf}).set_name("test_rmsnorm_sig_mx"));
    g.compile(); g.load();

    auto xd = (op::load_from_buffer(reinterpret_cast<Buffer>(xbf.data()), {T, NV, HD}, DType::BF16) | to_device(backend)).set_name("x");
    auto zd = (op::load_from_buffer(reinterpret_cast<Buffer>(zbf.data()), {T, NV, HD}, DType::BF16) | to_device(backend)).set_name("z");
    auto wd = (op::load_from_buffer(reinterpret_cast<Buffer>(wbf.data()), {HD}, DType::BF16) | to_device(backend)).set_name("w");
    auto res = g.run(TensorList{xd, zd, wd});
    const float   *gy = reinterpret_cast<const float *>(res.get("y").get_data());
    const uint8_t *gs = reinterpret_cast<const uint8_t *>(res.get("s").get_data());
    float max_err = 0.0F;
    for (int64_t r = 0; r < T * NV; ++r) {
      float ssq = 0.0F;
      for (int64_t j = 0; j < HD; ++j) {
        float xv = bf16_to_f32(xbf[static_cast<size_t>(r * HD + j)]);
        ssq += xv * xv;
      }
      float inv_rms = 1.0F / std::sqrt(ssq / float(HD) + 1e-6F);
      for (int64_t j = 0; j < HD; ++j) {
        float xv = bf16_to_f32(xbf[static_cast<size_t>(r * HD + j)]);
        float zv = bf16_to_f32(zbf[static_cast<size_t>(r * HD + j)]);
        float wv = bf16_to_f32(wbf[static_cast<size_t>(j)]);
        float ref = xv * inv_rms * wv * (1.0F / (1.0F + std::exp(-zv)));
        uint8_t e8 = gs[r * 4 + j / 32];
        float sc = (e8 == 0) ? 0.0F : std::ldexp(1.0F, int(e8) - 127);
        float dq = gy[r * HD + j] * sc;
        max_err = std::max(max_err, std::fabs(dq - ref));
      }
    }
    std::cout << "[RmsNormGatedMxQuant950 sigmoid] max_dq_err=" << max_err << "\n";
    if (max_err > 0.25F) { std::cerr << "FAIL RmsNormGatedMxQuant950 sigmoid!\n"; std::_Exit(1); }
  }

  std::cout << "All Qwen4 950 custom ops passed!\n";
  std::_Exit(0);
}
