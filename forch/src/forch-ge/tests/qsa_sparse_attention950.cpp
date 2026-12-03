#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/custom_ops_950.hpp"
#include "forch/ops/input.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace forch;

namespace {

constexpr int64_t kD = 256;

uint16_t f32_to_bf16(float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
    return static_cast<uint16_t>((bits >> 16U) | 0x0040U); // quiet NaN
  }
  return static_cast<uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
}

float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16U;
  float v = 0.0f;
  std::memcpy(&v, &bits, 4);
  return v;
}

std::vector<uint16_t> to_bf16_vec(const std::vector<float> &v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
  return out;
}

// Independent CPU FP64 oracle matching SGLang's test_qsa_sparse_attention.py
// (computes in FP64 on the exact BF16-rounded Q/K/V values, then rounds to BF16).
std::vector<float> qsa_cpu_fp64_oracle(const std::vector<uint16_t> &q_bf,
                                       const std::vector<uint16_t> &k_bf,
                                       const std::vector<uint16_t> &v_bf,
                                       const std::vector<int32_t> &slots,
                                       int64_t R, int64_t Hq, int64_t Hkv,
                                       int64_t S, double scale) {
  const int64_t group = Hq / Hkv;
  std::vector<float> out(static_cast<size_t>(R * Hq * kD), 0.0f);
  std::vector<double> scores(static_cast<size_t>(S));

  for (int64_t r = 0; r < R; ++r) {
    for (int64_t h = 0; h < Hq; ++h) {
      int64_t kvh = h / group;
      const uint16_t *q_ptr = &q_bf[static_cast<size_t>((r * Hq + h) * kD)];
      double max_s = -std::numeric_limits<double>::infinity();
      bool any_valid = false;
      for (int64_t c = 0; c < S; ++c) {
        int32_t sl = slots[static_cast<size_t>(r * S + c)];
        if (sl < 0) {
          scores[static_cast<size_t>(c)] =
              -std::numeric_limits<double>::infinity();
          continue;
        }
        any_valid = true;
        const uint16_t *k_ptr =
            &k_bf[static_cast<size_t>((static_cast<int64_t>(sl) * Hkv + kvh) * kD)];
        double dot = 0.0;
        for (int64_t d = 0; d < kD; ++d) {
          dot += static_cast<double>(bf16_to_f32(q_ptr[d])) *
                 static_cast<double>(bf16_to_f32(k_ptr[d]));
        }
        double sc = dot * scale;
        scores[static_cast<size_t>(c)] = sc;
        if (sc > max_s) max_s = sc;
      }
      float *out_ptr = &out[static_cast<size_t>((r * Hq + h) * kD)];
      if (!any_valid) {
        std::fill(out_ptr, out_ptr + kD, 0.0f);
        continue;
      }
      double sum_w = 0.0;
      std::vector<double> acc(kD, 0.0);
      for (int64_t c = 0; c < S; ++c) {
        int32_t sl = slots[static_cast<size_t>(r * S + c)];
        if (sl < 0) continue;
        double w = std::exp(scores[static_cast<size_t>(c)] - max_s);
        sum_w += w;
        const uint16_t *v_ptr =
            &v_bf[static_cast<size_t>((static_cast<int64_t>(sl) * Hkv + kvh) * kD)];
        for (int64_t d = 0; d < kD; ++d) {
          acc[static_cast<size_t>(d)] +=
              w * static_cast<double>(bf16_to_f32(v_ptr[d]));
        }
      }
      for (int64_t d = 0; d < kD; ++d) {
        float f = static_cast<float>(acc[static_cast<size_t>(d)] / sum_w);
        out_ptr[d] = bf16_to_f32(f32_to_bf16(f));
      }
    }
  }
  return out;
}

struct AccCase {
  std::string name;
  int64_t R, Hq, Hkv, N, S;
  std::string mode; // contig, 4tok, random, masked_holes, all_neg, duplicates, causal, poison
  float scale;
};

bool run_accuracy_case(GEBackend &backend, const AccCase &tc) {
  std::mt19937 rng(42 + static_cast<uint32_t>(tc.R * 31 + tc.Hq * 7 + tc.S));
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<float> q_f(static_cast<size_t>(tc.R * tc.Hq * kD));
  std::vector<float> k_f(static_cast<size_t>(tc.N * tc.Hkv * kD));
  std::vector<float> v_f(static_cast<size_t>(tc.N * tc.Hkv * kD));
  for (auto &x : q_f) x = dist(rng);
  for (auto &x : k_f) x = dist(rng);
  for (auto &x : v_f) x = dist(rng);

  auto q_bf = to_bf16_vec(q_f);
  auto k_bf = to_bf16_vec(k_f);
  auto v_bf = to_bf16_vec(v_f);

  // Poison unselected row 0 with NaN in K and Inf in V!
  if (tc.N > 1) {
    uint16_t bf_nan = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
    uint16_t bf_inf = f32_to_bf16(std::numeric_limits<float>::infinity());
    for (int64_t i = 0; i < tc.Hkv * kD; ++i) {
      k_bf[static_cast<size_t>(i)] = bf_nan;
      v_bf[static_cast<size_t>(i)] = bf_inf;
    }
  }

  std::vector<int32_t> slots(static_cast<size_t>(tc.R * tc.S), -1);
  if (tc.mode == "contig") {
    for (int64_t r = 0; r < tc.R; ++r) {
      for (int64_t c = 0; c < tc.S; ++c) {
        slots[static_cast<size_t>(r * tc.S + c)] =
            static_cast<int32_t>(1 + (c % (tc.N - 1)));
      }
    }
  } else if (tc.mode == "4tok") {
    std::uniform_int_distribution<int32_t> blk_d(
        1, static_cast<int32_t>((tc.N - 8) / 4));
    for (int64_t r = 0; r < tc.R; ++r) {
      for (int64_t c = 0; c < tc.S; c += 4) {
        int32_t b0 = blk_d(rng) * 4;
        for (int64_t k = 0; k < 4 && c + k < tc.S; ++k) {
          slots[static_cast<size_t>(r * tc.S + c + k)] = b0 + static_cast<int32_t>(k);
        }
      }
    }
  } else if (tc.mode == "random") {
    std::uniform_int_distribution<int32_t> sl_d(1, static_cast<int32_t>(tc.N - 1));
    for (int64_t r = 0; r < tc.R; ++r) {
      for (int64_t c = 0; c < tc.S; ++c) {
        slots[static_cast<size_t>(r * tc.S + c)] = sl_d(rng);
      }
    }
  } else if (tc.mode == "masked_holes") {
    // Leading empty tiles, scattered holes inside tiles, and one all-neg row!
    std::uniform_int_distribution<int32_t> sl_d(1, static_cast<int32_t>(tc.N - 1));
    for (int64_t r = 0; r < tc.R; ++r) {
      if (r == tc.R - 1) continue; // all -1 row -> must produce exact zeros!
      for (int64_t c = 128; c < tc.S; ++c) {
        if ((c % 7) != 0 && (c < 192 || c >= 320)) {
          slots[static_cast<size_t>(r * tc.S + c)] = sl_d(rng);
        }
      }
    }
  } else if (tc.mode == "all_neg") {
    // All -1 everywhere
  } else if (tc.mode == "duplicates") {
    for (int64_t r = 0; r < tc.R; ++r) {
      for (int64_t c = 0; c < tc.S; ++c) {
        slots[static_cast<size_t>(r * tc.S + c)] = (c % 2 == 0) ? 5 : 17;
      }
    }
  } else if (tc.mode == "causal") {
    for (int64_t r = 0; r < tc.R; ++r) {
      int64_t valid = std::min<int64_t>(r + 1, tc.S);
      for (int64_t c = 0; c < valid; ++c) {
        slots[static_cast<size_t>(r * tc.S + c)] = static_cast<int32_t>(c + 1);
      }
    }
  }

  auto q_in = op::create_input({tc.R, tc.Hq, kD}, DType::BF16).set_name("q");
  auto k_in = op::create_input({tc.N, tc.Hkv, kD}, DType::BF16).set_name("k");
  auto v_in = op::create_input({tc.N, tc.Hkv, kD}, DType::BF16).set_name("v");
  auto s_in = op::create_input({tc.R, tc.S}, DType::INT32).set_name("slots");

  auto y = op::qsa_sparse_attention950(tc.scale)(q_in, k_in, v_in, s_in);
  auto g = backend.build(
      Graph({(y | op::cast(DType::FP32)).set_name("out")}).set_name("qsa_" + tc.name));
  g.compile();
  g.load();

  auto q_t = (op::load_from_buffer(reinterpret_cast<Buffer>(q_bf.data()),
                                   {tc.R, tc.Hq, kD}, DType::BF16) |
              to_device(backend))
                 .set_name("q");
  auto k_t = (op::load_from_buffer(reinterpret_cast<Buffer>(k_bf.data()),
                                   {tc.N, tc.Hkv, kD}, DType::BF16) |
              to_device(backend))
                 .set_name("k");
  auto v_t = (op::load_from_buffer(reinterpret_cast<Buffer>(v_bf.data()),
                                   {tc.N, tc.Hkv, kD}, DType::BF16) |
              to_device(backend))
                 .set_name("v");
  auto s_t = (op::load_from_buffer(reinterpret_cast<Buffer>(slots.data()),
                                   {tc.R, tc.S}, DType::INT32) |
              to_device(backend))
                 .set_name("slots");

  auto res = g.run({q_t, k_t, v_t, s_t});
  const float *got = reinterpret_cast<const float *>(res.get("out").get_data());

  auto ref = qsa_cpu_fp64_oracle(q_bf, k_bf, v_bf, slots, tc.R, tc.Hq, tc.Hkv,
                                 tc.S, static_cast<double>(tc.scale));

  double max_abs = 0.0;
  double max_rel = 0.0;
  int64_t mismatches = 0;
  int64_t nan_cnt = 0;
  constexpr double atol = 0.02;
  constexpr double rtol = 0.02;

  for (size_t i = 0; i < ref.size(); ++i) {
    float g_v = got[i];
    float r_v = ref[i];
    if (!std::isfinite(g_v)) {
      ++nan_cnt;
      continue;
    }
    double diff = std::abs(static_cast<double>(g_v) - static_cast<double>(r_v));
    if (diff > max_abs) max_abs = diff;
    double tol = atol + rtol * std::abs(static_cast<double>(r_v));
    if (diff > tol) ++mismatches;
    if (std::abs(r_v) > 1e-4) {
      double rel = diff / std::abs(static_cast<double>(r_v));
      if (rel > max_rel) max_rel = rel;
    }
  }

  // Exact zero check on all-negative rows
  bool exact_zero_ok = true;
  if (tc.mode == "all_neg" || tc.mode == "masked_holes") {
    int64_t r0 = (tc.mode == "all_neg") ? 0 : (tc.R - 1);
    for (int64_t r = r0; r < tc.R; ++r) {
      for (int64_t i = 0; i < tc.Hq * kD; ++i) {
        if (got[static_cast<size_t>(r * tc.Hq * kD + i)] != 0.0f) {
          exact_zero_ok = false;
        }
      }
    }
  }

  bool pass = (nan_cnt == 0 && mismatches == 0 && exact_zero_ok);
  std::cout << "[ACC] " << std::left << std::setw(22) << tc.name
            << " R=" << tc.R << " Hq=" << tc.Hq << " Hkv=" << tc.Hkv
            << " S=" << tc.S << " max_abs=" << std::fixed << std::setprecision(5)
            << max_abs << " nan=" << nan_cnt << " mis=" << mismatches
            << " zero=" << (exact_zero_ok ? "OK" : "FAIL")
            << " -> " << (pass ? "PASS" : "FAIL") << "\n";
  return pass;
}

struct BenchCase {
  std::string name;
  int64_t R, Hq, Hkv, S;
  std::string mode; // distinct_contig, distinct_4tok, prefill_causal
};

void run_bench_case(GEBackend &backend, const BenchCase &bc) {
  int64_t N = (bc.mode == "prefill_causal") ? 4096 : (bc.R * bc.S + 128);
  std::mt19937 rng(12345);
  std::normal_distribution<float> dist(0.0f, 0.5f);

  std::vector<uint16_t> q_bf(static_cast<size_t>(bc.R * bc.Hq * kD));
  std::vector<uint16_t> k_bf(static_cast<size_t>(N * bc.Hkv * kD));
  std::vector<uint16_t> v_bf(static_cast<size_t>(N * bc.Hkv * kD));
  for (auto &x : q_bf) x = f32_to_bf16(dist(rng));
  for (auto &x : k_bf) x = f32_to_bf16(dist(rng));
  for (auto &x : v_bf) x = f32_to_bf16(dist(rng));

  std::vector<int32_t> slots(static_cast<size_t>(bc.R * bc.S), -1);
  if (bc.mode == "distinct_contig") {
    for (int64_t r = 0; r < bc.R; ++r) {
      int32_t base = static_cast<int32_t>(r * bc.S + 1);
      for (int64_t c = 0; c < bc.S; ++c) {
        slots[static_cast<size_t>(r * bc.S + c)] = base + static_cast<int32_t>(c);
      }
    }
  } else if (bc.mode == "distinct_4tok") {
    std::uniform_int_distribution<int32_t> blk_d(
        1, static_cast<int32_t>((N - 16) / 4));
    for (int64_t r = 0; r < bc.R; ++r) {
      for (int64_t c = 0; c < bc.S; c += 4) {
        int32_t b0 = blk_d(rng) * 4;
        for (int64_t k = 0; k < 4 && c + k < bc.S; ++k) {
          slots[static_cast<size_t>(r * bc.S + c + k)] = b0 + static_cast<int32_t>(k);
        }
      }
    }
  } else if (bc.mode == "prefill_causal") {
    for (int64_t r = 0; r < bc.R; ++r) {
      int64_t valid = std::min<int64_t>(r + 1, bc.S);
      for (int64_t c = 0; c < valid; ++c) {
        slots[static_cast<size_t>(r * bc.S + c)] = static_cast<int32_t>(c + 1);
      }
    }
  }

  auto q_in = op::create_input({bc.R, bc.Hq, kD}, DType::BF16).set_name("q");
  auto k_in = op::create_input({N, bc.Hkv, kD}, DType::BF16).set_name("k");
  auto v_in = op::create_input({N, bc.Hkv, kD}, DType::BF16).set_name("v");
  auto s_in = op::create_input({bc.R, bc.S}, DType::INT32).set_name("slots");

  // Loop 10x inside graph to measure pure NPU kernel execution time cleanly
  // without host-side GE run dispatch overhead, AND also measure single-call latency.
  auto y1 = op::qsa_sparse_attention950(0.0625F)(q_in, k_in, v_in, s_in);
  auto g1 = backend.build(Graph({y1.set_name("out")}).set_name("bench1_" + bc.name));
  g1.compile();
  g1.load();

  auto q_t = (op::load_from_buffer(reinterpret_cast<Buffer>(q_bf.data()),
                                   {bc.R, bc.Hq, kD}, DType::BF16) |
              to_device(backend))
                 .set_name("q");
  auto k_t = (op::load_from_buffer(reinterpret_cast<Buffer>(k_bf.data()),
                                   {N, bc.Hkv, kD}, DType::BF16) |
              to_device(backend))
                 .set_name("k");
  auto v_t = (op::load_from_buffer(reinterpret_cast<Buffer>(v_bf.data()),
                                   {N, bc.Hkv, kD}, DType::BF16) |
              to_device(backend))
                 .set_name("v");
  auto s_t = (op::load_from_buffer(reinterpret_cast<Buffer>(slots.data()),
                                   {bc.R, bc.S}, DType::INT32) |
              to_device(backend))
                 .set_name("slots");

  // Warmup
  for (int i = 0; i < 10; ++i) g1.run({q_t, k_t, v_t, s_t});
  constexpr int kIters = 50;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kIters; ++i) g1.run({q_t, k_t, v_t, s_t});
  auto t1 = std::chrono::steady_clock::now();
  double us_1 =
      std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

  // 8-chained graph to isolate pure device kernel time (eliminating host run overhead)
  constexpr int kChain = 8;
  Tensor cur = q_in;
  for (int c = 0; c < kChain; ++c) {
    cur = op::qsa_sparse_attention950(0.0625F)(cur, k_in, v_in, s_in);
  }
  auto g8 = backend.build(Graph({cur.set_name("out")}).set_name("bench8_" + bc.name));
  g8.compile();
  g8.load();
  for (int i = 0; i < 5; ++i) g8.run({q_t, k_t, v_t, s_t});
  auto t2 = std::chrono::steady_clock::now();
  for (int i = 0; i < 20; ++i) g8.run({q_t, k_t, v_t, s_t});
  auto t3 = std::chrono::steady_clock::now();
  double us_8 =
      std::chrono::duration<double, std::micro>(t3 - t2).count() / (20 * kChain);

  std::cout << "[BENCH] " << std::left << std::setw(22) << bc.name
            << " e2e=" << std::right << std::setw(7) << std::fixed
            << std::setprecision(1) << us_1 << " us"
            << "  dev_chain=" << std::setw(7) << us_8 << " us\n";
}

} // namespace

int main() {
  GEBackend backend(AscendDevice::from_env());

  std::cout << "=== QsaSparseAttention950 Accuracy Suite (vs CPU FP64 Oracle, atol=0.02, rtol=0.02) ===\n";
  std::vector<AccCase> acc_cases = {
      {"TP1_R1_contig",      1,  24, 2, 2200, 2051, "contig",       0.0625f},
      {"TP1_R1_4tok",        1,  24, 2, 2500, 2051, "4tok",         0.0625f},
      {"TP1_R4_4tok",        4,  24, 2, 2500, 2051, "4tok",         0.0625f},
      {"TP1_R8_contig",      8,  24, 2, 2200, 2051, "contig",       0.0625f},
      {"TP1_R32_4tok",      32,  24, 2, 2500, 2051, "4tok",         0.0625f},
      {"TP2_R4_contig",      4,  12, 1, 2200, 2051, "contig",       0.0625f},
      {"TP4_R3_random",      3,   6, 1, 1200,  515, "random",       0.0625f},
      {"TP8_R4_4tok",        4,   3, 1, 2500, 2055, "4tok",         0.0625f},
      {"TP8_R32_contig",    32,   3, 1, 2200, 2051, "contig",       0.0625f},
      {"GEN_G4_masked",      5,  16, 4, 1024,  520, "masked_holes", 0.0625f},
      {"GEN_G20_chunked",    2,  20, 1, 1024,  300, "4tok",         0.08f},
      {"EDGE_all_neg",       4,  24, 2,  512,  256, "all_neg",      0.0625f},
      {"EDGE_duplicates",    2,  12, 1,  256,  195, "duplicates",   0.0625f},
      {"EDGE_causal_65",    65,   6, 1,  512,  260, "causal",       0.0625f},
  };

  bool all_ok = true;
  for (const auto &tc : acc_cases) {
    if (!run_accuracy_case(backend, tc)) all_ok = false;
  }
  if (!all_ok) {
    std::cerr << "FAIL: QsaSparseAttention950 accuracy suite FAILED!\n";
    return 1;
  }
  std::cout << "ALL " << acc_cases.size() << " ACCURACY CASES PASSED!\n\n";

  std::cout << "=== QsaSparseAttention950 Performance Suite (Ascend 950PR) ===\n";
  std::vector<BenchCase> bench_cases = {
      {"TP1_R1_contig",   1,   24, 2, 2051, "distinct_contig"},
      {"TP1_R1_4tok",     1,   24, 2, 2051, "distinct_4tok"},
      {"TP1_R4_contig",   4,   24, 2, 2051, "distinct_contig"},
      {"TP1_R4_4tok",     4,   24, 2, 2051, "distinct_4tok"},
      {"TP1_R8_contig",   8,   24, 2, 2051, "distinct_contig"},
      {"TP1_R8_4tok",     8,   24, 2, 2051, "distinct_4tok"},
      {"TP1_R16_contig",  16,  24, 2, 2051, "distinct_contig"},
      {"TP1_R16_4tok",    16,  24, 2, 2051, "distinct_4tok"},
      {"TP1_R32_contig",  32,  24, 2, 2051, "distinct_contig"},
      {"TP1_R32_4tok",    32,  24, 2, 2051, "distinct_4tok"},
      {"TP1_R512_causal", 512, 24, 2, 2051, "prefill_causal"},
      {"TP2_R4_contig",   4,   12, 1, 2051, "distinct_contig"},
      {"TP4_R8_contig",   8,    6, 1, 2051, "distinct_contig"},
      {"TP8_R8_contig",   8,    3, 1, 2051, "distinct_contig"},
      {"TP8_R32_contig",  32,   3, 1, 2051, "distinct_contig"},
  };
  for (const auto &bc : bench_cases) {
    run_bench_case(backend, bc);
  }
  return 0;
}
