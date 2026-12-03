#include "forch/ops/chunk_gated_delta_rule.hpp"
#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace forch;

// 缩小的 GDN 维度;kernel 对维度通用(对齐到 16),小尺寸让用例秒级跑完。
// Dv != Dk 是刻意的:state 布局 (B, Nv, Dv, Dk) 与 (B, Nv, Dk, Dv) 在方阵下
// 无法区分,不对称才能钉住 kernel 的实际约定(实测为 (Nv, Dv, Dk),与 RGD 一致)。
// scale = 1/sqrt(Dk)。
constexpr int64_t kNk    = 2;
constexpr int64_t kNv    = 4;
constexpr int64_t kDk    = 32;
constexpr int64_t kDv    = 64;
constexpr float   kScale = 0.17677669529663687F; // 1/sqrt(32)

static uint16_t fp32_to_bf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t lsb           = (bits >> 16U) & 1U;
  const uint32_t rounding_bias = 0x7fffU + lsb;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16U);
}

static float bf16_to_fp32(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16U;
  float          out  = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

static float quant_bf16(float value) {
  return bf16_to_fp32(fp32_to_bf16(value));
}

// ---------------------------------------------------------------------------
// CPU 参考:chunk 形态与 recurrent 形态代数等价,所以这里直接按
// modeling_qwen3_5.py::torch_recurrent_gated_delta_rule 的逐 token 递推算:
//   状态衰减(α = e^g)→ kv_mem → delta → 外积更新 → out = state · (q·scale)
// 与 decode 侧的 RecurrentGatedDeltaRule 参考实现同源,区别只有状态按 batch
// 索引(而不是 paged block 索引)且没有 num_accepted_tokens。
//   - v-head h 使用 k/q head h / (Nv/Nk)(kernel 的隐式 head repeat);
//   - 内部 fp32 计算,输入先经 bf16 量化,输出 out/final_state 也量化到 bf16。
static void cgdr_reference(const float *query, const float *key,
  const float *value, const float *beta, const float *state0,
  const int32_t *seq_lens, const float *g, int64_t batch, float scale,
  float *out, float *final_state) {
  const auto head_repeat = static_cast<size_t>(kNv / kNk);

  const auto state_elems = static_cast<size_t>(batch * kNv * kDv * kDk);
  for (size_t i = 0; i < state_elems; ++i) {
    final_state[i] = state0[i];
  }

  size_t start = 0;
  for (size_t bi = 0; bi < static_cast<size_t>(batch); ++bi) {
    const auto len = static_cast<size_t>(seq_lens[bi]);

    // 工作状态 (Nv, Dv, Dk),从 initial_state[b] 取初值
    std::vector<float> st(static_cast<size_t>(kNv * kDv * kDk));
    for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
      for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
        for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
          st[(h * static_cast<size_t>(kDv) + x) * static_cast<size_t>(kDk)
            + d] = state0[(bi * static_cast<size_t>(kNv) + h)
              * static_cast<size_t>(kDv * kDk)
            + x * static_cast<size_t>(kDk) + d];
        }
      }
    }

    for (size_t i = 0; i < len; ++i) {
      const auto t = start + i;

      // 1. 状态衰减
      if (g != nullptr) {
        for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
          const auto decay = std::exp(g[t * static_cast<size_t>(kNv) + h]);
          for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
            for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
              st[(h * static_cast<size_t>(kDv) + x) * static_cast<size_t>(kDk)
                + d] *= decay;
            }
          }
        }
      }

      // 2/3. kv_mem 与 delta
      std::vector<float> delta(static_cast<size_t>(kNv * kDv));
      for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
        const auto hk = h / head_repeat;
        for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
          float mem = 0.0F;
          for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
            mem +=
              st[(h * static_cast<size_t>(kDv) + x) * static_cast<size_t>(kDk)
                + d]
              * key[(t * static_cast<size_t>(kNk) + hk)
                  * static_cast<size_t>(kDk)
                + d];
          }
          delta[h * static_cast<size_t>(kDv) + x] =
            (value[(t * static_cast<size_t>(kNv) + h) * static_cast<size_t>(kDv)
               + x]
              - mem)
            * beta[t * static_cast<size_t>(kNv) + h];
        }
      }

      // 4. 外积更新
      for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
        const auto hk = h / head_repeat;
        for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
          for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
            st[(h * static_cast<size_t>(kDv) + x) * static_cast<size_t>(kDk)
              + d] +=
              key[(t * static_cast<size_t>(kNk) + hk) * static_cast<size_t>(kDk)
                + d]
              * delta[h * static_cast<size_t>(kDv) + x];
          }
        }
      }

      // 5. out = state · (q · scale)
      for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
        const auto hk = h / head_repeat;
        for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
          float acc = 0.0F;
          for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
            acc +=
              st[(h * static_cast<size_t>(kDv) + x) * static_cast<size_t>(kDk)
                + d]
              * (query[(t * static_cast<size_t>(kNk) + hk)
                     * static_cast<size_t>(kDk)
                   + d]
                * scale);
          }
          out[(t * static_cast<size_t>(kNv) + h) * static_cast<size_t>(kDv)
            + x] = quant_bf16(acc);
        }
      }
    }

    // 该序列结束时的状态写回 final_state[b](bf16 量化)。
    // len == 0 的序列内核会把 final_state[b] 整个写 0(实测,CANN 9.2),
    // 而不是把 initial_state 原样透传 —— 所以调用方不能依赖零长度序列的
    // 状态输出:prefill 打包里非活跃槽的状态写回必须做成「按活跃槽 scatter」,
    // 不能全池覆盖,否则会把排队槽的状态清掉。
    if (len == 0) {
      for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
        for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
          for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
            final_state[(bi * static_cast<size_t>(kNv) + h)
                * static_cast<size_t>(kDv * kDk)
              + x * static_cast<size_t>(kDk) + d] = 0.0F;
          }
        }
      }
      continue;
    }

    for (size_t h = 0; h < static_cast<size_t>(kNv); ++h) {
      for (size_t x = 0; x < static_cast<size_t>(kDv); ++x) {
        for (size_t d = 0; d < static_cast<size_t>(kDk); ++d) {
          final_state[(bi * static_cast<size_t>(kNv) + h)
              * static_cast<size_t>(kDv * kDk)
            + x * static_cast<size_t>(kDk) + d] =
            quant_bf16(
              st[(h * static_cast<size_t>(kDv) + x) * static_cast<size_t>(kDk)
                + d]);
        }
      }
    }

    start += len;
  }
}

// ---------------------------------------------------------------------------
struct CaseSpec {
  const char          *name;
  std::vector<int32_t> seq_lens;
  bool                 with_g;
  unsigned             seed;
  // beta ≡ 0 的结构性用例:状态完全不更新,out_t = state_0 · (q_t·scale),
  // 用来把 out 路径(intra-chunk 部分应恰好为 0)与状态更新路径分离。
  bool beta_zero = false;
};

struct CaseData {
  int64_t               t = 0, b = 0;
  std::vector<uint16_t> query_bf, key_bf, value_bf, beta_bf, state_bf;
  std::vector<float>    query_q, key_q, value_q, beta_q, state_q;
  std::vector<float>    g;
  std::vector<int32_t>  seq_lens;
};

static CaseData make_case_data(const CaseSpec &spec) {
  CaseData data;
  data.seq_lens = spec.seq_lens;
  data.b        = static_cast<int64_t>(spec.seq_lens.size());
  for (const auto l : spec.seq_lens) {
    data.t += l;
  }

  std::mt19937 rng(spec.seed);
  // 取模型里的真实量级而不是 N(0,1) 裸随机:k/q 逐元素 ~N(0,1/sqrt(Dk)),
  // beta = sigmoid(·) ∈ (0,1),g = -softplus(·) ≤ 0。这样状态保持有界——
  // 否则(|beta|>1、k/v 不归一)状态会指数膨胀,bf16 状态下内核与参考的
  // 末位差异被放大成百分级,测不出真实问题。
  const float kq_sigma = 1.0F / std::sqrt(static_cast<float>(kDk));
  std::normal_distribution<float> qk(0.0F, kq_sigma);
  std::normal_distribution<float> vdist(0.0F, 1.0F);
  std::normal_distribution<float> betalog(0.0F, 1.0F);
  std::normal_distribution<float> sdist(0.0F, 0.1F);
  std::normal_distribution<float> glog(0.0F, 1.0F);

  const auto n_qk = static_cast<size_t>(data.t * kNk * kDk);
  const auto n_v  = static_cast<size_t>(data.t * kNv * kDv);
  const auto n_b  = static_cast<size_t>(data.t * kNv);
  const auto n_s  = static_cast<size_t>(data.b * kNv * kDv * kDk);

  data.query_q.resize(n_qk);
  data.key_q.resize(n_qk);
  data.value_q.resize(n_v);
  data.beta_q.resize(n_b);
  data.state_q.resize(n_s);
  for (size_t i = 0; i < n_qk; ++i) {
    data.query_q[i] = quant_bf16(qk(rng));
    data.key_q[i]   = quant_bf16(qk(rng));
  }
  for (size_t i = 0; i < n_v; ++i) {
    data.value_q[i] = quant_bf16(vdist(rng));
  }
  for (size_t i = 0; i < n_b; ++i) {
    data.beta_q[i] = spec.beta_zero
      ? 0.0F
      : quant_bf16(1.0F / (1.0F + std::exp(-betalog(rng))));
  }
  for (size_t i = 0; i < n_s; ++i) {
    data.state_q[i] = quant_bf16(sdist(rng));
  }

  auto to_bits = [](const std::vector<float> &src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
      dst[i] = fp32_to_bf16(src[i]);
    }
    return dst;
  };
  data.query_bf = to_bits(data.query_q);
  data.key_bf   = to_bits(data.key_q);
  data.value_bf = to_bits(data.value_q);
  data.beta_bf  = to_bits(data.beta_q);
  data.state_bf = to_bits(data.state_q);

  if (spec.with_g) {
    data.g.resize(n_b);
    for (auto &v : data.g) {
      // -softplus(x) ≤ 0,与模型 g = -softplus(...) 一致
      v = -std::log1p(std::exp(glog(rng)));
    }
  }
  return data;
}

static Shape out_shape(int64_t t) {
  return {t, kNv, kDv};
}
static Shape state_shape(int64_t b) {
  return {b, kNv, kDv, kDk};
}

/// 单个用例:建图 → compile → load → run → 与 CPU 参考对比。
/// 返回 0 表示通过,非 0 为失败码。
static int run_cgdr_case(
  const Device &device, Backend &backend, const CaseSpec &spec) {
  const auto data = make_case_data(spec);

  const auto in = [&](const char *suffix) {
    return std::string(spec.name) + suffix;
  };
  const auto query_name = in("_query");
  const auto key_name   = in("_key");
  const auto value_name = in("_value");
  const auto beta_name  = in("_beta");
  const auto state_name = in("_state");
  const auto lens_name  = in("_lens");
  const auto g_name     = in("_g");

  auto query_in =
    op::create_input({data.t, kNk, kDk}, DType::BF16).set_name(query_name);
  auto key_in =
    op::create_input({data.t, kNk, kDk}, DType::BF16).set_name(key_name);
  auto value_in =
    op::create_input({data.t, kNv, kDv}, DType::BF16).set_name(value_name);
  auto beta_in =
    op::create_input({data.t, kNv}, DType::BF16).set_name(beta_name);
  auto state_in =
    op::create_input(state_shape(data.b), DType::BF16).set_name(state_name);
  auto lens_in = op::create_input({data.b}, DType::INT32).set_name(lens_name);

  auto cgdr = op::chunk_gated_delta_rule(kScale, spec.with_g);
  auto pair = spec.with_g
    ? cgdr(query_in, key_in, value_in, beta_in, state_in, lens_in,
        op::create_input({data.t, kNv}, DType::FP32).set_name(g_name))
    : cgdr(query_in, key_in, value_in, beta_in, state_in, lens_in);

  if (pair.out.shape() != out_shape(data.t)
    || pair.out.dtype() != DType::BF16) {
    std::cerr << spec.name << ": declared out metadata mismatch" << std::endl;
    return 1;
  }
  if (pair.final_state.shape() != state_shape(data.b)
    || pair.final_state.dtype() != DType::BF16) {
    std::cerr << spec.name << ": declared final_state metadata mismatch"
              << std::endl;
    return 1;
  }

  const auto out_tag   = std::string(spec.name) + "_out";
  const auto state_tag = std::string(spec.name) + "_final_state";

  forch::Graph graph_ir(
    {pair.out.set_name(out_tag), pair.final_state.set_name(state_tag)});
  graph_ir.set_name(spec.name);
  auto graph = backend.build(graph_ir);
  try {
    graph.compile();
    graph.load(std::make_shared<forch::Device::Buffer>(
                 device.allocate(graph.memory_requirements().input_bytes)),
      std::make_shared<forch::Device::Buffer>(
        device.allocate(graph.memory_requirements().output_bytes)));
  } catch (const std::exception &e) {
    std::cerr << spec.name << ": compile/load failed: " << e.what()
              << std::endl;
    return 2;
  }

  // CPU 参考
  std::vector<float> ref_out(static_cast<size_t>(data.t * kNv * kDv));
  std::vector<float> ref_state(static_cast<size_t>(data.b * kNv * kDv * kDk));
  cgdr_reference(data.query_q.data(), data.key_q.data(), data.value_q.data(),
    data.beta_q.data(), data.state_q.data(), data.seq_lens.data(),
    data.g.empty() ? nullptr : data.g.data(), data.b, kScale, ref_out.data(),
    ref_state.data());

  auto bf16_tensor = [&](const std::vector<uint16_t> &bits, const Shape &shape,
                       const std::string &name) {
    return op::load_from_buffer(
      reinterpret_cast<Buffer>(const_cast<uint16_t *>(bits.data())), shape,
      DType::BF16)
      .set_name(name);
  };
  auto i32_tensor = [&](const std::vector<int32_t> &vals, const Shape &shape,
                      const std::string &name) {
    return op::load_from_vector(std::vector<int32_t>(vals), shape)
      .set_name(name);
  };

  TensorList run_inputs;
  run_inputs.push_back(
    bf16_tensor(data.query_bf, {data.t, kNk, kDk}, query_name));
  run_inputs.push_back(bf16_tensor(data.key_bf, {data.t, kNk, kDk}, key_name));
  run_inputs.push_back(
    bf16_tensor(data.value_bf, {data.t, kNv, kDv}, value_name));
  run_inputs.push_back(bf16_tensor(data.beta_bf, {data.t, kNv}, beta_name));
  run_inputs.push_back(
    bf16_tensor(data.state_bf, state_shape(data.b), state_name));
  run_inputs.push_back(i32_tensor(data.seq_lens, {data.b}, lens_name));
  if (spec.with_g) {
    run_inputs.push_back(
      op::load_from_vector(std::vector<float>(data.g), {data.t, kNv})
        .set_name(g_name));
  }

  Backend::Graph::Output outputs;
  try {
    outputs = graph.run(run_inputs);
  } catch (const std::exception &e) {
    std::cerr << spec.name << ": run failed: " << e.what() << std::endl;
    return 3;
  }

  // 逐元素对比:bf16 网格判等(≤ max_ulps 个 ulp,另留绝对下限兜底),
  // 并打印最大偏差,便于观察真实误差量级再收紧阈值。
  // 判等:与被测算子算的是同一组 bf16 输入,内核内部按 bf16/fp32 混合精度、
  // 累加次序也不同,所以既不能按逐元素相对误差(近零元素上会爆表,ulp→0),
  // 也不能拍一个绝对阈值。用两个信号尺度量:
  //   rel_l2 = ||act-want|| / ||want||    （整片相对 L2,近似算子标准判据）
  //   peak_rel = max|act-want| / max|want|（峰值相对误差,抓局部坏点）
  // 真实 bug(算错/错位/layout 反)在这两个量上都是 O(1),余量很大。
  auto check = [&](const std::string &tag, const Shape &shape,
                 const std::vector<float> &expected, double rel_l2_tol,
                 float peak_tol) {
    auto out_tensor = outputs.get(tag) | to_host(backend);
    if (out_tensor.shape() != shape || out_tensor.dtype() != DType::BF16) {
      std::cerr << spec.name << ": " << tag << " runtime shape/dtype mismatch"
                << std::endl;
      return false;
    }
    const uint16_t *ptr =
      reinterpret_cast<const uint16_t *>(out_tensor.get_data());
    double num = 0.0, den = 0.0;
    float  max_abs = 0.0F, max_want = 0.0F;
    size_t worst  = 0;
    bool   finite = true;
    for (size_t i = 0; i < expected.size(); ++i) {
      const float act  = bf16_to_fp32(ptr[i]);
      const float diff = std::fabs(act - expected[i]);
      if (!std::isfinite(act)) {
        finite = false;
      }
      num += static_cast<double>(diff) * diff;
      den += static_cast<double>(expected[i]) * expected[i];
      if (diff > max_abs) {
        max_abs = diff;
        worst   = i;
      }
      max_want = std::max(max_want, std::fabs(expected[i]));
    }
    const double rel_l2   = std::sqrt(num / (den > 0.0 ? den : 1.0));
    const float  peak_rel = max_abs / (max_want > 0.0F ? max_want : 1.0F);
    std::cout << "  [" << spec.name << "] " << tag << " max_abs=" << max_abs
              << " rel_l2=" << rel_l2 << " peak_rel=" << peak_rel
              << " (worst idx " << worst << ": got " << bf16_to_fp32(ptr[worst])
              << " want " << expected[worst] << ")" << std::endl;
    return finite && rel_l2 <= rel_l2_tol && peak_rel <= peak_tol;
  };

  // 内核与逐 token 参考只在计算次序/累加精度上有差别,阈值按信号尺度给:
  // 实测 rel_l2 在 1e-3 量级、peak_rel 在 1e-2 量级,余量各留 10 倍。
  const bool out_ok = check(out_tag, out_shape(data.t), ref_out, 1e-2, 3e-2F);
  const bool state_ok =
    check(state_tag, state_shape(data.b), ref_state, 1e-2, 3e-2F);
  if (!out_ok || !state_ok) {
    std::cerr << spec.name << ": mismatch (out_ok=" << out_ok
              << ", state_ok=" << state_ok << ")" << std::endl;
    return 4;
  }

  std::cout << "  [" << spec.name << "] ok" << std::endl;
  return 0;
}

int main() {
  auto      device = AscendDevice::from_env();
  GEBackend backend_impl(device);
  Backend   backend = backend_impl;

  // 必测:最小形态 B=1 L=1(退化成一个 recurrent 步)
  if (int rc = run_cgdr_case(
        device, backend, {"b1_l1", /*seq_lens=*/{1}, /*with_g=*/false, 1});
      rc != 0) {
    return rc;
  }

  // 必测:两个 token —— intra-chunk(UT 变换)路径开张
  if (int rc = run_cgdr_case(device, backend, {"b1_l2", {2}, false, 2});
      rc != 0) {
    return rc;
  }

  // 结构性用例:beta=0 时状态不更新,out_t = state_0·(q_t·scale)
  if (int rc = run_cgdr_case(
        device, backend, {"beta0_l8", {8}, false, 3, /*beta_zero=*/true});
      rc != 0) {
    return rc;
  }

  // 必测:单序列多 token(走 chunk 路径)
  if (int rc = run_cgdr_case(device, backend, {"b1_l8", {8}, false, 4});
      rc != 0) {
    return rc;
  }

  // 变长多序列
  if (int rc = run_cgdr_case(device, backend, {"b2_varlen", {3, 5}, false, 5});
      rc != 0) {
    return rc;
  }

  // g 非零衰减 + 变长多序列
  if (int rc = run_cgdr_case(device, backend, {"b2_varlen_g", {3, 5}, true, 6});
      rc != 0) {
    return rc;
  }

  // Zero-length sequences clear state in CANN910; callers preserve idle
  // slots explicitly. Exercise their offsets separately in the adapter test.
  if (int rc =
        run_cgdr_case(device, backend, {"b4_varlen", {2, 1, 3, 1}, false, 9});
      rc != 0) {
    return rc;
  }

  // 跨 chunk 边界:单个序列超过一个 chunk(内核 chunkSize 内部定,64 是常见值),
  // 走多 chunk 的状态接力路径
  if (int rc = run_cgdr_case(device, backend, {"b1_l65", {65}, false, 7});
      rc != 0) {
    return rc;
  }
  if (int rc =
        run_cgdr_case(device, backend, {"b3_long", {64, 65, 70}, true, 8});
      rc != 0) {
    return rc;
  }

  std::cout << "ChunkGatedDeltaRule tests passed." << std::endl;
  return 0;
}
