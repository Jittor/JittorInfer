#pragma once

#include "forch/exception.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstddef>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>

namespace forch::op {

/**
 * GDN(gated delta rule)prefill 分块算子节点,一次内核同时产出 out 与
 * final_state 两路输出(端口 0/1)。
 *
 * 与 decode 侧的 RecurrentGatedDeltaRuleNode 是同一套数学,区别在于:
 *   - 这里一次吃下整段序列(T = Σ Lᵢ),状态按 chunk 递推,不是逐 token
 *     绑到 paged state block;
 *   - 状态按 batch 维索引(initial_state[b] 进、final_state[b] 出),
 *     没有 ssm_state_indices / num_accepted_tokens;
 *   - scale_value 由调用方传 1/sqrt(Dk)。
 *
 * 输入(前 6 个必选;g 可选,是否出现由 with_g 声明):
 *   [0] query               (T, Nk, Dk)   BF16
 *   [1] key                 (T, Nk, Dk)   BF16
 *   [2] value               (T, Nv, Dv)   BF16   Nv >= Nk 且 Nv % Nk == 0
 *   [3] beta                (T, Nv)       BF16
 *   [4] initial_state       (B, Nv, Dv, Dk) BF16
 *   [5] actual_seq_lengths  (B,)          INT32
 *   [6] g                   (T, Nv)       FP32   可选,语义 α = e^g
 *
 * 输出:
 *   [0] out                 (T, Nv, Dv)   BF16
 *   [1] final_state         (B, Nv, Dv, Dk) BF16
 *
 * 数据约束(依赖运行时值,图构建期不可见,由调用方保证):
 *   T == Σ Lᵢ。
 *
 * CANN910 的 910B kernel 只支持 BF16 state。零长度序列可能清零输出
 * state；调用方必须显式保留空闲槽。padding 可设 beta=g=0 保持状态。
 */
struct ChunkGatedDeltaRuleNode : public MultiOutputBase {
  float scale_value;
  bool  with_g = false;

  explicit ChunkGatedDeltaRuleNode(float scale_value_, bool with_g_ = false)
      : scale_value(scale_value_), with_g(with_g_) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    const auto d = validate(input);
    if (index == 0) {
      return {d.t, d.nv, d.dv};
    }
    return {d.b, d.nv, d.dv, d.dk};
  }

  DType dtype(const TensorList & /*input*/, size_t /*index*/) const override {
    return DType::BF16;
  }

  void dump(std::ostream &os) const override {
    os << "ChunkGatedDeltaRuleNode(scale_value=" << scale_value
       << ", with_g=" << with_g << ')';
  }

private:
  struct Dims {
    int64_t t = 0, b = 0, nk = 0, dk = 0, nv = 0, dv = 0;
  };

  Dims validate(const TensorList &input) const {
    const size_t want = 6 + (with_g ? 1 : 0);
    if (input.size() != want) {
      throw exception("chunk_gated_delta_rule: expected " + std::to_string(want)
        + " inputs, got " + std::to_string(input.size()));
    }

    const auto &query  = input[0];
    const auto &key    = input[1];
    const auto &value  = input[2];
    const auto &beta   = input[3];
    const auto &state  = input[4];
    const auto &seqlen = input[5];

    if (query.dim() != 3 || key.dim() != 3 || value.dim() != 3
      || beta.dim() != 2 || state.dim() != 4 || seqlen.dim() != 1) {
      throw exception("chunk_gated_delta_rule: unexpected input rank");
    }
    for (const auto t : {&query, &key, &value, &beta, &state}) {
      if (t->dtype() != DType::BF16) {
        throw exception(
          "chunk_gated_delta_rule: q/k/v/beta/initial_state must be bf16");
      }
    }

    Dims d;
    d.t  = query.shape()[0];
    d.nk = query.shape()[1];
    d.dk = query.shape()[2];

    if (key.shape() != query.shape()) {
      throw exception("chunk_gated_delta_rule: key shape must equal query");
    }
    if (value.shape()[0] != d.t) {
      throw exception("chunk_gated_delta_rule: value tokens must equal T");
    }
    d.nv = value.shape()[1];
    d.dv = value.shape()[2];
    if (d.t <= 0 || d.nk <= 0 || d.nk > 64 || d.nv <= 0 || d.nv > 64
      || d.dk <= 0 || d.dk > 128 || d.dv <= 0 || d.dv > 128 || d.nv < d.nk
      || d.nv % d.nk != 0) {
      throw exception(
        "chunk_gated_delta_rule: Nv must be a multiple of Nk (>= Nk)");
    }

    if (beta.shape() != Shape({d.t, d.nv})) {
      throw exception("chunk_gated_delta_rule: beta must be (T, Nv)");
    }

    if (seqlen.dtype() != DType::INT32) {
      throw exception("chunk_gated_delta_rule: seq lengths must be int32");
    }
    d.b = seqlen.shape()[0];

    if (d.b <= 0 || state.shape() != Shape({d.b, d.nv, d.dv, d.dk})) {
      throw exception(
        "chunk_gated_delta_rule: initial_state must be (B, Nv, Dv, Dk)");
    }

    if (with_g) {
      const auto &g = input[6];
      if (g.dtype() != DType::FP32 || g.shape() != Shape({d.t, d.nv})) {
        throw exception("chunk_gated_delta_rule: g must be (T, Nv) fp32");
      }
    }

    return d;
  }
};

/// 双输出,字段顺序即端口顺序:out(0) / final_state(1)。
struct ChunkGatedDeltaRuleOutputs {
  Tensor out;
  Tensor final_state;
};

struct ChunkGatedDeltaRuleBuilder {
  float scale_value;
  bool  with_g;

  template <class... Args>
  ChunkGatedDeltaRuleOutputs operator()(Args... args) const {
    static_assert((std::is_constructible_v<Tensor, Args> && ...),
      "All args must be convertible to Tensor");

    const size_t argc = sizeof...(Args);
    const size_t want = 6 + (with_g ? 1 : 0);
    if (argc != want) {
      throw exception("chunk_gated_delta_rule: expected " + std::to_string(want)
        + " inputs, got " + std::to_string(argc));
    }

    TensorList inputs{args...};
    auto node = std::make_shared<ChunkGatedDeltaRuleNode>(scale_value, with_g);
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

/// 一对端口的主构造器:一次调用创建共享 node,out/final_state 两端口同输入。
/// Each call creates its own node; only sibling ports share identity.
inline ChunkGatedDeltaRuleBuilder chunk_gated_delta_rule(
  float scale_value, bool with_g = false) {
  return {scale_value, with_g};
}

} // namespace forch::op
