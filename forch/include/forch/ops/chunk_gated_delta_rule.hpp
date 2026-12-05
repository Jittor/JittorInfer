#pragma once

#include "forch/exception.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstddef>
#include <memory>
#include <ostream>
#include <string>

namespace forch::op {

/**
 * Chunked Gated Delta Rule (CANN 9.2 Ascend 950 native AI Core kernel) for
 * high-throughput prefill and mixed prefill/decode batches.
 *
 * Inputs:
 *   [0] query               (T, Nk, Dk)        BF16
 *   [1] key                 (T, Nk, Dk)        BF16
 *   [2] value               (T, Nv, Dv)        BF16   Nv >= Nk && Nv % Nk == 0
 *   [3] beta                (T, Nv)            BF16
 *   [4] initial_state       (B, Nv, Dv, Dk)    BF16 | FP32
 *   [5] actual_seq_lengths  (B,)               INT32  per-sequence lengths (sum <= T)
 *   [6] g (optional)        (T, Nv)            FP32   log decay (alpha = exp(g))
 *
 * Outputs:
 *   [0] out                 (T, Nv, Dv)        BF16
 *   [1] final_state         (B, Nv, Dv, Dk)    initial_state.dtype()
 *
 * Note: For sequences with actual_seq_lengths[b] == 0, the kernel skips the
 * sequence and does not write final_state[b]; callers must preserve those rows
 * (e.g. via op::select).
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

  DType dtype(const TensorList &input, size_t index) const override {
    return index == 0 ? DType::BF16 : input[4].dtype();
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
    for (const auto *t : {&query, &key, &value, &beta}) {
      if (t->dtype() != DType::BF16) {
        throw exception("chunk_gated_delta_rule: q/k/v/beta must be bf16");
      }
    }
    if (state.dtype() != DType::BF16 && state.dtype() != DType::FP32) {
      throw exception(
        "chunk_gated_delta_rule: initial_state must be bf16 or fp32");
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
    if (d.nv < d.nk || d.nv % d.nk != 0) {
      throw exception(
        "chunk_gated_delta_rule: Nv must be a multiple of Nk (>= Nk)");
    }
    if (beta.shape() != Shape({d.t, d.nv})) {
      throw exception("chunk_gated_delta_rule: beta must be (T, Nv)");
    }
    d.b = seqlen.shape()[0];
    if (seqlen.dtype() != DType::INT32) {
      throw exception(
        "chunk_gated_delta_rule: actual_seq_lengths must be int32");
    }
    if (state.shape() != Shape({d.b, d.nv, d.dv, d.dk})) {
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

struct ChunkGatedDeltaRuleOutputs {
  Tensor out;
  Tensor final_state;
};

struct ChunkGatedDeltaRuleBuilder {
  float scale_value;
  bool  with_g;

  ChunkGatedDeltaRuleOutputs operator()(const Tensor &query, const Tensor &key,
    const Tensor &value, const Tensor &beta, const Tensor &initial_state,
    const Tensor &actual_seq_lengths) const {
    if (with_g) {
      throw exception("chunk_gated_delta_rule: with_g=true requires g tensor");
    }
    auto       node = std::make_shared<ChunkGatedDeltaRuleNode>(scale_value, false);
    TensorList inputs{query, key, value, beta, initial_state, actual_seq_lengths};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }

  ChunkGatedDeltaRuleOutputs operator()(const Tensor &query, const Tensor &key,
    const Tensor &value, const Tensor &beta, const Tensor &initial_state,
    const Tensor &actual_seq_lengths, const Tensor &g) const {
    if (!with_g) {
      throw exception("chunk_gated_delta_rule: with_g=false does not accept g");
    }
    auto       node = std::make_shared<ChunkGatedDeltaRuleNode>(scale_value, true);
    TensorList inputs{
      query, key, value, beta, initial_state, actual_seq_lengths, g};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline ChunkGatedDeltaRuleBuilder chunk_gated_delta_rule(
  float scale_value = 1.0F, bool with_g = true) {
  return {scale_value, with_g};
}

} // namespace forch::op
