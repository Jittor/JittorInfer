#pragma once

#include "forch/exception.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>

namespace forch::op {

/**
 * Native CANN 9.2 Ascend 950 CausalConv1d (AscendC Register-SIMD fused depthwise
 * causal conv1d + optional SiLU activation + in-place conv_states update).
 *
 * Inputs (packed in order; optional inputs included according to flags):
 *   [0] x                    BF16/FP16  [B, 1, D] (decode) or [T, D] (varlen prefill)
 *   [1] weight               BF16/FP16  [W, D]    W in {2, 3, 4}
 *   [2] conv_states          BF16/FP16  [num_slots, state_len, D] (ref in-place!)
 *   optional: query_start_loc    INT32  [B + 1]   (varlen prefill cumulative offsets)
 *   optional: cache_indices      INT32  [B]       (slot id, or null_block_id to skip)
 *   optional: initial_state_mode INT32  [B]       (1 = read conv_states, 0 = zero init)
 *
 * Outputs:
 *   [0] conv_states          BF16/FP16  [num_slots, state_len, D] (ref-aliased)
 *   [1] y                    BF16/FP16  same shape/dtype as x
 */
struct CausalConv1dNode : public MultiOutputBase {
  std::string activation_mode    = "silu";
  int64_t     null_block_id      = -1;
  bool        with_query_start   = false;
  bool        with_cache_indices = false;
  bool        with_init_mode     = false;

  CausalConv1dNode(std::string act, int64_t null_id, bool has_qsl,
    bool has_cidx, bool has_init)
      : activation_mode(std::move(act)), null_block_id(null_id),
        with_query_start(has_qsl), with_cache_indices(has_cidx),
        with_init_mode(has_init) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    validate(input);
    return index == 0 ? input[2].shape() : input[0].shape();
  }

  DType dtype(const TensorList &input, size_t index) const override {
    validate(input);
    return index == 0 ? input[2].dtype() : input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "CausalConv1dNode(act=" << activation_mode
       << ", null_block_id=" << null_block_id << ')';
  }

private:
  void validate(const TensorList &input) const {
    const size_t want = 3 + (with_query_start ? 1 : 0)
      + (with_cache_indices ? 1 : 0) + (with_init_mode ? 1 : 0);
    if (input.size() != want) {
      throw exception("causal_conv1d: unexpected input count");
    }
    const auto &x  = input[0];
    const auto &w  = input[1];
    const auto &st = input[2];
    if ((x.dim() != 2 && x.dim() != 3) || w.dim() != 2 || st.dim() != 3) {
      throw exception("causal_conv1d: invalid tensor ranks");
    }
    if (x.dtype() != DType::BF16 && x.dtype() != DType::FP16) {
      throw exception("causal_conv1d: x must be bf16 or fp16");
    }
    if (w.dtype() != x.dtype() || st.dtype() != x.dtype()) {
      throw exception("causal_conv1d: weight/conv_states dtype must match x");
    }
    const auto dim = x.shape().back();
    if (w.shape()[1] != dim || st.shape()[2] != dim) {
      throw exception("causal_conv1d: channel dim mismatch");
    }
  }
};

struct CausalConv1dOutputs {
  Tensor conv_states;
  Tensor y;
};

struct CausalConv1dBuilder {
  std::string activation_mode = "silu";
  int64_t     null_block_id   = -1;

  CausalConv1dOutputs operator()(const Tensor &x, const Tensor &weight,
    const Tensor &conv_states,
    std::optional<Tensor> query_start_loc    = std::nullopt,
    std::optional<Tensor> cache_indices      = std::nullopt,
    std::optional<Tensor> initial_state_mode = std::nullopt) const {
    auto node = std::make_shared<CausalConv1dNode>(activation_mode,
      null_block_id, query_start_loc.has_value(), cache_indices.has_value(),
      initial_state_mode.has_value());
    TensorList inputs{x, weight, conv_states};
    if (query_start_loc)
      inputs.push_back(*query_start_loc);
    if (cache_indices)
      inputs.push_back(*cache_indices);
    if (initial_state_mode)
      inputs.push_back(*initial_state_mode);
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline CausalConv1dBuilder causal_conv1d(
  std::string activation_mode = "silu", int64_t null_block_id = -1) {
  return {std::move(activation_mode), null_block_id};
}

} // namespace forch::op
