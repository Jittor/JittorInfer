#pragma once
#include <cmath>
#include <optional>
#include <forch/ops/cast.hpp>
#include <forch/ops/chunk_gated_delta_rule.hpp>
#include <forch/ops/function.hpp>
#include <forch/ops/recurrent_gated_delta_rule.hpp>
#include <forch/ops/repeat.hpp>
#include <forch/ops/select.hpp>
#include <forch/ops/slice.hpp>

namespace finer::models {
// Native recurrence over prepared token-major Q/K/V, beta and log decay g.
// Models own convolution, L2 normalization and learned gates. Supports both
// front-packed Compact Decode (rows <= slots, lengths=[1..1,0..0], valid=nullopt)
// and legacy SlotOrdered decode (rows % slots == 0, valid mask).
inline std::pair<forch::Tensor, forch::Tensor> flash_attention_gdn_bsnd(
  forch::Tensor q, forch::Tensor k, forch::Tensor v, forch::Tensor beta,
  forch::Tensor g, forch::Tensor state, forch::Tensor lengths,
  forch::Tensor indices, std::optional<forch::Tensor> valid = std::nullopt) {
  if (q.dim() != 3 || state.dim() != 4)
    throw forch::exception("flash GDN requires TND query and rank-4 state");
  const auto rows = q.shape()[0], slots = state.shape()[0];
  if (slots <= 0 || (rows > slots && rows % slots != 0))
    throw forch::exception("gdn_attention: incompatible rows and state slots");
  auto as_bf16 = [](const forch::Tensor &t) {
    return t.dtype() == forch::DType::BF16
      ? t
      : (t | forch::op::cast(forch::DType::BF16));
  };
  if (valid.has_value()) {
    beta = forch::op::mul(beta, *valid | forch::op::cast(beta.dtype()));
    g    = forch::op::mul(g, *valid);
  }
  auto state4 = as_bf16(state);
  if (rows > slots)
    state4 = state4 | forch::op::repeat({rows / slots, 1, 1, 1});
  auto pair = forch::op::recurrent_gated_delta_rule(
    1.0F / std::sqrt(static_cast<float>(q.shape().back())), true)(
    as_bf16(q), as_bf16(k), as_bf16(v), as_bf16(beta), state4, lengths,
    indices, g);
  auto output      = pair.out;
  auto final_state = pair.ref_state;
  if (rows > slots)
    final_state = final_state
      | forch::op::slice({forch::op::Slice::Interval{0, slots},
        forch::op::Slice::IntervalAll{}, forch::op::Slice::IntervalAll{},
        forch::op::Slice::IntervalAll{}});
  if (state.dtype() != forch::DType::BF16)
    final_state = final_state | forch::op::cast(state.dtype());
  if (v.dtype() != forch::DType::BF16)
    output = output | forch::op::cast(v.dtype());
  return {output, final_state};
}

// Native chunked recurrence (CANN 9.2 ChunkGatedDeltaRule) over compact
// token-major Q/K/V, beta and log decay g. Sequences are packed contiguously
// at [0, sum(lengths)) and trailing padding rows are skipped by the kernel.
// Preserve initial_state[b] via SelectV2 when slot_active[b] == false, because
// ChunkGatedDeltaRule can corrupt final_state[b] for length-0 slots when
// sum(lengths) == T (full-budget chunked prefill).
inline std::pair<forch::Tensor, forch::Tensor> flash_attention_gdn_chunk(
  forch::Tensor q, forch::Tensor k, forch::Tensor v, forch::Tensor beta,
  forch::Tensor g, forch::Tensor state, forch::Tensor lengths,
  const std::optional<forch::Tensor> &slot_active = std::nullopt) {
  if (q.dim() != 3 || state.dim() != 4)
    throw forch::exception("chunk GDN requires TND query and rank-4 state");
  auto as_bf16 = [](const forch::Tensor &t) {
    return t.dtype() == forch::DType::BF16
      ? t
      : (t | forch::op::cast(forch::DType::BF16));
  };
  auto state_bf    = as_bf16(state);
  auto pair        = forch::op::chunk_gated_delta_rule(
    1.0F / std::sqrt(static_cast<float>(q.shape().back())), true)(
    as_bf16(q), as_bf16(k), as_bf16(v), as_bf16(beta), state_bf, lengths, g);
  auto final_state = slot_active
    ? forch::op::select()(*slot_active, pair.final_state, state_bf)
    : pair.final_state;
  if (state.dtype() != forch::DType::BF16)
    final_state = final_state | forch::op::cast(state.dtype());
  auto output = pair.out;
  if (v.dtype() != forch::DType::BF16)
    output = output | forch::op::cast(v.dtype());
  return {output, final_state};
}

} // namespace finer::models
