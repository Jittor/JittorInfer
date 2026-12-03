#pragma once
#include <cmath>
#include <forch/ops/cast.hpp>
#include <forch/ops/function.hpp>
#include <forch/ops/recurrent_gated_delta_rule.hpp>
#include <forch/ops/repeat.hpp>
#include <forch/ops/slice.hpp>

namespace finer::models {
// Native recurrence over prepared token-major Q/K/V, beta and log decay g.
// Models own convolution, L2 normalization and learned gates. This adapter
// masks padding and handles kernel state tiling; it returns output/new state
// without registering cache write-back or applying the output gate/projection.
inline std::pair<forch::Tensor, forch::Tensor> flash_attention_gdn_bsnd(
  forch::Tensor q, forch::Tensor k, forch::Tensor v, forch::Tensor beta,
  forch::Tensor g, forch::Tensor state, forch::Tensor lengths,
  forch::Tensor indices, forch::Tensor valid) {
  if (q.dim() != 3 || state.dim() != 4)
    throw forch::exception("flash GDN requires TND query and rank-4 state");
  // One block per slot is tiled to T blocks; block-pool and speculative
  // layouts already own at least T blocks and index them per row.
  const auto rows = q.shape()[0], blocks = state.shape()[0];
  const bool tiled = blocks < rows;
  if (blocks <= 0 || (tiled && rows % blocks != 0)
    || lengths.shape()[0] > blocks)
    throw forch::exception("gdn_attention requires fixed slot packing");
  beta        = forch::op::mul(beta, valid | forch::op::cast(beta.dtype()));
  g           = forch::op::mul(g, valid);
  auto state4 = state;
  auto output = q, final_state = state4;
  {
    // Native recurrence requires BF16 state and BlockNum >= T. Skip identity
    // casts so an in-place BF16 state pool aliases directly into the kernel.
    if (state4.dtype() != forch::DType::BF16)
      state4 = state4 | forch::op::cast(forch::DType::BF16);
    if (tiled)
      state4 = state4 | forch::op::repeat({rows / blocks, 1, 1, 1});
    auto pair = forch::op::recurrent_gated_delta_rule(
      1.0F / std::sqrt(static_cast<float>(q.shape().back())), true)(
      q | forch::op::cast(forch::DType::BF16),
      k | forch::op::cast(forch::DType::BF16),
      v | forch::op::cast(forch::DType::BF16),
      beta | forch::op::cast(forch::DType::BF16), state4, lengths, indices, g);
    output      = pair.out;
    final_state = pair.ref_state;
    if (tiled)
      final_state = final_state
        | forch::op::slice({forch::op::Slice::Interval{0, blocks},
          forch::op::Slice::IntervalAll{}, forch::op::Slice::IntervalAll{},
          forch::op::Slice::IntervalAll{}});
    if (final_state.dtype() != state.dtype())
      final_state = final_state | forch::op::cast(state.dtype());
  }
  return {output | forch::op::cast(v.dtype()), final_state};
}

} // namespace finer::models
