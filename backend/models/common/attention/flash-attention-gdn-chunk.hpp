#pragma once

#include <cmath>
#include <forch/ops/cast.hpp>
#include <forch/ops/chunk_gated_delta_rule.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/select.hpp>

namespace finer::models {

// Compact TND sequences; lengths include the neutral tail on the last active
// sequence. Zero-length slots are selected from the old state because the
// CANN910 kernel clears their final_state. Convolution history is handled by
// GDNCache using real token counts, independently of these operator lengths.
inline std::pair<forch::Tensor, forch::Tensor> flash_attention_gdn_chunk(
  forch::Tensor q, forch::Tensor k, forch::Tensor v, forch::Tensor beta,
  forch::Tensor g, forch::Tensor state, forch::Tensor lengths,
  forch::Tensor valid, forch::Tensor active) {
  auto zero    = forch::op::load_from_vector(std::vector<float>{0}, {1});
  auto zero_bf = zero | forch::op::cast(forch::DType::BF16);
  auto rows    = valid | forch::op::cast(forch::DType::BOOL);
  auto heads   = rows | forch::op::reshape({q.shape()[0], 1, 1});
  auto mask    = [&](forch::Tensor x) {
    return forch::op::select()(
      heads, x | forch::op::cast(forch::DType::BF16), zero_bf);
  };
  auto pair = forch::op::chunk_gated_delta_rule(
    1.F / std::sqrt(static_cast<float>(q.shape().back())), true)(mask(q),
    mask(k), mask(v),
    forch::op::select()(
      rows, beta | forch::op::cast(forch::DType::BF16), zero_bf),
    state, lengths, forch::op::select()(rows, g, zero));
  auto final = forch::op::select()(
    active | forch::op::cast(forch::DType::BOOL), pair.final_state, state);
  return {pair.out | forch::op::cast(v.dtype()), final};
}

} // namespace finer::models
