#pragma once
#include <forch/nn/parallel_linear.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/collective.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/function.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/permute.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/topk.hpp>

namespace finer::models {
// Vocabulary rows split evenly across ranks (vocab % tp == 0, enforced by
// ColumnParallelLinear). Inheriting keeps the checkpoint key, including tied
// embedding keys. Each rank takes a local TopK; the gathered candidates are
// reduced to the global TopK with vocabulary IDs.
class VocabParallelLMHead : public forch::nn::ColumnParallelLinear {
public:
  VocabParallelLMHead(int64_t hidden, int64_t vocab, int64_t top_k,
    const forch::ProcessGroup &group, forch::DType dtype)
      : ColumnParallelLinear(hidden, vocab, group, false, dtype),
        top_k_(top_k) {}

  template <typename BackendT>
  void init_mxfp8_draft(BackendT &backend, bool use_for_main = false) {
    if (use_for_main)
      use_mxfp8_main_ = true;
    if (draft_mx_w_.has_value() || is_fp8() || local_in_features() % 64 != 0)
      return;
    if (weight().dtype() != forch::DType::BF16)
      return;
    auto [w_mx, s_mx] = backend.upload_mxfp8_from_bf16(weight());
    draft_mx_w_       = std::move(w_mx);
    draft_mx_s_       = std::move(s_mx);
  }

  forch::op::TopKOutputs forward(const forch::Tensor &hidden) const {
    if (use_mxfp8_main_ && draft_mx_w_ && draft_mx_s_
      && hidden.dtype() == forch::DType::BF16) {
      return forward_topk_draft(hidden, top_k_);
    }
    return forward_topk(hidden, top_k_);
  }

  /// Draft-only raw logits projection (BF16 or MXFP8 when initialized) for
  /// drafters such as DSpark2 that add a Markov bigram bias before TopK.
  bool has_mxfp8_draft() const {
    return draft_mx_w_.has_value() && draft_mx_s_.has_value();
  }

  forch::Tensor forward_logits_draft_prequant(
    const forch::nn::Fp8QuantizedInput &qx) const {
    return forch::nn::fp8_matmul_prequant(
      qx, *draft_mx_w_, *draft_mx_s_, nullptr);
  }

  forch::Tensor forward_logits_draft(const forch::Tensor &hidden) const {
    if (draft_mx_w_ && draft_mx_s_ && hidden.dtype() == forch::DType::BF16) {
      auto qx = forch::nn::fp8_quantize_input_mx(hidden);
      return forch::nn::fp8_matmul_prequant(
        qx, *draft_mx_w_, *draft_mx_s_, nullptr);
    }
    return ColumnParallelLinear::forward(hidden);
  }

  /// Draft-only projection for speculative MTP heads: uses an MXFP8 copy of
  /// lm_head when initialized (halving 2.54 GB BF16 HBM traffic while keeping
  /// the main model's verification lm_head in exact BF16).
  forch::op::TopKOutputs forward_topk_draft(
    const forch::Tensor &hidden, int64_t k) const {
    if (!draft_mx_w_ || !draft_mx_s_ || hidden.dtype() != forch::DType::BF16)
      return forward_topk(hidden, k);
    auto qx     = forch::nn::fp8_quantize_input_mx(hidden);
    auto logits = forch::nn::fp8_matmul_prequant(
      qx, *draft_mx_w_, *draft_mx_s_, nullptr);
    return reduce_topk(logits, k);
  }

  forch::op::TopKOutputs forward_topk(
    const forch::Tensor &hidden, int64_t k) const {
    auto logits = ColumnParallelLinear::forward(hidden);
    return reduce_topk(logits, k);
  }

private:
  forch::op::TopKOutputs reduce_topk(
    const forch::Tensor &logits, int64_t k) const {
    using namespace forch;
    if (group().world_size() == 1)
      return op::topk(k, -1, true)(logits);

    const auto world   = group().world_size();
    const auto rows    = logits.shape()[0];
    const auto local_k = std::min(k, local_out_features());
    auto local = op::topk(local_k, -1, true)(logits | op::cast(DType::FP32));
    auto ids   = op::add(local.indices | op::cast(DType::INT64),
        op::load_from_vector(
        std::vector<int64_t>{group().rank_id() * local_out_features()}, {}));
    // all_gather stacks ranks on dim 0; regroup candidates per token row.
    const auto width      = world * local_k;
    auto       rows_first = [&](const Tensor &x) {
      return op::all_gather(x, group()) | op::reshape({world, rows, local_k})
        | op::permute({1, 0, 2}) | op::reshape({rows, width});
    };
    auto candidates = rows_first(ids);
    auto result     = op::topk(k, -1, true)(rows_first(local.values));
    // TopK indices address candidate columns, not vocabulary IDs. Flatten
    // with a row offset so each token selects its own gathered candidates.
    std::vector<int64_t> offsets(rows);
    for (int64_t row = 0; row < rows; ++row)
      offsets[row] = row * width;
    auto positions = op::add(result.indices | op::cast(DType::INT64),
                       op::load_from_vector(std::move(offsets), {rows, 1}))
      | op::reshape({rows * k});
    auto global_ids =
      op::index_select(0)(candidates | op::reshape({rows * width}), positions)
      | op::reshape({rows, k});
    return {result.values, global_ids};
  }

  int64_t                      top_k_;
  bool                         use_mxfp8_main_ = false;
  std::optional<forch::Tensor> draft_mx_w_;
  std::optional<forch::Tensor> draft_mx_s_;
};

} // namespace finer::models
