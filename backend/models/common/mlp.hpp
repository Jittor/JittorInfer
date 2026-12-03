#pragma once
#include <forch/nn/module.hpp>
#include <forch/nn/parallel_linear.hpp>
#include <forch/ops/batched_mat_mul.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/function.hpp>
#include <forch/ops/mat_mul.hpp>
#include <forch/ops/mxfp8_ops.hpp>
#include <forch/ops/swiglu.hpp>
#include <forch/ops/swiglu_group_quant.hpp>
#include <optional>

namespace finer::models {
// SiLU-gated MLP. gate/up split intermediate channels across ranks; down
// consumes the local slice and all-reduces (a no-op graph edge at TP1).
// When gate_proj and up_proj have no bias, their weights are concatenated
// zero-copy into one HBM tensor and executed as a single matmul + fused SwiGlu.
struct MLP : public forch::nn::Module {
  forch::nn::ColumnParallelLinear *gate_proj;
  forch::nn::ColumnParallelLinear *up_proj;
  forch::nn::RowParallelLinear    *down_proj;
  std::optional<forch::Tensor>     merged_fp8_weight_;
  std::optional<forch::Tensor>     merged_fp8_scale_;
  std::optional<forch::Tensor>     merged_weight_;
  bool                             is_mxfp8_ = false;

  MLP(int64_t hidden_size, int64_t intermediate_size,
    const forch::ProcessGroup &group, forch::DType dtype, bool bias = false) {
    gate_proj = register_loadable("gate_proj",
      forch::nn::ColumnParallelLinear(
        hidden_size, intermediate_size, group, bias, dtype));
    up_proj   = register_loadable("up_proj",
        forch::nn::ColumnParallelLinear(
        hidden_size, intermediate_size, group, bias, dtype));
    down_proj = register_loadable("down_proj",
      forch::nn::RowParallelLinear(
        intermediate_size, hidden_size, group, bias, dtype));
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    if (!gate_proj->has_bias() && !up_proj->has_bias()) {
      if (gate_proj->is_fp8() && up_proj->is_fp8()) {
        merged_fp8_weight_ = forch::op::concat_consts_dim0(
          {gate_proj->weight(), up_proj->weight()});
        merged_fp8_scale_ = forch::op::concat_consts_dim0(
          {gate_proj->fp8_scale_inv(), up_proj->fp8_scale_inv()});
      } else if (!gate_proj->is_fp8() && !up_proj->is_fp8()
        && gate_proj->weight().dtype() == up_proj->weight().dtype()) {
        merged_weight_ = forch::op::concat_consts_dim0(
          {gate_proj->weight(), up_proj->weight()});
      }
    }
  }

  bool is_fp8() const {
    return (merged_fp8_weight_ && merged_fp8_scale_)
      || (gate_proj->is_fp8() && up_proj->is_fp8());
  }

  bool is_mxfp8() const {
    return is_mxfp8_;
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    if (merged_fp8_weight_ && merged_fp8_scale_ && !is_mxfp8_) {
      auto [w_mx, s_mx] = backend.upload_mxfp8_from_block128(
        *merged_fp8_weight_, *merged_fp8_scale_);
      merged_fp8_weight_ = std::move(w_mx);
      merged_fp8_scale_  = std::move(s_mx);
      gate_proj->release_fp8_host_weights();
      up_proj->release_fp8_host_weights();
      is_mxfp8_ = true;
    } else if (gate_proj->is_fp8() && up_proj->is_fp8() && !is_mxfp8_) {
      gate_proj->convert_to_mxfp8(backend);
      up_proj->convert_to_mxfp8(backend);
      is_mxfp8_ = true;
    } else if (include_bf16 && merged_weight_ && !is_mxfp8_
      && merged_weight_->dtype() == forch::DType::BF16
      && merged_weight_->shape().size() == 2
      && merged_weight_->shape()[1] % 64 == 0) {
      auto [w_mx, s_mx]  = backend.upload_mxfp8_from_bf16(*merged_weight_);
      merged_fp8_weight_ = std::move(w_mx);
      merged_fp8_scale_  = std::move(s_mx);
      merged_weight_.reset();
      is_mxfp8_ = true;
    }
    if (down_proj->is_fp8()) {
      down_proj->convert_to_mxfp8(backend);
    } else if (include_bf16) {
      down_proj->convert_bf16_to_mxfp8(backend);
    }
  }

  forch::Tensor forward_prequant(const forch::nn::Fp8QuantizedInput &qx) const {
    if (merged_fp8_weight_ && merged_fp8_scale_) {
      auto gu = forch::nn::fp8_matmul_prequant(
        qx, *merged_fp8_weight_, *merged_fp8_scale_, nullptr);
      if (down_proj->is_mxfp8()) {
        auto sq = forch::op::swiglu_mx_quant(/*activate_left=*/true)(gu);
        return down_proj->forward_prequant(
          {sq.y, sq.mxscale, sq.y.shape(), gu.dtype(), /*is_mxfp8=*/true});
      }
      if (down_proj->is_fp8()) {
        auto sq = forch::op::swiglu_group_quant(
          forch::nn::kFp8BlockSize, forch::DType::FP8_E4M3, 0, 448.0F)(gu);
        return down_proj->forward_prequant(
          {sq.y, sq.scale, sq.y.shape(), gu.dtype(), /*is_mxfp8=*/false});
      }
      return down_proj->forward(gu | forch::op::swiglu(-1));
    }
    if (gate_proj->is_fp8() && up_proj->is_fp8()) {
      return down_proj->forward(forch::op::mul(
        forch::op::silu(gate_proj->forward_prequant(qx)),
        up_proj->forward_prequant(qx)));
    }
    throw forch::exception("MLP::forward_prequant called on non-FP8 layer");
  }

  forch::Tensor forward(const forch::Tensor &input) const {
    if (is_fp8())
      return forward_prequant(is_mxfp8_
          ? forch::nn::fp8_quantize_input_mx(input)
          : forch::nn::fp8_quantize_input(input));
    if (merged_weight_) {
      auto gu = (input.dim() > 2 ? forch::op::batched_mat_mul(false, true)
                                 : forch::op::mat_mul(false, true))(
        input, *merged_weight_);
      return down_proj->forward(gu | forch::op::swiglu(-1));
    }
    return down_proj->forward(forch::op::mul(
      forch::op::silu(gate_proj->forward(input)), up_proj->forward(input)));
  }
};

} // namespace finer::models
