#include "forch/ops/custom_ops_950.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "ge_session_shim.h"

namespace {

__attribute__((constructor)) void register_custom_ops_950() {
  forch::detail::GEOpRegistry::register_op<forch::op::GdnDecodeFused950>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::GdnDecodeFused950 *op) {
      const auto out_shape = op->shape(ctx.input_tensors);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_gdn_decode_fused950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], ctx.inputs[3],
        ctx.inputs[4], ctx.inputs[5], ctx.inputs[6], op->scale, op->nk, op->nv,
        op->head_dim, op->eps, out_shape.data(), out_shape.size(), out_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_gdn_decode_fused950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::RmsNormGatedBlockQuant950Node>(
    [](const forch::detail::GEOpContext            &ctx,
      const forch::op::RmsNormGatedBlockQuant950Node *op) {
      const auto y_shape = op->shape(ctx.input_tensors, 0);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto s_shape = op->shape(ctx.input_tensors, 1);
      const auto s_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;
      auto out = forch_ge_create_rms_norm_gated_block_quant950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], op->eps, op->dst_type_max,
        y_shape.data(), y_shape.size(), y_dtype, s_shape.data(), s_shape.size(),
        s_dtype);
      if (out.y == nullptr || out.scale == nullptr) {
        throw forch::exception(
          std::string(
            "forch-ge: forch_ge_create_rms_norm_gated_block_quant950 failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.y, out.scale};
    });

  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::RmsNormGatedMxQuant950Node>(
    [](const forch::detail::GEOpContext         &ctx,
      const forch::op::RmsNormGatedMxQuant950Node *op) {
      const auto y_shape = op->shape(ctx.input_tensors, 0);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto s_shape = op->shape(ctx.input_tensors, 1);
      const auto s_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;
      auto out = forch_ge_create_rms_norm_gated_mx_quant950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], op->eps, op->gate_type,
        y_shape.data(), y_shape.size(), y_dtype, s_shape.data(), s_shape.size(),
        s_dtype);
      if (out.y == nullptr || out.scale == nullptr) {
        throw forch::exception(
          std::string(
            "forch-ge: forch_ge_create_rms_norm_gated_mx_quant950 failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.y, out.scale};
    });

  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::AddRmsNormBlockQuant950Node>(
    [](const forch::detail::GEOpContext           &ctx,
      const forch::op::AddRmsNormBlockQuant950Node *op) {
      const auto y_shape = op->shape(ctx.input_tensors, 0);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto s_shape = op->shape(ctx.input_tensors, 1);
      const auto s_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;
      const auto r_shape = op->shape(ctx.input_tensors, 2);
      const auto r_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 2)).type;
      auto out = forch_ge_create_add_rms_norm_block_quant950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], op->eps, op->dst_type_max,
        y_shape.data(), y_shape.size(), y_dtype, s_shape.data(), s_shape.size(),
        s_dtype, r_shape.data(), r_shape.size(), r_dtype);
      if (out.y == nullptr || out.scale == nullptr || out.res_out == nullptr) {
        throw forch::exception(
          std::string(
            "forch-ge: forch_ge_create_add_rms_norm_block_quant950 failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.y, out.scale, out.res_out};
    });

  forch::detail::GEOpRegistry::register_op<forch::op::CausalConv1dVerify950>(
    [](const forch::detail::GEOpContext     &ctx,
      const forch::op::CausalConv1dVerify950 *op) {
      const auto y_shape = op->shape(ctx.input_tensors);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_causal_conv1d_verify950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], ctx.inputs[3],
        ctx.inputs[4], op->b_slots, y_shape.data(), y_shape.size(), y_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string(
            "forch-ge: forch_ge_create_causal_conv1d_verify950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_op<forch::op::GdnVerifyFused950>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::GdnVerifyFused950 *op) {
      const auto out_shape = op->shape(ctx.input_tensors);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_gdn_verify_fused950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], ctx.inputs[3],
        ctx.inputs[4], ctx.inputs[5], ctx.inputs[6], ctx.inputs[7],
        ctx.inputs[8], op->scale, op->nk, op->nv, op->head_dim, op->b_slots,
        op->eps, out_shape.data(), out_shape.size(), out_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_gdn_verify_fused950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_op<forch::op::QsaSparseAttention950>(
    [](const forch::detail::GEOpContext     &ctx,
      const forch::op::QsaSparseAttention950 *op) {
      const auto out_shape = op->shape(ctx.input_tensors);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_qsa_sparse_attention950(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], ctx.inputs[3],
        op->softmax_scale, out_shape.data(), out_shape.size(), out_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string(
            "forch-ge: forch_ge_create_qsa_sparse_attention950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_op<forch::op::AddArgMax950>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::AddArgMax950     *op) {
      const auto out_shape = op->shape(ctx.input_tensors);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_add_argmax950(ctx.builder, ctx.inputs[0],
        ctx.inputs[1], op->step_idx, out_shape.data(), out_shape.size(),
        out_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_add_argmax950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_op<forch::op::PleGatherFp8950>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::PleGatherFp8950  *op) {
      const auto out_shape = op->shape(ctx.input_tensors);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_ple_gather_fp8950(ctx.builder, ctx.inputs[0],
        ctx.inputs[1], ctx.inputs[2], out_shape.data(), out_shape.size(),
        out_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_ple_gather_fp8950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_op<forch::op::HcMixPost950>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::HcMixPost950     *op) {
      const auto out_shape = op->shape(ctx.input_tensors);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors)).type;
      auto *out = forch_ge_create_hc_mix_post950(ctx.builder, ctx.inputs[0],
        ctx.inputs[1], op->hc_count, op->hidden_size, out_shape.data(),
        out_shape.size(), out_dtype);
      if (out == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_hc_mix_post950 failed: ")
          + forch_ge_last_error());
      }
      return out;
    });

  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::HcCombineNorm950Node>(
    [](const forch::detail::GEOpContext       &ctx,
      const forch::op::HcCombineNorm950Node   *op) {
      const auto out_shape = op->shape(ctx.input_tensors, 0);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      auto out = forch_ge_create_hc_combine_norm950(ctx.builder, ctx.inputs[0],
        ctx.inputs[1], ctx.inputs[2], ctx.inputs[3], op->hc_count,
        op->hidden_size, op->eps, op->emit_norm, out_shape.data(),
        out_shape.size(), out_dtype);
      if (out.new_residual == nullptr || out.next_h_norm == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_hc_combine_norm950 failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.new_residual, out.next_h_norm};
    });
}

} // namespace
