#include "forch/ops/mxfp8_ops.hpp"
#include "forch-ge-common.hpp"
#include "ge_session_shim.h"
#include "op-registry.hpp"

#include "es_AddRmsNormDynamicMxQuant_c.h"
#include "es_DynamicMxQuant_c.h"

namespace {

__attribute__((constructor)) void register_mxfp8_ops() {
  forch::detail::GEOpRegistry::register_multi_op<forch::op::DynamicMxQuantNode>(
    [](const forch::detail::GEOpContext    &ctx,
      const forch::op::DynamicMxQuantNode *op) -> std::vector<EsCTensorHolder *> {
      const auto dst_type =
        static_cast<int64_t>(forch::detail::CDtypeDesc(op->dst_dtype).type);
      auto out = EsDynamicMxQuant(ctx.inputs[0], op->axis,
        op->round_mode.c_str(), dst_type, op->blocksize, op->scale_alg,
        op->dst_type_max);
      return {out.y, out.mxscale};
    });

  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::AddRmsNormDynamicMxQuantNode>(
    [](const forch::detail::GEOpContext             &ctx,
      const forch::op::AddRmsNormDynamicMxQuantNode *op)
      -> std::vector<EsCTensorHolder *> {
      const auto dst_type =
        static_cast<int64_t>(forch::detail::CDtypeDesc(op->dst_dtype).type);
      auto out = EsAddRmsNormDynamicMxQuant(ctx.inputs[0], ctx.inputs[1],
        ctx.inputs[2], /*beta=*/nullptr, op->epsilon, op->scale_alg,
        op->round_mode.c_str(), dst_type, /*output_rstd=*/false);
      return {out.y, out.x, out.mxscale};
    });

  forch::detail::GEOpRegistry::register_multi_op<forch::op::SwigluMxQuantNode>(
    [](const forch::detail::GEOpContext  &ctx,
      const forch::op::SwigluMxQuantNode *op) -> std::vector<EsCTensorHolder *> {
      const auto y_shape = op->shape(ctx.input_tensors, 0);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto s_shape = op->shape(ctx.input_tensors, 1);
      const auto s_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;
      auto out = forch_ge_create_swiglu_mx_quant(ctx.builder, ctx.inputs[0],
        op->activate_dim, op->activate_left, op->swiglu_mode, op->clamp_limit,
        op->glu_alpha, op->glu_bias, op->group_mode, op->axis,
        static_cast<int64_t>(y_dtype), op->round_mode.c_str(), op->scale_alg,
        op->max_dtype_value, y_shape.data(), y_shape.size(), y_dtype,
        s_shape.data(), s_shape.size(), s_dtype);
      if (out.y == nullptr || out.y_scale == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_swiglu_mx_quant failed: ")
          + forch_ge_last_error());
      }
      return {out.y, out.y_scale};
    });
}

} // namespace
