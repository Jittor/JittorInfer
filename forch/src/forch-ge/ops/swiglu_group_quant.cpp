#include "forch/ops/swiglu_group_quant.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "ge_session_shim.h"

namespace {

__attribute__((constructor)) void register_swiglu_group_quant_op() {
  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::SwigluGroupQuantNode>(
    [](const forch::detail::GEOpContext     &ctx,
      const forch::op::SwigluGroupQuantNode *op) {
      const auto y_shape = op->shape(ctx.input_tensors, 0);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto s_shape = op->shape(ctx.input_tensors, 1);
      const auto s_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;
      const auto orig_dtype =
        forch::detail::CDtypeDesc(ctx.input_tensors[0].dtype()).type;

      auto out = forch_ge_create_swiglu_group_quant(ctx.builder, ctx.inputs[0],
        static_cast<int64_t>(y_dtype), op->quant_mode, op->block_size,
        op->round_scale, op->clamp_limit, op->dst_type_max, op->output_origin,
        op->alpha, op->bias, y_shape.data(), y_shape.size(), y_dtype,
        s_shape.data(), s_shape.size(), s_dtype, orig_dtype);
      if (out.y == nullptr || out.y_scale == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_swiglu_group_quant failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.y, out.y_scale};
    });
}

} // namespace
