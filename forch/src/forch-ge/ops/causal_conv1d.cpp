#include "forch/ops/causal_conv1d.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "ge_session_shim.h"

namespace {

__attribute__((constructor)) void register_causal_conv1d_op() {
  forch::detail::GEOpRegistry::register_multi_op<forch::op::CausalConv1dNode>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::CausalConv1dNode *op) {
      size_t           cur  = 3;
      EsCTensorHolder *qsl  = op->with_query_start ? ctx.inputs[cur++] : nullptr;
      EsCTensorHolder *cidx = op->with_cache_indices ? ctx.inputs[cur++] : nullptr;
      EsCTensorHolder *init = op->with_init_mode ? ctx.inputs[cur++] : nullptr;

      const auto st_shape = op->shape(ctx.input_tensors, 0);
      const auto st_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto y_shape = op->shape(ctx.input_tensors, 1);
      const auto y_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;

      auto out = forch_ge_create_causal_conv1d(ctx.builder, ctx.inputs[0],
        ctx.inputs[1], ctx.inputs[2], /*bias=*/nullptr, qsl, cidx, init,
        /*num_accepted_tokens=*/nullptr, op->activation_mode.c_str(),
        op->null_block_id, st_shape.data(), st_shape.size(), st_dtype,
        y_shape.data(), y_shape.size(), y_dtype);
      if (out.conv_states == nullptr || out.y == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_causal_conv1d failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.conv_states, out.y};
    });
}

} // namespace
