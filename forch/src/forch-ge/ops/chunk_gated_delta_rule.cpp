#include "forch/ops/chunk_gated_delta_rule.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "ge_session_shim.h"

namespace {

__attribute__((constructor)) void register_chunk_gated_delta_rule_op() {
  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::ChunkGatedDeltaRuleNode>(
    [](const forch::detail::GEOpContext       &ctx,
      const forch::op::ChunkGatedDeltaRuleNode *op) {
      EsCTensorHolder *g = op->with_g ? ctx.inputs[6] : nullptr;
      const auto out_shape   = op->shape(ctx.input_tensors, 0);
      const auto out_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 0)).type;
      const auto state_shape = op->shape(ctx.input_tensors, 1);
      const auto state_dtype =
        forch::detail::CDtypeDesc(op->dtype(ctx.input_tensors, 1)).type;
      auto out = forch_ge_create_chunk_gated_delta_rule(ctx.builder,
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], ctx.inputs[3],
        ctx.inputs[4], ctx.inputs[5], g, op->scale_value,
        out_shape.data(), out_shape.size(), out_dtype,
        state_shape.data(), state_shape.size(), state_dtype);
      if (out.out == nullptr || out.final_state == nullptr) {
        throw forch::exception(
          std::string("forch-ge: forch_ge_create_chunk_gated_delta_rule failed: ")
          + forch_ge_last_error());
      }
      return std::vector<EsCTensorHolder *>{out.out, out.final_state};
    });
}

} // namespace
