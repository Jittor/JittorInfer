#include "forch/ops/dynamic_block_quant.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "es_DynamicBlockQuant_c.h"

namespace {

__attribute__((constructor)) void register_dynamic_block_quant_op() {
  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::DynamicBlockQuantNode>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::DynamicBlockQuantNode *op) {
      const auto dst_type = static_cast<int64_t>(
        forch::detail::CDtypeDesc(op->dst_dtype).type);
      auto out = EsDynamicBlockQuant(ctx.inputs[0], op->min_scale,
        op->round_mode.c_str(), dst_type, op->row_block_size,
        op->col_block_size, op->dst_type_max);
      return std::vector<EsCTensorHolder *>{out.y, out.scale};
    });
}

} // namespace
