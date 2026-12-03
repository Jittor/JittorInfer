#include "forch/ops/layer_norm.hpp"
#include "es_LayerNorm_c.h"
#include "op-registry.hpp"

namespace {
__attribute__((constructor)) void register_op() {
  forch::detail::GEOpRegistry::register_op<forch::op::LayerNorm>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::LayerNorm *op) {
      return EsLayerNorm(
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], -1, -1, op->eps)
        .y;
    });
}
} // namespace
