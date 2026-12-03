#include "forch/ops/scatter_nd_update.hpp"
#include "es_ScatterNdUpdate_c.h"
#include "op-registry.hpp"

namespace {
__attribute__((constructor)) void register_op() {
  forch::detail::GEOpRegistry::register_op<forch::op::ScatterNdUpdate>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::ScatterNdUpdate *) {
      return EsScatterNdUpdate(
        ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], false);
    });
}
} // namespace
