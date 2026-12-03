#include "forch/ops/gelu.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "es_GeluV2_c.h"

namespace {
__attribute__((constructor)) void register_op() {
  forch::detail::GEOpRegistry::register_op<forch::op::Gelu>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::Gelu *op) {
      const char *approximate =
        op->approximate == forch::op::Gelu::Approximate::Tanh ? "tanh" : "none";
      return EsGeluV2(ctx.inputs[0], approximate);
    });
}
} // namespace
