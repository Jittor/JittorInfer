#include "forch/ops/swiglu.hpp"
#include "op-registry.hpp"

#include "es_SwiGlu_c.h"

namespace {

__attribute__((constructor)) void register_swiglu_op() {
  forch::detail::GEOpRegistry::register_op<forch::op::SwiGlu>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::SwiGlu *op) {
      return EsSwiGlu(ctx.inputs[0], op->dim);
    });
}

} // namespace
