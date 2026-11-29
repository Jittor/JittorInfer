#include "forch/ops/quant_mat_mul.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "es_QuantBatchMatmulV3_c.h"

namespace {

__attribute__((constructor)) void register_quant_mat_mul_op() {
  forch::detail::GEOpRegistry::register_op<forch::op::QuantMatMul>(
    [](const forch::detail::GEOpContext &ctx,
      const forch::op::QuantMatMul      *op) {
      const auto dst_dtype = static_cast<int64_t>(
        forch::detail::CDtypeDesc(op->out_dtype).type);
      EsCTensorHolder *bias = ctx.inputs.size() >= 5 ? ctx.inputs[4] : nullptr;
      return EsQuantBatchMatmulV3(
        /*x1=*/ctx.inputs[0],
        /*x2=*/ctx.inputs[1],
        /*scale=*/ctx.inputs[3],
        /*offset=*/nullptr,
        /*bias=*/bias,
        /*pertoken_scale=*/ctx.inputs[2],
        /*dtype=*/dst_dtype,
        /*transpose_x1=*/op->transpose_x1,
        /*transpose_x2=*/op->transpose_x2,
        /*group_size=*/op->group_size);
    });
}

} // namespace
