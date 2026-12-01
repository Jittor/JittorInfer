#include "forch/ops/topk.hpp"
#include "op-registry.hpp"

#include "es_ArgMaxWithValue_c.h"
#include "es_TopK_c.h"

namespace {

__attribute__((constructor)) void register_topk_ops() {
  // TopK 一次内核同时算出 values + indices:注册为多输出节点,图构建期
  // 由 GEGraphBuilder 按 node 指针去重,保证每个逻辑 topk 只有一个算子。
  // 当 k == 1 时走 ArgMaxWithValue,避免通用 TopK 排序开销（对 248K vocab 提速 ~10x）。
  forch::detail::GEOpRegistry::register_multi_op<forch::op::TopKNode>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::TopKNode *op) {
      if (op->k == 1) {
        const auto rank =
          static_cast<int64_t>(ctx.input_tensors[0].shape().size());
        const int64_t axis = op->dim < 0 ? op->dim + rank : op->dim;
        auto out = EsArgMaxWithValue(
          ctx.inputs[0], axis, /*keep_dims=*/true, C_DataType::C_DT_INT64);
        return std::vector<EsCTensorHolder *>{out.values, out.indice};
      }
      auto *k_tensor = EsCreateScalarInt64(ctx.builder, op->k);
      auto  out =
        EsTopK(ctx.inputs[0], k_tensor, op->sorted, /*largest=*/true, op->dim);
      return std::vector<EsCTensorHolder *>{out.values, out.indices};
    });
}

} // namespace
