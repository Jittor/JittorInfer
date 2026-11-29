#include "forch/ops/split.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include "es_SplitD_c.h"
#include "es_SplitV_c.h"

namespace {

__attribute__((constructor)) void register_split_ops() {
  forch::detail::GEOpRegistry::register_multi_op<forch::op::SplitDNode>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::SplitDNode *op) {
      const int64_t axis = op->normalized_dim(ctx.input_tensors[0].shape());
      auto out = EsSplitD(ctx.inputs[0], op->num_split, axis, op->num_split);
      std::vector<EsCTensorHolder *> res;
      res.reserve(static_cast<size_t>(out.y_num));
      for (int64_t i = 0; i < out.y_num; ++i)
        res.push_back(out.y[i]);
      return res;
    });

  forch::detail::GEOpRegistry::register_multi_op<forch::op::SplitVNode>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::SplitVNode *op) {
      const int64_t n = static_cast<int64_t>(op->size_splits.size());
      auto out = EsSplitV(ctx.inputs[0], ctx.inputs[1], ctx.inputs[2], n, n);
      std::vector<EsCTensorHolder *> res;
      res.reserve(static_cast<size_t>(out.y_num));
      for (int64_t i = 0; i < out.y_num; ++i)
        res.push_back(out.y[i]);
      return res;
    });
}

} // namespace
