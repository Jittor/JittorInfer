#include "forch/ops/chunk_gated_delta_rule.hpp"
#include "op-registry.hpp"

#include "es_ChunkGatedDeltaRule_c.h" // gen_esb 生成的官方 ES API（见 shim/ 同名 .cpp）

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

/// forch::Shape → C 接口的维度描述(只借指针,op 节点持有该 Shape)。
struct forch_es_dims_t {
  const int64_t *dims;
  int64_t        rank;
};
forch_es_dims_t as_es_dims(const forch::Shape &shape) {
  return forch_es_dims_t{shape.data(), static_cast<int64_t>(shape.size())};
}

__attribute__((constructor)) void register_op() {
  // 双输出(out, final_state):注册为多输出节点,图构建期按 node 指针去重,
  // 每个逻辑算子只发一次 EsChunkGatedDeltaRule。返回顺序必须与公开端口一致。
  //
  forch::detail::GEOpRegistry::register_multi_op<
    forch::op::ChunkGatedDeltaRuleNode>(
    [](const forch::detail::GEOpContext        &ctx,
      const forch::op::ChunkGatedDeltaRuleNode *op) {
      const auto      &inputs      = ctx.inputs;
      EsCTensorHolder *g           = op->with_g ? inputs[6] : nullptr;
      const auto       out_shape   = op->shape(ctx.input_tensors, 0);
      const auto       state_shape = op->shape(ctx.input_tensors, 1);
      const auto       out         = as_es_dims(out_shape);
      const auto       st          = as_es_dims(state_shape);
      auto outs = EsChunkGatedDeltaRule(inputs[0], inputs[1], inputs[2],
        inputs[3], inputs[4], inputs[5], g, out.dims, out.rank, st.dims,
        st.rank, op->scale_value);
      return std::vector<EsCTensorHolder *>{outs.out, outs.final_state};
    });
}

} // namespace
