#include "forch/ops/conv2d.hpp"
#include "forch-ge-common.hpp"
#include "op-registry.hpp"

#include <string>

namespace {
__attribute__((constructor)) void register_op() {
  forch::detail::GEOpRegistry::register_op<forch::op::Conv2d>(
    [](const forch::detail::GEOpContext &ctx, const forch::op::Conv2d *op) {
      // GE 的 Conv2D 要求 strides 为 4D [N, H, W, C] 序（NCHW 下即
      // [1, sh, sw, 1]）。
      const int64_t strides[] = {1, op->stride, op->stride, 1};
      const int64_t pads[]    = {
        op->padding, op->padding, op->padding, op->padding};
      const int64_t dilations[] = {1, 1, 1, 1};

      EsCTensorHolder *bias = op->has_bias ? ctx.inputs[2] : nullptr;

      // 走 shim：EsConv2D 生成的 ES API 不设置 Conv2D 端口 desc 的
      // format（ND），而 infershape 要求 NCHW。shim 在建节点后用
      // GNode::UpdateInputDesc/UpdateOutputDesc 修正 format。
      EsCTensorHolder *out = forch_ge_conv2d(ctx.inputs[1], ctx.inputs[0], bias,
        strides, 4, pads, 4, dilations, 4, 1, 0);
      if (out == nullptr) {
        throw forch::exception(
          std::string("forch-ge: conv2d failed: ") + forch_ge_last_error());
      }
      return out;
    });
}
} // namespace
