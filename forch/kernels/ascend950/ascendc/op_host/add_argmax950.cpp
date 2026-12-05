#include "../op_kernel/add_argmax950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto                     *tiling   = context->GetTilingData<AddArgMax950TilingData>();
  const gert::StorageShape *bias_shp = context->GetInputShape(1);
  const auto               &bs       = bias_shp->GetStorageShape();
  const auto               *attrs    = context->GetAttrs();
  const int64_t             step_idx = *attrs->GetAttrPointer<int64_t>(0);

  const uint32_t D = static_cast<uint32_t>(bs.GetDim(0));
  const uint32_t V = static_cast<uint32_t>(bs.GetDim(1));

  constexpr uint32_t kMaxAiv = 56U;
  uint32_t parts = 1U;
  uint32_t bdim  = 1U;
  if (D < kMaxAiv && D > 0U && V >= 8192U) {
    parts = std::min<uint32_t>(kMaxAiv / D, 56U);
    if (parts < 1U) parts = 1U;
    bdim = D * parts;
  } else {
    parts = 1U;
    bdim  = std::max<uint32_t>(1U, std::min<uint32_t>(D, kMaxAiv));
  }

  tiling->D         = D;
  tiling->V         = V;
  tiling->step_idx  = static_cast<uint32_t>(step_idx);
  tiling->parts     = parts;
  tiling->block_dim = bdim;

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  // Reserve 16 MB Ascend C system workspace (required by SyncAll / GetUserWorkspace)
  // plus 32B per (d, p) partial reduction slot.
  constexpr size_t kSysWorkspaceBytes = 16U * 1024U * 1024U;
  ws[0] = (parts > 1U)
    ? (kSysWorkspaceBytes + static_cast<size_t>(D) * parts * 32U + 4096U)
    : 0U;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *bias_shape = context->GetInputShape(1);
  gert::Shape       *out_shape  = context->GetOutputShape(0);
  out_shape->SetDimNum(2);
  out_shape->SetDim(0, bias_shape->GetDim(0));
  out_shape->SetDim(1, 1);
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_INT64);
  return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddArgMax950 : public OpDef {
public:
  explicit AddArgMax950(const char *name) : OpDef(name) {
    this->Input("base_logits")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("bias")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT64})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("step_idx").AttrType(OPTIONAL).Int(0);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(AddArgMax950);
} // namespace ops
