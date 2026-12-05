#include "../op_kernel/causal_conv1d_verify950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto *tiling = context->GetTilingData<CausalConv1dVerify950TilingData>();
  const gert::StorageShape *x_shape = context->GetInputShape(0);
  const auto               &s       = x_shape->GetStorageShape();
  const auto               *attrs   = context->GetAttrs();

  const uint32_t D       = static_cast<uint32_t>(s.GetDim(0));
  const uint32_t M       = static_cast<uint32_t>(s.GetDim(1));
  const uint32_t C       = static_cast<uint32_t>(s.GetDim(2));
  const uint32_t b_slots = static_cast<uint32_t>(*attrs->GetAttrPointer<int64_t>(0));

  constexpr uint32_t kTileC = 512U;
  const uint32_t     nTiles = D * ((C + kTileC - 1U) / kTileC);
  const uint32_t     bdim   = std::max<uint32_t>(1U, std::min<uint32_t>(nTiles, 56U));

  tiling->D         = D;
  tiling->M         = M;
  tiling->C         = C;
  tiling->b_slots   = b_slots;
  tiling->block_dim = bdim;

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  ws[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  *context->GetOutputShape(0) = *context->GetInputShape(0);
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class CausalConv1dVerify950 : public OpDef {
public:
  explicit CausalConv1dVerify950(const char *name) : OpDef(name) {
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("weight")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("conv_states")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("in_slots")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT32})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("out_sids")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT32})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("b_slots").Int();

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(CausalConv1dVerify950);
} // namespace ops
