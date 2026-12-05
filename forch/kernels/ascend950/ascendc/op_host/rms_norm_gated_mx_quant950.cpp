#include "../op_kernel/rms_norm_gated_mx_quant950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto *tiling = context->GetTilingData<RmsNormGatedMxQuant950TilingData>();
  const gert::StorageShape *x_shape = context->GetInputShape(0);
  const auto               &s       = x_shape->GetStorageShape();
  const auto               *attrs   = context->GetAttrs();

  const float   *eps_p  = attrs->GetAttrPointer<float>(0);
  const int64_t *gt_p   = attrs->GetAttrPointer<int64_t>(1);
  const float    eps    = eps_p ? *eps_p : 1e-6F;
  const uint32_t gate_t = (gt_p && *gt_p != 0) ? 1U : 0U;

  int64_t total_elems = 1;
  for (size_t i = 0; i < s.GetDimNum(); ++i)
    total_elems *= s.GetDim(i);
  const uint32_t total_rows = static_cast<uint32_t>(total_elems / 128);
  uint32_t       tile_h     = 48U;
  if (total_rows <= 512U) {
    tile_h = 8U;
  } else if (total_rows <= 2048U) {
    tile_h = 16U;
  } else if (total_rows <= 8192U) {
    tile_h = 32U;
  }
  const uint32_t total_tiles = (total_rows + tile_h - 1U) / tile_h;
  const uint32_t bdim =
    std::max<uint32_t>(1U, std::min<uint32_t>(total_tiles, 56U));

  tiling->total_rows = total_rows;
  tiling->tile_h     = tile_h;
  tiling->block_dim  = bdim;
  tiling->eps        = eps;
  tiling->gate_type  = gate_t;

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  ws[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *x_shape = context->GetInputShape(0);
  gert::Shape       *y_shape = context->GetOutputShape(0);
  gert::Shape       *s_shape = context->GetOutputShape(1);
  if (x_shape->GetDimNum() == 3) {
    const int64_t t  = x_shape->GetDim(0);
    const int64_t nv = x_shape->GetDim(1);
    const int64_t hd = x_shape->GetDim(2);
    y_shape->SetDimNum(2);
    y_shape->SetDim(0, t);
    y_shape->SetDim(1, nv * hd);
    s_shape->SetDimNum(3);
    s_shape->SetDim(0, t);
    s_shape->SetDim(1, (nv * hd) / 64);
    s_shape->SetDim(2, 2);
  } else {
    const int64_t t = x_shape->GetDim(0);
    const int64_t d = x_shape->GetDim(1);
    y_shape->SetDimNum(2);
    y_shape->SetDim(0, t);
    y_shape->SetDim(1, d);
    s_shape->SetDimNum(3);
    s_shape->SetDim(0, t);
    s_shape->SetDim(1, d / 64);
    s_shape->SetDim(2, 2);
  }
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_FLOAT8_E4M3FN);
  context->SetOutputDataType(1, ge::DT_FLOAT8_E8M0);
  return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class RmsNormGatedMxQuant950 : public OpDef {
public:
  explicit RmsNormGatedMxQuant950(const char *name) : OpDef(name) {
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("z")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("weight")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT8_E4M3FN})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("mxscale")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT8_E8M0})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6F);
    this->Attr("gate_type").AttrType(OPTIONAL).Int(0);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(RmsNormGatedMxQuant950);
} // namespace ops
