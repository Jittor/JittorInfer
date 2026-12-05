#include "../op_kernel/rms_norm_gated_block_quant950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto *tiling =
    context->GetTilingData<RmsNormGatedBlockQuant950TilingData>();
  const gert::StorageShape *x_shape = context->GetInputShape(0);
  const auto               &s       = x_shape->GetStorageShape();
  const auto               *attrs   = context->GetAttrs();

  const float *eps_p = attrs->GetAttrPointer<float>(0);
  const float *max_p = attrs->GetAttrPointer<float>(1);
  const float  eps   = eps_p ? *eps_p : 1e-6F;
  const float  dmax  = max_p ? *max_p : 448.0F;

  int64_t total_elems = 1;
  for (size_t i = 0; i < s.GetDimNum(); ++i)
    total_elems *= s.GetDim(i);
  const uint32_t total_rows = static_cast<uint32_t>(total_elems / 128);
  const uint32_t tiles16    = (total_rows + 15U) / 16U;
  const uint32_t bdim = std::max<uint32_t>(1U, std::min<uint32_t>(tiles16, 56U));

  tiling->total_rows  = total_rows;
  tiling->block_dim   = bdim;
  tiling->eps         = eps;
  tiling->dst_max     = dmax;
  tiling->inv_dst_max = 1.0F / dmax;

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
    s_shape->SetDimNum(2);
    s_shape->SetDim(0, t);
    s_shape->SetDim(1, nv);
  } else {
    *y_shape = *x_shape;
    *s_shape = *x_shape;
    s_shape->SetDim(s_shape->GetDimNum() - 1,
      x_shape->GetDim(x_shape->GetDimNum() - 1) / 128);
  }
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_FLOAT8_E4M3FN);
  context->SetOutputDataType(1, ge::DT_FLOAT);
  return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class RmsNormGatedBlockQuant950 : public OpDef {
public:
  explicit RmsNormGatedBlockQuant950(const char *name) : OpDef(name) {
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
    this->Output("scale")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6F);
    this->Attr("dst_type_max").AttrType(OPTIONAL).Float(448.0F);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(RmsNormGatedBlockQuant950);
} // namespace ops
