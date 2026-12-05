#include "../op_kernel/add_rms_norm_block_quant950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto *tiling = context->GetTilingData<AddRmsNormBlockQuant950TilingData>();
  const gert::StorageShape *x_shape = context->GetInputShape(0);
  const auto               &s       = x_shape->GetStorageShape();
  const auto               *attrs   = context->GetAttrs();

  const float *eps_p = attrs->GetAttrPointer<float>(0);
  const float *max_p = attrs->GetAttrPointer<float>(1);
  const float  eps   = eps_p ? *eps_p : 1e-6F;
  const float  dmax  = max_p ? *max_p : 448.0F;

  const size_t   nd = s.GetDimNum();
  const uint32_t H  = static_cast<uint32_t>(s.GetDim(nd - 1));
  uint32_t       T  = 1U;
  for (size_t i = 0; i + 1 < nd; ++i) {
    T *= static_cast<uint32_t>(s.GetDim(i));
  }
  const uint32_t bdim = std::max<uint32_t>(1U, std::min<uint32_t>(T, 56U));

  tiling->num_rows    = T;
  tiling->hidden_size = H;
  tiling->block_dim   = bdim;
  tiling->eps         = eps;
  tiling->dst_max     = dmax;
  tiling->inv_dst_max = 1.0F / dmax;
  tiling->inv_hidden  = 1.0F / static_cast<float>(H);

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  ws[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *x_shape = context->GetInputShape(0);
  const size_t       nd      = x_shape->GetDimNum();
  gert::Shape       *y_shape = context->GetOutputShape(0);
  gert::Shape       *s_shape = context->GetOutputShape(1);
  gert::Shape       *r_shape = context->GetOutputShape(2);
  y_shape->SetDimNum(nd);
  s_shape->SetDimNum(nd);
  r_shape->SetDimNum(nd);
  for (size_t i = 0; i < nd; ++i) {
    const int64_t d = x_shape->GetDim(i);
    y_shape->SetDim(i, d);
    r_shape->SetDim(i, d);
    s_shape->SetDim(i, (i + 1 == nd) ? (d / 128) : d);
  }
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_FLOAT8_E4M3FN);
  context->SetOutputDataType(1, ge::DT_FLOAT);
  context->SetOutputDataType(2, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddRmsNormBlockQuant950 : public OpDef {
public:
  explicit AddRmsNormBlockQuant950(const char *name) : OpDef(name) {
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("residual")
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
    this->Output("res_out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6F);
    this->Attr("dst_type_max").AttrType(OPTIONAL).Float(448.0F);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(AddRmsNormBlockQuant950);
} // namespace ops
