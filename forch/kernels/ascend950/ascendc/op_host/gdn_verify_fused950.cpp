#include "../op_kernel/gdn_verify_fused950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto *tiling = context->GetTilingData<GdnVerifyFused950TilingData>();
  const gert::StorageShape *qkv_shape = context->GetInputShape(0);
  const auto               &s         = qkv_shape->GetStorageShape();
  const auto               *attrs     = context->GetAttrs();

  const float    scale   = *attrs->GetAttrPointer<float>(0);
  const int64_t  nk      = *attrs->GetAttrPointer<int64_t>(1);
  const int64_t  nv      = *attrs->GetAttrPointer<int64_t>(2);
  const int64_t  hd      = *attrs->GetAttrPointer<int64_t>(3);
  const int64_t  b_slots = *attrs->GetAttrPointer<int64_t>(4);
  const float   *eps_p   = attrs->GetAttrPointer<float>(5);
  const float    eps     = eps_p ? *eps_p : 1e-6F;

  const uint32_t D       = static_cast<uint32_t>(s.GetDim(0));
  const uint32_t M       = static_cast<uint32_t>(s.GetDim(1));
  const uint32_t qkv_dim = static_cast<uint32_t>(s.GetDim(2));
  const uint32_t total   = D * static_cast<uint32_t>(nv);
  // MIX_AIC_1_2: launch up to 28 AI Core blocks (each pairs 1 AIC Cube + 2 AIV).
  const uint32_t bdim    = std::max<uint32_t>(1U, std::min<uint32_t>(total, 28U));

  tiling->D         = D;
  tiling->M         = M;
  tiling->nk        = static_cast<uint32_t>(nk);
  tiling->nv        = static_cast<uint32_t>(nv);
  tiling->hd        = static_cast<uint32_t>(hd);
  tiling->qkv_dim   = qkv_dim;
  tiling->b_slots       = static_cast<uint32_t>(b_slots);
  tiling->block_dim     = bdim;
  tiling->rep_buf_slots = static_cast<uint32_t>(
    context->GetInputShape(5)->GetStorageShape().GetDim(2));
  tiling->scale         = scale;
  tiling->eps           = eps;

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  ws[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *qkv_shape = context->GetInputShape(0);
  const auto        *attrs     = context->GetAttrs();
  const int64_t      nv        = *attrs->GetAttrPointer<int64_t>(2);
  const int64_t      hd        = *attrs->GetAttrPointer<int64_t>(3);
  gert::Shape       *y_shape   = context->GetOutputShape(0);
  y_shape->SetDimNum(4);
  y_shape->SetDim(0, qkv_shape->GetDim(0));
  y_shape->SetDim(1, qkv_shape->GetDim(1));
  y_shape->SetDim(2, nv);
  y_shape->SetDim(3, hd);
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class GdnVerifyFused950 : public OpDef {
public:
  explicit GdnVerifyFused950(const char *name) : OpDef(name) {
    this->Input("mixed_qkv")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("ba")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("neg_exp_a")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("dt_bias")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("state")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("replay_buf")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("in_slots")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT32})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("out_slots")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT32})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("replay_counts")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT32})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("scale").Float();
    this->Attr("nk").Int();
    this->Attr("nv").Int();
    this->Attr("head_dim").Int();
    this->Attr("b_slots").Int();
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6F);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(GdnVerifyFused950);
} // namespace ops
