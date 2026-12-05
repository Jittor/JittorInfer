#include "../op_kernel/hc_combine_norm950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto       *tiling = context->GetTilingData<HcCombineNorm950TilingData>();
  const auto &bs     = context->GetInputShape(0)->GetStorageShape();
  const auto *attrs  = context->GetAttrs();

  const int64_t *hc_p   = attrs->GetAttrPointer<int64_t>(0);
  const int64_t *h_p    = attrs->GetAttrPointer<int64_t>(1);
  const float   *eps_p  = attrs->GetAttrPointer<float>(2);
  const int64_t *en_p   = attrs->GetAttrPointer<int64_t>(3);
  const uint32_t T      = static_cast<uint32_t>(bs.GetDim(0));
  const uint32_t H      = static_cast<uint32_t>((h_p && *h_p > 0) ? *h_p : bs.GetDim(1));
  const uint32_t hc     = static_cast<uint32_t>(hc_p ? *hc_p : 4);
  const float    eps    = eps_p ? *eps_p : 1e-6F;
  const uint32_t emit_n = (en_p && *en_p == 0) ? 0U : 1U;

  const uint32_t total_rows = T * hc;
  const uint32_t bdim =
    std::max<uint32_t>(1U, std::min<uint32_t>(total_rows, 56U));

  tiling->num_tokens  = T;
  tiling->hc_count    = hc;
  tiling->hidden_size = H;
  tiling->block_dim   = bdim;
  tiling->emit_norm   = emit_n;
  tiling->eps         = eps;
  tiling->inv_hidden  = 1.0F / static_cast<float>(H);

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  ws[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *rs  = context->GetInputShape(1);
  gert::Shape       *o0  = context->GetOutputShape(0);
  gert::Shape       *o1  = context->GetOutputShape(1);
  o0->SetDimNum(2);
  o0->SetDim(0, rs->GetDim(0));
  o0->SetDim(1, rs->GetDim(1));
  o1->SetDimNum(2);
  o1->SetDim(0, rs->GetDim(0));
  o1->SetDim(1, rs->GetDim(1));
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  context->SetOutputDataType(1, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class HcCombineNorm950 : public OpDef {
public:
  explicit HcCombineNorm950(const char *name) : OpDef(name) {
    this->Input("block_out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("residual")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("inject_logits")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("next_norm_w")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("new_residual")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("next_h_norm")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("hc_count").AttrType(OPTIONAL).Int(4);
    this->Attr("hidden_size").AttrType(OPTIONAL).Int(2048);
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6F);
    this->Attr("emit_norm").AttrType(OPTIONAL).Int(1);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(HcCombineNorm950);
} // namespace ops
