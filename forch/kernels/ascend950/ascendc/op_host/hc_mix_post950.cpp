#include "../op_kernel/hc_mix_post950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto       *tiling = context->GetTilingData<HcMixPost950TilingData>();
  const auto &ws     = context->GetInputShape(0)->GetStorageShape();
  const auto *attrs  = context->GetAttrs();

  const int64_t *hc_p = attrs->GetAttrPointer<int64_t>(0);
  const int64_t *h_p  = attrs->GetAttrPointer<int64_t>(1);
  const uint32_t hc   = static_cast<uint32_t>(hc_p ? *hc_p : 4);
  const uint32_t T    = static_cast<uint32_t>(ws.GetDim(0));
  const uint32_t H =
    static_cast<uint32_t>((h_p && *h_p > 0) ? *h_p : (ws.GetDim(1) / hc));

  const uint32_t tile_d      = (H % 256U == 0U) ? 256U : 128U;
  const uint32_t tiles_per_t = H / tile_d;
  const uint32_t total_tiles = T * tiles_per_t;
  const uint32_t bdim =
    std::max<uint32_t>(1U, std::min<uint32_t>(total_tiles, 56U));

  tiling->num_tokens  = T;
  tiling->hc_count    = hc;
  tiling->hidden_size = H;
  tiling->tile_d      = tile_d;
  tiling->tiles_per_t = tiles_per_t;
  tiling->block_dim   = bdim;
  tiling->inv_hc      = 1.0F / static_cast<float>(hc);

  context->SetBlockDim(bdim);
  size_t *workspace = context->GetWorkspaceSizes(1);
  workspace[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *ws    = context->GetInputShape(0);
  const auto        *attrs = context->GetAttrs();
  const int64_t     *hc_p  = attrs->GetAttrPointer<int64_t>(0);
  const int64_t      hc    = hc_p ? *hc_p : 4;
  gert::Shape       *os    = context->GetOutputShape(0);
  os->SetDimNum(2);
  os->SetDim(0, ws->GetDim(0));
  os->SetDim(1, ws->GetDim(1) / hc);
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class HcMixPost950 : public OpDef {
public:
  explicit HcMixPost950(const char *name) : OpDef(name) {
    this->Input("w_logits")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("h_norm")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("hc_count").AttrType(OPTIONAL).Int(4);
    this->Attr("hidden_size").AttrType(OPTIONAL).Int(2048);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(HcMixPost950);
} // namespace ops
