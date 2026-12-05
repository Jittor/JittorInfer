#include "../op_kernel/ple_gather_fp8950_tiling.h"
#include "register/op_def_registry.h"

#include <algorithm>
#include <cstdint>

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  auto *tiling = context->GetTilingData<PleGatherFp8950TilingData>();
  const auto &table_s = context->GetInputShape(0)->GetStorageShape();
  const auto &idx_s   = context->GetInputShape(1)->GetStorageShape();

  const uint32_t head_dim = static_cast<uint32_t>(table_s.GetDim(1));
  uint32_t       total    = 1U;
  for (size_t i = 0; i < idx_s.GetDimNum(); ++i) {
    total *= static_cast<uint32_t>(idx_s.GetDim(i));
  }
  const uint32_t bdim = std::max<uint32_t>(1U, std::min<uint32_t>(total, 56U));

  tiling->total_lookups = total;
  tiling->head_dim      = head_dim;
  tiling->block_dim     = bdim;

  context->SetBlockDim(bdim);
  size_t *ws = context->GetWorkspaceSizes(1);
  ws[0]      = 0;
  return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *table_s = context->GetInputShape(0);
  const gert::Shape *idx_s   = context->GetInputShape(1);
  gert::Shape       *out_s   = context->GetOutputShape(0);
  const int64_t      T       = idx_s->GetDim(0);
  const int64_t      H_ng    = idx_s->GetDim(1);
  const int64_t      D       = table_s->GetDim(1);
  out_s->SetDimNum(2);
  out_s->SetDim(0, T);
  out_s->SetDim(1, H_ng * D);
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, ge::DT_BF16);
  return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class PleGatherFp8950 : public OpDef {
public:
  explicit PleGatherFp8950(const char *name) : OpDef(name) {
    this->Input("table")
      .ParamType(REQUIRED)
      .DataType({ge::DT_UINT8, ge::DT_INT8, ge::DT_FLOAT8_E4M3FN})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("indices")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("lut")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("out")
      .ParamType(REQUIRED)
      .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_BF16})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(PleGatherFp8950);
} // namespace ops
