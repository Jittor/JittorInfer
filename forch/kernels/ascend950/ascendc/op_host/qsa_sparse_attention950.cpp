#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(QsaSparseAttention950TilingData)
TILING_DATA_FIELD_DEF(int32_t, R);
TILING_DATA_FIELD_DEF(int32_t, Hq);
TILING_DATA_FIELD_DEF(int32_t, Hkv);
TILING_DATA_FIELD_DEF(int32_t, group);
TILING_DATA_FIELD_DEF(int32_t, groupChunks);
TILING_DATA_FIELD_DEF(int32_t, N);
TILING_DATA_FIELD_DEF(int32_t, S);
TILING_DATA_FIELD_DEF(int32_t, numTiles);
TILING_DATA_FIELD_DEF(int32_t, splits);
TILING_DATA_FIELD_DEF(int32_t, tilesPerSplit);
TILING_DATA_FIELD_DEF(int32_t, numAic);
TILING_DATA_FIELD_DEF(uint32_t, scaleBits);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QsaSparseAttention950, QsaSparseAttention950TilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  QsaSparseAttention950TilingData tiling;
  const auto *qShape = context->GetInputShape(0);
  const auto *kShape = context->GetInputShape(1);
  const auto *slotsShape = context->GetInputShape(3);
  if (qShape == nullptr || kShape == nullptr || slotsShape == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const auto &qDim = qShape->GetStorageShape();
  const auto &kDim = kShape->GetStorageShape();
  const auto &sDim = slotsShape->GetStorageShape();

  int32_t R = static_cast<int32_t>(qDim.GetDim(0));
  int32_t Hq = static_cast<int32_t>(qDim.GetDim(1));
  int32_t D = static_cast<int32_t>(qDim.GetDim(2));
  int32_t N = static_cast<int32_t>(kDim.GetDim(0));
  int32_t Hkv = static_cast<int32_t>(kDim.GetDim(1));
  int32_t S = static_cast<int32_t>(sDim.GetDim(1));

  if (D != 256 || Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) {
    return ge::GRAPH_FAILED;
  }

  int32_t group = Hq / Hkv;
  int32_t groupChunks = (group + 15) / 16;
  int32_t numTiles = (S + 63) / 64;

  float scale = 0.0625f; // 1 / sqrt(256)
  const auto *attrs = context->GetAttrs();
  if (attrs != nullptr) {
    const float *scalePtr = attrs->GetAttrPointer<float>(0);
    if (scalePtr != nullptr && *scalePtr > 0.0f) {
      scale = *scalePtr;
    }
  }
  uint32_t scaleBits = 0;
  std::memcpy(&scaleBits, &scale, sizeof(float));

  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  int32_t numAic = static_cast<int32_t>(platform.GetCoreNumAic());
  if (numAic <= 0) {
    numAic = 28;
  }

  // General wave-balanced single-launch split-K cost model:
  // Minimize critical-path tiles per AIC = ceil(units*s / numAic) * ceil(numTiles / s)
  // plus a small merge/sync overhead term (~2 tile-equivalents when s > 1).
  // Skip split-K for large prefill batches (units >= 2 * numAic) where rows are
  // already abundant and causal tails may be short.
  int64_t units = static_cast<int64_t>(R) * Hkv * groupChunks;
  int32_t splits = 1;
  if (units > 0 && N > 0 && numTiles > 1 && units < 2 * numAic) {
    int32_t maxS = std::min(16, numTiles);
    int64_t bestCost = ((units + numAic - 1) / numAic) * numTiles * 10;
    for (int32_t s = 2; s <= maxS; ++s) {
      int64_t tasks = units * s;
      int64_t waves = (tasks + numAic - 1) / numAic;
      int64_t tps = (numTiles + s - 1) / s;
      // Add ~1.5 tile-equivalents for SyncAll + parallel AIV merge + workspace write.
      int64_t cost = waves * tps * 10 + 15;
      if (cost < bestCost) {
        bestCost = cost;
        splits = s;
      }
    }
  }
  int32_t tilesPerSplit = (splits > 0 && numTiles > 0)
                              ? (numTiles + splits - 1) / splits
                              : 0;

  tiling.set_R(R);
  tiling.set_Hq(Hq);
  tiling.set_Hkv(Hkv);
  tiling.set_group(group);
  tiling.set_groupChunks(groupChunks);
  tiling.set_N(N);
  tiling.set_S(S);
  tiling.set_numTiles(numTiles);
  tiling.set_splits(splits);
  tiling.set_tilesPerSplit(tilesPerSplit);
  tiling.set_numAic(numAic);
  tiling.set_scaleBits(scaleBits);

  context->SetBlockDim(static_cast<uint32_t>(numAic));
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                      context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws != nullptr) {
    size_t sysWs = platform.GetLibApiWorkSpaceSize();
    size_t userWs = 0;
    if (splits > 1 && R > 0 && Hq > 0) {
      int64_t items = static_cast<int64_t>(R) * Hq;
      int64_t totalPart = items * splits;
      size_t partialBytes =
          static_cast<size_t>(totalPart) * 256U * sizeof(float);
      size_t metaBytes = static_cast<size_t>(totalPart) * sizeof(float);
      auto align256 = [](size_t n) { return (n + 255U) & ~size_t(255U); };
      userWs = align256(partialBytes) + 2U * align256(metaBytes);
    }
    ws[0] = sysWs + userWs;
  }

  return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  const gert::Shape *qShape = context->GetInputShape(0);
  gert::Shape *outShape = context->GetOutputShape(0);
  if (qShape == nullptr || outShape == nullptr) {
    return GRAPH_FAILED;
  }
  *outShape = *qShape;
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  context->SetOutputDataType(0, context->GetInputDataType(0));
  return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class QsaSparseAttention950 : public OpDef {
public:
  explicit QsaSparseAttention950(const char *name) : OpDef(name) {
    this->Input("q")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("k")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("v")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});
    this->Input("slots")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND});
    this->Output("out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND});

    this->Attr("softmax_scale").AttrType(OPTIONAL).Float(0.0625f);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend950");
  }
};

OP_ADD(QsaSparseAttention950);

} // namespace ops
