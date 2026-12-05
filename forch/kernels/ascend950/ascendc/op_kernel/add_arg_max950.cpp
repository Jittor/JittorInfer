#include "kernel_operator.h"
#include "add_argmax950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t TILE_V    = 8192U; // 16 KB BF16 / 32 KB FP32
constexpr uint32_t WS_STRIDE = 8U;    // 8 floats = 32 B aligned per (d, p) slot
constexpr uint32_t MAX_TILES = 64U;   // Supports up to 524,288 vocab per core
constexpr float    NEG_INF   = -3.402823466e+38F;

__aicore__ inline void SyncMTE2S() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
  SetFlag<HardEvent::MTE2_S>(ev);
  WaitFlag<HardEvent::MTE2_S>(ev);
}

__aicore__ inline void SyncMTE3S() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
  SetFlag<HardEvent::MTE3_S>(ev);
  WaitFlag<HardEvent::MTE3_S>(ev);
}

__aicore__ inline void SyncVS() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
  SetFlag<HardEvent::V_S>(ev);
  WaitFlag<HardEvent::V_S>(ev);
}

__aicore__ inline void SyncSMTE3() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
  SetFlag<HardEvent::S_MTE3>(ev);
  WaitFlag<HardEvent::S_MTE3>(ev);
}

// Fused Slice(step_idx) + Add(base[step_idx, d, :], bias[d, :]) + ArgMax -> [D, 1] INT64.
// Eliminates [D, V] intermediate slice copy and [D, V] sum HBM write+read (3x less HBM traffic).
class AddArgMax950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR base_logits, GM_ADDR bias, GM_ADDR out,
    GM_ADDR workspace, const AddArgMax950TilingData &t, TPipe *pipe) {
    D_        = t.D;
    V_        = t.V;
    stepIdx_  = t.step_idx;
    parts_    = t.parts;
    bdim_     = t.block_dim;

    const uint64_t stepOff = static_cast<uint64_t>(stepIdx_) * D_ * V_;
    baseGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(base_logits) + stepOff);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bias));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(out));
    GM_ADDR usrWs = (parts_ > 1U) ? GetUserWorkspace(workspace) : workspace;
    wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(usrWs));

    pipe->InitBuffer(inBaseQ_, 2, TILE_V * sizeof(bfloat16_t));
    pipe->InitBuffer(inBiasQ_, 2, TILE_V * sizeof(bfloat16_t));
    pipe->InitBuffer(workBuf_, (2U * TILE_V + 512U + MAX_TILES * WS_STRIDE) * sizeof(float));
    pipe->InitBuffer(wsBuf_, 64U * WS_STRIDE * sizeof(float));
    pipe->InitBuffer(outBuf_, 8U * sizeof(int64_t));
  }

  __aicore__ inline void PrefetchTile(uint64_t rowBase, uint32_t pos, uint32_t vEnd) {
    if (pos >= vEnd) return;
    const uint32_t cur        = ((pos + TILE_V) <= vEnd) ? TILE_V : (vEnd - pos);
    const uint32_t alignedCur = ((cur + 15U) / 16U) * 16U;
    LocalTensor<bfloat16_t> aIn = inBaseQ_.AllocTensor<bfloat16_t>();
    LocalTensor<bfloat16_t> bIn = inBiasQ_.AllocTensor<bfloat16_t>();
    DataCopy(aIn, baseGm_[rowBase + pos], alignedCur);
    DataCopy(bIn, biasGm_[rowBase + pos], alignedCur);
    inBaseQ_.EnQue(aIn);
    inBiasQ_.EnQue(bIn);
  }

  __aicore__ inline void ScanRange(uint32_t d, uint32_t vStart, uint32_t vEnd,
    float &bestVal, uint32_t &bestIdx) {
    LocalTensor<float> work    = workBuf_.Get<float>();
    LocalTensor<float> aF      = work[0U];
    LocalTensor<float> bF      = work[TILE_V];
    LocalTensor<float> redWork = work[2U * TILE_V];
    LocalTensor<float> redOut  = work[2U * TILE_V + 512U];

    bestVal = NEG_INF;
    bestIdx = vStart;
    const uint64_t rowBase = static_cast<uint64_t>(d) * V_;

    PrefetchTile(rowBase, vStart, vEnd);
    uint32_t tIdx = 0U;
    uint32_t batchStartPos = vStart;
    for (uint32_t pos = vStart; pos < vEnd; pos += TILE_V) {
      const uint32_t cur = ((pos + TILE_V) <= vEnd) ? TILE_V : (vEnd - pos);
      PrefetchTile(rowBase, pos + TILE_V, vEnd);

      LocalTensor<bfloat16_t> aIn = inBaseQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> bIn = inBiasQ_.DeQue<bfloat16_t>();
      Cast(aF, aIn, RoundMode::CAST_NONE, cur);
      Cast(bF, bIn, RoundMode::CAST_NONE, cur);
      inBaseQ_.FreeTensor(aIn);
      inBiasQ_.FreeTensor(bIn);
      PipeBarrier<PIPE_V>();
      Add(aF, aF, bF, cur);
      PipeBarrier<PIPE_V>();
      ReduceMax(redOut[tIdx * WS_STRIDE], aF, redWork, cur, true);
      ++tIdx;

      if (tIdx == MAX_TILES || (pos + TILE_V) >= vEnd) {
        SyncVS();
        LocalTensor<uint32_t> redOutU32 = redOut.ReinterpretCast<uint32_t>();
        for (uint32_t k = 0U; k < tIdx; ++k) {
          const float    tv = redOut.GetValue(k * WS_STRIDE);
          const uint32_t ti = batchStartPos + k * TILE_V + redOutU32.GetValue(k * WS_STRIDE + 1U);
          if (tv > bestVal || (tv == bestVal && ti < bestIdx)) {
            bestVal = tv;
            bestIdx = ti;
          }
        }
        batchStartPos = pos + TILE_V;
        tIdx          = 0U;
      }
    }
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    if (parts_ == 1U) {
      // D >= bdim_ or 1 core per row: partition rows across bdim_ cores (no SyncAll!)
      const uint32_t basePer = D_ / bdim_;
      const uint32_t rem     = D_ % bdim_;
      const uint32_t dStart  = coreId * basePer + ((coreId < rem) ? coreId : rem);
      const uint32_t dCount  = basePer + ((coreId < rem) ? 1U : 0U);
      LocalTensor<int64_t> outUb = outBuf_.Get<int64_t>();
      for (uint32_t d = dStart; d < dStart + dCount; ++d) {
        float    bestVal = NEG_INF;
        uint32_t bestIdx = 0U;
        ScanRange(d, 0U, V_, bestVal, bestIdx);
        outUb.SetValue(0, static_cast<int64_t>(bestIdx));
        SyncSMTE3();
        DataCopyPad(outGm_[d], outUb, DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
        SyncMTE3S();
      }
      return;
    }

    // parts_ > 1: D * parts_ == bdim_ <= 56; each core scans 1/parts_ of row d
    const uint32_t d       = coreId / parts_;
    const uint32_t p       = coreId % parts_;
    // Align chunk boundaries to 16 BF16 elements (32 bytes)
    const uint32_t totalBlocks = (V_ + 15U) / 16U;
    const uint32_t blkPer      = (totalBlocks + parts_ - 1U) / parts_;
    const uint32_t vStart      = p * blkPer * 16U;
    uint32_t       vEnd        = (p + 1U) * blkPer * 16U;
    if (vEnd > V_) vEnd = V_;

    float    bestVal = NEG_INF;
    uint32_t bestIdx = 0U;
    if (vStart < vEnd) {
      ScanRange(d, vStart, vEnd, bestVal, bestIdx);
    }

    LocalTensor<float>    wsUb    = wsBuf_.Get<float>();
    LocalTensor<uint32_t> wsUbU32 = wsUb.ReinterpretCast<uint32_t>();
    wsUb.SetValue(0, bestVal);
    wsUbU32.SetValue(1, bestIdx);
    SyncSMTE3();
    DataCopy(wsGm_[static_cast<uint64_t>(d * parts_ + p) * WS_STRIDE], wsUb, WS_STRIDE);
    SyncMTE3S();

    SyncAll();

    if (p == 0U) {
      DataCopy(wsUb, wsGm_[static_cast<uint64_t>(d * parts_) * WS_STRIDE], parts_ * WS_STRIDE);
      SyncMTE2S();
      float    gVal = wsUb.GetValue(0);
      uint32_t gIdx = wsUbU32.GetValue(1);
      for (uint32_t q = 1U; q < parts_; ++q) {
        const float    qv = wsUb.GetValue(q * WS_STRIDE);
        const uint32_t qi = wsUbU32.GetValue(q * WS_STRIDE + 1U);
        if (qv > gVal || (qv == gVal && qi < gIdx)) {
          gVal = qv;
          gIdx = qi;
        }
      }
      LocalTensor<int64_t> outUb = outBuf_.Get<int64_t>();
      outUb.SetValue(0, static_cast<int64_t>(gIdx));
      SyncSMTE3();
      DataCopyPad(outGm_[d], outUb, DataCopyExtParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0});
      SyncMTE3S();
    }
  }

private:
  uint32_t D_, V_, stepIdx_, parts_, bdim_;
  GlobalTensor<bfloat16_t> baseGm_, biasGm_;
  GlobalTensor<int64_t>    outGm_;
  GlobalTensor<float>      wsGm_;
  TQue<QuePosition::VECIN, 2> inBaseQ_, inBiasQ_;
  TBuf<TPosition::VECCALC>    workBuf_, wsBuf_, outBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void add_arg_max950(GM_ADDR base_logits,
  GM_ADDR bias, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(AddArgMax950TilingData);
  GET_TILING_DATA(td, tiling);
  TPipe pipe;
  AddArgMax950Kernel op;
  op.Init(base_logits, bias, out, workspace, td, &pipe);
  op.Process();
}
