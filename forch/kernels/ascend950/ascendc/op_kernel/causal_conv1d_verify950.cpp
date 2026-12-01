#include "kernel_operator.h"
#include "causal_conv1d_verify950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t TILE_C = 512U; // 512 channels = 1 KB BF16 / 2 KB FP32
constexpr uint32_t K_LEN  = 4U;
constexpr uint32_t S_LEN  = 3U; // K - 1 = 3 history taps
constexpr uint32_t MAX_D  = 64U;

__aicore__ inline void SyncMTE2S() {
  event_t ev =
    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
  SetFlag<HardEvent::MTE2_S>(ev);
  WaitFlag<HardEvent::MTE2_S>(ev);
}

// Optimized fused 4-tap depthwise CausalConv1d + SiLU + M-snapshot state update:
// - TILE_C = 512 (halves tile count, doubles DMA burst to 1 KB).
// - Contiguous (ct, d) block partitioning per core: loads & casts weight[ct] ONCE per ct!
// - True cross-tile double-buffered prefetch for hIn and xIn.
// - Zero Adds(h0, h1, 0) copies (uses pointer rotation over workBuf).
// - Zero Cast(FP32->BF16) for conv state snapshots (direct UB-to-UB BF16 copy from hIn/xIn).
class CausalConv1dVerify950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR conv_states,
    GM_ADDR in_slots, GM_ADDR out_sids, GM_ADDR y,
    const CausalConv1dVerify950TilingData &t, TPipe *pipe) {
    D_      = t.D;
    M_      = t.M;
    C_      = t.C;
    bSlots_ = t.b_slots;
    bdim_   = t.block_dim;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    stGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(conv_states));
    inSlotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(in_slots));
    outSidGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out_sids));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));

    const uint32_t mCap = (M_ > 4U) ? M_ : 4U;
    pipe->InitBuffer(inWQ_, 1, K_LEN * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(inHQ_, 2, S_LEN * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(inXQ_, 2, mCap * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(outYQ_, 2, mCap * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(outStQ_, 2, mCap * S_LEN * TILE_C * sizeof(bfloat16_t));

    // FP32 working buffers: w[4], h[3], x[mCap], acc, tmp + small slot buf
    pipe->InitBuffer(workBuf_, (K_LEN + S_LEN + mCap + 2U) * TILE_C * sizeof(float));
    pipe->InitBuffer(metaBuf_, 2U * MAX_D * sizeof(int32_t));
  }

  __aicore__ inline void PrefetchHX(uint32_t d, uint32_t cOff, uint32_t curC, int32_t inSl) {
    if (inSl < 0) {
      return;
    }
    LocalTensor<bfloat16_t> hIn    = inHQ_.AllocTensor<bfloat16_t>();
    const uint64_t          inBase = static_cast<uint64_t>(inSl) * S_LEN * C_ + cOff;
    for (uint32_t s = 0; s < S_LEN; ++s) {
      DataCopy(hIn[s * TILE_C], stGm_[inBase + static_cast<uint64_t>(s) * C_], curC);
    }
    inHQ_.EnQue(hIn);

    LocalTensor<bfloat16_t> xIn = inXQ_.AllocTensor<bfloat16_t>();
    for (uint32_t m = 0; m < M_; ++m) {
      DataCopy(xIn[m * TILE_C], xGm_[static_cast<uint64_t>(d * M_ + m) * C_ + cOff], curC);
    }
    inXQ_.EnQue(xIn);
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    const uint32_t cTiles     = (C_ + TILE_C - 1U) / TILE_C;
    const uint32_t totalTiles = cTiles * D_;

    // Contiguous block partition over tile = ct * D + d -> maximizes weight reuse!
    const uint32_t basePer = totalTiles / bdim_;
    const uint32_t rem     = totalTiles % bdim_;
    const uint32_t tStart  = coreId * basePer + ((coreId < rem) ? coreId : rem);
    const uint32_t tCount  = basePer + ((coreId < rem) ? 1U : 0U);
    const uint32_t tEnd    = tStart + tCount;
    if (tCount == 0U) {
      return;
    }

    // Bulk load in_slots / out_sids
    LocalTensor<int32_t> meta      = metaBuf_.Get<int32_t>();
    LocalTensor<int32_t> slotUb    = meta[0];
    LocalTensor<int32_t> sidUb     = meta[MAX_D];
    const bool           fastSlots = (D_ <= MAX_D) && (((D_ * sizeof(int32_t)) & 31U) == 0U);
    if (fastSlots) {
      DataCopy(slotUb, inSlotGm_, D_);
      DataCopy(sidUb, outSidGm_, D_);
      SyncMTE2S();
    }
    int32_t inSlotArr[MAX_D];
    int32_t outSidArr[MAX_D];
    for (uint32_t d = 0; d < D_ && d < MAX_D; ++d) {
      inSlotArr[d] = fastSlots ? slotUb.GetValue(d) : inSlotGm_.GetValue(d);
      outSidArr[d] = fastSlots ? sidUb.GetValue(d) : outSidGm_.GetValue(d);
    }

    const uint32_t     mCap = (M_ > 4U) ? M_ : 4U;
    LocalTensor<float> work = workBuf_.Get<float>();
    LocalTensor<float> w0   = work[0U * TILE_C];
    LocalTensor<float> w1   = work[1U * TILE_C];
    LocalTensor<float> w2   = work[2U * TILE_C];
    LocalTensor<float> w3   = work[3U * TILE_C];
    LocalTensor<float> hF   = work[4U * TILE_C]; // [3 * TILE_C]
    LocalTensor<float> xF   = work[7U * TILE_C]; // [mCap * TILE_C]
    LocalTensor<float> acc  = work[(7U + mCap) * TILE_C];
    LocalTensor<float> tmp  = work[(8U + mCap) * TILE_C];

    // Prefetch first active tile
    {
      const uint32_t ct0   = tStart / D_;
      const uint32_t d0    = tStart % D_;
      const uint32_t cOff0 = ct0 * TILE_C;
      const uint32_t curC0 = (cOff0 + TILE_C <= C_) ? TILE_C : (C_ - cOff0);
      const int32_t  inSl0 = (d0 < MAX_D) ? inSlotArr[d0] : inSlotGm_.GetValue(d0);
      PrefetchHX(d0, cOff0, curC0, inSl0);
    }

    uint32_t cachedCt = 0xFFFFFFFFU;

    for (uint32_t tile = tStart; tile < tEnd; ++tile) {
      const uint32_t ct   = tile / D_;
      const uint32_t d    = tile % D_;
      const uint32_t cOff = ct * TILE_C;
      const uint32_t curC = (cOff + TILE_C <= C_) ? TILE_C : (C_ - cOff);
      const int32_t  inSl = (d < MAX_D) ? inSlotArr[d] : inSlotGm_.GetValue(d);

      // Prefetch NEXT tile before computing current tile!
      if (tile + 1U < tEnd) {
        const uint32_t nct   = (tile + 1U) / D_;
        const uint32_t nd    = (tile + 1U) % D_;
        const uint32_t ncOff = nct * TILE_C;
        const uint32_t ncurC = (ncOff + TILE_C <= C_) ? TILE_C : (C_ - ncOff);
        const int32_t  ninSl = (nd < MAX_D) ? inSlotArr[nd] : inSlotGm_.GetValue(nd);
        PrefetchHX(nd, ncOff, ncurC, ninSl);
      }

      if (inSl < 0) {
        LocalTensor<bfloat16_t> yOut = outYQ_.AllocTensor<bfloat16_t>();
        Duplicate(yOut.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), M_ * TILE_C);
        outYQ_.EnQue(yOut);
        yOut = outYQ_.DeQue<bfloat16_t>();
        for (uint32_t m = 0; m < M_; ++m) {
          DataCopy(yGm_[static_cast<uint64_t>(d * M_ + m) * C_ + cOff], yOut[m * TILE_C], curC);
        }
        outYQ_.FreeTensor(yOut);
        continue;
      }

      // Load & cast weight ONLY when ct changes!
      if (ct != cachedCt) {
        LocalTensor<bfloat16_t> wIn = inWQ_.AllocTensor<bfloat16_t>();
        for (uint32_t k = 0; k < K_LEN; ++k) {
          DataCopy(wIn[k * TILE_C], wGm_[static_cast<uint64_t>(k) * C_ + cOff], curC);
        }
        inWQ_.EnQue(wIn);
        wIn = inWQ_.DeQue<bfloat16_t>();
        Cast(w0, wIn[0U * TILE_C], RoundMode::CAST_NONE, curC);
        Cast(w1, wIn[1U * TILE_C], RoundMode::CAST_NONE, curC);
        Cast(w2, wIn[2U * TILE_C], RoundMode::CAST_NONE, curC);
        Cast(w3, wIn[3U * TILE_C], RoundMode::CAST_NONE, curC);
        inWQ_.FreeTensor(wIn);
        cachedCt = ct;
      }

      const uint32_t sid = static_cast<uint32_t>(
        (d < MAX_D) ? outSidArr[d] : outSidGm_.GetValue(d));

      LocalTensor<bfloat16_t> hIn = inHQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> xIn = inXQ_.DeQue<bfloat16_t>();

      // Bulk cast all 3 history taps and all M input tokens
      if (curC == TILE_C) {
        Cast(hF, hIn, RoundMode::CAST_NONE, S_LEN * TILE_C);
        Cast(xF, xIn, RoundMode::CAST_NONE, M_ * TILE_C);
      } else {
        for (uint32_t s = 0; s < S_LEN; ++s) {
          Cast(hF[s * TILE_C], hIn[s * TILE_C], RoundMode::CAST_NONE, curC);
        }
        for (uint32_t m = 0; m < M_; ++m) {
          Cast(xF[m * TILE_C], xIn[m * TILE_C], RoundMode::CAST_NONE, curC);
        }
      }

      LocalTensor<bfloat16_t> stOut = outStQ_.AllocTensor<bfloat16_t>();
      LocalTensor<bfloat16_t> yOut  = outYQ_.AllocTensor<bfloat16_t>();

      // Rolling tap indices into contiguous [h0, h1, h2, x0, x1, ..., x_{M-1}] = hF[0 .. (3+M)*TILE_C]
      // Note hF starts at work[4*TILE_C] and xF starts at work[7*TILE_C] -> CONTIGUOUS!
      // So tap k at step m is simply hF[(m + k) * TILE_C]! ZERO Adds copies!
      for (uint32_t m = 0; m < M_; ++m) {
        Mul(acc, hF[(m + 0U) * TILE_C], w0, curC);
        MulAddDst(acc, hF[(m + 1U) * TILE_C], w1, curC);
        MulAddDst(acc, hF[(m + 2U) * TILE_C], w2, curC);
        MulAddDst(acc, hF[(m + 3U) * TILE_C], w3, curC);

        Muls(tmp, acc, -1.0F, curC);
        Mins(tmp, tmp, 80.0F, curC);
        Exp(tmp, tmp, curC);
        Adds(tmp, tmp, 1.0F, curC);
        Div(acc, acc, tmp, curC);
        Cast(yOut[m * TILE_C], acc, RoundMode::CAST_RINT, curC);

        // Bit-exact BF16 state snapshot for step m: [tap(m+1), tap(m+2), tap(m+3)]
        for (uint32_t s = 0; s < S_LEN; ++s) {
          const uint32_t tapIdx = m + 1U + s;
          if (tapIdx < S_LEN) {
            DataCopy(stOut[(m * S_LEN + s) * TILE_C], hIn[tapIdx * TILE_C], curC);
          } else {
            DataCopy(stOut[(m * S_LEN + s) * TILE_C], xIn[(tapIdx - S_LEN) * TILE_C], curC);
          }
        }
      }

      inHQ_.FreeTensor(hIn);
      inXQ_.FreeTensor(xIn);
      outYQ_.EnQue(yOut);
      outStQ_.EnQue(stOut);

      yOut  = outYQ_.DeQue<bfloat16_t>();
      stOut = outStQ_.DeQue<bfloat16_t>();
      for (uint32_t m = 0; m < M_; ++m) {
        DataCopy(yGm_[static_cast<uint64_t>(d * M_ + m) * C_ + cOff], yOut[m * TILE_C], curC);
        const uint64_t outSlot = static_cast<uint64_t>(m) * bSlots_ + sid;
        const uint64_t outBase = outSlot * S_LEN * C_ + cOff;
        for (uint32_t s = 0; s < S_LEN; ++s) {
          DataCopy(stGm_[outBase + static_cast<uint64_t>(s) * C_],
            stOut[(m * S_LEN + s) * TILE_C], curC);
        }
      }
      outYQ_.FreeTensor(yOut);
      outStQ_.FreeTensor(stOut);
    }
  }

private:
  uint32_t D_, M_, C_, bSlots_, bdim_;

  GlobalTensor<bfloat16_t> xGm_, wGm_, stGm_, yGm_;
  GlobalTensor<int32_t>    inSlotGm_, outSidGm_;

  TQue<QuePosition::VECIN, 1>  inWQ_;
  TQue<QuePosition::VECIN, 2>  inHQ_, inXQ_;
  TQue<QuePosition::VECOUT, 2> outYQ_, outStQ_;
  TBuf<TPosition::VECCALC>     workBuf_, metaBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void causal_conv1d_verify950(GM_ADDR x,
  GM_ADDR weight, GM_ADDR conv_states, GM_ADDR in_slots, GM_ADDR out_sids,
  GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(CausalConv1dVerify950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                       pipe;
  CausalConv1dVerify950Kernel op;
  op.Init(x, weight, conv_states, in_slots, out_sids, y, td, &pipe);
  op.Process();
}
