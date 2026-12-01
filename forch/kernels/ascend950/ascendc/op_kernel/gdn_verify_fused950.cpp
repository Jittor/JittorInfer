#include "kernel_operator.h"
#include "gdn_verify_fused950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t HD        = 128U;
constexpr uint32_t TILE_R    = 64U;
constexpr uint32_t TILE_N    = TILE_R * HD; // 8192 elems = 16 KB BF16 / 32 KB FP32
constexpr uint32_t HEAD_N    = HD * HD;     // 16384 elems = 32 KB BF16
constexpr uint32_t MAX_M     = 4U;
constexpr uint32_t MAX_D     = 64U;
constexpr uint32_t MAX_NV    = 64U;
constexpr uint32_t MAX_TASKS = 64U;

__aicore__ inline float bf16_bits_to_f32(uint16_t raw) {
  uint32_t bits = static_cast<uint32_t>(raw) << 16U;
  return *reinterpret_cast<float *>(&bits);
}

__aicore__ inline void SyncVS() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
  SetFlag<HardEvent::V_S>(ev);
  WaitFlag<HardEvent::V_S>(ev);
}

__aicore__ inline void SyncSV() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
  SetFlag<HardEvent::S_V>(ev);
  WaitFlag<HardEvent::S_V>(ev);
}

__aicore__ inline void SyncMTE2S() {
  event_t ev =
    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
  SetFlag<HardEvent::MTE2_S>(ev);
  WaitFlag<HardEvent::MTE2_S>(ev);
}

// Native Ascend 950 (dav-c310) 4-Row-Unrolled FP32-State Step VF:
// - Reads FP32 running state sF32 directly (NO per-step BF16 unpack/cast!).
// - Unrolls 4 rows (A, B, C, D) in parallel using 24 vector registers (<<32, zero spills),
//   hiding ReduceSum -> Sub -> Muls -> Duplicate dependency latency completely.
// - Writes BF16 snapshot sOutM for immediate asynchronous MTE3 streaming.
// - Skips sF32 write-back on the final step (WriteBackF32 = false).
template <bool WriteBackF32>
__simd_vf__ inline void GdnVerifyStepF32VF(__ubuf__ float *sF32,
  __ubuf__ bfloat16_t *sOutM, __ubuf__ float *qUb, __ubuf__ float *kUb,
  __ubuf__ float *vUb, __ubuf__ float *oUb, float decay, float beta) {
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

  Reg::MaskReg mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  uint32_t     oneCnt  = 1U;
  Reg::MaskReg mOneF32 = Reg::UpdateMask<float>(oneCnt);

  Reg::RegTensor<float> q0, q1, k0, k1;
  Reg::LoadAlign(q0, qUb);
  Reg::LoadAlign(q1, qUb + 64U);
  Reg::LoadAlign(k0, kUb);
  Reg::LoadAlign(k1, kUb + 64U);

  Reg::RegTensor<float>      sA0, sA1, sB0, sB1, sC0, sC1, sD0, sD1;
  Reg::RegTensor<float>      pA, pB, pC, pD;
  Reg::RegTensor<float>      dA, dB, dC, dD;
  Reg::RegTensor<bfloat16_t> sb0, sb1, sb2, sb3;
  Reg::UnalignReg            uOut;
  __ubuf__ float            *oPtr = oUb;

  for (uint32_t r = 0; r < TILE_R; r += 4U) {
    const uint32_t offA = (r + 0U) * 128U;
    const uint32_t offB = (r + 1U) * 128U;
    const uint32_t offC = (r + 2U) * 128U;
    const uint32_t offD = (r + 3U) * 128U;

    Reg::LoadAlign(sA0, sF32 + offA);
    Reg::LoadAlign(sA1, sF32 + offA + 64U);
    Reg::LoadAlign(sB0, sF32 + offB);
    Reg::LoadAlign(sB1, sF32 + offB + 64U);
    Reg::LoadAlign(sC0, sF32 + offC);
    Reg::LoadAlign(sC1, sF32 + offC + 64U);
    Reg::LoadAlign(sD0, sF32 + offD);
    Reg::LoadAlign(sD1, sF32 + offD + 64U);

    Reg::Muls(sA0, sA0, decay, mAllF32);
    Reg::Muls(sA1, sA1, decay, mAllF32);
    Reg::Muls(sB0, sB0, decay, mAllF32);
    Reg::Muls(sB1, sB1, decay, mAllF32);
    Reg::Muls(sC0, sC0, decay, mAllF32);
    Reg::Muls(sC1, sC1, decay, mAllF32);
    Reg::Muls(sD0, sD0, decay, mAllF32);
    Reg::Muls(sD1, sD1, decay, mAllF32);

    Reg::Mul(pA, sA0, k0, mAllF32);
    Reg::Mul(pB, sB0, k0, mAllF32);
    Reg::Mul(pC, sC0, k0, mAllF32);
    Reg::Mul(pD, sD0, k0, mAllF32);
    Reg::MulAddDst(pA, sA1, k1, mAllF32);
    Reg::MulAddDst(pB, sB1, k1, mAllF32);
    Reg::MulAddDst(pC, sC1, k1, mAllF32);
    Reg::MulAddDst(pD, sD1, k1, mAllF32);
    Reg::ReduceSum(pA, pA, mAllF32);
    Reg::ReduceSum(pB, pB, mAllF32);
    Reg::ReduceSum(pC, pC, mAllF32);
    Reg::ReduceSum(pD, pD, mAllF32);

    Reg::Duplicate(dA, vUb[r + 0U], mOneF32);
    Reg::Duplicate(dB, vUb[r + 1U], mOneF32);
    Reg::Duplicate(dC, vUb[r + 2U], mOneF32);
    Reg::Duplicate(dD, vUb[r + 3U], mOneF32);
    Reg::Sub(dA, dA, pA, mOneF32);
    Reg::Sub(dB, dB, pB, mOneF32);
    Reg::Sub(dC, dC, pC, mOneF32);
    Reg::Sub(dD, dD, pD, mOneF32);
    Reg::Muls(dA, dA, beta, mOneF32);
    Reg::Muls(dB, dB, beta, mOneF32);
    Reg::Muls(dC, dC, beta, mOneF32);
    Reg::Muls(dD, dD, beta, mOneF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dA, dA, mAllF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dB, dB, mAllF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dC, dC, mAllF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dD, dD, mAllF32);

    Reg::MulAddDst(sA0, k0, dA, mAllF32);
    Reg::MulAddDst(sA1, k1, dA, mAllF32);
    Reg::MulAddDst(sB0, k0, dB, mAllF32);
    Reg::MulAddDst(sB1, k1, dB, mAllF32);
    Reg::MulAddDst(sC0, k0, dC, mAllF32);
    Reg::MulAddDst(sC1, k1, dC, mAllF32);
    Reg::MulAddDst(sD0, k0, dD, mAllF32);
    Reg::MulAddDst(sD1, k1, dD, mAllF32);

    Reg::Mul(pA, sA0, q0, mAllF32);
    Reg::Mul(pB, sB0, q0, mAllF32);
    Reg::Mul(pC, sC0, q0, mAllF32);
    Reg::Mul(pD, sD0, q0, mAllF32);
    Reg::MulAddDst(pA, sA1, q1, mAllF32);
    Reg::MulAddDst(pB, sB1, q1, mAllF32);
    Reg::MulAddDst(pC, sC1, q1, mAllF32);
    Reg::MulAddDst(pD, sD1, q1, mAllF32);
    Reg::ReduceSum(pA, pA, mAllF32);
    Reg::ReduceSum(pB, pB, mAllF32);
    Reg::ReduceSum(pC, pC, mAllF32);
    Reg::ReduceSum(pD, pD, mAllF32);
    Reg::StoreUnAlign(oPtr, pA, uOut, 1U);
    Reg::StoreUnAlign(oPtr, pB, uOut, 1U);
    Reg::StoreUnAlign(oPtr, pC, uOut, 1U);
    Reg::StoreUnAlign(oPtr, pD, uOut, 1U);

    if constexpr (WriteBackF32) {
      Reg::StoreAlign(sF32 + offA, sA0, mAllF32);
      Reg::StoreAlign(sF32 + offA + 64U, sA1, mAllF32);
      Reg::StoreAlign(sF32 + offB, sB0, mAllF32);
      Reg::StoreAlign(sF32 + offB + 64U, sB1, mAllF32);
      Reg::StoreAlign(sF32 + offC, sC0, mAllF32);
      Reg::StoreAlign(sF32 + offC + 64U, sC1, mAllF32);
      Reg::StoreAlign(sF32 + offD, sD0, mAllF32);
      Reg::StoreAlign(sF32 + offD + 64U, sD1, mAllF32);
    }

    Reg::Cast<bfloat16_t, float, kF322Bf>(sb0, sA0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sb1, sA1, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sb2, sB0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sb3, sB1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offA, sb0, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offA + 64U, sb1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offB, sb2, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offB + 64U, sb3, mAllF32);

    Reg::Cast<bfloat16_t, float, kF322Bf>(sb0, sC0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sb1, sC1, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sb2, sD0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sb3, sD1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offC, sb0, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offC + 64U, sb1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offD, sb2, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOutM + offD + 64U, sb3, mAllF32);
  }
  Reg::StoreUnAlignPost(oPtr, uOut, 0U);
}

class GdnVerifyFused950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR mixed_qkv, GM_ADDR ba, GM_ADDR neg_exp_a,
    GM_ADDR dt_bias, GM_ADDR state, GM_ADDR in_slots, GM_ADDR out_sids,
    GM_ADDR out, const GdnVerifyFused950TilingData &t, TPipe *pipe) {
    D_       = t.D;
    M_       = t.M;
    nk_      = t.nk;
    nv_      = t.nv;
    hd_      = t.hd;
    qkv_dim_ = t.qkv_dim;
    bSlots_  = t.b_slots;
    bdim_    = t.block_dim;
    scale_   = t.scale;
    eps_     = t.eps;
    gqa_     = nv_ / nk_;

    qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mixed_qkv));
    baRawGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(ba));
    negExpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(neg_exp_a));
    dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dt_bias));
    stateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(state));
    inSlotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(in_slots));
    outSidGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out_sids));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

    const uint32_t mCap = (M_ > MAX_M) ? M_ : MAX_M;
    pipe->InitBuffer(inStateQ_, 2, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(outStateQ_, 4, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(sF32Buf_, TILE_N * sizeof(float));
    pipe->InitBuffer(inVecQ_, 2, 3U * mCap * HD * sizeof(bfloat16_t));
    pipe->InitBuffer(outVecQ_, 2, mCap * HD * sizeof(bfloat16_t));
    pipe->InitBuffer(smallBuf_, 4096U * sizeof(float));
  }

  __aicore__ inline void PrefetchQkvAndHalf0(
    uint32_t d, uint32_t hv, uint32_t inSlot, uint32_t kOffBase, uint32_t vOffBase) {
    const uint32_t          hk    = hv / gqa_;
    LocalTensor<bfloat16_t> qkvIn = inVecQ_.AllocTensor<bfloat16_t>();
    for (uint32_t m = 0; m < M_; ++m) {
      const uint64_t row = static_cast<uint64_t>(d * M_ + m) * qkv_dim_;
      DataCopy(qkvIn[(0U * M_ + m) * HD], qkvGm_[row + hk * HD], HD);
      DataCopy(qkvIn[(1U * M_ + m) * HD], qkvGm_[row + kOffBase + hk * HD], HD);
      DataCopy(qkvIn[(2U * M_ + m) * HD], qkvGm_[row + vOffBase + hv * HD], HD);
    }
    inVecQ_.EnQue(qkvIn);

    const uint64_t          stateBase = (static_cast<uint64_t>(inSlot) * nv_ + hv) * HEAD_N;
    LocalTensor<bfloat16_t> sIn0      = inStateQ_.AllocTensor<bfloat16_t>();
    DataCopy(sIn0, stateGm_[stateBase], TILE_N);
    inStateQ_.EnQue(sIn0);
  }

  __aicore__ inline void RunHalfTile(LocalTensor<float> &sF32,
    LocalTensor<float> &qVec, LocalTensor<float> &kVec,
    LocalTensor<float> &vVec, LocalTensor<float> &oVec,
    uint32_t halfRowOff, uint32_t halfElemOff, uint32_t outSid, uint32_t hv,
    const float *decayTask, const float *betaTask) {
    LocalTensor<bfloat16_t> sIn = inStateQ_.DeQue<bfloat16_t>();
    Cast(sF32, sIn, RoundMode::CAST_NONE, TILE_N);
    inStateQ_.FreeTensor(sIn);
    PipeBarrier<PIPE_V>();

    __ubuf__ float *sF32Ptr = reinterpret_cast<__ubuf__ float *>(sF32.GetPhyAddr());
    for (uint32_t m = 0; m < M_; ++m) {
      LocalTensor<bfloat16_t> sOutM = outStateQ_.AllocTensor<bfloat16_t>();
      __ubuf__ bfloat16_t    *outPtr =
        reinterpret_cast<__ubuf__ bfloat16_t *>(sOutM.GetPhyAddr());
      __ubuf__ float *qPtr = reinterpret_cast<__ubuf__ float *>(qVec[m * HD].GetPhyAddr());
      __ubuf__ float *kPtr = reinterpret_cast<__ubuf__ float *>(kVec[m * HD].GetPhyAddr());
      __ubuf__ float *vPtr =
        reinterpret_cast<__ubuf__ float *>(vVec[m * HD + halfRowOff].GetPhyAddr());
      __ubuf__ float *oPtr =
        reinterpret_cast<__ubuf__ float *>(oVec[m * HD + halfRowOff].GetPhyAddr());

      if (m + 1U < M_) {
        GdnVerifyStepF32VF<true>(
          sF32Ptr, outPtr, qPtr, kPtr, vPtr, oPtr, decayTask[m], betaTask[m]);
      } else {
        GdnVerifyStepF32VF<false>(
          sF32Ptr, outPtr, qPtr, kPtr, vPtr, oPtr, decayTask[m], betaTask[m]);
      }

      outStateQ_.EnQue(sOutM);
      sOutM = outStateQ_.DeQue<bfloat16_t>();
      const uint64_t outSlot = static_cast<uint64_t>(m) * bSlots_ + outSid;
      const uint64_t outBase = (outSlot * nv_ + hv) * HEAD_N + halfElemOff;
      DataCopy(stateGm_[outBase], sOutM, TILE_N);
      outStateQ_.FreeTensor(sOutM);

      if (m + 1U < M_) {
        PipeBarrier<PIPE_V>();
      }
    }
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    LocalTensor<float>   small    = smallBuf_.Get<float>();
    LocalTensor<float>   qVec     = small[0];
    LocalTensor<float>   kVec     = small[512];
    LocalTensor<float>   vVec     = small[1024];
    LocalTensor<float>   oVec     = small[1536];
    LocalTensor<float>   sqTmp    = small[2048];
    LocalTensor<float>   redTmp   = small[2560];
    LocalTensor<float>   brcb8    = small[2624];
    LocalTensor<float>   pBVec    = small[0];
    LocalTensor<float>   pSpVec   = small[256];
    LocalTensor<float>   pNeVec   = small[512];
    LocalTensor<float>   pSpOut   = small[768];
    LocalTensor<float>   pBeta    = small[1024];
    LocalTensor<float>   pDecay   = small[1280];
    LocalTensor<float>   negExpUb = small[3712];
    LocalTensor<float>   dtBiasUb = small[3840];
    LocalTensor<int32_t> slotUb   = small[3968].ReinterpretCast<int32_t>();
    LocalTensor<int32_t> sidUb    = small[4032].ReinterpretCast<int32_t>();

    LocalTensor<float>    sF32 = sF32Buf_.Get<float>();
    LocalTensor<uint16_t> baUb = sF32Buf_.Get<uint16_t>();

    const uint32_t totalTasks = D_ * nv_;
    const uint32_t kOffBase   = nk_ * HD;
    const uint32_t vOffBase   = 2U * nk_ * HD;
    const uint32_t baElems    = D_ * M_ * (2U * nv_);

    const bool fastCoeff = (nv_ <= MAX_NV) && (((nv_ * sizeof(float)) & 31U) == 0U);
    const bool fastBa    = (baElems <= TILE_N * 2U) && (((baElems * sizeof(uint16_t)) & 31U) == 0U);
    const bool fastSlots = (D_ <= MAX_D) && (((D_ * sizeof(int32_t)) & 31U) == 0U);
    if (fastCoeff) {
      DataCopy(negExpUb, negExpGm_, nv_);
      DataCopy(dtBiasUb, dtBiasGm_, nv_);
    }
    if (fastBa) {
      DataCopy(baUb, baRawGm_, baElems);
    }
    if (fastSlots) {
      DataCopy(slotUb, inSlotGm_, D_);
      DataCopy(sidUb, outSidGm_, D_);
    }
    if (fastCoeff || fastBa || fastSlots) {
      SyncMTE2S();
    }

    int32_t inSlotArr[MAX_D];
    int32_t outSidArr[MAX_D];
    for (uint32_t d = 0; d < D_ && d < MAX_D; ++d) {
      inSlotArr[d] = fastSlots ? slotUb.GetValue(d) : inSlotGm_.GetValue(d);
      outSidArr[d] = fastSlots ? sidUb.GetValue(d) : outSidGm_.GetValue(d);
    }

    uint32_t taskD[MAX_TASKS];
    uint32_t taskHv[MAX_TASKS];
    uint32_t taskInSlot[MAX_TASKS];
    uint32_t taskOutSid[MAX_TASKS];
    float    taskSpRaw[MAX_TASKS * MAX_M];
    int32_t  nAct = 0;

    Duplicate(pBVec, 0.0F, 256);
    Duplicate(pSpVec, 0.0F, 256);
    Duplicate(pNeVec, 0.0F, 256);
    SyncVS();

    for (uint32_t task = coreId; task < totalTasks; task += bdim_) {
      const uint32_t d    = task / nv_;
      const uint32_t hv   = task % nv_;
      const int32_t  inSl = (d < MAX_D) ? inSlotArr[d] : inSlotGm_.GetValue(d);
      if (inSl < 0) {
        LocalTensor<bfloat16_t> zOut = outVecQ_.AllocTensor<bfloat16_t>();
        Duplicate(zOut.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), M_ * HD);
        outVecQ_.EnQue(zOut);
        zOut = outVecQ_.DeQue<bfloat16_t>();
        for (uint32_t m = 0; m < M_; ++m) {
          DataCopy(outGm_[static_cast<uint64_t>((d * M_ + m) * nv_ + hv) * HD],
            zOut[m * HD], HD);
        }
        outVecQ_.FreeTensor(zOut);
        continue;
      }
      const uint32_t outSid = static_cast<uint32_t>(
        (d < MAX_D) ? outSidArr[d] : outSidGm_.GetValue(d));
      const float negEA = fastCoeff ? negExpUb.GetValue(hv) : negExpGm_.GetValue(hv);
      const float dtB   = fastCoeff ? dtBiasUb.GetValue(hv) : dtBiasGm_.GetValue(hv);

      taskD[nAct]      = d;
      taskHv[nAct]     = hv;
      taskInSlot[nAct] = static_cast<uint32_t>(inSl);
      taskOutSid[nAct] = outSid;

      for (uint32_t m = 0; m < M_; ++m) {
        const uint32_t baRow = (d * M_ + m) * (2U * nv_);
        const uint16_t bRaw  = fastBa ? baUb.GetValue(baRow + hv) : baRawGm_.GetValue(baRow + hv);
        const uint16_t aRaw  = fastBa ? baUb.GetValue(baRow + nv_ + hv)
                                      : baRawGm_.GetValue(baRow + nv_ + hv);
        const float    bVal  = bf16_bits_to_f32(bRaw);
        const float    aVal  = bf16_bits_to_f32(aRaw);
        const float    spIn  = aVal + dtB;
        const int32_t  idx   = nAct * static_cast<int32_t>(M_) + static_cast<int32_t>(m);
        taskSpRaw[idx]       = spIn;
        const float negB     = (-bVal > 80.0F) ? 80.0F : (-bVal < -80.0F ? -80.0F : -bVal);
        pBVec.SetValue(idx, negB);
        pSpVec.SetValue(idx, spIn > 20.0F ? 0.0F : (spIn < -80.0F ? -80.0F : spIn));
        pNeVec.SetValue(idx, negEA);
      }
      ++nAct;
    }

    if (nAct == 0) {
      return;
    }

    const int32_t totalE = nAct * static_cast<int32_t>(M_);
    const int32_t vecN   = ((totalE + 63) / 64) * 64;

    SyncSV();
    Exp(pBVec, pBVec, vecN);
    Adds(pBVec, pBVec, 1.0F, vecN);
    Duplicate(pBeta, 1.0F, vecN);
    Div(pBeta, pBeta, pBVec, vecN);

    Exp(pSpVec, pSpVec, vecN);
    Adds(pSpVec, pSpVec, 1.0F, vecN);
    Ln(pSpOut, pSpVec, vecN);
    SyncVS();
    for (int32_t i = 0; i < totalE; ++i) {
      if (taskSpRaw[i] > 20.0F) {
        pSpOut.SetValue(i, taskSpRaw[i]);
      }
    }
    SyncSV();
    Mul(pDecay, pNeVec, pSpOut, vecN);
    Exp(pDecay, pDecay, vecN);
    SyncVS();

    float betaArr[MAX_TASKS * MAX_M];
    float decayArr[MAX_TASKS * MAX_M];
    for (int32_t i = 0; i < totalE; ++i) {
      betaArr[i]  = pBeta.GetValue(i);
      decayArr[i] = pDecay.GetValue(i);
    }

    BrcbRepeatParams         brcbParams(1, 8);
    const BinaryRepeatParams foldParams{1, 1, 1, 16, 16, 16};
    const BinaryRepeatParams rowScaleParams{1, 1, 0, 16, 16, 1};
    const uint8_t            mReps = static_cast<uint8_t>(M_);

    PrefetchQkvAndHalf0(taskD[0], taskHv[0], taskInSlot[0], kOffBase, vOffBase);

    for (int32_t i = 0; i < nAct; ++i) {
      const uint32_t d        = taskD[i];
      const uint32_t hv       = taskHv[i];
      const uint32_t inSlot   = taskInSlot[i];
      const uint32_t outSid   = taskOutSid[i];
      const uint64_t inStBase = (static_cast<uint64_t>(inSlot) * nv_ + hv) * HEAD_N;

      LocalTensor<bfloat16_t> sIn1 = inStateQ_.AllocTensor<bfloat16_t>();
      DataCopy(sIn1, stateGm_[inStBase + TILE_N], TILE_N);
      inStateQ_.EnQue(sIn1);

      LocalTensor<bfloat16_t> qkvIn = inVecQ_.DeQue<bfloat16_t>();
      Cast(qVec, qkvIn[0], RoundMode::CAST_NONE, M_ * HD);
      Cast(kVec, qkvIn[M_ * HD], RoundMode::CAST_NONE, M_ * HD);
      Cast(vVec, qkvIn[2U * M_ * HD], RoundMode::CAST_NONE, M_ * HD);
      inVecQ_.FreeTensor(qkvIn);

      Mul(sqTmp, qVec, qVec, M_ * HD);
      Add(sqTmp[0], sqTmp[0], sqTmp[64], 64, mReps, foldParams);
      WholeReduceSum(redTmp, sqTmp, 64, mReps, 1, 1, 16);
      Adds(redTmp, redTmp, eps_, 8);
      Rsqrt(redTmp, redTmp, 8);
      Muls(redTmp, redTmp, scale_, 8);
      Brcb(brcb8, redTmp, 1, brcbParams);
      Mul(qVec[0], qVec[0], brcb8, 64, mReps, rowScaleParams);
      Mul(qVec[64], qVec[64], brcb8, 64, mReps, rowScaleParams);

      Mul(sqTmp, kVec, kVec, M_ * HD);
      Add(sqTmp[0], sqTmp[0], sqTmp[64], 64, mReps, foldParams);
      WholeReduceSum(redTmp, sqTmp, 64, mReps, 1, 1, 16);
      Adds(redTmp, redTmp, eps_, 8);
      Rsqrt(redTmp, redTmp, 8);
      Brcb(brcb8, redTmp, 1, brcbParams);
      Mul(kVec[0], kVec[0], brcb8, 64, mReps, rowScaleParams);
      Mul(kVec[64], kVec[64], brcb8, 64, mReps, rowScaleParams);

      SyncVS();

      const float *decTask = &decayArr[i * static_cast<int32_t>(M_)];
      const float *betTask = &betaArr[i * static_cast<int32_t>(M_)];

      RunHalfTile(sF32, qVec, kVec, vVec, oVec, 0U, 0U, outSid, hv, decTask, betTask);

      if (i + 1 < nAct) {
        PrefetchQkvAndHalf0(
          taskD[i + 1], taskHv[i + 1], taskInSlot[i + 1], kOffBase, vOffBase);
      }

      RunHalfTile(sF32, qVec, kVec, vVec, oVec, TILE_R, TILE_N, outSid, hv, decTask, betTask);

      LocalTensor<bfloat16_t> oBf16 = outVecQ_.AllocTensor<bfloat16_t>();
      Cast(oBf16, oVec, RoundMode::CAST_RINT, M_ * HD);
      outVecQ_.EnQue(oBf16);
      oBf16 = outVecQ_.DeQue<bfloat16_t>();
      for (uint32_t m = 0; m < M_; ++m) {
        DataCopy(outGm_[static_cast<uint64_t>((d * M_ + m) * nv_ + hv) * HD],
          oBf16[m * HD], HD);
      }
      outVecQ_.FreeTensor(oBf16);
    }
  }

private:
  uint32_t D_, M_, nk_, nv_, hd_, qkv_dim_, bSlots_, bdim_, gqa_;
  float    scale_, eps_;

  GlobalTensor<bfloat16_t> qkvGm_, stateGm_, outGm_;
  GlobalTensor<uint16_t>   baRawGm_;
  GlobalTensor<float>      negExpGm_, dtBiasGm_;
  GlobalTensor<int32_t>    inSlotGm_, outSidGm_;

  TQue<QuePosition::VECIN, 2>  inStateQ_, inVecQ_;
  TQue<QuePosition::VECOUT, 4> outStateQ_;
  TQue<QuePosition::VECOUT, 2> outVecQ_;
  TBuf<TPosition::VECCALC>     sF32Buf_, smallBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void gdn_verify_fused950(GM_ADDR mixed_qkv,
  GM_ADDR ba, GM_ADDR neg_exp_a, GM_ADDR dt_bias, GM_ADDR state,
  GM_ADDR in_slots, GM_ADDR out_sids, GM_ADDR out, GM_ADDR workspace,
  GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(GdnVerifyFused950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                   pipe;
  GdnVerifyFused950Kernel op;
  op.Init(mixed_qkv, ba, neg_exp_a, dt_bias, state, in_slots, out_sids, out, td,
    &pipe);
  op.Process();
}
