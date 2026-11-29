#include "kernel_operator.h"
#include "gdn_verify_fused950_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t HD        = 128;
constexpr int32_t TILE_R    = 64;
constexpr int32_t TILE_N    = TILE_R * HD; // 8192 elems = 16 KB BF16
constexpr int32_t HEAD_N    = HD * HD;     // 16384 elems = 32 KB BF16
constexpr int32_t MAX_M     = 4;           // supports up to K=3 spec tokens (M=4)
constexpr int32_t MAX_D     = 64;
constexpr int32_t MAX_NV    = 64;
constexpr int32_t MAX_TASKS = 64;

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

// Native Ascend 950 (dav-c310) SIMD Vector-Register Single-Step Half-Tile VF:
// Identical fast loop to GdnDecodeFused950 V3 (loads q0,q1,k0,k1 ONCE per step,
// uses StoreUnAlign for oUb, ZERO unaligned FIRST_ELEMENT stalls).
// Stepping sIn -> sOut[0] -> sOut[1] -> ... -> sOut[M-1] in UB keeps all
// intermediate states in UB (zero HBM re-reads) while streaming each completed
// snapshot sOut[m] to HBM asynchronously!
__simd_vf__ inline void GdnVerifyStepHalfVF(__ubuf__ bfloat16_t *sIn,
  __ubuf__ bfloat16_t *sOut, __ubuf__ float *qUb, __ubuf__ float *kUb,
  __ubuf__ float *vUb, __ubuf__ float *oUb, float decay, float beta) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

  Reg::MaskReg mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  uint32_t     oneCnt  = 1U;
  Reg::MaskReg mOneF32 = Reg::UpdateMask<float>(oneCnt);

  Reg::RegTensor<float> q0, q1, k0, k1;
  Reg::LoadAlign(q0, qUb);
  Reg::LoadAlign(q1, qUb + 64);
  Reg::LoadAlign(k0, kUb);
  Reg::LoadAlign(k1, kUb + 64);

  Reg::RegTensor<bfloat16_t> sbA0, sbA1, sbB0, sbB1;
  Reg::RegTensor<float>      sA0, sA1, sB0, sB1;
  Reg::RegTensor<float>      pA, pB, vhA, vhB, dA, dB, vA, vB, oA, oB;
  Reg::UnalignReg            uOut;
  __ubuf__ float            *oPtr = oUb;

  for (uint32_t r = 0; r < static_cast<uint32_t>(TILE_R); r += 2U) {
    const uint32_t offA = r * 128U;
    const uint32_t offB = (r + 1U) * 128U;

    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbA0, sIn + offA);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbA1, sIn + offA + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbB0, sIn + offB);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbB1, sIn + offB + 64U);

    Reg::Cast<float, bfloat16_t, kBf2F32>(sA0, sbA0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(sA1, sbA1, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(sB0, sbB0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(sB1, sbB1, mAllF32);

    Reg::Muls(sA0, sA0, decay, mAllF32);
    Reg::Muls(sA1, sA1, decay, mAllF32);
    Reg::Muls(sB0, sB0, decay, mAllF32);
    Reg::Muls(sB1, sB1, decay, mAllF32);

    Reg::Mul(pA, sA0, k0, mAllF32);
    Reg::Mul(pB, sB0, k0, mAllF32);
    Reg::MulAddDst(pA, sA1, k1, mAllF32);
    Reg::MulAddDst(pB, sB1, k1, mAllF32);
    Reg::ReduceSum(vhA, pA, mAllF32);
    Reg::ReduceSum(vhB, pB, mAllF32);

    Reg::Duplicate(vA, vUb[r], mOneF32);
    Reg::Duplicate(vB, vUb[r + 1U], mOneF32);
    Reg::Sub(dA, vA, vhA, mOneF32);
    Reg::Sub(dB, vB, vhB, mOneF32);
    Reg::Muls(dA, dA, beta, mOneF32);
    Reg::Muls(dB, dB, beta, mOneF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dA, dA, mAllF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dB, dB, mAllF32);

    Reg::MulAddDst(sA0, k0, dA, mAllF32);
    Reg::MulAddDst(sA1, k1, dA, mAllF32);
    Reg::MulAddDst(sB0, k0, dB, mAllF32);
    Reg::MulAddDst(sB1, k1, dB, mAllF32);

    Reg::Mul(pA, sA0, q0, mAllF32);
    Reg::Mul(pB, sB0, q0, mAllF32);
    Reg::MulAddDst(pA, sA1, q1, mAllF32);
    Reg::MulAddDst(pB, sB1, q1, mAllF32);
    Reg::ReduceSum(oA, pA, mAllF32);
    Reg::ReduceSum(oB, pB, mAllF32);
    Reg::StoreUnAlign(oPtr, oA, uOut, 1U);
    Reg::StoreUnAlign(oPtr, oB, uOut, 1U);

    Reg::Cast<bfloat16_t, float, kF322Bf>(sbA0, sA0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sbA1, sA1, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sbB0, sB0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(sbB1, sB1, mAllF32);

    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + offA, sbA0, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + offA + 64U, sbA1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + offB, sbB0, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + offB + 64U, sbB1, mAllF32);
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

    // Double-buffered 64x128 half-tile queues!
    // inStateQ_: 2 * 16 KB = 32 KB
    // outStateQ_: 2 * (M * 16 KB) <= 128 KB (for M <= 4)
    // inVecQ_: 2 * (3 * MAX_M * 128 * 2B) = 6 KB
    // outVecQ_: 2 * (MAX_M * 128 * 2B) = 2 KB
    // smallBuf_: 4096 * 4B = 16 KB
    // Total UB <= 184 KB < 256 KB!
    const uint32_t mCap = (M_ > static_cast<uint32_t>(MAX_M)) ? M_ : static_cast<uint32_t>(MAX_M);
    pipe->InitBuffer(inStateQ_, 2, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(outStateQ_, 2, mCap * TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(inVecQ_, 2, 3U * mCap * HD * sizeof(bfloat16_t));
    pipe->InitBuffer(outVecQ_, 2, mCap * HD * sizeof(bfloat16_t));
    pipe->InitBuffer(smallBuf_, 4096U * sizeof(float));
  }

  __aicore__ inline void PrefetchQkvAndHalf0(
    uint32_t d, uint32_t hv, uint32_t inSlot, uint32_t kOffBase, uint32_t vOffBase) {
    const uint32_t hk = hv / gqa_;
    LocalTensor<bfloat16_t> qkvIn = inVecQ_.AllocTensor<bfloat16_t>();
    for (uint32_t m = 0; m < M_; ++m) {
      const uint64_t row = static_cast<uint64_t>(d * M_ + m) * qkv_dim_;
      DataCopy(qkvIn[(0U * M_ + m) * HD], qkvGm_[row + hk * HD], HD);
      DataCopy(qkvIn[(1U * M_ + m) * HD], qkvGm_[row + kOffBase + hk * HD], HD);
      DataCopy(qkvIn[(2U * M_ + m) * HD], qkvGm_[row + vOffBase + hv * HD], HD);
    }
    inVecQ_.EnQue(qkvIn);

    const uint64_t stateBase = (static_cast<uint64_t>(inSlot) * nv_ + hv) * HEAD_N;
    LocalTensor<bfloat16_t> sIn0 = inStateQ_.AllocTensor<bfloat16_t>();
    DataCopy(sIn0, stateGm_[stateBase], TILE_N);
    inStateQ_.EnQue(sIn0);
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    LocalTensor<float> small    = smallBuf_.Get<float>();
    LocalTensor<float> qVec     = small[0];    // [MAX_M * 128] = 512
    LocalTensor<float> kVec     = small[512];  // [MAX_M * 128] = 512
    LocalTensor<float> vVec     = small[1024]; // [MAX_M * 128] = 512
    LocalTensor<float> oVec     = small[1536]; // [MAX_M * 128] = 512
    LocalTensor<float> sqTmp    = small[2048]; // [512]
    LocalTensor<float> redTmp   = small[2560]; // [64]
    LocalTensor<float> brcb8    = small[2624]; // [64]
    LocalTensor<float> gBVec    = small[2688]; // [256] (MAX_TASKS * MAX_M <= 256)
    LocalTensor<float> gSpVec   = small[2944]; // [256]
    LocalTensor<float> gNeVec   = small[3200]; // [256]
    LocalTensor<float> gSpOut   = small[3456]; // [256]
    LocalTensor<float> gBeta    = small[3712]; // [128] -> wait: need 256! Use oVec/sqTmp during prologue!
    // Wait: during prologue, qVec/kVec/vVec/oVec/sqTmp are ALL unused!
    // Put prologue arrays in small[0..1535] and copy beta/decay to stack + small[3712..3775]!
    LocalTensor<float> pBVec    = small[0];    // [256]
    LocalTensor<float> pSpVec   = small[256];  // [256]
    LocalTensor<float> pNeVec   = small[512];  // [256]
    LocalTensor<float> pSpOut   = small[768];  // [256]
    LocalTensor<float> pBeta    = small[1024]; // [256]
    LocalTensor<float> pDecay   = small[1280]; // [256]
    LocalTensor<float> negExpUb = small[3712]; // [128]
    LocalTensor<float> dtBiasUb = small[3840]; // [128]
    LocalTensor<float> curDecUb = small[3968]; // [16] per-task decay[0..M-1]
    LocalTensor<float> curBetUb = small[3984]; // [16] per-task beta[0..M-1]

    const uint32_t totalTasks = D_ * nv_;
    const uint32_t kOffBase   = nk_ * HD;
    const uint32_t vOffBase   = 2U * nk_ * HD;

    const bool fastCoeff = (nv_ <= MAX_NV) && (((nv_ * sizeof(float)) & 31U) == 0U);
    if (fastCoeff) {
      DataCopy(negExpUb, negExpGm_, nv_);
      DataCopy(dtBiasUb, dtBiasGm_, nv_);
      SyncMTE2S();
    }

    int32_t inSlotArr[MAX_D];
    int32_t outSidArr[MAX_D];
    for (uint32_t d = 0; d < D_ && d < static_cast<uint32_t>(MAX_D); ++d) {
      inSlotArr[d] = inSlotGm_.GetValue(d);
      outSidArr[d] = outSidGm_.GetValue(d);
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
      const int32_t  inSl = (d < static_cast<uint32_t>(MAX_D))
        ? inSlotArr[d]
        : inSlotGm_.GetValue(d);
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
        (d < static_cast<uint32_t>(MAX_D)) ? outSidArr[d] : outSidGm_.GetValue(d));
      const float negEA = fastCoeff ? negExpUb.GetValue(hv) : negExpGm_.GetValue(hv);
      const float dtB   = fastCoeff ? dtBiasUb.GetValue(hv) : dtBiasGm_.GetValue(hv);

      taskD[nAct]      = d;
      taskHv[nAct]     = hv;
      taskInSlot[nAct] = static_cast<uint32_t>(inSl);
      taskOutSid[nAct] = outSid;

      for (uint32_t m = 0; m < M_; ++m) {
        const uint64_t baRow = static_cast<uint64_t>(d * M_ + m) * (2U * nv_);
        const float    bVal  = bf16_bits_to_f32(baRawGm_.GetValue(baRow + hv));
        const float    aVal  = bf16_bits_to_f32(baRawGm_.GetValue(baRow + nv_ + hv));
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

    // 2. Cross-head double-buffered MTE2 -> VF(M-step Reg) -> MTE3 loop!
    BinaryRepeatParams normScaleParams{1, 1, 0, 8, 8, 0};
    BrcbRepeatParams   brcbParams(1, 8);

    PrefetchQkvAndHalf0(taskD[0], taskHv[0], taskInSlot[0], kOffBase, vOffBase);

    for (int32_t i = 0; i < nAct; ++i) {
      const uint32_t d         = taskD[i];
      const uint32_t hv        = taskHv[i];
      const uint32_t inSlot    = taskInSlot[i];
      const uint32_t outSid    = taskOutSid[i];
      const uint64_t inStBase  = (static_cast<uint64_t>(inSlot) * nv_ + hv) * HEAD_N;

      // Prefetch half 1 of current head immediately
      LocalTensor<bfloat16_t> sIn1 = inStateQ_.AllocTensor<bfloat16_t>();
      DataCopy(sIn1, stateGm_[inStBase + TILE_N], TILE_N);
      inStateQ_.EnQue(sIn1);

      // Copy this task's M decay/beta values into UB for VF scalar reads
      for (uint32_t m = 0; m < M_; ++m) {
        curDecUb.SetValue(m, decayArr[i * static_cast<int32_t>(M_) + static_cast<int32_t>(m)]);
        curBetUb.SetValue(m, betaArr[i * static_cast<int32_t>(M_) + static_cast<int32_t>(m)]);
      }

      // Cast & batched L2Norm all M tokens' Q, K, V
      LocalTensor<bfloat16_t> qkvIn = inVecQ_.DeQue<bfloat16_t>();
      Cast(qVec, qkvIn[0], RoundMode::CAST_NONE, M_ * HD);
      Cast(kVec, qkvIn[M_ * HD], RoundMode::CAST_NONE, M_ * HD);
      Cast(vVec, qkvIn[2U * M_ * HD], RoundMode::CAST_NONE, M_ * HD);
      inVecQ_.FreeTensor(qkvIn);

      {
        const BinaryRepeatParams foldParams{1, 1, 1, 16, 16, 16};
        const BinaryRepeatParams rowScaleParams{1, 1, 0, 16, 16, 1};
        const uint8_t            mReps = static_cast<uint8_t>(M_);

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
      }

      // Make vVec visible to scalar reads inside VF
      SyncVS();

      // ---- Half 0 (rows 0..63) ----
      {
        LocalTensor<bfloat16_t> sIn  = inStateQ_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> sOut = outStateQ_.AllocTensor<bfloat16_t>();
        __ubuf__ bfloat16_t    *curIn =
          reinterpret_cast<__ubuf__ bfloat16_t *>(sIn.GetPhyAddr());
        for (uint32_t m = 0; m < M_; ++m) {
          __ubuf__ bfloat16_t *curOut =
            reinterpret_cast<__ubuf__ bfloat16_t *>(sOut[m * TILE_N].GetPhyAddr());
          GdnVerifyStepHalfVF(curIn, curOut,
            reinterpret_cast<__ubuf__ float *>(qVec[m * HD].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(kVec[m * HD].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(vVec[m * HD].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(oVec[m * HD].GetPhyAddr()),
            decayArr[i * static_cast<int32_t>(M_) + static_cast<int32_t>(m)],
            betaArr[i * static_cast<int32_t>(M_) + static_cast<int32_t>(m)]);
          PipeBarrier<PIPE_V>();
          curIn = curOut;
        }
        inStateQ_.FreeTensor(sIn);
        outStateQ_.EnQue(sOut);
        sOut = outStateQ_.DeQue<bfloat16_t>();
        for (uint32_t m = 0; m < M_; ++m) {
          const uint64_t outSlot = static_cast<uint64_t>(m) * bSlots_ + outSid;
          const uint64_t outBase = (outSlot * nv_ + hv) * HEAD_N;
          DataCopy(stateGm_[outBase], sOut[m * TILE_N], TILE_N);
        }
        outStateQ_.FreeTensor(sOut);
      }

      // Prefetch NEXT head BEFORE computing half 1!
      if (i + 1 < nAct) {
        PrefetchQkvAndHalf0(
          taskD[i + 1], taskHv[i + 1], taskInSlot[i + 1], kOffBase, vOffBase);
      }

      // ---- Half 1 (rows 64..127) ----
      {
        LocalTensor<bfloat16_t> sIn  = inStateQ_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> sOut = outStateQ_.AllocTensor<bfloat16_t>();
        __ubuf__ bfloat16_t    *curIn =
          reinterpret_cast<__ubuf__ bfloat16_t *>(sIn.GetPhyAddr());
        for (uint32_t m = 0; m < M_; ++m) {
          __ubuf__ bfloat16_t *curOut =
            reinterpret_cast<__ubuf__ bfloat16_t *>(sOut[m * TILE_N].GetPhyAddr());
          GdnVerifyStepHalfVF(curIn, curOut,
            reinterpret_cast<__ubuf__ float *>(qVec[m * HD].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(kVec[m * HD].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(vVec[m * HD + TILE_R].GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(oVec[m * HD + TILE_R].GetPhyAddr()),
            decayArr[i * static_cast<int32_t>(M_) + static_cast<int32_t>(m)],
            betaArr[i * static_cast<int32_t>(M_) + static_cast<int32_t>(m)]);
          PipeBarrier<PIPE_V>();
          curIn = curOut;
        }
        inStateQ_.FreeTensor(sIn);
        outStateQ_.EnQue(sOut);
        sOut = outStateQ_.DeQue<bfloat16_t>();
        for (uint32_t m = 0; m < M_; ++m) {
          const uint64_t outSlot = static_cast<uint64_t>(m) * bSlots_ + outSid;
          const uint64_t outBase = (outSlot * nv_ + hv) * HEAD_N + TILE_N;
          DataCopy(stateGm_[outBase], sOut[m * TILE_N], TILE_N);
        }
        outStateQ_.FreeTensor(sOut);
      }

      // Cast & write outputs o[0..M-1]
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
  TQue<QuePosition::VECOUT, 2> outStateQ_, outVecQ_;
  TBuf<TPosition::VECCALC>     smallBuf_;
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
