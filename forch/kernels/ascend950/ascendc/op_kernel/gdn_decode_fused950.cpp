#include "kernel_operator.h"
#include "gdn_decode_fused950_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t HD        = 128;
constexpr int32_t HEAD_N    = HD * HD; // 16384 elems = 32 KB BF16
constexpr int32_t MAX_D     = 64;
constexpr int32_t MAX_NV    = 64;
constexpr int32_t MAX_TASKS = 64; // max active heads per AIV (32*48/56 = 28 <= 64)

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

// Native Ascend 950 (dav-c310) SIMD Vector-Register Fused GDN Head Kernel:
// Processes ALL 128 rows of S[128, 128] (BF16 -> FP32 -> update -> BF16)
// 100% in vector registers with 2-row unrolling and ZERO intermediate UB traffic!
__simd_vf__ inline void GdnFullHeadVF(__ubuf__ bfloat16_t *sIn,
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

  for (uint32_t r = 0; r < static_cast<uint32_t>(HD); r += 2U) {
    const uint32_t offA = r * 128U;
    const uint32_t offB = (r + 1U) * 128U;

    // 1. Load & unpack 2 rows (256 BF16 = 4 unpacked halves) -> 4 FP32 vregs
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbA0, sIn + offA);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbA1, sIn + offA + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbB0, sIn + offB);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(sbB1, sIn + offB + 64U);

    Reg::Cast<float, bfloat16_t, kBf2F32>(sA0, sbA0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(sA1, sbA1, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(sB0, sbB0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(sB1, sbB1, mAllF32);

    // 2. Exponential decay in registers
    Reg::Muls(sA0, sA0, decay, mAllF32);
    Reg::Muls(sA1, sA1, decay, mAllF32);
    Reg::Muls(sB0, sB0, decay, mAllF32);
    Reg::Muls(sB1, sB1, decay, mAllF32);

    // 3. vhat = S @ k (fused Mul + MulAddDst + ReduceSum)
    Reg::Mul(pA, sA0, k0, mAllF32);
    Reg::Mul(pB, sB0, k0, mAllF32);
    Reg::MulAddDst(pA, sA1, k1, mAllF32);
    Reg::MulAddDst(pB, sB1, k1, mAllF32);
    Reg::ReduceSum(vhA, pA, mAllF32);
    Reg::ReduceSum(vhB, pB, mAllF32);

    // 4. delta = (v[r] - vhat) * beta, broadcast lane 0 to all 64 lanes in-reg
    Reg::Duplicate(vA, vUb[r], mOneF32);
    Reg::Duplicate(vB, vUb[r + 1U], mOneF32);
    Reg::Sub(dA, vA, vhA, mOneF32);
    Reg::Sub(dB, vB, vhB, mOneF32);
    Reg::Muls(dA, dA, beta, mOneF32);
    Reg::Muls(dB, dB, beta, mOneF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dA, dA, mAllF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(dB, dB, mAllF32);

    // 5. Rank-1 state update in registers: S += delta * k^T
    Reg::MulAddDst(sA0, k0, dA, mAllF32);
    Reg::MulAddDst(sA1, k1, dA, mAllF32);
    Reg::MulAddDst(sB0, k0, dB, mAllF32);
    Reg::MulAddDst(sB1, k1, dB, mAllF32);

    // 6. Output projection in registers: o = S_new @ q
    Reg::Mul(pA, sA0, q0, mAllF32);
    Reg::Mul(pB, sB0, q0, mAllF32);
    Reg::MulAddDst(pA, sA1, q1, mAllF32);
    Reg::MulAddDst(pB, sB1, q1, mAllF32);
    Reg::ReduceSum(oA, pA, mAllF32);
    Reg::ReduceSum(oB, pB, mAllF32);
    Reg::StoreUnAlign(oPtr, oA, uOut, 1U);
    Reg::StoreUnAlign(oPtr, oB, uOut, 1U);

    // 7. Cast & pack store updated state BF16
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

class GdnDecodeFused950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR mixed_qkv, GM_ADDR ba, GM_ADDR neg_exp_a,
    GM_ADDR dt_bias, GM_ADDR state, GM_ADDR actual_seq_lengths,
    GM_ADDR ssm_state_indices, GM_ADDR out,
    const GdnDecodeFused950TilingData &t, TPipe *pipe) {
    D_       = t.D;
    nk_      = t.nk;
    nv_      = t.nv;
    hd_      = t.hd;
    qkv_dim_ = t.qkv_dim;
    bdim_    = t.block_dim;
    scale_   = t.scale;
    eps_     = t.eps;
    gqa_     = nv_ / nk_;

    qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mixed_qkv));
    baRawGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(ba));
    negExpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(neg_exp_a));
    dtBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dt_bias));
    stateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(state));
    lensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(actual_seq_lengths));
    idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ssm_state_indices));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

    // Full 128x128 (32 KB) double-buffered state queues! Total UB ~148 KB < 256 KB!
    pipe->InitBuffer(inStateQ_, 2, HEAD_N * sizeof(bfloat16_t));  // 64 KB
    pipe->InitBuffer(outStateQ_, 2, HEAD_N * sizeof(bfloat16_t)); // 64 KB
    pipe->InitBuffer(inVecQ_, 2, 3 * HD * sizeof(bfloat16_t));    // 1.5 KB
    pipe->InitBuffer(outVecQ_, 2, HD * sizeof(bfloat16_t));       // 0.5 KB
    pipe->InitBuffer(smallBuf_, 1536 * sizeof(float));            // 6 KB
    pipe->InitBuffer(baBuf_, MAX_D * 2 * MAX_NV * sizeof(uint16_t)); // 16 KB
  }

  __aicore__ inline void PrefetchHead(
    uint32_t b, uint32_t hv, uint32_t slot, uint32_t kOffBase, uint32_t vOffBase) {
    const uint32_t hk        = hv / gqa_;
    const uint64_t qkvRow    = static_cast<uint64_t>(b) * qkv_dim_;
    const uint64_t stateBase =
      (static_cast<uint64_t>(slot) * nv_ + hv) * HEAD_N;

    LocalTensor<bfloat16_t> qkvIn = inVecQ_.AllocTensor<bfloat16_t>();
    DataCopy(qkvIn[0], qkvGm_[qkvRow + hk * HD], HD);
    DataCopy(qkvIn[HD], qkvGm_[qkvRow + kOffBase + hk * HD], HD);
    DataCopy(qkvIn[2 * HD], qkvGm_[qkvRow + vOffBase + hv * HD], HD);
    inVecQ_.EnQue(qkvIn);

    LocalTensor<bfloat16_t> sIn = inStateQ_.AllocTensor<bfloat16_t>();
    DataCopy(sIn, stateGm_[stateBase], HEAD_N);
    inStateQ_.EnQue(sIn);
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    LocalTensor<float>    small    = smallBuf_.Get<float>();
    LocalTensor<uint16_t> baUb     = baBuf_.Get<uint16_t>();
    LocalTensor<float>    qVec     = small[0];    // [128]
    LocalTensor<float>    kVec     = small[128];  // [128]
    LocalTensor<float>    vVec     = small[256];  // [128]
    LocalTensor<float>    oVec     = small[384];  // [128]
    LocalTensor<float>    sqTmp    = small[512];  // [128]
    LocalTensor<float>    redTmp   = small[640];  // [64]
    LocalTensor<float>    brcb8    = small[704];  // [64]
    LocalTensor<float>    gBVec    = small[768];  // [64]
    LocalTensor<float>    gSpVec   = small[832];  // [64]
    LocalTensor<float>    gNeVec   = small[896];  // [64]
    LocalTensor<float>    gSpOut   = small[960];  // [64]
    LocalTensor<float>    gBeta    = small[1024]; // [64]
    LocalTensor<float>    gDecay   = small[1088]; // [64]
    LocalTensor<float>    negExpUb = small[1152]; // [128]
    LocalTensor<float>    dtBiasUb = small[1280]; // [128]

    const uint32_t totalTasks = D_ * nv_;
    const uint32_t kOffBase   = nk_ * HD;
    const uint32_t vOffBase   = 2 * nk_ * HD;

    // 1. Batch-load negExp, dtBias, ba via MTE2 DataCopy (eliminates ~176 uncoalesced GM reads!)
    const bool fastPrologue =
      (D_ <= MAX_D) && (nv_ <= MAX_NV) && (((nv_ * sizeof(float)) & 31U) == 0U);
    if (fastPrologue) {
      DataCopy(negExpUb, negExpGm_, nv_);
      DataCopy(dtBiasUb, dtBiasGm_, nv_);
      DataCopy(baUb, baRawGm_, D_ * 2U * nv_);
      SyncMTE2S();
    }

    int32_t lensCache[MAX_D];
    int32_t idxCache[MAX_D];
    for (uint32_t b = 0; b < D_ && b < MAX_D; ++b) {
      lensCache[b] = lensGm_.GetValue(b);
      idxCache[b]  = idxGm_.GetValue(b);
    }

    uint32_t taskB[MAX_TASKS];
    uint32_t taskHv[MAX_TASKS];
    uint32_t taskSlot[MAX_TASKS];
    float    taskSpRaw[MAX_TASKS];
    int32_t  nAct = 0;

    Duplicate(gBVec, 0.0F, 64);
    Duplicate(gSpVec, 0.0F, 64);
    Duplicate(gNeVec, 0.0F, 64);
    SyncVS();

    for (uint32_t task = coreId; task < totalTasks; task += bdim_) {
      const uint32_t b  = task / nv_;
      const uint32_t hv = task % nv_;
      const int32_t  ln = (b < MAX_D) ? lensCache[b] : lensGm_.GetValue(b);
      if (ln <= 0) {
        LocalTensor<bfloat16_t> zOut = outVecQ_.AllocTensor<bfloat16_t>();
        Duplicate(zOut.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), HD);
        outVecQ_.EnQue(zOut);
        zOut = outVecQ_.DeQue<bfloat16_t>();
        DataCopy(outGm_[static_cast<uint64_t>(b * nv_ + hv) * HD], zOut, HD);
        outVecQ_.FreeTensor(zOut);
        continue;
      }
      const uint32_t slot =
        static_cast<uint32_t>((b < MAX_D) ? idxCache[b] : idxGm_.GetValue(b));
      const float bVal = fastPrologue
        ? bf16_bits_to_f32(baUb.GetValue(b * 2 * nv_ + hv))
        : bf16_bits_to_f32(baRawGm_.GetValue(b * 2 * nv_ + hv));
      const float aVal = fastPrologue
        ? bf16_bits_to_f32(baUb.GetValue(b * 2 * nv_ + nv_ + hv))
        : bf16_bits_to_f32(baRawGm_.GetValue(b * 2 * nv_ + nv_ + hv));
      const float negEA =
        fastPrologue ? negExpUb.GetValue(hv) : negExpGm_.GetValue(hv);
      const float dtB =
        fastPrologue ? dtBiasUb.GetValue(hv) : dtBiasGm_.GetValue(hv);
      const float spIn = aVal + dtB;

      taskB[nAct]     = b;
      taskHv[nAct]    = hv;
      taskSlot[nAct]  = slot;
      taskSpRaw[nAct] = spIn;
      const float negB = (-bVal > 80.0F) ? 80.0F : (-bVal < -80.0F ? -80.0F : -bVal);
      gBVec.SetValue(nAct, negB);
      gSpVec.SetValue(nAct, spIn > 20.0F ? 0.0F : (spIn < -80.0F ? -80.0F : spIn));
      gNeVec.SetValue(nAct, negEA);
      ++nAct;
    }

    if (nAct == 0) {
      return;
    }

    // Vectorized beta & decay pass for all tasks on this AIV
    SyncSV();
    Exp(gBVec, gBVec, 64);
    Adds(gBVec, gBVec, 1.0F, 64);
    Duplicate(gBeta, 1.0F, 64);
    Div(gBeta, gBeta, gBVec, 64);

    Exp(gSpVec, gSpVec, 64);
    Adds(gSpVec, gSpVec, 1.0F, 64);
    Ln(gSpOut, gSpVec, 64);
    SyncVS();
    for (int32_t i = 0; i < nAct; ++i) {
      if (taskSpRaw[i] > 20.0F) {
        gSpOut.SetValue(i, taskSpRaw[i]);
      }
    }
    SyncSV();
    Mul(gDecay, gNeVec, gSpOut, 64);
    Exp(gDecay, gDecay, 64);
    SyncVS();

    float betaArr[MAX_TASKS];
    float decayArr[MAX_TASKS];
    for (int32_t i = 0; i < nAct; ++i) {
      betaArr[i]  = gBeta.GetValue(i);
      decayArr[i] = gDecay.GetValue(i);
    }

    // 2. Cross-head full-128x128 double-buffered MTE2 -> VF(Reg) -> MTE3 loop!
    BinaryRepeatParams normScaleParams{1, 1, 0, 8, 8, 0};
    BrcbRepeatParams   brcbParams(1, 8);

    PrefetchHead(taskB[0], taskHv[0], taskSlot[0], kOffBase, vOffBase);

    for (int32_t i = 0; i < nAct; ++i) {
      // Kick off MTE2 prefetch for NEXT head immediately so it overlaps 100% with compute!
      if (i + 1 < nAct) {
        PrefetchHead(
          taskB[i + 1], taskHv[i + 1], taskSlot[i + 1], kOffBase, vOffBase);
      }

      const uint32_t b         = taskB[i];
      const uint32_t hv        = taskHv[i];
      const uint64_t stateBase =
        (static_cast<uint64_t>(taskSlot[i]) * nv_ + hv) * HEAD_N;
      const float beta  = betaArr[i];
      const float decay = decayArr[i];

      // Cast & vectorized L2Norm(q) * scale and L2Norm(k)
      LocalTensor<bfloat16_t> qkvIn = inVecQ_.DeQue<bfloat16_t>();
      Cast(qVec, qkvIn[0], RoundMode::CAST_NONE, HD);
      Cast(kVec, qkvIn[HD], RoundMode::CAST_NONE, HD);
      Cast(vVec, qkvIn[2 * HD], RoundMode::CAST_NONE, HD);
      inVecQ_.FreeTensor(qkvIn);

      Mul(sqTmp, qVec, qVec, HD);
      Add(redTmp, sqTmp[0], sqTmp[64], 64);
      WholeReduceSum(redTmp, redTmp, 64, 1, 1, 1, 8);
      Adds(redTmp, redTmp, eps_, 8);
      Rsqrt(redTmp, redTmp, 8);
      Muls(redTmp, redTmp, scale_, 8);
      Brcb(brcb8, redTmp, 1, brcbParams);
      Mul(qVec, qVec, brcb8, 64, 2, normScaleParams);

      Mul(sqTmp, kVec, kVec, HD);
      Add(redTmp, sqTmp[0], sqTmp[64], 64);
      WholeReduceSum(redTmp, redTmp, 64, 1, 1, 1, 8);
      Adds(redTmp, redTmp, eps_, 8);
      Rsqrt(redTmp, redTmp, 8);
      Brcb(brcb8, redTmp, 1, brcbParams);
      Mul(kVec, kVec, brcb8, 64, 2, normScaleParams);

      // Ensure vVec write on PIPE_V is visible to scalar vUb[r] inside VF
      SyncVS();

      LocalTensor<bfloat16_t> sIn  = inStateQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> sOut = outStateQ_.AllocTensor<bfloat16_t>();

      GdnFullHeadVF(
        reinterpret_cast<__ubuf__ bfloat16_t *>(sIn.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(sOut.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(qVec.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(kVec.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(vVec.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(oVec.GetPhyAddr()),
        decay, beta);

      inStateQ_.FreeTensor(sIn);
      outStateQ_.EnQue(sOut);
      sOut = outStateQ_.DeQue<bfloat16_t>();
      DataCopy(stateGm_[stateBase], sOut, HEAD_N);
      outStateQ_.FreeTensor(sOut);

      // Async write output [128] BF16
      LocalTensor<bfloat16_t> oBf16 = outVecQ_.AllocTensor<bfloat16_t>();
      Cast(oBf16, oVec, RoundMode::CAST_RINT, HD);
      outVecQ_.EnQue(oBf16);
      oBf16 = outVecQ_.DeQue<bfloat16_t>();
      DataCopy(outGm_[static_cast<uint64_t>(b * nv_ + hv) * HD], oBf16, HD);
      outVecQ_.FreeTensor(oBf16);
    }
  }

private:
  uint32_t D_, nk_, nv_, hd_, qkv_dim_, bdim_, gqa_;
  float    scale_, eps_;

  GlobalTensor<bfloat16_t> qkvGm_, stateGm_, outGm_;
  GlobalTensor<uint16_t>   baRawGm_;
  GlobalTensor<float>      negExpGm_, dtBiasGm_;
  GlobalTensor<int32_t>    lensGm_, idxGm_;

  TQue<QuePosition::VECIN, 2>  inStateQ_, inVecQ_;
  TQue<QuePosition::VECOUT, 2> outStateQ_, outVecQ_;
  TBuf<TPosition::VECCALC>     smallBuf_, baBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void gdn_decode_fused950(GM_ADDR mixed_qkv,
  GM_ADDR ba, GM_ADDR neg_exp_a, GM_ADDR dt_bias, GM_ADDR state,
  GM_ADDR actual_seq_lengths, GM_ADDR ssm_state_indices, GM_ADDR out,
  GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(GdnDecodeFused950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                   pipe;
  GdnDecodeFused950Kernel op;
  op.Init(mixed_qkv, ba, neg_exp_a, dt_bias, state, actual_seq_lengths,
    ssm_state_indices, out, td, &pipe);
  op.Process();
}
