#include "kernel_operator.h"
#include "rms_norm_gated_mx_quant950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t HD           = 128U;
constexpr uint32_t GRP          = 32U;
constexpr uint32_t GRP_PER_H    = HD / GRP;           // 4 MXFP8 groups per 128-elem head
constexpr uint32_t MAX_TH       = 48U;                // max 48 heads/tile
constexpr uint32_t MAX_TG_ALIGN = 256U;               // multiple of 64 for SIMD VF

// Single-pass register-fused BF16->FP32 + RMSNorm(x, w, eps) * SiLU(z) + Abs(out)
// on Ascend 950 (dav-c310). Keeps x, z, w, rstd, SiLU in vector registers across
// 2 interleaved heads (h, h+1) per iteration, eliminating ~12 full-tile UB passes!
template <bool USE_SIGMOID>
__simd_vf__ inline void RmsNormGatedFusedVF(__ubuf__ float *xOutF32,
  __ubuf__ float *absOutF32, __ubuf__ bfloat16_t *xInBf,
  __ubuf__ bfloat16_t *zInBf, __ubuf__ float *wF32, uint32_t curH, float eps) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::ExpSpecificMode kFastExp = {
    Reg::MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::SqrtSpecificMode kFastSqrt = {
    Reg::MaskMergeMode::ZEROING, false, SqrtAlgo::PRECISION_1ULP_FTZ_TRUE};

  Reg::MaskReg mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  uint32_t     oneCnt  = 1U;
  Reg::MaskReg mOneF32 = Reg::UpdateMask<float>(oneCnt);

  Reg::RegTensor<float> w0, w1, oneReg, oneAllReg;
  Reg::LoadAlign(w0, wF32);
  Reg::LoadAlign(w1, wF32 + 64U);
  Reg::Duplicate(oneReg, 1.0F, mOneF32);
  if constexpr (USE_SIGMOID) {
    Reg::Duplicate(oneAllReg, 1.0F, mAllF32);
  }

  Reg::RegTensor<bfloat16_t> b0, b1, b2, b3;
  Reg::RegTensor<float>      xA0, xA1, xB0, xB1;
  Reg::RegTensor<float>      zA0, zA1, zB0, zB1;
  Reg::RegTensor<float>      tA0, tA1, tB0, tB1;

  const float invHd = 1.0F / static_cast<float>(HD);
  for (uint32_t h = 0; h < curH; h += 2U) {
    const uint32_t offA = (h + 0U) * HD;
    const uint32_t offB = (h + 1U) * HD;

    // 1. Load & cast x for 2 heads
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b0, xInBf + offA);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b1, xInBf + offA + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b2, xInBf + offB);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b3, xInBf + offB + 64U);
    Reg::Cast<float, bfloat16_t, kBf2F32>(xA0, b0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(xA1, b1, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(xB0, b2, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(xB1, b3, mAllF32);

    // 2. RMSNorm(x, w, eps) in registers (single-instruction hardware vsqrt/vdiv)
    Reg::Mul(tA0, xA0, xA0, mAllF32);
    Reg::Mul(tB0, xB0, xB0, mAllF32);
    Reg::MulAddDst(tA0, xA1, xA1, mAllF32);
    Reg::MulAddDst(tB0, xB1, xB1, mAllF32);
    Reg::ReduceSum(tA0, tA0, mAllF32);
    Reg::ReduceSum(tB0, tB0, mAllF32);
    Reg::Muls(tA0, tA0, invHd, mOneF32);
    Reg::Muls(tB0, tB0, invHd, mOneF32);
    Reg::Adds(tA0, tA0, eps, mOneF32);
    Reg::Adds(tB0, tB0, eps, mOneF32);
    Reg::Sqrt<float, &kFastSqrt>(tA0, tA0, mOneF32);
    Reg::Sqrt<float, &kFastSqrt>(tB0, tB0, mOneF32);
    Reg::Div<float, &kFastDiv>(tA0, oneReg, tA0, mOneF32);
    Reg::Div<float, &kFastDiv>(tB0, oneReg, tB0, mOneF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(tA0, tA0, mAllF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(tB0, tB0, mAllF32);

    Reg::Mul(xA0, xA0, tA0, mAllF32);
    Reg::Mul(xA1, xA1, tA0, mAllF32);
    Reg::Mul(xB0, xB0, tB0, mAllF32);
    Reg::Mul(xB1, xB1, tB0, mAllF32);
    Reg::Mul(xA0, xA0, w0, mAllF32);
    Reg::Mul(xA1, xA1, w1, mAllF32);
    Reg::Mul(xB0, xB0, w0, mAllF32);
    Reg::Mul(xB1, xB1, w1, mAllF32);

    // 3. Load & cast z, compute SiLU(z) * norm(x) in registers
    //    (single-instruction hardware vexp + vdiv via PRECISION_1ULP_FTZ_TRUE)
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b0, zInBf + offA);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b1, zInBf + offA + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b2, zInBf + offB);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b3, zInBf + offB + 64U);
    Reg::Cast<float, bfloat16_t, kBf2F32>(zA0, b0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(zA1, b1, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(zB0, b2, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(zB1, b3, mAllF32);

    Reg::Neg(tA0, zA0, mAllF32);
    Reg::Neg(tA1, zA1, mAllF32);
    Reg::Neg(tB0, zB0, mAllF32);
    Reg::Neg(tB1, zB1, mAllF32);
    Reg::Mins(tA0, tA0, 80.0F, mAllF32);
    Reg::Mins(tA1, tA1, 80.0F, mAllF32);
    Reg::Mins(tB0, tB0, 80.0F, mAllF32);
    Reg::Mins(tB1, tB1, 80.0F, mAllF32);
    Reg::Exp<float, &kFastExp>(tA0, tA0, mAllF32);
    Reg::Exp<float, &kFastExp>(tA1, tA1, mAllF32);
    Reg::Exp<float, &kFastExp>(tB0, tB0, mAllF32);
    Reg::Exp<float, &kFastExp>(tB1, tB1, mAllF32);
    Reg::Adds(tA0, tA0, 1.0F, mAllF32);
    Reg::Adds(tA1, tA1, 1.0F, mAllF32);
    Reg::Adds(tB0, tB0, 1.0F, mAllF32);
    Reg::Adds(tB1, tB1, 1.0F, mAllF32);
    if constexpr (USE_SIGMOID) {
      Reg::Div<float, &kFastDiv>(zA0, oneAllReg, tA0, mAllF32);
      Reg::Div<float, &kFastDiv>(zA1, oneAllReg, tA1, mAllF32);
      Reg::Div<float, &kFastDiv>(zB0, oneAllReg, tB0, mAllF32);
      Reg::Div<float, &kFastDiv>(zB1, oneAllReg, tB1, mAllF32);
    } else {
      Reg::Div<float, &kFastDiv>(zA0, zA0, tA0, mAllF32);
      Reg::Div<float, &kFastDiv>(zA1, zA1, tA1, mAllF32);
      Reg::Div<float, &kFastDiv>(zB0, zB0, tB0, mAllF32);
      Reg::Div<float, &kFastDiv>(zB1, zB1, tB1, mAllF32);
    }

    Reg::Mul(xA0, xA0, zA0, mAllF32);
    Reg::Mul(xA1, xA1, zA1, mAllF32);
    Reg::Mul(xB0, xB0, zB0, mAllF32);
    Reg::Mul(xB1, xB1, zB1, mAllF32);

    // 4. Store gated FP32 and Abs(gated) for single-pass WholeReduceMax
    Reg::StoreAlign(xOutF32 + offA, xA0, mAllF32);
    Reg::StoreAlign(xOutF32 + offA + 64U, xA1, mAllF32);
    Reg::StoreAlign(xOutF32 + offB, xB0, mAllF32);
    Reg::StoreAlign(xOutF32 + offB + 64U, xB1, mAllF32);

    Reg::Abs(tA0, xA0, mAllF32);
    Reg::Abs(tA1, xA1, mAllF32);
    Reg::Abs(tB0, xB0, mAllF32);
    Reg::Abs(tB1, xB1, mAllF32);
    Reg::StoreAlign(absOutF32 + offA, tA0, mAllF32);
    Reg::StoreAlign(absOutF32 + offA + 64U, tA1, mAllF32);
    Reg::StoreAlign(absOutF32 + offB, tB0, mAllF32);
    Reg::StoreAlign(absOutF32 + offB + 64U, tB1, mAllF32);
  }
}

// Pure Vector SIMD OCP MXFP8 E8M0 scale + inverse scale computation on dav-c310:
__simd_vf__ inline void ComputeMxScalesVF(__ubuf__ uint8_t *sOut,
  __ubuf__ int32_t *invScI32, __ubuf__ int32_t *amaxI32, uint32_t count) {
  static constexpr Reg::CastTrait kI32ToI16 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::CastTrait kI16ToU8 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  Reg::MaskReg            mAll32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
  Reg::RegTensor<int32_t> a, e, inv, c254;
  Reg::RegTensor<int16_t> e16;
  Reg::RegTensor<uint8_t> e8;
  Reg::Duplicate(c254, static_cast<int32_t>(254), mAll32);
  for (uint32_t i = 0; i < count; i += 64U) {
    Reg::LoadAlign(a, amaxI32 + i);
    Reg::ShiftRights(e, a, static_cast<int16_t>(23), mAll32);
    Reg::Adds(e, e, static_cast<int32_t>(-8), mAll32);
    Reg::Maxs(e, e, static_cast<int32_t>(0), mAll32);
    Reg::Mins(e, e, static_cast<int32_t>(254), mAll32);
    Reg::Sub(inv, c254, e, mAll32);
    Reg::ShiftLefts(inv, inv, static_cast<int16_t>(23), mAll32);
    Reg::StoreAlign(invScI32 + i, inv, mAll32);
    Reg::Cast<int16_t, int32_t, kI32ToI16>(e16, e, mAll32);
    Reg::Cast<uint8_t, int16_t, kI16ToU8>(e8, e16, mAll32);
    Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(sOut + i, e8, mAll32);
  }
}

// Native Ascend 950 (dav-c310) saturating FP32 -> FP8_E4M3FN cast VF:
__simd_vf__ inline void CastF32ToFp8E4M3SatVF(
  __ubuf__ fp8_e4m3fn_t *dst, __ubuf__ float *src, uint32_t count) {
  static constexpr Reg::CastTrait kSat = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  Reg::MaskReg                 mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float>        f0, f1;
  Reg::RegTensor<fp8_e4m3fn_t> q0, q1;
  for (uint32_t i = 0; i < count; i += 128U) {
    Reg::LoadAlign(f0, src + i);
    Reg::LoadAlign(f1, src + i + 64U);
    Reg::Mins(f0, f0, 440.0F, mAllF32);
    Reg::Maxs(f0, f0, -440.0F, mAllF32);
    Reg::Mins(f1, f1, 440.0F, mAllF32);
    Reg::Maxs(f1, f1, -440.0F, mAllF32);
    Reg::Cast<fp8_e4m3fn_t, float, kSat>(q0, f0, mAllF32);
    Reg::Cast<fp8_e4m3fn_t, float, kSat>(q1, f1, mAllF32);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(
      dst + i, q0, mAllF32);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(
      dst + i + 64U, q1, mAllF32);
  }
}

class RmsNormGatedMxQuant950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y,
    GM_ADDR mxscale, const RmsNormGatedMxQuant950TilingData &t, TPipe *pipe) {
#if (__NPU_ARCH__ == 3510)
    SetCtrlSpr<60, 60>(0); // Enable hardware FP8 E4M3FN saturation mode
#endif
    totalRows_ = t.total_rows;
    tileH_     = t.tile_h;
    bdim_      = t.block_dim;
    eps_       = t.eps;
    gateType_  = t.gate_type;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
    zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(z));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t *>(y));
    sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mxscale));

    // UB Budget (tileH_ <= 48, tileN <= 6144): ~119 KB << 248 KB (zF32Buf_ eliminated!)
    const uint32_t tileN = tileH_ * HD;
    pipe->InitBuffer(inXQ_, 2, tileN * sizeof(bfloat16_t));
    pipe->InitBuffer(inZQ_, 2, tileN * sizeof(bfloat16_t));
    pipe->InitBuffer(inWQ_, 1, HD * sizeof(bfloat16_t));
    pipe->InitBuffer(outYQ_, 2, tileN * sizeof(fp8_e4m3fn_t));
    pipe->InitBuffer(outSQ_, 2, MAX_TG_ALIGN * sizeof(uint8_t));

    pipe->InitBuffer(xF32Buf_, tileN * sizeof(float));
    pipe->InitBuffer(absF32Buf_, tileN * sizeof(float));
    pipe->InitBuffer(wF32Buf_, HD * sizeof(float));
    pipe->InitBuffer(redBuf_, 2560U * sizeof(float));
  }

  __aicore__ inline void CopyInTile(uint32_t tile) {
    const uint32_t row0 = tile * tileH_;
    const uint32_t curH =
      (row0 + tileH_ <= totalRows_) ? tileH_ : (totalRows_ - row0);
    const uint32_t          curN = curH * HD;
    LocalTensor<bfloat16_t> xIn  = inXQ_.AllocTensor<bfloat16_t>();
    LocalTensor<bfloat16_t> zIn  = inZQ_.AllocTensor<bfloat16_t>();
    DataCopy(xIn, xGm_[static_cast<uint64_t>(row0) * HD], curN);
    DataCopy(zIn, zGm_[static_cast<uint64_t>(row0) * HD], curN);
    inXQ_.EnQue(xIn);
    inZQ_.EnQue(zIn);
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    LocalTensor<bfloat16_t> wIn = inWQ_.AllocTensor<bfloat16_t>();
    DataCopy(wIn, wGm_, HD);
    inWQ_.EnQue(wIn);
    wIn = inWQ_.DeQue<bfloat16_t>();
    LocalTensor<float> wF32 = wF32Buf_.Get<float>();
    Cast(wF32, wIn, RoundMode::CAST_NONE, HD);
    inWQ_.FreeTensor(wIn);
    PipeBarrier<PIPE_V>();

    LocalTensor<float> xF32   = xF32Buf_.Get<float>();
    LocalTensor<float> absF32 = absF32Buf_.Get<float>();
    LocalTensor<float> red    = redBuf_.Get<float>();
    LocalTensor<float> amax   = red[64];  // [256]
    LocalTensor<float> invSc  = red[320]; // [256]
    LocalTensor<float> brcb8  = red[576]; // [1536] = 192 * 8 floats

    BinaryRepeatParams mxScaleParams{1, 1, 0, 4, 4, 1};
    BrcbRepeatParams   brcbParams(1, 8);

    const uint32_t totalTiles = (totalRows_ + tileH_ - 1U) / tileH_;
    if (coreId < totalTiles) {
      CopyInTile(coreId);
    }

    for (uint32_t tile = coreId; tile < totalTiles; tile += bdim_) {
      if (tile + bdim_ < totalTiles) {
        CopyInTile(tile + bdim_);
      }
      const uint32_t row0 = tile * tileH_;
      const uint32_t curH =
        (row0 + tileH_ <= totalRows_) ? tileH_ : (totalRows_ - row0);
      const uint32_t curN = curH * HD;
      const uint32_t curG = curH * GRP_PER_H;

      LocalTensor<bfloat16_t> xIn = inXQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> zIn = inZQ_.DeQue<bfloat16_t>();

      // 1. Register-fused RMSNorm(x, w) * SiLU(z) + Abs(out)
      // Note: curH is always even (multiple of 2; for Qwen3.8 Nv=48, multiple of 8).
      const uint32_t evenH = (curH + 1U) & ~1U;
      if (gateType_ != 0U) {
        RmsNormGatedFusedVF<true>(
          reinterpret_cast<__ubuf__ float *>(xF32.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(absF32.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(xIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(zIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(wF32.GetPhyAddr()), evenH, eps_);
      } else {
        RmsNormGatedFusedVF<false>(
          reinterpret_cast<__ubuf__ float *>(xF32.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(absF32.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(xIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(zIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ float *>(wF32.GetPhyAddr()), evenH, eps_);
      }
      inXQ_.FreeTensor(xIn);
      inZQ_.FreeTensor(zIn);
      PipeBarrier<PIPE_V>();

      // 2. Per-32-element OCP MXFP8 E8M0 + E4M3FN dynamic quantization
      WholeReduceMax(amax, absF32, 32, static_cast<uint8_t>(curG), 1, 1, 4,
        ReduceOrder::ORDER_ONLY_VALUE);
      PipeBarrier<PIPE_V>();

      const uint32_t       gAlign = ((curG + 63U) / 64U) * 64U;
      LocalTensor<uint8_t> sOut   = outSQ_.AllocTensor<uint8_t>();
      ComputeMxScalesVF(
        reinterpret_cast<__ubuf__ uint8_t *>(sOut.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t *>(invSc.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t *>(amax.GetPhyAddr()), gAlign);
      outSQ_.EnQue(sOut);

      sOut = outSQ_.DeQue<uint8_t>();
      const uint64_t sOff = static_cast<uint64_t>(row0) * GRP_PER_H;
      if ((curG % 32U) == 0U) {
        DataCopy(sGm_[sOff], sOut, curG);
      } else {
        DataCopyExtParams extParams{1, curG, 0, 0, 0};
        DataCopyPad(sGm_[sOff], sOut, extParams);
      }
      outSQ_.FreeTensor(sOut);

      PipeBarrier<PIPE_V>();
      const uint8_t brcbReps = static_cast<uint8_t>((curG + 7U) / 8U);
      Brcb(brcb8, invSc, brcbReps, brcbParams);
      Mul(xF32, xF32, brcb8, 32, static_cast<uint8_t>(curG), mxScaleParams);
      PipeBarrier<PIPE_V>();

      LocalTensor<fp8_e4m3fn_t> yOut = outYQ_.AllocTensor<fp8_e4m3fn_t>();
      CastF32ToFp8E4M3SatVF(
        reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(yOut.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(xF32.GetPhyAddr()), curN);
      outYQ_.EnQue(yOut);

      yOut = outYQ_.DeQue<fp8_e4m3fn_t>();
      DataCopy(yGm_[static_cast<uint64_t>(row0) * HD], yOut, curN);
      outYQ_.FreeTensor(yOut);
    }
  }

private:
  uint32_t totalRows_, tileH_, bdim_, gateType_;
  float    eps_;

  GlobalTensor<bfloat16_t>   xGm_, zGm_, wGm_;
  GlobalTensor<fp8_e4m3fn_t> yGm_;
  GlobalTensor<uint8_t>      sGm_;

  TQue<QuePosition::VECIN, 2>  inXQ_, inZQ_;
  TQue<QuePosition::VECIN, 1>  inWQ_;
  TQue<QuePosition::VECOUT, 2> outYQ_, outSQ_;
  TBuf<TPosition::VECCALC>     xF32Buf_, absF32Buf_, wF32Buf_, redBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void rms_norm_gated_mx_quant950(GM_ADDR x,
  GM_ADDR z, GM_ADDR weight, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
  GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(RmsNormGatedMxQuant950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                        pipe;
  RmsNormGatedMxQuant950Kernel op;
  op.Init(x, z, weight, y, mxscale, td, &pipe);
  op.Process();
}
