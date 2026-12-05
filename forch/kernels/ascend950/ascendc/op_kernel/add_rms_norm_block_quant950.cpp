#include "kernel_operator.h"
#include "add_rms_norm_block_quant950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t MAX_H = 8192U; // 8192 * 2B = 16 KB BF16, 32 KB FP32

// Native Ascend 950 (dav-c310) SIMD Vector-Register Fused Row Kernel:
//   res_out = BF16(x + residual)
//   norm    = (x + residual) * rsqrt(mean((x + residual)^2) + eps) * weight
//   y_fp8, scale = DynamicBlockQuant128(norm)
__simd_vf__ inline void AddRmsNormBlockQuantRowVF(__ubuf__ bfloat16_t *xIn,
  __ubuf__ bfloat16_t *rIn, __ubuf__ float *wF32, __ubuf__ float *sumF32,
  __ubuf__ bfloat16_t *rOut, __ubuf__ fp8_e4m3fn_t *yOut, __ubuf__ float *sOut,
  uint32_t H, float invH, float eps, float dstMax, float invDstMax) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  static constexpr Reg::CastTrait kF322Fp8 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

  Reg::MaskReg mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  uint32_t     oneCnt  = 1U;
  Reg::MaskReg mOneF32 = Reg::UpdateMask<float>(oneCnt);

  Reg::RegTensor<float>      ssqAcc, vx, vr, vsum, oneReg, maxReg;
  Reg::RegTensor<bfloat16_t> bx, br, bsum;
  Reg::Duplicate(ssqAcc, 0.0F);
  Reg::Duplicate(oneReg, 1.0F, mOneF32);
  Reg::Duplicate(maxReg, dstMax, mOneF32);

  // Pass 1: sum = x + residual, store res_out BF16 + sumF32, accumulate ssqAcc
  for (uint32_t off = 0; off < H; off += 64U) {
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bx, xIn + off);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(br, rIn + off);
    Reg::Cast<float, bfloat16_t, kBf2F32>(vx, bx, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(vr, br, mAllF32);
    Reg::Add(vsum, vx, vr, mAllF32);
    Reg::StoreAlign(sumF32 + off, vsum, mAllF32);
    Reg::MulAddDst(ssqAcc, vsum, vsum, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(bsum, vsum, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(
      rOut + off, bsum, mAllF32);
  }

  // Compute rstd = 1 / sqrt(sum(ssqAcc) * invH + eps), broadcast to all 64 lanes
  Reg::RegTensor<float> rstdReg;
  Reg::ReduceSum(rstdReg, ssqAcc, mAllF32);
  Reg::Muls(rstdReg, rstdReg, invH, mOneF32);
  Reg::Adds(rstdReg, rstdReg, eps, mOneF32);
  static constexpr Reg::SqrtSpecificMode kFastSqrt = {
    Reg::MaskMergeMode::ZEROING, false, SqrtAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};
  Reg::Sqrt<float, &kFastSqrt>(rstdReg, rstdReg, mOneF32);
  Reg::Div<float, &kFastDiv>(rstdReg, oneReg, rstdReg, mOneF32);
  Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(rstdReg, rstdReg, mAllF32);

  // Pass 2: per-128-element block RMSNorm + Dynamic FP8 E4M3FN Quantization
  Reg::RegTensor<float>        v0, v1, w0, w1, a0, a1, amax, sc, invSc;
  Reg::RegTensor<fp8_e4m3fn_t> q0, q1;
  Reg::UnalignReg              uSc;
  __ubuf__ float              *sPtr = sOut;

  for (uint32_t off = 0; off < H; off += 128U) {
    Reg::LoadAlign(v0, sumF32 + off);
    Reg::LoadAlign(v1, sumF32 + off + 64U);
    Reg::LoadAlign(w0, wF32 + off);
    Reg::LoadAlign(w1, wF32 + off + 64U);

    Reg::Mul(v0, v0, rstdReg, mAllF32);
    Reg::Mul(v1, v1, rstdReg, mAllF32);
    Reg::Mul(v0, v0, w0, mAllF32);
    Reg::Mul(v1, v1, w1, mAllF32);

    Reg::Abs(a0, v0, mAllF32);
    Reg::Abs(a1, v1, mAllF32);
    Reg::Max(a0, a0, a1, mAllF32);
    Reg::ReduceMax(amax, a0, mAllF32);

    Reg::Muls(sc, amax, invDstMax, mOneF32);
    Reg::StoreUnAlign(sPtr, sc, uSc, 1U);

    Reg::Maxs(amax, amax, 1e-30F, mOneF32);
    Reg::Div<float, &kFastDiv>(invSc, maxReg, amax, mOneF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(invSc, invSc, mAllF32);

    Reg::Mul(v0, v0, invSc, mAllF32);
    Reg::Mul(v1, v1, invSc, mAllF32);
    Reg::Cast<fp8_e4m3fn_t, float, kF322Fp8>(q0, v0, mAllF32);
    Reg::Cast<fp8_e4m3fn_t, float, kF322Fp8>(q1, v1, mAllF32);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(
      yOut + off, q0, mAllF32);
    Reg::StoreAlign<fp8_e4m3fn_t, Reg::StoreDist::DIST_PACK4_B32>(
      yOut + off + 64U, q1, mAllF32);
  }
  Reg::StoreUnAlignPost(sPtr, uSc, 0U);
}

class AddRmsNormBlockQuant950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR residual, GM_ADDR weight,
    GM_ADDR y, GM_ADDR scale, GM_ADDR res_out,
    const AddRmsNormBlockQuant950TilingData &t, TPipe *pipe) {
    numRows_   = t.num_rows;
    H_         = t.hidden_size;
    nBlocks_   = H_ / 128U;
    bdim_      = t.block_dim;
    eps_       = t.eps;
    dstMax_    = t.dst_max;
    invDstMax_ = t.inv_dst_max;
    invH_      = t.inv_hidden;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
    rGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t *>(y));
    sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale));
    roGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(res_out));

    // Double-buffered row queues! For H=5120: 2*(10+10+10+5) + 20 + 20 + 10 = ~120 KB < 256 KB
    const uint32_t hAlign  = ((H_ + 63U) / 64U) * 64U;
    const uint32_t nbAlign = ((nBlocks_ + 7U) / 8U) * 8U;
    pipe->InitBuffer(inXQ_, 2, hAlign * sizeof(bfloat16_t));
    pipe->InitBuffer(inRQ_, 2, hAlign * sizeof(bfloat16_t));
    pipe->InitBuffer(inWQ_, 1, hAlign * sizeof(bfloat16_t));
    pipe->InitBuffer(outROQ_, 2, hAlign * sizeof(bfloat16_t));
    pipe->InitBuffer(outYQ_, 2, hAlign * sizeof(fp8_e4m3fn_t));
    pipe->InitBuffer(outSQ_, 2, nbAlign * sizeof(float));

    pipe->InitBuffer(wF32Buf_, hAlign * sizeof(float));
    pipe->InitBuffer(sumF32Buf_, hAlign * sizeof(float));
  }

  __aicore__ inline void CopyInRow(uint32_t row) {
    const uint64_t          off = static_cast<uint64_t>(row) * H_;
    LocalTensor<bfloat16_t> xIn = inXQ_.AllocTensor<bfloat16_t>();
    LocalTensor<bfloat16_t> rIn = inRQ_.AllocTensor<bfloat16_t>();
    DataCopy(xIn, xGm_[off], H_);
    DataCopy(rIn, rGm_[off], H_);
    inXQ_.EnQue(xIn);
    inRQ_.EnQue(rIn);
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_ || coreId >= numRows_) {
      return;
    }

    // Load & cast weight [H] once per AIV
    LocalTensor<bfloat16_t> wIn = inWQ_.AllocTensor<bfloat16_t>();
    DataCopy(wIn, wGm_, H_);
    inWQ_.EnQue(wIn);
    wIn = inWQ_.DeQue<bfloat16_t>();
    LocalTensor<float> wF32 = wF32Buf_.Get<float>();
    Cast(wF32, wIn, RoundMode::CAST_NONE, H_);
    inWQ_.FreeTensor(wIn);

    LocalTensor<float> sumF32 = sumF32Buf_.Get<float>();

    // Prefetch first row
    CopyInRow(coreId);

    for (uint32_t row = coreId; row < numRows_; row += bdim_) {
      if (row + bdim_ < numRows_) {
        CopyInRow(row + bdim_);
      }

      LocalTensor<bfloat16_t>   xIn  = inXQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t>   rIn  = inRQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t>   rOut = outROQ_.AllocTensor<bfloat16_t>();
      LocalTensor<fp8_e4m3fn_t> yOut = outYQ_.AllocTensor<fp8_e4m3fn_t>();
      LocalTensor<float>        sOut = outSQ_.AllocTensor<float>();

      AddRmsNormBlockQuantRowVF(
        reinterpret_cast<__ubuf__ bfloat16_t *>(xIn.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(rIn.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(wF32.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(sumF32.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(rOut.GetPhyAddr()),
        reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(yOut.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float *>(sOut.GetPhyAddr()),
        H_, invH_, eps_, dstMax_, invDstMax_);

      inXQ_.FreeTensor(xIn);
      inRQ_.FreeTensor(rIn);
      outROQ_.EnQue(rOut);
      outYQ_.EnQue(yOut);
      outSQ_.EnQue(sOut);

      rOut = outROQ_.DeQue<bfloat16_t>();
      yOut = outYQ_.DeQue<fp8_e4m3fn_t>();
      sOut = outSQ_.DeQue<float>();

      const uint64_t off  = static_cast<uint64_t>(row) * H_;
      const uint64_t sOff = static_cast<uint64_t>(row) * nBlocks_;
      DataCopy(roGm_[off], rOut, H_);
      DataCopy(yGm_[off], yOut, H_);
      if ((nBlocks_ & 7U) == 0U) {
        DataCopy(sGm_[sOff], sOut, nBlocks_);
      } else {
        DataCopyExtParams extParams{
          1, static_cast<uint32_t>(nBlocks_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(sGm_[sOff], sOut, extParams);
      }

      outROQ_.FreeTensor(rOut);
      outYQ_.FreeTensor(yOut);
      outSQ_.FreeTensor(sOut);
    }
  }

private:
  uint32_t numRows_, H_, nBlocks_, bdim_;
  float    eps_, dstMax_, invDstMax_, invH_;

  GlobalTensor<bfloat16_t>   xGm_, rGm_, wGm_, roGm_;
  GlobalTensor<fp8_e4m3fn_t> yGm_;
  GlobalTensor<float>        sGm_;

  TQue<QuePosition::VECIN, 2>  inXQ_, inRQ_;
  TQue<QuePosition::VECIN, 1>  inWQ_;
  TQue<QuePosition::VECOUT, 2> outROQ_, outYQ_, outSQ_;
  TBuf<TPosition::VECCALC>     wF32Buf_, sumF32Buf_;
};

} // namespace

extern "C" __global__ __aicore__ void add_rms_norm_block_quant950(GM_ADDR x,
  GM_ADDR residual, GM_ADDR weight, GM_ADDR y, GM_ADDR scale, GM_ADDR res_out,
  GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(AddRmsNormBlockQuant950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                          pipe;
  AddRmsNormBlockQuant950Kernel  op;
  op.Init(x, residual, weight, y, scale, res_out, td, &pipe);
  op.Process();
}
