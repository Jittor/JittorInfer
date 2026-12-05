#include "kernel_operator.h"
#include "hc_combine_norm950_tiling.h"

using namespace AscendC;

namespace {

__aicore__ inline float bf16_bits_to_f32(uint16_t raw) {
  uint32_t bits = static_cast<uint32_t>(raw) << 16U;
  return *reinterpret_cast<float *>(&bits);
}

// Register-fused Hyper-Connection combine + next GroupedGemmaRMSNorm:
//   g = 2.0 * sigmoid(inj_logit)   (inj_logit already pre-divided by hc)
//   new_res[j] = BF16(res[j] + g * block_out[j])
//   if (EMIT_NORM):
//     next_h_norm[j] = BF16(float(new_res[j]) * rsqrt(mean(new_res^2) + eps) * next_w_plus1[j])
template <bool EMIT_NORM>
__simd_vf__ inline void HcCombineNormBranchVF(__ubuf__ bfloat16_t *resOutBf,
  __ubuf__ bfloat16_t *normOutBf, __ubuf__ bfloat16_t *resInBf,
  __ubuf__ bfloat16_t *blkInBf, __ubuf__ bfloat16_t *wInBf, uint32_t H,
  float injLogit, float invH, float eps) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  static constexpr Reg::ExpSpecificMode kFastExp = {
    Reg::MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::SqrtSpecificMode kFastSqrt = {
    Reg::MaskMergeMode::ZEROING, false, SqrtAlgo::PRECISION_1ULP_FTZ_TRUE};

  Reg::MaskReg mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  uint32_t     oneCnt  = 1U;
  Reg::MaskReg mOneF32 = Reg::UpdateMask<float>(oneCnt);

  // Compute g = 2.0 / (1.0 + exp(min(-injLogit, 80.0))) in lane 0, then broadcast
  Reg::RegTensor<float> gReg, twoReg, oneReg;
  Reg::Duplicate(gReg, -injLogit, mOneF32);
  Reg::Mins(gReg, gReg, 80.0F, mOneF32);
  Reg::Exp<float, &kFastExp>(gReg, gReg, mOneF32);
  Reg::Adds(gReg, gReg, 1.0F, mOneF32);
  Reg::Duplicate(twoReg, 2.0F, mOneF32);
  Reg::Div<float, &kFastDiv>(gReg, twoReg, gReg, mOneF32);
  Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(gReg, gReg, mAllF32);

  Reg::RegTensor<bfloat16_t> rb0, rb1, bb0, bb1, ob0, ob1;
  Reg::RegTensor<float>      r0, r1, b0, b1, ssq0, ssq1;

  if constexpr (EMIT_NORM) {
    Reg::Duplicate(ssq0, 0.0F, mAllF32);
    Reg::Duplicate(ssq1, 0.0F, mAllF32);
  }

  // Pass 1: combine & store BF16 new_residual (+ accumulate ssq of BF16-rounded new_residual)
  for (uint32_t j = 0U; j < H; j += 128U) {
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rb0, resInBf + j);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rb1, resInBf + j + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bb0, blkInBf + j);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bb1, blkInBf + j + 64U);

    Reg::Cast<float, bfloat16_t, kBf2F32>(r0, rb0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(r1, rb1, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(b0, bb0, mAllF32);
    Reg::Cast<float, bfloat16_t, kBf2F32>(b1, bb1, mAllF32);

    Reg::MulAddDst(r0, b0, gReg, mAllF32);
    Reg::MulAddDst(r1, b1, gReg, mAllF32);

    Reg::Cast<bfloat16_t, float, kF322Bf>(ob0, r0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(ob1, r1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(resOutBf + j, ob0, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(resOutBf + j + 64U, ob1, mAllF32);

    if constexpr (EMIT_NORM) {
      // Retain BF16 rounding before RMSNorm (matches sglang combine_and_normalize)
      Reg::Cast<float, bfloat16_t, kBf2F32>(r0, ob0, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(r1, ob1, mAllF32);
      Reg::MulAddDst(ssq0, r0, r0, mAllF32);
      Reg::MulAddDst(ssq1, r1, r1, mAllF32);
    }
  }

  if constexpr (EMIT_NORM) {
    Reg::Add(ssq0, ssq0, ssq1, mAllF32);
    Reg::ReduceSum(ssq0, ssq0, mAllF32);
    Reg::Muls(ssq0, ssq0, invH, mOneF32);
    Reg::Adds(ssq0, ssq0, eps, mOneF32);
    Reg::Sqrt<float, &kFastSqrt>(ssq0, ssq0, mOneF32);
    Reg::Duplicate(oneReg, 1.0F, mOneF32);
    Reg::Div<float, &kFastDiv>(ssq0, oneReg, ssq0, mOneF32);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(ssq0, ssq0, mAllF32);

    // Pass 2: normalize new_res from UB and multiply by pre-folded (1 + next_norm_w)
    for (uint32_t j = 0U; j < H; j += 128U) {
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rb0, resOutBf + j);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(rb1, resOutBf + j + 64U);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bb0, wInBf + j);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bb1, wInBf + j + 64U);

      Reg::Cast<float, bfloat16_t, kBf2F32>(r0, rb0, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(r1, rb1, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(b0, bb0, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(b1, bb1, mAllF32);

      Reg::Mul(r0, r0, ssq0, mAllF32);
      Reg::Mul(r1, r1, ssq0, mAllF32);
      Reg::Mul(r0, r0, b0, mAllF32);
      Reg::Mul(r1, r1, b1, mAllF32);

      Reg::Cast<bfloat16_t, float, kF322Bf>(ob0, r0, mAllF32);
      Reg::Cast<bfloat16_t, float, kF322Bf>(ob1, r1, mAllF32);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(normOutBf + j, ob0, mAllF32);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(normOutBf + j + 64U, ob1, mAllF32);
    }
  }
}

class HcCombineNorm950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR block_out, GM_ADDR residual,
    GM_ADDR inject_logits, GM_ADDR next_norm_w, GM_ADDR new_residual,
    GM_ADDR next_h_norm, const HcCombineNorm950TilingData &t, TPipe *pipe) {
    T_        = t.num_tokens;
    hc_       = t.hc_count;
    H_        = t.hidden_size;
    bdim_     = t.block_dim;
    emitNorm_ = t.emit_norm;
    eps_      = t.eps;
    invH_     = t.inv_hidden;
    hcH_      = hc_ * H_;

    blkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(block_out));
    resGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual));
    injGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(inject_logits));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(next_norm_w));
    outResGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(new_residual));
    outNormGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(next_h_norm));

    const uint32_t rowBytes = H_ * sizeof(bfloat16_t);
    pipe->InitBuffer(inResQ_, 2, rowBytes);
    pipe->InitBuffer(inBlkQ_, 2, rowBytes);
    pipe->InitBuffer(inWQ_, 2, rowBytes);
    pipe->InitBuffer(outResQ_, 2, rowBytes);
    pipe->InitBuffer(outNormQ_, 2, rowBytes);
  }

  __aicore__ inline void CopyInRow(uint32_t rowId) {
    const uint32_t tok = rowId / hc_;
    const uint32_t c   = rowId % hc_;
    const uint64_t rOff = static_cast<uint64_t>(tok) * hcH_ + static_cast<uint64_t>(c) * H_;
    const uint64_t bOff = static_cast<uint64_t>(tok) * H_;

    LocalTensor<bfloat16_t> rIn = inResQ_.AllocTensor<bfloat16_t>();
    LocalTensor<bfloat16_t> bIn = inBlkQ_.AllocTensor<bfloat16_t>();
    DataCopy(rIn, resGm_[rOff], H_);
    DataCopy(bIn, blkGm_[bOff], H_);
    inResQ_.EnQue(rIn);
    inBlkQ_.EnQue(bIn);
    if (emitNorm_ != 0U) {
      LocalTensor<bfloat16_t> wIn = inWQ_.AllocTensor<bfloat16_t>();
      DataCopy(wIn, wGm_[static_cast<uint64_t>(c) * H_], H_);
      inWQ_.EnQue(wIn);
    }
  }

  __aicore__ inline void Process() {
    const uint32_t coreId    = GetBlockIdx();
    const uint32_t totalRows = T_ * hc_;
    if (coreId >= bdim_) {
      return;
    }

    if (coreId < totalRows) {
      CopyInRow(coreId);
    }
    for (uint32_t rowId = coreId; rowId < totalRows; rowId += bdim_) {
      if (rowId + bdim_ < totalRows) {
        CopyInRow(rowId + bdim_);
      }
      const uint32_t tok  = rowId / hc_;
      const uint32_t c    = rowId % hc_;
      const float    inj  = bf16_bits_to_f32(injGm_.GetValue(rowId));
      const uint64_t rOff = static_cast<uint64_t>(tok) * hcH_ + static_cast<uint64_t>(c) * H_;

      LocalTensor<bfloat16_t> rIn    = inResQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> bIn    = inBlkQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> resOut = outResQ_.AllocTensor<bfloat16_t>();

      if (emitNorm_ != 0U) {
        LocalTensor<bfloat16_t> wIn     = inWQ_.DeQue<bfloat16_t>();
        LocalTensor<bfloat16_t> normOut = outNormQ_.AllocTensor<bfloat16_t>();
        HcCombineNormBranchVF<true>(
          reinterpret_cast<__ubuf__ bfloat16_t *>(resOut.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(normOut.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(rIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(bIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(wIn.GetPhyAddr()),
          H_, inj, invH_, eps_);
        inWQ_.FreeTensor(wIn);
        inResQ_.FreeTensor(rIn);
        inBlkQ_.FreeTensor(bIn);
        outResQ_.EnQue(resOut);
        outNormQ_.EnQue(normOut);

        resOut  = outResQ_.DeQue<bfloat16_t>();
        normOut = outNormQ_.DeQue<bfloat16_t>();
        DataCopy(outResGm_[rOff], resOut, H_);
        DataCopy(outNormGm_[rOff], normOut, H_);
        outResQ_.FreeTensor(resOut);
        outNormQ_.FreeTensor(normOut);
      } else {
        HcCombineNormBranchVF<false>(
          reinterpret_cast<__ubuf__ bfloat16_t *>(resOut.GetPhyAddr()),
          nullptr,
          reinterpret_cast<__ubuf__ bfloat16_t *>(rIn.GetPhyAddr()),
          reinterpret_cast<__ubuf__ bfloat16_t *>(bIn.GetPhyAddr()),
          nullptr, H_, inj, invH_, eps_);
        inResQ_.FreeTensor(rIn);
        inBlkQ_.FreeTensor(bIn);
        outResQ_.EnQue(resOut);

        resOut = outResQ_.DeQue<bfloat16_t>();
        DataCopy(outResGm_[rOff], resOut, H_);
        outResQ_.FreeTensor(resOut);
      }
    }
  }

private:
  uint32_t T_, hc_, H_, bdim_, emitNorm_, hcH_;
  float    eps_, invH_;

  GlobalTensor<bfloat16_t> blkGm_, resGm_, wGm_, outResGm_, outNormGm_;
  GlobalTensor<uint16_t>   injGm_;

  TQue<QuePosition::VECIN, 2>  inResQ_, inBlkQ_, inWQ_;
  TQue<QuePosition::VECOUT, 2> outResQ_, outNormQ_;
};

} // namespace

extern "C" __global__ __aicore__ void hc_combine_norm950(
  GM_ADDR block_out, GM_ADDR residual, GM_ADDR inject_logits,
  GM_ADDR next_norm_w, GM_ADDR new_residual, GM_ADDR next_h_norm,
  GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(HcCombineNorm950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                  pipe;
  HcCombineNorm950Kernel op;
  op.Init(block_out, residual, inject_logits, next_norm_w, new_residual,
    next_h_norm, td, &pipe);
  op.Process();
}
