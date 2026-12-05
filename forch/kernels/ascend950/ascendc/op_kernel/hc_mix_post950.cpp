#include "kernel_operator.h"
#include "hc_mix_post950_tiling.h"

using namespace AscendC;

namespace {

// Register-fused Hyper-Connection mix post-op:
//   out[d] = BF16(inv_hc * sum_{c=0..hc-1} sigmoid(w_logits[c, d]) * h_norm[c, d])
__simd_vf__ inline void HcMixPostTileVF(__ubuf__ bfloat16_t *outBf,
  __ubuf__ bfloat16_t *wInBf, __ubuf__ bfloat16_t *hInBf, uint32_t hc,
  uint32_t tileD, float invHc) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  static constexpr Reg::ExpSpecificMode kFastExp = {
    Reg::MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};

  Reg::MaskReg mAllF32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float> oneAll;
  Reg::Duplicate(oneAll, 1.0F, mAllF32);

  Reg::RegTensor<bfloat16_t> wb0, wb1, hb0, hb1, ob0, ob1;
  Reg::RegTensor<float>      w0, w1, h0, h1, t0, t1, acc0, acc1;

  for (uint32_t d = 0U; d < tileD; d += 128U) {
    Reg::Duplicate(acc0, 0.0F, mAllF32);
    Reg::Duplicate(acc1, 0.0F, mAllF32);

    for (uint32_t c = 0U; c < hc; ++c) {
      const uint32_t off = c * tileD + d;
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(wb0, wInBf + off);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(wb1, wInBf + off + 64U);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(hb0, hInBf + off);
      Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(hb1, hInBf + off + 64U);

      Reg::Cast<float, bfloat16_t, kBf2F32>(w0, wb0, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(w1, wb1, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(h0, hb0, mAllF32);
      Reg::Cast<float, bfloat16_t, kBf2F32>(h1, hb1, mAllF32);

      // sigmoid(w) = 1 / (1 + exp(min(-w, 80.0)))
      Reg::Neg(t0, w0, mAllF32);
      Reg::Neg(t1, w1, mAllF32);
      Reg::Mins(t0, t0, 80.0F, mAllF32);
      Reg::Mins(t1, t1, 80.0F, mAllF32);
      Reg::Exp<float, &kFastExp>(t0, t0, mAllF32);
      Reg::Exp<float, &kFastExp>(t1, t1, mAllF32);
      Reg::Adds(t0, t0, 1.0F, mAllF32);
      Reg::Adds(t1, t1, 1.0F, mAllF32);
      Reg::Div<float, &kFastDiv>(t0, oneAll, t0, mAllF32);
      Reg::Div<float, &kFastDiv>(t1, oneAll, t1, mAllF32);

      Reg::MulAddDst(acc0, t0, h0, mAllF32);
      Reg::MulAddDst(acc1, t1, h1, mAllF32);
    }

    Reg::Muls(acc0, acc0, invHc, mAllF32);
    Reg::Muls(acc1, acc1, invHc, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(ob0, acc0, mAllF32);
    Reg::Cast<bfloat16_t, float, kF322Bf>(ob1, acc1, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(outBf + d, ob0, mAllF32);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(outBf + d + 64U, ob1, mAllF32);
  }
}

class HcMixPost950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR w_logits, GM_ADDR h_norm, GM_ADDR out,
    const HcMixPost950TilingData &t, TPipe *pipe) {
    T_         = t.num_tokens;
    hc_        = t.hc_count;
    H_         = t.hidden_size;
    tileD_     = t.tile_d;
    tilesPerT_ = t.tiles_per_t;
    bdim_      = t.block_dim;
    invHc_     = t.inv_hc;
    hcH_       = hc_ * H_;

    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w_logits));
    hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(h_norm));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));

    pipe->InitBuffer(inWQ_, 2, hc_ * tileD_ * sizeof(bfloat16_t));
    pipe->InitBuffer(inHQ_, 2, hc_ * tileD_ * sizeof(bfloat16_t));
    pipe->InitBuffer(outQ_, 2, tileD_ * sizeof(bfloat16_t));
  }

  __aicore__ inline void CopyInTile(uint32_t tileId) {
    const uint32_t tok  = tileId / tilesPerT_;
    const uint32_t dOff = (tileId % tilesPerT_) * tileD_;
    const uint64_t base = static_cast<uint64_t>(tok) * hcH_ + dOff;

    LocalTensor<bfloat16_t> wIn = inWQ_.AllocTensor<bfloat16_t>();
    LocalTensor<bfloat16_t> hIn = inHQ_.AllocTensor<bfloat16_t>();
    for (uint32_t c = 0U; c < hc_; ++c) {
      const uint64_t gmOff = base + static_cast<uint64_t>(c) * H_;
      DataCopy(wIn[c * tileD_], wGm_[gmOff], tileD_);
      DataCopy(hIn[c * tileD_], hGm_[gmOff], tileD_);
    }
    inWQ_.EnQue(wIn);
    inHQ_.EnQue(hIn);
  }

  __aicore__ inline void Process() {
    const uint32_t coreId     = GetBlockIdx();
    const uint32_t totalTiles = T_ * tilesPerT_;
    if (coreId >= bdim_) {
      return;
    }

    if (coreId < totalTiles) {
      CopyInTile(coreId);
    }
    for (uint32_t tileId = coreId; tileId < totalTiles; tileId += bdim_) {
      if (tileId + bdim_ < totalTiles) {
        CopyInTile(tileId + bdim_);
      }
      LocalTensor<bfloat16_t> wIn  = inWQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> hIn  = inHQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> yOut = outQ_.AllocTensor<bfloat16_t>();

      HcMixPostTileVF(
        reinterpret_cast<__ubuf__ bfloat16_t *>(yOut.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(wIn.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t *>(hIn.GetPhyAddr()),
        hc_, tileD_, invHc_);

      inWQ_.FreeTensor(wIn);
      inHQ_.FreeTensor(hIn);
      outQ_.EnQue(yOut);

      yOut = outQ_.DeQue<bfloat16_t>();
      const uint32_t tok  = tileId / tilesPerT_;
      const uint32_t dOff = (tileId % tilesPerT_) * tileD_;
      DataCopy(outGm_[static_cast<uint64_t>(tok) * H_ + dOff], yOut, tileD_);
      outQ_.FreeTensor(yOut);
    }
  }

private:
  uint32_t T_, hc_, H_, tileD_, tilesPerT_, bdim_, hcH_;
  float    invHc_;

  GlobalTensor<bfloat16_t> wGm_, hGm_, outGm_;
  TQue<QuePosition::VECIN, 2>  inWQ_, inHQ_;
  TQue<QuePosition::VECOUT, 2> outQ_;
};

} // namespace

extern "C" __global__ __aicore__ void hc_mix_post950(
  GM_ADDR w_logits, GM_ADDR h_norm, GM_ADDR out,
  GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(HcMixPost950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe              pipe;
  HcMixPost950Kernel op;
  op.Init(w_logits, h_norm, out, td, &pipe);
  op.Process();
}
