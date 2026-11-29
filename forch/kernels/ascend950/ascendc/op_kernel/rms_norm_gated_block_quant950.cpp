#include "kernel_operator.h"
#include "rms_norm_gated_block_quant950_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t HD     = 128;
constexpr int32_t TILE_H = 16; // 16 heads/tile -> 16*4B = 64B scales (32B aligned!)
constexpr int32_t TILE_N = TILE_H * HD; // 2048 elems

class RmsNormGatedBlockQuant950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y,
    GM_ADDR scale, const RmsNormGatedBlockQuant950TilingData &t, TPipe *pipe) {
    totalRows_ = t.total_rows;
    bdim_      = t.block_dim;
    eps_       = t.eps;
    dstMax_    = t.dst_max;
    invDstMax_ = t.inv_dst_max;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
    zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(z));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t *>(y));
    sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale));

    pipe->InitBuffer(inXQ_, 2, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(inZQ_, 2, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(inWQ_, 1, HD * sizeof(bfloat16_t));
    pipe->InitBuffer(outYQ_, 2, TILE_N * sizeof(fp8_e4m3fn_t));
    pipe->InitBuffer(outSQ_, 2, TILE_H * sizeof(float));

    pipe->InitBuffer(xF32Buf_, TILE_N * sizeof(float));
    pipe->InitBuffer(zF32Buf_, TILE_N * sizeof(float));
    pipe->InitBuffer(tmpBuf_, TILE_N * sizeof(float));
    pipe->InitBuffer(wF32Buf_, HD * sizeof(float));
    pipe->InitBuffer(redBuf_, 512 * sizeof(float));
  }

  __aicore__ inline void CopyInTile(uint32_t tile) {
    const uint32_t row0 = tile * TILE_H;
    const uint32_t curH =
      (row0 + TILE_H <= totalRows_) ? TILE_H : (totalRows_ - row0);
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

    LocalTensor<float> xF32   = xF32Buf_.Get<float>();
    LocalTensor<float> zF32   = zF32Buf_.Get<float>();
    LocalTensor<float> tmp    = tmpBuf_.Get<float>();
    LocalTensor<float> red    = redBuf_.Get<float>();
    LocalTensor<float> rstd   = red[0];   // [16]
    LocalTensor<float> amax   = red[64];  // [16]
    LocalTensor<float> invSc  = red[128]; // [16]
    LocalTensor<float> brcb8  = red[192]; // [128] = 16 * 8 floats for Brcb
    LocalTensor<float> maxVec = red[320]; // [16] constant dstMax_

    Duplicate(maxVec, dstMax_, TILE_H);

    BinaryRepeatParams rowMulW{1, 1, 1, 16, 16, 0};
    BinaryRepeatParams foldParams{1, 1, 1, 16, 16, 16};
    BinaryRepeatParams rowScaleParams{1, 1, 0, 16, 16, 1};
    BrcbRepeatParams   brcbParams(1, 8);

    const uint32_t totalTiles = (totalRows_ + TILE_H - 1U) / TILE_H;
    if (coreId < totalTiles) {
      CopyInTile(coreId);
    }

    // 100%-vectorized double-buffered loop: ZERO SyncVS, ZERO scalar loops!
    for (uint32_t tile = coreId; tile < totalTiles; tile += bdim_) {
      if (tile + bdim_ < totalTiles) {
        CopyInTile(tile + bdim_);
      }
      const uint32_t row0 = tile * TILE_H;
      const uint32_t curH =
        (row0 + TILE_H <= totalRows_) ? TILE_H : (totalRows_ - row0);
      const uint32_t curN = curH * HD;

      LocalTensor<bfloat16_t> xIn = inXQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> zIn = inZQ_.DeQue<bfloat16_t>();
      Cast(xF32, xIn, RoundMode::CAST_NONE, curN);
      Cast(zF32, zIn, RoundMode::CAST_NONE, curN);
      inXQ_.FreeTensor(xIn);
      inZQ_.FreeTensor(zIn);

      // 1. RMSNorm(x, w, eps) — 100% vectorized via Brcb!
      Mul(tmp, xF32, xF32, curN);
      Add(tmp[0], tmp[0], tmp[64], 64, static_cast<uint8_t>(curH), foldParams);
      WholeReduceSum(rstd, tmp, 64, static_cast<uint8_t>(curH), 1, 1, 16);
      Muls(rstd, rstd, 1.0F / static_cast<float>(HD), TILE_H);
      Adds(rstd, rstd, eps_, TILE_H);
      Rsqrt(rstd, rstd, TILE_H);
      Brcb(brcb8, rstd, 2, brcbParams);
      Mul(xF32[0], xF32[0], brcb8, 64, static_cast<uint8_t>(curH), rowScaleParams);
      Mul(xF32[64], xF32[64], brcb8, 64, static_cast<uint8_t>(curH), rowScaleParams);
      Mul(xF32[0], xF32[0], wF32[0], 64, static_cast<uint8_t>(curH), rowMulW);
      Mul(xF32[64], xF32[64], wF32[64], 64, static_cast<uint8_t>(curH), rowMulW);

      // 2. SiLU(z) * norm(x) — clamp -z <= 80 to prevent Exp(+inf) -> Div NaN
      Muls(tmp, zF32, -1.0F, curN);
      Mins(tmp, tmp, 80.0F, curN);
      Exp(tmp, tmp, curN);
      Adds(tmp, tmp, 1.0F, curN);
      Div(zF32, zF32, tmp, curN);
      Mul(xF32, xF32, zF32, curN);

      // 3. Per-128-element dynamic FP8 E4M3FN quant — 100% vectorized via Brcb!
      Abs(tmp, xF32, curN);
      Max(tmp[0], tmp[0], tmp[64], 64, static_cast<uint8_t>(curH), foldParams);
      WholeReduceMax(amax, tmp, 64, static_cast<uint8_t>(curH), 1, 1, 16,
        ReduceOrder::ORDER_ONLY_VALUE);

      LocalTensor<float> sOut = outSQ_.AllocTensor<float>();
      Muls(sOut, amax, invDstMax_, TILE_H);
      outSQ_.EnQue(sOut);

      // Guard zero rows with tiny eps (1e-30f) so Div never produces NaN/Inf
      Maxs(amax, amax, 1e-30F, TILE_H);
      Div(invSc, maxVec, amax, TILE_H);
      Brcb(brcb8, invSc, 2, brcbParams);
      Mul(xF32[0], xF32[0], brcb8, 64, static_cast<uint8_t>(curH), rowScaleParams);
      Mul(xF32[64], xF32[64], brcb8, 64, static_cast<uint8_t>(curH), rowScaleParams);

      LocalTensor<fp8_e4m3fn_t> yOut = outYQ_.AllocTensor<fp8_e4m3fn_t>();
      Cast(yOut, xF32, RoundMode::CAST_RINT, curN);
      outYQ_.EnQue(yOut);

      yOut = outYQ_.DeQue<fp8_e4m3fn_t>();
      sOut = outSQ_.DeQue<float>();
      DataCopy(yGm_[static_cast<uint64_t>(row0) * HD], yOut, curN);
      if (curH == TILE_H || (curH % 8U) == 0U) {
        DataCopy(sGm_[row0], sOut, curH);
      } else {
        DataCopyExtParams extParams{
          1, static_cast<uint32_t>(curH * sizeof(float)), 0, 0, 0};
        DataCopyPad(sGm_[row0], sOut, extParams);
      }
      outYQ_.FreeTensor(yOut);
      outSQ_.FreeTensor(sOut);
    }
  }

private:
  uint32_t totalRows_, bdim_;
  float    eps_, dstMax_, invDstMax_;

  GlobalTensor<bfloat16_t>   xGm_, zGm_, wGm_;
  GlobalTensor<fp8_e4m3fn_t> yGm_;
  GlobalTensor<float>        sGm_;

  TQue<QuePosition::VECIN, 2>  inXQ_, inZQ_;
  TQue<QuePosition::VECIN, 1>  inWQ_;
  TQue<QuePosition::VECOUT, 2> outYQ_, outSQ_;
  TBuf<TPosition::VECCALC>     xF32Buf_, zF32Buf_, tmpBuf_, wF32Buf_, redBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void rms_norm_gated_block_quant950(GM_ADDR x,
  GM_ADDR z, GM_ADDR weight, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace,
  GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(RmsNormGatedBlockQuant950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                           pipe;
  RmsNormGatedBlockQuant950Kernel op;
  op.Init(x, z, weight, y, scale, td, &pipe);
  op.Process();
}
