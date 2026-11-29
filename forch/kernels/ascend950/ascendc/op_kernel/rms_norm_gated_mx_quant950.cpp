#include "kernel_operator.h"
#include "rms_norm_gated_mx_quant950_tiling.h"

using namespace AscendC;

namespace {

constexpr int32_t HD      = 128;
constexpr int32_t GRP     = 32;
constexpr int32_t GRP_PER_H = HD / GRP; // 4 MXFP8 groups per 128-elem head
constexpr int32_t TILE_H  = 16;         // 16 heads/tile -> 64B E8M0 scales (32B aligned!)
constexpr int32_t TILE_N  = TILE_H * HD; // 2048 elems
constexpr int32_t TILE_G  = TILE_H * GRP_PER_H; // 64 groups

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

__aicore__ inline void SyncSMTE3() {
  event_t ev =
    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
  SetFlag<HardEvent::S_MTE3>(ev);
  WaitFlag<HardEvent::S_MTE3>(ev);
}

__aicore__ inline void SyncMTE3S() {
  event_t ev =
    static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
  SetFlag<HardEvent::MTE3_S>(ev);
  WaitFlag<HardEvent::MTE3_S>(ev);
}

// Native Ascend 950 (dav-c310) saturating FP32 -> FP8_E4M3FN cast VF:
// Uses hardware Reg::SatMode::SAT so values in (448, 512) saturate cleanly to
// +/-448 (0x7E / 0xFE) instead of overflowing to E4M3FN NaN (0x7F).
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
    SetCtrlSpr<60, 60>(0); // Enable hardware FP8 E4M3FN saturation mode (clamp to +/-448 instead of 0x7F NaN)
#endif
    totalRows_ = t.total_rows;
    bdim_      = t.block_dim;
    eps_       = t.eps;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
    zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(z));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ fp8_e4m3fn_t *>(y));
    sGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(mxscale));

    pipe->InitBuffer(inXQ_, 2, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(inZQ_, 2, TILE_N * sizeof(bfloat16_t));
    pipe->InitBuffer(inWQ_, 1, HD * sizeof(bfloat16_t));
    pipe->InitBuffer(outYQ_, 2, TILE_N * sizeof(fp8_e4m3fn_t));
    pipe->InitBuffer(sBuf_, TILE_G * sizeof(uint8_t));

    pipe->InitBuffer(xF32Buf_, TILE_N * sizeof(float));
    pipe->InitBuffer(zF32Buf_, TILE_N * sizeof(float));
    pipe->InitBuffer(tmpBuf_, TILE_N * sizeof(float));
    pipe->InitBuffer(wF32Buf_, HD * sizeof(float));
    pipe->InitBuffer(redBuf_, 1024 * sizeof(float));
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

    LocalTensor<float> xF32  = xF32Buf_.Get<float>();
    LocalTensor<float> zF32  = zF32Buf_.Get<float>();
    LocalTensor<float> tmp   = tmpBuf_.Get<float>();
    LocalTensor<float> red   = redBuf_.Get<float>();
    LocalTensor<float> rstd  = red[0];   // [64]
    LocalTensor<float> amax  = red[64];  // [64]
    LocalTensor<float> invSc = red[128]; // [64]
    LocalTensor<float> brcb8 = red[256]; // [512] = 64 * 8 floats for Brcb

    BinaryRepeatParams rowMulW{1, 1, 1, 16, 16, 0};
    BinaryRepeatParams foldParams{1, 1, 1, 16, 16, 16};
    BinaryRepeatParams rowScaleParams{1, 1, 0, 16, 16, 1};
    BinaryRepeatParams mxScaleParams{1, 1, 0, 4, 4, 1};
    BrcbRepeatParams   brcbParams(1, 8);

    const uint32_t totalTiles = (totalRows_ + TILE_H - 1U) / TILE_H;
    if (coreId < totalTiles) {
      CopyInTile(coreId);
    }

    for (uint32_t tile = coreId; tile < totalTiles; tile += bdim_) {
      if (tile + bdim_ < totalTiles) {
        CopyInTile(tile + bdim_);
      }
      const uint32_t row0 = tile * TILE_H;
      const uint32_t curH =
        (row0 + TILE_H <= totalRows_) ? TILE_H : (totalRows_ - row0);
      const uint32_t curN = curH * HD;
      const uint32_t curG = curH * GRP_PER_H;

      LocalTensor<bfloat16_t> xIn = inXQ_.DeQue<bfloat16_t>();
      LocalTensor<bfloat16_t> zIn = inZQ_.DeQue<bfloat16_t>();
      Cast(xF32, xIn, RoundMode::CAST_NONE, curN);
      Cast(zF32, zIn, RoundMode::CAST_NONE, curN);
      inXQ_.FreeTensor(xIn);
      inZQ_.FreeTensor(zIn);

      // 1. RMSNorm(x, w, eps)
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

      // 2. SiLU(z) * norm(x)
      Muls(tmp, zF32, -1.0F, curN);
      Mins(tmp, tmp, 80.0F, curN);
      Exp(tmp, tmp, curN);
      Adds(tmp, tmp, 1.0F, curN);
      Div(zF32, zF32, tmp, curN);
      Mul(xF32, xF32, zF32, curN);

      // 3. Per-32-element OCP MXFP8 E8M0 + E4M3FN dynamic quantization
      Abs(tmp, xF32, curN);
      WholeReduceMax(amax, tmp, 32, static_cast<uint8_t>(curG), 1, 1, 4,
        ReduceOrder::ORDER_ONLY_VALUE);
      SyncVS();

      LocalTensor<uint8_t> sOut = sBuf_.Get<uint8_t>();
      for (uint32_t g = 0; g < curG; ++g) {
        const float    av    = amax.GetValue(g);
        const uint32_t bits  = *reinterpret_cast<const uint32_t *>(&av);
        const int32_t  exp_b = static_cast<int32_t>((bits >> 23U) & 0xFFU);
        int32_t        e     = ((bits & 0x7FFFFFFFU) == 0U) ? 0 : (exp_b - 8);
        if (e < 0) {
          e = 0;
        } else if (e > 254) {
          e = 254;
        }
        sOut.SetValue(g, static_cast<uint8_t>(e));
        const uint32_t inv_bits = static_cast<uint32_t>(254 - e) << 23U;
        invSc.SetValue(g, *reinterpret_cast<const float *>(&inv_bits));
      }
      SyncSV();
      SyncSMTE3();
      const uint64_t sOff = static_cast<uint64_t>(row0) * GRP_PER_H;
      if (curG == TILE_G || (curG % 32U) == 0U) {
        DataCopy(sGm_[sOff], sOut, curG);
      } else {
        DataCopyExtParams extParams{1, curG, 0, 0, 0};
        DataCopyPad(sGm_[sOff], sOut, extParams);
      }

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
      SyncMTE3S();
    }
  }

private:
  uint32_t totalRows_, bdim_;
  float    eps_;

  GlobalTensor<bfloat16_t>   xGm_, zGm_, wGm_;
  GlobalTensor<fp8_e4m3fn_t> yGm_;
  GlobalTensor<uint8_t>      sGm_;

  TQue<QuePosition::VECIN, 2>  inXQ_, inZQ_;
  TQue<QuePosition::VECIN, 1>  inWQ_;
  TQue<QuePosition::VECOUT, 2> outYQ_;
  TBuf<TPosition::VECCALC>     xF32Buf_, zF32Buf_, tmpBuf_, wF32Buf_, redBuf_, sBuf_;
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
