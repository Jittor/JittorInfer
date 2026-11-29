#include "kernel_operator.h"
#include "causal_conv1d_verify950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t TILE_C = 256U; // 256 channels = 4 * 64 FP32 vectors
constexpr uint32_t MAX_M  = 8U;
constexpr uint32_t K_LEN  = 4U;
constexpr uint32_t S_LEN  = 3U; // K - 1 = 3 history taps

// Fused 4-tap depthwise CausalConv1d + SiLU + M-snapshot state update on Ascend 950.
// Reads initial 3-tap history from conv_states[in_slot], computes M sequential
// steps and writes post-step 3-tap history for step m to conv_states[m * b_slots + sid].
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

    // Buffers for one TILE_C (256 channels):
    // wIn: [4, 256] BF16, hIn: [3, 256] BF16, xIn: [MAX_M, 256] BF16
    // yOut: [MAX_M, 256] BF16, stOut: [MAX_M * 3, 256] BF16
    pipe->InitBuffer(inWQ_, 2, K_LEN * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(inHQ_, 2, S_LEN * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(inXQ_, 2, MAX_M * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(outYQ_, 2, MAX_M * TILE_C * sizeof(bfloat16_t));
    pipe->InitBuffer(outStQ_, 2, MAX_M * S_LEN * TILE_C * sizeof(bfloat16_t));

    // FP32 working buffers: w[4], h[3], x[MAX_M], acc, tmp
    pipe->InitBuffer(workBuf_, (K_LEN + S_LEN + MAX_M + 2U) * TILE_C * sizeof(float));
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    const uint32_t cTiles     = (C_ + TILE_C - 1U) / TILE_C;
    const uint32_t totalTiles = D_ * cTiles;

    // Cache small D-element in_slots / out_sids arrays on stack
    int32_t inSlotArr[64];
    int32_t outSidArr[64];
    for (uint32_t d = 0; d < D_ && d < 64U; ++d) {
      inSlotArr[d] = inSlotGm_.GetValue(d);
      outSidArr[d] = outSidGm_.GetValue(d);
    }

    LocalTensor<float> work = workBuf_.Get<float>();
    LocalTensor<float> w0   = work[0 * TILE_C];
    LocalTensor<float> w1   = work[1 * TILE_C];
    LocalTensor<float> w2   = work[2 * TILE_C];
    LocalTensor<float> w3   = work[3 * TILE_C];
    LocalTensor<float> h0   = work[4 * TILE_C];
    LocalTensor<float> h1   = work[5 * TILE_C];
    LocalTensor<float> h2   = work[6 * TILE_C];
    LocalTensor<float> xF   = work[7 * TILE_C]; // [MAX_M * TILE_C]
    LocalTensor<float> acc  = work[(7U + MAX_M) * TILE_C];
    LocalTensor<float> tmp  = work[(8U + MAX_M) * TILE_C];

    for (uint32_t tile = coreId; tile < totalTiles; tile += bdim_) {
      const uint32_t d    = tile / cTiles;
      const uint32_t ct   = tile % cTiles;
      const uint32_t cOff = ct * TILE_C;
      const uint32_t curC = (cOff + TILE_C <= C_) ? TILE_C : (C_ - cOff);
      const int32_t  inSl = (d < 64U) ? inSlotArr[d] : inSlotGm_.GetValue(d);

      if (inSl < 0) {
        // Idle slot: write zero y[d, 0..M-1, cOff..], do NOT touch conv_states!
        LocalTensor<bfloat16_t> yOut = outYQ_.AllocTensor<bfloat16_t>();
        Duplicate(yOut.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), M_ * curC);
        outYQ_.EnQue(yOut);
        yOut = outYQ_.DeQue<bfloat16_t>();
        for (uint32_t m = 0; m < M_; ++m) {
          DataCopy(yGm_[static_cast<uint64_t>(d * M_ + m) * C_ + cOff], yOut[m * TILE_C], curC);
        }
        outYQ_.FreeTensor(yOut);
        continue;
      }

      const uint32_t sid = static_cast<uint32_t>((d < 64U) ? outSidArr[d] : outSidGm_.GetValue(d));

      // Load weight[0..3, cOff..], history[inSl, 0..2, cOff..], x[d, 0..M-1, cOff..]
      LocalTensor<bfloat16_t> wIn = inWQ_.AllocTensor<bfloat16_t>();
      for (uint32_t k = 0; k < K_LEN; ++k) {
        DataCopy(wIn[k * TILE_C], wGm_[static_cast<uint64_t>(k) * C_ + cOff], curC);
      }
      inWQ_.EnQue(wIn);

      LocalTensor<bfloat16_t> hIn = inHQ_.AllocTensor<bfloat16_t>();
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

      wIn = inWQ_.DeQue<bfloat16_t>();
      hIn = inHQ_.DeQue<bfloat16_t>();
      xIn = inXQ_.DeQue<bfloat16_t>();

      Cast(w0, wIn[0 * TILE_C], RoundMode::CAST_NONE, curC);
      Cast(w1, wIn[1 * TILE_C], RoundMode::CAST_NONE, curC);
      Cast(w2, wIn[2 * TILE_C], RoundMode::CAST_NONE, curC);
      Cast(w3, wIn[3 * TILE_C], RoundMode::CAST_NONE, curC);
      inWQ_.FreeTensor(wIn);

      Cast(h0, hIn[0 * TILE_C], RoundMode::CAST_NONE, curC);
      Cast(h1, hIn[1 * TILE_C], RoundMode::CAST_NONE, curC);
      Cast(h2, hIn[2 * TILE_C], RoundMode::CAST_NONE, curC);

      LocalTensor<bfloat16_t> stOut = outStQ_.AllocTensor<bfloat16_t>();
      LocalTensor<bfloat16_t> yOut  = outYQ_.AllocTensor<bfloat16_t>();

      // Maintain BF16 rolling taps directly in stOut so history stores are bit-exact!
      // For step m: post-state taps are [prev_t1, prev_t2, xIn[m]].
      // Cast xIn[0..M-1] -> xF[0..M-1]
      for (uint32_t m = 0; m < M_; ++m) {
        Cast(xF[m * TILE_C], xIn[m * TILE_C], RoundMode::CAST_NONE, curC);
      }

      // Compute step m = 0..M-1
      for (uint32_t m = 0; m < M_; ++m) {
        LocalTensor<float> xm = xF[m * TILE_C];
        Mul(acc, h0, w0, curC);
        MulAddDst(acc, h1, w1, curC);
        MulAddDst(acc, h2, w2, curC);
        MulAddDst(acc, xm, w3, curC);

        // SiLU(acc) = acc / (1 + exp(min(-acc, 80)))
        Muls(tmp, acc, -1.0F, curC);
        Mins(tmp, tmp, 80.0F, curC);
        Exp(tmp, tmp, curC);
        Adds(tmp, tmp, 1.0F, curC);
        Div(acc, acc, tmp, curC);
        Cast(yOut[m * TILE_C], acc, RoundMode::CAST_RINT, curC);

        // Advance rolling FP32 history: (h0, h1, h2) <- (h1, h2, xm)
        // Store BF16 snapshot m: [h1, h2, xm]
        Cast(stOut[(m * S_LEN + 0U) * TILE_C], h1, RoundMode::CAST_RINT, curC);
        Cast(stOut[(m * S_LEN + 1U) * TILE_C], h2, RoundMode::CAST_RINT, curC);
        Cast(stOut[(m * S_LEN + 2U) * TILE_C], xm, RoundMode::CAST_RINT, curC);

        Adds(h0, h1, 0.0F, curC);
        Adds(h1, h2, 0.0F, curC);
        Adds(h2, xm, 0.0F, curC);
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

  TQue<QuePosition::VECIN, 2>  inWQ_, inHQ_, inXQ_;
  TQue<QuePosition::VECOUT, 2> outYQ_, outStQ_;
  TBuf<TPosition::VECCALC>     workBuf_;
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
