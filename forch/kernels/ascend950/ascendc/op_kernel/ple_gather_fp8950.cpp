#include "kernel_operator.h"
#include "ple_gather_fp8950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t MAX_D = 256U;

__aicore__ inline void SyncMTE2S() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
  SetFlag<HardEvent::MTE2_S>(ev);
  WaitFlag<HardEvent::MTE2_S>(ev);
}

__aicore__ inline void SyncSMTE3() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
  SetFlag<HardEvent::S_MTE3>(ev);
  WaitFlag<HardEvent::S_MTE3>(ev);
}

__aicore__ inline void SyncMTE3S() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
  SetFlag<HardEvent::MTE3_S>(ev);
  WaitFlag<HardEvent::MTE3_S>(ev);
}

__aicore__ inline void SyncSMTE2() {
  event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
  SetFlag<HardEvent::S_MTE2>(ev);
  WaitFlag<HardEvent::S_MTE2>(ev);
}

class PleGatherFp8950Kernel {
public:
  __aicore__ inline void Init(GM_ADDR table, GM_ADDR indices, GM_ADDR lut,
    GM_ADDR out, const PleGatherFp8950TilingData &t, TPipe *pipe) {
    totalLookups_ = t.total_lookups;
    headDim_      = t.head_dim;
    bdim_         = t.block_dim;

    tableGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(table));
    idxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(indices));
    lutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(lut));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(out));

    pipe->InitBuffer(lutBuf_, 256U * sizeof(uint16_t));
    pipe->InitBuffer(inBuf_, MAX_D * sizeof(uint8_t));
    pipe->InitBuffer(outBuf_, MAX_D * sizeof(uint16_t));
  }

  __aicore__ inline void Process() {
    const uint32_t coreId = GetBlockIdx();
    if (coreId >= bdim_) {
      return;
    }

    LocalTensor<uint16_t> lutUb = lutBuf_.Get<uint16_t>();
    LocalTensor<uint8_t>  inUb  = inBuf_.Get<uint8_t>();
    LocalTensor<uint16_t> outUb = outBuf_.Get<uint16_t>();

    DataCopy(lutUb, lutGm_, 256U);
    SyncMTE2S();

    __ubuf__ uint16_t *lutPtr = reinterpret_cast<__ubuf__ uint16_t *>(lutUb.GetPhyAddr());
    __ubuf__ uint8_t  *inPtr  = reinterpret_cast<__ubuf__ uint8_t *>(inUb.GetPhyAddr());
    __ubuf__ uint16_t *outPtr = reinterpret_cast<__ubuf__ uint16_t *>(outUb.GetPhyAddr());

    for (uint32_t i = coreId; i < totalLookups_; i += bdim_) {
      const uint64_t gid = static_cast<uint64_t>(idxGm_.GetValue(i));
      const uint64_t srcOff = gid * static_cast<uint64_t>(headDim_);
      DataCopy(inUb, tableGm_[srcOff], headDim_);
      SyncMTE2S();

      for (uint32_t d = 0U; d < headDim_; d += 4U) {
        outPtr[d + 0U] = lutPtr[inPtr[d + 0U]];
        outPtr[d + 1U] = lutPtr[inPtr[d + 1U]];
        outPtr[d + 2U] = lutPtr[inPtr[d + 2U]];
        outPtr[d + 3U] = lutPtr[inPtr[d + 3U]];
      }
      SyncSMTE3();
      DataCopy(outGm_[static_cast<uint64_t>(i) * static_cast<uint64_t>(headDim_)],
        outUb, headDim_);
      SyncMTE3S();
      SyncSMTE2();
    }
  }

private:
  uint32_t totalLookups_, headDim_, bdim_;

  GlobalTensor<uint8_t>  tableGm_;
  GlobalTensor<int64_t>  idxGm_;
  GlobalTensor<uint16_t> lutGm_;
  GlobalTensor<uint16_t> outGm_;

  TBuf<TPosition::VECCALC> lutBuf_, inBuf_, outBuf_;
};

} // namespace

extern "C" __global__ __aicore__ void ple_gather_fp8950(
  GM_ADDR table, GM_ADDR indices, GM_ADDR lut, GM_ADDR out,
  GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  REGISTER_TILING_DEFAULT(PleGatherFp8950TilingData);
  GET_TILING_DATA(td, tiling);

  TPipe                 pipe;
  PleGatherFp8950Kernel op;
  op.Init(table, indices, lut, out, td, &pipe);
  op.Process();
}
