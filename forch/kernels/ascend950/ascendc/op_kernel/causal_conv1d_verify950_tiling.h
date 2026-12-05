#ifndef CAUSAL_CONV1D_VERIFY950_TILING_H
#define CAUSAL_CONV1D_VERIFY950_TILING_H
#include <cstdint>

struct CausalConv1dVerify950TilingData {
  uint32_t D;
  uint32_t M;
  uint32_t C;
  uint32_t b_slots;
  uint32_t block_dim;
};

#endif // CAUSAL_CONV1D_VERIFY950_TILING_H
