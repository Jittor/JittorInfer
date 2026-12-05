#ifndef RMS_NORM_GATED_MX_QUANT950_TILING_H
#define RMS_NORM_GATED_MX_QUANT950_TILING_H
#include <cstdint>

struct RmsNormGatedMxQuant950TilingData {
  uint32_t total_rows; // total 128-element heads = T * Nv
  uint32_t tile_h;     // heads per tile (multiple of 8, <= 48)
  uint32_t block_dim;
  float    eps;
  uint32_t gate_type;  // 0 = silu(z), 1 = sigmoid(z)
};

#endif // RMS_NORM_GATED_MX_QUANT950_TILING_H
