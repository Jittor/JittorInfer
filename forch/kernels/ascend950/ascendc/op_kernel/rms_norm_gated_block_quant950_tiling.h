#ifndef RMS_NORM_GATED_BLOCK_QUANT950_TILING_H
#define RMS_NORM_GATED_BLOCK_QUANT950_TILING_H
#include <cstdint>

struct RmsNormGatedBlockQuant950TilingData {
  uint32_t total_rows; // total 128-element heads = T * Nv
  uint32_t block_dim;
  float    eps;
  float    dst_max;
  float    inv_dst_max;
};

#endif // RMS_NORM_GATED_BLOCK_QUANT950_TILING_H
