#ifndef ADD_RMS_NORM_BLOCK_QUANT950_TILING_H
#define ADD_RMS_NORM_BLOCK_QUANT950_TILING_H
#include <cstdint>

struct AddRmsNormBlockQuant950TilingData {
  uint32_t num_rows;
  uint32_t hidden_size;
  uint32_t block_dim;
  float    eps;
  float    dst_max;
  float    inv_dst_max;
  float    inv_hidden;
};

#endif // ADD_RMS_NORM_BLOCK_QUANT950_TILING_H
