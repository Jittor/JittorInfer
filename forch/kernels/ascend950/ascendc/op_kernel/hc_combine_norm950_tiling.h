#ifndef HC_COMBINE_NORM950_TILING_H
#define HC_COMBINE_NORM950_TILING_H
#include <cstdint>

struct HcCombineNorm950TilingData {
  uint32_t num_tokens;  // T
  uint32_t hc_count;    // 4
  uint32_t hidden_size; // 2048
  uint32_t block_dim;
  uint32_t emit_norm;   // 1 = emit next_h_norm, 0 = new_residual only
  float    eps;
  float    inv_hidden;
};

#endif // HC_COMBINE_NORM950_TILING_H
