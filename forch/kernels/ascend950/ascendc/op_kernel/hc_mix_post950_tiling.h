#ifndef HC_MIX_POST950_TILING_H
#define HC_MIX_POST950_TILING_H
#include <cstdint>

struct HcMixPost950TilingData {
  uint32_t num_tokens;  // T
  uint32_t hc_count;    // 4
  uint32_t hidden_size; // 2048
  uint32_t tile_d;      // 256 (or 128)
  uint32_t tiles_per_t; // hidden_size / tile_d
  uint32_t block_dim;
  float    inv_hc;
};

#endif // HC_MIX_POST950_TILING_H
