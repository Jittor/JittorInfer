#ifndef PLE_GATHER_FP8950_TILING_H
#define PLE_GATHER_FP8950_TILING_H
#include <cstdint>

struct PleGatherFp8950TilingData {
  uint32_t total_lookups; // T * H_ngram
  uint32_t head_dim;      // D (128)
  uint32_t block_dim;
};

#endif // PLE_GATHER_FP8950_TILING_H
