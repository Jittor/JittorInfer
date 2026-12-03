#ifndef ADD_ARGMAX950_TILING_H
#define ADD_ARGMAX950_TILING_H
#include <cstdint>

struct AddArgMax950TilingData {
  uint32_t D;
  uint32_t V;
  uint32_t step_idx;
  uint32_t parts;
  uint32_t block_dim;
};

#endif // ADD_ARGMAX950_TILING_H
