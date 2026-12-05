#ifndef GDN_DECODE_FUSED950_TILING_H
#define GDN_DECODE_FUSED950_TILING_H
#include <cstdint>

struct GdnDecodeFused950TilingData {
  uint32_t D;
  uint32_t nk;
  uint32_t nv;
  uint32_t hd;
  uint32_t qkv_dim;
  uint32_t block_dim;
  float    scale;
  float    eps;
};

#endif // GDN_DECODE_FUSED950_TILING_H
