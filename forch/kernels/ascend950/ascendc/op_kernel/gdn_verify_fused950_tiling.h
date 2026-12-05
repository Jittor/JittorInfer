#ifndef GDN_VERIFY_FUSED950_TILING_H
#define GDN_VERIFY_FUSED950_TILING_H
#include <cstdint>

struct GdnVerifyFused950TilingData {
  uint32_t D;
  uint32_t M;
  uint32_t nk;
  uint32_t nv;
  uint32_t hd;
  uint32_t qkv_dim;
  uint32_t b_slots;
  uint32_t block_dim;
  uint32_t rep_buf_slots;
  float    scale;
  float    eps;
};

#endif // GDN_VERIFY_FUSED950_TILING_H
