#include "kernel_operator.h"
#include "c_api/asc_simd.h"

using namespace AscendC;

namespace {

constexpr int32_t kD = 256;
constexpr int32_t kBC = 64;
constexpr int32_t kBR = 16;
constexpr int32_t kVL = 64; // 64 FP32 lanes per dav-c310 SIMD register
constexpr int32_t kChunkTiles = 8;
constexpr int32_t kChunkElems = kChunkTiles * kBC; // 512 int32 = 2 KB burst DMA

// L1 (__cbuf__) byte layout (total = 144 KB / 512 KB):
constexpr uint32_t kL1QOff = 0U;          // [16, 256] BF16 NZ = 8 KB
constexpr uint32_t kL1POff = 8192U;       // [16, 64]  BF16 NZ = 2 KB
constexpr uint32_t kL1K0Off = 16384U;     // [64, 256] BF16 NZ = 32 KB
constexpr uint32_t kL1K1Off = 49152U;     // [64, 256] BF16 NZ = 32 KB
constexpr uint32_t kL1V0Off = 81920U;     // [64, 256] BF16 NZ = 32 KB
constexpr uint32_t kL1V1Off = 114688U;    // [64, 256] BF16 NZ = 32 KB

// L0C (__cc__) byte layout (total = 20 KB / 128 KB):
constexpr uint32_t kL0CQkOff = 0U;        // [16, 64]  FP32 = 4 KB
constexpr uint32_t kL0CPvOff = 4096U;     // [16, 256] FP32 = 16 KB

// UB (__ubuf__) byte layout (total = 56 KB / 256 KB):
constexpr uint32_t kUbSOff = 0U;          // [16, 64]  FP32 = 4 KB
constexpr uint32_t kUbPOff = 4096U;       // [16, 64]  BF16 = 2 KB
constexpr uint32_t kUbOTmpOff = 8192U;    // [16, 256] FP32 = 16 KB
constexpr uint32_t kUbOOff = 24576U;      // [16, 256] FP32 = 16 KB
constexpr uint32_t kUbOOutOff = 40960U;   // [16, 256] BF16 = 8 KB
constexpr uint32_t kUbMOff = 49152U;      // [64]      FP32 = 256 B
constexpr uint32_t kUbLOff = 49408U;      // [64]      FP32 = 256 B
constexpr uint32_t kUbAlphaOff = 49664U;  // [64]      FP32 = 256 B
constexpr uint32_t kUbMetaOutOff = 49920U;// [64]      FP32 = 256 B
constexpr uint32_t kUbSlChunkOff = 50176U;// [512]     INT32 = 2 KB (8 tiles)
constexpr uint32_t kUbTileMaxOff = 52224U;// [64]      INT32 = 256 B
constexpr uint32_t kUbTileMinOff = 52480U;// [64]      INT32 = 256 B

// Merge UB layout (Phase 2, reuses UB from offset 0):
constexpr uint32_t kMergePOff = 0U;       // [16, 256] FP32 = 16 KB
constexpr uint32_t kMergeMOff = 16384U;   // [64]      FP32 = 256 B
constexpr uint32_t kMergeLOff = 16640U;   // [64]      FP32 = 256 B
constexpr uint32_t kMergeFOff = 16896U;   // [64]      FP32 = 256 B
constexpr uint32_t kMergeOutOff = 17152U; // [256]     BF16 = 512 B

// Intra-block AIC <-> AIV0 sync IDs (0..15):
constexpr uint64_t kSyncSReady = 0;
constexpr uint64_t kSyncSFree = 1;
constexpr uint64_t kSyncPReady = 2;
constexpr uint64_t kSyncPFree = 3;
constexpr uint64_t kSyncOReady = 4;
constexpr uint64_t kSyncOFree = 5;
constexpr uint64_t kSyncVInit = 6;

__aicore__ inline float u32_to_f32(uint32_t bits) {
  return *reinterpret_cast<float *>(&bits);
}

__aicore__ inline int64_t align256_i64(int64_t n) {
  return (n + 255) & ~int64_t(255);
}

// ---------------------------------------------------------------------------
// AIV SIMD Vector Functions (__simd_vf__)
// ---------------------------------------------------------------------------

__simd_vf__ inline void vf_zero_16kb(__ubuf__ float *dst) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_float z = asc_duplicate_scalar(0.0f, m32);
  for (int32_t i = 0; i < 4096; i += kVL) {
    asc_storealign(dst + i, z, 0, m32);
  }
}

__simd_vf__ inline void vf_classify_slot_chunk(__ubuf__ uint8_t *ub,
                                               int32_t nTiles,
                                               int32_t lastRem) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_int32_t neg1 = asc_duplicate_scalar(-1, m32);
  __ubuf__ int32_t *chk =
      reinterpret_cast<__ubuf__ int32_t *>(ub + kUbSlChunkOff);
  __ubuf__ int32_t *tmax_ub =
      reinterpret_cast<__ubuf__ int32_t *>(ub + kUbTileMaxOff);
  __ubuf__ int32_t *tmin_ub =
      reinterpret_cast<__ubuf__ int32_t *>(ub + kUbTileMinOff);

  for (int32_t j = 0; j < nTiles; ++j) {
    vector_int32_t sv = asc_loadalign(chk + j * kBC);
    if (j == nTiles - 1 && lastRem < kBC) {
      uint32_t rem_u = static_cast<uint32_t>(lastRem);
      vector_bool m_rem = asc_update_mask_b32(rem_u);
      asc_select(sv, sv, neg1, m_rem);
      asc_storealign(chk + j * kBC, sv, 0, m32);
    }
    vector_int32_t mx = asc_reduce_max(sv, m32);
    vector_int32_t mn = asc_reduce_min(sv, m32);
    asc_storealign_1st(tmax_ub + j, mx);
    asc_storealign_1st(tmin_ub + j, mn);
  }
}

__simd_vf__ inline void vf_init_state(__ubuf__ uint8_t *ub, int32_t curGroup) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_float z = asc_duplicate_scalar(0.0f, m32);
  uint32_t ninf_bits = 0xFF800000U;
  float ninf = *reinterpret_cast<float *>(&ninf_bits);
  vector_float v_ninf = asc_duplicate_scalar(ninf, m32);
  vector_bfloat16_t zb = asc_float2bfloat16_rn(
      z, m32,
      std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});

  __ubuf__ float *m_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbMOff);
  __ubuf__ float *l_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbLOff);
  __ubuf__ bfloat16_t *p_ub =
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub + kUbPOff);
  __ubuf__ float *o_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbOOff);

  asc_storealign(m_ub, v_ninf, 0, m32);
  asc_storealign(l_ub, z, 0, m32);

  for (int32_t r = 0; r < kBR; ++r) {
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(p_ub + r * kBC),
                        reinterpret_cast<vector_uint32_t &>(zb), 0, m32);
  }
  for (int32_t r = 0; r < curGroup; ++r) {
    for (int32_t c = 0; c < kD; c += kVL) {
      asc_storealign(o_ub + r * kD + c, z, 0, m32);
    }
  }
}

__simd_vf__ inline void vf_online_softmax(__ubuf__ uint8_t *ub,
                                          int32_t curGroup, float scale,
                                          bool allValid, int32_t chunkIdx) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_float z = asc_duplicate_scalar(0.0f, m32);
  vector_float v_scale = asc_duplicate_scalar(scale, m32);
  uint32_t ninf_bits = 0xFF800000U;
  uint32_t nan_bits = 0x7FC00000U;
  float ninf = *reinterpret_cast<float *>(&ninf_bits);
  float qnan = *reinterpret_cast<float *>(&nan_bits);
  vector_float v_ninf = asc_duplicate_scalar(ninf, m32);
  vector_float v_nan = asc_duplicate_scalar(qnan, m32);

  __ubuf__ float *s_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbSOff);
  __ubuf__ bfloat16_t *p_ub =
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub + kUbPOff);
  __ubuf__ float *m_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbMOff);
  __ubuf__ float *l_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbLOff);
  __ubuf__ float *alpha_ub =
      reinterpret_cast<__ubuf__ float *>(ub + kUbAlphaOff);
  __ubuf__ int32_t *sl_ub =
      reinterpret_cast<__ubuf__ int32_t *>(ub + kUbSlChunkOff) + chunkIdx * kBC;

  vector_bool is_valid = m32;
  if (!allValid) {
    vector_int32_t sl = asc_loadalign(sl_ub);
    is_valid = asc_ge_scalar(sl, 0, m32);
  }

  for (int32_t r = 0; r < curGroup; ++r) {
    vector_float sv = asc_mul(asc_loadalign(s_ub + r * kBC), v_scale, m32);
    // Selected -inf score is an anomaly, not a padding sentinel.
    vector_bool is_ninf = asc_eq_scalar(sv, ninf, m32);
    asc_select(sv, v_nan, sv, is_ninf);
    if (!allValid) {
      asc_select(sv, sv, v_ninf, is_valid);
    }

    vector_float tmax_red = asc_reduce_max(sv, m32);
    vector_float tmax;
    asc_duplicate(tmax, tmax_red, m32);

    vector_float old_m;
    asc_loadalign_brc_elem(old_m, m_ub + r);
    vector_float nxt_m = asc_max(old_m, tmax, m32);
    vector_bool is_m_ninf = asc_eq_scalar(nxt_m, ninf, m32);
    vector_float safe_m;
    asc_select(safe_m, z, nxt_m, is_m_ninf);

    vector_float corr = asc_exp_sub(old_m, safe_m, m32);
    vector_float w = asc_exp_sub(sv, safe_m, m32);
    if (!allValid) {
      asc_select(w, w, z, is_valid);
    }

    vector_float rsum_red = asc_reduce_sum(w, m32);
    vector_float old_l;
    asc_loadalign_brc_elem(old_l, l_ub + r);
    vector_float new_l = asc_add(asc_mul(old_l, corr, m32), rsum_red, m32);

    asc_storealign_1st(m_ub + r, nxt_m);
    asc_storealign_1st(l_ub + r, new_l);
    asc_storealign_1st(alpha_ub + r, corr);

    vector_bfloat16_t wb = asc_float2bfloat16_rn(
        w, m32,
        std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(p_ub + r * kBC),
                        reinterpret_cast<vector_uint32_t &>(wb), 0, m32);
  }
}

__simd_vf__ inline void vf_accum_o(__ubuf__ uint8_t *ub, int32_t curGroup) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  __ubuf__ float *o_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbOOff);
  __ubuf__ float *o_tmp_ub =
      reinterpret_cast<__ubuf__ float *>(ub + kUbOTmpOff);
  __ubuf__ float *alpha_ub =
      reinterpret_cast<__ubuf__ float *>(ub + kUbAlphaOff);

  for (int32_t r = 0; r < curGroup; ++r) {
    vector_float corr;
    asc_loadalign_brc_elem(corr, alpha_ub + r);
    for (int32_t c = 0; c < kD; c += kVL) {
      vector_float prev = asc_loadalign(o_ub + r * kD + c);
      vector_float cur = asc_loadalign(o_tmp_ub + r * kD + c);
      vector_float out = asc_add(asc_mul(prev, corr, m32), cur, m32);
      asc_storealign(o_ub + r * kD + c, out, 0, m32);
    }
  }
}

__simd_vf__ inline void vf_finalize_direct(__ubuf__ uint8_t *ub,
                                           int32_t curGroup) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_float one = asc_duplicate_scalar(1.0f, m32);
  __ubuf__ float *o_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbOOff);
  __ubuf__ float *l_ub = reinterpret_cast<__ubuf__ float *>(ub + kUbLOff);
  __ubuf__ bfloat16_t *o_out_ub =
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub + kUbOOutOff);

  for (int32_t r = 0; r < curGroup; ++r) {
    vector_float denom;
    asc_loadalign_brc_elem(denom, l_ub + r);
    vector_bool is_pos = asc_gt_scalar(denom, 0.0f, m32);
    vector_float safe_d;
    asc_select(safe_d, denom, one, is_pos);
    for (int32_t c = 0; c < kD; c += kVL) {
      vector_float yv = asc_div(asc_loadalign(o_ub + r * kD + c), safe_d, m32);
      vector_bfloat16_t yb = asc_float2bfloat16_rn(
          yv, m32,
          std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
      asc_storealign_pack(
          reinterpret_cast<__ubuf__ uint32_t *>(o_out_ub + r * kD + c),
          reinterpret_cast<vector_uint32_t &>(yb), 0, m32);
    }
  }
}

__simd_vf__ inline void vf_zero_bf16_row(__ubuf__ bfloat16_t *dst) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_float z = asc_duplicate_scalar(0.0f, m32);
  vector_bfloat16_t zb = asc_float2bfloat16_rn(
      z, m32,
      std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
  for (int32_t c = 0; c < kD; c += kVL) {
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(dst + c),
                        reinterpret_cast<vector_uint32_t &>(zb), 0, m32);
  }
}

__simd_vf__ inline void vf_merge_splits(__ubuf__ uint8_t *ub, int32_t splits) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  uint32_t sp_cnt = static_cast<uint32_t>(splits);
  vector_bool m_sp = asc_update_mask_b32(sp_cnt);

  vector_float z = asc_duplicate_scalar(0.0f, m32);
  vector_float one = asc_duplicate_scalar(1.0f, m32);
  uint32_t ninf_bits = 0xFF800000U;
  float ninf = *reinterpret_cast<float *>(&ninf_bits);

  __ubuf__ float *p_ub = reinterpret_cast<__ubuf__ float *>(ub + kMergePOff);
  __ubuf__ float *m_ub = reinterpret_cast<__ubuf__ float *>(ub + kMergeMOff);
  __ubuf__ float *l_ub = reinterpret_cast<__ubuf__ float *>(ub + kMergeLOff);
  __ubuf__ float *f_ub = reinterpret_cast<__ubuf__ float *>(ub + kMergeFOff);
  __ubuf__ bfloat16_t *out_ub =
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub + kMergeOutOff);

  vector_float mv = asc_loadalign(m_ub);
  vector_float lv = asc_loadalign(l_ub);

  vector_float gmax_red = asc_reduce_max(mv, m_sp);
  vector_float gmax;
  asc_duplicate(gmax, gmax_red, m32);

  vector_bool is_gm_ninf = asc_eq_scalar(gmax, ninf, m32);
  vector_float safe_gm;
  asc_select(safe_gm, z, gmax, is_gm_ninf);

  vector_float fac = asc_exp_sub(mv, safe_gm, m_sp);
  asc_storealign(f_ub, fac, 0, m32);

  vector_float denom_red = asc_reduce_sum(asc_mul(lv, fac, m_sp), m_sp);
  vector_float denom;
  asc_duplicate(denom, denom_red, m32);
  vector_bool is_pos = asc_gt_scalar(denom, 0.0f, m32);
  vector_float safe_d;
  asc_select(safe_d, denom, one, is_pos);

  asc_mem_bar(VST_VLD);

  vector_float acc0 = z;
  vector_float acc1 = z;
  vector_float acc2 = z;
  vector_float acc3 = z;
  for (int32_t sp = 0; sp < splits; ++sp) {
    vector_float fb;
    asc_loadalign_brc_elem(fb, f_ub + sp);
    asc_mula(acc0, asc_loadalign(p_ub + sp * kD + 0), fb, m32);
    asc_mula(acc1, asc_loadalign(p_ub + sp * kD + 64), fb, m32);
    asc_mula(acc2, asc_loadalign(p_ub + sp * kD + 128), fb, m32);
    asc_mula(acc3, asc_loadalign(p_ub + sp * kD + 192), fb, m32);
  }

  vector_float y0 = asc_div(acc0, safe_d, m32);
  vector_float y1 = asc_div(acc1, safe_d, m32);
  vector_float y2 = asc_div(acc2, safe_d, m32);
  vector_float y3 = asc_div(acc3, safe_d, m32);

  auto b0 = asc_float2bfloat16_rn(
      y0, m32,
      std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
  auto b1 = asc_float2bfloat16_rn(
      y1, m32,
      std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
  auto b2 = asc_float2bfloat16_rn(
      y2, m32,
      std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});
  auto b3 = asc_float2bfloat16_rn(
      y3, m32,
      std::integral_constant<asc_position_mode, asc_position_mode::EVEN>{});

  asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(out_ub + 0),
                      reinterpret_cast<vector_uint32_t &>(b0), 0, m32);
  asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(out_ub + 64),
                      reinterpret_cast<vector_uint32_t &>(b1), 0, m32);
  asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(out_ub + 128),
                      reinterpret_cast<vector_uint32_t &>(b2), 0, m32);
  asc_storealign_pack(reinterpret_cast<__ubuf__ uint32_t *>(out_ub + 192),
                      reinterpret_cast<vector_uint32_t &>(b3), 0, m32);
}

// ---------------------------------------------------------------------------
// AIC Direct GM -> L1 Run-Coalesced KV Loader (ZERO padding DMAs!)
// ---------------------------------------------------------------------------
// Because v_l1[0..1] are zero-initialized once at kernel start and only ever
// overwritten by live finite V rows, invalid/padding slots require ZERO DMAs:
//   - For K: invalid scores are unconditionally replaced by -inf in softmax.
//   - For V: invalid softmax weights are exact +0.0 BF16, and +0.0 * finite = 0.
__aicore__ inline void aic_load_kv_tile_gm2l1(
    __cbuf__ bfloat16_t *dst_l1, __gm__ bfloat16_t *kv_gm,
    const int32_t *sl_local, int32_t rem, int32_t kvHead,
    int64_t kvRowStrideElems, uint64_t kvRowStrideBytes, bool fullContig) {
  int64_t headOff = static_cast<int64_t>(kvHead) * kD;
  if (fullContig) {
    int64_t s0 = static_cast<int64_t>(sl_local[0]);
    asc_copy_gm2l1_nd2nz(dst_l1, kv_gm + s0 * kvRowStrideElems + headOff,
                         kvRowStrideBytes,
                         static_cast<asc_load_l2_cache_mode>(0), kBC, kD, 0,
                         false);
    return;
  }

  int32_t b = 0;
  while (b < rem) {
    int32_t s0 = sl_local[b];
    if (s0 < 0) {
      ++b;
      continue;
    }
    int32_t run = 1;
    while (b + run < rem && sl_local[b + run] == s0 + run) {
      ++run;
    }
    asc_copy_gm2l1_nd2nz(
        dst_l1 + b * 16,
        kv_gm + static_cast<int64_t>(s0) * kvRowStrideElems + headOff,
        kvRowStrideBytes, static_cast<asc_load_l2_cache_mode>(0),
        static_cast<uint16_t>(run), kD, 0, false);
    b += run;
  }
}

// ---------------------------------------------------------------------------
// AIC Fast 64-bit Paired Tile Scanner
// ---------------------------------------------------------------------------
__aicore__ inline bool scan_tile_slots_aic(__gm__ int32_t *slots_row,
                                           int32_t c0, int32_t rem,
                                           int32_t *sl_local,
                                           bool &fullContig) {
  __gm__ int32_t *p = slots_row + c0;
  if (rem == kBC && ((reinterpret_cast<uintptr_t>(p) & 7U) == 0U)) {
    const __gm__ uint64_t *p64 = reinterpret_cast<const __gm__ uint64_t *>(p);
    uint64_t all_neg64 = ~0ULL;
    // Unpack 64-bit paired GM loads without violating strict aliasing.
    for (int32_t k = 0; k < 32; ++k) {
      uint64_t w = p64[k];
      sl_local[2 * k] = static_cast<int32_t>(static_cast<uint32_t>(w));
      sl_local[2 * k + 1] =
          static_cast<int32_t>(static_cast<uint32_t>(w >> 32U));
      all_neg64 &= w;
    }
    if ((all_neg64 & 0x8000000080000000ULL) == 0x8000000080000000ULL) {
      fullContig = false;
      return false;
    }
    int32_t s0 = sl_local[0];
    bool contig = (s0 >= 0 && sl_local[63] == s0 + 63);
    if (contig) {
      for (int32_t k = 1; k < 63; ++k) {
        if (sl_local[k] != s0 + k) {
          contig = false;
          break;
        }
      }
    }
    fullContig = contig;
    return true;
  }

  int32_t all_neg = -1;
  bool contig = (rem == kBC);
  int32_t s0 = (rem > 0) ? p[0] : -1;
  if (s0 < 0) {
    contig = false;
  }
  for (int32_t k = 0; k < rem; ++k) {
    int32_t v = p[k];
    sl_local[k] = v;
    all_neg &= v;
    if (contig && v != s0 + k) {
      contig = false;
    }
  }
  if (all_neg < 0) {
    fullContig = false;
    return false;
  }
  fullContig = contig;
  return true;
}

} // namespace

extern "C" __global__ __aicore__ void qsa_sparse_attention950(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR slots, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(t, tiling);

  const int32_t R = t.R;
  const int32_t Hq = t.Hq;
  const int32_t Hkv = t.Hkv;
  const int32_t group = t.group;
  const int32_t groupChunks = t.groupChunks;
  const int32_t N = t.N;
  const int32_t S = t.S;
  const int32_t numTiles = t.numTiles;
  const int32_t splits = t.splits;
  const int32_t tilesPerSplit = t.tilesPerSplit;
  const int32_t numAic = t.numAic;
  const float scale = u32_to_f32(t.scaleBits);

  if (R <= 0 || Hq <= 0) {
    return;
  }

  __gm__ bfloat16_t *q_gm = reinterpret_cast<__gm__ bfloat16_t *>(q);
  __gm__ bfloat16_t *k_gm = reinterpret_cast<__gm__ bfloat16_t *>(k);
  __gm__ bfloat16_t *v_gm = reinterpret_cast<__gm__ bfloat16_t *>(v);
  __gm__ int32_t *slots_gm = reinterpret_cast<__gm__ int32_t *>(slots);
  __gm__ bfloat16_t *out_gm = reinterpret_cast<__gm__ bfloat16_t *>(out);

  // Degenerate N == 0 or S == 0: zero-fill output across all AIVs.
  if (N <= 0 || S <= 0 || numTiles <= 0) {
    if ASCEND_IS_AIV {
      __ubuf__ uint8_t *ub_base = reinterpret_cast<__ubuf__ uint8_t *>(0);
      __ubuf__ bfloat16_t *z_ub =
          reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbOOutOff);
      vf_zero_bf16_row(z_ub);
      asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
      asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
      int64_t items = static_cast<int64_t>(R) * Hq;
      int64_t aivId = static_cast<int64_t>(get_block_idx()) * 2 +
                      static_cast<int64_t>(get_subblockid());
      int64_t numAiv = static_cast<int64_t>(numAic) * 2;
      for (int64_t item = aivId; item < items; item += numAiv) {
        asc_copy_ub2gm(out_gm + item * kD, z_ub,
                       static_cast<uint32_t>(kD * sizeof(bfloat16_t)));
      }
      asc_sync_pipe(PIPE_MTE3);
    }
    return;
  }

  // Workspace pointers (valid when splits > 1):
  __gm__ uint8_t *ws_user = GetUserWorkspace(workspace);
  int64_t totalItems = static_cast<int64_t>(R) * Hq;
  int64_t totalPart = totalItems * splits;
  int64_t partialBytes =
      align256_i64(totalPart * kD * static_cast<int64_t>(sizeof(float)));
  int64_t metaBytes =
      align256_i64(totalPart * static_cast<int64_t>(sizeof(float)));
  __gm__ float *partial_gm = reinterpret_cast<__gm__ float *>(ws_user);
  __gm__ float *maxima_gm =
      reinterpret_cast<__gm__ float *>(ws_user + partialBytes);
  __gm__ float *sums_gm =
      reinterpret_cast<__gm__ float *>(ws_user + partialBytes + metaBytes);

  const int64_t unitsPerRow = static_cast<int64_t>(Hkv) * groupChunks;
  const int64_t totalUnits = static_cast<int64_t>(R) * unitsPerRow;
  const int64_t totalTasks = totalUnits * splits;
  const int64_t qRowStride = static_cast<int64_t>(Hq) * kD;
  const int64_t kvRowStrideElems = static_cast<int64_t>(Hkv) * kD;
  const uint64_t kvRowStrideBytes =
      static_cast<uint64_t>(kvRowStrideElems) * sizeof(bfloat16_t);

  const int64_t aicId = static_cast<int64_t>(get_block_idx());

  // =========================================================================
  // AIC Execution Path
  // =========================================================================
  if ASCEND_IS_AIC {
    __cbuf__ uint8_t *l1_base = reinterpret_cast<__cbuf__ uint8_t *>(0);
    __cc__ uint8_t *l0c_base = reinterpret_cast<__cc__ uint8_t *>(0);
    __ubuf__ uint8_t *ub_base = reinterpret_cast<__ubuf__ uint8_t *>(0);

    __cbuf__ bfloat16_t *q_l1 =
        reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1QOff);
    __cbuf__ bfloat16_t *p_l1 =
        reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1POff);
    __cbuf__ bfloat16_t *k_l1[2] = {
        reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1K0Off),
        reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1K1Off),
    };
    __cbuf__ bfloat16_t *v_l1[2] = {
        reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1V0Off),
        reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1V1Off),
    };
    __ca__ bfloat16_t *l0a = reinterpret_cast<__ca__ bfloat16_t *>(0);
    __cb__ bfloat16_t *l0b = reinterpret_cast<__cb__ bfloat16_t *>(0);
    __cc__ float *qk_l0c = reinterpret_cast<__cc__ float *>(l0c_base + kL0CQkOff);
    __cc__ float *pv_l0c = reinterpret_cast<__cc__ float *>(l0c_base + kL0CPvOff);
    __ubuf__ float *s_ub = reinterpret_cast<__ubuf__ float *>(ub_base + kUbSOff);
    __ubuf__ float *o_tmp_ub =
        reinterpret_cast<__ubuf__ float *>(ub_base + kUbOTmpOff);

    // Wait once for AIV0's one-time zero-init of v_l1[0..1].
    asc_sync_intra_wait(PIPE_MTE2, kSyncVInit);

    // Pre-seed intra-AIC events.
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID0); // k_l1[0] free
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID1); // k_l1[1] free
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID2); // v_l1[0] free
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID3); // v_l1[1] free
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID4); // q_l1 free
    asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);    // l0a/l0b free
    asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);     // qk_l0c free
    asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID1);     // pv_l0c free

    // Tell AIV0 that p_l1 is initially free.
    asc_sync_intra_arrive(PIPE_MTE1, kSyncPFree);

    alignas(8) int32_t sl_cur[kBC];
    alignas(8) int32_t sl_nxt[kBC];

    for (int64_t tid = aicId; tid < totalTasks; tid += numAic) {
      int32_t split = static_cast<int32_t>(tid % splits);
      int64_t unit = tid / splits;
      int32_t row = static_cast<int32_t>(unit / unitsPerRow);
      int32_t remU = static_cast<int32_t>(unit % unitsPerRow);
      int32_t kvHead = remU / groupChunks;
      int32_t gChunk = remU % groupChunks;
      int32_t gStart = gChunk * kBR;
      int32_t curGroup = group - gStart;
      if (curGroup > kBR) {
        curGroup = kBR;
      }
      int32_t h0 = kvHead * group + gStart;

      int32_t tStart = split * tilesPerSplit;
      int32_t tEnd = tStart + tilesPerSplit;
      if (tEnd > numTiles) {
        tEnd = numTiles;
      }

      __gm__ int32_t *slots_row = slots_gm + static_cast<int64_t>(row) * S;

      // Find first non-empty tile in [tStart, tEnd).
      int32_t curT = tStart;
      int32_t curRem = 0;
      bool curContig = false;
      bool hasCur = false;
      while (curT < tEnd) {
        int32_t c0 = curT * kBC;
        int32_t rem = S - c0;
        if (rem > kBC) {
          rem = kBC;
        }
        if (scan_tile_slots_aic(slots_row, c0, rem, sl_cur, curContig)) {
          curRem = rem;
          hasCur = true;
          break;
        }
        ++curT;
      }
      if (!hasCur) {
        continue;
      }

      // Load Q[row, h0..h0+curGroup-1, 0:256] directly GM -> q_l1 (NZ, c0_stride=16).
      asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
      asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
      asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
      asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(kBR), 0);
      asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
      asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
      asc_copy_gm2l1_nd2nz(
          q_l1, q_gm + static_cast<int64_t>(row) * qRowStride +
                    static_cast<int64_t>(h0) * kD,
          static_cast<uint64_t>(kD) * sizeof(bfloat16_t),
          static_cast<asc_load_l2_cache_mode>(0),
          static_cast<uint16_t>(curGroup), kD, 0, false);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
      asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
      asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

      // Set NZ stride = 64 once for all K and V loads of this unit.
      asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(kBC), 0);
      asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
      asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);

      // Prefetch K[curT] and V[curT] into stage 0.
      int32_t stage = 0;
      asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      aic_load_kv_tile_gm2l1(k_l1[0], k_gm, sl_cur, curRem, kvHead,
                             kvRowStrideElems, kvRowStrideBytes, curContig);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      aic_load_kv_tile_gm2l1(v_l1[0], v_gm, sl_cur, curRem, kvHead,
                             kvRowStrideElems, kvRowStrideBytes, curContig);
      asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

      // Wait for q_l1 ready before first QK.
      asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

      while (true) {
        event_t evK = (stage == 0) ? EVENT_ID0 : EVENT_ID1;
        event_t evV = (stage == 0) ? EVENT_ID2 : EVENT_ID3;

        // 1. Cube QK: [16, 256] x [64, 256]^T -> qk_l0c [16, 64] FP32
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, evK);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_copy_l12l0a(l0a, q_l1, 0, 0, 1, 16, 1, 1);
        asc_copy_l12l0b(l0b, k_l1[stage], 0, 0, 4, 16, 4, 4);
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, evK);

        asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
        asc_mmad(qk_l0c, l0a, l0b, kBR, kD, kBC,
                 static_cast<asc_unit_flag_mode>(0), true, false, true);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);

        // Send qk_l0c -> AIV0 s_ub directly!
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
        asc_sync_intra_wait(PIPE_FIX, kSyncSFree);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2ub(s_ub, qk_l0c, kBC, kBR, kBC, kBR, 0,
                        static_cast<asc_dual_dst_mode>(0),
                        static_cast<asc_unit_flag_mode>(0),
                        static_cast<asc_quant_mode>(0),
                        static_cast<asc_relu_pre_mode>(0), false, true, false,
                        false);
        asc_sync_intra_arrive(PIPE_FIX, kSyncSReady);
        asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);

        // 2. While AIV0 runs online softmax on s_ub, find next non-empty tile
        //    and prefetch ONLY K[nxtT] so PV starts with zero delay!
        int32_t nxtT = curT + 1;
        int32_t nxtRem = 0;
        bool nxtContig = false;
        bool hasNxt = false;
        while (nxtT < tEnd) {
          int32_t c0 = nxtT * kBC;
          int32_t rem = S - c0;
          if (rem > kBC) {
            rem = kBC;
          }
          if (scan_tile_slots_aic(slots_row, c0, rem, sl_nxt, nxtContig)) {
            nxtRem = rem;
            hasNxt = true;
            break;
          }
          ++nxtT;
        }
        int32_t nxtStage = stage ^ 1;
        if (hasNxt) {
          event_t evNK = (nxtStage == 0) ? EVENT_ID0 : EVENT_ID1;
          asc_sync_wait(PIPE_MTE1, PIPE_MTE2, evNK);
          aic_load_kv_tile_gm2l1(k_l1[nxtStage], k_gm, sl_nxt, nxtRem, kvHead,
                                 kvRowStrideElems, kvRowStrideBytes, nxtContig);
          asc_sync_notify(PIPE_MTE2, PIPE_MTE1, evNK);
        }

        // 3. Cube PV: p_l1 [16, 64] x v_l1[stage] [64, 256] -> pv_l0c [16, 256] FP32
        asc_sync_intra_wait(PIPE_MTE1, kSyncPReady);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, evV);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_copy_l12l0a(l0a, p_l1, 0, 0, 1, 4, 1, 1);
        for (int32_t kb = 0; kb < 4; ++kb) {
          asc_copy_l12l0b_transpose(l0b + kb * 16 * 256, v_l1[stage],
                                    static_cast<uint16_t>(kb), 0, 1, 16, 4, 1);
        }
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_sync_intra_arrive(PIPE_MTE1, kSyncPFree);
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, evV);

        asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID1);
        asc_mmad(pv_l0c, l0a, l0b, kBR, kBC, kD,
                 static_cast<asc_unit_flag_mode>(0), true, false, true);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID1);

        // Send pv_l0c -> AIV0 o_tmp_ub directly!
        asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID1);
        asc_sync_intra_wait(PIPE_FIX, kSyncOFree);
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2ub(o_tmp_ub, pv_l0c, kD, kBR, kD, kBR, 0,
                        static_cast<asc_dual_dst_mode>(0),
                        static_cast<asc_unit_flag_mode>(0),
                        static_cast<asc_quant_mode>(0),
                        static_cast<asc_relu_pre_mode>(0), false, true, false,
                        false);
        asc_sync_intra_arrive(PIPE_FIX, kSyncOReady);
        asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID1);

        if (!hasNxt) {
          break;
        }
        // 4. Prefetch V[nxtT] while AIV0 runs vf_accum_o!
        event_t evNV = (nxtStage == 0) ? EVENT_ID2 : EVENT_ID3;
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, evNV);
        aic_load_kv_tile_gm2l1(v_l1[nxtStage], v_gm, sl_nxt, nxtRem, kvHead,
                               kvRowStrideElems, kvRowStrideBytes, nxtContig);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, evNV);

        curT = nxtT;
        curRem = nxtRem;
        curContig = nxtContig;
        stage = nxtStage;
      }

      // Release q_l1 for next unit.
      asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    }

    // Drain pre-seeded intra-block and intra-AIC events cleanly before exit.
    asc_sync_intra_wait(PIPE_FIX, kSyncSFree);
    asc_sync_intra_wait(PIPE_FIX, kSyncOFree);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
    asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID1);
    asc_sync_pipe(PIPE_ALL);
    return;
  }

  // =========================================================================
  // AIV Execution Path
  // =========================================================================
  if ASCEND_IS_AIV {
    const int64_t subId = static_cast<int64_t>(get_subblockid());
    __ubuf__ uint8_t *ub_base = reinterpret_cast<__ubuf__ uint8_t *>(0);

    if (subId == 0) {
      __cbuf__ uint8_t *l1_base = reinterpret_cast<__cbuf__ uint8_t *>(0);
      __cbuf__ bfloat16_t *p_l1 =
          reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1POff);
      __cbuf__ uint8_t *v_l1_0 = l1_base + kL1V0Off;
      __cbuf__ uint8_t *v_l1_1 = l1_base + kL1V1Off;
      __ubuf__ bfloat16_t *p_ub =
          reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbPOff);
      __ubuf__ float *o_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kUbOOff);
      __ubuf__ bfloat16_t *o_out_ub =
          reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbOOutOff);
      __ubuf__ float *m_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kUbMOff);
      __ubuf__ float *l_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kUbLOff);
      __ubuf__ float *meta_out_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kUbMetaOutOff);
      __ubuf__ int32_t *sl_chk_ub =
          reinterpret_cast<__ubuf__ int32_t *>(ub_base + kUbSlChunkOff);
      __ubuf__ int32_t *tmax_ub =
          reinterpret_cast<__ubuf__ int32_t *>(ub_base + kUbTileMaxOff);
      __ubuf__ int32_t *tmin_ub =
          reinterpret_cast<__ubuf__ int32_t *>(ub_base + kUbTileMinOff);

      // One-time zero-init of v_l1[0..1] (64 KB total) so padding rows never
      // need GM->L1 copies and can never hold NaN/Inf.
      vf_zero_16kb(o_ub);
      asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
      asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
      asc_copy_ub2l1(v_l1_0, o_ub, 16384U);
      asc_copy_ub2l1(v_l1_0 + 16384U, o_ub, 16384U);
      asc_copy_ub2l1(v_l1_1, o_ub, 16384U);
      asc_copy_ub2l1(v_l1_1 + 16384U, o_ub, 16384U);
      asc_sync_intra_arrive(PIPE_MTE3, kSyncVInit);
      asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
      asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);

      // Tell AIC that s_ub and o_tmp_ub are initially free.
      asc_sync_intra_arrive(PIPE_V, kSyncSFree);
      asc_sync_intra_arrive(PIPE_V, kSyncOFree);

      for (int64_t tid = aicId; tid < totalTasks; tid += numAic) {
        int32_t split = static_cast<int32_t>(tid % splits);
        int64_t unit = tid / splits;
        int32_t row = static_cast<int32_t>(unit / unitsPerRow);
        int32_t remU = static_cast<int32_t>(unit % unitsPerRow);
        int32_t kvHead = remU / groupChunks;
        int32_t gChunk = remU % groupChunks;
        int32_t gStart = gChunk * kBR;
        int32_t curGroup = group - gStart;
        if (curGroup > kBR) {
          curGroup = kBR;
        }
        int32_t h0 = kvHead * group + gStart;

        int32_t tStart = split * tilesPerSplit;
        int32_t tEnd = tStart + tilesPerSplit;
        if (tEnd > numTiles) {
          tEnd = numTiles;
        }

        // Initialize m=-inf, l=0, p=0, o=0 in UB.
        vf_init_state(ub_base, curGroup);
        asc_sync_pipe(PIPE_V);

        __gm__ int32_t *slots_row = slots_gm + static_cast<int64_t>(row) * S;

        // Process tiles in 8-tile (512-int32 = 2 KB) burst-DMA chunks with SIMD scan.
        for (int32_t chunkStart = tStart; chunkStart < tEnd;
             chunkStart += kChunkTiles) {
          int32_t nChunk = tEnd - chunkStart;
          if (nChunk > kChunkTiles) {
            nChunk = kChunkTiles;
          }
          int32_t cBase = chunkStart * kBC;
          int32_t chunkElems = S - cBase;
          if (chunkElems > nChunk * kBC) {
            chunkElems = nChunk * kBC;
          }
          int32_t lastRem = chunkElems - (nChunk - 1) * kBC;

          asc_copy_gm2ub_align(
              reinterpret_cast<__ubuf__ uint8_t *>(sl_chk_ub),
              reinterpret_cast<__gm__ uint8_t *>(slots_row + cBase), 1,
              static_cast<uint32_t>(chunkElems * sizeof(int32_t)), 0, 0, false,
              static_cast<asc_load_l2_cache_mode>(0), 0, 0);
          asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
          asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

          vf_classify_slot_chunk(ub_base, nChunk, lastRem);
          asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
          asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

          for (int32_t j = 0; j < nChunk; ++j) {
            if (tmax_ub[j] < 0) {
              continue; // Empty tile — mirrors AIC's skip exactly!
            }
            bool allValid = (tmin_ub[j] >= 0);

            // Wait for AIC's QK scores in s_ub, compute online softmax + P_bf16.
            asc_sync_intra_wait(PIPE_V, kSyncSReady);
            vf_online_softmax(ub_base, curGroup, scale, allValid, j);
            asc_sync_intra_arrive(PIPE_V, kSyncSFree);

            // Send P_bf16 [16, 64] ND -> p_l1 [16, 64] NZ via 4 strided UB->L1 bursts.
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_intra_wait(PIPE_MTE3, kSyncPFree);
            for (int32_t c = 0; c < 4; ++c) {
              asc_copy_ub2l1(p_l1 + c * 256, p_ub + c * 16, 16, 1, 3, 0);
            }
            asc_sync_intra_arrive(PIPE_MTE3, kSyncPReady);

            // Wait for AIC's PV output in o_tmp_ub and accumulate into o_ub.
            asc_sync_intra_wait(PIPE_V, kSyncOReady);
            vf_accum_o(ub_base, curGroup);
            asc_sync_intra_arrive(PIPE_V, kSyncOFree);
          }

          // Ensure PIPE_V finishes reading sl_chk_ub before next chunk DMA overwrites it.
          asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
          asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }

        if (splits == 1) {
          vf_finalize_direct(ub_base, curGroup);
          asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
          asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
          asc_copy_ub2gm(
              out_gm + static_cast<int64_t>(row) * qRowStride +
                  static_cast<int64_t>(h0) * kD,
              o_out_ub,
              static_cast<uint32_t>(curGroup * kD * sizeof(bfloat16_t)));
          asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
          asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
        } else {
          asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
          asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
          asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
          asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
          for (int32_t r = 0; r < curGroup; ++r) {
            int64_t item = static_cast<int64_t>(row) * Hq + (h0 + r);
            int64_t pidx = item * splits + split;
            asc_copy_ub2gm(partial_gm + pidx * kD, o_ub + r * kD,
                           static_cast<uint32_t>(kD * sizeof(float)));
            meta_out_ub[0] = m_ub[r];
            meta_out_ub[8] = l_ub[r];
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_copy_ub2gm(maxima_gm + pidx, meta_out_ub, sizeof(float));
            asc_copy_ub2gm(sums_gm + pidx, meta_out_ub + 8, sizeof(float));
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
          }
          asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);
          asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
      }

      // Drain final intra-block token from AIC's pre-seeded PFree.
      asc_sync_intra_wait(PIPE_MTE3, kSyncPFree);
      asc_sync_pipe(PIPE_ALL);
    }

    // Phase 2: In-kernel Split-K Merge across ALL 56 AIVs!
    if (splits > 1) {
      SyncAll<true>();

      __ubuf__ float *p_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kMergePOff);
      __ubuf__ float *m_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kMergeMOff);
      __ubuf__ float *l_ub =
          reinterpret_cast<__ubuf__ float *>(ub_base + kMergeLOff);
      __ubuf__ bfloat16_t *out_ub =
          reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kMergeOutOff);

      int64_t aivId = aicId * 2 + subId;
      int64_t numAiv = static_cast<int64_t>(numAic) * 2;
      uint32_t partCopyBytes =
          static_cast<uint32_t>(splits * kD * sizeof(float));
      uint32_t metaCopyBytes =
          static_cast<uint32_t>(splits * sizeof(float));

      for (int64_t item = aivId; item < totalItems; item += numAiv) {
        int64_t baseIdx = item * splits;
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(p_ub),
            reinterpret_cast<__gm__ uint8_t *>(partial_gm + baseIdx * kD), 1,
            partCopyBytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0),
            0, 0);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(m_ub),
            reinterpret_cast<__gm__ uint8_t *>(maxima_gm + baseIdx), 1,
            metaCopyBytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0),
            0, 0);
        asc_copy_gm2ub_align(
            reinterpret_cast<__ubuf__ uint8_t *>(l_ub),
            reinterpret_cast<__gm__ uint8_t *>(sums_gm + baseIdx), 1,
            metaCopyBytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0),
            0, 0);

        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

        vf_merge_splits(ub_base, splits);

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm(out_gm + item * kD, out_ub,
                       static_cast<uint32_t>(kD * sizeof(bfloat16_t)));
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
      }
      asc_sync_pipe(PIPE_ALL);
    }
  }
}
