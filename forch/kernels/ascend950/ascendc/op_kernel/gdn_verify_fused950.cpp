#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "gdn_verify_fused950_tiling.h"

using namespace AscendC;

namespace {

constexpr uint32_t HD         = 128U;
constexpr uint32_t HEAD_N     = HD * HD; // 16384 elems = 32 KB BF16 / 64 KB FP32
constexpr uint32_t MAX_T      = 8U;      // Supports M <= 8 and fused r + M <= 8
constexpr uint32_t MAX_D      = 64U;
constexpr uint32_t MAX_NV     = 64U;
constexpr uint32_t REP_STRIDE = 272U;    // 544 B (32B aligned): k(128), v(128), decay(2), beta(2), pad(12)

// L1 (__cbuf__) per-subblock byte layout (2 disjoint 64 KB slices = 128 KB / 512 KB):
constexpr uint32_t kL1SubStride = 65536U;
constexpr uint32_t kL1SOff      = 0U;     // [128, 128] BF16 NZ = 32 KB (AIC GM->L1!)
constexpr uint32_t kL1XOff      = 32768U; // [16, 128]  BF16 NZ =  4 KB
constexpr uint32_t kL1DelOff    = 36864U; // [16, 128]  BF16 NZ =  4 KB
constexpr uint32_t kL1KtOff     = 40960U; // [16, 128]  BF16 NZ =  4 KB
constexpr uint32_t kL1Del2Off   = 45056U; // [16, 128]  BF16 NZ =  4 KB
constexpr uint32_t kL1Kt2Off    = 49152U; // [16, 128]  BF16 NZ =  4 KB

// L0C (__cc__) byte layout (total = 72 KB / 256 KB):
constexpr uint32_t kL0CYOff  = 0U;     // [16, 128]  FP32 =  8 KB
constexpr uint32_t kL0CDsOff = 8192U;  // [128, 128] FP32 = 64 KB

// Per-AIV UB (__ubuf__) byte layout (total = 242.0 KB / 248 KB):
constexpr uint32_t kUbS0Buf0     = 0U;      // [128, 128] BF16 ND = 32 KB (ping)
constexpr uint32_t kUbS0Buf1     = 32768U;  // [128, 128] BF16 ND = 32 KB (pong)
constexpr uint32_t kUbSOutOff    = 65536U;  // [128, 128] BF16 ND = 32 KB
constexpr uint32_t kUbDsOff      = 98304U;  // [128, 128] FP32 ND = 64 KB
constexpr uint32_t kUbYOff       = 163840U; // [16, 128]  FP32 ND =  8 KB
constexpr uint32_t kUbXOff       = 172032U; // [16, 128]  BF16 ND =  4 KB
constexpr uint32_t kUbDelOff     = 176128U; // [16, 128]  BF16 ND =  4 KB
constexpr uint32_t kUbKtOff      = 180224U; // [16, 128]  BF16 ND =  4 KB
constexpr uint32_t kUbDel2Off    = 184320U; // [16, 128]  BF16 ND =  4 KB
constexpr uint32_t kUbKt2Off     = 188416U; // [16, 128]  BF16 ND =  4 KB
constexpr uint32_t kUbQOff       = 192512U; // [8, 128]   FP32    =  4 KB
constexpr uint32_t kUbKOff       = 196608U; // [8, 128]   FP32    =  4 KB
constexpr uint32_t kUbVOff       = 200704U; // [8, 128]   FP32    =  4 KB
constexpr uint32_t kUbAllKOff    = 204800U; // [8, 128]   FP32    =  4 KB (repK or [repK; verK])
constexpr uint32_t kUbAllVOff    = 208896U; // [8, 128]   FP32    =  4 KB (repV or [repV; verV])
constexpr uint32_t kUbUOff       = 212992U; // [8, 128]   FP32    =  4 KB
constexpr uint32_t kUbDelF32Off  = 217088U; // [8, 128]   FP32    =  4 KB
constexpr uint32_t kUbQkvInOff   = 221184U; // [3*8, 128] BF16    =  6 KB
constexpr uint32_t kUbOBfOff     = 227328U; // [2, 8, 128] BF16   =  4 KB (ping-pong O)
constexpr uint32_t kUbRepInOff   = 231424U; // [7, 272]   BF16    =  4 KB
constexpr uint32_t kUbRepOutOff  = 235520U; // [7, 272]   BF16    =  4 KB
constexpr uint32_t kUbBetaAllOff = 239616U; // [8, 64]    FP32    =  2 KB
constexpr uint32_t kUbDecAllOff  = 241664U; // [8, 64]    FP32    =  2 KB
constexpr uint32_t kUbBaRowOff   = 243712U; // [8, 128]   BF16    =  2 KB
constexpr uint32_t kUbWyTabOff   = 245760U; // [384]      FP32    =  1.5 KB
constexpr uint32_t kUbNegExpOff  = 247296U; // [64]       FP32    =  256 B
constexpr uint32_t kUbDtBiasOff  = 247552U; // [64]       FP32    =  256 B

// Intra-core AIC <-> AIV sync IDs (AIV0/1 use id; AIC uses id + sub * 16U):
constexpr uint64_t kSyncSubOff  = 16U;
constexpr uint64_t kSyncM1Req   = 0U;
constexpr uint64_t kSyncM1Done  = 1U;
constexpr uint64_t kSyncM2Req   = 2U;
constexpr uint64_t kSyncM2aDone = 3U;
constexpr uint64_t kSyncDsFree  = 4U;
constexpr uint64_t kSyncM2bDone = 5U;

__aicore__ inline float bf16_bits_to_f32(uint16_t raw) {
  uint32_t bits = static_cast<uint32_t>(raw) << 16U;
  return *reinterpret_cast<float *>(&bits);
}

// ---------------------------------------------------------------------------
// Fast AIV SIMD Vector Functions (__simd_vf__)
// ---------------------------------------------------------------------------

__simd_vf__ inline void vf_bf16_to_f32(
  __ubuf__ float *dst, __ubuf__ bfloat16_t *src, uint32_t count) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<bfloat16_t> b0;
  Reg::RegTensor<float>      f0;
  for (uint32_t i = 0; i < count; i += 64U) {
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b0, src + i);
    Reg::Cast<float, bfloat16_t, kBf2F32>(f0, b0, mAll);
    Reg::StoreAlign(dst + i, f0, mAll);
  }
}

__simd_vf__ inline void vf_copy_f32(
  __ubuf__ float *dst, __ubuf__ float *src, uint32_t count) {
  Reg::MaskReg          mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float> r0;
  for (uint32_t i = 0; i < count; i += 64U) {
    Reg::LoadAlign(r0, src + i);
    Reg::StoreAlign(dst + i, r0, mAll);
  }
}

__simd_vf__ inline void vf_zero_bf16(__ubuf__ bfloat16_t *dst, uint32_t count) {
  Reg::MaskReg             mAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
  Reg::RegTensor<uint16_t> z;
  Reg::Duplicate(z, static_cast<uint16_t>(0), mAll);
  __ubuf__ uint16_t *p = reinterpret_cast<__ubuf__ uint16_t *>(dst);
  for (uint32_t i = 0; i < count; i += 128U) {
    Reg::StoreAlign(p + i, z, mAll);
  }
}

// Single-VF unpack of repCnt replay entries (K & V) from repInUb[j * 272]
__simd_vf__ inline void vf_unpack_replay_kv(__ubuf__ float *repKUb,
  __ubuf__ float *repVUb, __ubuf__ bfloat16_t *repInUb, uint32_t repCnt) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<bfloat16_t> b0, b1, b2, b3;
  Reg::RegTensor<float>      f0, f1, f2, f3;
  for (uint32_t j = 0; j < repCnt; ++j) {
    __ubuf__ bfloat16_t *src = repInUb + j * REP_STRIDE;
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b0, src + 0U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b1, src + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b2, src + 128U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b3, src + 192U);
    Reg::Cast<float, bfloat16_t, kBf2F32>(f0, b0, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(f1, b1, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(f2, b2, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(f3, b3, mAll);
    Reg::StoreAlign(repKUb + j * HD + 0U, f0, mAll);
    Reg::StoreAlign(repKUb + j * HD + 64U, f1, mAll);
    Reg::StoreAlign(repVUb + j * HD + 0U, f2, mAll);
    Reg::StoreAlign(repVUb + j * HD + 64U, f3, mAll);
  }
}

// Single-VF pack of repMax replay entries (K & V) into repOutUb[m * 272]
// Run AFTER kSyncM1Req so it is 100% hidden behind AIC Matmul #1!
__simd_vf__ inline void vf_pack_replay_kv(__ubuf__ bfloat16_t *repOutUb,
  __ubuf__ float *kUb, __ubuf__ float *vUb, uint32_t repMax) {
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float>      f0, f1, f2, f3;
  Reg::RegTensor<bfloat16_t> b0, b1, b2, b3;
  for (uint32_t m = 0; m < repMax; ++m) {
    __ubuf__ bfloat16_t *dst = repOutUb + m * REP_STRIDE;
    Reg::LoadAlign(f0, kUb + m * HD + 0U);
    Reg::LoadAlign(f1, kUb + m * HD + 64U);
    Reg::LoadAlign(f2, vUb + m * HD + 0U);
    Reg::LoadAlign(f3, vUb + m * HD + 64U);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b0, f0, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b1, f1, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b2, f2, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b3, f3, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + 0U, b0, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + 64U, b1, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + 128U, b2, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + 192U, b3, mAll);
  }
}

// Batched gate computation for ALL nv heads (nv <= 64, nv % 16 == 0) across all M tokens!
__simd_vf__ inline void vf_compute_gates_batch(__ubuf__ float *betaAll,
  __ubuf__ float *decayAll, __ubuf__ bfloat16_t *baRowUb,
  __ubuf__ float *negExpUb, __ubuf__ float *dtBiasUb, uint32_t M, uint32_t nv) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::ExpSpecificMode kFastExp = {
    Reg::MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};

  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<bfloat16_t> bb, ab;
  Reg::RegTensor<float>      negExp, dtBias, one, cLo, cHiB, cHiSp;
  Reg::RegTensor<float>      bf, af, raw, sp, dec, bet;

  Reg::LoadAlign(negExp, negExpUb);
  Reg::LoadAlign(dtBias, dtBiasUb);
  Reg::Duplicate(one, 1.0F, mAll);
  Reg::Duplicate(cLo, -80.0F, mAll);
  Reg::Duplicate(cHiB, 80.0F, mAll);
  Reg::Duplicate(cHiSp, 20.0F, mAll);

  for (uint32_t m = 0; m < M; ++m) {
    __ubuf__ bfloat16_t *rowB = baRowUb + m * (2U * nv);
    __ubuf__ bfloat16_t *rowA = rowB + nv;
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(bb, rowB);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(ab, rowA);
    Reg::Cast<float, bfloat16_t, kBf2F32>(bf, bb, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(af, ab, mAll);

    Reg::Muls(bf, bf, -1.0F, mAll);
    Reg::Max(bf, bf, cLo, mAll);
    Reg::Min(bf, bf, cHiB, mAll);
    Reg::Exp<float, &kFastExp>(bf, bf, mAll);
    Reg::Adds(bf, bf, 1.0F, mAll);
    Reg::Div<float, &kFastDiv>(bet, one, bf, mAll);
    Reg::StoreAlign(betaAll + m * 64U, bet, mAll);

    Reg::Add(raw, af, dtBias, mAll);
    Reg::Max(sp, raw, cLo, mAll);
    Reg::Min(sp, sp, cHiSp, mAll);
    Reg::Exp<float, &kFastExp>(sp, sp, mAll);
    Reg::Adds(sp, sp, 1.0F, mAll);
    Reg::Ln(sp, sp, mAll);
    Reg::Max(sp, sp, raw, mAll);
    Reg::Mul(dec, sp, negExp, mAll);
    Reg::Exp<float, &kFastExp>(dec, dec, mAll);
    Reg::StoreAlign(decayAll + m * 64U, dec, mAll);
  }
}

__simd_vf__ inline void vf_compute_gates_single(__ubuf__ float *outBeta,
  __ubuf__ float *outDecay, __ubuf__ float *inNegB, __ubuf__ float *inSp,
  __ubuf__ float *inSpRaw, float negEA) {
  static constexpr Reg::ExpSpecificMode kFastExp = {
    Reg::MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};
  Reg::MaskReg          mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float> nb, sp, raw, one, beta, dec;
  Reg::Duplicate(one, 1.0F, mAll);
  Reg::LoadAlign(nb, inNegB);
  Reg::Exp<float, &kFastExp>(nb, nb, mAll);
  Reg::Adds(nb, nb, 1.0F, mAll);
  Reg::Div<float, &kFastDiv>(beta, one, nb, mAll);
  Reg::StoreAlign(outBeta, beta, mAll);

  Reg::LoadAlign(sp, inSp);
  Reg::LoadAlign(raw, inSpRaw);
  Reg::Exp<float, &kFastExp>(sp, sp, mAll);
  Reg::Adds(sp, sp, 1.0F, mAll);
  Reg::Ln(sp, sp, mAll);
  Reg::Max(sp, sp, raw, mAll);
  Reg::Muls(dec, sp, negEA, mAll);
  Reg::Exp<float, &kFastExp>(dec, dec, mAll);
  Reg::StoreAlign(outDecay, dec, mAll);
}

__simd_vf__ inline void vf_l2norm_rows(
  __ubuf__ float *vec, uint32_t T, float mult, float eps) {
  static constexpr Reg::SqrtSpecificMode kFastSqrt = {
    Reg::MaskMergeMode::ZEROING, false, SqrtAlgo::PRECISION_1ULP_FTZ_TRUE};
  static constexpr Reg::DivSpecificMode kFastDiv = {
    Reg::MaskMergeMode::ZEROING, false, DivAlgo::PRECISION_1ULP_FTZ_TRUE};
  Reg::MaskReg          mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  uint32_t              one  = 1U;
  Reg::MaskReg          mOne = Reg::UpdateMask<float>(one);
  Reg::RegTensor<float> v0, v1, acc, num;
  Reg::Duplicate(num, mult, mOne);
  for (uint32_t t = 0; t < T; ++t) {
    Reg::LoadAlign(v0, vec + t * 128U);
    Reg::LoadAlign(v1, vec + t * 128U + 64U);
    Reg::Mul(acc, v0, v0, mAll);
    Reg::MulAddDst(acc, v1, v1, mAll);
    Reg::ReduceSum(acc, acc, mAll);
    Reg::Adds(acc, acc, eps, mOne);
    Reg::Sqrt<float, &kFastSqrt>(acc, acc, mOne);
    Reg::Div<float, &kFastDiv>(acc, num, acc, mOne);
    Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(acc, acc, mAll);
    Reg::Mul(v0, v0, acc, mAll);
    Reg::Mul(v1, v1, acc, mAll);
    Reg::StoreAlign(vec + t * 128U, v0, mAll);
    Reg::StoreAlign(vec + t * 128U + 64U, v1, mAll);
  }
}

// ---------------------------------------------------------------------------
// ZERO-LOOP REGISTER-RESIDENT TEMPLATED FAST PATHS FOR M == 4, R in {0, 1, 2, 3}
// Uses explicit named RegTensor variables (no RegTensor arrays!) + if constexpr!
// ---------------------------------------------------------------------------

template <uint32_t R>
__simd_vf__ inline void vf_dot_m4_tpl(__ubuf__ float *outDot,
  __ubuf__ float *repKUb, __ubuf__ float *kUb, __ubuf__ float *qUb) {
  Reg::MaskReg          mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float> k0a, k0b, k1a, k1b, k2a, k2b, k3a, k3b;
  Reg::RegTensor<float> k4a, k4b, k5a, k5b, k6a, k6b;
  Reg::RegTensor<float> qa, qb, acc;
  Reg::UnalignReg       uOut;
  __ubuf__ float       *dst = outDot;

#define LOAD_K(idx, ra, rb)                                       \
  do {                                                            \
    if constexpr ((idx) < R) {                                    \
      Reg::LoadAlign((ra), repKUb + (idx) * HD + 0U);             \
      Reg::LoadAlign((rb), repKUb + (idx) * HD + 64U);            \
    } else if constexpr ((idx) < R + 4U) {                        \
      Reg::LoadAlign((ra), kUb + ((idx) - R) * HD + 0U);          \
      Reg::LoadAlign((rb), kUb + ((idx) - R) * HD + 64U);         \
    }                                                             \
  } while (0)

  LOAD_K(0U, k0a, k0b);
  LOAD_K(1U, k1a, k1b);
  LOAD_K(2U, k2a, k2b);
  LOAD_K(3U, k3a, k3b);
  LOAD_K(4U, k4a, k4b);
  LOAD_K(5U, k5a, k5b);
  LOAD_K(6U, k6a, k6b);
#undef LOAD_K

#define EMIT_DOT(xa, xb, ya, yb)                 \
  do {                                           \
    Reg::Mul(acc, (xa), (ya), mAll);             \
    Reg::MulAddDst(acc, (xb), (yb), mAll);       \
    Reg::ReduceSum(acc, acc, mAll);              \
    Reg::StoreUnAlign(dst, acc, uOut, 1U);       \
  } while (0)

  // Strictly lower K.K dots
  EMIT_DOT(k1a, k1b, k0a, k0b);
  EMIT_DOT(k2a, k2b, k0a, k0b);
  EMIT_DOT(k2a, k2b, k1a, k1b);
  EMIT_DOT(k3a, k3b, k0a, k0b);
  EMIT_DOT(k3a, k3b, k1a, k1b);
  EMIT_DOT(k3a, k3b, k2a, k2b);
  if constexpr (R >= 1U) {
    EMIT_DOT(k4a, k4b, k0a, k0b);
    EMIT_DOT(k4a, k4b, k1a, k1b);
    EMIT_DOT(k4a, k4b, k2a, k2b);
    EMIT_DOT(k4a, k4b, k3a, k3b);
  }
  if constexpr (R >= 2U) {
    EMIT_DOT(k5a, k5b, k0a, k0b);
    EMIT_DOT(k5a, k5b, k1a, k1b);
    EMIT_DOT(k5a, k5b, k2a, k2b);
    EMIT_DOT(k5a, k5b, k3a, k3b);
    EMIT_DOT(k5a, k5b, k4a, k4b);
  }
  if constexpr (R >= 3U) {
    EMIT_DOT(k6a, k6b, k0a, k0b);
    EMIT_DOT(k6a, k6b, k1a, k1b);
    EMIT_DOT(k6a, k6b, k2a, k2b);
    EMIT_DOT(k6a, k6b, k3a, k3b);
    EMIT_DOT(k6a, k6b, k4a, k4b);
    EMIT_DOT(k6a, k6b, k5a, k5b);
  }

  // Causal Q.K dots for m = 0, 1, 2, 3 (j = 0 .. R + m)
#define EMIT_QK_ROW(mIdx)                                       \
  do {                                                          \
    Reg::LoadAlign(qa, qUb + (mIdx) * HD + 0U);                 \
    Reg::LoadAlign(qb, qUb + (mIdx) * HD + 64U);                \
    EMIT_DOT(qa, qb, k0a, k0b);                                 \
    if constexpr (R + (mIdx) >= 1U) EMIT_DOT(qa, qb, k1a, k1b); \
    if constexpr (R + (mIdx) >= 2U) EMIT_DOT(qa, qb, k2a, k2b); \
    if constexpr (R + (mIdx) >= 3U) EMIT_DOT(qa, qb, k3a, k3b); \
    if constexpr (R + (mIdx) >= 4U) EMIT_DOT(qa, qb, k4a, k4b); \
    if constexpr (R + (mIdx) >= 5U) EMIT_DOT(qa, qb, k5a, k5b); \
    if constexpr (R + (mIdx) >= 6U) EMIT_DOT(qa, qb, k6a, k6b); \
  } while (0)

  EMIT_QK_ROW(0U);
  EMIT_QK_ROW(1U);
  EMIT_QK_ROW(2U);
  EMIT_QK_ROW(3U);

#undef EMIT_QK_ROW
#undef EMIT_DOT
  Reg::StoreUnAlignPost(dst, uOut, 0U);
}

template <uint32_t R>
__simd_vf__ inline void vf_build_wy_m4_tpl(__ubuf__ bfloat16_t *xBf,
  __ubuf__ float *uF32, __ubuf__ float *repKUb, __ubuf__ float *kUb,
  __ubuf__ float *repVUb, __ubuf__ float *vUb, __ubuf__ float *qUb,
  __ubuf__ float *cwUb, __ubuf__ float *cuUb, __ubuf__ float *gUb) {
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float>      r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b;
  Reg::RegTensor<float>      r4a, r4b, r5a, r5b, r6a, r6b;
  Reg::RegTensor<float>      a0, a1, t0, t1;
  Reg::RegTensor<bfloat16_t> b0, b1;

#define LOAD_SRC(srcRep, srcVer, idx, ra, rb)                       \
  do {                                                              \
    if constexpr ((idx) < R) {                                      \
      Reg::LoadAlign((ra), (srcRep) + (idx) * HD + 0U);             \
      Reg::LoadAlign((rb), (srcRep) + (idx) * HD + 64U);            \
    } else if constexpr ((idx) < R + 4U) {                          \
      Reg::LoadAlign((ra), (srcVer) + ((idx) - R) * HD + 0U);       \
      Reg::LoadAlign((rb), (srcVer) + ((idx) - R) * HD + 64U);      \
    }                                                               \
  } while (0)

#define ACC_TERM(cArr, row, j, ra, rb)        \
  do {                                        \
    float cj = (cArr)[(row) * 8U + (j)];      \
    Reg::Muls(t0, (ra), cj, mAll);            \
    Reg::Muls(t1, (rb), cj, mAll);            \
    Reg::Add(a0, a0, t0, mAll);               \
    Reg::Add(a1, a1, t1, mAll);               \
  } while (0)

#define COMPUTE_ROW_ACC(cArr, row)                            \
  do {                                                        \
    float c0 = (cArr)[(row) * 8U + 0U];                       \
    Reg::Muls(a0, r0a, c0, mAll);                             \
    Reg::Muls(a1, r0b, c0, mAll);                             \
    if constexpr ((row) >= 1U) ACC_TERM(cArr, row, 1U, r1a, r1b); \
    if constexpr ((row) >= 2U) ACC_TERM(cArr, row, 2U, r2a, r2b); \
    if constexpr ((row) >= 3U) ACC_TERM(cArr, row, 3U, r3a, r3b); \
    if constexpr ((row) >= 4U) ACC_TERM(cArr, row, 4U, r4a, r4b); \
    if constexpr ((row) >= 5U) ACC_TERM(cArr, row, 5U, r5a, r5b); \
    if constexpr ((row) >= 6U) ACC_TERM(cArr, row, 6U, r6a, r6b); \
  } while (0)

#define EMIT_W_ROW(row)                                                                  \
  do {                                                                                   \
    if constexpr ((row) < R + 4U) {                                                      \
      COMPUTE_ROW_ACC(cwUb, row);                                                        \
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, a0, mAll);                               \
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, a1, mAll);                               \
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + (row) * HD + 0U, b0, mAll);  \
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + (row) * HD + 64U, b1, mAll); \
    }                                                                                    \
  } while (0)

#define EMIT_U_ROW(row)                                           \
  do {                                                            \
    if constexpr ((row) < R + 4U) {                               \
      COMPUTE_ROW_ACC(cuUb, row);                                 \
      Reg::StoreAlign(uF32 + (row) * HD + 0U, a0, mAll);          \
      Reg::StoreAlign(uF32 + (row) * HD + 64U, a1, mAll);         \
    }                                                             \
  } while (0)

  // 1. W[0..T-1]
  LOAD_SRC(repKUb, kUb, 0U, r0a, r0b);
  LOAD_SRC(repKUb, kUb, 1U, r1a, r1b);
  LOAD_SRC(repKUb, kUb, 2U, r2a, r2b);
  LOAD_SRC(repKUb, kUb, 3U, r3a, r3b);
  LOAD_SRC(repKUb, kUb, 4U, r4a, r4b);
  LOAD_SRC(repKUb, kUb, 5U, r5a, r5b);
  LOAD_SRC(repKUb, kUb, 6U, r6a, r6b);
  EMIT_W_ROW(0U);
  EMIT_W_ROW(1U);
  EMIT_W_ROW(2U);
  EMIT_W_ROW(3U);
  EMIT_W_ROW(4U);
  EMIT_W_ROW(5U);
  EMIT_W_ROW(6U);

  // 2. U[0..T-1]
  LOAD_SRC(repVUb, vUb, 0U, r0a, r0b);
  LOAD_SRC(repVUb, vUb, 1U, r1a, r1b);
  LOAD_SRC(repVUb, vUb, 2U, r2a, r2b);
  LOAD_SRC(repVUb, vUb, 3U, r3a, r3b);
  LOAD_SRC(repVUb, vUb, 4U, r4a, r4b);
  LOAD_SRC(repVUb, vUb, 5U, r5a, r5b);
  LOAD_SRC(repVUb, vUb, 6U, r6a, r6b);
  EMIT_U_ROW(0U);
  EMIT_U_ROW(1U);
  EMIT_U_ROW(2U);
  EMIT_U_ROW(3U);
  EMIT_U_ROW(4U);
  EMIT_U_ROW(5U);
  EMIT_U_ROW(6U);

#undef EMIT_U_ROW
#undef EMIT_W_ROW
#undef COMPUTE_ROW_ACC
#undef ACC_TERM
#undef LOAD_SRC

  // 3. Qsc[0..3] -> xBf rows 8..11
  for (uint32_t m = 0; m < 4U; ++m) {
    float gm = gUb[R + m];
    Reg::LoadAlign(a0, qUb + m * HD + 0U);
    Reg::LoadAlign(a1, qUb + m * HD + 64U);
    Reg::Muls(a0, a0, gm, mAll);
    Reg::Muls(a1, a1, gm, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b0, a0, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b1, a1, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + (8U + m) * HD + 0U, b0, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + (8U + m) * HD + 64U, b1, mAll);
  }
}

template <uint32_t R>
__simd_vf__ inline void vf_post_m1_m4_tpl(__ubuf__ bfloat16_t *delBf,
  __ubuf__ bfloat16_t *ktBf, __ubuf__ bfloat16_t *del2Bf,
  __ubuf__ bfloat16_t *kt2Bf, __ubuf__ bfloat16_t *oBf, __ubuf__ float *uF32,
  __ubuf__ float *yUb, __ubuf__ float *repKUb, __ubuf__ float *kUb,
  __ubuf__ float *rCommitUb, __ubuf__ float *rVerUb, __ubuf__ float *pMatUb) {
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float>      d0a, d0b, d1a, d1b, d2a, d2b, d3a, d3b;
  Reg::RegTensor<float>      d4a, d4b, d5a, d5b, d6a, d6b;
  Reg::RegTensor<float>      y0, y1, t0, t1;
  Reg::RegTensor<bfloat16_t> b0, b1;

#define COMPUTE_DEL(idx, da, db)                                                                      \
  do {                                                                                                \
    if constexpr ((idx) < R + 4U) {                                                                   \
      Reg::LoadAlign((da), uF32 + (idx) * HD + 0U);                                                   \
      Reg::LoadAlign((db), uF32 + (idx) * HD + 64U);                                                  \
      Reg::LoadAlign(y0, yUb + (idx) * HD + 0U);                                                      \
      Reg::LoadAlign(y1, yUb + (idx) * HD + 64U);                                                     \
      Reg::Sub((da), (da), y0, mAll);                                                                 \
      Reg::Sub((db), (db), y1, mAll);                                                                 \
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, (da), mAll);                                          \
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, (db), mAll);                                          \
      if constexpr (R == 0U || (idx) < R) {                                                           \
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(delBf + (idx) * HD + 0U, b0, mAll);  \
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(delBf + (idx) * HD + 64U, b1, mAll); \
      } else {                                                                                        \
        constexpr uint32_t mm = (idx) - R;                                                            \
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(del2Bf + mm * HD + 0U, b0, mAll);    \
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(del2Bf + mm * HD + 64U, b1, mAll);   \
      }                                                                                               \
    }                                                                                                 \
  } while (0)

  COMPUTE_DEL(0U, d0a, d0b);
  COMPUTE_DEL(1U, d1a, d1b);
  COMPUTE_DEL(2U, d2a, d2b);
  COMPUTE_DEL(3U, d3a, d3b);
  COMPUTE_DEL(4U, d4a, d4b);
  COMPUTE_DEL(5U, d5a, d5b);
  COMPUTE_DEL(6U, d6a, d6b);
#undef COMPUTE_DEL

#define ACC_O(mIdx, j, da, db)                      \
  do {                                              \
    if constexpr ((j) <= R + (mIdx)) {              \
      float pij = pMatUb[(mIdx) * 8U + (j)];        \
      Reg::Muls(t0, (da), pij, mAll);               \
      Reg::Muls(t1, (db), pij, mAll);               \
      Reg::Add(y0, y0, t0, mAll);                   \
      Reg::Add(y1, y1, t1, mAll);                   \
    }                                               \
  } while (0)

#define EMIT_O_ROW(mIdx)                                                                      \
  do {                                                                                        \
    Reg::LoadAlign(y0, yUb + (8U + (mIdx)) * HD + 0U);                                        \
    Reg::LoadAlign(y1, yUb + (8U + (mIdx)) * HD + 64U);                                       \
    ACC_O(mIdx, 0U, d0a, d0b);                                                                \
    ACC_O(mIdx, 1U, d1a, d1b);                                                                \
    ACC_O(mIdx, 2U, d2a, d2b);                                                                \
    ACC_O(mIdx, 3U, d3a, d3b);                                                                \
    ACC_O(mIdx, 4U, d4a, d4b);                                                                \
    ACC_O(mIdx, 5U, d5a, d5b);                                                                \
    ACC_O(mIdx, 6U, d6a, d6b);                                                                \
    Reg::Cast<bfloat16_t, float, kF322Bf>(b0, y0, mAll);                                      \
    Reg::Cast<bfloat16_t, float, kF322Bf>(b1, y1, mAll);                                      \
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(oBf + (mIdx) * HD + 0U, b0, mAll);  \
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(oBf + (mIdx) * HD + 64U, b1, mAll); \
  } while (0)

  EMIT_O_ROW(0U);
  EMIT_O_ROW(1U);
  EMIT_O_ROW(2U);
  EMIT_O_ROW(3U);
#undef EMIT_O_ROW
#undef ACC_O

  // K_tilde -> ktBf (and kt2Bf for R > 0)
  if constexpr (R == 0U) {
    for (uint32_t m = 0; m < 4U; ++m) {
      float rt = rVerUb[m];
      Reg::LoadAlign(y0, kUb + m * HD + 0U);
      Reg::LoadAlign(y1, kUb + m * HD + 64U);
      Reg::Muls(y0, y0, rt, mAll);
      Reg::Muls(y1, y1, rt, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, y0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, y1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + m * HD + 0U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + m * HD + 64U, b1, mAll);
    }
  } else {
    for (uint32_t j = 0; j < R; ++j) {
      float rt = rCommitUb[j];
      Reg::LoadAlign(y0, repKUb + j * HD + 0U);
      Reg::LoadAlign(y1, repKUb + j * HD + 64U);
      Reg::Muls(y0, y0, rt, mAll);
      Reg::Muls(y1, y1, rt, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, y0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, y1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + j * HD + 0U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + j * HD + 64U, b1, mAll);
    }
    for (uint32_t m = 0; m < 4U; ++m) {
      float rt = rVerUb[m];
      Reg::LoadAlign(y0, kUb + m * HD + 0U);
      Reg::LoadAlign(y1, kUb + m * HD + 64U);
      Reg::Muls(y0, y0, rt, mAll);
      Reg::Muls(y1, y1, rt, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, y0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, y1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(kt2Bf + m * HD + 0U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(kt2Bf + m * HD + 64U, b1, mAll);
    }
  }
}

// Fully unrolled scalar WY solver for M == 4, compile-time R in {0, 1, 2, 3}
template <uint32_t R>
__aicore__ inline void solve_wy_m4_tpl(const float *dec, const float *bet,
  __ubuf__ float *dotUb, __ubuf__ float *cwUb, __ubuf__ float *cuUb,
  __ubuf__ float *gUb, __ubuf__ float *rCommitUb, __ubuf__ float *rVerUb,
  __ubuf__ float *pMatUb, float &gCommitOut, float &rVerTotalOut) {
  constexpr uint32_t T      = R + 4U;
  constexpr uint32_t kkCnt  = (T * (T - 1U)) / 2U;
  float G[T];
  float rMat[T][T];
  float A[T][T];
  float L[T][T];

  G[0] = dec[0];
#pragma unroll
  for (uint32_t t = 1U; t < T; ++t) {
    G[t] = G[t - 1U] * dec[t];
  }

#pragma unroll
  for (uint32_t t = 0; t < T; ++t) {
    rMat[t][t] = 1.0F;
#pragma unroll
    for (int32_t j = static_cast<int32_t>(t) - 1; j >= 0; --j) {
      rMat[t][j] = rMat[t][j + 1] * dec[j + 1];
    }
  }

  uint32_t kkIdx = 0U;
#pragma unroll
  for (uint32_t t = 1U; t < T; ++t) {
#pragma unroll
    for (uint32_t j = 0; j < t; ++j) {
      A[t][j] = bet[t] * rMat[t][j] * dotUb[kkIdx++];
    }
  }

#pragma unroll
  for (uint32_t i = 0; i < T; ++i) {
    L[i][i] = 1.0F;
#pragma unroll
    for (uint32_t j = 0; j < i; ++j) {
      float sum = 0.0F;
#pragma unroll
      for (uint32_t m = j; m < i; ++m) {
        sum += A[i][m] * L[m][j];
      }
      L[i][j] = -sum;
    }
  }

#pragma unroll
  for (uint32_t t = 0; t < T; ++t) {
    gUb[t] = G[t];
#pragma unroll
    for (uint32_t j = 0; j <= t; ++j) {
      float lb         = L[t][j] * bet[j];
      cuUb[t * 8U + j] = lb;
      cwUb[t * 8U + j] = lb * G[j];
    }
  }

  if constexpr (R == 0U) {
    gCommitOut   = G[3U];
    rVerTotalOut = G[3U];
#pragma unroll
    for (uint32_t m = 0; m < 4U; ++m) {
      rVerUb[m] = rMat[3U][m];
    }
  } else {
    gCommitOut   = G[R - 1U];
    rVerTotalOut = rMat[T - 1U][R - 1U];
#pragma unroll
    for (uint32_t j = 0; j < R; ++j) {
      rCommitUb[j] = rMat[R - 1U][j];
    }
#pragma unroll
    for (uint32_t m = 0; m < 4U; ++m) {
      rVerUb[m] = rMat[T - 1U][R + m];
    }
  }

  uint32_t qkIdx = kkCnt;
#pragma unroll
  for (uint32_t m = 0; m < 4U; ++m) {
    const uint32_t t = R + m;
#pragma unroll
    for (uint32_t j = 0; j <= t; ++j) {
      pMatUb[m * 8U + j] = rMat[t][j] * dotUb[qkIdx++];
    }
  }
}

// ---------------------------------------------------------------------------
// GENERAL WY VECTOR FUNCTIONS (Any M != 4 or r + M > 8)
// ---------------------------------------------------------------------------

__simd_vf__ inline void vf_dot_general(__ubuf__ float *kkDot,
  __ubuf__ float *qkDot, __ubuf__ float *allKUb, __ubuf__ float *qUb,
  uint32_t r, uint32_t M, bool computeOut) {
  const uint32_t        T    = r + M;
  Reg::MaskReg          mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float> a0, a1, b0, b1, acc;
  Reg::UnalignReg       uOut;

  __ubuf__ float *dst = kkDot;
  for (uint32_t i = 1U; i < T; ++i) {
    Reg::LoadAlign(a0, allKUb + i * 128U);
    Reg::LoadAlign(a1, allKUb + i * 128U + 64U);
    for (uint32_t j = 0; j < i; ++j) {
      Reg::LoadAlign(b0, allKUb + j * 128U);
      Reg::LoadAlign(b1, allKUb + j * 128U + 64U);
      Reg::Mul(acc, a0, b0, mAll);
      Reg::MulAddDst(acc, a1, b1, mAll);
      Reg::ReduceSum(acc, acc, mAll);
      Reg::StoreUnAlign(dst, acc, uOut, 1U);
    }
  }
  Reg::StoreUnAlignPost(dst, uOut, 0U);

  if (computeOut) {
    Reg::UnalignReg uQ;
    __ubuf__ float *dstQ = qkDot;
    for (uint32_t m = 0; m < M; ++m) {
      Reg::LoadAlign(a0, qUb + m * 128U);
      Reg::LoadAlign(a1, qUb + m * 128U + 64U);
      const uint32_t lim = r + m + 1U;
      for (uint32_t j = 0; j < lim; ++j) {
        Reg::LoadAlign(b0, allKUb + j * 128U);
        Reg::LoadAlign(b1, allKUb + j * 128U + 64U);
        Reg::Mul(acc, a0, b0, mAll);
        Reg::MulAddDst(acc, a1, b1, mAll);
        Reg::ReduceSum(acc, acc, mAll);
        Reg::StoreUnAlign(dstQ, acc, uQ, 1U);
      }
    }
    Reg::StoreUnAlignPost(dstQ, uQ, 0U);
  }
}

__simd_vf__ inline void vf_build_wy_general(__ubuf__ bfloat16_t *xBf,
  __ubuf__ float *uF32, __ubuf__ float *allKUb, __ubuf__ float *allVUb,
  __ubuf__ float *qUb, __ubuf__ float *cwUb, __ubuf__ float *cuUb,
  __ubuf__ float *gUb, uint32_t r, uint32_t M, bool computeOut) {
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  const uint32_t             T    = r + M;
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float>      acc0, acc1, r0, r1, t0, t1;
  Reg::RegTensor<bfloat16_t> b0, b1;

  for (uint32_t t = 0; t < T; ++t) {
    Reg::LoadAlign(r0, allKUb);
    Reg::LoadAlign(r1, allKUb + 64U);
    float c = cwUb[t * 8U + 0U];
    Reg::Muls(acc0, r0, c, mAll);
    Reg::Muls(acc1, r1, c, mAll);
    for (uint32_t j = 1U; j <= t; ++j) {
      c = cwUb[t * 8U + j];
      Reg::LoadAlign(r0, allKUb + j * 128U);
      Reg::LoadAlign(r1, allKUb + j * 128U + 64U);
      Reg::Muls(t0, r0, c, mAll);
      Reg::Muls(t1, r1, c, mAll);
      Reg::Add(acc0, acc0, t0, mAll);
      Reg::Add(acc1, acc1, t1, mAll);
    }
    Reg::Cast<bfloat16_t, float, kF322Bf>(b0, acc0, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b1, acc1, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + t * 128U, b0, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + t * 128U + 64U, b1, mAll);

    Reg::LoadAlign(r0, allVUb);
    Reg::LoadAlign(r1, allVUb + 64U);
    c = cuUb[t * 8U + 0U];
    Reg::Muls(acc0, r0, c, mAll);
    Reg::Muls(acc1, r1, c, mAll);
    for (uint32_t j = 1U; j <= t; ++j) {
      c = cuUb[t * 8U + j];
      Reg::LoadAlign(r0, allVUb + j * 128U);
      Reg::LoadAlign(r1, allVUb + j * 128U + 64U);
      Reg::Muls(t0, r0, c, mAll);
      Reg::Muls(t1, r1, c, mAll);
      Reg::Add(acc0, acc0, t0, mAll);
      Reg::Add(acc1, acc1, t1, mAll);
    }
    Reg::StoreAlign(uF32 + t * 128U, acc0, mAll);
    Reg::StoreAlign(uF32 + t * 128U + 64U, acc1, mAll);
  }

  if (computeOut) {
    for (uint32_t m = 0; m < M; ++m) {
      float gm = gUb[r + m];
      Reg::LoadAlign(r0, qUb + m * 128U);
      Reg::LoadAlign(r1, qUb + m * 128U + 64U);
      Reg::Muls(acc0, r0, gm, mAll);
      Reg::Muls(acc1, r1, gm, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, acc0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, acc1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + (8U + m) * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(xBf + (8U + m) * 128U + 64U, b1, mAll);
    }
  }
}

__simd_vf__ inline void vf_post_m1_general(__ubuf__ float *delF32,
  __ubuf__ bfloat16_t *delBf, __ubuf__ bfloat16_t *ktBf,
  __ubuf__ bfloat16_t *del2Bf, __ubuf__ bfloat16_t *kt2Bf,
  __ubuf__ bfloat16_t *oBf, __ubuf__ float *uF32, __ubuf__ float *yUb,
  __ubuf__ float *allKUb, __ubuf__ float *rCommitUb, __ubuf__ float *rVerUb,
  __ubuf__ float *pMatUb, uint32_t r, uint32_t M, bool computeOut) {
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
  const uint32_t             T    = r + M;
  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<float>      u0, u1, y0, y1, d0, d1, t0, t1;
  Reg::RegTensor<bfloat16_t> b0, b1;

  for (uint32_t t = 0; t < T; ++t) {
    Reg::LoadAlign(u0, uF32 + t * 128U);
    Reg::LoadAlign(u1, uF32 + t * 128U + 64U);
    Reg::LoadAlign(y0, yUb + t * 128U);
    Reg::LoadAlign(y1, yUb + t * 128U + 64U);
    Reg::Sub(d0, u0, y0, mAll);
    Reg::Sub(d1, u1, y1, mAll);
    Reg::StoreAlign(delF32 + t * 128U, d0, mAll);
    Reg::StoreAlign(delF32 + t * 128U + 64U, d1, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b0, d0, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b1, d1, mAll);

    if (r == 0U) {
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(delBf + t * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(delBf + t * 128U + 64U, b1, mAll);
      float rt = rVerUb[t];
      Reg::LoadAlign(u0, allKUb + t * 128U);
      Reg::LoadAlign(u1, allKUb + t * 128U + 64U);
      Reg::Muls(u0, u0, rt, mAll);
      Reg::Muls(u1, u1, rt, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, u0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, u1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + t * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + t * 128U + 64U, b1, mAll);
    } else if (t < r) {
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(delBf + t * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(delBf + t * 128U + 64U, b1, mAll);
      float rt = rCommitUb[t];
      Reg::LoadAlign(u0, allKUb + t * 128U);
      Reg::LoadAlign(u1, allKUb + t * 128U + 64U);
      Reg::Muls(u0, u0, rt, mAll);
      Reg::Muls(u1, u1, rt, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, u0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, u1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + t * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(ktBf + t * 128U + 64U, b1, mAll);
    } else {
      const uint32_t m = t - r;
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(del2Bf + m * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(del2Bf + m * 128U + 64U, b1, mAll);
      float rt = rVerUb[m];
      Reg::LoadAlign(u0, allKUb + t * 128U);
      Reg::LoadAlign(u1, allKUb + t * 128U + 64U);
      Reg::Muls(u0, u0, rt, mAll);
      Reg::Muls(u1, u1, rt, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, u0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, u1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(kt2Bf + m * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(kt2Bf + m * 128U + 64U, b1, mAll);
    }
  }

  if (computeOut) {
    asc_mem_bar(VST_VLD);
    for (uint32_t m = 0; m < M; ++m) {
      Reg::LoadAlign(y0, yUb + (8U + m) * 128U);
      Reg::LoadAlign(y1, yUb + (8U + m) * 128U + 64U);
      const uint32_t lim = r + m + 1U;
      for (uint32_t j = 0; j < lim; ++j) {
        float pij = pMatUb[m * 8U + j];
        Reg::LoadAlign(d0, delF32 + j * 128U);
        Reg::LoadAlign(d1, delF32 + j * 128U + 64U);
        Reg::Muls(t0, d0, pij, mAll);
        Reg::Muls(t1, d1, pij, mAll);
        Reg::Add(y0, y0, t0, mAll);
        Reg::Add(y1, y1, t1, mAll);
      }
      Reg::Cast<bfloat16_t, float, kF322Bf>(b0, y0, mAll);
      Reg::Cast<bfloat16_t, float, kF322Bf>(b1, y1, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(oBf + m * 128U, b0, mAll);
      Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(oBf + m * 128U + 64U, b1, mAll);
    }
  }
}

__simd_vf__ inline void vf_update_state_128x128(
  __ubuf__ bfloat16_t *sOut, __ubuf__ bfloat16_t *sIn, __ubuf__ float *dsF32,
  float gTotal) {
  static constexpr Reg::CastTrait kBf2F32 = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
  static constexpr Reg::CastTrait kF322Bf = {Reg::RegLayout::ZERO,
    Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

  Reg::MaskReg               mAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
  Reg::RegTensor<bfloat16_t> b0, b1, b2, b3;
  Reg::RegTensor<float>      s0, s1, s2, s3, d0, d1, d2, d3;

  for (uint32_t i = 0; i < HEAD_N; i += 256U) {
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b0, sIn + i + 0U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b1, sIn + i + 64U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b2, sIn + i + 128U);
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(b3, sIn + i + 192U);
    Reg::LoadAlign(d0, dsF32 + i + 0U);
    Reg::LoadAlign(d1, dsF32 + i + 64U);
    Reg::LoadAlign(d2, dsF32 + i + 128U);
    Reg::LoadAlign(d3, dsF32 + i + 192U);
    Reg::Cast<float, bfloat16_t, kBf2F32>(s0, b0, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(s1, b1, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(s2, b2, mAll);
    Reg::Cast<float, bfloat16_t, kBf2F32>(s3, b3, mAll);
    Reg::Muls(s0, s0, gTotal, mAll);
    Reg::Muls(s1, s1, gTotal, mAll);
    Reg::Muls(s2, s2, gTotal, mAll);
    Reg::Muls(s3, s3, gTotal, mAll);
    Reg::Add(s0, s0, d0, mAll);
    Reg::Add(s1, s1, d1, mAll);
    Reg::Add(s2, s2, d2, mAll);
    Reg::Add(s3, s3, d3, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b0, s0, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b1, s1, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b2, s2, mAll);
    Reg::Cast<bfloat16_t, float, kF322Bf>(b3, s3, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + i + 0U, b0, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + i + 64U, b1, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + i + 128U, b2, mAll);
    Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(sOut + i + 192U, b3, mAll);
  }
}

__aicore__ inline void aiv_copy_16x128_ub2l1(
  __cbuf__ bfloat16_t *dst_l1, __ubuf__ bfloat16_t *src_ub) {
  for (uint32_t c = 0; c < 8U; ++c) {
    asc_copy_ub2l1(dst_l1 + c * 256U, src_ub + c * 16U, 16, 1, 7, 0);
  }
}

__aicore__ inline void aiv_copy_128x128_ub2l1(
  __cbuf__ bfloat16_t *dst_l1, __ubuf__ bfloat16_t *src_ub) {
  for (uint32_t c = 0; c < 8U; ++c) {
    asc_copy_ub2l1(dst_l1 + c * 2048U, src_ub + c * 16U, 128, 1, 7, 0);
  }
}

__aicore__ inline void solve_wy_scalars(uint32_t r, uint32_t M, const float *dec,
  const float *bet, __ubuf__ float *kkDotUb, __ubuf__ float *qkDotUb,
  __ubuf__ float *cwUb, __ubuf__ float *cuUb, __ubuf__ float *gUb,
  __ubuf__ float *rCommitUb, __ubuf__ float *rVerUb, __ubuf__ float *pMatUb,
  bool computeOut, float &gCommitOut, float &rVerTotalOut) {
  const uint32_t T = r + M;
  float G[MAX_T];
  float rMat[MAX_T][MAX_T];
  float A[MAX_T][MAX_T];
  float L[MAX_T][MAX_T];

  G[0] = dec[0];
  for (uint32_t t = 1U; t < T; ++t) {
    G[t] = G[t - 1U] * dec[t];
  }
  for (uint32_t t = 0; t < T; ++t) {
    rMat[t][t] = 1.0F;
    for (int32_t j = static_cast<int32_t>(t) - 1; j >= 0; --j) {
      rMat[t][j] = rMat[t][j + 1] * dec[j + 1];
    }
  }
  uint32_t kkIdx = 0U;
  for (uint32_t t = 1U; t < T; ++t) {
    for (uint32_t j = 0; j < t; ++j) {
      A[t][j] = bet[t] * rMat[t][j] * kkDotUb[kkIdx++];
    }
  }
  for (uint32_t i = 0; i < T; ++i) {
    L[i][i] = 1.0F;
    for (uint32_t j = 0; j < i; ++j) {
      float sum = 0.0F;
      for (uint32_t m = j; m < i; ++m) {
        sum += A[i][m] * L[m][j];
      }
      L[i][j] = -sum;
    }
  }
  for (uint32_t t = 0; t < T; ++t) {
    gUb[t] = G[t];
    for (uint32_t j = 0; j <= t; ++j) {
      float lb         = L[t][j] * bet[j];
      cuUb[t * 8U + j] = lb;
      cwUb[t * 8U + j] = lb * G[j];
    }
  }
  if (r == 0U) {
    gCommitOut   = G[T - 1U];
    rVerTotalOut = G[T - 1U];
    for (uint32_t t = 0; t < T; ++t) {
      rVerUb[t] = rMat[T - 1U][t];
    }
  } else {
    gCommitOut   = G[r - 1U];
    rVerTotalOut = rMat[T - 1U][r - 1U];
    for (uint32_t j = 0; j < r; ++j) {
      rCommitUb[j] = rMat[r - 1U][j];
    }
    for (uint32_t m = 0; m < M; ++m) {
      rVerUb[m] = rMat[T - 1U][r + m];
    }
  }
  if (computeOut) {
    uint32_t qkIdx = 0U;
    for (uint32_t m = 0; m < M; ++m) {
      const uint32_t t = r + m;
      for (uint32_t j = 0; j <= t; ++j) {
        pMatUb[m * 8U + j] = rMat[t][j] * qkDotUb[qkIdx++];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Task Decoding: Paired Same-Slot Mapping (eliminates r0 != r1 lockstep stall!)
// ---------------------------------------------------------------------------
// When paired == true (all even nk >= 2):
//   Pair index p = taskStart + k maps to:
//     AIV0 (sub=0): hk = hkHalf,            d = grp % D
//     AIV1 (sub=1): hk = hkHalf + nk / 2,   d = grp % D  (EXACT SAME d -> r0 == r1 ALWAYS!)
// When paired == false (odd nk fallback):
//   Linear split [taskStart, mid) for AIV0 and [mid, taskEnd) for AIV1.
__aicore__ inline void decode_iter(bool paired, uint32_t k, uint32_t sub,
  uint32_t taskStart, uint32_t mid, uint32_t gqa, uint32_t nk, uint32_t D,
  const int32_t *inSlotArr, __gm__ int32_t *inSlotGm, const int32_t *repCntArr,
  __gm__ int32_t *repCntGm, uint32_t &d, uint32_t &hk, uint32_t &hv,
  int32_t &inSl, uint32_t &repCnt) {
  if (paired) {
    const uint32_t p   = taskStart + k;
    const uint32_t grp = p / gqa;
    const uint32_t g   = p % gqa;
    const uint32_t hk0 = grp / D;
    d                  = grp % D;
    hk                 = hk0 + sub * (nk >> 1U);
    hv                 = hk * gqa + g;
  } else {
    const uint32_t t   = ((sub == 0U) ? taskStart : mid) + k;
    const uint32_t grp = t / gqa;
    const uint32_t g   = t % gqa;
    hk                 = grp / D;
    d                  = grp % D;
    hv                 = hk * gqa + g;
  }
  inSl               = (d < MAX_D) ? inSlotArr[d] : inSlotGm[d];
  const int32_t rRaw = (d < MAX_D) ? repCntArr[d] : repCntGm[d];
  repCnt             = (rRaw > 0) ? static_cast<uint32_t>(rRaw) : 0U;
}

// ---------------------------------------------------------------------------
// AIC Cube Helpers
// ---------------------------------------------------------------------------

__aicore__ inline void aic_load_s0_gm2l1(
  __cbuf__ bfloat16_t *s_l1, __gm__ bfloat16_t *stateGm, uint32_t inSlot,
  uint32_t nv, uint32_t hv, uint32_t sub) {
  const uint64_t stBase = (static_cast<uint64_t>(inSlot) * nv + hv) * HEAD_N;
  const event_t  ev     = (sub == 0U) ? EVENT_ID0 : EVENT_ID1;
  asc_sync_wait(PIPE_MTE1, PIPE_MTE2, ev);
  asc_copy_gm2l1_nd2nz(s_l1, stateGm + stBase,
    static_cast<uint64_t>(HD) * sizeof(bfloat16_t),
    static_cast<asc_load_l2_cache_mode>(0), HD, HD, 0, false);
  asc_sync_notify(PIPE_MTE2, PIPE_MTE1, ev);
}

__aicore__ inline void aic_issue_prefetch(bool paired, uint32_t kIdx,
  uint32_t sub, uint32_t nSub, uint32_t taskStart, uint32_t mid, uint32_t gqa,
  uint32_t nk, uint32_t D, uint32_t nv, const int32_t *inSlotArr,
  __gm__ int32_t *inSlotGm, const int32_t *repCntArr, __gm__ int32_t *repCntGm,
  __cbuf__ bfloat16_t *s_l1_sub, __gm__ bfloat16_t *stateGm) {
  if (kIdx >= nSub) {
    return;
  }
  uint32_t d, hk, hv, repCnt;
  int32_t  inSl;
  decode_iter(paired, kIdx, sub, taskStart, mid, gqa, nk, D,
    inSlotArr, inSlotGm, repCntArr, repCntGm, d, hk, hv, inSl, repCnt);
  if (inSl >= 0) {
    aic_load_s0_gm2l1(s_l1_sub, stateGm, static_cast<uint32_t>(inSl), nv, hv, sub);
  }
}

__aicore__ inline void aic_exec_m1(__cbuf__ bfloat16_t *s_l1,
  __cbuf__ bfloat16_t *x_l1, __ca__ bfloat16_t *l0a, __cb__ bfloat16_t *l0b,
  __cc__ float *y_l0c, __ubuf__ float *y_ub, uint32_t sub, bool waitSFromGm,
  bool notifySFree) {
  const uint64_t sOff = static_cast<uint64_t>(sub) * kSyncSubOff;
  const event_t  evS  = (sub == 0U) ? EVENT_ID0 : EVENT_ID1;

  asc_sync_intra_wait(PIPE_MTE1, kSyncM1Req + sOff);
  if (waitSFromGm) {
    asc_sync_wait(PIPE_MTE2, PIPE_MTE1, evS);
  }
  asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
  asc_copy_l12l0a(l0a, x_l1, 0, 0, 1, 8, 1, 1);
  asc_copy_l12l0b(l0b, s_l1, 0, 0, 8, 8, 8, 8);
  asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
  if (notifySFree) {
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, evS);
  }

  asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
  asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
  asc_mmad(y_l0c, l0a, l0b, 16, 128, 128, static_cast<asc_unit_flag_mode>(0),
    true, false, true);
  asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
  asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID0);

  asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID0);
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2ub(y_ub, y_l0c, 128, 16, 128, 16, static_cast<int8_t>(sub),
    static_cast<asc_dual_dst_mode>(0), static_cast<asc_unit_flag_mode>(0),
    static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), false,
    true, false, false);
  asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);
  asc_sync_intra_arrive(PIPE_FIX, kSyncM1Done + sOff);
}

__aicore__ inline void aic_exec_m2(__cbuf__ bfloat16_t *del_l1,
  __cbuf__ bfloat16_t *kt_l1, __ca__ bfloat16_t *l0a, __cb__ bfloat16_t *l0b,
  __cc__ float *ds_l0c, __ubuf__ float *ds_ub, uint32_t sub,
  bool waitM2Req, bool waitDsFree, uint64_t doneSyncId) {
  const uint64_t sOff = static_cast<uint64_t>(sub) * kSyncSubOff;

  if (waitM2Req) {
    asc_sync_intra_wait(PIPE_MTE1, kSyncM2Req + sOff);
  }
  asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
  asc_copy_l12l0a_transpose(l0a, del_l1, 0, 0, 1, 8, 1, 1);
  asc_copy_l12l0b_transpose(l0b, kt_l1, 0, 0, 1, 8, 1, 1);
  asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);

  asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
  asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID1);
  asc_mmad(ds_l0c, l0a, l0b, 128, 16, 128, static_cast<asc_unit_flag_mode>(0),
    true, false, true);
  asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
  asc_sync_notify(PIPE_M, PIPE_FIX, EVENT_ID1);

  asc_sync_wait(PIPE_M, PIPE_FIX, EVENT_ID1);
  if (waitDsFree) {
    asc_sync_intra_wait(PIPE_FIX, kSyncDsFree + sOff);
  }
  asc_set_l0c_copy_nz_para(1, 0, 0);
  asc_copy_l0c2ub(ds_ub, ds_l0c, 128, 128, 128, 128, static_cast<int8_t>(sub),
    static_cast<asc_dual_dst_mode>(0), static_cast<asc_unit_flag_mode>(0),
    static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), false,
    true, false, false);
  asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID1);
  asc_sync_intra_arrive(PIPE_FIX, doneSyncId + sOff);
}

__aicore__ inline bool aiv_prefetch_iter(bool paired, uint32_t kIdx,
  uint32_t nSub, uint32_t sub, uint32_t taskStart, uint32_t mid, uint32_t gqa,
  uint32_t nk, uint32_t D, uint32_t nv, const int32_t *inSlotArr,
  __gm__ int32_t *inSlotGm, const int32_t *repCntArr, __gm__ int32_t *repCntGm,
  __gm__ bfloat16_t *stateGm, __ubuf__ bfloat16_t *dstUb) {
  if (kIdx >= nSub) {
    return false;
  }
  uint32_t d, hk, hv, repCnt;
  int32_t  inSl;
  decode_iter(paired, kIdx, sub, taskStart, mid, gqa, nk, D,
    inSlotArr, inSlotGm, repCntArr, repCntGm, d, hk, hv, inSl, repCnt);
  if (inSl < 0) {
    return false;
  }
  const uint64_t stBase = (static_cast<uint64_t>(inSl) * nv + hv) * HEAD_N;
  asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(dstUb),
    reinterpret_cast<__gm__ uint8_t *>(stateGm + stBase), 1,
    static_cast<uint32_t>(HEAD_N * sizeof(bfloat16_t)), 0, 0, false,
    static_cast<asc_load_l2_cache_mode>(0), 0, 0);
  return true;
}

// Helper: execute templated M == 4, R in {0, 1, 2, 3} fast path cleanly on AIV!
template <uint32_t R>
__aicore__ inline void aiv_exec_m4_fast(
  uint32_t d, uint32_t hv, uint32_t inSlot, uint32_t outSlot, uint32_t sid,
  uint32_t nv, uint32_t repMax, uint32_t repBufSlots, uint32_t rowBytes,
  uint64_t outStrideBytes, int32_t curBuf, bool hasCur, bool &sOutBusy,
  bool &repOutBusy, bool *bufBusy, bool *bufVBusy, uint32_t &dirtyXRows,
  uint32_t &dirtyDelRow, const float *allDec, const float *allBet,
  const float *decTask, const float *betTask, __ubuf__ bfloat16_t *curS0, __ubuf__ bfloat16_t *sOutUb,
  __ubuf__ float *dsUb, __ubuf__ float *yUb, __ubuf__ bfloat16_t *xBf,
  __ubuf__ bfloat16_t *delBf, __ubuf__ bfloat16_t *ktBf,
  __ubuf__ bfloat16_t *del2Bf, __ubuf__ bfloat16_t *kt2Bf,
  __ubuf__ float *qUb, __ubuf__ float *kUb, __ubuf__ float *vUb,
  __ubuf__ float *repKUb, __ubuf__ float *repVUb, __ubuf__ float *uUb,
  __ubuf__ bfloat16_t *oBfUb, __ubuf__ bfloat16_t *repOutUb,
  __ubuf__ float *cwUb, __ubuf__ float *cuUb, __ubuf__ float *pMatUb,
  __ubuf__ float *gUb, __ubuf__ float *rCommitUb, __ubuf__ float *rVerUb,
  __ubuf__ float *kkDotUb, __cbuf__ bfloat16_t *x_l1,
  __cbuf__ bfloat16_t *del_l1, __cbuf__ bfloat16_t *kt_l1,
  __cbuf__ bfloat16_t *del2_l1, __cbuf__ bfloat16_t *kt2_l1,
  __gm__ bfloat16_t *stateGm, __gm__ bfloat16_t *replayGm,
  __gm__ bfloat16_t *outGm) {
  constexpr uint32_t T      = R + 4U;
  constexpr uint32_t curDel = (R == 0U) ? 4U : R;

  // 1. Register-resident dot products + unrolled WY scalar solve
  asc_sync_pipe(PIPE_V);
  vf_dot_m4_tpl<R>(kkDotUb, repKUb, kUb, qUb);
  asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
  asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

  float gCommit = 1.0F, rVerTot = 1.0F;
  solve_wy_m4_tpl<R>(allDec, allBet, kkDotUb, cwUb, cuUb, gUb, rCommitUb,
    rVerUb, pMatUb, gCommit, rVerTot);
  asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
  asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);

  // 2. Register-resident X[16, 128] & U[T, 128] -> trigger AIC Matmul #1 IMMEDIATELY!
  if (dirtyXRows > T) {
    vf_zero_bf16(xBf + T * HD, (dirtyXRows - T) * HD);
  }
  vf_build_wy_m4_tpl<R>(xBf, uUb, repKUb, kUb, repVUb, vUb, qUb, cwUb, cuUb, gUb);
  dirtyXRows = T;

  asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
  asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
  aiv_copy_16x128_ub2l1(x_l1, xBf);
  asc_sync_intra_arrive(PIPE_MTE3, kSyncM1Req);

  // 3. HIDDEN BEHIND AIC MATMUL #1: Pack replay_buf entries (zero critical-path cost!)
  if (repOutBusy) {
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    repOutBusy = false;
  }
  vf_pack_replay_kv(repOutUb, kUb, vUb, repMax);
  __ubuf__ float *repOutF32 = reinterpret_cast<__ubuf__ float *>(repOutUb);
#pragma unroll
  for (uint32_t m = 0; m < 3U; ++m) {
    repOutF32[m * (REP_STRIDE / 2U) + 128U] = decTask[m];
    repOutF32[m * (REP_STRIDE / 2U) + 129U] = betTask[m];
  }

  // 4. Wait for AIC Matmul #1 result Y -> register-resident Delta, O, K_tilde!
  asc_sync_intra_wait(PIPE_V, kSyncM1Done);
  if (dirtyDelRow > curDel) {
    vf_zero_bf16(delBf + curDel * HD, (dirtyDelRow - curDel) * HD);
    vf_zero_bf16(ktBf + curDel * HD, (dirtyDelRow - curDel) * HD);
  }
  vf_post_m1_m4_tpl<R>(delBf, ktBf, del2Bf, kt2Bf, oBfUb, uUb, yUb, repKUb,
    kUb, rCommitUb, rVerUb, pMatUb);
  dirtyDelRow = curDel;

  asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
  asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
  aiv_copy_16x128_ub2l1(del_l1, delBf);
  aiv_copy_16x128_ub2l1(kt_l1, ktBf);
  if constexpr (R > 0U) {
    aiv_copy_16x128_ub2l1(del2_l1, del2Bf);
    aiv_copy_16x128_ub2l1(kt2_l1, kt2Bf);
  }
  asc_sync_intra_arrive(PIPE_MTE3, kSyncM2Req);

  // 5. HIDDEN BEHIND AIC MATMUL #2: Write O -> GM AND replay_buf -> GM!
  asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
  asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
  asc_copy_ub2gm_align(
    reinterpret_cast<__gm__ uint8_t *>(
      outGm + static_cast<uint64_t>((d * 4U) * nv + hv) * HD),
    reinterpret_cast<__ubuf__ uint8_t *>(oBfUb), 4U, rowBytes,
    static_cast<asc_store_l2_cache_mode>(0), outStrideBytes, rowBytes);
  const uint64_t repBase =
    (static_cast<uint64_t>(sid) * nv + hv) * repBufSlots * REP_STRIDE;
  asc_copy_ub2gm(replayGm + repBase, repOutUb,
    repMax * REP_STRIDE * sizeof(bfloat16_t));
  asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
  asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
  repOutBusy = true;

  // 6. State update(s) & async writeback
  if (hasCur) {
    asc_sync_wait(PIPE_MTE2, PIPE_V, (curBuf == 0) ? EVENT_ID2 : EVENT_ID3);
  }
  if (sOutBusy) {
    asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
    sOutBusy = false;
  }

  if constexpr (R == 0U) {
    asc_sync_intra_wait(PIPE_V, kSyncM2aDone);
    vf_update_state_128x128(sOutUb, curS0, dsUb, gCommit);
    asc_sync_notify(PIPE_V, PIPE_MTE2, (curBuf == 0) ? EVENT_ID5 : EVENT_ID6);
    bufVBusy[curBuf] = true;

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    const uint64_t outBase = (static_cast<uint64_t>(outSlot) * nv + hv) * HEAD_N;
    asc_copy_ub2gm(stateGm + outBase, sOutUb, HEAD_N * sizeof(bfloat16_t));
    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
    sOutBusy = true;
  } else {
    asc_sync_intra_wait(PIPE_V, kSyncM2aDone);
    vf_update_state_128x128(sOutUb, curS0, dsUb, gCommit);
    asc_sync_intra_arrive(PIPE_V, kSyncDsFree);

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    const uint64_t inBase = (static_cast<uint64_t>(inSlot) * nv + hv) * HEAD_N;
    asc_copy_ub2gm(stateGm + inBase, sOutUb, HEAD_N * sizeof(bfloat16_t));

    asc_sync_intra_wait(PIPE_V, kSyncM2bDone);
    vf_update_state_128x128(curS0, sOutUb, dsUb, rVerTot);

    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
    const uint64_t outBase = (static_cast<uint64_t>(outSlot) * nv + hv) * HEAD_N;
    asc_copy_ub2gm(stateGm + outBase, curS0, HEAD_N * sizeof(bfloat16_t));

    asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
    sOutBusy = true;
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, (curBuf == 0) ? EVENT_ID5 : EVENT_ID6);
    bufBusy[curBuf] = true;
  }
}

} // namespace

extern "C" __global__ __aicore__ void gdn_verify_fused950(GM_ADDR mixed_qkv,
  GM_ADDR ba, GM_ADDR neg_exp_a, GM_ADDR dt_bias, GM_ADDR state,
  GM_ADDR replay_buf, GM_ADDR in_slots, GM_ADDR out_slots,
  GM_ADDR replay_counts, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(GdnVerifyFused950TilingData);
  GET_TILING_DATA(td, tiling);

  const uint32_t D       = td.D;
  const uint32_t M       = td.M;
  const uint32_t nk      = td.nk;
  const uint32_t nv      = td.nv;
  const uint32_t qkv_dim = td.qkv_dim;
  const uint32_t bSlots  = td.b_slots;
  const uint32_t bdim    = td.block_dim;
  const float    scale   = td.scale;
  const float    eps     = td.eps;
  const uint32_t gqa         = nv / nk;
  const uint32_t repMax      = (M > 1U) ? (M - 1U) : 1U;
  const uint32_t repBufSlots = (td.rep_buf_slots > 0U) ? td.rep_buf_slots : repMax;

  const uint32_t aicId = static_cast<uint32_t>(get_block_idx());
  if (aicId >= bdim) {
    return;
  }

  // Paired Same-Slot assignment when nk is even:
  //   AIV0 & AIV1 ALWAYS process the exact same slot d at step k -> r0 == r1 100%!
  const bool     paired     = ((nk & 1U) == 0U);
  uint32_t       taskStart  = 0U;
  uint32_t       mid        = 0U;
  uint32_t       n0         = 0U;
  uint32_t       n1         = 0U;
  if (paired) {
    const uint32_t totalPairs = D * (nv >> 1U);
    const uint32_t baseP      = totalPairs / bdim;
    const uint32_t remP       = totalPairs % bdim;
    taskStart                 = aicId * baseP + ((aicId < remP) ? aicId : remP);
    const uint32_t pairEnd    = taskStart + baseP + ((aicId < remP) ? 1U : 0U);
    n0                        = pairEnd - taskStart;
    n1                        = n0;
    mid                       = taskStart;
  } else {
    const uint32_t totalTasks = D * nv;
    const uint32_t baseTasks  = totalTasks / bdim;
    const uint32_t remTasks   = totalTasks % bdim;
    taskStart                 = aicId * baseTasks + ((aicId < remTasks) ? aicId : remTasks);
    const uint32_t taskEnd    = taskStart + baseTasks + ((aicId < remTasks) ? 1U : 0U);
    const uint32_t numTasks   = taskEnd - taskStart;
    mid                       = taskStart + (numTasks + 1U) / 2U;
    n0                        = mid - taskStart;
    n1                        = taskEnd - mid;
  }
  const uint32_t nMax = (n0 >= n1) ? n0 : n1;
  if (nMax == 0U) {
    return;
  }

  __gm__ bfloat16_t *qkvGm     = reinterpret_cast<__gm__ bfloat16_t *>(mixed_qkv);
  __gm__ bfloat16_t *baGm      = reinterpret_cast<__gm__ bfloat16_t *>(ba);
  __gm__ uint16_t   *baRawGm   = reinterpret_cast<__gm__ uint16_t *>(ba);
  __gm__ float      *negExpGm  = reinterpret_cast<__gm__ float *>(neg_exp_a);
  __gm__ float      *dtBiasGm  = reinterpret_cast<__gm__ float *>(dt_bias);
  __gm__ bfloat16_t *stateGm   = reinterpret_cast<__gm__ bfloat16_t *>(state);
  __gm__ bfloat16_t *replayGm  = reinterpret_cast<__gm__ bfloat16_t *>(replay_buf);
  __gm__ int32_t    *inSlotGm  = reinterpret_cast<__gm__ int32_t *>(in_slots);
  __gm__ int32_t    *outSlotGm = reinterpret_cast<__gm__ int32_t *>(out_slots);
  __gm__ int32_t    *repCntGm  = reinterpret_cast<__gm__ int32_t *>(replay_counts);
  __gm__ bfloat16_t *outGm     = reinterpret_cast<__gm__ bfloat16_t *>(out);

  // =========================================================================
  // AIC Execution Path (28 Cube Cores serving BOTH AIV0 & AIV1 in Ping-Pong!)
  // =========================================================================
  if ASCEND_IS_AIC {
    __cbuf__ uint8_t *l1_base  = reinterpret_cast<__cbuf__ uint8_t *>(0);
    __cc__ uint8_t   *l0c_base = reinterpret_cast<__cc__ uint8_t *>(0);
    __ubuf__ uint8_t *ub_base  = reinterpret_cast<__ubuf__ uint8_t *>(0);

    __cbuf__ bfloat16_t *s_l1[2] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SOff),
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SubStride + kL1SOff),
    };
    __cbuf__ bfloat16_t *x_l1[2] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1XOff),
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SubStride + kL1XOff),
    };
    __cbuf__ bfloat16_t *del_l1[2] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1DelOff),
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SubStride + kL1DelOff),
    };
    __cbuf__ bfloat16_t *kt_l1[2] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1KtOff),
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SubStride + kL1KtOff),
    };
    __cbuf__ bfloat16_t *del2_l1[2] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1Del2Off),
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SubStride + kL1Del2Off),
    };
    __cbuf__ bfloat16_t *kt2_l1[2] = {
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1Kt2Off),
      reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SubStride + kL1Kt2Off),
    };

    __ca__ bfloat16_t *l0a    = reinterpret_cast<__ca__ bfloat16_t *>(0);
    __cb__ bfloat16_t *l0b    = reinterpret_cast<__cb__ bfloat16_t *>(0);
    __cc__ float      *y_l0c  = reinterpret_cast<__cc__ float *>(l0c_base + kL0CYOff);
    __cc__ float      *ds_l0c = reinterpret_cast<__cc__ float *>(l0c_base + kL0CDsOff);
    __ubuf__ float    *y_ub   = reinterpret_cast<__ubuf__ float *>(ub_base + kUbYOff);
    __ubuf__ float    *ds_ub  = reinterpret_cast<__ubuf__ float *>(ub_base + kUbDsOff);

    int32_t inSlotArr[MAX_D];
    int32_t repCntArr[MAX_D];
    for (uint32_t d = 0; d < D && d < MAX_D; ++d) {
      inSlotArr[d] = inSlotGm[d];
      repCntArr[d] = repCntGm[d];
    }

    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(HD), 0);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);

    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
    asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID0);
    asc_sync_notify(PIPE_FIX, PIPE_M, EVENT_ID1);

    aic_issue_prefetch(paired, 0U, 0U, n0, taskStart, mid, gqa, nk, D, nv,
      inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[0], stateGm);
    aic_issue_prefetch(paired, 0U, 1U, n1, taskStart, mid, gqa, nk, D, nv,
      inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[1], stateGm);

    for (uint32_t k = 0; k < nMax; ++k) {
      uint32_t d0 = 0U, hk0 = 0U, hv0 = 0U, r0 = 0U;
      uint32_t d1 = 0U, hk1 = 0U, hv1 = 0U, r1 = 0U;
      int32_t  in0 = -1, in1 = -1;
      const bool has0 = (k < n0);
      const bool has1 = (k < n1);
      if (has0) {
        decode_iter(paired, k, 0U, taskStart, mid, gqa, nk, D,
          inSlotArr, inSlotGm, repCntArr, repCntGm, d0, hk0, hv0, in0, r0);
      }
      if (has1) {
        decode_iter(paired, k, 1U, taskStart, mid, gqa, nk, D,
          inSlotArr, inSlotGm, repCntArr, repCntGm, d1, hk1, hv1, in1, r1);
      }
      const bool valid0 = has0 && (in0 >= 0);
      const bool valid1 = has1 && (in1 >= 0);
      const bool split0 = valid0 && (r0 > 0U) && (r0 + M > MAX_T);
      const bool split1 = valid1 && (r1 > 0U) && (r1 + M > MAX_T);

      if (valid0) {
        aic_exec_m1(s_l1[0], x_l1[0], l0a, l0b, y_l0c, y_ub, 0U, true, !split0);
        if (!split0) {
          aic_issue_prefetch(paired, k + 1U, 0U, n0, taskStart, mid, gqa, nk, D, nv,
            inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[0], stateGm);
        }
      } else if (has0) {
        aic_issue_prefetch(paired, k + 1U, 0U, n0, taskStart, mid, gqa, nk, D, nv,
          inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[0], stateGm);
      }

      if (valid1) {
        aic_exec_m1(s_l1[1], x_l1[1], l0a, l0b, y_l0c, y_ub, 1U, true, !split1);
        if (!split1) {
          aic_issue_prefetch(paired, k + 1U, 1U, n1, taskStart, mid, gqa, nk, D, nv,
            inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[1], stateGm);
        }
      } else if (has1) {
        aic_issue_prefetch(paired, k + 1U, 1U, n1, taskStart, mid, gqa, nk, D, nv,
          inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[1], stateGm);
      }

      if (valid0) {
        aic_exec_m2(del_l1[0], kt_l1[0], l0a, l0b, ds_l0c, ds_ub, 0U, true, false, kSyncM2aDone);
      }
      if (valid1) {
        aic_exec_m2(del_l1[1], kt_l1[1], l0a, l0b, ds_l0c, ds_ub, 1U, true, false, kSyncM2aDone);
      }

      if (valid0 && r0 > 0U && !split0) {
        aic_exec_m2(del2_l1[0], kt2_l1[0], l0a, l0b, ds_l0c, ds_ub, 0U, false, true, kSyncM2bDone);
      }
      if (valid1 && r1 > 0U && !split1) {
        aic_exec_m2(del2_l1[1], kt2_l1[1], l0a, l0b, ds_l0c, ds_ub, 1U, false, true, kSyncM2bDone);
      }

      if (split0) {
        aic_exec_m1(s_l1[0], x_l1[0], l0a, l0b, y_l0c, y_ub, 0U, false, true);
        aic_issue_prefetch(paired, k + 1U, 0U, n0, taskStart, mid, gqa, nk, D, nv,
          inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[0], stateGm);
      }
      if (split1) {
        aic_exec_m1(s_l1[1], x_l1[1], l0a, l0b, y_l0c, y_ub, 1U, false, true);
        aic_issue_prefetch(paired, k + 1U, 1U, n1, taskStart, mid, gqa, nk, D, nv,
          inSlotArr, inSlotGm, repCntArr, repCntGm, s_l1[1], stateGm);
      }
      if (split0) {
        aic_exec_m2(del_l1[0], kt_l1[0], l0a, l0b, ds_l0c, ds_ub, 0U, true, false, kSyncM2aDone);
      }
      if (split1) {
        aic_exec_m2(del_l1[1], kt_l1[1], l0a, l0b, ds_l0c, ds_ub, 1U, true, false, kSyncM2aDone);
      }
    }

    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
    asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID0);
    asc_sync_wait(PIPE_FIX, PIPE_M, EVENT_ID1);
    asc_sync_pipe(PIPE_ALL);
    return;
  }

  // =========================================================================
  // AIV Execution Path (ALL 56 AIVs Active, Paired Same-Slot!)
  // =========================================================================
  if ASCEND_IS_AIV {
    const uint32_t sub  = static_cast<uint32_t>(get_subblockid());
    const uint32_t nSub = (sub == 0U) ? n0 : n1;
    if (nSub == 0U) {
      return;
    }

    __cbuf__ uint8_t *l1_base = reinterpret_cast<__cbuf__ uint8_t *>(0) + sub * kL1SubStride;
    __ubuf__ uint8_t *ub_base = reinterpret_cast<__ubuf__ uint8_t *>(0);

    __cbuf__ bfloat16_t *s_l1    = reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1SOff);
    __cbuf__ bfloat16_t *x_l1    = reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1XOff);
    __cbuf__ bfloat16_t *del_l1  = reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1DelOff);
    __cbuf__ bfloat16_t *kt_l1   = reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1KtOff);
    __cbuf__ bfloat16_t *del2_l1 = reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1Del2Off);
    __cbuf__ bfloat16_t *kt2_l1  = reinterpret_cast<__cbuf__ bfloat16_t *>(l1_base + kL1Kt2Off);

    __ubuf__ bfloat16_t *s0Ub[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbS0Buf0),
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbS0Buf1),
    };
    __ubuf__ bfloat16_t *sOutUb    = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbSOutOff);
    __ubuf__ float      *dsUb      = reinterpret_cast<__ubuf__ float *>(ub_base + kUbDsOff);
    __ubuf__ float      *yUb       = reinterpret_cast<__ubuf__ float *>(ub_base + kUbYOff);
    __ubuf__ bfloat16_t *xBf       = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbXOff);
    __ubuf__ bfloat16_t *delBf     = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbDelOff);
    __ubuf__ bfloat16_t *ktBf      = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbKtOff);
    __ubuf__ bfloat16_t *del2Bf    = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbDel2Off);
    __ubuf__ bfloat16_t *kt2Bf     = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbKt2Off);
    __ubuf__ float      *qUb       = reinterpret_cast<__ubuf__ float *>(ub_base + kUbQOff);
    __ubuf__ float      *kUb       = reinterpret_cast<__ubuf__ float *>(ub_base + kUbKOff);
    __ubuf__ float      *vUb       = reinterpret_cast<__ubuf__ float *>(ub_base + kUbVOff);
    __ubuf__ float      *allKUb    = reinterpret_cast<__ubuf__ float *>(ub_base + kUbAllKOff);
    __ubuf__ float      *allVUb    = reinterpret_cast<__ubuf__ float *>(ub_base + kUbAllVOff);
    __ubuf__ float      *uUb       = reinterpret_cast<__ubuf__ float *>(ub_base + kUbUOff);
    __ubuf__ float      *delF32    = reinterpret_cast<__ubuf__ float *>(ub_base + kUbDelF32Off);
    __ubuf__ bfloat16_t *qkvInUb   = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbQkvInOff);
    __ubuf__ bfloat16_t *oBfArr[2] = {
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbOBfOff),
      reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbOBfOff + 2048U),
    };
    __ubuf__ bfloat16_t *repInUb   = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbRepInOff);
    __ubuf__ bfloat16_t *repOutUb  = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbRepOutOff);
    __ubuf__ float      *betaAllUb = reinterpret_cast<__ubuf__ float *>(ub_base + kUbBetaAllOff);
    __ubuf__ float      *decAllUb  = reinterpret_cast<__ubuf__ float *>(ub_base + kUbDecAllOff);
    __ubuf__ bfloat16_t *baRowUb   = reinterpret_cast<__ubuf__ bfloat16_t *>(ub_base + kUbBaRowOff);
    __ubuf__ uint16_t   *baRowU16  = reinterpret_cast<__ubuf__ uint16_t *>(ub_base + kUbBaRowOff);
    __ubuf__ float      *wyTabUb   = reinterpret_cast<__ubuf__ float *>(ub_base + kUbWyTabOff);
    __ubuf__ float      *negExpUb  = reinterpret_cast<__ubuf__ float *>(ub_base + kUbNegExpOff);
    __ubuf__ float      *dtBiasUb  = reinterpret_cast<__ubuf__ float *>(ub_base + kUbDtBiasOff);

    __ubuf__ float *cwUb      = wyTabUb + 0U;
    __ubuf__ float *cuUb      = wyTabUb + 64U;
    __ubuf__ float *pMatUb    = wyTabUb + 128U;
    __ubuf__ float *gUb       = wyTabUb + 192U;
    __ubuf__ float *rCommitUb = wyTabUb + 208U;
    __ubuf__ float *rVerUb    = wyTabUb + 224U;
    __ubuf__ float *kkDotUb   = wyTabUb + 240U;
    __ubuf__ float *qkDotUb   = wyTabUb + 304U;

    const uint32_t kOffBase  = nk * HD;
    const uint32_t vOffBase  = 2U * nk * HD;
    const uint32_t baPerSlot = M * (2U * nv);
    const bool     fastCoeff = (nv <= MAX_NV);
    const bool     batchGate = fastCoeff && ((nv & 15U) == 0U);

    vf_zero_bf16(xBf, 5U * 16U * HD);

    if (fastCoeff) {
      asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(negExpUb),
        reinterpret_cast<__gm__ uint8_t *>(negExpGm), 1,
        static_cast<uint32_t>(nv * sizeof(float)), 0, 0, false,
        static_cast<asc_load_l2_cache_mode>(0), 0, 0);
      asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(dtBiasUb),
        reinterpret_cast<__gm__ uint8_t *>(dtBiasGm), 1,
        static_cast<uint32_t>(nv * sizeof(float)), 0, 0, false,
        static_cast<asc_load_l2_cache_mode>(0), 0, 0);
      asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
      asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID6);
      asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
      asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID6);
    }

    int32_t inSlotArr[MAX_D];
    int32_t outSlotArr[MAX_D];
    int32_t repCntArr[MAX_D];
    for (uint32_t d = 0; d < D && d < MAX_D; ++d) {
      inSlotArr[d]  = inSlotGm[d];
      outSlotArr[d] = outSlotGm[d];
      repCntArr[d]  = repCntGm[d];
    }

    int32_t curBuf = 0;
    bool    hasCur = aiv_prefetch_iter(paired, 0U, nSub, sub, taskStart, mid,
      gqa, nk, D, nv, inSlotArr, inSlotGm, repCntArr, repCntGm, stateGm, s0Ub[curBuf]);
    if (hasCur) {
      asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    uint32_t prevD       = 0xFFFFFFFFU;
    uint32_t prevHk      = 0xFFFFFFFFU;
    uint32_t prevBaD     = 0xFFFFFFFFU;
    uint32_t dirtyXRows  = 0U;
    uint32_t dirtyDelRow = 0U;
    bool     sOutBusy    = false;
    bool     bufBusy[2]  = {false, false};
    bool     bufVBusy[2] = {false, false};
    bool     repOutBusy  = false;

    const uint64_t qkvStrideBytes = static_cast<uint64_t>(qkv_dim) * sizeof(bfloat16_t);
    const uint64_t outStrideBytes = static_cast<uint64_t>(nv * HD) * sizeof(bfloat16_t);
    const uint32_t rowBytes       = HD * sizeof(bfloat16_t);

    for (uint32_t k = 0; k < nSub; ++k) {
      uint32_t d, hk, hv, repCnt;
      int32_t  inSl;
      decode_iter(paired, k, sub, taskStart, mid, gqa, nk, D,
        inSlotArr, inSlotGm, repCntArr, repCntGm, d, hk, hv, inSl, repCnt);

      const int32_t        nxtBuf = curBuf ^ 1;
      bool                 hasNxt = false;
      __ubuf__ bfloat16_t *oBfUb  = oBfArr[curBuf];

      if (inSl < 0) {
        vf_zero_bf16(oBfUb, M * HD);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(
          reinterpret_cast<__gm__ uint8_t *>(
            outGm + static_cast<uint64_t>((d * M) * nv + hv) * HD),
          reinterpret_cast<__ubuf__ uint8_t *>(oBfUb), M, rowBytes,
          static_cast<asc_store_l2_cache_mode>(0), outStrideBytes, rowBytes);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);

        if (bufBusy[nxtBuf]) {
          asc_sync_wait(PIPE_MTE3, PIPE_MTE2, (nxtBuf == 0) ? EVENT_ID5 : EVENT_ID6);
          bufBusy[nxtBuf] = false;
        }
        if (bufVBusy[nxtBuf]) {
          asc_sync_wait(PIPE_V, PIPE_MTE2, (nxtBuf == 0) ? EVENT_ID5 : EVENT_ID6);
          bufVBusy[nxtBuf] = false;
        }
        hasNxt = aiv_prefetch_iter(paired, k + 1U, nSub, sub, taskStart, mid,
          gqa, nk, D, nv, inSlotArr, inSlotGm, repCntArr, repCntGm, stateGm, s0Ub[nxtBuf]);
        if (hasNxt) {
          asc_sync_notify(PIPE_MTE2, PIPE_V, (nxtBuf == 0) ? EVENT_ID2 : EVENT_ID3);
        }
        curBuf = nxtBuf;
        hasCur = hasNxt;
        continue;
      }

      const uint32_t inSlot  = static_cast<uint32_t>(inSl);
      const uint32_t outSlot = static_cast<uint32_t>(
        (d < MAX_D) ? outSlotArr[d] : outSlotGm[d]);
      const uint32_t sid     = (inSlot >= bSlots) ? (inSlot - bSlots) : inSlot;

      // 1. Load ba once per slot d
      const bool newBa = (d != prevBaD);
      if (newBa) {
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(baRowUb),
          reinterpret_cast<__gm__ uint8_t *>(baGm + static_cast<uint64_t>(d) * baPerSlot),
          1, static_cast<uint32_t>(baPerSlot * sizeof(bfloat16_t)), 0, 0, false,
          static_cast<asc_load_l2_cache_mode>(0), 0, 0);
        prevBaD = d;
      }

      // 2. Single-DMA strided load for Q, K (if new (d, hk)) and V, plus replay_buf if repCnt > 0
      const bool     sameQk  = (d == prevD) && (hk == prevHk);
      const uint64_t slotRow = static_cast<uint64_t>(d * M) * qkv_dim;
      if (!sameQk) {
        asc_copy_gm2ub_align(
          reinterpret_cast<__ubuf__ uint8_t *>(qkvInUb + 0U),
          reinterpret_cast<__gm__ uint8_t *>(qkvGm + slotRow + hk * HD),
          M, rowBytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0),
          qkvStrideBytes, rowBytes);
        asc_copy_gm2ub_align(
          reinterpret_cast<__ubuf__ uint8_t *>(qkvInUb + M * HD),
          reinterpret_cast<__gm__ uint8_t *>(qkvGm + slotRow + kOffBase + hk * HD),
          M, rowBytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0),
          qkvStrideBytes, rowBytes);
      }
      asc_copy_gm2ub_align(
        reinterpret_cast<__ubuf__ uint8_t *>(qkvInUb + 2U * M * HD),
        reinterpret_cast<__gm__ uint8_t *>(qkvGm + slotRow + vOffBase + hv * HD),
        M, rowBytes, 0, 0, false, static_cast<asc_load_l2_cache_mode>(0),
        qkvStrideBytes, rowBytes);

      if (repCnt > 0U) {
        const uint64_t repBase =
          (static_cast<uint64_t>(sid) * nv + hv) * repBufSlots * REP_STRIDE;
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t *>(repInUb),
          reinterpret_cast<__gm__ uint8_t *>(replayGm + repBase), 1,
          static_cast<uint32_t>(repCnt * REP_STRIDE * sizeof(bfloat16_t)), 0, 0,
          false, static_cast<asc_load_l2_cache_mode>(0), 0, 0);
      }

      asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
      if (repCnt > 0U) {
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID1);
      }
      if (!batchGate && newBa) {
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID4);
      }
      asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

      // 3. Batched gate compute once per slot d
      float decTask[MAX_T];
      float betTask[MAX_T];
      if (batchGate) {
        if (newBa) {
          vf_compute_gates_batch(betaAllUb, decAllUb, baRowUb, negExpUb, dtBiasUb, M, nv);
          asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
          asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        }
        for (uint32_t m = 0; m < M; ++m) {
          decTask[m] = decAllUb[m * 64U + hv];
          betTask[m] = betaAllUb[m * 64U + hv];
        }
      } else {
        if (newBa) {
          asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);
        }
        const float negEA = fastCoeff ? negExpUb[hv] : negExpGm[hv];
        const float dtB   = fastCoeff ? dtBiasUb[hv] : dtBiasGm[hv];
        __ubuf__ float *gNegB  = betaAllUb + 0U;
        __ubuf__ float *gSp    = betaAllUb + 64U;
        __ubuf__ float *gSpRaw = betaAllUb + 128U;
        __ubuf__ float *gBet   = decAllUb + 0U;
        __ubuf__ float *gDec   = decAllUb + 64U;
        for (uint32_t m = 0; m < M; ++m) {
          const uint32_t baOff = m * (2U * nv);
          const float    bVal  = bf16_bits_to_f32(baRowU16[baOff + hv]);
          const float    aVal  = bf16_bits_to_f32(baRowU16[baOff + nv + hv]);
          const float    spIn  = aVal + dtB;
          const float    negB  = (-bVal > 80.0F) ? 80.0F : (-bVal < -80.0F ? -80.0F : -bVal);
          gNegB[m]  = negB;
          gSpRaw[m] = spIn;
          gSp[m]    = (spIn > 20.0F) ? 0.0F : (spIn < -80.0F ? -80.0F : spIn);
        }
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID1);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID1);
        vf_compute_gates_single(gBet, gDec, gNegB, gSp, gSpRaw, negEA);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t m = 0; m < M; ++m) {
          decTask[m] = gDec[m];
          betTask[m] = gBet[m];
        }
      }

      // 4. Unpack Q/K (if new) + L2Norm, unpack V
      if (!sameQk) {
        vf_bf16_to_f32(qUb, qkvInUb + 0U, M * HD);
        vf_bf16_to_f32(kUb, qkvInUb + M * HD, M * HD);
        asc_sync_pipe(PIPE_V);
        vf_l2norm_rows(qUb, M, scale, eps);
        vf_l2norm_rows(kUb, M, 1.0F, eps);
        prevD  = d;
        prevHk = hk;
      }
      vf_bf16_to_f32(vUb, qkvInUb + 2U * M * HD, M * HD);

      // 5. Launch prefetch of NEXT task's S0 into nxtBuf immediately!
      if (bufBusy[nxtBuf]) {
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, (nxtBuf == 0) ? EVENT_ID5 : EVENT_ID6);
        bufBusy[nxtBuf] = false;
      }
      if (bufVBusy[nxtBuf]) {
        asc_sync_wait(PIPE_V, PIPE_MTE2, (nxtBuf == 0) ? EVENT_ID5 : EVENT_ID6);
        bufVBusy[nxtBuf] = false;
      }
      hasNxt = aiv_prefetch_iter(paired, k + 1U, nSub, sub, taskStart, mid,
        gqa, nk, D, nv, inSlotArr, inSlotGm, repCntArr, repCntGm, stateGm, s0Ub[nxtBuf]);
      if (hasNxt) {
        asc_sync_notify(PIPE_MTE2, PIPE_V, (nxtBuf == 0) ? EVENT_ID2 : EVENT_ID3);
      }

      __ubuf__ bfloat16_t *curS0 = s0Ub[curBuf];

      // =====================================================================
      // FAST PATH: M == 4, repCnt in {0, 1, 2, 3} (100% of MTP-3!)
      // Zero nested loops, zero allK/allV/delF32 copies, replay pack hidden behind Cube!
      // =====================================================================
      if (M == 4U && repCnt <= 3U) {
        float allDec[MAX_T];
        float allBet[MAX_T];
        if (repCnt > 0U) {
          vf_unpack_replay_kv(allKUb, allVUb, repInUb, repCnt);
          asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
          __ubuf__ float *repInF32 = reinterpret_cast<__ubuf__ float *>(repInUb);
          for (uint32_t j = 0; j < repCnt; ++j) {
            allDec[j] = repInF32[j * (REP_STRIDE / 2U) + 128U];
            allBet[j] = repInF32[j * (REP_STRIDE / 2U) + 129U];
          }
          for (uint32_t m = 0; m < 4U; ++m) {
            allDec[repCnt + m] = decTask[m];
            allBet[repCnt + m] = betTask[m];
          }
        } else {
          for (uint32_t m = 0; m < 4U; ++m) {
            allDec[m] = decTask[m];
            allBet[m] = betTask[m];
          }
        }

        if (repCnt == 0U) {
          aiv_exec_m4_fast<0U>(d, hv, inSlot, outSlot, sid, nv, repMax, repBufSlots,
            rowBytes, outStrideBytes, curBuf, hasCur, sOutBusy, repOutBusy,
            bufBusy, bufVBusy, dirtyXRows, dirtyDelRow, allDec, allBet, decTask, betTask,
            curS0, sOutUb, dsUb, yUb, xBf, delBf, ktBf, del2Bf, kt2Bf, qUb, kUb,
            vUb, allKUb, allVUb, uUb, oBfUb, repOutUb, cwUb, cuUb, pMatUb, gUb,
            rCommitUb, rVerUb, kkDotUb, x_l1, del_l1, kt_l1, del2_l1, kt2_l1,
            stateGm, replayGm, outGm);
        } else if (repCnt == 1U) {
          aiv_exec_m4_fast<1U>(d, hv, inSlot, outSlot, sid, nv, repMax, repBufSlots,
            rowBytes, outStrideBytes, curBuf, hasCur, sOutBusy, repOutBusy,
            bufBusy, bufVBusy, dirtyXRows, dirtyDelRow, allDec, allBet, decTask, betTask,
            curS0, sOutUb, dsUb, yUb, xBf, delBf, ktBf, del2Bf, kt2Bf, qUb, kUb,
            vUb, allKUb, allVUb, uUb, oBfUb, repOutUb, cwUb, cuUb, pMatUb, gUb,
            rCommitUb, rVerUb, kkDotUb, x_l1, del_l1, kt_l1, del2_l1, kt2_l1,
            stateGm, replayGm, outGm);
        } else if (repCnt == 2U) {
          aiv_exec_m4_fast<2U>(d, hv, inSlot, outSlot, sid, nv, repMax, repBufSlots,
            rowBytes, outStrideBytes, curBuf, hasCur, sOutBusy, repOutBusy,
            bufBusy, bufVBusy, dirtyXRows, dirtyDelRow, allDec, allBet, decTask, betTask,
            curS0, sOutUb, dsUb, yUb, xBf, delBf, ktBf, del2Bf, kt2Bf, qUb, kUb,
            vUb, allKUb, allVUb, uUb, oBfUb, repOutUb, cwUb, cuUb, pMatUb, gUb,
            rCommitUb, rVerUb, kkDotUb, x_l1, del_l1, kt_l1, del2_l1, kt2_l1,
            stateGm, replayGm, outGm);
        } else {
          aiv_exec_m4_fast<3U>(d, hv, inSlot, outSlot, sid, nv, repMax, repBufSlots,
            rowBytes, outStrideBytes, curBuf, hasCur, sOutBusy, repOutBusy,
            bufBusy, bufVBusy, dirtyXRows, dirtyDelRow, allDec, allBet, decTask, betTask,
            curS0, sOutUb, dsUb, yUb, xBf, delBf, ktBf, del2Bf, kt2Bf, qUb, kUb,
            vUb, allKUb, allVUb, uUb, oBfUb, repOutUb, cwUb, cuUb, pMatUb, gUb,
            rCommitUb, rVerUb, kkDotUb, x_l1, del_l1, kt_l1, del2_l1, kt2_l1,
            stateGm, replayGm, outGm);
        }

      // =====================================================================
      // GENERAL FUSED PATH: any M != 4 with r + M <= 8
      // =====================================================================
      } else if (repCnt + M <= MAX_T) {
        const uint32_t T = repCnt + M;
        float          allDec[MAX_T];
        float          allBet[MAX_T];

        __ubuf__ float *kSrc = kUb;
        __ubuf__ float *vSrc = vUb;
        if (repCnt > 0U) {
          vf_unpack_replay_kv(allKUb, allVUb, repInUb, repCnt);
          asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
          __ubuf__ float *repInF32 = reinterpret_cast<__ubuf__ float *>(repInUb);
          for (uint32_t j = 0; j < repCnt; ++j) {
            allDec[j] = repInF32[j * (REP_STRIDE / 2U) + 128U];
            allBet[j] = repInF32[j * (REP_STRIDE / 2U) + 129U];
          }
          asc_sync_pipe(PIPE_V);
          vf_copy_f32(allKUb + repCnt * HD, kUb, M * HD);
          vf_copy_f32(allVUb + repCnt * HD, vUb, M * HD);
          for (uint32_t m = 0; m < M; ++m) {
            allDec[repCnt + m] = decTask[m];
            allBet[repCnt + m] = betTask[m];
          }
          kSrc = allKUb;
          vSrc = allVUb;
        } else {
          for (uint32_t m = 0; m < M; ++m) {
            allDec[m] = decTask[m];
            allBet[m] = betTask[m];
          }
        }

        asc_sync_pipe(PIPE_V);
        vf_dot_general(kkDotUb, qkDotUb, kSrc, qUb, repCnt, M, true);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);

        float gCommit = 1.0F, rVerTot = 1.0F;
        solve_wy_scalars(repCnt, M, allDec, allBet, kkDotUb, qkDotUb,
          cwUb, cuUb, gUb, rCommitUb, rVerUb, pMatUb, true, gCommit, rVerTot);
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);

        if (dirtyXRows > T) {
          vf_zero_bf16(xBf + T * HD, (dirtyXRows - T) * HD);
        }
        vf_build_wy_general(xBf, uUb, kSrc, vSrc, qUb, cwUb, cuUb, gUb, repCnt, M, true);
        dirtyXRows = T;

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        aiv_copy_16x128_ub2l1(x_l1, xBf);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncM1Req);

        // Hidden behind AIC M1: pack replay_buf
        if (M > 1U) {
          if (repOutBusy) {
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
            repOutBusy = false;
          }
          vf_pack_replay_kv(repOutUb, kUb, vUb, repMax);
          __ubuf__ float *repOutF32 = reinterpret_cast<__ubuf__ float *>(repOutUb);
          for (uint32_t m = 0; m < repMax; ++m) {
            repOutF32[m * (REP_STRIDE / 2U) + 128U] = decTask[m];
            repOutF32[m * (REP_STRIDE / 2U) + 129U] = betTask[m];
          }
        }

        asc_sync_intra_wait(PIPE_V, kSyncM1Done);
        const uint32_t curDel = (repCnt == 0U) ? M : repCnt;
        if (dirtyDelRow > curDel) {
          vf_zero_bf16(delBf + curDel * HD, (dirtyDelRow - curDel) * HD);
          vf_zero_bf16(ktBf + curDel * HD, (dirtyDelRow - curDel) * HD);
        }
        vf_post_m1_general(delF32, delBf, ktBf, del2Bf, kt2Bf, oBfUb, uUb, yUb,
          kSrc, rCommitUb, rVerUb, pMatUb, repCnt, M, true);
        dirtyDelRow = curDel;

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        aiv_copy_16x128_ub2l1(del_l1, delBf);
        aiv_copy_16x128_ub2l1(kt_l1, ktBf);
        if (repCnt > 0U) {
          aiv_copy_16x128_ub2l1(del2_l1, del2Bf);
          aiv_copy_16x128_ub2l1(kt2_l1, kt2Bf);
        }
        asc_sync_intra_arrive(PIPE_MTE3, kSyncM2Req);

        asc_copy_ub2gm_align(
          reinterpret_cast<__gm__ uint8_t *>(
            outGm + static_cast<uint64_t>((d * M) * nv + hv) * HD),
          reinterpret_cast<__ubuf__ uint8_t *>(oBfUb), M, rowBytes,
          static_cast<asc_store_l2_cache_mode>(0), outStrideBytes, rowBytes);
        if (M > 1U) {
          asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
          asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
          const uint64_t repBase =
            (static_cast<uint64_t>(sid) * nv + hv) * repBufSlots * REP_STRIDE;
          asc_copy_ub2gm(replayGm + repBase, repOutUb,
            repMax * REP_STRIDE * sizeof(bfloat16_t));
          asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
          asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
          repOutBusy = true;
        }

        if (hasCur) {
          asc_sync_wait(PIPE_MTE2, PIPE_V, (curBuf == 0) ? EVENT_ID2 : EVENT_ID3);
        }
        if (sOutBusy) {
          asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
          sOutBusy = false;
        }

        if (repCnt == 0U) {
          asc_sync_intra_wait(PIPE_V, kSyncM2aDone);
          vf_update_state_128x128(sOutUb, curS0, dsUb, gCommit);
          asc_sync_notify(PIPE_V, PIPE_MTE2, (curBuf == 0) ? EVENT_ID5 : EVENT_ID6);
          bufVBusy[curBuf] = true;

          asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
          asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
          const uint64_t outBase = (static_cast<uint64_t>(outSlot) * nv + hv) * HEAD_N;
          asc_copy_ub2gm(stateGm + outBase, sOutUb, HEAD_N * sizeof(bfloat16_t));
          asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
          sOutBusy = true;
        } else {
          asc_sync_intra_wait(PIPE_V, kSyncM2aDone);
          vf_update_state_128x128(sOutUb, curS0, dsUb, gCommit);
          asc_sync_intra_arrive(PIPE_V, kSyncDsFree);

          asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
          asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
          const uint64_t inBase = (static_cast<uint64_t>(inSlot) * nv + hv) * HEAD_N;
          asc_copy_ub2gm(stateGm + inBase, sOutUb, HEAD_N * sizeof(bfloat16_t));

          asc_sync_intra_wait(PIPE_V, kSyncM2bDone);
          vf_update_state_128x128(curS0, sOutUb, dsUb, rVerTot);

          asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
          asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
          const uint64_t outBase = (static_cast<uint64_t>(outSlot) * nv + hv) * HEAD_N;
          asc_copy_ub2gm(stateGm + outBase, curS0, HEAD_N * sizeof(bfloat16_t));

          asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
          sOutBusy = true;
          asc_sync_notify(PIPE_MTE3, PIPE_MTE2, (curBuf == 0) ? EVENT_ID5 : EVENT_ID6);
          bufBusy[curBuf] = true;
        }

      // =====================================================================
      // RARE FALLBACK: r + M > 8 (M >= 5 && r >= 4)
      // =====================================================================
      } else {
        vf_unpack_replay_kv(allKUb, allVUb, repInUb, repCnt);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID1);
        float repDec[MAX_T];
        float repBet[MAX_T];
        __ubuf__ float *repInF32 = reinterpret_cast<__ubuf__ float *>(repInUb);
        for (uint32_t j = 0; j < repCnt; ++j) {
          repDec[j] = repInF32[j * (REP_STRIDE / 2U) + 128U];
          repBet[j] = repInF32[j * (REP_STRIDE / 2U) + 129U];
        }

        // Pass 1: Replay r steps
        asc_sync_pipe(PIPE_V);
        vf_dot_general(kkDotUb, qkDotUb, allKUb, allKUb, 0U, repCnt, false);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        float gRep = 1.0F, dummy = 1.0F;
        solve_wy_scalars(0U, repCnt, repDec, repBet, kkDotUb, qkDotUb,
          cwUb, cuUb, gUb, rCommitUb, rVerUb, pMatUb, false, gRep, dummy);
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);

        if (dirtyXRows > repCnt) {
          vf_zero_bf16(xBf + repCnt * HD, (dirtyXRows - repCnt) * HD);
        }
        vf_build_wy_general(xBf, uUb, allKUb, allVUb, qUb, cwUb, cuUb, gUb, 0U, repCnt, false);
        dirtyXRows = repCnt;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        aiv_copy_16x128_ub2l1(x_l1, xBf);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncM1Req);

        if (M > 1U) {
          if (repOutBusy) {
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
            repOutBusy = false;
          }
          vf_pack_replay_kv(repOutUb, kUb, vUb, repMax);
          __ubuf__ float *repOutF32 = reinterpret_cast<__ubuf__ float *>(repOutUb);
          for (uint32_t m = 0; m < repMax; ++m) {
            repOutF32[m * (REP_STRIDE / 2U) + 128U] = decTask[m];
            repOutF32[m * (REP_STRIDE / 2U) + 129U] = betTask[m];
          }
        }

        asc_sync_intra_wait(PIPE_V, kSyncM1Done);
        if (dirtyDelRow > repCnt) {
          vf_zero_bf16(delBf + repCnt * HD, (dirtyDelRow - repCnt) * HD);
          vf_zero_bf16(ktBf + repCnt * HD, (dirtyDelRow - repCnt) * HD);
        }
        vf_post_m1_general(delF32, delBf, ktBf, del2Bf, kt2Bf, oBfUb, uUb, yUb,
          allKUb, rCommitUb, rVerUb, pMatUb, 0U, repCnt, false);
        dirtyDelRow = repCnt;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        aiv_copy_16x128_ub2l1(del_l1, delBf);
        aiv_copy_16x128_ub2l1(kt_l1, ktBf);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncM2Req);

        if (M > 1U) {
          asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID2);
          asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID2);
          const uint64_t repBase =
            (static_cast<uint64_t>(sid) * nv + hv) * repBufSlots * REP_STRIDE;
          asc_copy_ub2gm(replayGm + repBase, repOutUb,
            repMax * REP_STRIDE * sizeof(bfloat16_t));
          asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID7);
          asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
          repOutBusy = true;
        }

        // Hidden behind AIC Pass 1 M2: compute Pass 2 dot + WY + build_wy + x_l1!
        vf_dot_general(kkDotUb, qkDotUb, kUb, qUb, 0U, M, true);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        float gVer = 1.0F;
        solve_wy_scalars(0U, M, decTask, betTask, kkDotUb, qkDotUb,
          cwUb, cuUb, gUb, rCommitUb, rVerUb, pMatUb, true, gVer, dummy);
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);

        if (dirtyXRows > M) {
          vf_zero_bf16(xBf + M * HD, (dirtyXRows - M) * HD);
        }
        vf_build_wy_general(xBf, uUb, kUb, vUb, qUb, cwUb, cuUb, gUb, 0U, M, true);
        dirtyXRows = M;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        aiv_copy_16x128_ub2l1(x_l1, xBf);

        // Now collect Pass 1 M2 result -> S_commit -> s_l1 -> kick off Pass 2 M1 immediately!
        if (hasCur) {
          asc_sync_wait(PIPE_MTE2, PIPE_V, (curBuf == 0) ? EVENT_ID2 : EVENT_ID3);
        }
        if (sOutBusy) {
          asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
          sOutBusy = false;
        }
        asc_sync_intra_wait(PIPE_V, kSyncM2aDone);
        vf_update_state_128x128(sOutUb, curS0, dsUb, gRep);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        aiv_copy_128x128_ub2l1(s_l1, sOutUb);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncM1Req);

        // Hidden behind AIC Pass 2 M1: write committed state S_commit to GM!
        const uint64_t inBase = (static_cast<uint64_t>(inSlot) * nv + hv) * HEAD_N;
        asc_copy_ub2gm(stateGm + inBase, sOutUb, HEAD_N * sizeof(bfloat16_t));

        asc_sync_intra_wait(PIPE_V, kSyncM1Done);
        if (dirtyDelRow > M) {
          vf_zero_bf16(delBf + M * HD, (dirtyDelRow - M) * HD);
          vf_zero_bf16(ktBf + M * HD, (dirtyDelRow - M) * HD);
        }
        vf_post_m1_general(delF32, delBf, ktBf, del2Bf, kt2Bf, oBfUb, uUb, yUb,
          kUb, rCommitUb, rVerUb, pMatUb, 0U, M, true);
        dirtyDelRow = M;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID1);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID1);
        aiv_copy_16x128_ub2l1(del_l1, delBf);
        aiv_copy_16x128_ub2l1(kt_l1, ktBf);
        asc_sync_intra_arrive(PIPE_MTE3, kSyncM2Req);

        asc_copy_ub2gm_align(
          reinterpret_cast<__gm__ uint8_t *>(
            outGm + static_cast<uint64_t>((d * M) * nv + hv) * HD),
          reinterpret_cast<__ubuf__ uint8_t *>(oBfUb), M, rowBytes,
          static_cast<asc_store_l2_cache_mode>(0), outStrideBytes, rowBytes);

        asc_sync_intra_wait(PIPE_V, kSyncM2aDone);
        vf_update_state_128x128(curS0, sOutUb, dsUb, gVer);
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID3);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID3);
        const uint64_t outBase = (static_cast<uint64_t>(outSlot) * nv + hv) * HEAD_N;
        asc_copy_ub2gm(stateGm + outBase, curS0, HEAD_N * sizeof(bfloat16_t));
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
        sOutBusy = true;
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, (curBuf == 0) ? EVENT_ID5 : EVENT_ID6);
        bufBusy[curBuf] = true;
      }

      curBuf = nxtBuf;
      hasCur = hasNxt;
    }

    if (sOutBusy) {
      asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    if (repOutBusy) {
      asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID7);
      asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    }
    if (bufBusy[0]) {
      asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
    }
    if (bufBusy[1]) {
      asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
    }
    if (bufVBusy[0]) {
      asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID5);
    }
    if (bufVBusy[1]) {
      asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID6);
    }
    asc_sync_pipe(PIPE_ALL);
  }
}
