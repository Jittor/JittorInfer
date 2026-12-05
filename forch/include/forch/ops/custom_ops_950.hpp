#pragma once

#include "forch/exception.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstdint>
#include <memory>
#include <ostream>

namespace forch::op {

/**
 * Custom Ascend 950 fused GDN decode kernel (GdnDecodeFused950):
 * Fuses Split(mixed_qkv -> q,k,v) + Split(ba -> b,a) + Q/K L2Norm +
 * Sigmoid(b) + Gating(a, neg_exp_a, dt_bias) + in-place RecurrentGatedDeltaRule.
 *
 * Inputs:
 *   [0] mixed_qkv          [D, 2*nk*hd + nv*hd] BF16
 *   [1] ba                 [D, 2*nv] BF16
 *   [2] neg_exp_a          [nv] FP32
 *   [3] dt_bias            [nv] FP32
 *   [4] state              [B_pool, nv, hd, hd] BF16 (mutated in-place on HBM)
 *   [5] actual_seq_lengths [D] INT32
 *   [6] ssm_state_indices  [D] INT32
 * Output:
 *   out [D, nv, hd] BF16
 */
struct GdnDecodeFused950 : public Function {
  float   scale;
  int64_t nk;
  int64_t nv;
  int64_t head_dim;
  float   eps;

  GdnDecodeFused950(
    float scale_, int64_t nk_, int64_t nv_, int64_t head_dim_, float eps_ = 1e-6F)
      : scale(scale_), nk(nk_), nv(nv_), head_dim(head_dim_), eps(eps_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 7)
      throw exception("gdn_decode_fused950: expects 7 inputs");
    const auto &qkv = input[0].shape();
    if (qkv.size() != 2)
      throw exception("gdn_decode_fused950: mixed_qkv must be 2D [D, QKV]");
    return {qkv[0], nv, head_dim};
  }

  DType dtype(const TensorList &input) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "GdnDecodeFused950(nk=" << nk << ", nv=" << nv << ", hd=" << head_dim
       << ')';
  }
};

inline auto gdn_decode_fused950(
  float scale, int64_t nk, int64_t nv, int64_t head_dim, float eps = 1e-6F) {
  return TensorBuildCurry<7>{
    std::make_unique<GdnDecodeFused950>(scale, nk, nv, head_dim, eps)};
}

/**
 * Custom Ascend 950 fused RMSNormGated + per-128-block dynamic FP8 E4M3 quant:
 *   y_f32 = rms_norm(x, weight, eps) * silu(z)
 *   y_fp8, scale = dynamic_block_quant_128(y_f32)
 *
 * Inputs:  x [T, Nv, 128] BF16, z [T, Nv, 128] BF16, weight [128] BF16
 * Outputs: y [T, Nv*128] FP8_E4M3, scale [T, Nv] FP32
 */
struct RmsNormGatedBlockQuant950Node : public MultiOutputBase {
  float eps;
  float dst_type_max;

  RmsNormGatedBlockQuant950Node(float eps_ = 1e-6F, float dst_type_max_ = 448.0F)
      : eps(eps_), dst_type_max(dst_type_max_) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 3)
      throw exception("rms_norm_gated_block_quant950: expects 3 inputs");
    const auto &xs = input[0].shape();
    if (xs.size() == 3) {
      if (xs[2] != 128)
        throw exception("rms_norm_gated_block_quant950: head_dim must be 128");
      if (index == 0)
        return {xs[0], xs[1] * xs[2]};
      return {xs[0], xs[1]};
    }
    if (xs.size() == 2 && xs[1] % 128 == 0) {
      if (index == 0)
        return xs;
      return {xs[0], xs[1] / 128};
    }
    throw exception("rms_norm_gated_block_quant950: invalid input shape");
  }

  DType dtype(const TensorList & /*input*/, size_t index) const override {
    return index == 0 ? DType::FP8_E4M3 : DType::FP32;
  }

  void dump(std::ostream &os) const override {
    os << "RmsNormGatedBlockQuant950Node(eps=" << eps << ')';
  }
};

struct RmsNormGatedBlockQuant950Outputs {
  Tensor y;
  Tensor scale;
};

struct RmsNormGatedBlockQuant950Builder {
  float eps          = 1e-6F;
  float dst_type_max = 448.0F;

  RmsNormGatedBlockQuant950Outputs operator()(
    const Tensor &x, const Tensor &z, const Tensor &weight) const {
    auto node =
      std::make_shared<RmsNormGatedBlockQuant950Node>(eps, dst_type_max);
    TensorList inputs{x, z, weight};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline RmsNormGatedBlockQuant950Builder rms_norm_gated_block_quant950(
  float eps = 1e-6F, float dst_type_max = 448.0F) {
  return {eps, dst_type_max};
}

/**
 * Custom Ascend 950 fused Residual Add + RMSNorm + Dynamic FP8 E4M3 Block128 Quant:
 *   res_out = BF16(x + residual)
 *   y_fp8, scale = dynamic_block_quant_128(rms_norm(x + residual, weight, eps))
 *
 * Inputs:  x [T, H] BF16, residual [T, H] BF16, weight [H] BF16 (H % 128 == 0)
 * Outputs: y [T, H] FP8_E4M3, scale [T, H/128] FP32, res_out [T, H] BF16
 */
struct AddRmsNormBlockQuant950Node : public MultiOutputBase {
  float eps;
  float dst_type_max;

  AddRmsNormBlockQuant950Node(float eps_ = 1e-6F, float dst_type_max_ = 448.0F)
      : eps(eps_), dst_type_max(dst_type_max_) {}

  size_t n_outputs() const override {
    return 3;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 3)
      throw exception("add_rms_norm_block_quant950: expects 3 inputs");
    const auto &xs = input[0].shape();
    if (xs.size() < 2 || xs.back() % 128 != 0)
      throw exception("add_rms_norm_block_quant950: last dim must divide 128");
    if (index == 1) {
      Shape ss = xs;
      ss.back() /= 128;
      return ss;
    }
    return xs;
  }

  DType dtype(const TensorList &input, size_t index) const override {
    if (index == 0)
      return DType::FP8_E4M3;
    if (index == 1)
      return DType::FP32;
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "AddRmsNormBlockQuant950Node(eps=" << eps << ')';
  }
};

struct AddRmsNormBlockQuant950Outputs {
  Tensor y;
  Tensor scale;
  Tensor res_out;
};

struct AddRmsNormBlockQuant950Builder {
  float eps          = 1e-6F;
  float dst_type_max = 448.0F;

  AddRmsNormBlockQuant950Outputs operator()(
    const Tensor &x, const Tensor &residual, const Tensor &weight) const {
    auto node =
      std::make_shared<AddRmsNormBlockQuant950Node>(eps, dst_type_max);
    TensorList inputs{x, residual, weight};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs),
      make_port(node, 2, inputs)};
  }
};

inline AddRmsNormBlockQuant950Builder add_rms_norm_block_quant950(
  float eps = 1e-6F, float dst_type_max = 448.0F) {
  return {eps, dst_type_max};
}

/**
 * Custom Ascend 950 fused RMSNormGated + OCP MXFP8 (group=32, E8M0) quant:
 * Inputs:  x [T, Nv, 128] BF16, z [T, Nv, 128] BF16, weight [128] BF16
 * Outputs: y [T, Nv*128] FP8_E4M3, mxscale [T, (Nv*128)/64, 2] FP8_E8M0
 */
struct RmsNormGatedMxQuant950Node : public MultiOutputBase {
  float   eps;
  int64_t gate_type; // 0 = silu(z), 1 = sigmoid(z)

  explicit RmsNormGatedMxQuant950Node(
    float eps_ = 1e-6F, int64_t gate_type_ = 0)
      : eps(eps_), gate_type(gate_type_) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 3)
      throw exception("rms_norm_gated_mx_quant950: expects 3 inputs");
    const auto &xs = input[0].shape();
    int64_t     t = 0, d = 0;
    if (xs.size() == 3) {
      t = xs[0];
      d = xs[1] * xs[2];
    } else if (xs.size() == 2) {
      t = xs[0];
      d = xs[1];
    } else {
      throw exception("rms_norm_gated_mx_quant950: expects 2D or 3D input");
    }
    if (d % 128 != 0)
      throw exception("rms_norm_gated_mx_quant950: feature dim must divide 128");
    if (index == 0)
      return {t, d};
    return {t, d / 64, 2};
  }

  DType dtype(const TensorList & /*input*/, size_t index) const override {
    return index == 0 ? DType::FP8_E4M3 : DType::FP8_E8M0;
  }

  void dump(std::ostream &os) const override {
    os << "RmsNormGatedMxQuant950Node(eps=" << eps << ')';
  }
};

struct RmsNormGatedMxQuant950Outputs {
  Tensor y;
  Tensor mxscale;
};

struct RmsNormGatedMxQuant950Builder {
  float   eps       = 1e-6F;
  int64_t gate_type = 0;

  RmsNormGatedMxQuant950Outputs operator()(
    const Tensor &x, const Tensor &z, const Tensor &weight) const {
    auto node = std::make_shared<RmsNormGatedMxQuant950Node>(eps, gate_type);
    TensorList inputs{x, z, weight};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline RmsNormGatedMxQuant950Builder rms_norm_gated_mx_quant950(
  float eps = 1e-6F, int64_t gate_type = 0) {
  return {eps, gate_type};
}

/**
 * Custom Ascend 950 M-step MTP verify CausalConv1d + SiLU + M-snapshot update:
 * Inputs:  x [D, M, C] BF16, weight [4, C] BF16,
 *          conv_states [M*B, 3, C] BF16 (mutated in-place),
 *          in_slots [D] INT32, out_sids [D] INT32
 * Output:  y [D, M, C] BF16
 */
struct CausalConv1dVerify950 : public Function {
  int64_t b_slots;

  explicit CausalConv1dVerify950(int64_t b_slots_) : b_slots(b_slots_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 5)
      throw exception("causal_conv1d_verify950: expects 5 inputs");
    return input[0].shape();
  }

  DType dtype(const TensorList &input) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "CausalConv1dVerify950(b_slots=" << b_slots << ')';
  }
};

inline auto causal_conv1d_verify950(int64_t b_slots) {
  return TensorBuildCurry<5>{std::make_unique<CausalConv1dVerify950>(b_slots)};
}

/**
 * Custom Ascend 950 M-step MTP verify fused GDN kernel (Lazy-Commit 2-bank):
 * Optionally replays replay_counts[d] (0..M-1) previously accepted steps from
 * replay_buf[sid] onto state[in_slots[d]], steps through M verify tokens in
 * registers, writes ONLY the single final state to state[out_slots[d]], and
 * saves M-1 compact replay entries to replay_buf[sid] (>2x less HBM traffic!).
 *
 * Inputs:  mixed_qkv [D, M, QKV] BF16, ba [D, M, 2*nv] BF16,
 *          neg_exp_a [nv] FP32, dt_bias [nv] FP32,
 *          state [2*B, nv, hd, hd] BF16 (mutated in-place),
 *          replay_buf [B, nv, M-1, 2*hd+16] BF16 (mutated in-place),
 *          in_slots [D] INT32, out_slots [D] INT32, replay_counts [D] INT32
 * Output:  out [D, M, nv, hd] BF16
 */
struct GdnVerifyFused950 : public Function {
  float   scale;
  int64_t nk;
  int64_t nv;
  int64_t head_dim;
  int64_t b_slots;
  float   eps;

  GdnVerifyFused950(float scale_, int64_t nk_, int64_t nv_, int64_t head_dim_,
    int64_t b_slots_, float eps_ = 1e-6F)
      : scale(scale_), nk(nk_), nv(nv_), head_dim(head_dim_), b_slots(b_slots_),
        eps(eps_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 9)
      throw exception("gdn_verify_fused950: expects 9 inputs");
    const auto &qkv = input[0].shape();
    if (qkv.size() != 3)
      throw exception("gdn_verify_fused950: mixed_qkv must be 3D [D, M, QKV]");
    return {qkv[0], qkv[1], nv, head_dim};
  }

  DType dtype(const TensorList &input) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "GdnVerifyFused950(nk=" << nk << ", nv=" << nv << ", hd=" << head_dim
       << ", b_slots=" << b_slots << ')';
  }
};

inline auto gdn_verify_fused950(float scale, int64_t nk, int64_t nv,
  int64_t head_dim, int64_t b_slots, float eps = 1e-6F) {
  return TensorBuildCurry<9>{std::make_unique<GdnVerifyFused950>(
    scale, nk, nv, head_dim, b_slots, eps)};
}

/**
 * Custom Ascend 950 fused QSA sparse GQA attention kernel (QsaSparseAttention950):
 * Single-launch MIX_AIC_1_2 kernel over physical KV slots with direct GM->L1
 * run-coalesced gather (contiguous 64-slot, 4-token QSA blocks, or arbitrary sparse),
 * 2-stage double-buffered Cube QK + Cube PV, FP32 SIMD online softmax, and
 * in-kernel SyncAll split-K merge.
 *
 * Inputs:
 *   [0] q     [R, Hq, 256]  BF16
 *   [1] k     [N, Hkv, 256] BF16
 *   [2] v     [N, Hkv, 256] BF16
 *   [3] slots [R, S]        INT32 (negative = padding, valid in [0, N))
 * Output:
 *   out [R, Hq, 256] BF16
 */
struct QsaSparseAttention950 : public Function {
  float softmax_scale;

  explicit QsaSparseAttention950(float softmax_scale_ = 0.0625F)
      : softmax_scale(softmax_scale_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 4)
      throw exception("qsa_sparse_attention950: expects 4 inputs (q, k, v, slots)");
    const auto &qs = input[0].shape();
    const auto &ks = input[1].shape();
    const auto &vs = input[2].shape();
    const auto &ss = input[3].shape();
    if (qs.size() != 3 || ks.size() != 3 || vs.size() != 3 || ss.size() != 2)
      throw exception("qsa_sparse_attention950: invalid input ranks");
    if (qs[2] != 256 || ks[2] != 256 || vs[2] != 256)
      throw exception("qsa_sparse_attention950: head_dim must be 256");
    if (ks != vs || qs[0] != ss[0] || ks[1] <= 0 || qs[1] % ks[1] != 0)
      throw exception("qsa_sparse_attention950: incompatible q/k/v/slots shapes");
    return qs;
  }

  DType dtype(const TensorList &input) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "QsaSparseAttention950(scale=" << softmax_scale << ')';
  }
};

inline auto qsa_sparse_attention950(float softmax_scale = 0.0625F) {
  return TensorBuildCurry<4>{
    std::make_unique<QsaSparseAttention950>(softmax_scale)};
}

/**
 * Custom Ascend 950 fused Slice + Add + ArgMax kernel (AddArgMax950):
 *   out[d, 0] = argmax_v (base_logits[step_idx, d, v] + bias[d, v])
 *
 * Inputs:
 *   [0] base_logits [gamma, D, V] BF16 (or [D, V] BF16 when step_idx == 0)
 *   [1] bias        [D, V] BF16
 * Output:
 *   out [D, 1] INT64
 */
struct AddArgMax950 : public Function {
  int64_t step_idx;

  explicit AddArgMax950(int64_t step_idx_ = 0) : step_idx(step_idx_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 2)
      throw exception("add_argmax950: expects 2 inputs (base_logits, bias)");
    const auto &bs = input[1].shape();
    if (bs.size() != 2 || bs[0] <= 0 || bs[1] <= 0)
      throw exception("add_argmax950: bias must be 2D [D, V]");
    return {bs[0], 1};
  }

  DType dtype(const TensorList & /*input*/) const override {
    return DType::INT64;
  }

  void dump(std::ostream &os) const override {
    os << "AddArgMax950(step_idx=" << step_idx << ')';
  }
};

inline auto add_argmax950(int64_t step_idx = 0) {
  return TensorBuildCurry<2>{std::make_unique<AddArgMax950>(step_idx)};
}

/**
 * Custom Ascend 950 64-bit-offset HBM FP8 PLE gather + LUT dequant:
 * Inputs:  table [N, D] UINT8, indices [T, H_ng] INT64, lut [256] BF16
 * Output:  out [T, H_ng * D] BF16
 */
struct PleGatherFp8950 : public Function {
  Shape shape(const TensorList &input) const override {
    if (input.size() != 3)
      throw exception("ple_gather_fp8950: expects 3 inputs (table, indices, lut)");
    const auto &ts = input[0].shape();
    const auto &is = input[1].shape();
    if (ts.size() != 2 || is.size() != 2)
      throw exception("ple_gather_fp8950: expects 2D table and 2D indices");
    return {is[0], is[1] * ts[1]};
  }
  DType dtype(const TensorList & /*input*/) const override {
    return DType::BF16;
  }
  void dump(std::ostream &os) const override {
    os << "PleGatherFp8950()";
  }
};

inline auto ple_gather_fp8950() {
  return TensorBuildCurry<3>{std::make_unique<PleGatherFp8950>()};
}

/**
 * Custom Ascend 950 fused Hyper-Connection mix post-op:
 *   out[t, d] = BF16((1/hc) * sum_c sigmoid(w_logits[t, c*H+d]) * h_norm[t, c*H+d])
 * Inputs: w_logits [T, hc*H] BF16, h_norm [T, hc*H] BF16
 * Output: out [T, H] BF16
 */
struct HcMixPost950 : public Function {
  int64_t hc_count;
  int64_t hidden_size;

  HcMixPost950(int64_t hc_count_, int64_t hidden_size_)
      : hc_count(hc_count_), hidden_size(hidden_size_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 2)
      throw exception("hc_mix_post950: expects 2 inputs (w_logits, h_norm)");
    const auto &ws = input[0].shape();
    if (ws.size() != 2 || ws[1] != hc_count * hidden_size)
      throw exception("hc_mix_post950: invalid input shape");
    return {ws[0], hidden_size};
  }
  DType dtype(const TensorList & /*input*/) const override {
    return DType::BF16;
  }
  void dump(std::ostream &os) const override {
    os << "HcMixPost950(hc=" << hc_count << ", H=" << hidden_size << ')';
  }
};

inline auto hc_mix_post950(int64_t hc_count, int64_t hidden_size) {
  return TensorBuildCurry<2>{
    std::make_unique<HcMixPost950>(hc_count, hidden_size)};
}

/**
 * Custom Ascend 950 fused Hyper-Connection combine + next GroupedGemmaRMSNorm:
 *   new_residual[t, c, :] = BF16(residual[t, c, :] + 2*sigmoid(inject_logits[t, c]) * block_out[t, :])
 *   next_h_norm[t, c, :]  = BF16(rms_norm(new_residual[t, c, :], eps) * next_norm_w[c, :])  (when emit_norm=1)
 * Inputs:  block_out [T, H], residual [T, hc*H], inject_logits [T, hc], next_norm_w [hc*H] (all BF16)
 * Outputs: new_residual [T, hc*H] BF16, next_h_norm [T, hc*H] BF16
 */
struct HcCombineNorm950Node : public MultiOutputBase {
  int64_t hc_count;
  int64_t hidden_size;
  float   eps;
  int64_t emit_norm;

  HcCombineNorm950Node(int64_t hc_count_, int64_t hidden_size_,
    float eps_ = 1e-6F, int64_t emit_norm_ = 1)
      : hc_count(hc_count_), hidden_size(hidden_size_), eps(eps_),
        emit_norm(emit_norm_) {}

  size_t n_outputs() const override { return 2; }

  Shape shape(const TensorList &input, size_t /*index*/) const override {
    if (input.size() != 4)
      throw exception("hc_combine_norm950: expects 4 inputs");
    const auto &rs = input[1].shape();
    if (rs.size() != 2 || rs[1] != hc_count * hidden_size)
      throw exception("hc_combine_norm950: invalid residual shape");
    return rs;
  }

  DType dtype(const TensorList & /*input*/, size_t /*index*/) const override {
    return DType::BF16;
  }

  void dump(std::ostream &os) const override {
    os << "HcCombineNorm950Node(hc=" << hc_count << ", H=" << hidden_size
       << ", emit_norm=" << emit_norm << ')';
  }
};

struct HcCombineNorm950Outputs {
  Tensor new_residual;
  Tensor next_h_norm;
};

struct HcCombineNorm950Builder {
  int64_t hc_count    = 4;
  int64_t hidden_size = 2048;
  float   eps         = 1e-6F;
  int64_t emit_norm   = 1;

  HcCombineNorm950Outputs operator()(const Tensor &block_out,
    const Tensor &residual, const Tensor &inject_logits,
    const Tensor &next_norm_w) const {
    auto node = std::make_shared<HcCombineNorm950Node>(
      hc_count, hidden_size, eps, emit_norm);
    TensorList inputs{block_out, residual, inject_logits, next_norm_w};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline HcCombineNorm950Builder hc_combine_norm950(int64_t hc_count,
  int64_t hidden_size, float eps = 1e-6F, int64_t emit_norm = 1) {
  return {hc_count, hidden_size, eps, emit_norm};
}

} // namespace forch::op
