#pragma once

// Qwen3.5 纯文本计算图（decode 路径，plan 见 docs/qwen3.5-decode-plan.md）。
//
// 结构（layer_types 按 3:1 交错，full_attention_interval=4）：
//   linear_attention 层 → Qwen35GatedDeltaNet（GDN decode：conv 单步更新 +
//     RecurrentGatedDeltaRule 融合核 + RMSNormGated）；
//   full_attention 层   → Qwen35Attention（GQA + q/k 零中心 RMSNorm +
//     输出门控 sigmoid(gate) + partial RoPE）。
//
// 与 qwen3 的关键差异：
//   - partial RoPE（rotary_dim = head_dim/4）：kernel 不支持窄表
//     （探针 tests/rope_partial.cpp case3 REJECTED），按 qwen3 双路径
//     结构作用于 head 末轴的前 rotary_dim 维 slice，其余维 cat 透传；
//   - q_proj 输出 2×(heads*head_dim)，每 head [q | gate]，注意力输出乘
//     sigmoid(gate) 后再过 o_proj；
//   - RMSNorm 权重零中心（y = norm(x) * (1 + w)），图内 +1，不动加载器；
//   - kernel 无内置 q/k l2norm（forch R1 测试参考不含 l2norm），模型图
//     内 fp32 预归一后再喂 RecurrentGatedDeltaRule。
//
// 两处 forch 布局陷阱（都踩过，症状都是「静默出错」而不是报错）：
//   - partial RoPE 的 eager 分支（fuse_rope=false）必须把 cos/sin reshape 成
//     [T,1,R] 再广播；直接传 [T,R] 会被 forch 的 broadcast_shape 漏检（它不比较
//     低秩输入的最左维），rows==H 时静默错值、其余 rows 到 GE 编译期才报
//     E80013。
//   - Full attention 的投影、RoPE 和 KV cache 均采用 [T,N,D]。
//     FIA 直接消费 token-major 数据；仅 eager attention 边界转为 [N,T,D]。
//     两种布局不能直接用 reshape 相互替代。
//
// 状态写回的图连接：forch 从图输出反向遍历建图，悬空节点不进图。因此
// GDN 层的 state/conv scatter 写回节点由 GDNCache 暂存，runner 在
// 建图后经 append_write_back 注册为具名图输出，执行期的原地写入才会
// 发生；调用方无须消费这些输出，仅需注册。
//
// 权重命名对齐 HF checkpoint（model.language_model.*）；vision/mtp 键
// 不注册即跳过。各 GDNCache 的 name 必须逐层唯一（占位符按名匹配）。

#include "../../cache/full-attention.hpp"
#include "../../cache/gdn.hpp"
#include "../../engine/config.hpp"
#include "../common/attention/attention.hpp"
#include "../common/attention/eager-attention-gdn-decode.hpp"
#include "../common/attention/flash-attention-gdn-bsnd.hpp"
#include "../common/runner.hpp"

#include "../common/lm-head.hpp"
#include "../common/mlp.hpp"
#include "../common/moe.hpp"
#include "../common/norm.hpp"
#include "../common/rope.hpp"
#include "config-qwen3.5.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <forch/forch.hpp>
#include <forch/nn/embedding.hpp>
#include <forch/nn/linear.hpp>
#include <forch/nn/module.hpp>
#include <forch/nn/parallel_linear.hpp>
#include <forch/nn/parameter.hpp>
#include <forch/ops/batched_mat_mul.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/causal_conv1d.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/custom_ops_950.hpp>
#include <forch/ops/exp.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/mat_mul.hpp>
#include <forch/ops/mxfp8_ops.hpp>
#include <forch/ops/permute.hpp>
#include <forch/ops/repeat.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/rms_norm.hpp>
#include <forch/ops/rotary_position_embedding.hpp>
#include <forch/ops/rsqrt.hpp>
#include <forch/ops/sigmoid.hpp>
#include <forch/ops/slice.hpp>
#include <forch/ops/softmax.hpp>
#include <forch/ops/softplus.hpp>
#include <forch/ops/split.hpp>

namespace finer::models::qwen35 {

using cache::FullAttentionCache;
using cache::GDNCache;
struct Qwen35CacheView {
  cache::FullAttentionCache *kv  = nullptr;
  cache::GDNCache           *gdn = nullptr;
};

// ── 零中心 RMSNorm：y = rms_norm(x) * (1 + w) ────────────────────────────
// Load-time host fold of (1 + w) into BF16 eliminates 161 Cast + 161 Add ops
// per forward step while keeping exact BF16 semantics.
struct RMSNormZeroCentered : public forch::nn::Module {
  forch::nn::Parameter *weight;
  float                 eps;

  RMSNormZeroCentered(int64_t dim, float eps) : eps(eps) {
    weight = register_loadable(
      "weight", forch::nn::Parameter({dim}, forch::DType::BF16));
  }

  static uint16_t f32_to_bf16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    uint32_t lsb = (bits >> 16U) & 1U;
    return static_cast<uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
  }
  static float bf16_to_f32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16U;
    float    v    = 0.0F;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    const auto  w    = weight->get();
    const auto *cst  = dynamic_cast<const forch::op::Const *>(w.get_op());
    if (cst && w.dtype() == forch::DType::BF16) {
      const int64_t        dim = w.shape()[0];
      const auto          *src = reinterpret_cast<const uint16_t *>(cst->buffer());
      std::vector<uint8_t> bytes(static_cast<size_t>(dim) * 2);
      auto                *dst = reinterpret_cast<uint16_t *>(bytes.data());
      for (int64_t i = 0; i < dim; ++i)
        dst[i] = f32_to_bf16(bf16_to_f32(src[i]) + 1.0F);
      weight->set(forch::Tensor({},
                    std::make_unique<forch::nn::WeightShard::ShardConstant>(
                      std::move(bytes), w.shape(), forch::DType::BF16)),
        prefix.empty() ? "weight" : prefix + ".weight");
      folded_ = true;
    }
  }

  forch::Tensor forward(const forch::Tensor &input) const {
    if (folded_)
      return forch::op::rms_norm(eps)(input, weight->get());
    auto dim  = weight->get().shape()[0];
    auto ones = forch::op::load_from_vector(
                  std::vector<float>(static_cast<size_t>(dim), 1.0F), {dim})
      | forch::op::cast(forch::DType::BF16);
    return forch::op::rms_norm(eps)(input, forch::op::add(weight->get(), ones));
  }

  bool folded_ = false;
};

// ── GDN 输出归一：y = rms_norm(x) * w * silu(gate)（先 norm 后门控）──────
// 权重为普通权重（非零中心），顺序与常见 gated-norm 相反，照抄 HF
// Qwen3_5RMSNormGated。norm.weight 的存储 dtype 随检查点不同（0.8B /
// Qwen3.5-27B 存 F32，Qwen3.8-27B 系存 BF16），由 gdn_param_dtype 显式指定
// 并在注册时对齐（零拷贝）；归一要求 BF16，已是 BF16 直用，F32 则图内 cast。
struct RMSNormGated : public forch::nn::Module {
  forch::nn::Parameter *weight;
  float                 eps;
  bool                  use_sigmoid_gate = false;

  RMSNormGated(int64_t dim, float eps,
    forch::DType weight_dtype = forch::DType::FP32,
    bool use_sigmoid_gate_ = false)
      : eps(eps), use_sigmoid_gate(use_sigmoid_gate_) {
    weight =
      register_loadable("weight", forch::nn::Parameter({dim}, weight_dtype));
  }

  forch::Tensor forward(
    const forch::Tensor &x, const forch::Tensor &gate) const {
    auto w  = weight->get();
    auto wb = w.dtype() == forch::DType::BF16
      ? w
      : w | forch::op::cast(forch::DType::BF16);
    auto n  = forch::op::rms_norm(eps)(x, wb);
    auto g  = use_sigmoid_gate ? forch::op::sigmoid()(gate)
                               : forch::op::silu(gate);
    return forch::op::mul(n, g);
  }
};

// ── partial RoPE 表：inv_freq[rotary_dim/2]，cos/sin [T, rotary_dim] ────
// 纯文本下 mrope 三行位置相同，交错合成退化为标准 partial rope，无需 3D。
struct Qwen35RotaryEmbedding : public forch::nn::Module {
  forch::Tensor inv_freq;
  int64_t       rotary_dim;

  static forch::Tensor compute_inv_freq(float theta, int64_t rotary_dim) {
    auto               half = static_cast<size_t>(rotary_dim / 2);
    std::vector<float> freqs(half);
    for (size_t i = 0; i < half; i++) {
      auto exp = static_cast<float>(i * 2) / static_cast<float>(rotary_dim);
      freqs[i] = 1.0F / std::pow(theta, exp);
    }
    return forch::op::load_from_vector(
      std::move(freqs), {1, static_cast<int64_t>(half)});
  }

  Qwen35RotaryEmbedding(const Qwen35Config &config)
      : inv_freq(compute_inv_freq(config.rope_theta, config.rotary_dim)),
        rotary_dim(config.rotary_dim) {}

  // position_ids: [T] → cos/sin: [T, rotary_dim] BF16（配对两半共用同一值）
  std::pair<forch::Tensor, forch::Tensor> forward(
    const forch::Tensor &position_ids) const {
    auto p = position_ids | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({position_ids.shape()[0], 1});
    auto emb = forch::op::mat_mul()(p, inv_freq) | forch::op::repeat({1, 2});
    return {emb | forch::op::cos | forch::op::cast(forch::DType::BF16),
      emb | forch::op::sin | forch::op::cast(forch::DType::BF16)};
  }
};

// ── full-attention 层：GQA + 输出门控 + partial RoPE ─────────────────────
// Model layer owns QKV/gate projections, Q/K norm, partial RoPE and cache
// writes. common/attention returns unprojected attention; sigmoid gating and
// o_proj remain here because they are part of the checkpoint's model
// computation.
struct Qwen35Attention : public forch::nn::Module {
  int64_t head_dim;
  int64_t num_heads;
  int64_t num_key_value_heads;
  int64_t num_key_value_groups;
  int64_t rotary_dim;
  float   scaling;
  bool    attn_output_gate;
  bool    fuse_rope;

  forch::nn::QKVParallelLinear  qkv_proj;
  forch::nn::RowParallelLinear *o_proj;
  RMSNormZeroCentered          *q_norm;
  RMSNormZeroCentered          *k_norm;

  Qwen35Attention(
    const Qwen35Config &config, const engine::EngineConfig &engine_config)
      : head_dim(config.head_dim), rotary_dim(config.rotary_dim),
        scaling(1.0F / std::sqrt(static_cast<float>(config.head_dim))),
        attn_output_gate(config.attn_output_gate),
        qkv_proj(config.hidden_size, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, engine_config.tp,
          config.attention_bias, forch::DType::BF16,
          config.attn_output_gate ? 2 : 1) {
    num_heads            = qkv_proj.local_query_heads();
    num_key_value_heads  = qkv_proj.local_key_value_heads();
    num_key_value_groups = num_heads / num_key_value_heads;
    o_proj               = register_loadable("o_proj",
                    forch::nn::RowParallelLinear(config.num_attention_heads * config.head_dim,
                      config.hidden_size, engine_config.tp, config.attention_bias,
                      forch::DType::BF16));
    q_norm               = register_loadable(
      "q_norm", RMSNormZeroCentered(config.head_dim, config.rms_norm_eps));
    k_norm = register_loadable(
      "k_norm", RMSNormZeroCentered(config.head_dim, config.rms_norm_eps));

    fuse_rope = engine_config.optimization.fuse_rope;
  }

  // TODO: see Qwen3Attention::load.
  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    qkv_proj.load(loader, prefix);
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    qkv_proj.convert_to_mxfp8(backend, include_bf16);
    if (o_proj->is_fp8())
      o_proj->convert_to_mxfp8(backend);
    else if (include_bf16)
      o_proj->convert_bf16_to_mxfp8(backend);
  }

  // partial RoPE：head 末轴前 rotary_dim 维旋转，其余透传（qwen3 双路径结构）
  forch::Tensor rope_partial(const forch::Tensor &qk, const forch::Tensor &cos,
    const forch::Tensor &sin, int64_t table_rows) const {
    auto parts  = forch::op::split_v(qk, {rotary_dim, head_dim - rotary_dim}, -1);
    auto qk_rot = std::move(parts[0]);
    auto qk_pas = std::move(parts[1]);

    // eager 分支与 fused 分支用同一种广播形状 [rows,1,R]。
    // 若直接传 [rows,R]：forch 的 broadcast_shape 有 off-by-one（比到最左维时
    // `shape().size() > i`
    // 为假，低秩输入的最左维不参与比较），所以它**不会报错**：
    //   rows == 1  → GE 广播成 [1,1,R]，恰好正确（所以长期没暴露）；
    //   rows == H  → GE 把 [rows,R] 当 [1,rows,R]，cos 第 r 行乘到第 r 个
    //   head，
    //                **静默错值**（实测 rows=8=H 时与正确值差 1.25）；
    //   其余 rows  → 到 GE 编译期才报
    //                E80013 "could not be broadcast together"。
    auto cos3 = cos | forch::op::reshape({table_rows, 1, rotary_dim});
    auto sin3 = sin | forch::op::reshape({table_rows, 1, rotary_dim});

    forch::Tensor qk_roped = fuse_rope ? [&] {
      return forch::op::rotary_position_embedding(
        forch::op::RotaryPositionEmbedding::Mode::Half)(qk_rot, cos3, sin3);
    }()
                                       : apply_rope_half(qk_rot, cos3, sin3);
    return forch::op::cat(2)(qk_roped, qk_pas);
  }

  forch::Tensor forward_from_qkv(int64_t rows,
    std::array<forch::Tensor, 3> qkv_outs,
    std::pair<forch::Tensor, forch::Tensor> position_embeddings,
    FullAttentionCache &kv, const ForwardInputs &in) const {
    auto [cos, sin]            = std::move(position_embeddings);
    auto [q_raw, k_raw, v_raw] = std::move(qkv_outs);
    auto qg                    = q_raw
      | forch::op::reshape(
        {rows, num_heads, (attn_output_gate ? 2 : 1) * head_dim});
    auto [q, gate] = attn_output_gate
      ? [&]() -> std::pair<forch::Tensor, forch::Tensor> {
          auto qg_parts = forch::op::split_d(qg, 2, -1);
          return {std::move(qg_parts[0]),
            std::move(qg_parts[1])
              | forch::op::reshape({rows, num_heads * head_dim})};
        }()
      : std::pair<forch::Tensor, forch::Tensor>{qg,
          forch::op::load_from_vector(
            std::vector<float>(
              static_cast<size_t>(rows * num_heads * head_dim), 1.0F),
            {rows, num_heads * head_dim})
            | forch::op::cast(forch::DType::BF16)};

    auto query_states = q_norm->forward(q);
    auto key_states   = k_norm->forward(
      k_raw | forch::op::reshape({rows, num_key_value_heads, head_dim}));
    auto value_states =
      v_raw | forch::op::reshape({rows, num_key_value_heads, head_dim});

    // partial RoPE（q/k 各切一次）
    query_states = rope_partial(query_states, cos, sin, rows);
    key_states   = rope_partial(key_states, cos, sin, rows);

    std::tie(key_states, value_states) =
      kv.update(key_states, value_states, *in.attention);
    auto attn_output = full_attention(in.attention_type, *in.attention,
      query_states, key_states, value_states, scaling);

    // 输出门控：attn_out * sigmoid(gate)，再 o_proj
    attn_output =
      attn_output | forch::op::reshape({rows, num_heads * head_dim});
    attn_output = forch::op::mul(attn_output, forch::op::sigmoid()(gate));
    return attn_output | *o_proj;
  }

  forch::Tensor forward_prequant(const forch::nn::Fp8QuantizedInput &qx,
    std::pair<forch::Tensor, forch::Tensor> position_embeddings,
    FullAttentionCache &kv, const ForwardInputs &in) const {
    return forward_from_qkv(qx.orig_shape[0], qkv_proj.forward_prequant(qx),
      std::move(position_embeddings), kv, in);
  }

  forch::Tensor forward(const forch::Tensor &hidden_states,
    std::pair<forch::Tensor, forch::Tensor>  position_embeddings,
    FullAttentionCache &kv, const ForwardInputs &in) {
    return forward_from_qkv(hidden_states.shape()[0],
      qkv_proj.forward(hidden_states), std::move(position_embeddings), kv, in);
  }
};

// ── Gated DeltaNet 层（decode 单步）───────────────────────────────────────
// per-token 数据流：
//   in_proj_qkv → causal conv1d 单步更新(4-tap) + silu → 切 q/k/v
//   in_proj_b/a → β = sigmoid(b)；g = −exp(A_log)·softplus(a + dt_bias)
//   RecurrentGatedDeltaRule（kernel 隐式 v/k head repeat；q/k 需先 l2norm）
//   → RMSNormGated(out, z) → out_proj
//
// 状态写回：scatter 节点由 GDNCache 暂存、runner 注册为图输出才会
// 被执行（见文件头说明）。全池覆盖 —— kernel 的 ref_state 未触块原样
// 拷贝，conv 全 batch 计算，FREE 槽的垃圾写在自己的块里，槽重用时
// reset_slot 清零。
// Model layer owns projections, convolution, Q/K L2 norm, learned beta/decay,
// state write-back and output gating/projection. common/attention owns only
// the recurrence, padding validity and kernel-specific state layout adaptation.
struct Qwen35GatedDeltaNet : public forch::nn::Module {
  int64_t num_v_heads;
  int64_t num_k_heads;
  int64_t head_k_dim;
  int64_t head_v_dim;
  int64_t key_dim;
  int64_t value_dim;
  int64_t conv_channels;
  int64_t conv_kernel;
  float   eps;

  forch::nn::Linear               *in_proj_qkv;   // [H, 2*key_dim + value_dim]
  forch::nn::ColumnParallelLinear *in_proj_z;     // [H, value_dim]
  forch::nn::ColumnParallelLinear *in_proj_b;     // [H, Nv]
  forch::nn::ColumnParallelLinear *in_proj_a;     // [H, Nv]
  forch::nn::RowParallelLinear    *out_proj;      // [value_dim, H]
  forch::nn::Parameter            *conv1d_weight; // [C, 1, K]，depthwise
  forch::nn::Parameter *A_log; // [Nv] 存储 dtype 随检查点（gdn_param_dtype）
  forch::nn::Parameter *dt_bias; // [Nv]
  RMSNormGated         *norm;    // dim = Dv

  forch::ProcessGroup          group;
  bool                         is_mxfp8_ = false;
  std::optional<forch::Tensor> merged_qkvz_fp8_w_;
  std::optional<forch::Tensor> merged_qkvz_fp8_s_;
  std::optional<forch::Tensor> merged_qkvz_bf16_w_;
  std::optional<forch::Tensor> merged_ba_w_;
  std::optional<forch::Tensor> conv1d_weight_kc_;
  std::optional<forch::Tensor> neg_exp_a_log_;
  std::optional<forch::Tensor> dt_bias_f32_;

  bool is_mxfp8() const {
    return is_mxfp8_;
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    if (merged_qkvz_fp8_w_ && merged_qkvz_fp8_s_ && !is_mxfp8_) {
      auto [w_mx, s_mx] = backend.upload_mxfp8_from_block128(
        *merged_qkvz_fp8_w_, *merged_qkvz_fp8_s_);
      merged_qkvz_fp8_w_ = std::move(w_mx);
      merged_qkvz_fp8_s_ = std::move(s_mx);
      in_proj_qkv->release_fp8_host_weights();
      in_proj_z->release_fp8_host_weights();
      is_mxfp8_ = true;
    } else if (in_proj_qkv->is_fp8() && in_proj_z->is_fp8() && !is_mxfp8_) {
      in_proj_qkv->convert_to_mxfp8(backend);
      in_proj_z->convert_to_mxfp8(backend);
      is_mxfp8_ = true;
    } else if (include_bf16 && merged_qkvz_bf16_w_ && !is_mxfp8_
      && merged_qkvz_bf16_w_->dtype() == forch::DType::BF16
      && merged_qkvz_bf16_w_->shape().size() == 2
      && merged_qkvz_bf16_w_->shape()[1] % 64 == 0) {
      auto [w_mx, s_mx]  = backend.upload_mxfp8_from_bf16(*merged_qkvz_bf16_w_);
      merged_qkvz_fp8_w_ = std::move(w_mx);
      merged_qkvz_fp8_s_ = std::move(s_mx);
      merged_qkvz_bf16_w_.reset();
      is_mxfp8_ = true;
    }
    // Keep merged_ba_w_ (in_proj_b/a) in exact BF16 per checkpoint modules_to_not_convert:
    // GDN decay g = -exp(A_log) * softplus(a + dt_bias) is exponentially sensitive to quantization.
    if (out_proj->is_fp8()) {
      out_proj->convert_to_mxfp8(backend);
    } else if (include_bf16) {
      out_proj->convert_bf16_to_mxfp8(backend);
    }
  }

  // TP splits K and V heads; each rank keeps whole heads of every packed
  // q/k/v segment, so the local recurrence needs no communication.
  Qwen35GatedDeltaNet(
    const Qwen35Config &config, const engine::EngineConfig &engine_config)
      : num_v_heads(
          config.linear_num_value_heads / engine_config.tp.world_size()),
        num_k_heads(
          config.linear_num_key_heads / engine_config.tp.world_size()),
        head_k_dim(config.linear_key_head_dim),
        head_v_dim(config.linear_value_head_dim),
        key_dim(num_k_heads * head_k_dim), value_dim(num_v_heads * head_v_dim),
        conv_channels(2 * key_dim + value_dim),
        conv_kernel(config.linear_conv_kernel_dim), eps(config.rms_norm_eps),
        group(engine_config.tp) {
    if (config.linear_num_key_heads % group.world_size()
      || config.linear_num_value_heads % config.linear_num_key_heads)
      throw std::invalid_argument("Qwen3.5: GDN heads incompatible with TP");
    in_proj_qkv = register_loadable("in_proj_qkv",
      forch::nn::Linear(
        config.hidden_size, conv_channels, false, forch::DType::BF16));
    in_proj_z   = register_loadable("in_proj_z",
        forch::nn::ColumnParallelLinear(config.hidden_size, config.value_dim,
          group, false, forch::DType::BF16));
    in_proj_b   = register_loadable("in_proj_b",
        forch::nn::ColumnParallelLinear(config.hidden_size,
          config.linear_num_value_heads, group, false, forch::DType::BF16));
    in_proj_a   = register_loadable("in_proj_a",
        forch::nn::ColumnParallelLinear(config.hidden_size,
          config.linear_num_value_heads, group, false, forch::DType::BF16));
    out_proj    = register_loadable("out_proj",
         forch::nn::RowParallelLinear(config.value_dim, config.hidden_size, group,
           false, forch::DType::BF16));
    conv1d_weight =
      register_loadable("conv1d.weight", // checkpoint 键带 .weight 后缀
        forch::nn::Parameter(
          {conv_channels, 1, conv_kernel}, forch::DType::BF16));
    A_log = register_loadable(
      "A_log", forch::nn::Parameter({num_v_heads}, config.gdn_param_dtype));
    dt_bias = register_loadable(
      "dt_bias", forch::nn::Parameter({num_v_heads}, forch::DType::BF16));
    norm = register_loadable("norm",
      RMSNormGated(head_v_dim, eps, config.gdn_param_dtype,
        config.output_gate_type == "sigmoid"));
  }

  // Packed q|k|v rows (in_proj_qkv, conv1d) take this rank's slice of each
  // segment; per-head vectors take this rank's heads. ColumnParallel children
  // shard themselves.
  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    struct Shards final : forch::nn::Loader {
      forch::nn::Loader         *source;
      const Qwen35GatedDeltaNet &layer;
      std::string                prefix;
      Shards(forch::nn::Loader *source, const Qwen35GatedDeltaNet &layer,
        std::string prefix)
          : source(source), layer(layer),
            prefix(prefix.empty() ? "" : prefix + ".") {}
      forch::Tensor load(const std::string &name) override {
        using forch::nn::WeightShard;
        auto       tensor = source->load(name);
        const auto key    = name.substr(prefix.size());
        const auto size   = layer.group.world_size(),
                   rank   = layer.group.rank_id();
        if (key == "A_log" || key == "dt_bias")
          return WeightShard::shard(
            tensor, 0, rank * layer.num_v_heads, layer.num_v_heads);
        if (key == "in_proj_qkv.weight_scale_inv") {
          constexpr int64_t kBlk = forch::nn::kFp8BlockSize;
          if (layer.key_dim % kBlk != 0 || layer.value_dim % kBlk != 0)
            throw forch::exception(
              "Qwen35GatedDeltaNet: FP8 GDN dims must divide 128 for TP");
          std::vector<uint8_t> bytes;
          int64_t              start = 0;
          for (auto count :
            {layer.key_dim / kBlk, layer.key_dim / kBlk,
              layer.value_dim / kBlk}) {
            auto part =
              WeightShard::shard(tensor, 0, start + rank * count, count);
            const auto &segment =
              static_cast<const WeightShard::ShardConstant *>(part.get_op())
                ->data;
            bytes.insert(bytes.end(), segment.begin(), segment.end());
            start += count * size;
          }
          auto shape = tensor.shape();
          shape[0]   = layer.conv_channels / kBlk;
          return forch::Tensor({},
            std::make_unique<WeightShard::ShardConstant>(
              std::move(bytes), shape, tensor.dtype()));
        }
        if (key != "in_proj_qkv.weight" && key != "conv1d.weight")
          return tensor;
        std::vector<uint8_t> bytes;
        int64_t              start = 0;
        for (auto count : {layer.key_dim, layer.key_dim, layer.value_dim}) {
          auto part =
            WeightShard::shard(tensor, 0, start + rank * count, count);
          const auto &segment =
            static_cast<const WeightShard::ShardConstant *>(part.get_op())
              ->data;
          bytes.insert(bytes.end(), segment.begin(), segment.end());
          start += count * size;
        }
        auto shape = tensor.shape();
        shape[0]   = layer.conv_channels;
        return forch::Tensor({},
          std::make_unique<WeightShard::ShardConstant>(
            std::move(bytes), shape, tensor.dtype()));
      }
    } shards(loader, *this, prefix);
    if (group.world_size() == 1)
      forch::nn::Module::load(loader, prefix);
    else
      forch::nn::Module::load(&shards, prefix);

    // Pre-transpose conv1d weight [C, 1, K] -> [K, C] once on host for native
    // CausalConv1d (eliminates runtime Permute and matches [W, D] contract).
    {
      const auto  w   = conv1d_weight->get();
      const auto *cst = dynamic_cast<const forch::op::Const *>(w.get_op());
      if (cst && w.dtype() == forch::DType::BF16) {
        const auto          *src = reinterpret_cast<const uint16_t *>(cst->buffer());
        std::vector<uint8_t> bytes(
          static_cast<size_t>(conv_kernel * conv_channels) * 2);
        auto *dst = reinterpret_cast<uint16_t *>(bytes.data());
        for (int64_t c = 0; c < conv_channels; ++c)
          for (int64_t k = 0; k < conv_kernel; ++k)
            dst[k * conv_channels + c] = src[c * conv_kernel + k];
        conv1d_weight_kc_ = forch::Tensor({},
          std::make_unique<forch::nn::WeightShard::ShardConstant>(
            std::move(bytes), forch::Shape{conv_kernel, conv_channels},
            forch::DType::BF16));
      }
    }
    // Zero-copy dim-0 merge of FP8 or BF16 in_proj_qkv + in_proj_z into one matmul.
    if (in_proj_qkv->is_fp8() && in_proj_z->is_fp8()
      && !in_proj_qkv->has_bias() && !in_proj_z->has_bias()) {
      merged_qkvz_fp8_w_ = forch::op::concat_consts_dim0(
        {in_proj_qkv->raw_weight(), in_proj_z->weight()});
      merged_qkvz_fp8_s_ = forch::op::concat_consts_dim0(
        {in_proj_qkv->fp8_scale_inv(), in_proj_z->fp8_scale_inv()});
    } else if (!in_proj_qkv->is_fp8() && !in_proj_z->is_fp8()
      && !in_proj_qkv->has_bias() && !in_proj_z->has_bias()
      && in_proj_qkv->raw_weight().dtype() == in_proj_z->weight().dtype()) {
      merged_qkvz_bf16_w_ = forch::op::concat_consts_dim0(
        {in_proj_qkv->raw_weight(), in_proj_z->weight()});
    }
    // Zero-copy dim-0 merge of BF16 in_proj_b + in_proj_a into one matmul.
    if (!in_proj_b->is_fp8() && !in_proj_a->is_fp8() && !in_proj_b->has_bias()
      && !in_proj_a->has_bias()
      && in_proj_b->weight().dtype() == in_proj_a->weight().dtype()) {
      merged_ba_w_ = forch::op::concat_consts_dim0(
        {in_proj_b->weight(), in_proj_a->weight()});
    }
    // Pre-compute -exp(A_log) and dt_bias in FP32 once on host (eliminates
    // 48 Cast + 48 Exp + 48 Neg + 48 Cast = 192 ops/step).
    {
      const auto  al  = A_log->get();
      const auto *cst = dynamic_cast<const forch::op::Const *>(al.get_op());
      if (cst && (al.dtype() == forch::DType::FP32 || al.dtype() == forch::DType::BF16)) {
        std::vector<float> neg_exp(static_cast<size_t>(num_v_heads));
        if (al.dtype() == forch::DType::FP32) {
          const auto *src = reinterpret_cast<const float *>(cst->buffer());
          for (int64_t i = 0; i < num_v_heads; ++i)
            neg_exp[i] = -std::exp(src[i]);
        } else {
          const auto *src = reinterpret_cast<const uint16_t *>(cst->buffer());
          for (int64_t i = 0; i < num_v_heads; ++i)
            neg_exp[i] = -std::exp(RMSNormZeroCentered::bf16_to_f32(src[i]));
        }
        std::vector<uint8_t> bytes(neg_exp.size() * sizeof(float));
        std::memcpy(bytes.data(), neg_exp.data(), bytes.size());
        neg_exp_a_log_ = forch::Tensor({},
          std::make_unique<forch::nn::WeightShard::ShardConstant>(
            std::move(bytes), forch::Shape{num_v_heads}, forch::DType::FP32));
      }
      const auto  dtb = dt_bias->get();
      const auto *dcst = dynamic_cast<const forch::op::Const *>(dtb.get_op());
      if (dcst && (dtb.dtype() == forch::DType::FP32 || dtb.dtype() == forch::DType::BF16)) {
        std::vector<float> db(static_cast<size_t>(num_v_heads));
        if (dtb.dtype() == forch::DType::FP32) {
          const auto *src = reinterpret_cast<const float *>(dcst->buffer());
          std::copy_n(src, num_v_heads, db.data());
        } else {
          const auto *src = reinterpret_cast<const uint16_t *>(dcst->buffer());
          for (int64_t i = 0; i < num_v_heads; ++i)
            db[i] = RMSNormZeroCentered::bf16_to_f32(src[i]);
        }
        std::vector<uint8_t> bytes(db.size() * sizeof(float));
        std::memcpy(bytes.data(), db.data(), bytes.size());
        dt_bias_f32_ = forch::Tensor({},
          std::make_unique<forch::nn::WeightShard::ShardConstant>(
            std::move(bytes), forch::Shape{num_v_heads}, forch::DType::FP32));
      }
    }
  }

  // Exact L2Norm via single fused RmsNorm:
  //   RmsNorm(x, gamma=1/sqrt(D), eps'=1e-6/D) == x / sqrt(sum(x^2) + 1e-6)
  // Replaces 7 ops (Cast+Mul+BMM+Add+Rsqrt+Mul+Cast) with 1 AI Core kernel.
  static forch::Tensor l2norm(const forch::Tensor &x, int64_t dim) {
    if (x.dtype() == forch::DType::BF16) {
      const uint16_t inv_bf16 =
        RMSNormZeroCentered::f32_to_bf16(1.0F / std::sqrt(static_cast<float>(dim)));
      std::vector<uint8_t> bytes(static_cast<size_t>(dim) * 2);
      auto                *p = reinterpret_cast<uint16_t *>(bytes.data());
      std::fill(p, p + dim, inv_bf16);
      auto gamma = forch::Tensor({},
        std::make_unique<forch::nn::WeightShard::ShardConstant>(
          std::move(bytes), forch::Shape{dim}, forch::DType::BF16));
      return forch::op::rms_norm(1e-6F / static_cast<float>(dim))(x, gamma);
    }
    auto xf   = x | forch::op::cast(forch::DType::FP32);
    auto sq   = forch::op::mul(xf, xf);
    auto ones = forch::op::load_from_vector(
      std::vector<float>(static_cast<size_t>(dim), 1.0F), {dim, 1});
    auto ssq   = forch::op::batched_mat_mul()(sq, ones); // [..., 1]
    auto eps_t = forch::op::load_from_vector(std::vector<float>{1e-6F}, {1});
    auto inv   = forch::op::rsqrt()(forch::op::add(ssq, eps_t));
    return forch::op::mul(xf, inv) | forch::op::cast(forch::DType::BF16);
  }

  forch::Tensor forward(const forch::Tensor &hidden_states, GDNCache &cache,
    const cache::GDNInputs &in, bool fused) {
    auto rows = hidden_states.shape()[0];

    std::optional<forch::Tensor> ba_merged;
    auto [qkv_mixed, z_raw] = (merged_qkvz_fp8_w_ && merged_qkvz_fp8_s_)
      ? [&]() -> std::pair<forch::Tensor, forch::Tensor> {
          auto qx   = is_mxfp8_
              ? forch::nn::fp8_quantize_input_mx(hidden_states)
              : forch::nn::fp8_quantize_input(hidden_states);
          auto qkvz = forch::nn::fp8_matmul_prequant(
            qx, *merged_qkvz_fp8_w_, *merged_qkvz_fp8_s_, nullptr);
          auto parts = forch::op::split_v(qkvz, {conv_channels, value_dim}, -1);
          return {std::move(parts[0]), std::move(parts[1])};
        }()
      : (in_proj_qkv->is_fp8() && in_proj_z->is_fp8())
      ? [&]() -> std::pair<forch::Tensor, forch::Tensor> {
          auto qx = is_mxfp8_
            ? forch::nn::fp8_quantize_input_mx(hidden_states)
            : forch::nn::fp8_quantize_input(hidden_states);
          return {in_proj_qkv->forward_prequant(qx),
            in_proj_z->forward_prequant(qx)};
        }()
      : merged_qkvz_bf16_w_
      ? [&]() -> std::pair<forch::Tensor, forch::Tensor> {
          auto qkvz  = forch::op::mat_mul(false, true)(
            hidden_states, *merged_qkvz_bf16_w_);
          auto parts = forch::op::split_v(qkvz, {conv_channels, value_dim}, -1);
          return {std::move(parts[0]), std::move(parts[1])};
        }()
      : std::pair<forch::Tensor, forch::Tensor>{
          in_proj_qkv->forward(hidden_states),
          in_proj_z->forward(hidden_states)};
    if (!ba_merged && merged_ba_w_) {
      ba_merged = forch::op::mat_mul(false, true)(hidden_states, *merged_ba_w_);
    }
    return forward_after_proj(std::move(qkv_mixed), std::move(z_raw),
      std::move(ba_merged), &hidden_states, rows, hidden_states.dtype(), cache,
      in, fused);
  }

  forch::Tensor forward_after_proj(forch::Tensor qkv_mixed, forch::Tensor z_raw,
    std::optional<forch::Tensor> ba_merged, const forch::Tensor *hidden_states,
    int64_t rows, forch::DType out_dtype, GDNCache &cache,
    const cache::GDNInputs &in, bool fused) {
    auto z = z_raw | forch::op::reshape({rows, num_v_heads, head_v_dim});

    std::optional<forch::Tensor> gdn_out_opt;
    if (in.verify) {
      if (!fused || !conv1d_weight_kc_ || !neg_exp_a_log_ || !dt_bias_f32_
        || !in.verify_in_slots || !in.verify_out_sids
        || !in.verify_state_in_slots || !in.verify_state_out_slots
        || !in.verify_replay_counts || head_k_dim != 128 || head_v_dim != 128
        || in.verify_m <= 1 || rows % in.verify_m != 0)
        throw forch::exception("qwen3.5: invalid GDN verify configuration");
      const int64_t d     = rows / in.verify_m;
      const int64_t m     = in.verify_m;
      const float   scale = 1.0F / std::sqrt(static_cast<float>(head_k_dim));
      auto          qkv3  = qkv_mixed | forch::op::reshape({d, m, conv_channels});
      auto          cc_y  = forch::op::causal_conv1d_verify950(cache.slots())(
        qkv3, *conv1d_weight_kc_, cache.conv_state(), *in.verify_in_slots,
        *in.verify_out_sids);
      auto ba2 = ba_merged
        ? *ba_merged
        : forch::op::cat(1)(in_proj_b->forward(*hidden_states),
            in_proj_a->forward(*hidden_states));
      auto ba3 = ba2 | forch::op::reshape({d, m, 2 * num_v_heads});
      auto vout = forch::op::gdn_verify_fused950(
        scale, num_k_heads, num_v_heads, head_k_dim, cache.slots(), 1e-6F)(
        cc_y, ba3, *neg_exp_a_log_, *dt_bias_f32_, cache.state_all(),
        cache.replay_buf(), *in.verify_state_in_slots,
        *in.verify_state_out_slots, *in.verify_replay_counts);
      gdn_out_opt = vout | forch::op::reshape({rows, num_v_heads, head_v_dim});
      cache.update_inplace(cc_y, *gdn_out_opt);
    } else {
    std::optional<forch::Tensor> mixed_opt;
    std::optional<forch::Tensor> conv_next_opt;
    bool                         used_native_conv = false;
    if (fused && conv1d_weight_kc_) {
      used_native_conv = true;
      if (in.chunked) {
        auto cc = forch::op::causal_conv1d("silu", -1)(qkv_mixed,
          *conv1d_weight_kc_, cache.conv_state(), *in.conv_qsl, *in.conv_cidx,
          *in.conv_init);
        mixed_opt     = cc.y;
        conv_next_opt = cc.conv_states;
      } else {
        auto cc = forch::op::causal_conv1d("silu", -1)(
          qkv_mixed | forch::op::reshape({rows, 1, conv_channels}),
          *conv1d_weight_kc_, cache.conv_state(), std::nullopt, *in.conv_cidx,
          std::nullopt);
        mixed_opt     = cc.y | forch::op::reshape({rows, conv_channels});
        conv_next_opt = cc.conv_states;
      }
    } else {
      auto [new_win, conv_next] = cache.convolution_windows(qkv_mixed, in);
      auto w = conv1d_weight->get() | forch::op::permute({2, 0, 1})
        | forch::op::reshape({conv_kernel, conv_channels});
      std::optional<forch::Tensor> acc;
      for (int64_t k = 0; k < conv_kernel; ++k) {
        auto tap = new_win
          | forch::op::slice({forch::op::Slice::IntervalAll{},
            forch::op::Slice::Interval{k, k + 1},
            forch::op::Slice::IntervalAll{}})
          | forch::op::reshape({rows, conv_channels});
        auto wk = w
          | forch::op::slice({forch::op::Slice::Interval{k, k + 1},
            forch::op::Slice::IntervalAll{}}); // [1, C]
        auto term = forch::op::mul(tap, wk);
        acc       = acc.has_value() ? forch::op::add(acc.value(), term) : term;
      }
      mixed_opt     = acc.value() | forch::op::silu;
      conv_next_opt = conv_next;
    }
    auto mixed = *mixed_opt;

    // Fast path: Ascend 950 fused GDN decode kernel (9 ops -> 1 native SIMD kernel).
    // Only triggers on compact single-token-per-slot decode (!in.valid).
    const bool use_fused_gdn950 = fused && !in.chunked && used_native_conv
      && !in.valid.has_value() && in.indices.has_value()
      && ba_merged.has_value() && neg_exp_a_log_.has_value()
      && dt_bias_f32_.has_value() && head_k_dim == 128 && head_v_dim == 128
      && mixed.dtype() == forch::DType::BF16;
    if (use_fused_gdn950) {
      const float scale = 1.0F / std::sqrt(static_cast<float>(head_k_dim));
      gdn_out_opt       = forch::op::gdn_decode_fused950(
        scale, num_k_heads, num_v_heads, head_k_dim, 1e-6F)(mixed, *ba_merged,
        *neg_exp_a_log_, *dt_bias_f32_, cache.state(), in.lengths, *in.indices);
      cache.update_inplace(*conv_next_opt, *gdn_out_opt);
    } else {
      auto [b, a] = ba_merged
        ? [&]() -> std::pair<forch::Tensor, forch::Tensor> {
            auto parts = forch::op::split_d(*ba_merged, 2, -1);
            return {std::move(parts[0]), std::move(parts[1])};
          }()
        : std::pair<forch::Tensor, forch::Tensor>{
            in_proj_b->forward(*hidden_states),
            in_proj_a->forward(*hidden_states)};

      // ── q/k/v 切分 + l2norm ──
      auto qkv_parts =
        forch::op::split_v(mixed, {key_dim, key_dim, value_dim}, -1);
      auto q = std::move(qkv_parts[0])
        | forch::op::reshape({rows, num_k_heads, head_k_dim});
      auto k = std::move(qkv_parts[1])
        | forch::op::reshape({rows, num_k_heads, head_k_dim});
      auto v = std::move(qkv_parts[2])
        | forch::op::reshape({rows, num_v_heads, head_v_dim});

      q = l2norm(q, head_k_dim);
      k = l2norm(k, head_k_dim);

      // ── β 与衰减 g（fp32）───────────────────────────────────────────────
      auto beta      = forch::op::sigmoid()(b); // [B, Nv] bf16
      auto neg_exp_a = neg_exp_a_log_
        ? *neg_exp_a_log_
        : ([&] {
            auto a_log = A_log->get();
            return forch::op::exp()(a_log.dtype() == forch::DType::FP32
                                      ? a_log
                                      : a_log | forch::op::cast(forch::DType::FP32))
              | forch::op::neg;
          })();
      auto dt_b = dt_bias_f32_
        ? *dt_bias_f32_
        : (dt_bias->get() | forch::op::cast(forch::DType::FP32));
      auto g = forch::op::mul(neg_exp_a,
        forch::op::softplus()(
          forch::op::add(a | forch::op::cast(forch::DType::FP32), dt_b)));

      auto [gdn_o, state] = !fused
        ? eager_attention_gdn_decode(q, k, v, beta, g, cache.state(), *in.valid)
        : in.chunked
        ? flash_attention_gdn_chunk(
            q, k, v, beta, g, cache.state(), in.lengths, in.slot_active)
        : flash_attention_gdn_bsnd(
            q, k, v, beta, g, cache.state(), in.lengths, *in.indices, in.valid);
      gdn_out_opt = std::move(gdn_o);
      if (used_native_conv && !in.chunked) {
        cache.update_inplace(*conv_next_opt, state);
      } else if (used_native_conv) {
        cache.update_conv_inplace(*conv_next_opt, state);
      } else {
        cache.update(*conv_next_opt, state);
      }
    }
    }
    auto gdn_out = *gdn_out_opt;

    // ── RMSNormGated + out_proj (fused Ascend 950 MxQuant or BlockQuant) ──
    if (out_proj->is_mxfp8() && head_v_dim == 128
      && gdn_out.dtype() == forch::DType::BF16
      && z.dtype() == forch::DType::BF16) {
      auto o3 = gdn_out.dim() == 3
        ? gdn_out
        : (gdn_out | forch::op::reshape({rows, num_v_heads, head_v_dim}));
      auto w  = norm->weight->get();
      auto wb = w.dtype() == forch::DType::BF16
        ? w
        : (w | forch::op::cast(forch::DType::BF16));
      auto gq = forch::op::rms_norm_gated_mx_quant950(
        eps, norm->use_sigmoid_gate ? 1 : 0)(o3, z, wb);
      return out_proj->forward_prequant(
        {gq.y, gq.mxscale, gq.y.shape(), out_dtype, true});
    }
    if (!norm->use_sigmoid_gate && out_proj->is_fp8() && !out_proj->is_mxfp8()
      && head_v_dim == 128 && gdn_out.dtype() == forch::DType::BF16
      && z.dtype() == forch::DType::BF16) {
      auto o3 = gdn_out.dim() == 3
        ? gdn_out
        : (gdn_out | forch::op::reshape({rows, num_v_heads, head_v_dim}));
      auto w  = norm->weight->get();
      auto wb = w.dtype() == forch::DType::BF16
        ? w
        : (w | forch::op::cast(forch::DType::BF16));
      auto gq = forch::op::rms_norm_gated_block_quant950(eps, 448.0F)(o3, z, wb);
      return out_proj->forward_prequant(
        {gq.y, gq.scale, gq.y.shape(), out_dtype, false});
    }
    auto o     = gdn_out | forch::op::reshape({rows * num_v_heads, head_v_dim});
    auto z2    = z | forch::op::reshape({rows * num_v_heads, head_v_dim});
    auto gated = norm->forward(o, z2);
    return out_proj->forward(gated | forch::op::reshape({rows, value_dim}));
  }
};

// ── DecoderLayer：按 layer_types 分发 token mixer ────────────────────────
struct Qwen35DecoderLayer : public forch::nn::Module {
  bool                 is_full_attention;
  Qwen35Attention     *self_attn;   // 仅 full 层
  Qwen35GatedDeltaNet *linear_attn; // 仅 linear 层
  MLP                 *mlp;
  RMSNormZeroCentered *input_layernorm;
  RMSNormZeroCentered *post_attention_layernorm;

  Qwen35DecoderLayer(const Qwen35Config &config,
    const engine::EngineConfig &engine_config, int64_t idx,
    std::optional<bool> force_full_attention = std::nullopt)
      : is_full_attention(force_full_attention.value_or(
          config.layer_is_full_attention.at(static_cast<size_t>(idx)))) {
    if (is_full_attention) {
      self_attn =
        register_loadable("self_attn", Qwen35Attention(config, engine_config));
    } else {
      linear_attn = register_loadable(
        "linear_attn", Qwen35GatedDeltaNet(config, engine_config));
    }
    mlp                      = register_loadable("mlp",
                           MLP(config.hidden_size, config.intermediate_size, engine_config.tp,
                             forch::DType::BF16));
    input_layernorm          = register_loadable("input_layernorm",
               RMSNormZeroCentered(config.hidden_size, config.rms_norm_eps));
    post_attention_layernorm = register_loadable("post_attention_layernorm",
      RMSNormZeroCentered(config.hidden_size, config.rms_norm_eps));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    if (is_full_attention)
      self_attn->convert_to_mxfp8(backend, include_bf16);
    else
      linear_attn->convert_to_mxfp8(backend, include_bf16);
    mlp->convert_to_mxfp8(backend, include_bf16);
  }

  std::pair<forch::Tensor, forch::Tensor> forward_residual(forch::Tensor hidden,
    std::optional<forch::Tensor> residual, const Qwen35CacheView &caches,
    std::pair<forch::Tensor, forch::Tensor> position_embeddings,
    const ForwardInputs &in, bool fused_gdn) const {
    auto [attn_residual, h] = [&]() -> std::pair<forch::Tensor, forch::Tensor> {
      if (residual.has_value() && is_full_attention
        && self_attn->qkv_proj.is_mxfp8() && input_layernorm->folded_
        && hidden.dtype() == forch::DType::BF16
        && hidden.shape().back() % 64 == 0) {
        auto anq = forch::op::add_rms_norm_dynamic_mx_quant(
          input_layernorm->eps)(
          hidden, *residual, input_layernorm->weight->get());
        auto out = self_attn->forward_prequant(
          {anq.y, anq.mxscale, anq.y.shape(), hidden.dtype(), true},
          std::move(position_embeddings), *caches.kv, in);
        return {std::move(anq.res_out), std::move(out)};
      }
      if (residual.has_value() && is_full_attention
        && self_attn->qkv_proj.is_fp8() && !self_attn->qkv_proj.is_mxfp8()
        && input_layernorm->folded_
        && hidden.dtype() == forch::DType::BF16
        && hidden.shape().back() % 128 == 0 && hidden.shape().back() <= 8192) {
        auto anq = forch::op::add_rms_norm_block_quant950(
          input_layernorm->eps, 448.0F)(
          hidden, *residual, input_layernorm->weight->get());
        auto out = self_attn->forward_prequant(
          {anq.y, anq.scale, anq.y.shape(), hidden.dtype(), false},
          std::move(position_embeddings), *caches.kv, in);
        return {std::move(anq.res_out), std::move(out)};
      }
      auto res    = residual ? forch::op::add(hidden, *residual) : hidden;
      auto normed = input_layernorm->forward(res);
      auto out    = is_full_attention
        ? self_attn->forward(
            normed, std::move(position_embeddings), *caches.kv, in)
        : linear_attn->forward(normed, *caches.gdn, *in.gdn, fused_gdn);
      return {std::move(res), std::move(out)};
    }();

    if (mlp->is_mxfp8() && post_attention_layernorm->folded_
      && h.dtype() == forch::DType::BF16 && h.shape().back() % 64 == 0) {
      auto pnq = forch::op::add_rms_norm_dynamic_mx_quant(
        post_attention_layernorm->eps)(
        h, attn_residual, post_attention_layernorm->weight->get());
      auto out = mlp->forward_prequant(
        {pnq.y, pnq.mxscale, pnq.y.shape(), h.dtype(), true});
      return {std::move(out), std::move(pnq.res_out)};
    }
    if (mlp->is_fp8() && !mlp->is_mxfp8() && post_attention_layernorm->folded_
      && h.dtype() == forch::DType::BF16 && h.shape().back() % 128 == 0
      && h.shape().back() <= 8192) {
      auto pnq = forch::op::add_rms_norm_block_quant950(
        post_attention_layernorm->eps, 448.0F)(
        h, attn_residual, post_attention_layernorm->weight->get());
      auto out = mlp->forward_prequant(
        {pnq.y, pnq.scale, pnq.y.shape(), h.dtype(), false});
      return {std::move(out), std::move(pnq.res_out)};
    }
    auto mlp_residual = forch::op::add(h, attn_residual);
    auto normed       = post_attention_layernorm->forward(mlp_residual);
    return {mlp->forward(normed), std::move(mlp_residual)};
  }

  forch::Tensor forward(forch::Tensor hidden, const Qwen35CacheView &caches,
    std::pair<forch::Tensor, forch::Tensor> position_embeddings,
    const ForwardInputs &in, bool fused_gdn) const {
    auto [h, res] = forward_residual(
      std::move(hidden), std::nullopt, caches, std::move(position_embeddings),
      in, fused_gdn);
    return forch::op::add(h, res);
  }
};

// ── 文本塔（HF 权重前缀 model.language_model.*）─────────────────────────
struct Qwen35TextModel : public forch::nn::Module {
  forch::nn::Embedding                      *embed_tokens;
  forch::nn::ModuleList<Qwen35DecoderLayer> *layers;
  RMSNormZeroCentered                       *norm;
  Qwen35RotaryEmbedding                     *rotary_emb;

  Qwen35TextModel(
    const Qwen35Config &config, const engine::EngineConfig &engine_config) {
    embed_tokens = register_loadable("embed_tokens",
      forch::nn::Embedding(
        config.vocab_size, config.hidden_size, forch::DType::BF16));

    auto num_layers    = engine_config.n_model_layers > 0
         ? std::min(engine_config.n_model_layers, config.num_hidden_layers)
         : config.num_hidden_layers;
    auto layers_vector = std::vector<std::unique_ptr<Qwen35DecoderLayer>>();
    layers_vector.reserve(static_cast<size_t>(num_layers));
    for (int64_t i = 0; i < num_layers; i++) {
      layers_vector.push_back(
        std::make_unique<Qwen35DecoderLayer>(config, engine_config, i));
    }
    layers = register_loadable("layers",
      forch::nn::ModuleList<Qwen35DecoderLayer>(std::move(layers_vector)));

    norm = register_loadable(
      "norm", RMSNormZeroCentered(config.hidden_size, config.rms_norm_eps));
    rotary_emb = register_loadable("rotary_emb", Qwen35RotaryEmbedding(config));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    for (size_t i = 0; i < layers->size(); ++i)
      (*layers)[i]->convert_to_mxfp8(backend, include_bf16);
  }

  std::pair<forch::Tensor, std::vector<forch::Tensor>> forward_with_taps(
    const ForwardInputs &in, const std::vector<Qwen35CacheView> &caches,
    bool fused_gdn, const std::vector<int64_t> &tap_layer_ids) const {
    if (caches.size() < layers->size())
      throw forch::exception("qwen3.5: missing layer caches");
    auto                         hidden_states = embed_tokens->forward(in.input_ids);
    auto                         position_embeddings = rotary_emb->forward(in.position_ids);
    std::optional<forch::Tensor>              residual;
    std::vector<std::optional<forch::Tensor>> taps_opt(tap_layer_ids.size());
    for (size_t i = 0; i < layers->size(); ++i) {
      auto [h, res] = (*layers)[i]->forward_residual(std::move(hidden_states),
        std::move(residual), caches[i], position_embeddings, in, fused_gdn);
      hidden_states = std::move(h);
      residual      = std::move(res);
      for (size_t t = 0; t < tap_layer_ids.size(); ++t) {
        if (static_cast<int64_t>(i) == tap_layer_ids[t]) {
          taps_opt[t] = residual ? forch::op::add(hidden_states, *residual)
                                 : hidden_states;
        }
      }
    }
    std::vector<forch::Tensor> taps;
    taps.reserve(tap_layer_ids.size());
    for (size_t t = 0; t < taps_opt.size(); ++t) {
      if (!taps_opt[t].has_value())
        throw forch::exception("qwen3.5: tap_layer_id out of range");
      taps.push_back(std::move(*taps_opt[t]));
    }
    if (residual)
      hidden_states = forch::op::add(hidden_states, *residual);

    return {norm->forward(hidden_states), std::move(taps)};
  }

  forch::Tensor forward(const ForwardInputs &in,
    const std::vector<Qwen35CacheView> &caches, bool fused_gdn) const {
    return forward_with_taps(in, caches, fused_gdn, {}).first;
  }
};

// ── 多模态壳层（权重前缀 model.*，vision/mtp 键不注册即跳过）────────────
struct Qwen35Model : public forch::nn::Module {
  Qwen35TextModel *language_model;

  Qwen35Model(
    const Qwen35Config &config, const engine::EngineConfig &engine_config) {
    language_model = register_loadable(
      "language_model", Qwen35TextModel(config, engine_config));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    language_model->convert_to_mxfp8(backend, include_bf16);
  }

  std::pair<forch::Tensor, std::vector<forch::Tensor>> forward_with_taps(
    const ForwardInputs &in, const std::vector<Qwen35CacheView> &caches,
    bool fused_gdn, const std::vector<int64_t> &tap_layer_ids) const {
    return language_model->forward_with_taps(in, caches, fused_gdn, tap_layer_ids);
  }

  forch::Tensor forward(const ForwardInputs &in,
    const std::vector<Qwen35CacheView> &caches, bool fused_gdn) const {
    return language_model->forward(in, caches, fused_gdn);
  }
};

struct Qwen35ForCausalLM : public forch::nn::Module {
  Qwen35Model         *model;
  VocabParallelLMHead *lm_head;

  Qwen35ForCausalLM(
    const Qwen35Config &config, const engine::EngineConfig &engine_config) {
    model   = register_loadable("model", Qwen35Model(config, engine_config));
    lm_head = register_loadable(config.tie_word_embeddings
        ? "model.language_model.embed_tokens"
        : "lm_head",
      VocabParallelLMHead(config.hidden_size, config.vocab_size,
        engine_config.logits_topk, engine_config.tp, forch::DType::BF16));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    model->convert_to_mxfp8(backend, include_bf16);
  }

  std::pair<forch::op::TopKOutputs, std::vector<forch::Tensor>>
  forward_with_taps(const ForwardInputs &in,
    const std::vector<Qwen35CacheView> &caches, bool fused_gdn,
    const std::vector<int64_t> &tap_layer_ids) const {
    auto [full_hidden, taps] =
      model->forward_with_taps(in, caches, fused_gdn, tap_layer_ids);
    auto hidden = in.output_rows
      ? forch::op::index_select(0)(full_hidden, *in.output_rows)
      : full_hidden;
    return {lm_head->forward(hidden), std::move(taps)};
  }

  std::pair<forch::op::TopKOutputs, forch::Tensor> forward_with_hidden(
    const ForwardInputs &in, const std::vector<Qwen35CacheView> &caches,
    bool fused_gdn) const {
    auto full_hidden = model->forward(in, caches, fused_gdn);
    auto hidden      = in.output_rows
           ? forch::op::index_select(0)(full_hidden, *in.output_rows)
           : full_hidden;
    return {lm_head->forward(hidden), std::move(full_hidden)};
  }

  forch::op::TopKOutputs forward(const ForwardInputs &in,
    const std::vector<Qwen35CacheView> &caches, bool fused_gdn) const {
    return forward_with_hidden(in, caches, fused_gdn).first;
  }
};

// ── MTP (Multi-Token Prediction / NEXTN) Draft Head (HF prefix: mtp.*) ───
// Shares embed_tokens and lm_head with the main target model.
struct Qwen35MtpModel : public forch::nn::Module {
  RMSNormZeroCentered                       *pre_fc_norm_embedding;
  RMSNormZeroCentered                       *pre_fc_norm_hidden;
  forch::nn::Linear                         *fc;
  forch::nn::ModuleList<Qwen35DecoderLayer> *layers;
  RMSNormZeroCentered                       *norm;
  Qwen35RotaryEmbedding                     *rotary_emb;
  forch::nn::Embedding                      *embed_tokens_;
  VocabParallelLMHead                       *lm_head_;

  Qwen35MtpModel(const Qwen35Config &config,
    const engine::EngineConfig &engine_config,
    forch::nn::Embedding       *embed_tokens,
    VocabParallelLMHead        *lm_head)
      : embed_tokens_(embed_tokens), lm_head_(lm_head) {
    if (config.mtp_num_hidden_layers <= 0)
      throw std::invalid_argument("Qwen35MtpModel: mtp_num_hidden_layers <= 0");
    pre_fc_norm_embedding = register_loadable("pre_fc_norm_embedding",
      RMSNormZeroCentered(config.hidden_size, config.rms_norm_eps));
    pre_fc_norm_hidden    = register_loadable("pre_fc_norm_hidden",
         RMSNormZeroCentered(config.hidden_size, config.rms_norm_eps));
    fc                    = register_loadable("fc",
                         forch::nn::Linear(config.hidden_size * 2, config.hidden_size, false,
                           forch::DType::BF16));
    std::vector<std::unique_ptr<Qwen35DecoderLayer>> layer_vec;
    layer_vec.reserve(static_cast<size_t>(config.mtp_num_hidden_layers));
    for (int64_t i = 0; i < config.mtp_num_hidden_layers; ++i)
      layer_vec.push_back(std::make_unique<Qwen35DecoderLayer>(
        config, engine_config, i, /*force_full_attention=*/true));
    layers = register_loadable(
      "layers", forch::nn::ModuleList<Qwen35DecoderLayer>(std::move(layer_vec)));
    norm = register_loadable(
      "norm", RMSNormZeroCentered(config.hidden_size, config.rms_norm_eps));
    rotary_emb = register_loadable("rotary_emb", Qwen35RotaryEmbedding(config));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend, bool include_bf16 = false) {
    fc->convert_bf16_to_mxfp8(backend);
    for (size_t i = 0; i < layers->size(); ++i)
      (*layers)[i]->convert_to_mxfp8(backend, include_bf16);
    lm_head_->init_mxfp8_draft(backend);
  }

  std::pair<forch::op::TopKOutputs, forch::Tensor> forward(
    const forch::Tensor &input_ids, const forch::Tensor &prev_hidden,
    const forch::Tensor &position_ids,
    const std::vector<Qwen35CacheView> &caches, const ForwardInputs &in,
    const std::optional<forch::Tensor> &output_rows = std::nullopt) const {
    if (caches.size() < layers->size())
      throw forch::exception("qwen3.5 mtp: missing layer caches");
    auto emb = pre_fc_norm_embedding->forward(embed_tokens_->forward(input_ids));
    auto hid = pre_fc_norm_hidden->forward(prev_hidden);
    auto hidden_states       = fc->forward(forch::op::cat(1)(emb, hid));
    auto position_embeddings = rotary_emb->forward(position_ids);
    std::optional<forch::Tensor> residual;
    for (size_t i = 0; i < layers->size(); ++i) {
      auto [h, res] = (*layers)[i]->forward_residual(std::move(hidden_states),
        std::move(residual), caches[i], position_embeddings, in,
        /*fused_gdn=*/false);
      hidden_states = std::move(h);
      residual      = std::move(res);
    }
    if (residual)
      hidden_states = forch::op::add(hidden_states, *residual);
    auto out_hidden = norm->forward(hidden_states);
    auto sel_hidden = output_rows
      ? forch::op::index_select(0)(out_hidden, *output_rows)
      : out_hidden;
    return {lm_head_->forward_topk_draft(sel_hidden, 1), std::move(sel_hidden)};
  }
};

} // namespace finer::models::qwen35
