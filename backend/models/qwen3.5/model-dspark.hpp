#pragma once

/// @file model-dspark.hpp
/// @brief DSpark2 (DFlash block-diffusion drafter + VanillaMarkov bigram head)
/// for speculative decoding on Ascend 950 / CANN GE.
///
/// Architecture (matching published Qwen3.8-27B-DSpark checkpoint):
///   - Target-hidden projector: ctx_hidden = hidden_norm(fc(cat(taps, -1)))
///   - Standard Qwen3RMSNorm (weight w directly, NOT Qwen3.5 zero-centered 1+w)
///   - YaRN RoPE over full head_dim (with attention_scaling = 0.1*ln(factor)+1)
///   - L non-causal (bidirectional) GQA transformer layers with dual-source KV:
///     * Committed context KV from ctx_hidden (injected after prefill / accept)
///     * Temporary noise KV from [anchor, MASK*(gamma-1)] (not committed)
///   - Shared target embed_tokens and lm_head (BF16 or MXFP8 draft path)
///   - Sequential gamma-step VanillaMarkov greedy walk inside the GE graph:
///     bias = markov_w2(markov_w1(prev_tok)), tok = argmax(base_logits[s] + bias)

#include "../../cache/full-attention.hpp"
#include "../../engine/config.hpp"
#include "../common/attention/attention-options.hpp"
#include "../common/lm-head.hpp"
#include "../common/mlp.hpp"
#include "../common/norm.hpp"
#include "../common/rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <forch/forch.hpp>
#include <forch/nn/embedding.hpp>
#include <forch/nn/linear.hpp>
#include <forch/nn/module.hpp>
#include <forch/nn/parallel_linear.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/custom_ops_950.hpp>
#include <forch/ops/fused_infer_attention.hpp>
#include <forch/ops/mat_mul.hpp>
#include <forch/ops/mxfp8_ops.hpp>
#include <forch/ops/permute.hpp>
#include <forch/ops/repeat.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/rotary_position_embedding.hpp>
#include <forch/ops/slice.hpp>
#include <forch/ops/split.hpp>
#include <forch/ops/topk.hpp>
#include <nlohmann/json.hpp>

namespace finer::models::qwen35 {

struct DSparkConfig {
  int64_t              vocab_size                = 0;
  int64_t              hidden_size               = 0;
  int64_t              intermediate_size         = 0;
  int64_t              num_hidden_layers         = 0;
  int64_t              num_attention_heads       = 0;
  int64_t              num_key_value_heads       = 0;
  int64_t              head_dim                  = 128;
  float                rms_norm_eps              = 1e-6F;
  bool                 attention_bias            = false;
  int64_t              block_size                = 7;
  int64_t              mask_token_id             = 0;
  int64_t              markov_rank               = 0;
  std::string          markov_head_type          = "vanilla";
  std::vector<int64_t> target_layer_ids;

  // RoPE / YaRN parameters
  std::string rope_type                         = "default";
  double      rope_theta                        = 10000000.0;
  double      yarn_factor                       = 1.0;
  int64_t     original_max_position_embeddings  = 8192;
  double      beta_fast                         = 32.0;
  double      beta_slow                         = 1.0;
  double      mscale                            = 0.0;
  double      mscale_all_dim                    = 0.0;
  double      attention_factor                  = 0.0;
  bool        yarn_truncate                     = true;

  static bool is_dspark_json(const nlohmann::json &j) {
    if (j.contains("architectures") && j["architectures"].is_array()) {
      for (const auto &a : j["architectures"]) {
        if (a.is_string()
          && a.get<std::string>().find("DSpark") != std::string::npos)
          return true;
      }
    }
    return j.contains("dspark_config") || j.value("model_type", "") == "dspark";
  }

  explicit DSparkConfig(const nlohmann::json &j) {
    vocab_size          = j.at("vocab_size").get<int64_t>();
    hidden_size         = j.at("hidden_size").get<int64_t>();
    intermediate_size   = j.at("intermediate_size").get<int64_t>();
    num_hidden_layers   = j.at("num_hidden_layers").get<int64_t>();
    num_attention_heads = j.at("num_attention_heads").get<int64_t>();
    num_key_value_heads =
      j.value("num_key_value_heads", num_attention_heads);
    head_dim = j.value("head_dim", hidden_size / num_attention_heads);
    rms_norm_eps   = j.value("rms_norm_eps", 1e-6F);
    attention_bias = j.value("attention_bias", false);
    block_size     = j.value("block_size", int64_t{7});

    const nlohmann::json *sub = nullptr;
    if (j.contains("dspark_config") && j["dspark_config"].is_object())
      sub = &j["dspark_config"];
    else if (j.contains("dflash_config") && j["dflash_config"].is_object())
      sub = &j["dflash_config"];

    auto get_i64 = [&](const char *key, int64_t def) -> int64_t {
      if (j.contains(key) && !j[key].is_null())
        return j[key].get<int64_t>();
      if (sub && sub->contains(key) && !(*sub)[key].is_null())
        return (*sub)[key].get<int64_t>();
      return def;
    };
    mask_token_id = get_i64("mask_token_id", 0);
    markov_rank   = get_i64("markov_rank", 0);
    if (j.contains("markov_head_type") && j["markov_head_type"].is_string())
      markov_head_type = j["markov_head_type"].get<std::string>();
    else if (sub && sub->contains("markov_head_type")
      && (*sub)["markov_head_type"].is_string())
      markov_head_type = (*sub)["markov_head_type"].get<std::string>();

    if (j.contains("target_layer_ids") && j["target_layer_ids"].is_array()) {
      target_layer_ids = j["target_layer_ids"].get<std::vector<int64_t>>();
    } else if (sub && sub->contains("target_layer_ids")
      && (*sub)["target_layer_ids"].is_array()) {
      target_layer_ids =
        (*sub)["target_layer_ids"].get<std::vector<int64_t>>();
    }
    if (target_layer_ids.empty())
      throw std::invalid_argument("DSparkConfig: missing target_layer_ids");

    rope_theta = j.value("rope_theta", 10000000.0);
    const nlohmann::json *rp = nullptr;
    if (j.contains("rope_parameters") && j["rope_parameters"].is_object())
      rp = &j["rope_parameters"];
    else if (j.contains("rope_scaling") && j["rope_scaling"].is_object())
      rp = &j["rope_scaling"];
    if (rp) {
      rope_type = rp->value("rope_type", rp->value("type", std::string("default")));
      if (rp->contains("rope_theta") && !(*rp)["rope_theta"].is_null())
        rope_theta = (*rp)["rope_theta"].get<double>();
      if (rp->contains("factor") && !(*rp)["factor"].is_null())
        yarn_factor = (*rp)["factor"].get<double>();
      if (rp->contains("original_max_position_embeddings")
        && !(*rp)["original_max_position_embeddings"].is_null())
        original_max_position_embeddings =
          (*rp)["original_max_position_embeddings"].get<int64_t>();
      if (rp->contains("beta_fast") && !(*rp)["beta_fast"].is_null())
        beta_fast = (*rp)["beta_fast"].get<double>();
      if (rp->contains("beta_slow") && !(*rp)["beta_slow"].is_null())
        beta_slow = (*rp)["beta_slow"].get<double>();
      if (rp->contains("mscale") && !(*rp)["mscale"].is_null())
        mscale = (*rp)["mscale"].get<double>();
      if (rp->contains("mscale_all_dim") && !(*rp)["mscale_all_dim"].is_null())
        mscale_all_dim = (*rp)["mscale_all_dim"].get<double>();
      if (rp->contains("attention_factor")
        && !(*rp)["attention_factor"].is_null())
        attention_factor = (*rp)["attention_factor"].get<double>();
      if (rp->contains("truncate") && (*rp)["truncate"].is_boolean())
        yarn_truncate = (*rp)["truncate"].get<bool>();
    }
  }
};

// Exact HF Qwen3RotaryEmbedding with YaRN NTK-by-parts scaling + mscale.
struct DSparkRotaryEmbedding : public forch::nn::Module {
  int64_t       head_dim;
  float         attention_scaling = 1.0F;
  forch::Tensor inv_freq;

  static double get_mscale(double scale, double m = 1.0) {
    if (scale <= 1.0)
      return 1.0;
    return 0.1 * m * std::log(scale) + 1.0;
  }

  static float compute_attention_scaling(const DSparkConfig &cfg) {
    if (cfg.rope_type == "yarn" && cfg.yarn_factor > 1.0) {
      double att = cfg.attention_factor;
      if (att <= 0.0) {
        if (cfg.mscale > 0.0 && cfg.mscale_all_dim > 0.0)
          att = get_mscale(cfg.yarn_factor, cfg.mscale)
            / get_mscale(cfg.yarn_factor, cfg.mscale_all_dim);
        else
          att = get_mscale(cfg.yarn_factor);
      }
      return static_cast<float>(att);
    }
    return 1.0F;
  }

  static forch::Tensor compute_inv_freq(const DSparkConfig &cfg) {
    const int64_t      dim  = cfg.head_dim;
    const size_t       half = static_cast<size_t>(dim / 2);
    std::vector<float> freqs(half);
    const double       base = cfg.rope_theta;

    if (cfg.rope_type == "yarn" && cfg.yarn_factor > 1.0) {
      constexpr double kTwoPi = 6.28318530717958647692;
      auto find_corr = [&](double num_rot) -> double {
        return (static_cast<double>(dim)
                 * std::log(
                   static_cast<double>(cfg.original_max_position_embeddings)
                   / (num_rot * kTwoPi)))
          / (2.0 * std::log(base));
      };
      double low  = find_corr(cfg.beta_fast);
      double high = find_corr(cfg.beta_slow);
      if (cfg.yarn_truncate) {
        low  = std::floor(low);
        high = std::ceil(high);
      }
      low  = std::max(low, 0.0);
      high = std::min(high, static_cast<double>(dim - 1));
      if (low == high)
        high += 0.001;

      for (size_t i = 0; i < half; ++i) {
        const double pf =
          std::pow(base, static_cast<double>(2 * i) / static_cast<double>(dim));
        const double inv_extrap = 1.0 / pf;
        const double inv_interp = 1.0 / (cfg.yarn_factor * pf);
        const double ramp = std::clamp(
          (static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
        const double extrap_factor = 1.0 - ramp;
        freqs[i]                   = static_cast<float>(
          inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor);
      }
    } else {
      for (size_t i = 0; i < half; ++i) {
        const double exp =
          static_cast<double>(2 * i) / static_cast<double>(dim);
        freqs[i] = static_cast<float>(1.0 / std::pow(base, exp));
      }
    }
    return forch::op::load_from_vector(
      std::move(freqs), {1, static_cast<int64_t>(half)});
  }

  explicit DSparkRotaryEmbedding(const DSparkConfig &cfg)
      : head_dim(cfg.head_dim),
        attention_scaling(compute_attention_scaling(cfg)),
        inv_freq(compute_inv_freq(cfg)) {}

  // position_ids: [T] INT64 -> {cos [T, head_dim], sin [T, head_dim]} BF16
  std::pair<forch::Tensor, forch::Tensor> forward(
    const forch::Tensor &position_ids) const {
    auto p = position_ids | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({position_ids.shape()[0], 1});
    auto emb = forch::op::mat_mul()(p, inv_freq) | forch::op::repeat({1, 2});
    auto c   = emb | forch::op::cos;
    auto s   = emb | forch::op::sin;
    if (attention_scaling != 1.0F) {
      auto sc = forch::op::load_from_vector(
        std::vector<float>{attention_scaling}, {1, 1});
      c = forch::op::mul(c, sc);
      s = forch::op::mul(s, sc);
    }
    return {c | forch::op::cast(forch::DType::BF16),
      s | forch::op::cast(forch::DType::BF16)};
  }
};

// Standard Qwen3 GQA attention with dual-source KV injection + non-causal
// (bidirectional) paged attention for DSpark2 noise blocks.
struct DSparkAttention : public forch::nn::Module {
  int64_t head_dim;
  int64_t num_heads;
  int64_t num_key_value_heads;
  float   scaling;
  bool    fuse_rope;

  forch::nn::ColumnParallelLinear *q_proj;
  forch::nn::ColumnParallelLinear *k_proj;
  forch::nn::ColumnParallelLinear *v_proj;
  forch::nn::RowParallelLinear    *o_proj;
  RMSNorm                         *q_norm;
  RMSNorm                         *k_norm;
  std::optional<forch::Tensor>     merged_kv_weight_;
  std::optional<forch::Tensor>     merged_kv_mx_w_;
  std::optional<forch::Tensor>     merged_kv_mx_s_;

  DSparkAttention(
    const DSparkConfig &cfg, const engine::EngineConfig &engine_cfg)
      : head_dim(cfg.head_dim),
        scaling(1.0F / std::sqrt(static_cast<float>(cfg.head_dim))),
        fuse_rope(engine_cfg.optimization.fuse_rope) {
    q_proj = register_loadable("q_proj",
      forch::nn::ColumnParallelLinear(cfg.hidden_size,
        cfg.num_attention_heads * cfg.head_dim, engine_cfg.tp,
        cfg.attention_bias, forch::DType::BF16));
    k_proj = register_loadable("k_proj",
      forch::nn::ColumnParallelLinear(cfg.hidden_size,
        cfg.num_key_value_heads * cfg.head_dim, engine_cfg.tp,
        cfg.attention_bias, forch::DType::BF16));
    v_proj = register_loadable("v_proj",
      forch::nn::ColumnParallelLinear(cfg.hidden_size,
        cfg.num_key_value_heads * cfg.head_dim, engine_cfg.tp,
        cfg.attention_bias, forch::DType::BF16));
    o_proj = register_loadable("o_proj",
      forch::nn::RowParallelLinear(cfg.num_attention_heads * cfg.head_dim,
        cfg.hidden_size, engine_cfg.tp, cfg.attention_bias,
        forch::DType::BF16));
    q_norm = register_loadable("q_norm", RMSNorm(cfg.head_dim, cfg.rms_norm_eps));
    k_norm = register_loadable("k_norm", RMSNorm(cfg.head_dim, cfg.rms_norm_eps));

    num_heads           = q_proj->local_out_features() / head_dim;
    num_key_value_heads = k_proj->local_out_features() / head_dim;
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    if (!k_proj->has_bias() && !v_proj->has_bias()
      && k_proj->weight().dtype() == forch::DType::BF16
      && v_proj->weight().dtype() == forch::DType::BF16) {
      merged_kv_weight_ =
        forch::op::concat_consts_dim0({k_proj->weight(), v_proj->weight()});
    }
  }

  bool is_mxfp8() const {
    return q_proj->is_mxfp8() && merged_kv_mx_w_.has_value()
      && merged_kv_mx_s_.has_value();
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend) {
    q_proj->convert_bf16_to_mxfp8(backend);
    if (merged_kv_weight_ && merged_kv_weight_->shape().size() == 2
      && merged_kv_weight_->shape()[1] % 64 == 0) {
      auto [w_mx, s_mx] = backend.upload_mxfp8_from_bf16(*merged_kv_weight_);
      merged_kv_mx_w_   = std::move(w_mx);
      merged_kv_mx_s_   = std::move(s_mx);
      merged_kv_weight_.reset();
    } else {
      k_proj->convert_bf16_to_mxfp8(backend);
      v_proj->convert_bf16_to_mxfp8(backend);
    }
    o_proj->convert_bf16_to_mxfp8(backend);
  }

  forch::Tensor apply_rope(const forch::Tensor &qk, const forch::Tensor &cos,
    const forch::Tensor &sin) const {
    const int64_t rows = qk.shape()[0];
    auto          cos3 = cos | forch::op::reshape({rows, 1, head_dim});
    auto          sin3 = sin | forch::op::reshape({rows, 1, head_dim});
    return fuse_rope
      ? forch::op::rotary_position_embedding(
          forch::op::RotaryPositionEmbedding::Mode::Half)(qk, cos3, sin3)
      : apply_rope_half(qk, cos3, sin3);
  }

  std::pair<forch::Tensor, forch::Tensor> project_kv_prequant(
    const forch::nn::Fp8QuantizedInput &qx) const {
    if (merged_kv_mx_w_ && merged_kv_mx_s_) {
      auto kv = forch::nn::fp8_matmul_prequant(
        qx, *merged_kv_mx_w_, *merged_kv_mx_s_, nullptr);
      auto parts = forch::op::split_d(kv, 2, -1);
      return {std::move(parts[0]), std::move(parts[1])};
    }
    return {k_proj->forward_prequant(qx), v_proj->forward_prequant(qx)};
  }

  // Context-only KV injection (after Prefill): projects only merged K/V,
  // writes to draft KV pool, returns updated {K_pool, V_pool}.
  std::pair<forch::Tensor, forch::Tensor> inject_ctx_kv(
    const forch::Tensor &ctx_hidden,
    const std::optional<forch::nn::Fp8QuantizedInput> &qx_ctx,
    const std::pair<forch::Tensor, forch::Tensor> &pos_emb,
    const forch::Tensor &write_rows, cache::FullAttentionCache &kv) const {
    const int64_t rows = ctx_hidden.shape()[0];
    auto [k_raw, v_raw] = [&]() -> std::pair<forch::Tensor, forch::Tensor> {
      if (qx_ctx.has_value()
        && ((merged_kv_mx_w_ && merged_kv_mx_s_)
          || (k_proj->is_mxfp8() && v_proj->is_mxfp8()))) {
        return project_kv_prequant(*qx_ctx);
      }
      if (((merged_kv_mx_w_ && merged_kv_mx_s_)
            || (k_proj->is_mxfp8() && v_proj->is_mxfp8()))
        && ctx_hidden.dtype() == forch::DType::BF16) {
        auto qx = forch::nn::fp8_quantize_input_mx(ctx_hidden);
        return project_kv_prequant(qx);
      }
      return {k_proj->forward(ctx_hidden), v_proj->forward(ctx_hidden)};
    }();
    auto k = k_norm->forward(
      k_raw | forch::op::reshape({rows, num_key_value_heads, head_dim}));
    k      = apply_rope(k, pos_emb.first, pos_emb.second);
    auto v = v_raw | forch::op::reshape({rows, num_key_value_heads, head_dim});
    return kv.update_rows(std::move(k), std::move(v), write_rows);
  }

  // Fused context KV injection + temporary noise KV write + bidirectional
  // paged attention in one pass. When MXFP8 is active, consumes pre-quantized
  // qx_noise and qx_ctx directly (zero extra DynamicMxQuant, single merged KV
  // matmul per layer!).
  forch::Tensor forward_commit_and_noise_from_qkv(int64_t t_noise,
    int64_t t_all, forch::Tensor q_raw, forch::Tensor k_raw,
    forch::Tensor v_raw,
    const std::pair<forch::Tensor, forch::Tensor> &noise_pos_emb,
    const std::pair<forch::Tensor, forch::Tensor> &all_kv_pos_emb,
    const forch::Tensor &all_write_rows, const forch::Tensor &kv_lengths,
    const forch::Tensor &block_table, int64_t d_slots, int64_t gamma,
    int64_t block_size, cache::FullAttentionCache &kv) const {
    auto q = q_norm->forward(
      q_raw | forch::op::reshape({t_noise, num_heads, head_dim}));
    q = apply_rope(q, noise_pos_emb.first, noise_pos_emb.second);

    auto k = k_norm->forward(
      k_raw | forch::op::reshape({t_all, num_key_value_heads, head_dim}));
    k      = apply_rope(k, all_kv_pos_emb.first, all_kv_pos_emb.second);
    auto v = v_raw | forch::op::reshape({t_all, num_key_value_heads, head_dim});

    auto [k_pool, v_pool] =
      kv.update_rows(std::move(k), std::move(v), all_write_rows);

    using FIA = forch::op::FusedInferAttention;
    auto options = flash_options(num_heads, num_key_value_heads, scaling,
      q.dtype(), FIA::InputLayout::BSND, AttentionPrecision::HighPerformance,
      AttentionMaskMode::Explicit); // sparse_mode = 0 -> bidirectional!
    options.block_size = block_size;
    FIA::OptionalInputs extra;
    extra.actual_seq_lengths_kv = kv_lengths;
    extra.block_table           = block_table;

    auto attn_out = forch::op::fused_infer_attention(options)(
                      q | forch::op::reshape({d_slots, gamma, num_heads, head_dim}),
                      flash_paged_view(k_pool, block_size),
                      flash_paged_view(v_pool, block_size), extra)
      | forch::op::reshape({t_noise, num_heads * head_dim});
    return o_proj->forward(attn_out);
  }

  forch::Tensor forward_commit_and_noise_prequant(
    const forch::nn::Fp8QuantizedInput &qx_noise,
    const forch::nn::Fp8QuantizedInput &qx_ctx,
    const std::pair<forch::Tensor, forch::Tensor> &noise_pos_emb,
    const std::pair<forch::Tensor, forch::Tensor> &all_kv_pos_emb,
    const forch::Tensor &all_write_rows, const forch::Tensor &kv_lengths,
    const forch::Tensor &block_table, int64_t d_slots, int64_t gamma,
    int64_t block_size, cache::FullAttentionCache &kv) const {
    const int64_t t_noise = qx_noise.q_2d.shape()[0];
    auto          kv_y    = forch::op::cat(0)(qx_ctx.q_2d, qx_noise.q_2d);
    auto          kv_s    = forch::op::cat(0)(qx_ctx.scale_2d, qx_noise.scale_2d);
    const int64_t t_all   = kv_y.shape()[0];
    auto          kv_shp  = kv_y.shape();
    forch::nn::Fp8QuantizedInput qx_kv{std::move(kv_y), std::move(kv_s),
      std::move(kv_shp), qx_noise.out_dtype, true};
    auto q_raw          = q_proj->forward_prequant(qx_noise);
    auto [k_raw, v_raw] = project_kv_prequant(qx_kv);
    return forward_commit_and_noise_from_qkv(t_noise, t_all, std::move(q_raw),
      std::move(k_raw), std::move(v_raw), noise_pos_emb, all_kv_pos_emb,
      all_write_rows, kv_lengths, block_table, d_slots, gamma, block_size, kv);
  }

  forch::Tensor forward_commit_and_noise(const forch::Tensor &noise_normed,
    const forch::Tensor &ctx_hidden,
    const std::pair<forch::Tensor, forch::Tensor> &noise_pos_emb,
    const std::pair<forch::Tensor, forch::Tensor> &all_kv_pos_emb,
    const forch::Tensor &all_write_rows, const forch::Tensor &kv_lengths,
    const forch::Tensor &block_table, int64_t d_slots, int64_t gamma,
    int64_t block_size, cache::FullAttentionCache &kv) const {
    const int64_t t_noise = noise_normed.shape()[0];
    auto          kv_in   = forch::op::cat(0)(ctx_hidden, noise_normed);
    const int64_t t_all   = kv_in.shape()[0];

    forch::Tensor q_raw = q_proj->forward(noise_normed);
    auto [k_raw, v_raw] = [&]() -> std::pair<forch::Tensor, forch::Tensor> {
      if (((merged_kv_mx_w_ && merged_kv_mx_s_)
            || (k_proj->is_mxfp8() && v_proj->is_mxfp8()))
        && kv_in.dtype() == forch::DType::BF16) {
        auto qx = forch::nn::fp8_quantize_input_mx(kv_in);
        return project_kv_prequant(qx);
      }
      return {k_proj->forward(kv_in), v_proj->forward(kv_in)};
    }();
    return forward_commit_and_noise_from_qkv(t_noise, t_all, std::move(q_raw),
      std::move(k_raw), std::move(v_raw), noise_pos_emb, all_kv_pos_emb,
      all_write_rows, kv_lengths, block_table, d_slots, gamma, block_size, kv);
  }
};

struct DSparkDecoderLayer : public forch::nn::Module {
  DSparkAttention *self_attn;
  MLP             *mlp;
  RMSNorm         *input_layernorm;
  RMSNorm         *post_attention_layernorm;

  DSparkDecoderLayer(
    const DSparkConfig &cfg, const engine::EngineConfig &engine_cfg) {
    self_attn =
      register_loadable("self_attn", DSparkAttention(cfg, engine_cfg));
    mlp = register_loadable("mlp",
      MLP(cfg.hidden_size, cfg.intermediate_size, engine_cfg.tp,
        forch::DType::BF16));
    input_layernorm = register_loadable(
      "input_layernorm", RMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
    post_attention_layernorm = register_loadable(
      "post_attention_layernorm", RMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend) {
    self_attn->convert_to_mxfp8(backend);
    mlp->convert_to_mxfp8(backend, /*include_bf16=*/true);
  }

  std::pair<forch::Tensor, forch::Tensor> forward_residual(
    forch::Tensor hidden, std::optional<forch::Tensor> residual,
    const forch::Tensor                               &ctx_hidden,
    const std::optional<forch::nn::Fp8QuantizedInput> &qx_ctx,
    const std::pair<forch::Tensor, forch::Tensor>     &noise_pos_emb,
    const std::pair<forch::Tensor, forch::Tensor>     &all_kv_pos_emb,
    const forch::Tensor &all_write_rows, const forch::Tensor &kv_lengths,
    const forch::Tensor &block_table, int64_t d_slots, int64_t gamma,
    int64_t block_size, cache::FullAttentionCache &kv) const {
    auto [attn_res, attn_out] = [&]() -> std::pair<forch::Tensor, forch::Tensor> {
      if (qx_ctx.has_value() && self_attn->is_mxfp8()
        && hidden.dtype() == forch::DType::BF16
        && hidden.shape().back() % 64 == 0) {
        if (residual.has_value()) {
          auto inq = forch::op::add_rms_norm_dynamic_mx_quant(
            input_layernorm->eps)(hidden, *residual, input_layernorm->weight->get());
          auto                         y_shape = inq.y.shape();
          forch::nn::Fp8QuantizedInput qx_noise{
            inq.y, inq.mxscale, std::move(y_shape), hidden.dtype(), true};
          auto out = self_attn->forward_commit_and_noise_prequant(qx_noise,
            *qx_ctx, noise_pos_emb, all_kv_pos_emb, all_write_rows, kv_lengths,
            block_table, d_slots, gamma, block_size, kv);
          return {std::move(inq.res_out), std::move(out)};
        }
        auto normed   = input_layernorm->forward(hidden);
        auto qx_noise = forch::nn::fp8_quantize_input_mx(normed);
        auto out      = self_attn->forward_commit_and_noise_prequant(qx_noise,
          *qx_ctx, noise_pos_emb, all_kv_pos_emb, all_write_rows, kv_lengths,
          block_table, d_slots, gamma, block_size, kv);
        return {std::move(hidden), std::move(out)};
      }
      auto res    = residual ? forch::op::add(hidden, *residual) : hidden;
      auto normed = input_layernorm->forward(res);
      auto out    = self_attn->forward_commit_and_noise(normed, ctx_hidden,
        noise_pos_emb, all_kv_pos_emb, all_write_rows, kv_lengths, block_table,
        d_slots, gamma, block_size, kv);
      return {std::move(res), std::move(out)};
    }();

    if (mlp->is_mxfp8() && attn_out.dtype() == forch::DType::BF16
      && attn_out.shape().back() % 64 == 0) {
      auto pnq = forch::op::add_rms_norm_dynamic_mx_quant(
        post_attention_layernorm->eps)(
        attn_out, attn_res, post_attention_layernorm->weight->get());
      auto mlp_out = mlp->forward_prequant(
        {pnq.y, pnq.mxscale, pnq.y.shape(), attn_out.dtype(), true});
      return {std::move(mlp_out), std::move(pnq.res_out)};
    }
    auto mlp_res    = forch::op::add(attn_out, attn_res);
    auto mlp_normed = post_attention_layernorm->forward(mlp_res);
    return {mlp->forward(mlp_normed), std::move(mlp_res)};
  }
};

struct VanillaMarkovHead : public forch::nn::Module {
  forch::nn::Embedding *markov_w1;
  forch::nn::Linear    *markov_w2;

  VanillaMarkovHead(int64_t vocab_size, int64_t markov_rank) {
    markov_w1 = register_loadable("markov_w1",
      forch::nn::Embedding(vocab_size, markov_rank, forch::DType::BF16));
    markov_w2 = register_loadable("markov_w2",
      forch::nn::Linear(markov_rank, vocab_size, false, forch::DType::BF16));
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend) {
    markov_w2->convert_bf16_to_mxfp8(backend);
  }

  forch::Tensor step_bias(const forch::Tensor &prev_tokens) const {
    return markov_w2->forward(markov_w1->forward(prev_tokens));
  }
};

struct DSparkDraftModel : public forch::nn::Module {
  DSparkConfig                               config;
  forch::nn::Linear                         *fc;
  RMSNorm                                   *hidden_norm;
  forch::nn::ModuleList<DSparkDecoderLayer> *layers;
  RMSNorm                                   *norm;
  DSparkRotaryEmbedding                     *rotary_emb;
  VanillaMarkovHead                         *markov_head = nullptr;
  forch::nn::Embedding                      *embed_tokens_;
  VocabParallelLMHead                       *lm_head_;

  DSparkDraftModel(const DSparkConfig &cfg,
    const engine::EngineConfig        &engine_cfg,
    forch::nn::Embedding              *embed_tokens,
    VocabParallelLMHead               *lm_head)
      : config(cfg), embed_tokens_(embed_tokens), lm_head_(lm_head) {
    const int64_t cat_dim =
      static_cast<int64_t>(cfg.target_layer_ids.size()) * cfg.hidden_size;
    fc = register_loadable("fc",
      forch::nn::Linear(cat_dim, cfg.hidden_size, false, forch::DType::BF16));
    hidden_norm = register_loadable(
      "hidden_norm", RMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
    std::vector<std::unique_ptr<DSparkDecoderLayer>> layer_vec;
    layer_vec.reserve(static_cast<size_t>(cfg.num_hidden_layers));
    for (int64_t i = 0; i < cfg.num_hidden_layers; ++i)
      layer_vec.push_back(std::make_unique<DSparkDecoderLayer>(cfg, engine_cfg));
    layers = register_loadable("layers",
      forch::nn::ModuleList<DSparkDecoderLayer>(std::move(layer_vec)));
    norm = register_loadable("norm", RMSNorm(cfg.hidden_size, cfg.rms_norm_eps));
    rotary_emb = register_loadable("rotary_emb", DSparkRotaryEmbedding(cfg));
    if (cfg.markov_rank > 0) {
      markov_head = register_loadable("markov_head",
        VanillaMarkovHead(cfg.vocab_size, cfg.markov_rank));
    }
  }

  template <typename BackendT>
  void convert_to_mxfp8(BackendT &backend) {
    fc->convert_bf16_to_mxfp8(backend);
    for (size_t i = 0; i < layers->size(); ++i)
      (*layers)[i]->convert_to_mxfp8(backend);
    if (markov_head)
      markov_head->convert_to_mxfp8(backend);
    lm_head_->init_mxfp8_draft(backend);
  }

  // Called inside target Prefill / Verify graphs: collapses 5 target taps
  // [T, 5*H] -> [T, H] immediately so pool storage & traffic drop 5x.
  forch::Tensor project_target_hidden(
    const std::vector<forch::Tensor> &taps) const {
    if (taps.size() != config.target_layer_ids.size())
      throw forch::exception("DSparkDraftModel: target tap count mismatch");
    forch::TensorList list(taps.begin(), taps.end());
    auto cat_h = forch::Tensor(std::move(list), std::make_unique<forch::op::Cat>(1));
    return hidden_norm->forward(fc->forward(cat_h));
  }

  // Context-only KV injection (used after Prefill). Returns one tracker per
  // layer so the GE graph keeps every KV scatter alive.
  forch::TensorList inject_ctx_kv(const forch::Tensor &ctx_hidden,
    const forch::Tensor &position_ids, const forch::Tensor &write_rows,
    const std::vector<cache::FullAttentionCache *> &caches) const {
    if (caches.size() < layers->size())
      throw forch::exception("DSparkDraftModel: missing draft KV caches");
    auto pos_emb = rotary_emb->forward(position_ids);
    std::optional<forch::nn::Fp8QuantizedInput> qx_ctx;
    if (layers->size() > 0 && (*layers)[0]->self_attn->is_mxfp8()
      && ctx_hidden.dtype() == forch::DType::BF16
      && ctx_hidden.shape().back() % 64 == 0) {
      qx_ctx = forch::nn::fp8_quantize_input_mx(ctx_hidden);
    }
    forch::TensorList trackers;
    trackers.reserve(layers->size() * 2);
    for (size_t i = 0; i < layers->size(); ++i) {
      auto [kp, vp] = (*layers)[i]->self_attn->inject_ctx_kv(
        ctx_hidden, qx_ctx, pos_emb, write_rows, *caches[i]);
      auto ks = kp
        | forch::op::slice({forch::op::Slice::Interval{0, 1},
          forch::op::Slice::Interval{0, 1}, forch::op::Slice::Interval{0, 1}});
      auto vs = vp
        | forch::op::slice({forch::op::Slice::Interval{0, 1},
          forch::op::Slice::Interval{0, 1}, forch::op::Slice::Interval{0, 1}});
      trackers.push_back(std::move(ks));
      trackers.push_back(std::move(vs));
    }
    return trackers;
  }

  // Fused Context KV Inject + 5-Layer Non-Causal Draft + lm_head + k_draft-step
  // VanillaMarkov greedy walk. Runs all `gamma` noise tokens through the 5L
  // bidirectional draft backbone (exact attention), then slices the first
  // `k_draft` positions before lm_head + Markov head. Returns [d_slots, k_draft].
  forch::Tensor forward_commit_and_draft(const forch::Tensor &ctx_hidden,
    const forch::Tensor &ctx_position_ids, const forch::Tensor &ctx_write_rows,
    const forch::Tensor &noise_input_ids,
    const forch::Tensor &noise_position_ids,
    const forch::Tensor &noise_write_rows, const forch::Tensor &anchor_tokens,
    const forch::Tensor &kv_lengths, const forch::Tensor &block_table,
    int64_t d_slots, int64_t gamma, int64_t k_draft, int64_t block_size,
    const std::vector<cache::FullAttentionCache *> &caches) const {
    if (caches.size() < layers->size())
      throw forch::exception("DSparkDraftModel: missing draft KV caches");

    auto all_pos_ids    = forch::op::cat(0)(ctx_position_ids, noise_position_ids);
    auto all_write_rows = forch::op::cat(0)(ctx_write_rows, noise_write_rows);
    auto all_kv_pos_emb = rotary_emb->forward(all_pos_ids);
    const int64_t t_ctx = ctx_position_ids.shape()[0];
    const int64_t t_all = all_pos_ids.shape()[0];
    std::pair<forch::Tensor, forch::Tensor> noise_pos_emb{
      all_kv_pos_emb.first
        | forch::op::slice({forch::op::Slice::Interval{t_ctx, t_all},
          forch::op::Slice::IntervalAll{}}),
      all_kv_pos_emb.second
        | forch::op::slice({forch::op::Slice::Interval{t_ctx, t_all},
          forch::op::Slice::IntervalAll{}})};

    std::optional<forch::nn::Fp8QuantizedInput> qx_ctx;
    if (layers->size() > 0 && (*layers)[0]->self_attn->is_mxfp8()
      && ctx_hidden.dtype() == forch::DType::BF16
      && ctx_hidden.shape().back() % 64 == 0) {
      qx_ctx = forch::nn::fp8_quantize_input_mx(ctx_hidden);
    }

    auto                         hidden = embed_tokens_->forward(noise_input_ids);
    std::optional<forch::Tensor> residual;
    for (size_t i = 0; i < layers->size(); ++i) {
      auto [h, res] = (*layers)[i]->forward_residual(std::move(hidden),
        std::move(residual), ctx_hidden, qx_ctx, noise_pos_emb, all_kv_pos_emb,
        all_write_rows, kv_lengths, block_table, d_slots, gamma, block_size,
        *caches[i]);
      hidden   = std::move(h);
      residual = std::move(res);
    }
    const int64_t hidden_dim = hidden.shape().back();
    const auto    prep_kd_perm = [&](const forch::Tensor &t) {
      auto t3 = t | forch::op::reshape({d_slots, gamma, hidden_dim});
      if (k_draft < gamma) {
        t3 = t3
          | forch::op::slice({forch::op::Slice::IntervalAll{},
            forch::op::Slice::Interval{0, k_draft},
            forch::op::Slice::IntervalAll{}});
      }
      return t3 | forch::op::permute({1, 0, 2})
        | forch::op::reshape({k_draft * d_slots, hidden_dim});
    };

    if (markov_head && hidden.dtype() == forch::DType::BF16) {
      // Slice [D, 0..k_draft, H] + permute -> [k_draft * D, H], fuse final
      // Add + RmsNorm + DynamicMxQuant directly into MXFP8 lm_head, then run
      // k_draft steps of VanillaMarkov + AddArgMax950.
      auto h_perm = prep_kd_perm(hidden);
      auto base_logits = [&]() {
        if (residual.has_value() && lm_head_->has_mxfp8_draft()
          && hidden_dim % 64 == 0) {
          auto r_perm = prep_kd_perm(*residual);
          auto nq     = forch::op::add_rms_norm_dynamic_mx_quant(norm->eps)(
            h_perm, r_perm, norm->weight->get());
          auto y_shape = nq.y.shape();
          return lm_head_->forward_logits_draft_prequant(
            {nq.y, nq.mxscale, std::move(y_shape), hidden.dtype(), true});
        }
        if (residual.has_value())
          h_perm = forch::op::add(h_perm, prep_kd_perm(*residual));
        return lm_head_->forward_logits_draft(norm->forward(h_perm));
      }();
      const int64_t vocab = base_logits.shape()[1];
      auto          base_3d =
        base_logits | forch::op::reshape({k_draft, d_slots, vocab});

      forch::Tensor     prev = anchor_tokens; // [d_slots] INT64
      forch::TensorList drafted;
      drafted.reserve(static_cast<size_t>(k_draft));
      for (int64_t s = 0; s < k_draft; ++s) {
        auto bias = markov_head->step_bias(prev); // [d_slots, vocab] BF16
        auto top1 =
          forch::op::add_argmax950(s)(base_3d, bias); // [d_slots, 1] INT64
        drafted.push_back(top1);
        prev = top1 | forch::op::reshape({d_slots});
      }
      return forch::Tensor(std::move(drafted),
        std::make_unique<forch::op::Cat>(1)); // [d_slots, k_draft] INT64
    }

    if (residual)
      hidden = forch::op::add(hidden, *residual);
    auto out_hidden = norm->forward(hidden); // [d_slots * gamma, hidden_size]
    if (k_draft < gamma) {
      out_hidden = out_hidden
        | forch::op::reshape({d_slots, gamma, hidden_dim})
        | forch::op::slice({forch::op::Slice::IntervalAll{},
          forch::op::Slice::Interval{0, k_draft},
          forch::op::Slice::IntervalAll{}})
        | forch::op::reshape({d_slots * k_draft, hidden_dim});
    }

    auto          base_logits = lm_head_->forward_logits_draft(out_hidden);
    const int64_t vocab       = base_logits.shape()[1];
    auto          base_3d =
      base_logits | forch::op::reshape({d_slots, k_draft, vocab});

    forch::Tensor     prev = anchor_tokens; // [d_slots] INT64
    forch::TensorList drafted;
    drafted.reserve(static_cast<size_t>(k_draft));
    for (int64_t s = 0; s < k_draft; ++s) {
      auto base_s = base_3d
        | forch::op::slice({forch::op::Slice::IntervalAll{},
          forch::op::Slice::Interval{s, s + 1},
          forch::op::Slice::IntervalAll{}})
        | forch::op::reshape({d_slots, vocab});
      auto logits_s =
        markov_head ? forch::op::add(base_s, markov_head->step_bias(prev))
                    : base_s;
      auto top1 = forch::op::topk(1, -1, true)(logits_s).indices; // [D, 1] INT64
      drafted.push_back(top1);
      prev = top1 | forch::op::reshape({d_slots});
    }
    return forch::Tensor(
      std::move(drafted), std::make_unique<forch::op::Cat>(1)); // [d_slots, k_draft] INT64
  }
};

} // namespace finer::models::qwen35
