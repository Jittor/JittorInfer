#pragma once

#include "config-qwen4.hpp"
#include "../qwen3.5/model-qwen3.5.hpp"

#include <forch/backend/forch-ge.hpp>
#include <forch/huggingface/pretrained.hpp>
#include <forch/nn/embedding.hpp>
#include <forch/nn/linear.hpp>
#include <forch/nn/module.hpp>
#include <forch/nn/parameter.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/custom_ops_950.hpp>
#include <forch/ops/div.hpp>
#include <forch/ops/dynamic_block_quant.hpp>
#include <forch/ops/ge/moe_finalize_routing.hpp>
#include <forch/ops/ge/moe_gating_top_k_softmax.hpp>
#include <forch/ops/ge/moe_init_routing.hpp>
#include <forch/ops/grouped_mat_mul.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/mat_mul.hpp>
#include <forch/ops/mxfp8_ops.hpp>
#include <forch/ops/reduce.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/rms_norm.hpp>
#include <forch/ops/rsqrt.hpp>
#include <forch/ops/sigmoid.hpp>
#include <forch/ops/slice.hpp>
#include <forch/ops/split.hpp>
#include <forch/ops/swiglu.hpp>
#include <forch/ops/swiglu_group_quant.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace finer::models::qwen4 {

namespace detail {

inline uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const uint32_t lsb = (u >> 16U) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<uint16_t>(u >> 16U);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16U;
  float    v = 0.0F;
  std::memcpy(&v, &u, 4);
  return v;
}

inline forch::Tensor make_bf16_const(std::vector<uint16_t> vals,
  forch::Shape shape) {
  std::vector<uint8_t> bytes(vals.size() * 2);
  std::memcpy(bytes.data(), vals.data(), bytes.size());
  return forch::Tensor({},
    std::make_unique<forch::nn::WeightShard::ShardConstant>(
      std::move(bytes), std::move(shape), forch::DType::BF16));
}

inline forch::Tensor make_bf16_scalar(float v) {
  return make_bf16_const({f32_to_bf16(v)}, {1});
}

inline std::vector<uint16_t> scale_bf16_const(
  const forch::Tensor &t, float scale) {
  const auto *cst = dynamic_cast<const forch::op::Const *>(t.get_op());
  if (!cst || t.dtype() != forch::DType::BF16) {
    throw forch::exception("qwen4: expected BF16 Const weight");
  }
  size_t n = 1;
  for (int64_t d : t.shape()) n *= static_cast<size_t>(d);
  const auto           *src = reinterpret_cast<const uint16_t *>(cst->buffer());
  std::vector<uint16_t> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = f32_to_bf16(bf16_to_f32(src[i]) * scale);
  }
  return out;
}

} // namespace detail

/// Grouped zero-centered RMSNorm matching Qwen4 `GroupedGemmaRMSNorm`:
/// reshapes [T, hc_count * H] -> [T, hc_count, H], normalizes each branch
/// independently, and multiplies by (1.0 + weight).
struct GroupedGemmaRMSNorm : public forch::nn::Module {
  forch::nn::Parameter        *weight;
  int64_t                      total_dim;
  int64_t                      group_size;
  int64_t                      num_groups;
  float                        eps;
  std::optional<forch::Tensor> ones_group_;
  std::optional<forch::Tensor> weight_plus_one_;
  std::optional<forch::Tensor> weight_plus_one_1d_;

  GroupedGemmaRMSNorm(int64_t total_dim_, int64_t group_size_, float eps_)
      : total_dim(total_dim_), group_size(group_size_),
        num_groups(total_dim_ / group_size_), eps(eps_) {
    if (total_dim <= 0 || group_size <= 0 || total_dim % group_size != 0) {
      throw forch::exception("GroupedGemmaRMSNorm: invalid group dimensions");
    }
    weight = register_loadable(
      "weight", forch::nn::Parameter({total_dim}, forch::DType::BF16));
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    const auto  w   = weight->get();
    const auto *cst = dynamic_cast<const forch::op::Const *>(w.get_op());
    if (!cst || w.dtype() != forch::DType::BF16) {
      throw forch::exception("GroupedGemmaRMSNorm: expected BF16 Const weight");
    }
    const auto           *src = reinterpret_cast<const uint16_t *>(cst->buffer());
    std::vector<uint16_t> w1(static_cast<size_t>(total_dim));
    for (int64_t i = 0; i < total_dim; ++i) {
      w1[static_cast<size_t>(i)] =
        detail::f32_to_bf16(detail::bf16_to_f32(src[i]) + 1.0F);
    }
    std::vector<uint16_t> w1_copy = w1;
    weight_plus_one_ = detail::make_bf16_const(std::move(w1), {1, total_dim});
    weight_plus_one_1d_ =
      detail::make_bf16_const(std::move(w1_copy), {total_dim});
    ones_group_ = detail::make_bf16_const(
      std::vector<uint16_t>(
        static_cast<size_t>(group_size), detail::f32_to_bf16(1.0F)),
      {group_size});
  }

  const forch::Tensor &weight_plus_one_1d() const {
    return *weight_plus_one_1d_;
  }

  forch::Tensor forward(const forch::Tensor &x) const {
    const int64_t rows   = x.shape()[0];
    auto          x3     = x | forch::op::reshape({rows, num_groups, group_size});
    auto          normed = forch::op::rms_norm(eps)(x3, *ones_group_)
      | forch::op::reshape({rows, total_dim});
    return forch::op::mul(normed, *weight_plus_one_);
  }
};

/// Optimized Hyper-Connection GatedResidual for Ascend 950:
/// - Pre-scales `input_mix_weight_down` and `block_inject_weight` by `1/hc`
///   and merges them into a single `[hc_lowrank + hc_count, hc*H]` GEMM!
/// - Optional MXFP8 quantization for `merged_down_inject` & `input_mix_weight_up`.
/// - Uses Ascend 950 SIMD `HcMixPost950` (1 kernel instead of Sigmoid+Mul+Sum+Mul)
///   and `HcCombineNorm950` (1 kernel fusing combine + next GroupedGemmaRMSNorm!).
struct GatedResidual : public forch::nn::Module {
  GroupedGemmaRMSNorm *hc_norm;
  forch::nn::Linear   *input_mix_weight_down;
  forch::nn::Linear   *input_mix_weight_up;
  forch::nn::Linear   *block_inject_weight = nullptr;
  int64_t              hc_count;
  int64_t              hidden_size;
  int64_t              hc_lowrank;
  float                eps;
  bool                 use_combine;

  // Merged [lowrank (+ hc_count), hc*H] BF16 (pre-scaled by 1/hc) or MXFP8.
  std::optional<forch::Tensor> merged_di_bf16_;
  std::optional<forch::Tensor> merged_di_mx_w_;
  std::optional<forch::Tensor> merged_di_mx_s_;
  std::optional<forch::Tensor> up_mx_w_;
  std::optional<forch::Tensor> up_mx_s_;

  GatedResidual(int64_t hc_count_, int64_t hidden_size_, int64_t hc_lowrank_,
    float eps_, bool use_combine_)
      : hc_count(hc_count_), hidden_size(hidden_size_), hc_lowrank(hc_lowrank_),
        eps(eps_), use_combine(use_combine_) {
    const int64_t hc_dim = hc_count * hidden_size;
    hc_norm = register_loadable(
      "hc_norm", GroupedGemmaRMSNorm(hc_dim, hidden_size, eps));
    input_mix_weight_down = register_loadable("input_mix_weight_down",
      forch::nn::Linear(hc_dim, hc_lowrank, false, forch::DType::BF16));
    input_mix_weight_up = register_loadable("input_mix_weight_up",
      forch::nn::Linear(hc_lowrank, hc_dim, false, forch::DType::BF16));
    if (use_combine) {
      block_inject_weight = register_loadable("block_inject_weight",
        forch::nn::Linear(hc_dim, hc_count, false, forch::DType::BF16));
    }
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    const int64_t hc_dim = hc_count * hidden_size;
    const float   inv_hc = 1.0F / static_cast<float>(hc_count);
    auto          down_s =
      detail::scale_bf16_const(input_mix_weight_down->raw_weight(), inv_hc);
    if (use_combine && block_inject_weight != nullptr) {
      auto inj_s =
        detail::scale_bf16_const(block_inject_weight->raw_weight(), inv_hc);
      down_s.insert(down_s.end(), inj_s.begin(), inj_s.end());
      merged_di_bf16_ = detail::make_bf16_const(
        std::move(down_s), {hc_lowrank + hc_count, hc_dim});
    } else {
      merged_di_bf16_ =
        detail::make_bf16_const(std::move(down_s), {hc_lowrank, hc_dim});
    }
  }

  void convert_to_mxfp8(forch::GEBackend &backend) {
    if (merged_di_bf16_ && !merged_di_mx_w_) {
      auto [w, s]     = backend.upload_mxfp8_from_bf16(*merged_di_bf16_);
      merged_di_mx_w_ = std::move(w);
      merged_di_mx_s_ = std::move(s);
      merged_di_bf16_.reset();
    }
    if (!up_mx_w_ && input_mix_weight_up->raw_weight().shape()[1] % 64 == 0) {
      auto [w, s] =
        backend.upload_mxfp8_from_bf16(input_mix_weight_up->raw_weight());
      up_mx_w_ = std::move(w);
      up_mx_s_ = std::move(s);
    }
  }

  /// Mix streams using `prepared_h_norm` (when precomputed by the preceding
  /// HcCombineNorm950) or normalizing `hyper_input` on the fly.
  /// Returns {mixed [T, H], inject_logits [T, hc]} (inject_logits empty if !use_combine).
  std::pair<forch::Tensor, std::optional<forch::Tensor>> mix(
    const forch::Tensor &hyper_input,
    const std::optional<forch::Tensor> &prepared_h_norm = std::nullopt) const {
    auto h_norm = prepared_h_norm ? *prepared_h_norm
                                  : hc_norm->forward(hyper_input);
    forch::Tensor di = (merged_di_mx_w_ && merged_di_mx_s_)
      ? [&]() {
          auto qx = forch::nn::fp8_quantize_input_mx(h_norm);
          return forch::nn::fp8_matmul_prequant(
            qx, *merged_di_mx_w_, *merged_di_mx_s_, nullptr);
        }()
      : forch::op::mat_mul(false, true)(h_norm, *merged_di_bf16_);

    auto [low_raw, inj_logits] = use_combine
      ? [&]() -> std::pair<forch::Tensor, std::optional<forch::Tensor>> {
          auto parts = forch::op::split_v(di, {hc_lowrank, hc_count}, -1);
          return {std::move(parts[0]), std::move(parts[1])};
        }()
      : std::pair<forch::Tensor, std::optional<forch::Tensor>>{
          std::move(di), std::nullopt};

    auto low      = forch::op::silu(low_raw);
    auto w_logits = (up_mx_w_ && up_mx_s_)
      ? [&]() {
          auto ql = forch::nn::fp8_quantize_input_mx(low);
          return forch::nn::fp8_matmul_prequant(ql, *up_mx_w_, *up_mx_s_, nullptr);
        }()
      : input_mix_weight_up->forward(low);
    auto mixed = forch::op::hc_mix_post950(hc_count, hidden_size)(w_logits, h_norm);
    return {std::move(mixed), std::move(inj_logits)};
  }

  /// Fused combine + next GroupedGemmaRMSNorm in 1 Ascend 950 SIMD kernel.
  /// When `next_norm_w_1d` is provided (`emit_norm=1`), returns {new_residual, next_h_norm}.
  /// Otherwise (`emit_norm=0`), returns {new_residual, std::nullopt}.
  std::pair<forch::Tensor, std::optional<forch::Tensor>> combine_and_norm(
    const forch::Tensor &block_output, const forch::Tensor &residual,
    const forch::Tensor &inject_logits,
    const forch::Tensor *next_norm_w_1d) const {
    const int64_t emit_n = (next_norm_w_1d != nullptr) ? 1 : 0;
    const auto   &nw =
      next_norm_w_1d ? *next_norm_w_1d : hc_norm->weight_plus_one_1d();
    auto out = forch::op::hc_combine_norm950(
      hc_count, hidden_size, eps, emit_n)(block_output, residual, inject_logits, nw);
    if (emit_n != 0) {
      return {std::move(out.new_residual), std::move(out.next_h_norm)};
    }
    return {std::move(out.new_residual), std::nullopt};
  }
};

/// HBM-resident FP8 PLE N-gram table (20.48 GB streamed directly into NPU HBM
/// with 0 MB persistent Host RAM). CPU only hashes the 16 int64 row indices per
/// token (~5 us/step); NPU runs fused PleGatherFp8950 (~5 us/step).
struct Qwen4PleHbmTable {
  int64_t              ngram_size      = 3;
  int64_t              heads_per_ngram = 8;
  int64_t              ngram_heads     = 16;
  int64_t              head_dim        = 128;
  int64_t              embed_dim       = 2048;
  int64_t              eos_token_id    = 248044;
  int64_t              total_rows      = 0;
  std::vector<int64_t> multipliers;
  std::vector<int64_t> head_vocab_sizes;
  std::vector<int64_t> head_offsets;

  std::optional<forch::Tensor> table_dev_; // [total_rows, 128] FP8_E4M3 in HBM
  std::optional<forch::Tensor> lut_dev_;   // [256] BF16 in HBM

  void load_and_upload(forch::huggingface::Pretrained *loader,
    const Qwen4Config &cfg, const std::string &prefix,
    forch::GEBackend &backend) {
    const auto t0   = std::chrono::steady_clock::now();
    ngram_size      = cfg.ngram_size;
    heads_per_ngram = cfg.heads_per_ngram;
    ngram_heads     = (ngram_size - 1) * heads_per_ngram;
    embed_dim       = cfg.ple_embed_dim;
    head_dim        = embed_dim / ngram_heads;
    eos_token_id    = cfg.eos_token_id;

    auto read_i64 = [&](const std::string &key, int64_t expected_len) {
      auto        t   = loader->load(prefix + "." + key);
      const auto *cst = dynamic_cast<const forch::op::Const *>(t.get_op());
      if (!cst || t.dtype() != forch::DType::INT64
        || t.shape() != forch::Shape{expected_len}) {
        throw forch::exception("Qwen4PleHbmTable: invalid buffer " + key);
      }
      const auto *p = reinterpret_cast<const int64_t *>(cst->buffer());
      return std::vector<int64_t>(p, p + expected_len);
    };
    multipliers      = read_i64("layer_multipliers", ngram_size);
    head_vocab_sizes = read_i64("ngram_heads_vocab_sizes", ngram_heads);
    head_offsets     = read_i64("ngram_heads_offsets", ngram_heads);

    float weight_scale = 1.0F;
    {
      auto        ws  = loader->load(prefix + ".ngram_embedding.weight_scale");
      const auto *cst = dynamic_cast<const forch::op::Const *>(ws.get_op());
      if (!cst) {
        throw forch::exception("Qwen4PleHbmTable: missing weight_scale");
      }
      if (ws.dtype() == forch::DType::BF16) {
        uint16_t b = 0;
        std::memcpy(&b, cst->buffer(), 2);
        weight_scale = detail::bf16_to_f32(b);
      } else if (ws.dtype() == forch::DType::FP32) {
        std::memcpy(&weight_scale, cst->buffer(), 4);
      } else {
        throw forch::exception("Qwen4PleHbmTable: unsupported weight_scale dtype");
      }
    }

    std::array<uint16_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
      const int sign = (i >> 7) & 1;
      const int exp  = (i >> 3) & 0xF;
      const int mant = i & 7;
      float     v    = 0.0F;
      if (exp == 0xF && mant == 0x7) {
        v = 0.0F;
      } else if (exp == 0) {
        v = std::ldexp(static_cast<float>(mant), -9);
      } else {
        v = std::ldexp(1.0F + static_cast<float>(mant) * 0.125F, exp - 7);
      }
      if (sign)
        v = -v;
      lut[static_cast<size_t>(i)] = detail::f32_to_bf16(v * weight_scale);
    }
    lut_dev_ = backend.upload_device_const(
      lut.data(), lut.size() * sizeof(uint16_t), {256}, forch::DType::BF16);

    const int64_t n_shards = cfg.split_ngram_parts;
    auto          s0       = loader->load(prefix + ".ngram_embedding.shard_0.weight");
    const auto   *c0       = dynamic_cast<const forch::op::Const *>(s0.get_op());
    if (!c0 || s0.dtype() != forch::DType::FP8_E4M3 || s0.shape().size() != 2
      || s0.shape()[1] != head_dim) {
      throw forch::exception("Qwen4PleHbmTable: unexpected shard_0 shape/dtype");
    }
    const int64_t shard_rows  = s0.shape()[0];
    const size_t  shard_bytes = static_cast<size_t>(shard_rows) * static_cast<size_t>(head_dim);
    total_rows                = n_shards * shard_rows;
    const size_t total_bytes  = static_cast<size_t>(total_rows) * static_cast<size_t>(head_dim);

    table_dev_ = backend.upload_device_const_chunked(
      total_bytes, {total_rows, head_dim}, forch::DType::FP8_E4M3,
      [&](const auto &write_chunk) {
        write_chunk(0, c0->buffer(), shard_bytes);
        for (int64_t s = 1; s < n_shards; ++s) {
          auto t = loader->load(prefix + ".ngram_embedding.shard_"
            + std::to_string(s) + ".weight");
          const auto *cst = dynamic_cast<const forch::op::Const *>(t.get_op());
          if (!cst || t.dtype() != forch::DType::FP8_E4M3
            || t.shape()[0] != shard_rows || t.shape()[1] != head_dim) {
            throw forch::exception(
              "Qwen4PleHbmTable: unexpected shard at " + std::to_string(s));
          }
          write_chunk(
            static_cast<size_t>(s) * shard_bytes, cst->buffer(), shard_bytes);
          if ((s + 1) % 8 == 0) {
            loader->drop_page_cache();
          }
        }
      });
    loader->drop_page_cache();
    const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
    spdlog::info(
      "Qwen4PleHbmTable: uploaded {} FP8 shards ({:.2f} GB, {} rows x {}) to HBM in {:.2f}s (scale={:.6f})",
      n_shards, static_cast<double>(total_bytes) / 1e9, total_rows, head_dim,
      secs, weight_scale);
  }

  /// Hash a single 3-token window [c0, c1, c2] (oldest -> current) into 16
  /// global row indices `dst_ids[0..15]`. Zero memory/disk I/O!
  void hash_window(int64_t c0, int64_t c1, int64_t c2,
    int64_t *dst_ids) const {
    const int64_t s0 = c2;
    const int64_t s1 = (c1 == eos_token_id) ? eos_token_id : c1;
    const int64_t s2 =
      (c1 == eos_token_id || c0 == eos_token_id) ? eos_token_id : c0;

    const uint64_t m0   = static_cast<uint64_t>(multipliers[0]);
    const uint64_t m1   = static_cast<uint64_t>(multipliers[1]);
    const uint64_t m2   = static_cast<uint64_t>(multipliers[2]);
    const int64_t  mix2 = static_cast<int64_t>(
      (static_cast<uint64_t>(s0) * m0) ^ (static_cast<uint64_t>(s1) * m1));
    const int64_t  mix3 = static_cast<int64_t>(
      static_cast<uint64_t>(mix2) ^ (static_cast<uint64_t>(s2) * m2));

    for (int64_t h = 0; h < heads_per_ngram; ++h) {
      const int64_t mod = head_vocab_sizes[static_cast<size_t>(h)];
      int64_t       r   = mix2 % mod;
      if (r < 0) r += mod;
      dst_ids[h] = r + head_offsets[static_cast<size_t>(h)];
    }
    for (int64_t h = 0; h < heads_per_ngram; ++h) {
      const int64_t hh  = heads_per_ngram + h;
      const int64_t mod = head_vocab_sizes[static_cast<size_t>(hh)];
      int64_t       r   = mix3 % mod;
      if (r < 0) r += mod;
      dst_ids[hh] = r + head_offsets[static_cast<size_t>(hh)];
    }
  }
};

/// Graph-side inputs for the single PLE layer (layer_id == 1).
struct PleStepInputs {
  forch::Tensor table;    // [total_rows, 128] FP8_E4M3 DeviceConstRef
  forch::Tensor lut;      // [256] BF16 DeviceConstRef
  forch::Tensor ids;      // [T, 16] INT64
  forch::Tensor tap0;     // [T] INT64 (lag 9)
  forch::Tensor tap1;     // [T] INT64 (lag 6)
  forch::Tensor tap2;     // [T] INT64 (lag 3)
  forch::Tensor next_src; // [B * 9] INT64
  forch::Tensor next_dst; // [B * 9] INT64
  forch::Tensor valid;    // [T, 1] BF16 (1.0 valid, 0.0 padded)
  cache::Pool  *conv_pool = nullptr; // [1 + B * 9, 8192] BF16
};

/// Qwen4 PLE layer (HBM FP8 gather, key/value proj, grouped norm gating, dilated depthwise conv).
struct Qwen4PleLayer : public forch::nn::Module {
  forch::nn::Linear   *key_proj;
  forch::nn::Linear   *value_proj;
  GroupedGemmaRMSNorm *norm_key;
  GroupedGemmaRMSNorm *norm_query;
  GroupedGemmaRMSNorm *norm_conv;
  forch::nn::Parameter *conv1d_weight;

  int64_t                                     hidden_size;
  int64_t                                     hc_count;
  int64_t                                     hc_dim;
  std::array<std::optional<forch::Tensor>, 4> conv_w_taps_;

  explicit Qwen4PleLayer(const Qwen4Config &cfg)
      : hidden_size(cfg.base.hidden_size), hc_count(cfg.hc_count),
        hc_dim(cfg.hc_count * cfg.base.hidden_size) {
    key_proj = register_loadable("key_proj",
      forch::nn::Linear(cfg.ple_embed_dim, hc_dim, false, forch::DType::BF16));
    value_proj = register_loadable("value_proj",
      forch::nn::Linear(
        cfg.ple_embed_dim, hidden_size, false, forch::DType::BF16));
    norm_key = register_loadable("norm_key",
      GroupedGemmaRMSNorm(hc_dim, hidden_size, cfg.base.rms_norm_eps));
    norm_query = register_loadable("norm_query",
      GroupedGemmaRMSNorm(hc_dim, hidden_size, cfg.base.rms_norm_eps));
    norm_conv = register_loadable("norm_conv",
      GroupedGemmaRMSNorm(hc_dim, hidden_size, cfg.base.rms_norm_eps));
    conv1d_weight = register_loadable("conv1d.weight",
      forch::nn::Parameter(
        {hc_dim, 1, cfg.ple_conv_kernel_size}, forch::DType::BF16));
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    const auto  w   = conv1d_weight->get();
    const auto *cst = dynamic_cast<const forch::op::Const *>(w.get_op());
    if (!cst || w.dtype() != forch::DType::BF16 || w.shape().size() != 3
      || w.shape()[0] != hc_dim || w.shape()[2] != 4) {
      throw forch::exception("Qwen4PleLayer: unexpected conv1d.weight");
    }
    const auto *src = reinterpret_cast<const uint16_t *>(cst->buffer());
    for (int k = 0; k < 4; ++k) {
      std::vector<uint16_t> tap(static_cast<size_t>(hc_dim));
      for (int64_t c = 0; c < hc_dim; ++c) {
        tap[static_cast<size_t>(c)] = src[c * 4 + k];
      }
      conv_w_taps_[static_cast<size_t>(k)] =
        detail::make_bf16_const(std::move(tap), {1, hc_dim});
    }
  }

  /// Returns {updated_hidden [T, hc*H], conv_pool_tracker}.
  std::pair<forch::Tensor, forch::Tensor> forward(const forch::Tensor &hidden,
    const PleStepInputs &ple_in) const {
    const int64_t rows   = hidden.shape()[0];
    auto          embeds = forch::op::ple_gather_fp8950()(
      ple_in.table, ple_in.ids, ple_in.lut); // [T, 2048] BF16
    auto key = key_proj->forward(embeds);    // [T, 8192]
    auto val = value_proj->forward(embeds);  // [T, 2048]

    auto kn = norm_key->forward(key)
      | forch::op::reshape({rows, hc_count, hidden_size});
    auto qn = norm_query->forward(hidden)
      | forch::op::reshape({rows, hc_count, hidden_size});

    auto dot = (forch::op::mul(kn | forch::op::cast(forch::DType::FP32),
                  qn | forch::op::cast(forch::DType::FP32))
      | forch::op::reduce_sum({-1}, true));
    const float inv_sqrt_h = 1.0F / std::sqrt(static_cast<float>(hidden_size));
    auto        g          = forch::op::mul(dot,
               forch::op::load_from_vector(std::vector<float>{inv_sqrt_h}, {1}));
    auto g2 = forch::op::add(forch::op::mul(g, g),
      forch::op::load_from_vector(std::vector<float>{1e-12F}, {1}));
    auto abs_g = forch::op::mul(g2, forch::op::rsqrt()(g2));
    auto sg    = forch::op::mul(g, forch::op::rsqrt()(abs_g));
    auto gate  = forch::op::sigmoid()(sg) | forch::op::cast(forch::DType::BF16);

    auto gated_val = forch::op::mul(
      gate, val | forch::op::reshape({rows, 1, hidden_size}))
      | forch::op::reshape({rows, hc_dim});
    auto gv_norm = norm_conv->forward(gated_val); // [T, 8192]

    auto buf = forch::op::cat(0)(ple_in.conv_pool->input(), gv_norm);
    auto t0  = forch::op::index_select(0)(buf, ple_in.tap0);
    auto t1  = forch::op::index_select(0)(buf, ple_in.tap1);
    auto t2  = forch::op::index_select(0)(buf, ple_in.tap2);
    auto c01 = forch::op::add(
      forch::op::mul(t0, *conv_w_taps_[0]), forch::op::mul(t1, *conv_w_taps_[1]));
    auto c23 = forch::op::add(forch::op::mul(t2, *conv_w_taps_[2]),
      forch::op::mul(gv_norm, *conv_w_taps_[3]));
    auto conv_out = forch::op::silu(forch::op::add(c01, c23));

    auto next_state = forch::op::index_select(0)(buf, ple_in.next_src);
    auto pool_out   = ple_in.conv_pool->scatter(ple_in.next_dst, next_state);
    auto tracker    = pool_out
      | forch::op::slice(
        {forch::op::Slice::Interval{0, 1}, forch::op::Slice::Interval{0, 1}});

    auto ple_out =
      forch::op::mul(forch::op::add(gated_val, conv_out), ple_in.valid);
    return {forch::op::add(hidden, ple_out), std::move(tracker)};
  }
};

/// 256-expert FP8 Block128 MoE backed by device-resident DeviceConstRef weights
/// and CANN 9.2 native QuantGroupedMatMul + DynamicBlockQuant + SwigluGroupQuant.
struct Qwen4Fp8Experts : public forch::nn::Module {
  int64_t experts;
  int64_t hidden;
  int64_t intermediate;

  std::optional<forch::Tensor> gate_up_w_; // [E, 2*I, H] FP8_E4M3 (DeviceConstRef)
  std::optional<forch::Tensor> gate_up_s_; // [E, 2*I/128, H/128] FP32
  std::optional<forch::Tensor> down_w_;    // [E, H, I] FP8_E4M3
  std::optional<forch::Tensor> down_s_;    // [E, H/128, I/128] FP32

  explicit Qwen4Fp8Experts(const Qwen4Config &cfg)
      : experts(cfg.base.num_experts), hidden(cfg.base.hidden_size),
        intermediate(cfg.base.moe_intermediate_size) {
    if (hidden % 128 != 0 || intermediate % 128 != 0) {
      throw forch::exception("Qwen4Fp8Experts: dims must be multiples of 128");
    }
  }

  void load_and_upload(forch::nn::Loader *loader, const std::string &prefix,
    forch::GEBackend &backend, std::vector<uint8_t> &w_scratch,
    std::vector<float> &s_scratch) {
    const int64_t gu_n = 2 * intermediate;
    const size_t  w_g_bytes =
      static_cast<size_t>(intermediate) * static_cast<size_t>(hidden);
    const size_t  w_gu_bytes =
      static_cast<size_t>(experts) * static_cast<size_t>(gu_n)
      * static_cast<size_t>(hidden);
    const size_t  s_g_elems =
      static_cast<size_t>(intermediate / 128) * static_cast<size_t>(hidden / 128);
    const size_t  s_gu_elems = static_cast<size_t>(experts) * 2 * s_g_elems;

    w_scratch.resize(w_gu_bytes);
    s_scratch.resize(s_gu_elems);

    auto copy_const = [](forch::nn::Loader *ld, const std::string &key,
                        forch::DType dt, size_t expected_bytes, void *dst) {
      auto        t   = ld->load(key);
      const auto *cst = dynamic_cast<const forch::op::Const *>(t.get_op());
      if (!cst || t.dtype() != dt) {
        throw forch::exception("Qwen4Fp8Experts: bad tensor " + key);
      }
      std::memcpy(dst, cst->buffer(), expected_bytes);
    };

    for (int64_t e = 0; e < experts; ++e) {
      const std::string ep = prefix + "." + std::to_string(e);
      uint8_t *w_dst = w_scratch.data() + static_cast<size_t>(e) * 2 * w_g_bytes;
      float   *s_dst = s_scratch.data() + static_cast<size_t>(e) * 2 * s_g_elems;
      copy_const(loader, ep + ".gate_proj.weight", forch::DType::FP8_E4M3,
        w_g_bytes, w_dst);
      copy_const(loader, ep + ".up_proj.weight", forch::DType::FP8_E4M3,
        w_g_bytes, w_dst + w_g_bytes);
      copy_const(loader, ep + ".gate_proj.weight_scale_inv", forch::DType::FP32,
        s_g_elems * sizeof(float), s_dst);
      copy_const(loader, ep + ".up_proj.weight_scale_inv", forch::DType::FP32,
        s_g_elems * sizeof(float), s_dst + s_g_elems);
    }
    gate_up_w_ = backend.upload_device_const(w_scratch.data(), w_gu_bytes,
      {experts, gu_n, hidden}, forch::DType::FP8_E4M3);
    gate_up_s_ = backend.upload_device_const(s_scratch.data(),
      s_gu_elems * sizeof(float), {experts, gu_n / 128, hidden / 128},
      forch::DType::FP32);

    const size_t w_d_one   = w_g_bytes;
    const size_t w_d_bytes = static_cast<size_t>(experts) * w_d_one;
    const size_t s_d_one   = s_g_elems;
    const size_t s_d_elems = static_cast<size_t>(experts) * s_d_one;
    for (int64_t e = 0; e < experts; ++e) {
      const std::string ep = prefix + "." + std::to_string(e);
      copy_const(loader, ep + ".down_proj.weight", forch::DType::FP8_E4M3,
        w_d_one, w_scratch.data() + static_cast<size_t>(e) * w_d_one);
      copy_const(loader, ep + ".down_proj.weight_scale_inv", forch::DType::FP32,
        s_d_one * sizeof(float),
        s_scratch.data() + static_cast<size_t>(e) * s_d_one);
    }
    down_w_ = backend.upload_device_const(w_scratch.data(), w_d_bytes,
      {experts, hidden, intermediate}, forch::DType::FP8_E4M3);
    down_s_ = backend.upload_device_const(s_scratch.data(),
      s_d_elems * sizeof(float), {experts, hidden / 128, intermediate / 128},
      forch::DType::FP32);
  }

  forch::Tensor forward(const forch::Tensor &x, const forch::Tensor &scores,
    const forch::Tensor &indices) const {
    using namespace forch::op;
    auto routing = ge::moe_init_routing(experts)(x, indices);
    auto qx      = dynamic_block_quant(1, 128)(routing.expanded_x);
    auto gu      = quant_grouped_mat_mul(qx.y, *gate_up_w_, qx.scale,
           *gate_up_s_, routing.expert_tokens_count_or_cumsum,
           forch::DType::BF16, /*transpose_weight=*/true);
    auto act     = swiglu_group_quant(128)(gu);
    auto y       = quant_grouped_mat_mul(act.y, *down_w_, act.scale, *down_s_,
            routing.expert_tokens_count_or_cumsum, forch::DType::BF16,
            /*transpose_weight=*/true);
    return ge::moe_finalize_routing()(
      y, routing.expanded_row_idx, scores | cast(x.dtype()), indices);
  }
};

struct Qwen4MoE : public forch::nn::Module {
  Qwen4Fp8Experts   *experts;
  MLP               *shared_expert;
  forch::nn::Linear *gate;
  forch::nn::Linear *shared_expert_gate;
  int64_t            top_k;
  int64_t            num_experts;
  int64_t            shared_inter;

  // Merged [2*shared_inter + num_experts + 1, H] BF16 (1 GEMM instead of 3!)
  std::optional<forch::Tensor> merged_shared_router_w_;

  Qwen4MoE(const Qwen4Config &cfg, const engine::EngineConfig &engine_cfg)
      : top_k(cfg.base.num_experts_per_tok), num_experts(cfg.base.num_experts),
        shared_inter(cfg.base.shared_expert_intermediate_size) {
    experts = register_loadable("experts", Qwen4Fp8Experts(cfg));
    gate    = register_loadable("gate",
         forch::nn::Linear(cfg.base.hidden_size, num_experts, false,
           forch::DType::BF16));
    shared_expert = register_loadable("shared_expert",
      MLP(cfg.base.hidden_size, shared_inter, engine_cfg.tp,
        forch::DType::BF16));
    shared_expert_gate = register_loadable("shared_expert_gate",
      forch::nn::Linear(cfg.base.hidden_size, 1, false, forch::DType::BF16));
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    if (shared_expert->merged_weight_ && !gate->has_bias()
      && !shared_expert_gate->has_bias()) {
      merged_shared_router_w_ = forch::op::concat_consts_dim0({
        *shared_expert->merged_weight_,
        gate->raw_weight(),
        shared_expert_gate->raw_weight(),
      });
    }
  }

  forch::Tensor forward(const forch::Tensor &x) const {
    using namespace forch::op;
    auto [shared_gu, router_logits, shared_gate_logit] =
      merged_shared_router_w_
      ? [&]() -> std::tuple<forch::Tensor, forch::Tensor, forch::Tensor> {
          auto all   = mat_mul(false, true)(x, *merged_shared_router_w_);
          auto parts = split_v(all, {2 * shared_inter, num_experts, 1}, -1);
          return {std::move(parts[0]), std::move(parts[1]), std::move(parts[2])};
        }()
      : std::tuple<forch::Tensor, forch::Tensor, forch::Tensor>{
          mat_mul(false, true)(x, *shared_expert->merged_weight_),
          gate->forward(x),
          shared_expert_gate->forward(x)};

    auto routing = ge::moe_gating_top_k_softmax(top_k, /*renorm=*/true)(
      router_logits | cast(forch::DType::FP32));
    auto routed = experts->forward(x, routing.y, routing.expert_idx);
    auto shared = mul(
      shared_expert->down_proj->forward(shared_gu | swiglu(-1)),
      sigmoid()(shared_gate_logit));
    return add(routed, shared);
  }
};

struct Qwen4DecoderLayer : public forch::nn::Module {
  bool                        is_full_attention;
  qwen35::Qwen35Attention    *self_attn   = nullptr;
  qwen35::Qwen35GatedDeltaNet *linear_attn = nullptr;
  Qwen4MoE                   *mlp;
  GatedResidual              *attn_hyper_connection;
  GatedResidual              *mlp_hyper_connection;
  Qwen4PleLayer              *ple = nullptr;

  Qwen4DecoderLayer(const Qwen4Config &cfg,
    const engine::EngineConfig &engine_cfg, int64_t idx)
      : is_full_attention(
          cfg.base.layer_is_full_attention.at(static_cast<size_t>(idx))) {
    if (is_full_attention) {
      self_attn = register_loadable(
        "self_attn", qwen35::Qwen35Attention(cfg.base, engine_cfg));
    } else {
      linear_attn = register_loadable(
        "linear_attn", qwen35::Qwen35GatedDeltaNet(cfg.base, engine_cfg));
    }
    mlp = register_loadable("mlp", Qwen4MoE(cfg, engine_cfg));
    attn_hyper_connection = register_loadable("attn_hyper_connection",
      GatedResidual(cfg.hc_count, cfg.base.hidden_size, cfg.hc_lowrank,
        cfg.base.rms_norm_eps, /*use_combine=*/true));
    mlp_hyper_connection = register_loadable("mlp_hyper_connection",
      GatedResidual(cfg.hc_count, cfg.base.hidden_size, cfg.hc_lowrank,
        cfg.base.rms_norm_eps, /*use_combine=*/true));
    if (cfg.has_ple(idx)) {
      ple = register_loadable("ple", Qwen4PleLayer(cfg));
    }
  }

  void convert_dense_to_mxfp8(forch::GEBackend &backend) {
    if (self_attn != nullptr) {
      self_attn->convert_to_mxfp8(backend, /*include_bf16=*/true);
    }
    if (linear_attn != nullptr) {
      linear_attn->convert_to_mxfp8(backend, /*include_bf16=*/true);
    }
    // Keep Hyper-Connections in exact BF16: hc_norm weights span [-6.5, +13.0]
    // and residual injection gating is precision-sensitive on long repetitive context.
  }

  /// Returns {new_hidden [T, hc*H], next_prepared_h_norm (if next_norm_w != nullptr)}.
  std::pair<forch::Tensor, std::optional<forch::Tensor>> forward(
    forch::Tensor hidden, std::optional<forch::Tensor> prepared_h_norm,
    const forch::Tensor *next_norm_w_1d,
    const qwen35::Qwen35CacheView &caches,
    std::pair<forch::Tensor, forch::Tensor> position_embeddings,
    const ForwardInputs &in, bool fused_gdn, const PleStepInputs *ple_in,
    std::optional<forch::Tensor> &ple_tracker) const {
    if (ple != nullptr) {
      if (ple_in == nullptr) {
        throw forch::exception("Qwen4DecoderLayer: missing PLE step inputs");
      }
      auto [h_ple, trk] = ple->forward(hidden, *ple_in);
      hidden            = std::move(h_ple);
      ple_tracker       = std::move(trk);
      prepared_h_norm.reset();
    }
    auto [attn_in, attn_inj] =
      attn_hyper_connection->mix(hidden, prepared_h_norm);
    auto attn_out = is_full_attention
      ? self_attn->forward(
          attn_in, std::move(position_embeddings), *caches.kv, in)
      : linear_attn->forward(attn_in, *caches.gdn, *in.gdn, fused_gdn);
    auto [after_attn, mlp_h_norm] = attn_hyper_connection->combine_and_norm(
      attn_out, hidden, *attn_inj,
      &mlp_hyper_connection->hc_norm->weight_plus_one_1d());

    auto [mlp_in, mlp_inj] = mlp_hyper_connection->mix(after_attn, mlp_h_norm);
    auto mlp_out           = mlp->forward(mlp_in);
    return mlp_hyper_connection->combine_and_norm(
      mlp_out, after_attn, *mlp_inj, next_norm_w_1d);
  }
};

struct Qwen4TextModel : public forch::nn::Module {
  forch::nn::Embedding                     *embed_tokens;
  forch::nn::ModuleList<Qwen4DecoderLayer> *layers;
  GatedResidual                            *hyper_connection_mixer;
  qwen35::Qwen35RotaryEmbedding            *rotary_emb;
  int64_t                                   hc_count;

  Qwen4TextModel(const Qwen4Config &cfg, const engine::EngineConfig &engine_cfg)
      : hc_count(cfg.hc_count) {
    embed_tokens = register_loadable("embed_tokens",
      forch::nn::Embedding(
        cfg.base.vocab_size, cfg.base.hidden_size, forch::DType::BF16));
    const int64_t num_layers = engine_cfg.n_model_layers > 0
      ? std::min(engine_cfg.n_model_layers, cfg.base.num_hidden_layers)
      : cfg.base.num_hidden_layers;
    std::vector<std::unique_ptr<Qwen4DecoderLayer>> layer_vec;
    layer_vec.reserve(static_cast<size_t>(num_layers));
    for (int64_t i = 0; i < num_layers; ++i) {
      layer_vec.push_back(
        std::make_unique<Qwen4DecoderLayer>(cfg, engine_cfg, i));
    }
    layers = register_loadable(
      "layers", forch::nn::ModuleList<Qwen4DecoderLayer>(std::move(layer_vec)));
    hyper_connection_mixer = register_loadable("hyper_connection_mixer",
      GatedResidual(cfg.hc_count, cfg.base.hidden_size, cfg.hc_lowrank,
        cfg.base.rms_norm_eps, /*use_combine=*/false));
    rotary_emb = register_loadable(
      "rotary_emb", qwen35::Qwen35RotaryEmbedding(cfg.base));
  }

  void convert_dense_to_mxfp8(forch::GEBackend &backend) {
    for (size_t i = 0; i < layers->size(); ++i) {
      (*layers)[i]->convert_dense_to_mxfp8(backend);
    }
  }

  forch::Tensor forward(const ForwardInputs &in,
    const std::vector<qwen35::Qwen35CacheView> &caches, bool fused_gdn,
    const PleStepInputs *ple_in,
    std::optional<forch::Tensor> &ple_tracker) const {
    if (caches.size() < layers->size()) {
      throw forch::exception("qwen4: missing layer caches");
    }
    auto emb = embed_tokens->forward(in.input_ids); // [T, H]
    forch::TensorList streams;
    streams.reserve(static_cast<size_t>(hc_count));
    for (int64_t c = 0; c < hc_count; ++c) {
      streams.push_back(emb);
    }
    auto hidden = forch::Tensor(
      std::move(streams), std::make_unique<forch::op::Cat>(1)); // [T, hc*H]
    auto pos_emb = rotary_emb->forward(in.position_ids);

    std::optional<forch::Tensor> prepared_h_norm;
    for (size_t i = 0; i < layers->size(); ++i) {
      const forch::Tensor *next_norm_w = nullptr;
      if (i + 1 < layers->size()) {
        const auto *next_layer = (*layers)[i + 1].get();
        if (next_layer->ple == nullptr) {
          next_norm_w =
            &next_layer->attn_hyper_connection->hc_norm->weight_plus_one_1d();
        }
      } else {
        next_norm_w = &hyper_connection_mixer->hc_norm->weight_plus_one_1d();
      }
      auto [next_h, next_hn] = (*layers)[i]->forward(std::move(hidden),
        std::move(prepared_h_norm), next_norm_w, caches[i], pos_emb, in,
        fused_gdn, ple_in, ple_tracker);
      hidden          = std::move(next_h);
      prepared_h_norm = std::move(next_hn);
    }
    return hyper_connection_mixer->mix(hidden, prepared_h_norm).first;
  }
};

struct Qwen4Model : public forch::nn::Module {
  Qwen4TextModel *language_model;

  Qwen4Model(const Qwen4Config &cfg, const engine::EngineConfig &engine_cfg) {
    language_model = register_loadable(
      "language_model", Qwen4TextModel(cfg, engine_cfg));
  }

  forch::Tensor forward(const ForwardInputs &in,
    const std::vector<qwen35::Qwen35CacheView> &caches, bool fused_gdn,
    const PleStepInputs *ple_in,
    std::optional<forch::Tensor> &ple_tracker) const {
    return language_model->forward(in, caches, fused_gdn, ple_in, ple_tracker);
  }
};

struct Qwen4ForCausalLM : public forch::nn::Module {
  Qwen4Model          *model;
  VocabParallelLMHead *lm_head;

  Qwen4ForCausalLM(
    const Qwen4Config &cfg, const engine::EngineConfig &engine_cfg) {
    model   = register_loadable("model", Qwen4Model(cfg, engine_cfg));
    lm_head = register_loadable(cfg.base.tie_word_embeddings
        ? "model.language_model.embed_tokens"
        : "lm_head",
      VocabParallelLMHead(cfg.base.hidden_size, cfg.base.vocab_size,
        engine_cfg.logits_topk, engine_cfg.tp, forch::DType::BF16));
  }

  void load_fp8_experts(forch::huggingface::Pretrained &loader,
    forch::GEBackend &backend) {
    const auto           t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> w_scratch;
    std::vector<float>   s_scratch;
    auto                *layers = model->language_model->layers;
    for (size_t i = 0; i < layers->size(); ++i) {
      const std::string p =
        "model.language_model.layers." + std::to_string(i) + ".mlp.experts";
      (*layers)[i]->mlp->experts->load_and_upload(
        &loader, p, backend, w_scratch, s_scratch);
      if ((i + 1) % 4 == 0) {
        loader.drop_page_cache();
      }
    }
    w_scratch.clear();
    w_scratch.shrink_to_fit();
    s_scratch.clear();
    s_scratch.shrink_to_fit();
    loader.drop_page_cache();
    const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
    spdlog::info(
      "Qwen4ForCausalLM: uploaded {} layers x 256 FP8 experts to HBM in {:.2f}s",
      layers->size(), secs);
  }

  void convert_dense_to_mxfp8(forch::GEBackend &backend) {
    const auto t0 = std::chrono::steady_clock::now();
    model->language_model->convert_dense_to_mxfp8(backend);
    const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
        .count();
    spdlog::info(
      "Qwen4ForCausalLM: converted dense GDN/Attn linears to MXFP8 (HC kept BF16) in {:.2f}s",
      secs);
  }

  forch::op::TopKOutputs forward(const ForwardInputs &in,
    const std::vector<qwen35::Qwen35CacheView> &caches, bool fused_gdn,
    const PleStepInputs *ple_in,
    std::optional<forch::Tensor> &ple_tracker) const {
    auto full_hidden =
      model->forward(in, caches, fused_gdn, ple_in, ple_tracker);
    auto hidden = in.output_rows
      ? forch::op::index_select(0)(full_hidden, *in.output_rows)
      : full_hidden;
    return lm_head->forward(hidden);
  }
};

} // namespace finer::models::qwen4
