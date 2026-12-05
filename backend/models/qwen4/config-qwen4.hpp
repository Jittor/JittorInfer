#pragma once

#include "../config.hpp"
#include "../qwen3.5/config-qwen3.5.hpp"

#include <forch/forch.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace finer::models::qwen4 {

/// Qwen4-MoE (Qwen4-35B-A3B / Qwen4-Exp) text configuration.
/// Wraps Qwen35Config for shared GDN / Full-Attention / RoPE modules, and adds
/// Qwen4-specific Hyper-Connection, PLE N-gram Engram, and QSA Indexer fields.
struct Qwen4Config : public ModelConfig {
  qwen35::Qwen35Config base;

  // Hyper-Connections
  int64_t hc_count   = 4;
  int64_t hc_lowrank = 256;

  // PLE (Per-Layer N-gram Embedding)
  std::vector<int64_t> ple_layer_ids; // 1-based layer indices (e.g. [2] -> layer_id 1)
  int64_t              ple_embed_dim        = 2048;
  int64_t              ple_conv_kernel_size = 4;
  int64_t              ngram_size           = 3;
  int64_t              heads_per_ngram      = 8;
  int64_t              ngram_vocab_size_base = 10000000;
  int64_t              split_ngram_parts    = 128;
  int64_t              eos_token_id         = 248044;

  // QSA Indexer
  int64_t indexer_n_heads        = 4;
  int64_t indexer_kv_heads       = 1;
  int64_t indexer_head_dim       = 128;
  int64_t indexer_budget         = 2048;
  int64_t indexer_compress_ratio = 4;

  bool has_ple(int64_t layer_id) const {
    return std::find(ple_layer_ids.begin(), ple_layer_ids.end(), layer_id + 1)
      != ple_layer_ids.end();
  }

  explicit Qwen4Config(const nlohmann::json &raw,
    const nlohmann::json &options = nlohmann::json::object())
      : ModelConfig(normalize_text(raw)),
        base(make_qwen35_json(raw), make_qwen35_options(options)) {
    const nlohmann::json text = normalize_text(raw);
    if (model_type != "qwen4_moe_text" && model_type != "qwen4_moe"
      && model_type != "qwen4_exp_text" && model_type != "qwen4_exp") {
      throw std::runtime_error(
        "Qwen4Config: unexpected model_type '" + model_type + "'");
    }
    hc_count   = text.value("hc_count", int64_t{4});
    hc_lowrank = text.value("hc_lowrank", int64_t{256});
    if (hc_count <= 1 || hc_lowrank <= 0) {
      throw std::invalid_argument("Qwen4Config: invalid hyper-connection config");
    }
    ple_layer_ids = text.value("ple_layer_ids", std::vector<int64_t>{});
    ple_embed_dim = text.value("ple_embed_dim", base.hidden_size);
    ple_conv_kernel_size  = text.value("ple_conv_kernel_size", int64_t{4});
    ngram_size            = text.value("ngram_size", int64_t{3});
    heads_per_ngram       = text.value("heads_per_ngram", int64_t{8});
    ngram_vocab_size_base = text.value("ngram_vocab_size_base", int64_t{10000000});
    split_ngram_parts     = text.value("split_ngram_parts", int64_t{128});
    eos_token_id          = text.value("eos_token_id", int64_t{248044});

    indexer_n_heads        = text.value("indexer_n_heads", int64_t{4});
    indexer_kv_heads       = text.value("indexer_kv_heads", int64_t{1});
    indexer_head_dim       = text.value("indexer_head_dim", int64_t{128});
    indexer_budget         = text.value("indexer_budget", int64_t{2048});
    indexer_compress_ratio = text.value("indexer_compress_ratio", int64_t{4});
  }

private:
  static nlohmann::json normalize_text(const nlohmann::json &raw) {
    return raw.contains("text_config") ? raw.at("text_config") : raw;
  }

  static nlohmann::json make_qwen35_json(const nlohmann::json &raw) {
    nlohmann::json text = normalize_text(raw);
    text["model_type"]  = "qwen3_5_moe_text";
    // Qwen4 full-attention always applies output sigmoid gate (q_proj = 2 * Hq * D).
    text["attn_output_gate"] = true;
    if (!text.contains("tie_word_embeddings")
      && raw.contains("tie_word_embeddings")) {
      text["tie_word_embeddings"] = raw.at("tie_word_embeddings");
    }
    return text;
  }

  static nlohmann::json make_qwen35_options(const nlohmann::json &options) {
    nlohmann::json out = options;
    if (!out.contains("gdn_param_dtype")) {
      // Qwen4-35B-A3B stores GDN A_log / dt_bias / norm.weight in BF16.
      out["gdn_param_dtype"] = "bf16";
    }
    return out;
  }
};

} // namespace finer::models::qwen4
