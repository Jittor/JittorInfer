#pragma once

/// @file config-dflash2.hpp
/// @brief DFlash2 block drafter config (HF `DFlash2DraftModel`, Qwen3
/// backbone plus `dflash_config`). Only the fields the reference
/// implementation reads are accepted; options it would apply but this
/// implementation does not (logit scaling, soft-capping) are rejected.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace finer::models::dflash2 {

struct DFlash2Config {
  int64_t hidden_size         = 0;
  int64_t intermediate_size   = 0;
  int64_t num_hidden_layers   = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim            = 0;
  int64_t vocab_size          = 0;
  float   rms_norm_eps        = 1e-6F;
  float   rope_theta          = 1e6F;
  bool    attention_bias      = false;
  // Noise queries see the whole block unless the drafter is causal; keys
  // farther than sliding_window positions are hidden (0 = unbounded).
  bool    is_causal      = false;
  int64_t sliding_window = 0;

  // dflash_config
  int64_t              block_size    = 16;
  int64_t              mask_token_id = -1;
  std::vector<int64_t> target_layer_ids;
  int64_t              conv_kernel_size = 0;
  int64_t              conv_group_size  = 0;
  int64_t              selector_rank    = 0;
  int64_t              selector_top_k   = 0;

  explicit DFlash2Config(const nlohmann::json &j) {
    hidden_size         = j.at("hidden_size").get<int64_t>();
    intermediate_size   = j.at("intermediate_size").get<int64_t>();
    num_hidden_layers   = j.at("num_hidden_layers").get<int64_t>();
    num_attention_heads = j.at("num_attention_heads").get<int64_t>();
    num_key_value_heads = j.at("num_key_value_heads").get<int64_t>();
    head_dim            = j.value(
      "head_dim", hidden_size / std::max<int64_t>(1, num_attention_heads));
    vocab_size     = j.at("vocab_size").get<int64_t>();
    rms_norm_eps   = j.value("rms_norm_eps", rms_norm_eps);
    attention_bias = j.value("attention_bias", false);
    if (j.contains("rope_parameters"))
      rope_theta = j["rope_parameters"].value("rope_theta", rope_theta);
    else
      rope_theta = j.value("rope_theta", rope_theta);

    const auto &d    = j.at("dflash_config");
    block_size       = d.value("block_size", block_size);
    mask_token_id    = d.at("mask_token_id").get<int64_t>();
    target_layer_ids = d.at("target_layer_ids").get<std::vector<int64_t>>();
    conv_kernel_size = d.at("conv_kernel_size").get<int64_t>();
    conv_group_size  = d.at("conv_group_size").get<int64_t>();
    selector_rank    = d.at("selector_rank").get<int64_t>();
    selector_top_k   = d.at("selector_top_k").get<int64_t>();

    // Every layer shares one attention visibility (one draft graph mask).
    const auto types = j.value("layer_types",
      std::vector<std::string>(num_hidden_layers, "full_attention"));
    if (static_cast<int64_t>(types.size()) != num_hidden_layers)
      throw std::invalid_argument("dflash2: layer_types length mismatch");
    for (const auto &type : types)
      if (type != types.front())
        throw std::invalid_argument("dflash2: mixed layer_types unsupported");
    const bool sliding = types.front() == "sliding_attention";
    sliding_window     = sliding ? j.at("sliding_window").get<int64_t>() : 0;
    // Reference: causal iff sliding when is_causal is absent.
    is_causal = j.contains("is_causal") && !j["is_causal"].is_null()
      ? j["is_causal"].get<bool>()
      : sliding;

    auto reject = [&](const char *key, double neutral) {
      const auto *source = d.contains(key) ? &d : &j;
      if (source->contains(key) && !(*source)[key].is_null()
        && (*source)[key].get<double>() != neutral)
        throw std::invalid_argument(std::string("dflash2: unsupported ") + key);
    };
    reject("input_embedding_scale", 1.0);
    reject("output_multiplier", 1.0);
    reject("final_logit_softcapping", 0.0);

    if (hidden_size <= 0 || num_hidden_layers <= 0 || head_dim <= 0
      || target_layer_ids.empty() || conv_kernel_size < 1
      || conv_group_size <= 0 || hidden_size % conv_group_size
      || selector_rank <= 0 || selector_top_k <= 0 || mask_token_id < 0
      || mask_token_id >= vocab_size)
      throw std::invalid_argument("dflash2: invalid config");
  }

  int64_t conv_groups() const {
    return hidden_size / conv_group_size;
  }
};

} // namespace finer::models::dflash2
