#pragma once

#include "../../engine/config.hpp"
#include "../common/qwen-vision/config.hpp"
#include "../config.hpp"
#include <cmath>
#include <fstream>
#include <vector>

namespace finer::models::qwen3vl {

struct Qwen3VLConfig : public finer::models::ModelConfig {
  // Vision config
  qwen_vision::VisionConfig vision_config;

  // Text config fields (from text_config, same as Qwen3Config)
  bool        attention_bias;
  int64_t     head_dim;
  std::string hidden_act;
  int64_t     hidden_size;
  int64_t     intermediate_size;
  int64_t     max_position_embeddings;
  int64_t     num_attention_heads;
  int64_t     num_hidden_layers;
  int64_t     num_key_value_heads;
  float       rms_norm_eps;
  float       rope_theta;

  // Multimodal specific
  int64_t image_token_id;        // 151655
  int64_t video_token_id;        // 151656
  int64_t vision_start_token_id; // 151652
  int64_t vision_end_token_id;   // 151653
  bool    tie_word_embeddings;   // false

  Qwen3VLConfig(const nlohmann::json &j)
      : ModelConfig(j["text_config"]), vision_config(j["vision_config"]) {
    // Check top-level model type
    model_type = j["model_type"].get<std::string>();
    if (model_type != "qwen3_vl") {
      throw std::runtime_error(
        "Invalid model type: expected 'qwen3_vl', got '" + model_type + "'");
    }

    // Parse text config fields (same as Qwen3Config)
    const auto &text_cfg = j["text_config"];
    attention_bias       = text_cfg["attention_bias"].get<bool>();
    head_dim             = text_cfg["head_dim"].get<int64_t>();
    hidden_act           = text_cfg["hidden_act"].get<std::string>();
    hidden_size          = text_cfg["hidden_size"].get<int64_t>();
    intermediate_size    = text_cfg["intermediate_size"].get<int64_t>();
    max_position_embeddings =
      text_cfg["max_position_embeddings"].get<int64_t>();
    num_attention_heads = text_cfg["num_attention_heads"].get<int64_t>();
    num_hidden_layers   = text_cfg["num_hidden_layers"].get<int64_t>();
    num_key_value_heads = text_cfg["num_key_value_heads"].get<int64_t>();
    rms_norm_eps        = text_cfg["rms_norm_eps"].get<float>();
    rope_theta          = text_cfg["rope_theta"].get<float>();

    // Parse multimodal specific fields
    image_token_id        = j["image_token_id"].get<int64_t>();
    video_token_id        = j["video_token_id"].get<int64_t>();
    vision_start_token_id = j["vision_start_token_id"].get<int64_t>();
    vision_end_token_id   = j["vision_end_token_id"].get<int64_t>();
    tie_word_embeddings   = j.value(
      "tie_word_embeddings", text_cfg.value("tie_word_embeddings", false));
    const auto rope = text_cfg.value("rope_scaling", nlohmann::json::object());
    if (rope.is_object() && rope.contains("mrope_section")
      && rope.at("mrope_section").get<std::vector<int64_t>>()
        != std::vector<int64_t>{24, 20, 20})
      throw std::runtime_error("qwen3-vl: unsupported mrope_section");
  }

  static Qwen3VLConfig from_huggingface(
    const std::filesystem::path &model_path) {
    return {nlohmann::json::parse(std::ifstream(model_path / "config.json"))};
  }
};

} // namespace finer::models::qwen3vl
