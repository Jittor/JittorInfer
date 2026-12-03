#pragma once
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace finer::models::qwen_vision {
// Default canvas-equivalent pixel side. Its square determines the static
// patch budget, independent of the input aspect ratio.
constexpr int64_t kVisionCanvas = 1024;
// M-RoPE position dimensionality (temporal / height / width).
constexpr int64_t kMRopeDims = 3;
struct VisionConfig {
  int64_t              depth;                    // 27
  int64_t              hidden_size;              // 1152
  int64_t              intermediate_size;        // 4304
  int64_t              num_heads;                // 16
  int64_t              num_position_embeddings;  // 2304
  int64_t              in_channels;              // 3
  int64_t              patch_size;               // 16
  int64_t              spatial_merge_size;       // 2
  int64_t              temporal_patch_size;      // 2
  int64_t              out_hidden_size;          // 4096
  std::string          hidden_act;               // "gelu_pytorch_tanh"
  std::string          model_type;               // "qwen3_vl"
  std::vector<int64_t> deepstack_visual_indexes; // [8, 16, 24]
  float                initializer_range;        // 0.02

  VisionConfig(const nlohmann::json &j) {
    depth                   = j["depth"].get<int64_t>();
    hidden_size             = j["hidden_size"].get<int64_t>();
    intermediate_size       = j["intermediate_size"].get<int64_t>();
    num_heads               = j["num_heads"].get<int64_t>();
    num_position_embeddings = j["num_position_embeddings"].get<int64_t>();
    in_channels             = j["in_channels"].get<int64_t>();
    patch_size              = j["patch_size"].get<int64_t>();
    spatial_merge_size      = j["spatial_merge_size"].get<int64_t>();
    temporal_patch_size     = j["temporal_patch_size"].get<int64_t>();
    out_hidden_size         = j["out_hidden_size"].get<int64_t>();
    hidden_act              = j["hidden_act"].get<std::string>();
    model_type              = j.value("model_type", std::string("qwen3_vl"));
    deepstack_visual_indexes =
      j.value("deepstack_visual_indexes", std::vector<int64_t>{});
    initializer_range = j.value("initializer_range", 0.02f);
    if (depth <= 0 || hidden_size <= 0 || intermediate_size <= 0
      || num_heads <= 0 || hidden_size % num_heads
      || (hidden_size / num_heads) % 4 || patch_size <= 0
      || spatial_merge_size <= 0 || temporal_patch_size <= 0 || in_channels <= 0
      || out_hidden_size <= 0 || num_position_embeddings <= 0
      || hidden_act != "gelu_pytorch_tanh")
      throw std::runtime_error(
        "qwen vision: invalid or unsupported vision configuration");
    auto side = static_cast<int64_t>(std::sqrt(num_position_embeddings));
    if (side * side != num_position_embeddings)
      throw std::runtime_error(
        "qwen vision: position embedding grid must be square");
    int64_t previous = -1;
    for (auto index : deepstack_visual_indexes) {
      if (index <= previous || index >= depth)
        throw std::runtime_error(
          "qwen vision: invalid deepstack layer indices");
      previous = index;
    }
  }
};

} // namespace finer::models::qwen_vision
