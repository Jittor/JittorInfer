#pragma once
#include "encoder.hpp"

namespace finer::models::qwen_vision {
inline std::pair<std::vector<forch::Tensor>, std::vector<forch::Tensor>>
build_vision_graph(const VisionConfig &vc, int64_t canvas_size,
  const QwenVisionPatchEmbed *patch_embed,
  const QwenVisionEncoder    *vision_encoder) {
  const int64_t grid_side = canvas_size / vc.patch_size;
  const int64_t patch_dim =
    vc.patch_size * vc.patch_size * vc.in_channels * vc.temporal_patch_size;
  const int64_t n_patches = grid_side * grid_side;

  std::vector<forch::Tensor> inputs;
  inputs.push_back(
    forch::op::create_input({n_patches, patch_dim}, forch::DType::FP32)
      .set_name("image_patches"));
  inputs.push_back(forch::op::create_input({n_patches}, forch::DType::FP32)
      .set_name("attn_mask"));
  inputs.push_back(forch::op::create_input({4, n_patches}, forch::DType::INT64)
      .set_name("pos_indices"));
  inputs.push_back(forch::op::create_input({4, n_patches}, forch::DType::FP32)
      .set_name("pos_weights"));
  inputs.push_back(forch::op::create_input({2, n_patches}, forch::DType::INT64)
      .set_name("rope_pos"));
  auto patch_embeds = patch_embed->forward(inputs[0]);
  auto vis_out      = vision_encoder->forward(
    patch_embeds, inputs[1], inputs[2], inputs[3], inputs[4]);

  std::vector<forch::Tensor> vis_outputs;
  auto                       pooler =
    vis_out.pooler_output | forch::op::reshape(vis_out.pooler_output.shape());
  pooler.set_name("pooler");
  vis_outputs.push_back(pooler);
  for (size_t i = 0; i < vis_out.deepstack_features.size(); ++i) {
    auto ds = vis_out.deepstack_features[i]
      | forch::op::reshape(vis_out.deepstack_features[i].shape());
    ds.set_name("deepstack_" + std::to_string(i));
    vis_outputs.push_back(ds);
  }
  return {std::move(vis_outputs), inputs};
}

struct QwenVisionTower : public forch::nn::Module {
  struct Config {
    VisionConfig vision_config;
    int64_t      hidden_size, image_token_id;
  } config;
  QwenVisionPatchEmbed *patch_embed;
  QwenVisionEncoder    *vision_encoder;

  QwenVisionTower(const nlohmann::json &raw)
      : config{VisionConfig(raw.at("vision_config")),
          raw.at("text_config").at("hidden_size").get<int64_t>(),
          raw.at("image_token_id").get<int64_t>()} {
    const auto &vc = config.vision_config;
    if (vc.out_hidden_size != config.hidden_size)
      throw std::invalid_argument("qwen vision: invalid output width");
    patch_embed    = register_loadable("patch_embed", QwenVisionPatchEmbed(vc));
    vision_encoder = register_loadable("", QwenVisionEncoder(vc));
  }
  std::pair<std::vector<forch::Tensor>, std::vector<forch::Tensor>>
  vision_graph_with_placeholders(int64_t canvas_size) const {
    return build_vision_graph(
      config.vision_config, canvas_size, patch_embed, vision_encoder);
  }
};
} // namespace finer::models::qwen_vision
