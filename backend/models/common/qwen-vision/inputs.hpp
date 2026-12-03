#pragma once
#include "encoder.hpp"
#include <algorithm>

namespace finer::models::qwen_vision {
template <typename Config>
inline std::vector<forch::Tensor> vision_inputs(const Config &config,
  const QwenVisionEncoder *encoder, std::vector<float> pixel,
  const std::vector<int64_t> &pixel_shape, const std::vector<int64_t> &grid_thw,
  int64_t patch_budget) {

  const auto &vc = config.vision_config;
  const auto  patch_dim =
    vc.patch_size * vc.patch_size * vc.in_channels * vc.temporal_patch_size;
  const auto content_h = grid_thw.at(1), content_w = grid_thw.at(2);
  const auto patches = content_h * content_w;
  if (patches > patch_budget
    || pixel_shape != std::vector<int64_t>{patches, patch_dim}
    || pixel.size() != static_cast<size_t>(patches * patch_dim))
    throw std::runtime_error("vision_inputs: invalid patch count or shape");

  // The front end groups patches by spatial merge block. Keep the image
  // contiguous so each merger's valid outputs are a prefix of its tensor.
  pixel.resize(patch_budget * patch_dim, 0.0f);
  std::vector<float> mask(patch_budget, -65536.0f);
  std::fill_n(mask.begin(), patches, 0.0f);
  auto patches_t =
    forch::op::load_from_vector(std::move(pixel), {patch_budget, patch_dim})
      .set_name("image_patches");
  auto mask_t = forch::op::load_from_vector(std::move(mask), {patch_budget})
                  .set_name("attn_mask");
  auto [pos_indices, pos_weights, rope_pos] =
    encoder->build_content_pos_tensors(patch_budget, content_h, content_w);
  pos_indices.set_name("pos_indices");
  pos_weights.set_name("pos_weights");
  rope_pos.set_name("rope_pos");

  return {std::move(patches_t), std::move(mask_t), std::move(pos_indices),
    std::move(pos_weights), std::move(rope_pos)};
}

} // namespace finer::models::qwen_vision
