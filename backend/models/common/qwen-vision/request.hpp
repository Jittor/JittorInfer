#pragma once
#include "../../../cache/prefix-hash.hpp"
#include "../../../engine/model-runner.hpp"
#include "../../../utils/mm-feature.hpp"
#include "config.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>

namespace finer::models::qwen_vision {
struct RequestState {
  int64_t                         length = 0, delta = 0;
  std::vector<int64_t>            positions;
  std::vector<std::vector<float>> encoded;
};

// Only called after validating the image against the model and its
// placeholders.
inline cache::MultimodalContentHash image_prefix_range(
  const mm::MmFeatureSpec &f) {
  constexpr std::string_view domain = "finer-image-content-sha256-v2";
  std::vector<uint8_t>       bytes(domain.begin(), domain.end());
  auto                       word = [&](uint64_t value) {
    for (int i = 0; i < 8; ++i)
      bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
  };
  auto sequence = [&](const auto &values) {
    word(values.size());
    for (auto value : values)
      word(static_cast<uint64_t>(value));
  };

  word(f.modality);
  word(f.mm_length);
  sequence(f.image_grid_thw);
  uint32_t time_bits;
  std::memcpy(&time_bits, &f.second_per_grid_ts, sizeof(time_bits));
  word(time_bits);
  sequence(f.pixel_shape);
  word(static_cast<uint64_t>(f.pixel_dtype));
  // An omitted mask means every visual position consumes an embedding.
  word(f.mm_length);
  for (int64_t i = 0; i < f.mm_length; ++i)
    word(f.is_embed.empty() ? 1 : f.is_embed[i]);
  // Frontend identifiers are not content proofs. Hash the actual tensor;
  // different identifiers for identical content may still share a prefix.
  word(f.pixel_bytes.size());
  const auto pixels = finer::utils::sha256(f.pixel_bytes);
  bytes.insert(bytes.end(), pixels.begin(), pixels.end());
  const auto       digest = finer::utils::sha256(bytes);
  cache::BlockHash result{};
  for (size_t i = 0; i < digest.size(); ++i)
    result[i / 8] |= uint64_t(digest[i]) << ((i % 8) * 8);
  return {f.mm_offset, f.mm_length, result};
}

// Positions are request-relative and survive chunking; replay rebuilds them
// from the same feature intervals and the extended token history.
template <typename Config>
inline RequestState prepare_request(const Config &config, int64_t canvas_size,
  const std::vector<int64_t>                &ids,
  const std::vector<mm::MmFeatureSpec>      &features,
  std::vector<cache::MultimodalContentHash> *prefix_ranges = nullptr) {
  RequestState state;
  state.length = ids.size();
  state.positions.resize(3 * ids.size());
  state.encoded.resize(features.size());
  std::vector<size_t> order(features.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return features[a].mm_offset < features[b].mm_offset;
  });
  int64_t cursor = 0, pos = 0;
  auto    text = [&](int64_t end) {
    while (cursor < end) {
      for (int d = 0; d < 3; ++d)
        state.positions[d * ids.size() + cursor] = pos;
      ++cursor;
      ++pos;
    }
  };
  for (auto index : order) {
    const auto &f            = features[index];
    const auto &g            = f.image_grid_thw;
    const auto &vc           = config.vision_config;
    const auto  merge        = vc.spatial_merge_size;
    const auto  canvas_side  = canvas_size / vc.patch_size;
    const auto  patch_budget = canvas_side * canvas_side;
    if (f.modality == 0 && g.size() == 3 && g[0] == 1 && g[1] > 0 && g[2] > 0
      && g[1] > patch_budget / g[2])
      throw engine::RequestRejected("qwen vision: preprocessed image grid "
        + std::to_string(g[1]) + "x" + std::to_string(g[2])
        + " patches (height x width) exceeds vision_canvas="
        + std::to_string(canvas_size) + " patch budget "
        + std::to_string(patch_budget));
    if (f.modality != 0 || g.size() != 3 || g[0] != 1 || g[1] <= 0 || g[2] <= 0
      || g[1] % merge || g[2] % merge || f.mm_offset < cursor
      || f.mm_length != (g[1] / merge) * (g[2] / merge)
      || f.mm_offset > state.length - f.mm_length
      || (!f.is_embed.empty()
        && (f.is_embed.size() != static_cast<size_t>(f.mm_length)
          || std::any_of(f.is_embed.begin(), f.is_embed.end(),
            [](uint8_t value) { return value != 1; }))))
      throw engine::RequestRejected(
        "qwen vision: invalid image interval/grid; only "
        "single-frame images supported");
    const auto patch_dim =
      vc.patch_size * vc.patch_size * vc.in_channels * vc.temporal_patch_size;
    if (f.pixel_shape != std::vector<int64_t>{g[1] * g[2], patch_dim}
      || (f.pixel_dtype != forch::DType::FP32
        && f.pixel_dtype != forch::DType::BF16)
      || f.pixel_bytes.size()
        != static_cast<size_t>(g[1] * g[2] * patch_dim
          * (f.pixel_dtype == forch::DType::FP32 ? 4 : 2)))
      throw engine::RequestRejected(
        "qwen vision: expected patchified FP32/BF16 image payload");
    text(f.mm_offset);
    for (int64_t h = 0; h < g[1] / merge; ++h)
      for (int64_t w = 0; w < g[2] / merge; ++w, ++cursor) {
        if (ids[cursor] != config.image_token_id)
          throw engine::RequestRejected(
            "qwen vision: image placeholder mismatch");
        state.positions[cursor]                  = pos;
        state.positions[ids.size() + cursor]     = pos + h;
        state.positions[2 * ids.size() + cursor] = pos + w;
      }
    if (prefix_ranges)
      prefix_ranges->push_back(image_prefix_range(f));
    pos += std::max(g[1] / merge, g[2] / merge);
  }
  text(ids.size());
  state.delta = pos - state.length;
  return state;
}
} // namespace finer::models::qwen_vision
