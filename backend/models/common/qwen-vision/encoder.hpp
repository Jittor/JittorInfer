#pragma once

#include "../../../engine/config.hpp"
#include "../norm.hpp"
#include "../rope.hpp"
#include "../runner.hpp"
#include "config.hpp"

#include <cstdint>
#include <forch/forch.hpp>
#include <forch/huggingface/pretrained.hpp>
#include <forch/nn/embedding.hpp>
#include <forch/nn/linear.hpp>
#include <forch/nn/module.hpp>
#include <forch/nn/parameter.hpp>
#include <forch/ops/batched_mat_mul.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/equal.hpp>
#include <forch/ops/gelu.hpp>
#include <forch/ops/layer_norm.hpp>
#include <forch/ops/select.hpp>

#include <forch/ops/mat_mul.hpp>
#include <forch/ops/permute.hpp>
#include <forch/ops/repeat.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/rotary_position_embedding.hpp>
#include <forch/ops/slice.hpp>
#include <forch/ops/softmax.hpp>

#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

namespace finer::models::qwen_vision {

// ============================================================================
// LayerNorm Module
// ============================================================================

struct LayerNorm : public forch::nn::Module {
  forch::nn::Parameter *weight;
  forch::nn::Parameter *bias;
  int64_t               normalized_shape;
  float                 eps;
  forch::DType          dtype;

  LayerNorm(int64_t normalized_shape, float eps = 1e-5,
    forch::DType dtype = forch::DType::BF16)
      : normalized_shape(normalized_shape), eps(eps), dtype(dtype) {
    weight = register_loadable(
      "weight", forch::nn::Parameter({normalized_shape}, dtype));
    bias = register_loadable(
      "bias", forch::nn::Parameter({normalized_shape}, dtype));
  }

  forch::Tensor forward(const forch::Tensor &hidden_states) const {
    return forch::op::layer_norm(normalized_shape, eps)(
      hidden_states, weight->get(), bias->get());
  }
};

// ============================================================================
// Vision Encoder Components
// ============================================================================

/**
 * Patch Embedding with NPU projection
 *
 * - CPU: Extract patches from image in CTHW order (matching HuggingFace Conv3d)
 * - NPU: Apply learned projection (matmul + bias) in BF16
 *
 * Weights are stored pre-transposed as [patch_dim, hidden_size] so that
 * forward() does: patches @ weight + bias without needing a permute op.
 */
struct QwenVisionPatchEmbed : public forch::nn::Module {
  const VisionConfig &config;

  // Conv3d weights (HF layout [out=hidden, in_c, temporal, patch, patch]),
  // loaded via Pretrained::load under "model.visual.patch_embed.proj.*".
  // forward() flattens + transposes to [patch_dim, hidden] for the matmul.
  forch::nn::Parameter *proj_weight;
  forch::nn::Parameter *proj_bias;

  QwenVisionPatchEmbed(const VisionConfig &config) : config(config) {
    proj_weight = register_loadable("proj.weight",
      forch::nn::Parameter(
        {config.hidden_size, config.in_channels, config.temporal_patch_size,
          config.patch_size, config.patch_size},
        forch::DType::BF16));
    proj_bias   = register_loadable("proj.bias",
        forch::nn::Parameter({config.hidden_size}, forch::DType::BF16));
  }

  /**
   * Forward: NPU projection of already-extracted patches.
   * Input: patches [num_patches, patch_dim] as graph tensor.
   * Output: patch embeddings [num_patches, hidden_size] BF16.
   */
  forch::Tensor forward(const forch::Tensor &patches) const {
    // Conv3d: weight [hidden, in_c, T, H, W] → flatten [hidden, patch_dim]
    // → transpose [patch_dim, hidden]; patches @ W^T + bias.
    const int64_t patch_dim = config.patch_size * config.patch_size
      * config.in_channels * config.temporal_patch_size;
    auto patches_bf16 = patches.dtype() == forch::DType::BF16
      ? patches
      : patches | forch::op::cast(forch::DType::BF16);
    auto w2d =
      proj_weight->get() | forch::op::reshape({config.hidden_size, patch_dim});
    auto w_t = w2d | forch::op::permute({1, 0}); // [patch_dim, hidden]
    auto out = forch::op::mat_mul()(patches_bf16, w_t);
    return forch::op::add(out, proj_bias->get());
  }
};

/**
 * 3D Rotary Position Embedding for Vision
 * Encodes position information across temporal, height, and width dimensions
 */
struct QwenVision3DRoPE : public forch::nn::Module {
  int64_t       head_dim;
  float         theta;
  forch::Tensor inv_freq;

  static forch::Tensor compute_rope_parameters(const VisionConfig &config) {
    const int64_t head_dim = config.hidden_size / config.num_heads;
    const int64_t rope_dim = head_dim / 2; // RoPE dim = head_dim / 2 = 36
    const int64_t inv_freq_len =
      rope_dim / 2; // inv_freq length = rope_dim / 2 = 18
    const float theta = 10000.0f;

    std::vector<float> inv_freq_vec(inv_freq_len);
    for (int64_t i = 0; i < inv_freq_len; ++i) {
      // Equivalent to: 1.0 / (theta ** (arange(0, rope_dim, 2) / rope_dim))
      float exp_val = static_cast<float>(i * 2) / static_cast<float>(rope_dim);
      inv_freq_vec[i] = 1.0f / std::pow(theta, exp_val);
    }

    // Shape as [1, inv_freq_len] for mat_mul
    return forch::op::load_from_vector(
      std::move(inv_freq_vec), {1, inv_freq_len});
  }

  QwenVision3DRoPE(const VisionConfig &config)
      : head_dim(config.hidden_size / config.num_heads), theta(10000.0f),
        inv_freq(compute_rope_parameters(config)) {}

  /**
   * Compute 2D position embeddings from pre-computed position rows
   * (canvas-aligned, block-major; content-grid coords).
   * Dimensions are derived from head_dim (no hard-coded 18/36/72).
   *
   * @param pos_h [seq_len] INT64 height positions (per patch)
   * @param pos_w [seq_len] INT64 width positions (per patch)
   * @return (cos, sin) each [seq_len, head_dim] in BF16
   */
  std::pair<forch::Tensor, forch::Tensor> forward(
    const forch::Tensor &pos_h, const forch::Tensor &pos_w) const {

    const int64_t seq_len  = pos_h.shape()[0];
    const int64_t rope_dim = head_dim / 2;
    const int64_t inv_len  = rope_dim / 2;

    // position: [seq_len] -> [seq_len, 1]
    auto pos_h_f =
      pos_h | forch::op::cast(forch::DType::FP32) | forch::op::reshape({-1, 1});
    auto pos_w_f =
      pos_w | forch::op::cast(forch::DType::FP32) | forch::op::reshape({-1, 1});

    // inv_freq: [1, inv_len]
    // mat_mul: [seq_len, 1] @ [1, inv_len] -> [seq_len, inv_len]
    auto emb_h = forch::op::mat_mul()(pos_h_f, inv_freq);
    auto emb_w = forch::op::mat_mul()(pos_w_f, inv_freq);

    // Stack and reshape: [seq_len, rope_dim] as [h_block(inv_len),
    // w_block(inv_len)] matching HF:
    // (position_ids.unsqueeze(-1) * inv_freq).flatten(1) where position_ids
    // columns are (h, w) → flatten gives the h frequencies first, then the w
    // frequencies (block layout, NOT interleaved — rotate_half-based RoPE
    // pairs dim i with dim i+rope_dim, so the block layout is required).
    auto emb_hw =
      forch::op::cat(1)(emb_h | forch::op::reshape({-1, 1, inv_len}),
        emb_w | forch::op::reshape({-1, 1, inv_len}))
      | forch::op::reshape({-1, rope_dim});

    // repeat to head_dim: [seq_len, rope_dim] -> [seq_len, head_dim]
    auto emb = emb_hw | forch::op::repeat({1, 2});

    // Apply cos/sin then cast to BF16
    return {emb | forch::op::cos | forch::op::cast(forch::DType::BF16),
      emb | forch::op::sin | forch::op::cast(forch::DType::BF16)};
  }
};

/**
 * Vision Multi-Head Self-Attention
 * Weight naming: attn.qkv (combined), attn.proj (output)
 */
struct QwenVisionAttention : public forch::nn::Module {
  int64_t            hidden_size;
  int64_t            num_heads;
  int64_t            head_dim;
  float              scaling; // 1 / sqrt(head_dim)
  forch::nn::Linear *qkv;
  forch::nn::Linear *proj;

  QwenVisionAttention(const VisionConfig &config)
      : hidden_size(config.hidden_size), num_heads(config.num_heads),
        head_dim(config.hidden_size / config.num_heads),
        scaling(1.0F / std::sqrt(static_cast<float>(head_dim))) {
    qkv  = register_loadable("qkv",
       forch::nn::Linear(
        hidden_size, 3 * hidden_size, true, forch::DType::BF16));
    proj = register_loadable("proj",
      forch::nn::Linear(hidden_size, hidden_size, true, forch::DType::BF16));
  }

  // QKV → RoPE → attention → proj.  cos/sin are the shared per-seq RoPE
  // ([seq_len, 1, head_dim] FP32); attn_mask is the 1D padding mask.
  forch::Tensor forward(const forch::Tensor &hidden_states,
    const forch::Tensor &attn_mask, const forch::Tensor &cos,
    const forch::Tensor &sin) const {
    const int64_t seq_len = hidden_states.shape()[0];

    auto qkv_out = qkv->forward(hidden_states);
    auto q       = qkv_out
      | forch::op::slice({forch::op::Slice::IntervalAll{},
        forch::op::Slice::Interval{0, hidden_size}});
    auto k = qkv_out
      | forch::op::slice({forch::op::Slice::IntervalAll{},
        forch::op::Slice::Interval{hidden_size, 2 * hidden_size}});
    auto v = qkv_out
      | forch::op::slice({forch::op::Slice::IntervalAll{},
        forch::op::Slice::Interval{2 * hidden_size, 3 * hidden_size}});
    q = q | forch::op::reshape({seq_len, num_heads, head_dim});
    k = k | forch::op::reshape({seq_len, num_heads, head_dim});
    v = v | forch::op::reshape({seq_len, num_heads, head_dim});

    auto q_rope =
      models::apply_rope_half(q | forch::op::cast(forch::DType::FP32), cos, sin)
      | forch::op::cast(forch::DType::BF16);
    auto k_rope =
      models::apply_rope_half(k | forch::op::cast(forch::DType::FP32), cos, sin)
      | forch::op::cast(forch::DType::BF16);

    q                 = q_rope | forch::op::permute({1, 0, 2});
    k                 = k_rope | forch::op::permute({1, 0, 2});
    v                 = v | forch::op::permute({1, 0, 2});
    auto k_t          = k | forch::op::permute({0, 2, 1});
    auto attn_weights = forch::op::batched_mat_mul()(q, k_t);
    auto scale        = forch::op::load_from_vector<float>({scaling})
      | forch::op::cast(forch::DType::BF16);
    attn_weights = forch::op::mul(scale, attn_weights);

    auto mask_4d = attn_mask | forch::op::reshape({1, 1, seq_len})
      | forch::op::cast(forch::DType::BF16);
    attn_weights = forch::op::add(attn_weights, mask_4d);
    attn_weights = attn_weights | forch::op::cast(forch::DType::FP32)
      | forch::op::softmax(attn_weights.dim() - 1)
      | forch::op::cast(forch::DType::BF16);

    auto attn_output = forch::op::batched_mat_mul()(attn_weights, v);
    attn_output      = attn_output | forch::op::permute({1, 0, 2})
      | forch::op::reshape({seq_len, hidden_size});

    return proj->forward(attn_output);
  }
};

/**
 * Vision MLP with GELU
 * Weight naming: mlp.linear_fc1, mlp.linear_fc2
 */
struct QwenVisionMLP : public forch::nn::Module {
  forch::nn::Linear *linear_fc1;
  forch::nn::Linear *linear_fc2;

  QwenVisionMLP(const VisionConfig &config) {
    linear_fc1 = register_loadable("linear_fc1",
      forch::nn::Linear(config.hidden_size, config.intermediate_size, true,
        forch::DType::BF16));
    linear_fc2 = register_loadable("linear_fc2",
      forch::nn::Linear(config.intermediate_size, config.hidden_size, true,
        forch::DType::BF16));
  }

  // Input: [seq_len, hidden_size]; Output: [seq_len, hidden_size]
  forch::Tensor forward(const forch::Tensor &x) const {
    return x | *linear_fc1 | forch::op::gelu(forch::op::Gelu::Approximate::Tanh)
      | *linear_fc2;
  }
};

/**
 * Vision Transformer Block
 * LayerNorm -> Attention -> Residual -> LayerNorm -> MLP -> Residual
 */
struct QwenVisionBlock : public forch::nn::Module {
  LayerNorm           *norm1;
  QwenVisionAttention *attn;
  LayerNorm           *norm2;
  QwenVisionMLP       *mlp;

  QwenVisionBlock(const VisionConfig &config) {
    norm1 = register_loadable(
      "norm1", LayerNorm(config.hidden_size, 1e-6, forch::DType::BF16));
    attn  = register_loadable("attn", QwenVisionAttention(config));
    norm2 = register_loadable(
      "norm2", LayerNorm(config.hidden_size, 1e-6, forch::DType::BF16));
    mlp = register_loadable("mlp", QwenVisionMLP(config));
  }

  // norm1 → attn → residual → norm2 → mlp → residual.
  forch::Tensor forward(const forch::Tensor &hidden_states,
    const forch::Tensor &attn_mask, const forch::Tensor &cos,
    const forch::Tensor &sin) const {
    auto after_norm1     = norm1->forward(hidden_states);
    auto attn_out        = attn->forward(after_norm1, attn_mask, cos, sin);
    auto after_residual1 = forch::op::add(hidden_states, attn_out);
    auto after_norm2     = norm2->forward(after_residual1);
    auto mlp_out         = mlp->forward(after_norm2);
    return forch::op::add(after_residual1, mlp_out);
  }
};

/**
 * DeepStack Spatial Merger
 * Merges 2x2 spatial regions with norm + fc1 + fc2
 * Weight naming: deepstack_merger_list.{i}.norm/linear_fc1/linear_fc2
 */
struct QwenDeepStackMerger : public forch::nn::Module {
  int64_t            spatial_merge_size;
  LayerNorm         *norm;
  forch::nn::Linear *linear_fc1;
  forch::nn::Linear *linear_fc2;

  QwenDeepStackMerger(const VisionConfig &config)
      : spatial_merge_size(config.spatial_merge_size) {
    const int64_t merged_dim =
      config.hidden_size * spatial_merge_size * spatial_merge_size;
    norm = register_loadable(
      "norm", LayerNorm(merged_dim, 1e-6, forch::DType::BF16));
    linear_fc1 = register_loadable("linear_fc1",
      forch::nn::Linear(merged_dim, merged_dim, true, forch::DType::BF16));
    linear_fc2 = register_loadable("linear_fc2",
      forch::nn::Linear(
        merged_dim, config.out_hidden_size, true, forch::DType::BF16));
  }

  forch::Tensor forward(const forch::Tensor &hidden_states) const {
    const int64_t merge_area = spatial_merge_size * spatial_merge_size;
    // Each merge block is contiguous in the patch sequence.
    auto reshaped = hidden_states
      | forch::op::reshape({hidden_states.shape()[0] / merge_area,
        merge_area * hidden_states.shape()[1]});

    // norm -> fc1 -> gelu -> fc2
    return reshaped | *norm | *linear_fc1
      | forch::op::gelu(forch::op::Gelu::Approximate::None) | *linear_fc2;
  }
};

/**
 * Vision Encoder complete output
 * Contains final merged features and DeepStack intermediate features
 */
struct VisionEncoderOutput {
  forch::Tensor pooler_output; // Final merger [new_h*new_w, out_hidden_size]
  std::vector<forch::Tensor>
    deepstack_features; // Optional intermediate mergers.
  forch::Tensor
    last_hidden_state; // Raw output after last block [seq_len, hidden_size]
};

/**
 * Full Vision Encoder
 * Processes images through the configured ViT blocks and optional DeepStack
 * mergers. Weight naming: blocks.{i}.xxx, deepstack_merger_list.{i}.xxx,
 * merger.xxx
 */
struct QwenVisionEncoder : public forch::nn::Module {
  const VisionConfig                     &config;
  forch::nn::Embedding                   *pos_embed; // Positional embeddings
  QwenVision3DRoPE                       *rotary_pos_emb;
  forch::nn::ModuleList<QwenVisionBlock> *blocks;
  std::vector<QwenDeepStackMerger *>      deepstack_merger_list;
  LayerNorm                              *merger_norm;
  forch::nn::Linear                      *merger_linear_fc1;
  forch::nn::Linear                      *merger_linear_fc2;

  int64_t num_grid_per_side;

  QwenVisionEncoder(const VisionConfig &config) : config(config) {
    pos_embed = register_loadable("pos_embed",
      forch::nn::Embedding(config.num_position_embeddings, config.hidden_size,
        forch::DType::BF16));

    rotary_pos_emb =
      register_loadable("rotary_pos_emb", QwenVision3DRoPE(config));

    num_grid_per_side =
      static_cast<int64_t>(std::sqrt(config.num_position_embeddings));

    auto blocks_vector = std::vector<std::unique_ptr<QwenVisionBlock>>();
    for (int64_t i = 0; i < config.depth; ++i) {
      blocks_vector.push_back(std::make_unique<QwenVisionBlock>(config));
    }
    blocks = register_loadable("blocks",
      forch::nn::ModuleList<QwenVisionBlock>(std::move(blocks_vector)));

    for (size_t i = 0; i < config.deepstack_visual_indexes.size(); ++i) {
      auto merger =
        register_loadable("deepstack_merger_list." + std::to_string(i),
          QwenDeepStackMerger(config));
      deepstack_merger_list.push_back(merger);
    }

    merger_norm = register_loadable(
      "merger.norm", LayerNorm(config.hidden_size, 1e-6, forch::DType::BF16));

    const int64_t merged_dim = config.hidden_size * config.spatial_merge_size
      * config.spatial_merge_size;
    merger_linear_fc1 = register_loadable("merger.linear_fc1",
      forch::nn::Linear(merged_dim, merged_dim, true, forch::DType::BF16));
    merger_linear_fc2 = register_loadable("merger.linear_fc2",
      forch::nn::Linear(
        merged_dim, config.out_hidden_size, true, forch::DType::BF16));
  }

  /// Build position inputs in image block order, followed by zero padding.
  std::tuple<forch::Tensor, forch::Tensor, forch::Tensor>
  build_content_pos_tensors(
    int64_t patch_budget, int64_t content_H, int64_t content_W) const {
    const int64_t side = num_grid_per_side;

    // Bilinear interpolation grid over CONTENT dims (align_corners=True).
    std::vector<float> h_grid(content_H), w_grid(content_W);
    for (int64_t i = 0; i < content_H; ++i)
      h_grid[i] = content_H == 1 ? 0 : i * (side - 1.0f) / (content_H - 1);
    for (int64_t i = 0; i < content_W; ++i)
      w_grid[i] = content_W == 1 ? 0 : i * (side - 1.0f) / (content_W - 1);

    std::vector<int64_t> h_floor(content_H), h_ceil(content_H);
    std::vector<float>   h_frac(content_H);
    for (int64_t i = 0; i < content_H; ++i) {
      h_floor[i] = static_cast<int64_t>(h_grid[i]);
      h_ceil[i]  = std::min(h_floor[i] + 1, side - 1);
      h_frac[i]  = h_grid[i] - h_floor[i];
    }
    std::vector<int64_t> w_floor(content_W), w_ceil(content_W);
    std::vector<float>   w_frac(content_W);
    for (int64_t i = 0; i < content_W; ++i) {
      w_floor[i] = static_cast<int64_t>(w_grid[i]);
      w_ceil[i]  = std::min(w_floor[i] + 1, side - 1);
      w_frac[i]  = w_grid[i] - w_floor[i];
    }

    const int64_t        merge = config.spatial_merge_size;
    std::vector<int64_t> indices(4 * patch_budget), positions(2 * patch_budget);
    std::vector<float>   weights(4 * patch_budget);
    int64_t              patch = 0;
    for (int64_t pr = 0; pr < content_H; pr += merge)
      for (int64_t pc = 0; pc < content_W; pc += merge)
        for (int64_t mh = 0; mh < merge; ++mh)
          for (int64_t mw = 0; mw < merge; ++mw, ++patch) {
            const auto h = pr + mh, w = pc + mw;
            indices[patch]                    = h_floor[h] * side + w_floor[w];
            indices[patch_budget + patch]     = h_floor[h] * side + w_ceil[w];
            indices[2 * patch_budget + patch] = h_ceil[h] * side + w_floor[w];
            indices[3 * patch_budget + patch] = h_ceil[h] * side + w_ceil[w];
            weights[patch]                = (1 - h_frac[h]) * (1 - w_frac[w]);
            weights[patch_budget + patch] = (1 - h_frac[h]) * w_frac[w];
            weights[2 * patch_budget + patch] = h_frac[h] * (1 - w_frac[w]);
            weights[3 * patch_budget + patch] = h_frac[h] * w_frac[w];
            positions[patch]                  = h;
            positions[patch_budget + patch]   = w;
          }

    return {forch::op::load_from_vector(std::move(indices), {4, patch_budget}),
      forch::op::load_from_vector(std::move(weights), {4, patch_budget}),
      forch::op::load_from_vector(std::move(positions), {2, patch_budget})};
  }

  /// Input: patch embeddings [num_patches, hidden_size] (BF16).  Output:
  /// pooler + deepstack features + last hidden state.
  VisionEncoderOutput forward(const forch::Tensor &patch_embeds,
    const forch::Tensor &attn_mask, const forch::Tensor &pos_indices,
    const forch::Tensor &pos_weights, const forch::Tensor &rope_pos) const {
    const int64_t seq_len    = patch_embeds.shape()[0];
    const int64_t hidden_dim = config.hidden_size;
    const int64_t merge_size = config.spatial_merge_size;
    const int64_t head_dim   = config.hidden_size / config.num_heads;

    // Step 1: bilinear pos-embed (corner indices/weights).
    auto indices_tensor = pos_indices;
    auto weights_tensor = pos_weights | forch::op::cast(forch::DType::BF16);
    std::vector<forch::Tensor> corner_embeds;
    for (int c = 0; c < 4; ++c) {
      auto corner_idx = indices_tensor
        | forch::op::slice({forch::op::Slice::Interval{c, c + 1},
          forch::op::Slice::IntervalAll{}})
        | forch::op::reshape({seq_len});
      corner_embeds.push_back(pos_embed->forward(corner_idx));
    }
    auto w0 = weights_tensor
      | forch::op::slice(
        {forch::op::Slice::Interval{0, 1}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({seq_len, 1});
    auto w1 = weights_tensor
      | forch::op::slice(
        {forch::op::Slice::Interval{1, 2}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({seq_len, 1});
    auto w2 = weights_tensor
      | forch::op::slice(
        {forch::op::Slice::Interval{2, 3}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({seq_len, 1});
    auto w3 = weights_tensor
      | forch::op::slice(
        {forch::op::Slice::Interval{3, 4}, forch::op::Slice::IntervalAll()})
      | forch::op::reshape({seq_len, 1});
    auto pos_embeds =
      forch::op::add(forch::op::add(forch::op::mul(corner_embeds[0], w0),
                       forch::op::mul(corner_embeds[1], w1)),
        forch::op::add(forch::op::mul(corner_embeds[2], w2),
          forch::op::mul(corner_embeds[3], w3)));
    auto hidden_states = forch::op::add(patch_embeds, pos_embeds);

    // Step 2: RoPE (content-grid coords, canvas-aligned).
    auto pos_h = rope_pos
      | forch::op::slice(
        {forch::op::Slice::Interval{0, 1}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({seq_len});
    auto pos_w = rope_pos
      | forch::op::slice(
        {forch::op::Slice::Interval{1, 2}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({seq_len});
    auto [cos_b16, sin_b16] = rotary_pos_emb->forward(pos_h, pos_w);
    auto cos_fp32           = cos_b16 | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({seq_len, 1, head_dim});
    auto sin_fp32 = sin_b16 | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({seq_len, 1, head_dim});

    // Step 3: blocks + DeepStack extraction.
    std::vector<forch::Tensor> deepstack_features;
    for (int64_t i = 0; i < config.depth; ++i) {
      auto &block = (*blocks)[i];
      hidden_states =
        block->forward(hidden_states, attn_mask, cos_fp32, sin_fp32);

      auto ds_it = std::find(config.deepstack_visual_indexes.begin(),
        config.deepstack_visual_indexes.end(), i);
      if (ds_it != config.deepstack_visual_indexes.end()) {
        int ds_idx =
          static_cast<int>(ds_it - config.deepstack_visual_indexes.begin());
        auto ds_feat = deepstack_merger_list[ds_idx]->forward(hidden_states);
        auto ds_fp32 = ds_feat | forch::op::cast(forch::DType::FP32);
        ds_fp32.set_name("deepstack_feature_" + std::to_string(ds_idx));
        deepstack_features.push_back(ds_fp32);
      }
    }
    auto last_hs_fp32 = hidden_states | forch::op::cast(forch::DType::FP32);
    last_hs_fp32.set_name("last_hidden_state");

    // Step 4: final merger (norm before merge).
    hidden_states            = merger_norm->forward(hidden_states);
    const int64_t merge_area = merge_size * merge_size;
    // Block-major interior: direct reshape (HF's view), no permute.
    auto reshaped = hidden_states
      | forch::op::reshape({seq_len / merge_area, merge_area * hidden_dim});
    auto pooler = reshaped | *merger_linear_fc1
      | forch::op::gelu(forch::op::Gelu::Approximate::None)
      | *merger_linear_fc2;
    auto pooler_fp32 = pooler | forch::op::cast(forch::DType::FP32);
    pooler_fp32.set_name("pooler_output");

    return {pooler_fp32, std::move(deepstack_features), last_hs_fp32};
  }
};

} // namespace finer::models::qwen_vision
