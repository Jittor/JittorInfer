#pragma once

#include "../../engine/config.hpp"
#include "../common/norm.hpp"
#include "../common/qwen-vision/tower.hpp"
#include "../common/runner.hpp"
#include "config-qwen3vl.hpp"

#include "../qwen3/model-qwen3.hpp"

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

namespace finer::models::qwen3vl {

// ============================================================================
// M-RoPE: Text Rotary Position Embedding for Qwen3-VL
// ============================================================================

/**
 * Qwen3-VL Text Rotary Embedding (M-RoPE)
 *
 * Computes 3D rotary position embeddings with interleaved frequency components.
 * Input: 3 position ID vectors (T, H, W dimensions)
 * Output: (cos, sin) each [seq_len, head_dim]
 *
 * Uses mrope_section to partition frequency components across T/H/W dimensions.
 * Default: [24, 20, 20] for head_dim=128 => 24+20+20 = 64 = head_dim/2.
 *
 * Interleaving pattern: T0, H0, W0, T1, H1, W1, ..., T19, H19, W19, T20, T21,
 * T22, T23 (20 complete THW cycles followed by 4 extra T components)
 */
struct Qwen3VLTextRotaryEmbedding : public forch::nn::Module {
  int64_t              head_dim;
  int64_t              rope_dim; // head_dim / 2
  float                rope_theta;
  float                attention_scaling;
  std::vector<int64_t> mrope_section;

  // Compact inv_freq tensors — pre-split by interleaving pattern.
  // The first 60 columns (0–59) are 20 THW groups. Columns 60–63 are T-only.
  // Using compact + cat/reshape avoids mul/add entirely, matching the
  // proven qwen_vision::QwenVision3DRoPE interleaving pattern.
  forch::Tensor
    inv_freq_t_groups;      // [1, 20] T columns in THW groups (0,3,6,...,57)
  forch::Tensor inv_freq_h; // [1, 20] H columns (1,4,7,...,58)
  forch::Tensor inv_freq_w; // [1, 20] W columns (2,5,8,...,59)
  forch::Tensor inv_freq_t_extra; // [1,  4] extra T columns (60,61,62,63)

  // Compute a single inv_freq value at a given column index
  static float inv_freq_at(int64_t col, int64_t head_dim, float rope_theta) {
    double exp_val =
      static_cast<double>(col * 2) / static_cast<double>(head_dim);
    return static_cast<float>(
      1.0 / std::pow(static_cast<double>(rope_theta), exp_val));
  }

  // Build compact inv_freq for T-group columns: indices 0, 3, 6, ..., 57
  static forch::Tensor compute_inv_freq_t_groups(
    int64_t head_dim, float rope_theta) {
    std::vector<float> vec(20);
    for (int64_t i = 0; i < 20; ++i)
      vec[i] = inv_freq_at(i * 3, head_dim, rope_theta);
    return forch::op::load_from_vector(std::move(vec), {1, 20});
  }

  // Build compact inv_freq for H columns: indices 1, 4, 7, ..., 58
  static forch::Tensor compute_inv_freq_h(int64_t head_dim, float rope_theta) {
    std::vector<float> vec(20);
    for (int64_t i = 0; i < 20; ++i)
      vec[i] = inv_freq_at(i * 3 + 1, head_dim, rope_theta);
    return forch::op::load_from_vector(std::move(vec), {1, 20});
  }

  // Build compact inv_freq for W columns: indices 2, 5, 8, ..., 59
  static forch::Tensor compute_inv_freq_w(int64_t head_dim, float rope_theta) {
    std::vector<float> vec(20);
    for (int64_t i = 0; i < 20; ++i)
      vec[i] = inv_freq_at(i * 3 + 2, head_dim, rope_theta);
    return forch::op::load_from_vector(std::move(vec), {1, 20});
  }

  // Build compact inv_freq for extra T columns: indices 60, 61, 62, 63
  static forch::Tensor compute_inv_freq_t_extra(
    int64_t head_dim, float rope_theta) {
    std::vector<float> vec(4);
    for (int64_t i = 0; i < 4; ++i)
      vec[i] = inv_freq_at(60 + i, head_dim, rope_theta);
    return forch::op::load_from_vector(std::move(vec), {1, 4});
  }

  Qwen3VLTextRotaryEmbedding(int64_t head_dim      = 128,
    float                            rope_theta    = 1000000.0f,
    std::vector<int64_t>             mrope_section = {24, 20, 20})
      : head_dim(head_dim), rope_dim(head_dim / 2), rope_theta(rope_theta),
        attention_scaling(1.0f), mrope_section(std::move(mrope_section)),
        inv_freq_t_groups(compute_inv_freq_t_groups(head_dim, rope_theta)),
        inv_freq_h(compute_inv_freq_h(head_dim, rope_theta)),
        inv_freq_w(compute_inv_freq_w(head_dim, rope_theta)),
        inv_freq_t_extra(compute_inv_freq_t_extra(head_dim, rope_theta)) {}

  /**
   * Compute M-RoPE cos/sin from separate T/H/W position IDs.
   *
   * Uses the same cat + reshape interleaving pattern proven in
   * qwen_vision::QwenVision3DRoPE. Computes per-dimension frequencies via
   * mat_mul with compact inv_freq tensors, then interleaves via
   * reshape/cat/reshape. Only uses mat_mul, reshape, cat, repeat, cos, sin — no
   * mul or add.
   *
   * Interleaving result (first 60 columns):
   *   T0, H0, W0, T1, H1, W1, ..., T19, H19, W19
   * Followed by 4 extra T columns: T20, T21, T22, T23
   *
   * @param position_ids_t  [seq_len] INT64
   * @param position_ids_h  [seq_len] INT64
   * @param position_ids_w  [seq_len] INT64
   * @return (cos, sin) each [seq_len, head_dim] in FP32
   */
  std::pair<forch::Tensor, forch::Tensor> forward(
    const forch::Tensor &position_ids_t, const forch::Tensor &position_ids_h,
    const forch::Tensor &position_ids_w) const {

    int64_t seq_len = position_ids_t.shape()[0];

    // Reshape position_ids to [seq_len, 1] and cast to FP32
    auto pos_t_fp32 = position_ids_t | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({seq_len, 1});
    auto pos_h_fp32 = position_ids_h | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({seq_len, 1});
    auto pos_w_fp32 = position_ids_w | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({seq_len, 1});

    // mat_mul with compact inv_freq → [seq_len, N]
    auto freq_t_groups =
      forch::op::mat_mul()(pos_t_fp32, inv_freq_t_groups);      // [seq_len, 20]
    auto freq_h = forch::op::mat_mul()(pos_h_fp32, inv_freq_h); // [seq_len, 20]
    auto freq_w = forch::op::mat_mul()(pos_w_fp32, inv_freq_w); // [seq_len, 20]
    auto freq_t_extra =
      forch::op::mat_mul()(pos_t_fp32, inv_freq_t_extra); // [seq_len,  4]

    // Interleave T, H, W for the first 60 columns.
    // Reshape to [seq, 1, 20] → cat(1) → [seq, 3, 20] → permute → [seq, 20, 3]
    // → [seq, 60] Memory after permute: T0 H0 W0 T1 H1 W1 ... T19 H19 W19 (the
    // correct THW interleave)
    auto t_3d = freq_t_groups | forch::op::reshape({seq_len, 1, 20});
    auto h_3d = freq_h | forch::op::reshape({seq_len, 1, 20});
    auto w_3d = freq_w | forch::op::reshape({seq_len, 1, 20});
    auto th   = forch::op::cat(1)(t_3d, h_3d); // [seq, 2, 20]
    auto thw  = forch::op::cat(1)(th, w_3d);   // [seq, 3, 20]
    // [seq, 3, 20] → permute({0, 2, 1}) → [seq, 20, 3] → flatten → [seq, 60]
    auto interleaved_60 =
      thw | forch::op::permute({0, 2, 1}) | forch::op::reshape({seq_len, 60});

    // Append the 4 extra T columns: [seq_len, 60] + [seq_len, 4] → [seq_len,
    // 64]
    auto interleaved = forch::op::cat(1)(interleaved_60, freq_t_extra);

    // Duplicate to head_dim: [seq_len, 64] → [seq_len, 128]
    auto emb = interleaved | forch::op::repeat({1, 2});

    // cos/sin (attention_scaling = 1.0, no scaling needed)
    // Cast to BF16 to match Qwen3 convention for downstream attention modules
    return {emb | forch::op::cos | forch::op::cast(forch::DType::BF16),
      emb | forch::op::sin | forch::op::cast(forch::DType::BF16)};
  }
};

// ============================================================================
// Reuses qwen3::Qwen3DecoderLayer directly (multi-slot cache API: proj → norm
// → apply_rope_half → cache.update → eager_attention); no VL-specific rewrite.
// ============================================================================

// ============================================================================
// Qwen3-VL Text Model (with M-RoPE and DeepStack support)
// ============================================================================

/**
 * Qwen3-VL Text Model
 *
 * Text encoder that uses M-RoPE (multi-modal rotary position embedding)
 * instead of 1D RoPE. Supports DeepStack visual feature injection at
 * early decoder layers.
 *
 * Reuses qwen3::Qwen3DecoderLayer (Attention + MLP are structurally identical).
 * Key difference from Qwen3Model: M-RoPE instead of 1D RoPE.
 *
 * Weight prefix: model.language_model.*
 */
struct Qwen3VLTextModel : public forch::nn::Module {
  forch::nn::Embedding                            *embed_tokens;
  forch::nn::ModuleList<qwen3::Qwen3DecoderLayer> *layers;
  RMSNorm                                         *norm;
  std::unique_ptr<Qwen3VLTextRotaryEmbedding>      rotary_emb;
  int64_t                                          num_hidden_layers;

  Qwen3VLTextModel(const qwen3::Qwen3Config &text_config,
    const engine::EngineConfig              &engine_config)
      : num_hidden_layers(text_config.num_hidden_layers) {

    embed_tokens = register_loadable("embed_tokens",
      forch::nn::Embedding(
        text_config.vocab_size, text_config.hidden_size, forch::DType::BF16));

    auto layers_vector =
      std::vector<std::unique_ptr<qwen3::Qwen3DecoderLayer>>();
    auto n_layers = engine_config.n_model_layers > 0
      ? std::min(engine_config.n_model_layers, num_hidden_layers)
      : num_hidden_layers;
    for (int64_t i = 0; i < n_layers; ++i) {
      layers_vector.push_back(
        std::make_unique<qwen3::Qwen3DecoderLayer>(text_config, engine_config));
    }
    layers = register_loadable("layers",
      forch::nn::ModuleList<qwen3::Qwen3DecoderLayer>(
        std::move(layers_vector)));

    norm = register_loadable("norm",
      RMSNorm(
        text_config.hidden_size, text_config.rms_norm_eps, forch::DType::BF16));

    // M-RoPE: head_dim=128, rope_theta from text_config,
    // mrope_section=[24,20,20]
    rotary_emb =
      std::make_unique<Qwen3VLTextRotaryEmbedding>(text_config.head_dim,
        text_config.rope_theta, std::vector<int64_t>{24, 20, 20});
  }

  /// Text decoder forward (aligned with HF Qwen3VLTextModel.forward):
  /// consumes pre-scattered inputs_embeds (pooler already placed at visual
  /// positions by the caller), computes M-RoPE, runs the decoder layers with
  /// DeepStack injection at layers 0..2, then final RMSNorm.
  forch::Tensor forward(const forch::Tensor &inputs_embeds,
    const ForwardInputs &in, const forch::Tensor &position_ids_3d_flat,
    const std::vector<cache::FullAttentionCache *> &kv_caches,
    const std::vector<forch::Tensor> &deepstack_visual_embeds) const {
    const int64_t tq = inputs_embeds.shape()[0];

    // M-RoPE: flat [3*tq] → [3, tq] → slice T/H/W rows.
    auto position_ids_3d =
      position_ids_3d_flat | forch::op::reshape({qwen_vision::kMRopeDims, tq});
    auto pos_t = position_ids_3d
      | forch::op::slice(
        {forch::op::Slice::Interval{0, 1}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({tq});
    auto pos_h = position_ids_3d
      | forch::op::slice(
        {forch::op::Slice::Interval{1, 2}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({tq});
    auto pos_w = position_ids_3d
      | forch::op::slice(
        {forch::op::Slice::Interval{2, 3}, forch::op::Slice::IntervalAll{}})
      | forch::op::reshape({tq});
    auto [cos, sin] = rotary_emb->forward(pos_t, pos_h, pos_w);

    // Decoder layers with DeepStack injection (text layers 0..2), aligned
    // with HF: hidden = layer(...); if layer_idx < len(deepstack): add.
    auto hidden_states = inputs_embeds;
    for (int64_t layer_idx = 0;
      layer_idx < static_cast<int64_t>(layers->size()); ++layer_idx) {
      auto &layer = (*layers)[layer_idx];
      hidden_states =
        layer->forward(hidden_states, *kv_caches[layer_idx], {cos, sin}, in);

      if (layer_idx < 3
        && layer_idx < static_cast<int64_t>(deepstack_visual_embeds.size()))
        hidden_states =
          forch::op::add(hidden_states, deepstack_visual_embeds[layer_idx]);
    }

    return norm->forward(hidden_states);
  }
};

// ============================================================================
// Full Qwen3-VL Model (Vision + Text with Multimodal Fusion)
// ============================================================================

/**
 * Qwen3-VL: Vision-Language Model
 * Combines vision encoder with text LLM via multimodal fusion
 */
struct Qwen3VLModel : public forch::nn::Module {
  Qwen3VLConfig                      config;
  int64_t                            canvas_size = qwen_vision::kVisionCanvas;
  qwen_vision::QwenVisionPatchEmbed *patch_embed;
  qwen_vision::QwenVisionEncoder    *vision_encoder;
  Qwen3VLTextModel                  *text_model;
  forch::nn::Linear *lm_head; // Language model head: hidden_size → vocab_size

  Qwen3VLModel(
    const Qwen3VLConfig &config, const engine::EngineConfig &engine_config)
      : config(config) {
    patch_embed    = register_loadable("model.visual.patch_embed",
         qwen_vision::QwenVisionPatchEmbed(this->config.vision_config));
    vision_encoder = register_loadable("model.visual",
      qwen_vision::QwenVisionEncoder(this->config.vision_config));

    // Build text config from Qwen3VLConfig's text fields.
    nlohmann::json text_cfg_json;

    text_cfg_json["model_type"] = "qwen3";

    text_cfg_json["vocab_size"]              = config.vocab_size;
    text_cfg_json["attention_bias"]          = config.attention_bias;
    text_cfg_json["head_dim"]                = config.head_dim;
    text_cfg_json["hidden_act"]              = config.hidden_act;
    text_cfg_json["hidden_size"]             = config.hidden_size;
    text_cfg_json["intermediate_size"]       = config.intermediate_size;
    text_cfg_json["max_position_embeddings"] = config.max_position_embeddings;
    text_cfg_json["num_attention_heads"]     = config.num_attention_heads;
    text_cfg_json["num_hidden_layers"]       = config.num_hidden_layers;
    text_cfg_json["num_key_value_heads"]     = config.num_key_value_heads;
    text_cfg_json["rms_norm_eps"]            = config.rms_norm_eps;
    text_cfg_json["rope_theta"]              = config.rope_theta;
    text_cfg_json["tie_word_embeddings"]     = config.tie_word_embeddings;

    auto text_config = qwen3::Qwen3Config(text_cfg_json);
    text_model       = register_loadable(
      "model.language_model", Qwen3VLTextModel(text_config, engine_config));

    // lm_head: hidden_size → vocab_size, no bias (tie_word_embeddings=false).
    lm_head = register_loadable(config.tie_word_embeddings
        ? "model.language_model.embed_tokens"
        : "lm_head",
      forch::nn::Linear(
        config.hidden_size, config.vocab_size, false, forch::DType::BF16));
  }

  // Runner-facing interface: build the text-decoder graph for one run of tq
  // tokens.  The runner creates input_ids / attention_mask / position_ids
  // placeholders; this creates the multimodal placeholders (pooler_updates +
  // ds_layer_0..2) and returns the logits tensor.
  forch::Tensor forward(const ForwardInputs        &in,
    const std::vector<cache::FullAttentionCache *> &kv_caches) const {
    const auto   &input_ids   = in.input_ids;
    const int64_t tq          = input_ids.shape()[0];
    const int64_t hidden_size = config.hidden_size;
    const int64_t vocab_size  = config.vocab_size;
    auto position_ids = forch::op::create_input({3 * tq}, forch::DType::INT64)
                          .set_name("mrope_positions");
    auto pooler_updates_input =
      forch::op::create_input({tq, hidden_size}, forch::DType::FP32)
        .set_name("pooler_updates");
    auto vis_indices_input = forch::op::create_input({tq}, forch::DType::INT64)
                               .set_name("vis_indices");
    std::vector<forch::Tensor> ds_inputs;
    ds_inputs.reserve(3);
    for (int i = 0; i < 3; ++i)
      ds_inputs.push_back(
        forch::op::create_input({tq, hidden_size}, forch::DType::FP32)
          .set_name("ds_layer_" + std::to_string(i))
        | forch::op::cast(forch::DType::BF16));

    // Select image rows explicitly: no out-of-range scatter indices or
    // in-place updates to the embedding output are needed for fusion.
    auto inputs_embeds = text_model->embed_tokens->forward(input_ids);
    std::vector<int64_t> rows(tq);
    std::iota(rows.begin(), rows.end(), 0);
    auto image_mask = forch::op::equal()(vis_indices_input,
                        forch::op::load_from_vector(std::move(rows), {tq}))
      | forch::op::reshape({tq, 1});
    inputs_embeds = forch::op::select()(image_mask,
      pooler_updates_input | forch::op::cast(forch::DType::BF16),
      inputs_embeds);

    // 2) text decoder forward (M-RoPE + layers + DeepStack + norm).
    auto hidden_states = text_model->forward(
      inputs_embeds, in, position_ids, kv_caches, ds_inputs);

    // 3) lm_head.
    auto output_hidden = select_output_hidden(hidden_states, in.output_indices);
    auto logits        = lm_head->forward(output_hidden);
    return logits | forch::op::reshape({output_hidden.shape()[0], vocab_size});
  }

  std::pair<std::vector<forch::Tensor>, std::vector<forch::Tensor>>
  vision_graph_with_placeholders() const {
    return qwen_vision::build_vision_graph(
      config.vision_config, canvas_size, patch_embed, vision_encoder);
  }

  void load(forch::huggingface::Pretrained *loader, const std::string &prefix) {
    // Load NPU modules
    forch::nn::Module::load(loader, prefix);
  }
};

} // namespace finer::models::qwen3vl
