#pragma once

#include "../common/qwen-vision/inputs.hpp"
#include "../common/qwen-vision/request.hpp"
#include "model-qwen3vl.hpp"

#include <cstring>
#include <numeric>

namespace finer::models::qwen3vl {

class Qwen3VLRunner : public CacheRunner {
public:
  Qwen3VLRunner(const engine::EngineConfig &cfg,
    const std::filesystem::path &dir, const nlohmann::json &options = {})
      : CacheRunner(cfg), states_(cfg.decode_num_seqs()) {
    auto config = Qwen3VLConfig::from_huggingface(dir);
    // The inherited vision graph and M-RoPE implementation have this geometry.
    if (config.head_dim != 128
      || config.vision_config.deepstack_visual_indexes.size() != 3
      || config.vision_config.out_hidden_size != config.hidden_size)
      throw std::runtime_error("qwen3-vl: unsupported checkpoint geometry");
    auto &loader = make_owned<forch::huggingface::Pretrained>(dir.string());
    model_       = &make_owned<Qwen3VLModel>(config, cfg);
    const auto canvases = options.contains("vision_canvases")
      ? options.at("vision_canvases").get<std::vector<int64_t>>()
      : std::vector<int64_t>{qwen_vision::kVisionCanvas};
    if (canvases.size() != 1)
      throw std::invalid_argument(
        "qwen3-vl: model_options.vision_canvases must contain exactly one "
        "canvas size");
    model_->canvas_size = canvases[0];
    const auto unit =
      config.vision_config.patch_size * config.vision_config.spatial_merge_size;
    if (model_->canvas_size <= 0 || model_->canvas_size % unit)
      throw std::runtime_error(
        "qwen3-vl: vision_canvases entry must be a positive multiple of "
        "patch_size * spatial_merge_size");
    model_->load(&loader, "");
    create_slot_map(
      cfg.optimization.fuse_attention, cache::AttentionVariant::Full);
    const auto &layers = *model_->text_model->layers;
    for (size_t i = 0; i < layers.size(); ++i) {
      auto  heads = layers[i]->self_attn->num_key_value_heads;
      auto &kv    = make_owned<cache::FullAttentionCache>(
        cache::FullAttentionCache::Config{&backend_, storage_rows(),
             {heads, config.head_dim}, {heads, config.head_dim},
          forch::DType::BF16, "L" + std::to_string(i)});
      kv.init();
      caches_.push_back(&kv);
    }
    auto [outputs, inputs] = model_->vision_graph_with_placeholders();
    vision_ = register_graph(forch::Graph(outputs).set_name("qwen3vl_vision"));
    build_prefill_decode("qwen3vl", [&](const ForwardInputs &in) {
      return forch::op::topk(cfg.logits_topk, -1, true)(
        model_->forward(in, caches_));
    });
  }

  engine::AdmitResult admit_request(int64_t slot,
    const std::vector<int64_t>             &ids,
    std::vector<mm::MmFeatureSpec>          features) override {
    std::vector<cache::MultimodalContentHash> ranges;
    auto                                      state =
      qwen_vision::prepare_request(model_->config, model_->canvas_size, ids,
        features, prefix_reuse_enabled() ? &ranges : nullptr);
    auto result = admit_with_prefix(slot, ids, std::move(features), ranges);
    states_.at(slot) = std::move(state);
    return result;
  }

  void reset_slot(int64_t slot) override {
    CacheRunner::reset_slot(slot);
    states_.at(slot) = {};
  }

  void encode_vision(const std::vector<mm::VisionJob> &jobs) override {
    for (const auto &job : jobs)
      for (auto index : job.item_indices) {
        auto &encoded = states_.at(job.slot).encoded.at(index);
        if (!encoded.empty())
          continue;
        const auto  &f = mm_features(job.slot).at(index);
        const size_t count =
          f.pixel_bytes.size() / (f.pixel_dtype == forch::DType::FP32 ? 4 : 2);
        std::vector<float> pixels(count);
        for (size_t i = 0; i < count; ++i) {
          if (f.pixel_dtype == forch::DType::FP32)
            std::memcpy(&pixels[i], f.pixel_bytes.data() + 4 * i, 4);
          else {
            uint16_t bits;
            std::memcpy(&bits, f.pixel_bytes.data() + 2 * i, 2);
            uint32_t wide = uint32_t(bits) << 16;
            std::memcpy(&pixels[i], &wide, 4);
          }
        }
        const auto &config       = model_->config;
        const auto &vc           = config.vision_config;
        const auto  grid_side    = model_->canvas_size / vc.patch_size;
        const auto  patch_budget = grid_side * grid_side;
        const auto  output_side  = grid_side / vc.spatial_merge_size;
        auto inputs = qwen_vision::vision_inputs(config, model_->vision_encoder,
          std::move(pixels), f.pixel_shape, f.image_grid_thw, patch_budget);
        auto outputs = run_graph(vision_, inputs);
        for (size_t i = 0; i < outputs.size(); ++i)
          outputs[i] = outputs[i] | forch::to_host(backend_);
        auto read = [&](const std::string &name) {
          const auto &t = outputs.get(name);
          const auto *r = dynamic_cast<const forch::op::Runtime *>(t.get_op());
          if (!r || t.dtype() != forch::DType::FP32
            || t.shape()
              != std::vector<int64_t>{
                output_side * output_side, config.hidden_size})
            throw std::runtime_error("qwen3-vl: invalid vision output");
          const auto *ptr = reinterpret_cast<const float *>(r->get_data());
          return ptr;
        };
        const auto   hidden     = config.hidden_size;
        const float *features[] = {read("pooler"), read("deepstack_0"),
          read("deepstack_1"), read("deepstack_2")};
        encoded.resize(f.mm_length * 4 * hidden);
        for (int64_t row = 0; row < f.mm_length; ++row)
          for (int feature = 0; feature < 4; ++feature)
            std::copy_n(features[feature] + row * hidden, hidden,
              encoded.data() + (row * 4 + feature) * hidden);
      }
  }

private:
  void feed_step_inputs(const engine::TokenBatch &batch,
    const std::vector<engine::SlotStep>          &slots,
    forch::TensorList                            &inputs) override {
    const auto           hidden = model_->config.hidden_size;
    std::vector<int64_t> positions(3 * batch.width), indices(batch.width, -1);
    std::vector<std::vector<float>> data(
      4, std::vector<float>(batch.width * hidden));
    for (size_t sid = 0; sid < slots.size(); ++sid) {
      const auto &state = states_[sid];
      const auto  count = batch.counts[sid];
      const auto  row   = batch.output_rows[sid] - count + 1;
      for (int64_t j = 0; j < count; ++j) {
        const auto p = slots[sid].start_position + j;
        for (int d = 0; d < 3; ++d)
          positions[d * batch.width + row + j] = p < state.length
            ? state.positions[d * state.length + p]
            : p + state.delta;
        const auto &features = mm_features(sid);
        for (size_t k = 0; k < features.size(); ++k) {
          const auto &f = features[k];
          if (p < f.mm_offset || p >= f.mm_offset + f.mm_length)
            continue;
          const auto &src = state.encoded[k];
          if (src.empty())
            throw std::runtime_error(
              "qwen3-vl: image not encoded before text step");
          indices[row + j] = row + j;
          for (int d = 0; d < 4; ++d)
            std::copy_n(src.data() + ((p - f.mm_offset) * 4 + d) * hidden,
              hidden, data[d].data() + (row + j) * hidden);
        }
      }
    }
    inputs.push_back(
      forch::op::load_from_vector(std::move(positions), {3 * batch.width})
        .set_name("mrope_positions"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(indices), {batch.width})
        .set_name("vis_indices"));
    for (int d = 0; d < 4; ++d)
      inputs.push_back(
        forch::op::load_from_vector(std::move(data[d]), {batch.width, hidden})
          .set_name(
            d == 0 ? "pooler_updates" : "ds_layer_" + std::to_string(d - 1)));
  }
  void feed_caches(forch::TensorList &inputs) const override {
    for (const auto *kv : caches_)
      kv->feed(inputs);
  }
  Qwen3VLModel                            *model_;
  std::vector<cache::FullAttentionCache *> caches_;
  std::vector<qwen_vision::RequestState>   states_;
  GraphId                                  vision_;
};
} // namespace finer::models::qwen3vl
