#pragma once

/// @file runner-qwen35.hpp
/// @brief Qwen35Runner: hybrid stack of full-attention layers
/// (FullAttentionCache) and Gated DeltaNet layers (GDNCache: state + conv
/// pools). Compact chunk prefill shares per-slot state with recurrent decode.
/// Each request may consume the remaining total prefill budget.
///
/// Optional GDN state blocks share the KV prefix hash through GdnStatePool
/// (a CacheParticipant registered with CacheRunner). Published checkpoints
/// remain immutable: continuation gathers the old state/conv and scatters into
/// a private block. Without a checkpoint, cold admission clears the private
/// block.
///
/// With engine.draft (DFlash2), decode verifies [anchor, d1..dN] blocks over
/// the unified GDN block pool (requiring gdn_cache_blocks > 0) with zero
/// scratch pools and zero commit graphs. Participants, in registration order:
/// GdnStatePool, the DFlash2 Drafter, and HybridPrefixCache (joint eviction
/// and prefix statistics across all three pools).
///
/// GDN write-back scatters only run when registered as graph outputs. Fold
/// them into one output to avoid GE's fixed OutputCopy cost per output.

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include <forch/huggingface/pretrained.hpp>
#include <forch/ops/runtime.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "../common/qwen-vision/inputs.hpp"
#include "../common/qwen-vision/request.hpp"
#include "../common/qwen-vision/tower.hpp"
#include "../common/runner.hpp"
#include "../dflash2/drafter.hpp"
#include "config-qwen3.5.hpp"
#include "gdn-state-pool.hpp"
#include "hybrid-prefix-cache.hpp"
#include "model-qwen3.5-moe.hpp"
#include "model-qwen3.5.hpp"

namespace finer::models::qwen35 {

class Qwen35Runner : public CacheRunner {
public:
  Qwen35Runner(const engine::EngineConfig &cfg,
    const std::filesystem::path           &model_dir,
    const nlohmann::json &model_options = nlohmann::json::object())
      : CacheRunner(cfg), states_(cfg.decode_num_seqs()) {
    const bool  fused_gdn = cfg.optimization.fused_gdn_attention;
    const auto &budgets   = prefill_budgets();
    const auto &buckets   = decode_buckets();
    if (!fused_gdn && (budgets.size() > 1 || buckets.size() > 1))
      throw std::invalid_argument(
        "qwen3.5: multi-bucket decode/prefill graphs require fused GDN");
    if (!fused_gdn
      && cfg.optimization.ge_precision_mode
        != forch::GEBackend::GEBuildOptions::PrecisionMode::Origin)
      throw std::invalid_argument(
        "FP32 eager GDR requires ge_precision_mode=origin");

    // gdn_param_dtype (model_options): A_log / gated-norm weights are F32 in
    // 0.8B/27B checkpoints and BF16 in the Qwen3.8 family.
    const auto raw_config =
      nlohmann::json::parse(std::ifstream(model_dir / "config.json"));
    const Qwen35Config config(raw_config, model_options);
    // Weight tensors alias the mmapped checkpoint: register it first so it
    // is released after the model.
    auto &loader =
      make_owned<forch::huggingface::Pretrained>(model_dir.string());
    if (config.is_moe)
      model_ = &make_owned<Qwen35MoeForCausalLM>(config, cfg);
    else
      model_ = &make_owned<Qwen35ForCausalLM>(config, cfg);
    std::visit([&](auto *model) { model->load(&loader, ""); }, model_);
    const auto layers = std::visit(
      [](auto *model) {
        return static_cast<int64_t>(
          model->model->language_model->layers->size());
      },
      model_);

    const auto blocks = cfg.kv_cache.gdn_cache_blocks;
    if (blocks) {
      if (!fused_gdn || !cfg.optimization.fuse_attention || !cfg.kv_cache.paged
        || !cfg.kv_cache.prefix_caching)
        throw std::invalid_argument("gdn_cache_blocks requires fused GDN, "
                                    "paged attention and prefix_caching");
      spdlog::info(
        "Qwen35Runner: {} GDN blocks, {} slots, checkpoint_policy={}, "
        "checkpoint_interval={}, prefix checkpoints enabled",
        blocks, cfg.decode_num_seqs(),
        cache::gdn_snapshot_policy_name(cfg.kv_cache.gdn_checkpoint_policy),
        cfg.kv_cache.gdn_checkpoint_interval);
    }
    std::optional<dflash2::DraftPlan> draft;
    if (cfg.draft.enabled()) {
      if (config.is_moe)
        throw std::invalid_argument("dflash2: MoE targets are not supported");
      draft = dflash2::DraftPlan::load(cfg);
      require_speculative_gdn_blocks(cfg, *draft);
    }

    create_slot_map(cfg.optimization.fuse_attention,
      cache::AttentionVariant::Full, /*prefix_reuse=*/blocks > 0,
      draft ? draft->max_verify_tokens : 0);
    gdn_pool_ = &make_owned<GdnStatePool>(services(), slot_map(), cfg,
      GdnStatePool::Options{.conv_kernel = config.linear_conv_kernel_dim,
        .spec_width                      = draft ? draft->max_verify_width : 0,
        .inplace_decode = cfg.optimization.gdn_inplace_decode && fused_gdn,
        .scatter_nd     = cfg.optimization.scatter_nd_decode});
    register_participant(*gdn_pool_);

    int64_t full_layers = 0;
    for (int64_t i = 0; i < layers; ++i) {
      const auto label = "L" + std::to_string(i);
      // Cache geometry follows this rank's heads.
      if (config.layer_is_full_attention.at(i)) {
        const auto *attention = std::visit(
          [&](auto *model) {
            return (*model->model->language_model->layers)[i]->self_attn;
          },
          model_);
        const cache::HeadGeometry geometry{
          attention->num_key_value_heads, config.head_dim};
        auto &kv = make_owned<cache::FullAttentionCache>(
          cache::FullAttentionCache::Config{&backend_, storage_rows(), geometry,
            geometry, forch::DType::BF16, label});
        kv.init();
        kv_caches_.push_back(&kv);
        views_.push_back({.kv = &kv});
        ++full_layers;
      } else {
        const auto *linear = std::visit(
          [&](auto *model) {
            return (*model->model->language_model->layers)[i]->linear_attn;
          },
          model_);
        auto &gdn = gdn_pool_->add_layer(
          {.num_v_heads    = linear->num_v_heads,
            .head_v_dim    = config.linear_value_head_dim,
            .head_k_dim    = config.linear_key_head_dim,
            .conv_channels = linear->conv_channels,
            .conv_kernel   = config.linear_conv_kernel_dim},
          fused_gdn ? forch::DType::BF16 : forch::DType::FP32, "gdn_" + label);
        views_.push_back({.kv = nullptr, .gdn = &gdn});
      }
    }
    if (draft) {
      drafter_ = &make_owned<dflash2::Drafter>(std::move(*draft), cfg,
        slot_map(), config.hidden_size, config.vocab_size, services());
      register_participant(*drafter_);
    }
    if (prefix_reuse_enabled()) {
      // Last: it observes what every pool published in the same commit.
      auto &prefix =
        make_owned<HybridPrefixCache>(slot_map(), *gdn_pool_, drafter_);
      register_participant(prefix);
    }
    spdlog::info("Qwen35Runner: {} layers ({} full-attention / {} GDN), "
                 "gdn_param_dtype={}, {}",
      layers, full_layers, layers - full_layers,
      config.gdn_param_dtype == forch::DType::FP32 ? "fp32" : "bf16",
      fused_gdn ? "native fused GDR with BF16 state"
                : "FP32 eager GDR, single-token graphs, origin precision");

    if (config.multimodal) {
      vision_model_ = &make_owned<qwen_vision::QwenVisionTower>(raw_config);
      if (!vision_model_->config.vision_config.deepstack_visual_indexes.empty())
        throw std::invalid_argument("qwen3.5: DeepStack is not supported");
      vision_model_->load(&loader, "model.visual");
    }
    gdn_pool_->build_graphs();
    if (vision_model_)
      build_vision_graphs(model_options);

    const auto forward = [&, fused_gdn](
                           const ForwardInputs &in) -> ForwardOutput {
      const auto &gdn_in = gdn_pool_->inputs(
        in.input_ids.shape()[0], in.pack_type, in.attention->slots);
      std::vector<std::optional<forch::Tensor>> taps;
      const auto                                on_layer =
        drafter_ ? drafter_->context_taps(taps) : LayerHook{};
      forch::TensorList parts;
      auto              topk = std::visit(
        [&](auto *model) {
          auto hidden = model->model->language_model->forward(
            in, gdn_in, views_, fused_gdn, on_layer);
          if (drafter_)
            drafter_->write_context(
              taps, in.position_ids, *in.attention, parts);
          return model->lm_head->forward(
            select_output_hidden(hidden, in.output_indices));
        },
        model_);
      gdn_pool_->append_write_back(parts);
      forch::TensorList extra;
      if (!parts.empty())
        extra.push_back(fold_trackers(parts, "qwen35_wb"));
      return {std::move(topk), std::move(extra)};
    };

    struct VerifyBucket {
      int     graph_index;
      int64_t bucket;
      int64_t width;
    };
    std::vector<VerifyBucket> verify_buckets;
    for (size_t i = 0; i < buckets.size(); ++i) {
      const auto b = buckets[i];
      const auto d = drafter_ ? drafter_->plan().counts.at(i) : int64_t{0};
      if (d > 0) {
        const auto width = d + 1;
        build_graph(
          {bucket_name("qwen35_verify", b, buckets.size() > 1), b * width,
            width, decode_attention(), cache::PackType::SlotOrdered,
            engine::GraphKind::Verify, b},
          forward);
        verify_buckets.push_back(
          {static_cast<int>(graph_infos_.size()) - 1, b, width});
      } else {
        build_graph({bucket_name("qwen35_decode", b, buckets.size() > 1), b, 1,
                      decode_attention(), cache::PackType::SlotOrdered,
                      engine::GraphKind::Decode, b},
          forward);
      }
    }
    {
      auto prefill_attention = cache::AttentionType::Eager;
      if (cfg.optimization.fuse_attention) {
        if (config.head_dim == 64 || config.head_dim == 128
          || config.head_dim == 192 || config.head_dim == 256)
          prefill_attention = cache::AttentionType::TND;
        else if (full_layers)
          spdlog::warn("Qwen35 prefill uses eager full attention: unverified "
                       "head_dim={}",
            config.head_dim);
      }
      for (auto budget : budgets) {
        build_graph(
          {bucket_name("qwen35_prefill", budget, budgets.size() > 1), budget,
            fused_gdn ? 0 : 1, prefill_attention, cache::PackType::Compact},
          forward);
      }
    }
    if (drafter_)
      std::visit(
        [&](auto *model) {
          auto *embed = model->model->language_model->embed_tokens;
          for (const auto &vb : verify_buckets)
            drafter_->build_draft_graph(
              vb.graph_index, vb.bucket, vb.width, buckets.size() > 1,
              [embed](const forch::Tensor &ids) { return embed->forward(ids); },
              *model->lm_head);
        },
        model_);
    compile_and_load_graphs();
  }

  engine::DraftOutput propose(
    int graph_index, const std::vector<engine::SlotStep> &slots) override {
    if (!drafter_)
      throw std::logic_error("Qwen35Runner: draft is not configured");
    return drafter_->propose(graph_index, slots);
  }

  engine::AdmitResult admit_request(int64_t slot,
    const std::vector<int64_t>             &ids,
    std::vector<mm::MmFeatureSpec>          features) override {
    std::vector<cache::MultimodalContentHash> ranges;
    qwen_vision::RequestState                 state;
    if (!vision_model_) {
      if (!features.empty())
        throw engine::RequestRejected(
          "qwen3.5: image input requires a dense multimodal checkpoint");
    } else {
      state = qwen_vision::prepare_request(vision_model_->config,
        vision_graphs_.rbegin()->second.canvas, ids, features,
        prefix_reuse_enabled() ? &ranges : nullptr);
    }
    auto result = admit_with_prefix(slot, ids, std::move(features), ranges);
    if (vision_model_)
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
        const auto &config = vision_model_->config;
        const auto &vc     = config.vision_config;
        // Admission verifies that at least the largest canvas can fit.
        const auto [patch_budget, graph] =
          *vision_graphs_.lower_bound(f.pixel_shape[0]);
        const auto output_rows =
          patch_budget / (vc.spatial_merge_size * vc.spatial_merge_size);
        auto inputs =
          qwen_vision::vision_inputs(config, vision_model_->vision_encoder,
            std::move(pixels), f.pixel_shape, f.image_grid_thw, patch_budget);
        spdlog::debug("qwen3.5 vision: {} patches use canvas {}",
          f.pixel_shape[0], graph.canvas);
        auto outputs = run_graph(graph.id, inputs);
        for (size_t i = 0; i < outputs.size(); ++i)
          outputs[i] = outputs[i] | forch::to_host(backend_);
        auto read = [&](const std::string &name) {
          const auto &t = outputs.get(name);
          const auto *r = dynamic_cast<const forch::op::Runtime *>(t.get_op());
          if (!r || t.dtype() != forch::DType::FP32
            || t.shape()
              != std::vector<int64_t>{output_rows, config.hidden_size})
            throw std::runtime_error("qwen3.5: invalid vision output");
          const auto *ptr = reinterpret_cast<const float *>(r->get_data());
          return ptr;
        };
        const auto *pooler = read("pooler");
        encoded.assign(pooler, pooler + f.mm_length * config.hidden_size);
      }
  }

private:
  // Every active slot of the widest verify bucket may branch from a published
  // snapshot (one COW block) while all slots keep their resident block.
  static void require_speculative_gdn_blocks(
    const engine::EngineConfig &cfg, const dflash2::DraftPlan &draft) {
    const auto blocks = cfg.kv_cache.gdn_cache_blocks;
    int64_t    needed = 2 * cfg.decode_num_seqs();
    for (size_t i = 0; i < cfg.decode_seq_buckets.size(); ++i)
      needed = std::max(needed,
        cache::AlignedGDNSnapshotManager::min_speculative_blocks(
          cfg.decode_num_seqs(), cfg.decode_seq_buckets[i], draft.counts[i]));
    if (blocks < needed)
      throw std::invalid_argument(
        "dflash2: engine.kv_cache.gdn_cache_blocks must be at least "
        "max_i(decode_num_seqs + bucket[i] * (num_draft[i] + 1)) for "
        "zero-preemption speculative verification (need >= "
        + std::to_string(needed) + ", got " + std::to_string(blocks) + ")");
  }

  void feed_step_inputs(const engine::TokenBatch &batch,
    const std::vector<engine::SlotStep>          &slots,
    forch::TensorList                            &inputs) override {
    if (!vision_model_)
      return;
    const auto           hidden = vision_model_->config.hidden_size;
    std::vector<int64_t> positions(3 * batch.width), indices(batch.width, -1);
    std::vector<float>   data(batch.width * hidden);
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
              "qwen3.5: image not encoded before text step");
          indices[row + j] = row + j;
          std::copy_n(src.data() + (p - f.mm_offset) * hidden, hidden,
            data.data() + (row + j) * hidden);
        }
      }
    }
    for (int d = 0; d < 3; ++d)
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(positions.begin() + d * batch.width,
          positions.begin() + (d + 1) * batch.width),
        {batch.width})
          .set_name("mrope_" + std::to_string(d)));
    inputs.push_back(
      forch::op::load_from_vector(std::move(indices), {batch.width})
        .set_name("vis_indices"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(data), {batch.width, hidden})
        .set_name("pooler_updates"));
  }

  void build_vision_graphs(const nlohmann::json &options) {
    auto canvases = options.contains("vision_canvases")
      ? options.at("vision_canvases").get<std::vector<int64_t>>()
      : std::vector<int64_t>{qwen_vision::kVisionCanvas};
    const auto &vc       = vision_model_->config.vision_config;
    const auto  unit     = vc.patch_size * vc.spatial_merge_size;
    std::ranges::sort(canvases);
    if (canvases.empty()
      || std::adjacent_find(canvases.begin(), canvases.end()) != canvases.end())
      throw std::invalid_argument(
        "qwen3.5: vision_canvases must be nonempty and unique");
    for (auto canvas : canvases) {
      const auto side = canvas / vc.patch_size;
      if (canvas <= 0 || canvas % unit
        || side > std::numeric_limits<int64_t>::max() / side)
        throw std::invalid_argument(
          "qwen3.5: vision canvas must be a positive multiple of "
          "patch_size * spatial_merge_size with a valid patch budget");
      auto [outputs, inputs] =
        vision_model_->vision_graph_with_placeholders(canvas);
      auto name = bucket_name("qwen35_vision", canvas, canvases.size() > 1);
      auto id   = register_graph(forch::Graph(outputs).set_name(name));
      vision_graphs_.emplace(side * side, VisionGraph{canvas, id});
    }
  }

  void feed_caches(forch::TensorList &inputs) const override {
    for (const auto *kv : kv_caches_)
      kv->feed(inputs);
  }

  struct VisionGraph {
    int64_t canvas;
    GraphId id;
  };
  std::map<int64_t, VisionGraph> vision_graphs_; // Keyed by patch budget.
  qwen_vision::QwenVisionTower  *vision_model_ = nullptr;
  std::vector<qwen_vision::RequestState>                    states_;
  std::variant<Qwen35ForCausalLM *, Qwen35MoeForCausalLM *> model_;
  std::vector<cache::FullAttentionCache *>                  kv_caches_;
  std::vector<Qwen35CacheView>                              views_;
  GdnStatePool                                             *gdn_pool_ = nullptr;
  dflash2::Drafter                                         *drafter_  = nullptr;
};

} // namespace finer::models::qwen35
