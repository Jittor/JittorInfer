#pragma once

/// @file drafter.hpp
/// @brief DFlash2 drafter for hybrid targets: the draft model, its sliding
/// window KV ring, per-layer draft KV pools and the draft proposal graphs.
///
/// As a CacheParticipant it keeps the ring in step with the target: target
/// graphs write the draft context of every consumed token, and a prefix is
/// reusable only while its trailing draft window is still cached.

#include "../../cache/full-attention.hpp"
#include "../../cache/slot-map.hpp"
#include "../../engine/config.hpp"
#include "../../engine/model-runner.hpp"
#include "../common/graph-utils.hpp"
#include "../common/lm-head.hpp"
#include "../common/participant.hpp"
#include "draft-kv-ring.hpp"
#include "model-dflash2.hpp"

#include <forch/huggingface/pretrained.hpp>
#include <forch/ops/input.hpp>
#include <forch/ops/runtime.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace finer::models::dflash2 {

/// Static draft shape of every decode bucket, known before any cache exists:
/// the target sizes its SlotMap padding and GDN pools from it.
struct DraftPlan {
  DFlash2Config config;
  // Drafts per decode bucket, aligned with decode_seq_buckets; 0 = plain.
  std::vector<int64_t> counts;
  int64_t              max_verify_width  = 0; // max(count + 1) over count > 0
  int64_t              max_verify_tokens = 0; // max(bucket * (count + 1))

  static DraftPlan load(const engine::EngineConfig &cfg) {
    const std::filesystem::path dir(cfg.draft.model);
    DraftPlan                   plan{
      DFlash2Config(nlohmann::json::parse(std::ifstream(dir / "config.json")))};
    if (plan.config.sliding_window <= 0)
      throw std::invalid_argument("dflash2: sliding_window must be positive");
    const auto &buckets = cfg.decode_seq_buckets;
    for (size_t i = 0; i < buckets.size(); ++i) {
      const auto d = cfg.draft.num_draft_for_bucket(i);
      if (d + 1 > plan.config.block_size)
        throw std::invalid_argument(
          "dflash2: num_draft exceeds block_size - 1");
      plan.counts.push_back(d);
      if (d > 0)
        plan.max_verify_width = std::max(plan.max_verify_width, d + 1);
      plan.max_verify_tokens =
        std::max(plan.max_verify_tokens, buckets[i] * (d + 1));
    }
    return plan;
  }
};

class Drafter final : public CacheParticipant {
public:
  Drafter(DraftPlan plan, const engine::EngineConfig &cfg,
    const cache::SlotMap &target_kv, int64_t target_hidden_size,
    int64_t target_vocab_size, RunnerServices &services)
      : plan_(std::move(plan)), services_(services), target_kv_(target_kv),
        block_size_(cfg.kv_cache.block_size) {
    if (cfg.n_model_layers > 0)
      throw std::invalid_argument("dflash2 requires every target layer");
    const auto &dc = plan_.config;
    if (dc.hidden_size != target_hidden_size
      || dc.vocab_size != target_vocab_size)
      throw std::invalid_argument("dflash2: draft does not match the target");
    // Register loader before model: weight tensors borrow the mmapped file.
    auto loader =
      std::make_shared<forch::huggingface::Pretrained>(cfg.draft.model);
    auto model = std::make_shared<DFlash2Model>(dc, cfg);
    model->load(loader.get(), "");
    draft_ = model.get();
    services_.own(std::move(loader));
    services_.own(std::move(model));

    DraftKVRingConfig ring_cfg;
    ring_cfg.slots           = cfg.decode_num_seqs();
    ring_cfg.window_tokens   = dc.sliding_window;
    ring_cfg.block_size      = block_size_;
    ring_cfg.num_pages       = cfg.draft.kv_pages;
    ring_cfg.padding_tokens  = std::max({cfg.prefill_graph_num_tokens(),
       cfg.decode_num_seqs(), plan_.max_verify_tokens});
    ring_cfg.eviction_policy = cfg.kv_cache.eviction_policy;
    ring_cfg.prefix_caching  = true;
    ring_                    = std::make_unique<DraftKVRing>(ring_cfg);
    for (size_t i = 0; i < draft_->layers->size(); ++i) {
      const cache::HeadGeometry geometry{
        (*draft_->layers)[i]->self_attn->num_key_value_heads, dc.head_dim};
      auto kv = std::make_shared<cache::FullAttentionCache>(
        cache::FullAttentionCache::Config{&services_.backend(),
          ring_->storage_rows(), geometry, geometry, forch::DType::BF16,
          "draft" + std::to_string(i)});
      kv->init();
      caches_.push_back(kv.get());
      services_.own(std::move(kv));
    }
    spdlog::info(
      "DFlash2 draft {} ({} layers, num_draft={}, policy={}, target layers {}, "
      "ring window={}, blocks/slot={}, pages={}, rows={})",
      cfg.draft.model, dc.num_hidden_layers,
      nlohmann::json(plan_.counts).dump(),
      cfg.draft.policy == engine::EngineConfig::DraftConfig::Policy::Strict
        ? "strict"
        : "rejection",
      nlohmann::json(dc.target_layer_ids).dump(), ring_->window_tokens(),
      ring_->window_blocks(), ring_->num_pages(), ring_->storage_rows());
  }

  const DraftPlan &plan() const {
    return plan_;
  }
  const DraftKVRing &ring() const {
    return *ring_;
  }
  cache::PageManager *page_manager() {
    return ring_->page_manager();
  }

  /// Records, in target_layer_ids order, the target hidden states the draft
  /// context is projected from; pass the hook to the target forward.
  LayerHook context_taps(
    std::vector<std::optional<forch::Tensor>> &taps) const {
    const auto &layers = plan_.config.target_layer_ids;
    taps.assign(layers.size(), std::nullopt);
    return [&layers, &taps](int64_t layer, const forch::Tensor &hidden) {
      for (size_t t = 0; t < layers.size(); ++t)
        if (layers[t] == layer)
          taps[t] = hidden;
    };
  }

  /// Draft context K/V of the target graph under construction.
  void write_context(const std::vector<std::optional<forch::Tensor>> &taps,
    const forch::Tensor          &position_ids,
    const cache::AttentionInputs &target_attn,
    forch::TensorList            &side_effects) {
    std::vector<forch::Tensor> tensors;
    for (const auto &tap : taps) {
      if (!tap)
        throw forch::exception("dflash2: tapped layer outside the target");
      tensors.push_back(*tap);
    }
    const auto &in =
      ring_->write_inputs(position_ids.shape()[0], target_attn.slots);
    draft_->write_context(tensors, position_ids, in, caches_, side_effects);
  }

  /// The draft graph paired with one Verify graph of `bucket` slots.
  template <class EmbedFn>
  void build_draft_graph(int verify_graph, int64_t bucket, int64_t width,
    bool multi, const EmbedFn &embed_tokens,
    const VocabParallelLMHead &lm_head) {
    const auto tq = bucket * width;
    auto       ids =
      forch::op::create_input({tq}, forch::DType::INT64).set_name("input_ids");
    auto pos = forch::op::create_input({tq}, forch::DType::INT64)
                 .set_name("position_ids");
    auto draft = draft_->propose(ids, embed_tokens(ids), pos,
      cache::AttentionType::PagedBSND, ring_->propose_inputs(tq, bucket),
      caches_, width, lm_head);
    draft.scores.set_name("draft_scores");
    draft.candidates.set_name("draft_candidates");
    graphs_[verify_graph] = {
      services_.register_graph(forch::Graph({draft.scores, draft.candidates})
          .set_name(bucket_name("dflash2_draft", bucket, multi))),
      width};
  }

  engine::DraftOutput propose(
    int graph_index, const std::vector<engine::SlotStep> &slots) {
    const auto it = graphs_.find(graph_index);
    if (it == graphs_.end())
      throw std::logic_error("DFlash2: draft needs a verify graph");
    const auto                        width = it->second.width;
    const auto                        n     = width - 1;
    std::vector<std::vector<int64_t>> blocks(slots.size());
    std::vector<engine::SlotStep>     plan(slots.size());
    for (size_t sid = 0; sid < slots.size(); ++sid) {
      if (slots[sid].tokens.empty())
        continue;
      blocks[sid].assign(width, plan_.config.mask_token_id);
      blocks[sid][0] = slots[sid].tokens[0];
      plan[sid]      = {slots[sid].start_position, blocks[sid]};
    }
    const auto batch  = services_.pack(graph_index, plan);
    auto       inputs = engine::token_inputs(batch);
    ring_->reserve(batch.counts, /*is_prefill=*/false);
    ring_->feed_propose(batch.counts, batch.width, plan_.config.is_causal,
      inputs, batch.active_slots);
    feed_pools(inputs);
    auto       outputs = services_.run_graph(it->second.id, inputs);
    auto      &backend = services_.backend();
    const auto scores_host =
      outputs.get("draft_scores") | forch::to_host(backend);
    const auto cand_host =
      outputs.get("draft_candidates") | forch::to_host(backend);
    auto raw = [](const forch::Tensor &tensor) {
      const auto *op =
        dynamic_cast<const forch::op::Runtime *>(tensor.get_op());
      if (!op)
        throw std::runtime_error("DFlash2: missing draft output");
      return op->get_data();
    };
    const auto *scores     = reinterpret_cast<const float *>(raw(scores_host));
    const auto *candidates = reinterpret_cast<const int64_t *>(raw(cand_host));
    const auto  k          = plan_.config.selector_top_k;
    engine::DraftOutput out{k, std::vector<std::vector<int64_t>>(slots.size()),
      std::vector<std::vector<float>>(slots.size())};
    for (size_t i = 0; i < batch.active_slots.size(); ++i) {
      const auto sid = static_cast<size_t>(batch.active_slots[i]);
      if (slots[sid].tokens.empty())
        continue;
      const auto first = static_cast<int64_t>(i) * n;
      out.candidates[sid].assign(
        candidates + first * k, candidates + (first + n) * k);
      out.scores[sid].assign(
        scores + first * k * k, scores + (first + n) * k * k);
      for (float score : out.scores[sid])
        if (!std::isfinite(score))
          throw std::runtime_error("DFlash2: nonfinite draft scores");
    }
    return out;
  }

  bool can_fit(const StepContext &ctx) const override {
    return ring_->can_fit(
      ctx.batch.counts, ctx.kind == engine::GraphKind::Prefill);
  }

  void prepare(const StepContext &ctx, forch::TensorList &inputs) override {
    ring_->reserve(ctx.batch.counts, ctx.kind == engine::GraphKind::Prefill);
    ring_->feed_write(ctx.batch.counts, ctx.batch.width, ctx.pack, inputs,
      ctx.batch.active_slots);
  }

  void commit(const StepContext &, const cache::SlotTokens &tokens) override {
    std::vector<int64_t> counts(tokens.size());
    for (size_t sid = 0; sid < tokens.size(); ++sid)
      counts[sid] = static_cast<int64_t>(tokens[sid].size());
    ring_->commit(counts, &target_kv_);
  }

  void feed_pools(forch::TensorList &inputs) const override {
    for (const auto *kv : caches_)
      kv->feed(inputs);
  }

  PrefixChainFilter prefix_filter() const override {
    return [this](std::span<const cache::BlockHash> chain) {
      return ring_->has_window(chain);
    };
  }

  void on_admit(int64_t slot, const AdmitInfo &info) override {
    if (info.hit > 0)
      ring_->attach_window(slot, info.chain, info.hit / block_size_);
    else
      ring_->admit_cold(slot);
  }

  void reset_slot(int64_t slot) override {
    ring_->reset_slot(slot);
  }

  bool can_reset_prefix_cache() const override {
    return ring_->can_reset_prefix_cache();
  }

  void reset_prefix_cache() override {
    ring_->reset_prefix_cache();
  }

private:
  struct DraftGraph {
    RunnerServices::GraphId id;
    int64_t                 width;
  };

  DraftPlan                                plan_;
  RunnerServices                          &services_;
  const cache::SlotMap                    &target_kv_;
  int64_t                                  block_size_;
  DFlash2Model                            *draft_ = nullptr;
  std::unique_ptr<DraftKVRing>             ring_;
  std::vector<cache::FullAttentionCache *> caches_;
  std::map<int, DraftGraph>                graphs_;
};

} // namespace finer::models::dflash2
