#pragma once

/// @file gdn-state-pool.hpp
/// @brief GdnStatePool: Qwen3.5/3.8 recurrent state as a CacheParticipant.
///
/// Owns every GDN layer's state/conv pools, the shared GDNMetadata, the
/// optional snapshot block pool, and the device graphs that maintain them
/// (cold-admission slot reset and snapshot copy-on-write).

#include "../../cache/gdn-snapshot-manager/gdn-snapshot-manager.hpp"
#include "../../cache/gdn.hpp"
#include "../../engine/config.hpp"
#include "../common/graph-utils.hpp"
#include "../common/participant.hpp"

#include <forch/ops/const.hpp>
#include <forch/ops/input.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace finer::models::qwen35 {

class GdnStatePool final : public CacheParticipant {
public:
  struct Options {
    int64_t conv_kernel = 4;
    // Verify block width W >= 2, or 0 without speculative decoding.
    int64_t spec_width = 0;
    // Slot-ordered decode updates the state pool in place (model option).
    bool inplace_decode = false;
    bool scatter_nd     = false;
  };

  GdnStatePool(RunnerServices &services, const cache::SlotMap &slot_map,
    const engine::EngineConfig &cfg, const Options &opt)
      : services_(services), slots_(cfg.decode_num_seqs()),
        scatter_nd_(opt.scatter_nd),
        gdn_(slots_, opt.conv_kernel,
          {.block_state     = cfg.kv_cache.gdn_cache_blocks > 0,
            .spec_width     = opt.spec_width,
            .eager_prefill  = !cfg.optimization.fused_gdn_attention,
            .inplace_decode = opt.inplace_decode}) {
    if (cfg.kv_cache.gdn_cache_blocks > 0)
      snapshots_ = cache::make_gdn_snapshot_manager(slot_map,
        cfg.kv_cache.gdn_cache_blocks, cfg.kv_cache.eviction_policy,
        cfg.kv_cache.gdn_checkpoint_policy,
        cfg.kv_cache.gdn_checkpoint_interval);
  }

  /// One layer's pools, sized for this pool's storage; geometry.blocks is set.
  cache::GDNCache &add_layer(cache::GDNGeometry geometry,
    forch::DType state_dtype, const std::string &name) {
    geometry.slots  = slots_;
    geometry.blocks = storage_rows();
    auto layer      = std::make_shared<cache::GDNCache>(
      &services_.backend(), geometry, state_dtype, name);
    layer->init();
    layers_.push_back(layer.get());
    services_.own(std::move(layer));
    return *layers_.back();
  }

  /// After every layer: device graphs that maintain the pools.
  void build_graphs() {
    if (layers_.empty())
      return;
    auto row = forch::op::create_input({1}, forch::DType::INT64)
                 .set_name("reset_slot_id");
    forch::TensorList parts;
    for (auto *layer : layers_)
      layer->append_reset_updates(row, parts);
    reset_graph_ = services_.register_graph(
      forch::Graph({fold_trackers(parts, "slot_reset_tracker")})
        .set_name("qwen35_slot_reset"));
    if (!snapshots_ || !(gdn_.spec_width() > 0 || gdn_.inplace_decode()))
      return;
    auto src = forch::op::create_input({slots_}, forch::DType::INT64)
                 .set_name("gdn_cow_src");
    auto dst = forch::op::create_input({slots_}, forch::DType::INT64)
                 .set_name("gdn_cow_dst");
    parts.clear();
    for (auto *layer : layers_)
      layer->append_copy_updates(src, dst, parts, scatter_nd_);
    cow_graph_ = services_.register_graph(
      forch::Graph({fold_trackers(parts, "gdn_cow_tracker")})
        .set_name("qwen35_gdn_cow"));
  }

  const cache::GDNInputs &inputs(
    int64_t tq, cache::PackType pack, int64_t batch_slots = 0) {
    return gdn_.inputs(tq, pack, batch_slots);
  }
  /// Write-back trackers of the graph under construction.
  void append_write_back(forch::TensorList &parts) const {
    for (const auto *layer : layers_)
      layer->append_write_back(parts);
  }

  bool contains(const cache::BlockHash &hash) const {
    return snapshots_ && snapshots_->contains(hash);
  }
  cache::PageManager *page_manager() {
    return snapshots_ ? snapshots_->page_manager() : nullptr;
  }

  bool can_fit(const StepContext &ctx) const override {
    return !snapshots_ || !speculative(ctx)
      || snapshots_->can_reserve_speculative(ctx.batch.counts);
  }

  void prepare(const StepContext &ctx, forch::TensorList &inputs) override {
    if (snapshots_) {
      if (speculative(ctx)) {
        const auto bucket = static_cast<int64_t>(ctx.batch.active_slots.size());
        snapshots_->reserve_speculative(
          ctx.batch.counts, ctx.batch.width / bucket);
      } else {
        snapshots_->reserve();
      }
      const auto &read  = snapshots_->read_blocks();
      const auto &write = snapshots_->write_blocks();
      // In-place recurrence starts from the destination block, so a step that
      // branches from a published snapshot copies it first.
      if (in_place(ctx) && read != write)
        run_cow(read, write);
      gdn_.set_state_blocks(read, write);
      if (speculative(ctx))
        gdn_.set_spec_blocks(snapshots_->spec_blocks());
    }
    gdn_.feed(ctx.batch.counts, ctx.batch.width, ctx.pack, inputs,
      ctx.batch.active_slots);
  }

  void commit(
    const StepContext &ctx, const cache::SlotTokens &tokens) override {
    if (!snapshots_)
      return;
    if (speculative(ctx))
      snapshots_->commit_speculative(tokens);
    else
      snapshots_->commit(tokens);
  }

  void feed_pools(forch::TensorList &inputs) const override {
    for (const auto *layer : layers_)
      layer->feed(inputs);
  }

  PrefixChainFilter prefix_filter() const override {
    if (!snapshots_)
      return {};
    return [this](std::span<const cache::BlockHash> chain) {
      return snapshots_->contains(chain.back());
    };
  }

  void on_admit(int64_t slot, const AdmitInfo &info) override {
    if (snapshots_)
      snapshots_->admit(slot, info.prompt_tokens, info.hit, info.reusable);
    // A restored checkpoint (hit > 0) must not be zeroed.
    if (info.hit == 0 && reset_graph_)
      run_reset(snapshots_ ? snapshots_->read_blocks().at(slot) : slot);
  }

  void reset_slot(int64_t slot) override {
    if (snapshots_)
      snapshots_->reset_slot(slot);
  }

  bool can_reset_prefix_cache() const override {
    return !snapshots_ || snapshots_->can_reset_prefix_cache();
  }

  void reset_prefix_cache() override {
    if (snapshots_)
      snapshots_->reset_prefix_cache();
  }

  std::optional<int64_t> next_checkpoint(int64_t slot) const override {
    return snapshots_ ? snapshots_->next_checkpoint(slot) : std::nullopt;
  }

private:
  int64_t storage_rows() const {
    return snapshots_ ? snapshots_->storage_rows() : slots_;
  }
  // Slot-ordered graphs of a speculative runner (verify, and decode buckets
  // without drafts) keep one candidate block per verified row.
  bool speculative(const StepContext &ctx) const {
    return gdn_.spec_width() > 0 && ctx.pack == cache::PackType::SlotOrdered;
  }
  bool in_place(const StepContext &ctx) const {
    return speculative(ctx)
      || (gdn_.inplace_decode() && ctx.pack == cache::PackType::SlotOrdered);
  }

  void run_reset(int64_t row) {
    forch::TensorList inputs;
    feed_pools(inputs);
    inputs.push_back(forch::op::load_from_vector(std::vector<int64_t>{row}, {1})
        .set_name("reset_slot_id"));
    services_.run_graph(*reset_graph_, inputs);
  }

  void run_cow(
    const std::vector<int64_t> &read, const std::vector<int64_t> &write) {
    if (!cow_graph_)
      throw std::logic_error("qwen3.5: in-place GDN step without a COW graph");
    forch::TensorList inputs;
    feed_pools(inputs);
    // Unchanged slots copy dummy row 0 -> 0 so shared published snapshots are
    // never written.
    std::vector<int64_t> src(slots_, 0), dst(slots_, 0);
    for (int64_t sid = 0; sid < slots_; ++sid)
      if (read[sid] != write[sid]) {
        src[sid] = read[sid];
        dst[sid] = write[sid];
      }
    inputs.push_back(forch::op::load_from_vector(std::move(src), {slots_})
        .set_name("gdn_cow_src"));
    inputs.push_back(forch::op::load_from_vector(std::move(dst), {slots_})
        .set_name("gdn_cow_dst"));
    services_.run_graph(*cow_graph_, inputs);
  }

  RunnerServices                            &services_;
  int64_t                                    slots_;
  bool                                       scatter_nd_;
  cache::GDNMetadata                         gdn_;
  std::unique_ptr<cache::GDNSnapshotManager> snapshots_;
  std::vector<cache::GDNCache *>             layers_;
  std::optional<RunnerServices::GraphId>     reset_graph_;
  std::optional<RunnerServices::GraphId>     cow_graph_;
};

} // namespace finer::models::qwen35
