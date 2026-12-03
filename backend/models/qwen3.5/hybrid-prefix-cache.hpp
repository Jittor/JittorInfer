#pragma once

/// @file hybrid-prefix-cache.hpp
/// @brief Joint prefix-cache bookkeeping of the hybrid target: eviction
/// coordination across the KV pool, GDN snapshots and the optional draft ring,
/// checkpoint-to-draft-window registration, and [prefix] hit statistics.
///
/// Register it after every pool it observes: its commit() reads what the KV
/// pool, GDN snapshots and draft ring published in the same step.

#include "../../cache/joint-cache.hpp"
#include "../../cache/slot-map.hpp"
#include "../common/participant.hpp"
#include "../dflash2/drafter.hpp"
#include "gdn-state-pool.hpp"

#include <spdlog/spdlog.h>

#include <cstdint>

namespace finer::models::qwen35 {

class HybridPrefixCache final : public CacheParticipant {
public:
  HybridPrefixCache(
    cache::SlotMap &kv, GdnStatePool &gdn, dflash2::Drafter *drafter)
      : kv_(kv), gdn_(gdn), drafter_(drafter),
        joint_(kv.page_manager(), gdn.page_manager(),
          drafter ? drafter->page_manager() : nullptr) {}

  cache::JointPrefixStats stats() const {
    return joint_.stats();
  }

  // A GDN checkpoint published at a block boundary stays reusable only with
  // its draft window: record the pairing so eviction of either side frees the
  // other.
  void commit(const StepContext &, const cache::SlotTokens &tokens) override {
    if (!drafter_)
      return;
    const auto block = kv_.block_size();
    for (int64_t sid = 0; sid < kv_.slots(); ++sid) {
      const auto count = static_cast<int64_t>(tokens[sid].size());
      if (!count)
        continue;
      const auto end = kv_.positions()[sid];
      for (auto lb = (end - count) / block; lb < end / block; ++lb) {
        const auto hash = kv_.block_hash(sid, lb);
        if (!hash || !gdn_.contains(*hash))
          continue;
        const auto window =
          drafter_->ring().window_hashes(sid, (lb + 1) * block);
        if (!window.empty())
          joint_.register_checkpoint(*hash, window);
      }
    }
  }

  void on_admit(int64_t slot, const AdmitInfo &info) override {
    if (!info.reusable)
      return;
    const auto kv_blocks  = static_cast<int64_t>(info.chain.size());
    int64_t    gdn_blocks = 0;
    for (auto i = kv_blocks; i > 0; --i)
      if (gdn_.contains(info.chain[i - 1])) {
        gdn_blocks = i;
        break;
      }
    const auto joint_blocks = info.hit / kv_.block_size();
    joint_.record_admission(kv_blocks, gdn_blocks, joint_blocks);
    const auto s = joint_.stats();
    spdlog::debug("[prefix] query={} slot={} kv_blocks={} kv_gdn_blocks={} "
                  "joint_blocks={} hit_tokens={}",
      s.queries, slot, kv_blocks, gdn_blocks, joint_blocks, info.hit);
    const bool first_hit = joint_blocks > 0 && !logged_first_hit_;
    logged_first_hit_ |= first_hit;
    if (first_hit || s.queries % 32 == 0)
      log_summary(s);
  }

  void reset_prefix_cache() override {
    const auto s = joint_.stats();
    if (s.queries > last_logged_queries_)
      log_summary(s);
    joint_.clear_mappings();
  }

private:
  void log_summary(const cache::JointPrefixStats &s) {
    last_logged_queries_ = s.queries;
    const double ratio   = s.kv_matched_blocks
        ? 100.0 * double(s.joint_hit_blocks) / double(s.kv_matched_blocks)
        : 0.0;
    spdlog::info(
      "[prefix] queries={} kv_blocks={} joint_blocks={} joint_ratio={:.1f}% "
      "gdn_downgrades={} draft_downgrades={} evictions(kv/gdn/draft)={}/{}/{} "
      "discards(gdn/draft)={}/{}",
      s.queries, s.kv_matched_blocks, s.joint_hit_blocks, ratio,
      s.gdn_downgrades, s.draft_downgrades, s.kv_evictions, s.gdn_evictions,
      s.draft_evictions, s.joint_gdn_discards, s.joint_draft_discards);
  }

  const cache::SlotMap        &kv_;
  GdnStatePool                &gdn_;
  dflash2::Drafter            *drafter_;
  cache::JointCacheCoordinator joint_;
  uint64_t                     last_logged_queries_ = 0;
  bool                         logged_first_hit_    = false;
};

} // namespace finer::models::qwen35
