#pragma once

/// @file joint-cache.hpp
/// @brief Three-pool joint eviction coordination and joint prefix hit/miss
/// statistics across Target KV, GDN snapshots, and optional Draft KV
/// PageManagers.
///
/// Whenever one pool evicts a cached block, dead/orphaned counterparts in the
/// other pools are immediately moved onto their PageManager::unused_ free lists
/// (via discard_unreferenced, never touching ref_count > 0 blocks) so future
/// allocations reclaim useless entries before evicting live reusable prefixes.

#include "page-manager/base.hpp"

#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cache {

struct JointPrefixStats {
  uint64_t queries              = 0;
  uint64_t kv_matched_blocks    = 0;
  uint64_t joint_hit_blocks     = 0;
  uint64_t gdn_downgrades       = 0;
  uint64_t draft_downgrades     = 0;
  uint64_t kv_evictions         = 0;
  uint64_t gdn_evictions        = 0;
  uint64_t draft_evictions      = 0;
  uint64_t joint_gdn_discards   = 0;
  uint64_t joint_draft_discards = 0;

  void record_admission(
    int64_t kv_blocks, int64_t kv_gdn_blocks, int64_t joint_blocks) {
    ++queries;
    kv_matched_blocks += static_cast<uint64_t>(kv_blocks);
    joint_hit_blocks += static_cast<uint64_t>(joint_blocks);
    if (kv_blocks > joint_blocks) {
      if (kv_gdn_blocks > joint_blocks)
        ++draft_downgrades;
      else
        ++gdn_downgrades;
    }
  }
};

class JointCacheCoordinator {
public:
  JointCacheCoordinator(
    PageManager *kv, PageManager *gdn, PageManager *draft = nullptr)
      : kv_(kv), gdn_(gdn), draft_(draft) {
    if (kv_)
      kv_->set_eviction_callback(
        [this](const BlockHash &h) { on_kv_evict(h); });
    if (gdn_)
      gdn_->set_eviction_callback(
        [this](const BlockHash &h) { on_gdn_evict(h); });
    if (draft_)
      draft_->set_eviction_callback(
        [this](const BlockHash &h) { on_draft_evict(h); });
  }

  ~JointCacheCoordinator() {
    if (kv_)
      kv_->set_eviction_callback({});
    if (gdn_)
      gdn_->set_eviction_callback({});
    if (draft_)
      draft_->set_eviction_callback({});
  }

  JointCacheCoordinator(const JointCacheCoordinator &)            = delete;
  JointCacheCoordinator &operator=(const JointCacheCoordinator &) = delete;

  /// Register a published GDN checkpoint and its trailing draft window hashes.
  void register_checkpoint(
    const BlockHash &ckpt_hash, std::span<const BlockHash> window_hashes) {
    if (auto it = ckpt_to_window_.find(ckpt_hash);
      it != ckpt_to_window_.end()) {
      for (const auto &wh : it->second) {
        auto rev = block_to_ckpts_.find(wh);
        if (rev != block_to_ckpts_.end()) {
          rev->second.erase(ckpt_hash);
          if (rev->second.empty())
            block_to_ckpts_.erase(rev);
        }
      }
      ckpt_to_window_.erase(it);
    }
    if (window_hashes.empty())
      return;
    std::vector<BlockHash> win(window_hashes.begin(), window_hashes.end());
    for (const auto &wh : win)
      block_to_ckpts_[wh].insert(ckpt_hash);
    ckpt_to_window_.emplace(ckpt_hash, std::move(win));
  }

  void record_admission(
    int64_t kv_blocks, int64_t kv_gdn_blocks, int64_t joint_blocks) {
    stats_.record_admission(kv_blocks, kv_gdn_blocks, joint_blocks);
  }

  /// Clear checkpoint-to-window tracking maps on reset_prefix_cache().
  void clear_mappings() {
    ckpt_to_window_.clear();
    block_to_ckpts_.clear();
  }

  JointPrefixStats stats() const {
    auto out            = stats_;
    out.kv_evictions    = kv_ ? kv_->evictions() : 0;
    out.gdn_evictions   = gdn_ ? gdn_->evictions() : 0;
    out.draft_evictions = draft_ ? draft_->evictions() : 0;
    return out;
  }

  size_t registered_checkpoints() const {
    return ckpt_to_window_.size();
  }

private:
  void unregister_and_prune_window(const BlockHash &ckpt_hash, bool discard_gdn,
    const BlockHash *already_evicted_draft = nullptr) {
    if (discard_gdn && gdn_)
      stats_.joint_gdn_discards +=
        static_cast<uint64_t>(gdn_->discard_unreferenced(ckpt_hash));
    auto it = ckpt_to_window_.find(ckpt_hash);
    if (it == ckpt_to_window_.end())
      return;
    auto window = std::move(it->second);
    ckpt_to_window_.erase(it);
    for (const auto &wh : window) {
      auto rev = block_to_ckpts_.find(wh);
      if (rev == block_to_ckpts_.end())
        continue;
      rev->second.erase(ckpt_hash);
      if (rev->second.empty()) {
        block_to_ckpts_.erase(rev);
        if (draft_ && (!already_evicted_draft || wh != *already_evicted_draft))
          stats_.joint_draft_discards +=
            static_cast<uint64_t>(draft_->discard_unreferenced(wh));
      }
    }
  }

  void on_kv_evict(const BlockHash &h) {
    // Discard any dead GDN checkpoint at h itself (and its window).
    if (ckpt_to_window_.contains(h))
      unregister_and_prune_window(h, /*discard_gdn=*/true);
    else if (gdn_)
      stats_.joint_gdn_discards +=
        static_cast<uint64_t>(gdn_->discard_unreferenced(h));
    // Discard any registered checkpoint whose draft window includes h.
    // Checkpoints more than 16 blocks downstream of h (outside the 2048-token
    // draft window) are left to natural LRU eviction by design.
    if (auto rev = block_to_ckpts_.find(h); rev != block_to_ckpts_.end()) {
      std::vector<BlockHash> ckpts(rev->second.begin(), rev->second.end());
      for (const auto &c : ckpts)
        unregister_and_prune_window(c, /*discard_gdn=*/true);
    }
    // Discard h itself from Draft KV if it was an unassociated block.
    if (draft_)
      stats_.joint_draft_discards +=
        static_cast<uint64_t>(draft_->discard_unreferenced(h));
  }

  void on_gdn_evict(const BlockHash &ckpt_hash) {
    unregister_and_prune_window(ckpt_hash, /*discard_gdn=*/false);
  }

  void on_draft_evict(const BlockHash &wh) {
    if (auto rev = block_to_ckpts_.find(wh); rev != block_to_ckpts_.end()) {
      std::vector<BlockHash> ckpts(rev->second.begin(), rev->second.end());
      for (const auto &c : ckpts)
        unregister_and_prune_window(
          c, /*discard_gdn=*/true, /*already_evicted_draft=*/&wh);
    }
  }

  PageManager     *kv_    = nullptr;
  PageManager     *gdn_   = nullptr;
  PageManager     *draft_ = nullptr;
  JointPrefixStats stats_;
  std::unordered_map<BlockHash, std::vector<BlockHash>, BlockHashDigest>
    ckpt_to_window_;
  std::unordered_map<BlockHash, std::unordered_set<BlockHash, BlockHashDigest>,
    BlockHashDigest>
    block_to_ckpts_;
};

} // namespace cache
