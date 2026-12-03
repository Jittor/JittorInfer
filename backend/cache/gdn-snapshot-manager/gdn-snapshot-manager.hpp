#pragma once

#include "aligned.hpp"
#include "policy.hpp"

#include <memory>
#include <stdexcept>

namespace cache {

// Construct a block-aligned GDN snapshot manager with a custom checkpoint
// placement strategy (independent of PageManager's eviction policy).
inline std::unique_ptr<GDNSnapshotManager> make_gdn_snapshot_manager(
  const SlotMap &kv, int64_t blocks, EvictionPolicy eviction,
  std::unique_ptr<GDNCheckpointPolicy> policy) {
  return std::make_unique<AlignedGDNSnapshotManager>(
    kv, blocks, eviction, std::move(policy));
}

// Construct a block-aligned GDN snapshot manager from a built-in policy enum.
inline std::unique_ptr<GDNSnapshotManager> make_gdn_snapshot_manager(
  const SlotMap &kv, int64_t blocks, EvictionPolicy eviction,
  GDNSnapshotPolicy policy              = GDNSnapshotPolicy::Aligned,
  int64_t           checkpoint_interval = 0) {
  return make_gdn_snapshot_manager(kv, blocks, eviction,
    make_gdn_checkpoint_policy(policy, kv.block_size(), checkpoint_interval));
}

} // namespace cache
