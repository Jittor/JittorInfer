#pragma once

#include "../slot-map.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace cache {

// Runner-facing host interface shared by every GDN layer. Implementations own
// snapshot placement, request state and storage; device tensors stay in caches.
// Calls are serialized. Returned block mappings remain valid until mutation.
class GDNSnapshotManager {
public:
  virtual ~GDNSnapshotManager()                             = default;
  GDNSnapshotManager(const GDNSnapshotManager &)            = delete;
  GDNSnapshotManager &operator=(const GDNSnapshotManager &) = delete;

  virtual int64_t                     storage_rows() const                  = 0;
  virtual const std::vector<int64_t> &read_blocks() const                   = 0;
  virtual const std::vector<int64_t> &write_blocks() const                  = 0;
  virtual bool                        contains(const BlockHash &hash) const = 0;

  virtual PageManager *page_manager() {
    return nullptr;
  }
  virtual const PageManager *page_manager() const {
    return nullptr;
  }

  // Record a slot's admission after SlotMap::attach_prefix() has already
  // resolved `hit` (which must equal kv.positions()[slot]). If `hit > 0`,
  // acquires the published snapshot at `*kv.prefix_hash(slot)` and swaps it
  // in for the slot's private block. A zero hit requires the caller to clear
  // the slot's private device state.
  virtual void admit(
    int64_t slot, int64_t prompt_tokens, int64_t hit, bool reusable) = 0;

  // Pure scheduling hint: a future absolute position before the prompt's
  // last token, or no requested stop. Do not inspect or consume a budget.
  virtual std::optional<int64_t> next_checkpoint(int64_t slot) const = 0;

  // Prepare source/destination mappings after KV reservation. Writes must not
  // modify shared snapshots. cancel() abandons only the GDN reservation before
  // execution; commit() follows successful device execution and KV commit.
  virtual void reserve()                        = 0;
  virtual void cancel()                         = 0;
  virtual void commit(const SlotTokens &tokens) = 0;

  // Speculative multi-block reservation in the same unified pool: each active
  // slot allocates c - 1 additional blocks (plus 1 COW block if its current
  // block is a published snapshot). commit_speculative() keeps the winner and
  // releases all losing blocks, publishing the winner on a KV block boundary.
  virtual bool can_reserve_speculative(
    const std::vector<int64_t> &counts) const = 0;
  virtual void reserve_speculative(
    const std::vector<int64_t> &counts, int64_t width)                 = 0;
  virtual const std::vector<std::vector<int64_t>> &spec_blocks() const = 0;
  virtual void commit_speculative(const SlotTokens &tokens)            = 0;

  // Release only GDN's block references (caller resets SlotMap separately).
  // Prefix reset succeeds only when no request or prepared step still depends
  // on the cached state.
  virtual void reset_slot(int64_t slot) = 0;
  // Refused while any request or prepared step still depends on the state.
  virtual bool can_reset_prefix_cache() const = 0;
  virtual void reset_prefix_cache()           = 0;

protected:
  GDNSnapshotManager() = default;
};

} // namespace cache
