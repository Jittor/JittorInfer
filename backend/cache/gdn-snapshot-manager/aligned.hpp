#pragma once

#include "../page-manager/page-manager.hpp"
#include "base.hpp"
#include "policy.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace cache {

// Shared immutable snapshots backed by a PageManager, published only at
// completed KV-block boundaries. This implementation owns admission, block
// transitions, speculative verification reservation, and publication, while
// delegating checkpoint placement to a pluggable GDNCheckpointPolicy.
class AlignedGDNSnapshotManager : public GDNSnapshotManager {
public:
  /// Minimum allocatable blocks in PageManager (ID 0 is only a device guard
  /// row and is never allocated) so a bucket of `bucket` active slots verifying
  /// `num_draft` drafts can never exhaust the pool even when all `slots`
  /// resident read blocks (including idle slots) are distinct and every active
  /// slot simultaneously triggers snapshot COW:
  ///   slots (resident read_) + bucket * (num_draft + 1) (COW b0 + temp b1..d).
  /// When num_draft == 0 and bucket == slots, this equals the base `2 * slots`
  /// bound enforced by the constructor.
  static int64_t min_speculative_blocks(
    int64_t slots, int64_t bucket, int64_t num_draft) {
    return std::max(2 * slots, slots + bucket * (num_draft + 1));
  }

  AlignedGDNSnapshotManager(const SlotMap &kv, int64_t blocks,
    EvictionPolicy                       eviction,
    std::unique_ptr<GDNCheckpointPolicy> policy =
      std::make_unique<AlignedCheckpointPolicy>())
      : kv_(kv), policy_(std::move(policy)), requests_(kv.slots()) {
    if (!kv.paged() || !kv.prefix_caching() || kv.block_size() <= 0)
      throw std::invalid_argument(
        "GDNSnapshotManager: requires paged KV with prefix caching");
    if (!policy_)
      throw std::invalid_argument(
        "GDNSnapshotManager: checkpoint policy must not be null");
    if (kv.slots() > blocks / 2)
      throw std::invalid_argument(
        "GDNSnapshotManager: need at least 2 * slots blocks");
    pages_ = make_page_manager(blocks, eviction);
    read_.resize(kv.slots());
    for (auto &id : read_)
      id = *pages_->allocate();
    write_ = read_;
  }
  // PageManager reserves ID zero; device pools include that unused row.
  int64_t storage_rows() const override {
    return pages_->num_blocks() + 1;
  }
  const std::vector<int64_t> &read_blocks() const override {
    return read_;
  }
  const std::vector<int64_t> &write_blocks() const override {
    return write_;
  }
  bool contains(const BlockHash &hash) const override {
    return pages_->find(hash).has_value();
  }
  PageManager *page_manager() override {
    return pages_.get();
  }
  const PageManager *page_manager() const override {
    return pages_.get();
  }
  const GDNCheckpointPolicy &policy() const {
    return *policy_;
  }

  // Record admission after SlotMap::attach_prefix() resolved `hit`. If hit > 0,
  // acquires the published GDN snapshot at `*kv_.prefix_hash(slot)` and swaps
  // it in for the slot's private block. Zero hit requires device-side clearing.
  void admit(
    int64_t slot, int64_t prompt_tokens, int64_t hit, bool reusable) override {
    require_idle();
    auto &request = requests_.at(slot);
    if (request.admitted)
      throw std::logic_error("GDNSnapshotManager: slot is not free");
    if (hit < 0 || hit != kv_.positions().at(slot))
      throw std::logic_error(
        "GDNSnapshotManager: hit does not match KV position");
    if (hit > 0) {
      if (!reusable)
        throw std::logic_error(
          "GDNSnapshotManager: non-reusable request cannot attach hit");
      const auto hash  = kv_.prefix_hash(slot);
      const auto block = hash ? pages_->acquire(*hash) : std::nullopt;
      if (!block)
        throw std::logic_error("GDNSnapshotManager: snapshot disappeared");
      pages_->release(static_cast<BlockId>(read_[slot]));
      read_[slot] = write_[slot] = *block;
    }
    request = {true, reusable, prompt_tokens, hit};
  }

  // Report the next desired absolute endpoint without inspecting a token
  // budget. The scheduler may run shorter steps until it can reach this point.
  std::optional<int64_t> next_checkpoint(int64_t slot) const override {
    if (!requests_.at(slot).reusable)
      return {};
    const auto ctx = context(slot);
    if (ctx.position >= ctx.last_prefix_position())
      return {};
    const auto position = policy_->next_checkpoint(ctx);
    if (position
      && (*position <= ctx.position || *position > ctx.last_prefix_position()
        || *position % ctx.block_size != 0))
      throw std::logic_error("GDNSnapshotManager: invalid checkpoint position");
    return position;
  }

  void reserve() override {
    require_idle();
    // At most B source blocks and B destination blocks are pinned at once.
    // Published sources are immutable, even with a single remaining reader.
    step_start_          = kv_.positions();
    write_               = read_;
    pending_             = true;
    pending_speculative_ = false;
    for (size_t sid = 0; sid < read_.size(); ++sid)
      if (pages_->block(static_cast<BlockId>(read_[sid])).hash) {
        const auto next = pages_->allocate();
        if (!next) {
          cancel();
          throw std::logic_error(
            "GDNSnapshotManager: exhausted transition reserve");
        }
        write_[sid] = *next;
      }
  }

  bool can_reserve_speculative(
    const std::vector<int64_t> &counts) const override {
    if (counts.size() != read_.size())
      throw std::invalid_argument(
        "GDNSnapshotManager: speculative count mismatch");
    int64_t needed = 0;
    for (size_t sid = 0; sid < read_.size(); ++sid) {
      if (counts[sid] < 0)
        throw std::invalid_argument(
          "GDNSnapshotManager: negative speculative token count");
      if (counts[sid] == 0)
        continue;
      needed += counts[sid] - 1;
      if (pages_->block(static_cast<BlockId>(read_[sid])).hash)
        ++needed;
    }
    return needed <= pages_->free_blocks();
  }

  void reserve_speculative(
    const std::vector<int64_t> &counts, int64_t width) override {
    require_idle();
    if (counts.size() != read_.size() || width <= 0)
      throw std::invalid_argument(
        "GDNSnapshotManager: invalid speculative reserve");
    step_start_ = kv_.positions();
    write_      = read_;
    spec_blocks_.assign(read_.size(), {});
    pending_             = true;
    pending_speculative_ = true;
    for (size_t sid = 0; sid < read_.size(); ++sid) {
      const auto c = counts[sid];
      if (c < 0 || c > width) {
        cancel();
        throw std::invalid_argument(
          "GDNSnapshotManager: invalid speculative token count");
      }
      if (c == 0)
        continue;
      spec_blocks_[sid].reserve(static_cast<size_t>(c));
      if (pages_->block(static_cast<BlockId>(read_[sid])).hash) {
        const auto b0 = pages_->allocate();
        if (!b0) {
          cancel();
          throw std::logic_error(
            "GDNSnapshotManager: exhausted speculative block pool");
        }
        write_[sid] = *b0;
        spec_blocks_[sid].push_back(*b0);
      } else {
        spec_blocks_[sid].push_back(read_[sid]);
      }
      for (int64_t j = 1; j < c; ++j) {
        const auto bj = pages_->allocate();
        if (!bj) {
          cancel();
          throw std::logic_error(
            "GDNSnapshotManager: exhausted speculative block pool");
        }
        spec_blocks_[sid].push_back(*bj);
      }
    }
  }

  const std::vector<std::vector<int64_t>> &spec_blocks() const override {
    return spec_blocks_;
  }

  // Cancels only the GDN reservation, before device execution. KV reservation
  // belongs to SlotMap. Failed device execution is not rollback-safe.
  void cancel() override {
    if (!pending_)
      return;
    if (pending_speculative_) {
      for (size_t sid = 0; sid < read_.size(); ++sid) {
        auto &blocks = spec_blocks_[sid];
        for (size_t j = 0; j < blocks.size(); ++j)
          if (j != 0 || blocks[0] != read_[sid])
            pages_->release(static_cast<BlockId>(blocks[j]));
        blocks.clear();
      }
    } else {
      for (size_t sid = 0; sid < read_.size(); ++sid)
        if (write_[sid] != read_[sid])
          pages_->release(static_cast<BlockId>(write_[sid]));
    }
    write_               = read_;
    pending_             = false;
    pending_speculative_ = false;
  }

  // Called after successful graph execution AND SlotMap::commit. Policies
  // cannot publish padding, partial KV blocks, or ineligible requests.
  void commit(const SlotTokens &tokens) override {
    if (!pending_ || pending_speculative_ || tokens.size() != read_.size())
      throw std::logic_error(
        "GDNSnapshotManager: commit without matching reserve");
    for (size_t sid = 0; sid < read_.size(); ++sid)
      if (kv_.positions()[sid] - step_start_[sid]
        != static_cast<int64_t>(tokens[sid].size()))
        throw std::logic_error(
          "GDNSnapshotManager: KV commit does not match step");
    for (size_t sid = 0; sid < read_.size(); ++sid) {
      if (write_[sid] != read_[sid])
        pages_->release(static_cast<BlockId>(read_[sid]));
      read_[sid] = write_[sid];
      if (!requests_[sid].reusable || tokens[sid].empty())
        continue;
      const auto hash = kv_.prefix_hash(sid);
      if (hash && policy_->should_save(context(sid))) {
        // One cached copy is enough when two slots compute the same prefix.
        if (!pages_->find(*hash))
          pages_->publish(static_cast<BlockId>(read_[sid]), *hash);
        requests_[sid].last_snapshot_position = kv_.positions()[sid];
      }
    }
    pending_ = false;
  }

  void commit_speculative(const SlotTokens &tokens) override {
    if (!pending_ || !pending_speculative_ || tokens.size() != read_.size())
      throw std::logic_error(
        "GDNSnapshotManager: speculative commit without matching reserve");
    for (size_t sid = 0; sid < read_.size(); ++sid) {
      const auto n = static_cast<int64_t>(tokens[sid].size());
      if (kv_.positions()[sid] - step_start_[sid] != n)
        throw std::logic_error(
          "GDNSnapshotManager: KV commit does not match step");
      const auto &blocks = spec_blocks_[sid];
      if (blocks.empty()) {
        if (n != 0)
          throw std::logic_error(
            "GDNSnapshotManager: tokens committed to idle speculative slot");
      } else if (n < 1 || n > static_cast<int64_t>(blocks.size())) {
        throw std::logic_error(
          "GDNSnapshotManager: invalid speculative committed count");
      }
    }
    for (size_t sid = 0; sid < read_.size(); ++sid) {
      auto &blocks = spec_blocks_[sid];
      if (blocks.empty())
        continue;
      const auto n      = static_cast<int64_t>(tokens[sid].size());
      const auto winner = blocks[static_cast<size_t>(n - 1)];
      if (read_[sid] != blocks[0])
        pages_->release(static_cast<BlockId>(read_[sid]));
      // Publish any checkpoint boundary crossed during this speculative step
      // BEFORE releasing loser blocks so blocks[j] is still owned (ref_count 1)
      // and holds the exact GDN state at step_start_[sid] + j + 1. Since
      // n <= 8 < block_size, a step crosses at most one block/interval
      // boundary.
      if (requests_[sid].reusable) {
        if (const auto pub = kv_.last_published_block(sid)) {
          const auto &[pub_pos, pub_hash] = *pub;
          if (pub_pos > step_start_[sid] && pub_pos <= step_start_[sid] + n) {
            auto ctx     = context(sid);
            ctx.position = pub_pos;
            if (policy_->should_save(ctx)) {
              const auto j      = pub_pos - step_start_[sid] - 1;
              const auto ckpt_b = blocks[static_cast<size_t>(j)];
              if (!pages_->find(pub_hash))
                pages_->publish(static_cast<BlockId>(ckpt_b), pub_hash);
              requests_[sid].last_snapshot_position = pub_pos;
            }
          }
        }
      }
      for (size_t j = 0; j < blocks.size(); ++j)
        if (static_cast<int64_t>(j) != n - 1)
          pages_->release(static_cast<BlockId>(blocks[j]));
      read_[sid] = write_[sid] = winner;
      blocks.clear();
    }
    pending_             = false;
    pending_speculative_ = false;
  }

  // Releases only GDN's block and allocates a fresh private block; the caller
  // resets SlotMap separately. Private device contents are cleared on cold
  // admission.
  void reset_slot(int64_t slot) override {
    require_idle();
    auto &current = read_.at(slot);
    pages_->release(static_cast<BlockId>(current));
    current         = *pages_->allocate();
    write_[slot]    = current;
    requests_[slot] = {};
  }

  bool can_reset_prefix_cache() const override {
    return !pending_
      && std::none_of(requests_.begin(), requests_.end(),
        [](const Request &request) { return request.admitted; });
  }

  void reset_prefix_cache() override {
    if (!can_reset_prefix_cache())
      throw std::logic_error("GDNSnapshotManager: reset while in use");
    for (auto id : read_)
      pages_->release(static_cast<BlockId>(id));
    if (!pages_->reset_cache())
      throw std::logic_error(
        "GDNSnapshotManager: unexpected snapshot references");
    for (auto &id : read_)
      id = *pages_->allocate();
    write_ = read_;
  }

private:
  struct Request {
    bool    admitted               = false;
    bool    reusable               = false;
    int64_t prompt_tokens          = 0;
    int64_t last_snapshot_position = 0;
  };

  GDNSnapshotContext context(int64_t slot) const {
    const auto &request = requests_.at(slot);
    return {slot, kv_.positions().at(slot), request.prompt_tokens,
      kv_.block_size(), request.last_snapshot_position};
  }
  void require_idle() const {
    if (pending_)
      throw std::logic_error("GDNSnapshotManager: step already reserved");
  }

  const SlotMap                       &kv_;
  std::unique_ptr<GDNCheckpointPolicy> policy_;
  std::unique_ptr<PageManager>         pages_;
  std::vector<Request>              requests_;
  std::vector<int64_t>              read_, write_, step_start_;
  std::vector<std::vector<int64_t>> spec_blocks_;
  bool                              pending_             = false;
  bool                              pending_speculative_ = false;
};

} // namespace cache
