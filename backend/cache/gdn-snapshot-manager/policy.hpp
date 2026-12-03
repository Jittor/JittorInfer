#pragma once

/// @file policy.hpp
/// @brief Pluggable checkpoint placement policies for GDN prefix snapshots.
///
/// Placement policies decide *where* prefill should align and *whether* a
/// completed KV-block boundary should be persisted as a reusable GDN snapshot.
/// Lifecycle, COW, speculative block tracking, and PageManager storage remain
/// in AlignedGDNSnapshotManager.

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace cache {

// Logical-position inputs to a checkpoint placement policy; never exposes
// tensors, hashes, or block ownership. `position` is committed;
// `last_snapshot_position` includes any prefix-cache hit attached at admission.
struct GDNSnapshotContext {
  int64_t slot;
  int64_t position;
  int64_t prompt_tokens;
  int64_t block_size;
  int64_t last_snapshot_position;

  int64_t last_prefix_position() const {
    return prompt_tokens ? (prompt_tokens - 1) / block_size * block_size : 0;
  }
};

// Pure strategy interface for block-aligned GDN snapshot placement.
class GDNCheckpointPolicy {
public:
  virtual ~GDNCheckpointPolicy() = default;

  // Optional future KV-aligned prefill stop position in
  // (ctx.position, ctx.last_prefix_position()]. Pure query: repeated calls must
  // not mutate state. Returning std::nullopt lets prefill run without forced
  // alignment.
  virtual std::optional<int64_t> next_checkpoint(
    const GDNSnapshotContext &ctx) const = 0;

  // Invoked only at a completed, hashable KV-block boundary (ctx.position > 0,
  // ctx.position % ctx.block_size == 0) after nonempty execution.
  virtual bool should_save(const GDNSnapshotContext &ctx) const = 0;
};

// Default legacy strategy: align prefill to the prompt's last complete KV
// boundary (retaining >= 1 suffix token for logits) and persist every completed
// KV boundary reached during prefill, decode, or speculative verification.
class AlignedCheckpointPolicy final : public GDNCheckpointPolicy {
public:
  std::optional<int64_t> next_checkpoint(
    const GDNSnapshotContext &ctx) const override {
    return ctx.last_prefix_position();
  }
  bool should_save(const GDNSnapshotContext &) const override {
    return true;
  }
};

// Fixed token-interval strategy: align prefill to multiples of `interval` and
// persist only completed KV boundaries that are multiples of `interval`.
class IntervalCheckpointPolicy final : public GDNCheckpointPolicy {
public:
  explicit IntervalCheckpointPolicy(int64_t interval) : interval_(interval) {
    if (interval_ <= 0)
      throw std::invalid_argument(
        "IntervalCheckpointPolicy: interval must be positive");
  }

  int64_t interval() const {
    return interval_;
  }

  std::optional<int64_t> next_checkpoint(
    const GDNSnapshotContext &ctx) const override {
    const int64_t next = (ctx.position / interval_ + 1) * interval_;
    return next <= ctx.last_prefix_position() ? std::optional<int64_t>{next}
                                              : std::nullopt;
  }
  bool should_save(const GDNSnapshotContext &ctx) const override {
    return ctx.position > 0 && ctx.position % interval_ == 0;
  }

private:
  int64_t interval_;
};

// Prompt-end strategy: persist at most one GDN snapshot per request at its
// prompt's last complete KV block boundary (`last_prefix_position()`).
// Intermediate chunked-prefill boundaries and decode/speculative boundaries
// past the prompt are not persisted, bounding GDN pool usage to O(1) block per
// request regardless of context length.
class PromptEndCheckpointPolicy final : public GDNCheckpointPolicy {
public:
  std::optional<int64_t> next_checkpoint(
    const GDNSnapshotContext &ctx) const override {
    return ctx.last_prefix_position();
  }
  bool should_save(const GDNSnapshotContext &ctx) const override {
    return ctx.position > 0 && ctx.position == ctx.last_prefix_position();
  }
};

// Built-in checkpoint placement strategies selectable via config or factory.
enum class GDNSnapshotPolicy {
  Aligned,
  Interval,
  PromptEnd,
};

inline std::string_view gdn_snapshot_policy_name(GDNSnapshotPolicy policy) {
  switch (policy) {
  case GDNSnapshotPolicy::Aligned:
    return "aligned";
  case GDNSnapshotPolicy::Interval:
    return "interval";
  case GDNSnapshotPolicy::PromptEnd:
    return "prompt_end";
  }
  return "unknown";
}

inline std::unique_ptr<GDNCheckpointPolicy> make_gdn_checkpoint_policy(
  GDNSnapshotPolicy policy, int64_t block_size, int64_t checkpoint_interval = 0) {
  if (block_size <= 0)
    throw std::invalid_argument(
      "GDNCheckpointPolicy: block_size must be positive");
  switch (policy) {
  case GDNSnapshotPolicy::Aligned:
    if (checkpoint_interval != 0)
      throw std::invalid_argument(
        "GDNCheckpointPolicy: aligned policy does not accept "
        "checkpoint_interval (use GDNSnapshotPolicy::Interval)");
    return std::make_unique<AlignedCheckpointPolicy>();
  case GDNSnapshotPolicy::Interval:
    if (checkpoint_interval <= 0 || checkpoint_interval % block_size != 0)
      throw std::invalid_argument(
        "GDNCheckpointPolicy: interval policy requires a positive "
        "checkpoint_interval that is a multiple of KV block_size");
    return std::make_unique<IntervalCheckpointPolicy>(checkpoint_interval);
  case GDNSnapshotPolicy::PromptEnd:
    if (checkpoint_interval != 0)
      throw std::invalid_argument(
        "GDNCheckpointPolicy: prompt_end policy does not accept "
        "checkpoint_interval");
    return std::make_unique<PromptEndCheckpointPolicy>();
  }
  throw std::invalid_argument("unknown GDN snapshot policy");
}

} // namespace cache
