#pragma once

/// @file participant.hpp
/// @brief Per-slot state that joins CacheRunner's lifecycle next to SlotMap.
///
/// CacheRunner owns token addressing (SlotMap + AttentionMetadata). Any other
/// per-slot state — GDN recurrent pools, the DFlash2 draft KV ring, joint
/// prefix-cache bookkeeping — is a CacheParticipant. In every phase CacheRunner
/// handles the SlotMap first, then participants in registration order.

#include "../../cache/slot-map.hpp"
#include "../../engine/model-runner.hpp"

#include <forch/backend/forch-ge.hpp>
#include <forch/forch.hpp>
#include <forch/graph.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace finer::models {

struct StepContext {
  engine::GraphKind         kind;
  cache::PackType           pack;
  const engine::TokenBatch &batch;
};

/// Matched KV block hashes of a prompt prefix, oldest first. A filter accepts
/// reusing the prefix that ends at the last hash.
using PrefixChainFilter =
  std::function<bool(std::span<const cache::BlockHash> chain)>;

struct AdmitInfo {
  int64_t                           prompt_tokens = 0;
  int64_t                           hit           = 0; // Jointly reused tokens.
  bool                              reusable      = false;
  std::span<const cache::BlockHash> chain; // Every KV block the SlotMap found.
};

/// Runner facilities for participants that own auxiliary graphs or resources.
class RunnerServices {
public:
  using GraphId = size_t;

  virtual GraphId                       register_graph(forch::Graph graph) = 0;
  virtual forch::Backend::Graph::Output run_graph(
    GraphId id, const forch::TensorList &inputs) = 0;
  virtual forch::GEBackend  &backend()           = 0;
  virtual engine::TokenBatch pack(
    int graph_index, const std::vector<engine::SlotStep> &slots) const = 0;
  /// Kept alive until every graph is unloaded, released in reverse order.
  virtual void own(std::shared_ptr<void> resource) = 0;

protected:
  ~RunnerServices() = default;
};

class CacheParticipant {
public:
  virtual ~CacheParticipant() = default;

  /// Pure capacity probe of the exact plan.
  virtual bool can_fit(const StepContext &) const {
    return true;
  }
  /// Reserve this step's state and feed its per-step inputs.
  virtual void prepare(const StepContext &, forch::TensorList &inputs) {
    (void)inputs;
  }
  /// After the graph wrote the step; tokens are the committed prefix.
  virtual void commit(const StepContext &, const cache::SlotTokens &tokens) = 0;
  /// Persistent device pools read or written by every target graph.
  virtual void feed_pools(forch::TensorList &inputs) const {
    (void)inputs;
  }

  virtual PrefixChainFilter prefix_filter() const {
    return {};
  }
  virtual void on_admit(int64_t slot, const AdmitInfo &info) {
    (void)slot;
    (void)info;
  }
  virtual void reset_slot(int64_t slot) {
    (void)slot;
  }
  /// Prefix reset is refused unless every pool agrees, so it never leaves
  /// the pools partially reset.
  virtual bool can_reset_prefix_cache() const {
    return true;
  }
  virtual void                   reset_prefix_cache() {}
  virtual std::optional<int64_t> next_checkpoint(int64_t) const {
    return {};
  }
};

} // namespace finer::models
