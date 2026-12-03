#pragma once

/// CacheRunner: the execution lifecycle shared by every GE model runner.
///
/// One SlotMap addresses all token pools of the model; one AttentionMetadata
/// supplies per-step inputs to every layer. Other per-slot state registers as
/// a CacheParticipant (participant.hpp) so CacheRunner stays model-agnostic.
///
/// Step order: pack -> can_fit -> reserve -> feed -> run -> commit. Pages are
/// reserved before masks and tables are generated because they read the
/// physical mapping; commit publishes prefix blocks only after the graph has
/// written them. step() commits immediately; verify() commits in accept(),
/// once the scheduler knows how many verified rows survive.

#include "../../cache/attention-metadata.hpp"
#include "../../engine/config.hpp"
#include "../../engine/model-runner.hpp"
#include "../../utils/graph-io.hpp"
#include "graph-utils.hpp"
#include "participant.hpp"

#include <forch/backend/forch-ge.hpp>
#include <forch/graph.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/function.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/input.hpp>
#include <forch/ops/topk.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace finer::models {

/// Graph-time arguments every model forward receives.
struct ForwardInputs {
  forch::Tensor                 input_ids;    // INT64 [T]
  forch::Tensor                 position_ids; // INT64 [T]
  cache::AttentionType          attention_type;
  cache::PackType               pack_type = cache::PackType::Compact;
  const cache::AttentionInputs *attention = nullptr;
  /// Optional INT64 [B] row indices to gather before lm_head on wide compact
  /// prefill graphs (T > B), avoiding [T, vocab] projection and TopK.
  std::optional<forch::Tensor> output_indices;
};

/// Gather only the rows needed by lm_head when `output_indices` is set.
inline forch::Tensor select_output_hidden(const forch::Tensor &hidden,
  const std::optional<forch::Tensor>                          &output_indices) {
  return output_indices ? forch::op::index_select(0)(hidden, *output_indices)
                        : hidden;
}

/// Optional return type for model forwards that attach side-effect trackers
/// (e.g. GDN write-back or draft context scatters) alongside TopK logits.
struct ForwardOutput {
  forch::op::TopKOutputs topk;
  forch::TensorList      extra_outputs;
};

class CacheRunner : public engine::ModelRunner {
public:
  bool can_run(int                       graph_index,
    const std::vector<engine::SlotStep> &slots) const override {
    const auto batch = pack(graph_index, slots);
    if (!slot_map_->can_fit(batch.counts))
      return false;
    const auto ctx = context(graph_index, batch);
    for (const auto *p : participants_)
      if (!p->can_fit(ctx))
        return false;
    return true;
  }

  engine::AdmitResult admit_request(int64_t slot,
    const std::vector<int64_t>             &prompt_ids,
    std::vector<mm::MmFeatureSpec>          mm_features) override {
    return admit_with_prefix(slot, prompt_ids, std::move(mm_features), {});
  }

  engine::StepOutput step(
    int graph_index, const std::vector<engine::SlotStep> &slots) override {
    auto [batch, out] = execute(graph_index, slots, /*all_rows=*/false);
    cache::SlotTokens tokens(slots.size());
    for (size_t sid = 0; sid < slots.size(); ++sid)
      tokens[sid] = slots[sid].tokens;
    commit_step(context(graph_index, batch), tokens);
    return out;
  }

  engine::StepOutput verify(
    int graph_index, const std::vector<engine::SlotStep> &slots) override {
    if (graph_infos_.at(graph_index).kind != engine::GraphKind::Verify)
      throw std::logic_error("runner: verify needs a Verify graph");
    auto [batch, out] = execute(graph_index, slots, /*all_rows=*/true);
    pending_verify_.graph_index = graph_index;
    pending_verify_.batch       = std::move(batch);
    pending_verify_.tokens.resize(slots.size());
    for (size_t sid = 0; sid < slots.size(); ++sid)
      pending_verify_.tokens[sid].assign(
        slots[sid].tokens.begin(), slots[sid].tokens.end());
    awaiting_accept_ = true;
    return out;
  }

  void accept(const std::vector<int64_t> &committed) override {
    if (!awaiting_accept_)
      throw std::logic_error("runner: accept without pending verification");
    const auto &pending = pending_verify_.tokens;
    if (committed.size() != pending.size())
      throw std::invalid_argument("runner: committed count mismatch");
    cache::SlotTokens tokens(pending.size());
    for (size_t sid = 0; sid < pending.size(); ++sid) {
      if (pending[sid].empty())
        continue;
      if (committed[sid] < 1
        || committed[sid] > static_cast<int64_t>(pending[sid].size()))
        throw std::invalid_argument("runner: invalid committed rows");
      tokens[sid] = std::span<const int64_t>(pending[sid])
                      .first(static_cast<size_t>(committed[sid]));
    }
    awaiting_accept_ = false;
    commit_step(
      context(pending_verify_.graph_index, pending_verify_.batch), tokens);
  }

  void reset_slot(int64_t slot) override {
    if (awaiting_accept_)
      throw std::logic_error("runner: reset before accepting verification");
    slot_map_->reset_slot(slot);
    for (auto *p : participants_)
      p->reset_slot(slot);
    clear_request_state(slot);
  }

  cache::KVCacheInfo kv_cache_info() const override {
    return slot_map_->info();
  }
  bool reset_prefix_cache() override {
    if (slot_map_->info().usage > 0)
      return false;
    for (const auto *p : participants_)
      if (!p->can_reset_prefix_cache())
        return false;
    if (!slot_map_->reset_prefix_cache())
      return false;
    for (auto *p : participants_)
      p->reset_prefix_cache();
    return true;
  }
  std::optional<int64_t> next_checkpoint(int64_t slot) const override {
    std::optional<int64_t> earliest;
    for (const auto *p : participants_)
      if (const auto pos = p->next_checkpoint(slot))
        if (!earliest || *pos < *earliest)
          earliest = pos;
    return earliest;
  }

protected:
  CacheRunner(const engine::EngineConfig &cfg)
      : ModelRunner(cfg.decode_num_seqs()),
        device_(forch::AscendDevice::from_env()),
        backend_(device_, cfg.ge_options()), cfg_(cfg), services_(*this) {}

  /// Participants run after the SlotMap, in registration order, in every phase.
  void register_participant(CacheParticipant &participant) {
    participants_.push_back(&participant);
  }
  RunnerServices &services() {
    return services_;
  }

  bool prefix_reuse_enabled() const {
    return reuses_prefix_;
  }
  cache::SlotMap &slot_map() {
    return *slot_map_;
  }
  const cache::SlotMap &slot_map() const {
    return *slot_map_;
  }

  engine::AdmitResult admit_with_prefix(int64_t   slot,
    const std::vector<int64_t>                   &prompt_ids,
    std::vector<mm::MmFeatureSpec>                features,
    std::span<const cache::MultimodalContentHash> ranges) {
    // Every non-token input needs an identity to reuse or publish a prefix.
    const bool reusable = reuses_prefix_ && ranges.size() == features.size();
    auto       result =
      ModelRunner::admit_request(slot, prompt_ids, std::move(features));
    std::vector<cache::BlockHash> chain;
    if (reusable) {
      std::vector<PrefixChainFilter> filters;
      for (const auto *p : participants_)
        if (auto f = p->prefix_filter())
          filters.push_back(std::move(f));
      result.cache_hint_len = slot_map_->attach_prefix(
        slot, prompt_ids,
        [&](const cache::BlockHash &hash) {
          chain.push_back(hash);
          return std::all_of(filters.begin(), filters.end(),
            [&](const auto &f) { return f(chain); });
        },
        ranges);
    }
    const AdmitInfo info{static_cast<int64_t>(prompt_ids.size()),
      result.cache_hint_len, reusable, chain};
    for (auto *p : participants_)
      p->on_admit(slot, info);
    return result;
  }

  /// Shared token addressing for KV/MLA layers. fused selects block-aligned
  /// storage; paging and prefix reuse follow engine.kv_cache. Recurrent models
  /// enable reuse only when their state checkpoints can match the KV prefix.
  /// padding_tokens raises the padding budget for graphs wider than
  /// prefill_graph_num_tokens.
  void create_slot_map(bool fused, cache::AttentionVariant variant,
    bool prefix_reuse = true, int64_t padding_tokens = 0) {
    const auto &kv = cfg_.kv_cache;
    if (kv.paged && !fused)
      spdlog::warn("kv_cache.paged requires fuse_attention; eager attention "
                   "uses dense storage");
    cache::SlotMapConfig map;
    map.slots           = cfg_.decode_num_seqs();
    map.capacity        = cfg_.n_context;
    map.block_size      = fused ? kv.block_size : 0;
    map.paged           = fused && kv.paged;
    map.num_pages       = kv.num_pages;
    map.padding_tokens  = std::max({cfg_.prefill_graph_num_tokens(),
       cfg_.decode_num_seqs(), padding_tokens});
    map.eviction_policy = kv.eviction_policy;
    map.prefix_caching  = kv.prefix_caching;
    slot_map_           = cache::make_slot_map(map);
    attention_ =
      std::make_unique<cache::AttentionMetadata>(*slot_map_, variant);
    reuses_prefix_ = prefix_reuse && slot_map_->prefix_caching();
  }

  int64_t storage_rows() const {
    return slot_map_->storage_rows();
  }

  struct GraphSpec {
    std::string          name;
    int64_t              tokens         = 0;
    int64_t              per_slot_limit = 0; // 0 = unlimited.
    cache::AttentionType attention_type = cache::AttentionType::Eager;
    cache::PackType      pack_type      = cache::PackType::Compact;
    engine::GraphKind    kind           = engine::GraphKind::Prefill;
    int64_t              max_seqs       = 0; // 0 = all slots.
  };

  using GraphId = size_t;

  GraphId register_graph(forch::Graph graph) {
    const auto id = registered_graphs_.size();
    registered_graphs_.push_back({std::move(graph), nullptr});
    return id;
  }

  forch::Backend::Graph::Output run_graph(
    GraphId id, const forch::TensorList &inputs) {
    return registered_graphs_.at(id).executable->run(inputs);
  }

  /// Placeholders of one token budget (and optional decode bucket size).
  ForwardInputs forward_inputs(int64_t tokens, cache::AttentionType type,
    cache::PackType pack = cache::PackType::SlotOrdered,
    int64_t batch_slots = 0, bool gather_outputs = false) {
    std::optional<forch::Tensor> output_indices;
    if (gather_outputs)
      output_indices =
        forch::op::create_input({cfg_.decode_num_seqs()}, forch::DType::INT64)
          .set_name("output_indices");
    return {forch::op::create_input({tokens}, forch::DType::INT64)
              .set_name("input_ids"),
      forch::op::create_input({tokens}, forch::DType::INT64)
        .set_name("position_ids"),
      type, pack, &attention_->inputs(tokens, batch_slots),
      std::move(output_indices)};
  }

  /// Prepare and register one logits DAG. `forward` may return either
  /// `forch::op::TopKOutputs` or `ForwardOutput` (TopK + extra side-effect
  /// tracker outputs).
  template <class ForwardFn>
  void build_graph(const GraphSpec &spec, const ForwardFn &forward) {
    const bool gather_outputs = spec.kind == engine::GraphKind::Prefill
      && spec.pack_type == cache::PackType::Compact
      && spec.tokens > cfg_.decode_num_seqs();
    auto in = forward_inputs(spec.tokens, spec.attention_type, spec.pack_type,
      spec.max_seqs, gather_outputs);
    // Values and indices come from one TopK kernel, so rows correspond.
    ForwardOutput out = [&]() -> ForwardOutput {
      if constexpr (std::is_same_v<
                      std::invoke_result_t<ForwardFn, const ForwardInputs &>,
                      ForwardOutput>) {
        return forward(in);
      } else {
        return {forward(in), {}};
      }
    }();
    if (gather_outputs && out.topk.values.shape()[0] != cfg_.decode_num_seqs())
      throw std::logic_error(
        "runner: prefill graph ignored output_indices: " + spec.name);
    auto vals    = out.topk.values | forch::op::cast(forch::DType::FP32);
    auto indices = out.topk.indices;
    vals.set_name("vals");
    indices.set_name("indices");
    forch::TensorList outputs{vals, indices};
    outputs.insert(
      outputs.end(), out.extra_outputs.begin(), out.extra_outputs.end());
    const auto id = register_graph(forch::Graph(outputs).set_name(spec.name));
    graph_infos_.push_back({spec.name, spec.tokens, spec.per_slot_limit, true,
      false, spec.kind, spec.max_seqs});
    graphs_.push_back(
      {spec.attention_type, spec.pack_type, id, gather_outputs});
  }

  void compile_and_load_graphs() {
    compile_graphs();
    std::vector<forch::Backend::Graph *> loads;
    loads.reserve(registered_graphs_.size());
    for (const auto &graph : registered_graphs_)
      loads.push_back(graph.executable.get());
    utils::load_graphs(device_, loads);
  }

  const std::vector<int64_t> &prefill_budgets() const {
    return cfg_.prefill_token_budgets;
  }

  const std::vector<int64_t> &decode_buckets() const {
    return cfg_.decode_seq_buckets;
  }

  /// Compact prefill graphs and one-token-per-slot decode buckets. Fused
  /// attention uses TND prefill and BSND/PagedBSND decode; eager uses explicit
  /// masks for both.
  template <class ForwardFn>
  void build_prefill_decode(
    const std::string &prefix, const ForwardFn &forward) {
    const bool  fused   = cfg_.optimization.fuse_attention;
    const auto &budgets = prefill_budgets();
    for (auto budget : budgets) {
      build_graph(
        {bucket_name(prefix + "_prefill", budget, budgets.size() > 1), budget,
          0, fused ? cache::AttentionType::TND : cache::AttentionType::Eager,
          cache::PackType::Compact},
        forward);
    }
    const auto &buckets = decode_buckets();
    for (auto b : buckets) {
      build_graph(
        {bucket_name(prefix + "_decode", b, buckets.size() > 1), b, 1,
          decode_attention(),
          fused ? cache::PackType::SlotOrdered : cache::PackType::Compact,
          engine::GraphKind::Decode, b},
        forward);
    }
    compile_and_load_graphs();
  }

  /// Slot-ordered decode scheme matching the storage.
  cache::AttentionType decode_attention() const {
    if (!cfg_.optimization.fuse_attention)
      return cache::AttentionType::Eager;
    return slot_map_->paged() ? cache::AttentionType::PagedBSND
                              : cache::AttentionType::BSND;
  }

  virtual void feed_step_inputs(const engine::TokenBatch &,
    const std::vector<engine::SlotStep> &, forch::TensorList &) {}

  /// Append the runner's own layer caches; participants feed their pools.
  virtual void feed_caches(forch::TensorList &inputs) const = 0;

  /// Keep weights, the checkpoint mapping and caches alive for the graphs.
  /// Resources are released in reverse registration order after every graph
  /// has been unloaded, so register the loader before the model it backs.
  void own(std::shared_ptr<void> resource) {
    resources_.push_back(std::move(resource));
  }
  template <class T>
  T &own(std::shared_ptr<T> resource) {
    auto &ref = *resource;
    resources_.push_back(std::move(resource));
    return ref;
  }
  template <class T, class... Args>
  T &make_owned(Args &&...args) {
    return own(std::make_shared<T>(std::forward<Args>(args)...));
  }

  ~CacheRunner() override {
    registered_graphs_.clear();
    participants_.clear();
    while (!resources_.empty())
      resources_.pop_back();
  }

  engine::TokenBatch pack(
    int graph_index, const std::vector<engine::SlotStep> &slots) const {
    return engine::pack_tokens(graph_infos_.at(graph_index), slots,
      cfg_.decode_num_seqs(),
      graphs_.at(graph_index).pack_type == cache::PackType::SlotOrdered);
  }

  forch::AscendDevice         device_;
  forch::GEBackend            backend_;
  const engine::EngineConfig &cfg_;

private:
  void compile_graphs() {
    const auto start   = std::chrono::steady_clock::now();
    const auto workers = std::min(
      static_cast<size_t>(cfg_.graph_build_threads), registered_graphs_.size());
    std::atomic<size_t> next{0};
    // Model forward and metadata construction are serial. Workers only read
    // completed DAGs and write their own executable.
    auto worker = [&] {
      for (auto i = next.fetch_add(1); i < registered_graphs_.size();
        i         = next.fetch_add(1)) {
        auto      &graph = registered_graphs_[i];
        const auto start = std::chrono::steady_clock::now();
        const auto name  = graph.source->name();
        graph.executable = std::make_unique<forch::GEBackend::GEGraph>(
          backend_.build(*graph.source,
            {.precision_mode = cfg_.optimization.ge_precision_mode}));
        const auto built = std::chrono::steady_clock::now();
        graph.executable->compile();
        const auto compiled = std::chrono::steady_clock::now();
        graph.source.reset();
        spdlog::info("{}: GE build {:.3f}s, compile {:.3f}s", name,
          std::chrono::duration<double>(built - start).count(),
          std::chrono::duration<double>(compiled - built).count());
      }
    };
    spdlog::info("Building and compiling {} GE graphs with {} workers",
      registered_graphs_.size(), workers);
    if (workers <= 1) {
      worker();
    } else {
      // Async futures wait on destruction, including on a worker failure.
      std::vector<std::future<void>> tasks;
      tasks.reserve(workers);
      for (size_t i = 0; i < workers; ++i)
        tasks.push_back(std::async(std::launch::async, worker));
      for (auto &task : tasks)
        task.get();
    }
    spdlog::info("Built and compiled {} GE graphs in {:.3f}s ({} workers)",
      registered_graphs_.size(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
        .count(),
      workers);
  }

  StepContext context(int graph_index, const engine::TokenBatch &batch) const {
    return {graph_infos_.at(graph_index).kind,
      graphs_.at(graph_index).pack_type, batch};
  }

  struct Executed {
    engine::TokenBatch batch;
    engine::StepOutput out;
  };
  // Reserve, feed and run one plan; all_rows returns every row of each slot.
  Executed execute(int graph_index, const std::vector<engine::SlotStep> &slots,
    bool all_rows) {
    if (awaiting_accept_)
      throw std::logic_error("runner: step before accepting verification");
    const auto &graph = graphs_.at(graph_index);
    if (all_rows && graph.gathers_outputs)
      throw std::logic_error("runner: gathered graph cannot return all rows");
    auto       batch  = pack(graph_index, slots);
    const auto ctx    = context(graph_index, batch);
    auto       inputs = engine::token_inputs(batch);
    if (graph.gathers_outputs)
      inputs.push_back(engine::output_indices_input(batch.output_rows));
    slot_map_->reserve(batch.counts);
    attention_->feed(batch.counts, batch.width, graph.pack_type,
      graph.attention_type, inputs, batch.active_slots);
    for (auto *p : participants_)
      p->prepare(ctx, inputs);
    feed_step_inputs(batch, slots, inputs);
    feed_caches(inputs);
    for (const auto *p : participants_)
      p->feed_pools(inputs);
    auto                          device_outputs = run_graph(graph.id, inputs);
    forch::Backend::Graph::Output outputs(
      {device_outputs.get("vals") | forch::to_host(backend_),
        device_outputs.get("indices") | forch::to_host(backend_)});
    const auto output_rows = graph.gathers_outputs
      ? engine::gathered_output_rows(batch.output_rows)
      : batch.output_rows;
    auto       out = engine::read_topk(outputs, output_rows, cfg_.logits_topk,
      all_rows ? batch.counts : std::vector<int64_t>{});
    return {std::move(batch), std::move(out)};
  }

  void commit_step(const StepContext &ctx, const cache::SlotTokens &tokens) {
    slot_map_->commit(tokens);
    for (auto *p : participants_)
      p->commit(ctx, tokens);
  }

  class Services final : public RunnerServices {
  public:
    explicit Services(CacheRunner &runner) : runner_(runner) {}
    GraphId register_graph(forch::Graph graph) override {
      return runner_.register_graph(std::move(graph));
    }
    forch::Backend::Graph::Output run_graph(
      GraphId id, const forch::TensorList &inputs) override {
      return runner_.run_graph(id, inputs);
    }
    forch::GEBackend &backend() override {
      return runner_.backend_;
    }
    engine::TokenBatch pack(int            graph_index,
      const std::vector<engine::SlotStep> &slots) const override {
      return runner_.pack(graph_index, slots);
    }
    void own(std::shared_ptr<void> resource) override {
      runner_.own(std::move(resource));
    }

  private:
    CacheRunner &runner_;
  };

  struct PendingVerify {
    int                               graph_index = -1;
    engine::TokenBatch                batch;
    std::vector<std::vector<int64_t>> tokens;
  };

  std::unique_ptr<cache::SlotMap>           slot_map_;
  std::unique_ptr<cache::AttentionMetadata> attention_;
  std::vector<CacheParticipant *>           participants_;
  bool                                      reuses_prefix_ = false;
  std::vector<std::shared_ptr<void>>        resources_;
  PendingVerify                             pending_verify_;
  bool                                      awaiting_accept_ = false;
  Services                                  services_;

  struct ExecutionGraph {
    cache::AttentionType attention_type;
    cache::PackType      pack_type;
    GraphId              id;
    bool                 gathers_outputs = false;
  };
  struct RegisteredGraph {
    std::optional<forch::Graph>                source;
    std::unique_ptr<forch::GEBackend::GEGraph> executable;
  };
  std::vector<ExecutionGraph>  graphs_;
  std::vector<RegisteredGraph> registered_graphs_;
};

} // namespace finer::models
