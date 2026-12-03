#include "../cache/slot-map.hpp"
#include "../models/common/qwen-vision/request.hpp"
#include "../server/scheduler.hpp"
#include "recording-sink.hpp"
#include <iostream>
#include <numeric>

using namespace finer;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

// A numerical host runner backed by the real PagedSlotMap address/refcount
// path.
// Each physical row stores a prefix recurrence, so stale/wrong pages or replay
// positions change output tokens even when cursors happen to agree.
class HostRunner : public engine::ModelRunner {
public:
  HostRunner(bool prefix, cache::EvictionPolicy policy, bool recurrent,
    int64_t prefill_width = 32)
      : ModelRunner(4), map_(config(prefix, policy)),
        rows_(map_.storage_rows()), recurrent_(recurrent) {
    graph_infos_ = {{"prefill", prefill_width, 0, true},
      {"decode", 4, 1, true, false, engine::GraphKind::Decode, 4}};
  }
  engine::AdmitResult admit_request(int64_t slot,
    const std::vector<int64_t>             &ids,
    std::vector<mm::MmFeatureSpec>          mm) override {
    if (!mm.empty()) {
      const struct {
        struct {
          int64_t patch_size = 16, spatial_merge_size = 2;
          int64_t in_channels = 3, temporal_patch_size = 2;
        } vision_config;
        int64_t image_token_id = 999;
      } config;
      models::qwen_vision::prepare_request(config, 320, ids, mm);
    }
    prefill_ends_.at(slot) = static_cast<int64_t>(ids.size());
    ModelRunner::admit_request(slot, ids, std::move(mm));
    return {map_.attach_prefix(slot, ids)};
  }
  bool can_run(
    int graph, const std::vector<engine::SlotStep> &slots) const override {
    auto batch =
      engine::pack_tokens(graph_infos_.at(graph), slots, 4, graph == 1);
    auto       before = map_.positions();
    const auto free   = map_.pages().free_blocks();
    const auto result = map_.can_fit(batch.counts);
    require(before == map_.positions() && free == map_.pages().free_blocks(),
      "capacity probe changed cursor or pages");
    return result;
  }
  engine::StepOutput step(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    require(can_run(graph, slots), "scheduler executed an infeasible plan");
    auto batch =
      engine::pack_tokens(graph_infos_.at(graph), slots, 4, graph == 1);
    map_.reserve(batch.counts);
    const auto table   = map_.block_table(4);
    const auto columns = map_.table_columns();
    const auto ids     = table.data();
    auto       row     = [&](int64_t s, int64_t p) {
      return int64_t(ids[s * columns + p / 128]) * 128 + p % 128;
    };
    auto              out = engine::empty_step(4);
    cache::SlotTokens tokens(4);
    for (size_t sid = 0; sid < slots.size(); ++sid) {
      const auto &slot = slots[sid];
      if (!slot.tokens.empty())
        require((graph_infos_[graph].kind == engine::GraphKind::Prefill)
            == (slot.start_position < prefill_ends_[sid]),
          "prefill and decode must run in separate batches");
      require(
        slot.tokens.empty() || slot.start_position == map_.positions()[sid],
        "cursor mismatch");
      uint64_t value = recurrent_ ? states_[sid]
        : slot.start_position     ? rows_.at(row(sid, slot.start_position - 1))
                                  : 0;
      for (size_t j = 0; j < slot.tokens.size(); ++j) {
        value =
          (value * 17 + uint64_t(slot.tokens[j]) + slot.start_position + j)
          % 100003;
        rows_.at(row(sid, slot.start_position + j)) = value;
      }
      if (!slot.tokens.empty()) {
        out.vals[sid]    = {1.0f, 0.5f, 0.1f};
        out.indices[sid] = {int64_t(value % 997 + 1),
          int64_t((value + 23) % 997 + 1), int64_t((value + 47) % 997 + 1)};
        states_[sid]     = value;
      }
      tokens[sid] = slot.tokens;
    }
    map_.commit(tokens);
    return out;
  }
  void reset_slot(int64_t slot) override {
    map_.reset_slot(slot);
    states_[slot] = 0;
    clear_request_state(slot);
  }
  cache::KVCacheInfo kv_cache_info() const override {
    return map_.info();
  }
  bool reset_prefix_cache() override {
    return map_.reset_prefix_cache();
  }

private:
  static cache::SlotMapConfig config(
    bool prefix, cache::EvictionPolicy policy) {
    cache::SlotMapConfig cfg;
    cfg.slots           = 4;
    cfg.capacity        = 384;
    cfg.block_size      = 128;
    cfg.paged           = true;
    cfg.num_pages       = 3;
    cfg.padding_tokens  = 32;
    cfg.prefix_caching  = prefix;
    cfg.eviction_policy = policy;
    return cfg;
  }
  cache::PagedSlotMap     map_;
  std::vector<uint64_t>   rows_;
  std::array<uint64_t, 4> states_{};
  std::array<int64_t, 4>  prefill_ends_{};
  bool                    recurrent_;
};

static std::unique_ptr<server::Request> request(int id, int length = 0) {
  auto req        = std::make_unique<server::Request>();
  req->request_id = std::to_string(id);
  req->prompt_token_ids.resize(length ? length : 260 + (id % 4) * 7);
  for (size_t i = 0; i < req->prompt_token_ids.size(); ++i)
    req->prompt_token_ids[i] = (i * 13 + id * 31) % 997 + 1;
  req->sampling.temperature = 0.8;
  req->sampling.top_p       = 1;
  req->sampling.top_k       = 3;
  req->sampling.max_tokens  = 32;
  req->sampling.seed        = 123 + id;
  return req;
}

static void oversized_images() {
  server::ServerConfig cfg;
  cfg.max_model_len   = 384;
  cfg.decode_num_seqs = 4;
  server::Scheduler    scheduler(cfg,
       std::make_unique<HostRunner>(false, cache::EvictionPolicy::LRU, false));
  tests::RecordingSink sink;
  auto                 oversized = [](int id, std::vector<int64_t> grid) {
    auto req = request(id, 1);
    req->mm_features.emplace_back().image_grid_thw = std::move(grid);
    return req;
  };

  scheduler.handle_add(oversized(1, {1, 22, 20}), sink);
  require(sink.finished.at("1") == server::FinishReason::Error
      && !scheduler.has_work(),
    "oversized image held an immediate slot");

  for (int id = 2; id < 6; ++id) {
    auto req                 = request(id, 1);
    req->sampling.max_tokens = 1;
    scheduler.handle_add(std::move(req), sink);
  }
  scheduler.handle_add(oversized(6, {1, 20, 22}), sink);
  // A 2x200 grid uses exactly 400 patches despite having a long side.
  auto next                 = request(7, 100);
  next->sampling.max_tokens = 1;
  std::fill(next->prompt_token_ids.begin(), next->prompt_token_ids.end(), 999);
  auto &image          = next->mm_features.emplace_back();
  image.image_grid_thw = {1, 2, 200};
  image.mm_length      = 100;
  image.pixel_shape    = {400, 1536};
  image.pixel_dtype    = forch::DType::FP32;
  image.pixel_bytes.resize(400 * 1536 * sizeof(float));
  scheduler.handle_add(std::move(next), sink);
  require(!sink.finished.contains("6"), "expected queued image rejection");
  for (int step = 0; scheduler.has_work(); ++step) {
    require(step < 10, "queued image rejection prevented progress");
    scheduler.step(sink);
  }
  require(sink.finished.at("6") == server::FinishReason::Error,
    "queued oversized image was not rejected");
  for (int id : {2, 3, 4, 5, 7})
    require(sink.tokens.at(std::to_string(id)).size() == 1,
      "valid request did not complete");
}

// Several graph capacities must preserve tokens while avoiding unnecessary
// padding when a smaller graph can process the same amount of useful work.
static void multiple_graph_capacities() {
  class MultiRunner : public HostRunner {
  public:
    MultiRunner() : HostRunner(false, cache::EvictionPolicy::LRU, false) {
      graph_infos_.push_back({"prefill_8", 8, 0, true});
      graph_infos_.push_back({"prefill_16", 16, 0, true});
    }
    engine::StepOutput step(
      int graph, const std::vector<engine::SlotStep> &slots) override {
      capacities.push_back(graph_infos_.at(graph).max_total_tokens);
      return HostRunner::step(graph, slots);
    }
    std::vector<int64_t> capacities;
  };
  server::ServerConfig cfg;
  cfg.max_model_len          = 384;
  cfg.decode_num_seqs        = 4;
  auto                 model = std::make_unique<MultiRunner>();
  auto                *probe = model.get();
  server::Scheduler    multi(cfg, std::move(model));
  server::Scheduler    single(cfg,
       std::make_unique<HostRunner>(false, cache::EvictionPolicy::LRU, false));
  tests::RecordingSink actual, reference;
  for (int length : {7, 15, 40}) {
    for (auto *scheduler : {&multi, &single}) {
      auto req                 = request(length, length);
      req->sampling.max_tokens = 1;
      scheduler->handle_add(
        std::move(req), scheduler == &multi ? actual : reference);
      while (scheduler->has_work())
        scheduler->step(scheduler == &multi ? actual : reference);
    }
  }
  require(probe->capacities == std::vector<int64_t>({8, 16, 32, 8}),
    "scheduler did not select the smallest graph for equal useful work");
  require(
    actual.tokens == reference.tokens && actual.finished == reference.finished,
    "multiple graph capacities changed outputs or completion");
}

// Multi-bucket decode_num_seqs: scheduler must select the smallest bucket
// >= active decode count as requests finish and slots drain.
static void multi_bucket_decode_selection() {
  class BucketRunner : public engine::ModelRunner {
  public:
    BucketRunner() : ModelRunner(8) {
      graph_infos_ = {
        {"prefill_32", 32, 0, true, false, engine::GraphKind::Prefill, 0},
        {"decode_2", 2, 1, true, false, engine::GraphKind::Decode, 2},
        {"decode_4", 4, 1, true, false, engine::GraphKind::Decode, 4},
        {"decode_8", 8, 1, true, false, engine::GraphKind::Decode, 8},
      };
    }
    bool can_run(int, const std::vector<engine::SlotStep> &) const override {
      return true;
    }
    void               reset_slot(int64_t) override {}
    engine::StepOutput step(
      int graph, const std::vector<engine::SlotStep> &slots) override {
      const auto &info = graph_infos_.at(graph);
      if (info.kind == engine::GraphKind::Decode) {
        const auto batch = engine::pack_tokens(info, slots, 8, true);
        require(
          static_cast<int64_t>(batch.active_slots.size()) == info.max_seqs,
          "decode bucket active_slots size mismatch");
        decode_buckets.push_back(info.max_seqs);
      }
      auto out = engine::empty_step(8);
      for (size_t sid = 0; sid < 8; ++sid)
        if (!slots[sid].tokens.empty()) {
          out.vals[sid]    = {1.0f};
          out.indices[sid] = {10 + int64_t(sid)};
        }
      return out;
    }
    std::vector<int64_t> decode_buckets;
  };
  server::ServerConfig cfg;
  cfg.max_model_len           = 384;
  cfg.decode_num_seqs         = 8;
  auto                 runner = std::make_unique<BucketRunner>();
  auto                *probe  = runner.get();
  server::Scheduler    scheduler(cfg, std::move(runner));
  tests::RecordingSink sink;
  // 5 requests with staggered max_tokens: active decode count drops 5->4->2->1.
  const int lengths[5] = {2, 3, 4, 4, 5};
  for (int i = 0; i < 5; ++i) {
    auto req                 = request(300 + i, 2);
    req->sampling.max_tokens = lengths[i];
    scheduler.handle_add(std::move(req), sink);
  }
  while (scheduler.has_work())
    scheduler.step(sink);
  require(probe->decode_buckets == std::vector<int64_t>({8, 4, 4, 2}),
    "scheduler did not switch decode buckets [8->4->4->2] as slots drained");
  require(sink.finished.size() == 5, "multi-bucket decode lost requests");
}

static void separate_phases() {
  const engine::EngineConfig engine_cfg(nlohmann::json{{"decode_num_seqs", 4},
    {"prefill_graph_num_tokens", 2}, {"n_context", 384}});
  const server::ServerConfig cfg(nlohmann::json::object(), engine_cfg);
  server::Scheduler    scheduler(cfg,
       std::make_unique<HostRunner>(false, cache::EvictionPolicy::LRU, true,
         engine_cfg.prefill_graph_num_tokens()));
  tests::RecordingSink sink;
  scheduler.handle_add(request(201, 1), sink);
  scheduler.step(sink);
  require(sink.tokens.at("201").size() == 1, "short prefill did not finish");

  scheduler.handle_add(request(202, 3), sink);
  scheduler.step(sink);
  require(sink.tokens.at("201").size() == 1 && !sink.tokens.contains("202"),
    "the first pure prefill step must use the independent two-row budget");
  scheduler.step(sink);
  require(
    sink.tokens.at("201").size() == 1 && sink.tokens.at("202").size() == 1,
    "decode must stay paused until prefill completes");
  scheduler.step(sink);
  require(
    sink.tokens.at("201").size() == 2 && sink.tokens.at("202").size() == 2,
    "the decode graph must resume both requests");
}

// Utility responses captured for the reset_prefix_cache contract.
struct UtilitySink : tests::RecordingSink {
  std::vector<nlohmann::json>           utility;
  std::vector<server::SchedulerStats>   reports;
  std::map<std::string, nlohmann::json> prefill_reports;
  void send_outputs(const server::OutputBatch &batch) override {
    RecordingSink::send_outputs(batch);
    if (!batch.outputs.empty()) {
      const auto wire =
        nlohmann::json::from_msgpack(server::encode_outputs(batch));
      for (const auto &output : wire.at(1))
        if (!output.at(11).is_null())
          require(prefill_reports
                    .emplace(output.at(0).get<std::string>(), output.at(11))
                    .second,
            "prefill stats sent twice");
    }
    if (batch.scheduler_stats)
      reports.push_back(*batch.scheduler_stats);
  }
  void send_utility(uint64_t, const nlohmann::json &result) override {
    utility.push_back(result);
  }
};

// The scheduler must honor a model's checkpoint boundary without dropping
// prompt tokens or emitting intermediate samples.
static void prefill_boundaries() {
  class CheckpointRunner : public HostRunner {
  public:
    CheckpointRunner() : HostRunner(true, cache::EvictionPolicy::LRU, false) {
      graph_infos_.push_back({"small_prefill", 1, 0, true});
    }
    std::optional<int64_t> next_checkpoint(int64_t) const override {
      for (int64_t position : {1, 10, 50, 60})
        if (position > cursor)
          return position;
      return {};
    }
    engine::StepOutput step(
      int graph, const std::vector<engine::SlotStep> &slots) override {
      require(graph == (cursor == 0 ? 2 : 0),
        "graph selection ignored the checkpoint-limited token count");
      auto       out   = HostRunner::step(graph, slots);
      const auto count = static_cast<int64_t>(slots[0].tokens.size());
      counts.push_back(count);
      cursor = slots[0].start_position + count;
      return out;
    }
    std::vector<int64_t> counts;
    int64_t              cursor = 0;
  };
  server::ServerConfig cfg;
  cfg.max_model_len           = 384;
  cfg.decode_num_seqs         = 4;
  auto                 runner = std::make_unique<CheckpointRunner>();
  auto                *probe  = runner.get();
  server::Scheduler    scheduler(cfg, std::move(runner));
  tests::RecordingSink sink;
  auto                 req = request(100, 65);
  req->sampling.max_tokens = 1;
  scheduler.handle_add(std::move(req), sink);
  for (int i = 0; scheduler.has_work(); ++i) {
    require(i < 7, "checkpoint planning stalled");
    scheduler.step(sink);
  }
  // The step at cursor=10 cannot reach 50 with its 32-token budget, so it
  // consumes all 32 tokens. The next step clips to 50, then 60, then finishes.
  require(probe->counts == std::vector<int64_t>({1, 9, 32, 8, 10, 5})
      && sink.tokens.at("100").size() == 1 && sink.finished.size() == 1,
    "checkpoint scheduling clipped an unreachable boundary or lost tokens");

  server::Scheduler baseline(
    cfg, std::make_unique<HostRunner>(true, cache::EvictionPolicy::LRU, false));
  tests::RecordingSink reference;
  auto                 same = request(100, 65);
  same->sampling.max_tokens = 1;
  baseline.handle_add(std::move(same), reference);
  while (baseline.has_work())
    baseline.step(reference);
  require(sink.tokens == reference.tokens,
    "checkpoint splitting changed the request output");
}

// Exercise the production publication path, not only take_stats() directly:
// completion, abort and idle reset all need a final report with no work left.
static void stats_publication() {
  server::ServerConfig cfg;
  cfg.max_model_len   = 384;
  cfg.decode_num_seqs = 4;
  server::Scheduler scheduler(
    cfg, std::make_unique<HostRunner>(true, cache::EvictionPolicy::LRU, false));
  UtilitySink sink;
  scheduler.publish_stats(sink);
  require(sink.reports.empty(), "idle poll must not emit unchanged stats");
  auto one                 = request(101, 5);
  one->sampling.max_tokens = 1;
  scheduler.handle_add(std::move(one), sink);
  scheduler.step(sink);
  require(!scheduler.has_work(), "single-step request did not finish");
  scheduler.publish_stats(sink);
  require(sink.reports.size() == 1 && sink.reports.back().num_running_reqs == 0
      && sink.reports.back().kv_cache_usage == 0
      && sink.reports.back().prefix_cache.requests == 1
      && sink.reports.back().prefix_cache.queries == 5,
    "single-step completion lost prefix counters or final gauges");
  scheduler.publish_stats(sink);
  require(sink.reports.size() == 1, "idle poll duplicated prefix counters");
  scheduler.handle_add(request(102, 260), sink);
  while (scheduler.has_work()) {
    scheduler.step(sink);
    scheduler.publish_stats(sink);
  }
  require(sink.reports.back().num_running_reqs == 0
      && sink.reports.back().kv_cache_usage == 0,
    "multi-step completion left stale usage");
  uint64_t queries = 0;
  for (const auto &report : sink.reports)
    queries += report.prefix_cache.queries;
  require(queries == 265, "queries must be published exactly once");
  for (int i = 0; i < 5; ++i)
    scheduler.handle_add(request(i, 260), sink);
  scheduler.step(sink);
  scheduler.publish_stats(sink);
  require(sink.reports.back().kv_cache_usage > 0, "expected live usage");
  scheduler.handle_abort({"0", "1", "2", "3", "4"}, sink);
  require(
    !scheduler.has_work(), "abort did not drain running and waiting requests");
  const auto before_abort = sink.reports.size();
  scheduler.publish_stats(sink);
  require(sink.reports.size() == before_abort + 1
      && sink.reports.back().num_running_reqs == 0
      && sink.reports.back().num_waiting_reqs == 0
      && sink.reports.back().kv_cache_usage == 0,
    "abort must publish zero gauges even without another step");
  scheduler.handle_utility(9, "reset_prefix_cache", sink);
  scheduler.publish_stats(sink);
  require(sink.utility.back() == true && sink.reports.back().prefix_cache.reset,
    "idle reset marker was not published");
  const auto count = sink.reports.size();
  scheduler.publish_stats(sink);
  require(sink.reports.size() == count, "idle reset marker published twice");
}

// Stats report real page usage and per-interval prefix counters; reset is
// refused while a request holds pages and drops all reuse once idle.
static void stats_and_reset() {
  server::ServerConfig cfg;
  cfg.max_model_len   = 384;
  cfg.decode_num_seqs = 4;
  server::Scheduler scheduler(
    cfg, std::make_unique<HostRunner>(true, cache::EvictionPolicy::LRU, false));
  UtilitySink sink;
  auto        drain = [&] {
    for (int steps = 0; scheduler.has_work(); ++steps) {
      require(steps < 10000, "stats run did not finish");
      scheduler.step(sink);
    }
  };
  auto first                 = request(1, 260);
  auto again                 = request(1, 260);
  again->request_id          = "again";
  again->sampling.max_tokens = 1;
  scheduler.handle_add(std::move(first), sink);
  scheduler.step(sink);
  auto live = scheduler.take_stats();
  require(live.num_running_reqs == 1 && live.kv_cache_usage > 0
      && live.prefix_cache.requests == 1 && live.prefix_cache.queries == 260
      && live.prefix_cache.hits == 0,
    "first request reports usage and a miss");
  scheduler.handle_utility(7, "reset_prefix_cache", sink);
  require(sink.utility.back() == false, "reset refused while pages are held");
  drain();
  require(scheduler.take_stats().kv_cache_usage == 0,
    "finished requests release every page");
  scheduler.handle_add(std::move(again), sink);
  drain();
  auto hit = scheduler.take_stats();
  require(hit.prefix_cache.requests == 1 && hit.prefix_cache.hits == 256,
    "identical prompt reuses two completed blocks");
  const auto &cold = sink.prefill_reports.at("1");
  const auto &warm = sink.prefill_reports.at("again");
  require(cold.at("num_prompt_tokens") == 260
      && cold.at("num_cached_tokens") == 0
      && cold.at("num_computed_tokens") == 260,
    "first streamed output must report cold prefill");
  require(warm.at("num_prompt_tokens") == 260
      && warm.at("num_cached_tokens") == 256
      && warm.at("num_local_cached_tokens") == 256
      && warm.at("num_computed_tokens") == 4,
    "one-token terminal output must report prefix reuse");
  scheduler.handle_utility(8, "reset_prefix_cache", sink);
  require(sink.utility.back() == true, "idle reset succeeds");
  auto third        = request(1, 260);
  third->request_id = "third";
  scheduler.handle_add(std::move(third), sink);
  drain();
  auto after = scheduler.take_stats();
  require(after.prefix_cache.reset && after.prefix_cache.hits == 0,
    "reset is reported and drops reuse");
}

int main() {
  try {
    prefill_boundaries();
    multiple_graph_capacities();
    multi_bucket_decode_selection();
    oversized_images();
    separate_phases();
    stats_publication();
    stats_and_reset();
    for (auto policy : {cache::EvictionPolicy::LRU, cache::EvictionPolicy::LFU,
           cache::EvictionPolicy::FIFO})
      for (bool prefix : {false, true}) {
        server::ServerConfig cfg;
        cfg.max_model_len   = 384;
        cfg.decode_num_seqs = 4;
        auto run            = [&](bool concurrent, bool recurrent) {
          server::Scheduler    scheduler(cfg,
                          std::make_unique<HostRunner>(
              prefix && !recurrent, policy, recurrent));
          tests::RecordingSink sink;
          int                  steps = 0;
          for (int i = 0; i < 12; ++i) {
            scheduler.handle_add(request(i), sink);
            if (!concurrent)
              while (scheduler.has_work()) {
                require(++steps < 10000, "serial no progress");
                scheduler.step(sink);
              }
          }
          while (scheduler.has_work()) {
            require(++steps < 10000, "pressure no progress");
            scheduler.step(sink);
            if (steps == 20 && concurrent)
              scheduler.handle_add(request(12, 129), sink);
          }
          require(sink.finished.size() == size_t(concurrent ? 13 : 12),
                       "requests lost");
          if (concurrent)
            require(scheduler.preemptions() > 0, "pressure never exercised");
          return sink.tokens;
        };
        for (bool recurrent : {false, true}) {
          const auto baseline = run(false, recurrent),
                     pressure = run(true, recurrent);
          for (const auto &[id, tokens] : baseline)
            require(tokens == pressure.at(id),
              "preemption changed generated tokens or RNG");
        }
        // Force a younger short prompt to decode while the oldest long prompt
        // crosses a page boundary. Its already emitted tokens must survive.
        for (bool recurrent : {false, true}) {
          std::map<std::string, std::vector<int64_t>> reference;
          for (bool concurrent : {false, true}) {
            server::Scheduler    replay(cfg,
                 std::make_unique<HostRunner>(
                prefix && !recurrent, policy, recurrent));
            tests::RecordingSink output;
            bool                 saw_decode_preemption = false;
            auto                 tick                  = [&] {
              const auto before = replay.preemptions();
              const bool decoding =
                !output.tokens["1"].empty() && !output.finished.contains("1");
              replay.step(output);
              saw_decode_preemption |=
                decoding && replay.preemptions() > before;
            };
            for (int id = 0; id < 2; ++id) {
              auto req                 = request(id, id == 0 ? 200 : 1);
              req->sampling.max_tokens = 128;
              replay.handle_add(std::move(req), output);
              if (!concurrent)
                while (replay.has_work())
                  tick();
            }
            int iterations = 0;
            while (replay.has_work()) {
              require(++iterations < 10000, "decode replay did not finish");
              tick();
            }
            if (!concurrent)
              reference = output.tokens;
            else {
              require(saw_decode_preemption, "decode victim was not exercised");
              require(reference == output.tokens,
                "decode replay changed RNG/history");
            }
          }
        }
        server::Scheduler scheduler(
          cfg, std::make_unique<HostRunner>(prefix, policy, false));
        tests::RecordingSink sink;
        for (int i = 0; i < 6; ++i)
          scheduler.handle_add(request(i), sink);
        for (int i = 0; i < 8; ++i)
          scheduler.step(sink);
        scheduler.handle_abort({"0", "5"}, sink);
        scheduler.handle_add(request(99, 385), sink);
        int steps = 0;
        while (scheduler.has_work()) {
          require(++steps < 10000, "abort pressure no progress");
          scheduler.step(sink);
        }
        require(sink.finished.at("99") == server::FinishReason::Error,
          "oversized request not rejected");
        require(sink.finished.at("0") == server::FinishReason::Abort
            && sink.finished.at("5") == server::FinishReason::Abort,
          "abort lost");
        for (int i = 20; i < 26; ++i)
          scheduler.handle_add(request(i, 384), sink);
        steps = 0;
        while (scheduler.has_work()) {
          require(++steps < 10000, "full-context requests did not finish");
          scheduler.step(sink);
        }
        for (int i = 20; i < 26; ++i) {
          const auto id = std::to_string(i);
          require(sink.finished.at(id) == server::FinishReason::Length,
            "full context must terminate with length");
          require(sink.tokens.at(id).size() == 1,
            "context boundary output duplicated or lost");
        }
      }
    std::cout
      << "PASS scheduler: constrained pool, all eviction policies, stochastic "
         "replay, recurrent reset, arrival, abort, oversized request\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
