#include "../cache/slot-map.hpp"
#include "../server/scheduler.hpp"
#include "../server/speculative.hpp"
#include "recording-sink.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace finer;
namespace spec = finer::server::speculative;
using Policy   = engine::EngineConfig::DraftConfig::Policy;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

// ── Sampling: both policies must emit exactly the target distribution ──

// One-position block: the first emitted token must follow the target row
// whatever the draft distribution is.
static void distribution_is_lossless(bool rejection) {
  const std::vector<float>   vals{2.0f, 1.5f, 1.0f, 0.2f, -1.0f};
  const std::vector<int64_t> ids{11, 12, 13, 14, 15};
  // Row 1 (bonus after an accepted draft) is unused by the statistic.
  std::vector<float>   rows(vals);
  std::vector<int64_t> row_ids(ids);
  rows.insert(rows.end(), vals.begin(), vals.end());
  row_ids.insert(row_ids.end(), ids.begin(), ids.end());
  server::SamplingParams sp;
  sp.temperature = 0.9f;
  sp.top_p       = 0.95f;
  sp.top_k       = 4;
  const auto p   = spec::target_distribution(vals.data(), ids.data(), 5, sp);

  // Selector candidates overlap the target only partly (16 is a draft-only
  // token), with a draft distribution unlike the target.
  const std::vector<int64_t> candidates{13, 16, 11};
  const std::vector<float>   scores{3.0f, 2.0f, 0.5f, 0, 0, 0, 0, 0, 0};
  std::mt19937_64            rng(7);
  std::map<int64_t, int64_t> counts;
  const int                  trials   = 200000;
  int64_t                    accepted = 0;
  for (int t = 0; t < trials; ++t) {
    auto walk = spec::walk_candidates<std::mt19937_64>(
      candidates, scores, 1, 3, sp.temperature, rng);
    auto verdict = spec::verify<std::mt19937_64>(
      rows, row_ids, 5, walk.tokens, walk, sp, rejection, rng);
    require(verdict.tokens.size() == size_t(verdict.accepted + 1),
      "verdict must hold accepted drafts plus one bonus");
    ++counts[verdict.tokens[0]];
    accepted += verdict.accepted;
  }
  for (size_t i = 0; i < p.ids.size(); ++i) {
    const double observed = double(counts[p.ids[i]]) / trials;
    if (std::fabs(observed - p.probs[i]) > 0.006)
      throw std::runtime_error("speculative sampling changed the target "
                               "distribution");
  }
  require(!counts.contains(16) && !counts.contains(15),
    "emitted a token outside the target support");
  if (rejection) {
    // Acceptance probability = sum_x min(p(x), q(x)).
    auto walk = spec::walk_candidates<std::mt19937_64>(
      candidates, scores, 1, 3, sp.temperature, rng);
    double expected = 0;
    for (size_t i = 0; i < candidates.size(); ++i)
      expected += std::min(p.at(candidates[i]), walk.q[0].probs[i]);
    require(std::fabs(double(accepted) / trials - expected) < 0.006,
      "rejection acceptance rate differs from sum(min(p, q))");
  }
}

static void greedy_prefix() {
  // Argmax of rows 0..3 is 5, 6, 9, 8; drafts 5, 6, 7 accept two.
  std::vector<float>   vals;
  std::vector<int64_t> ids;
  for (int64_t top : {5, 6, 9, 8}) {
    vals.insert(vals.end(), {1.0f, 0.5f});
    ids.insert(ids.end(), {top, 100});
  }
  server::SamplingParams sp;
  sp.temperature = 0;
  std::mt19937_64 rng(1);
  for (bool rejection : {false, true}) {
    const std::vector<int64_t> drafts{5, 6, 7};
    auto                       verdict = spec::verify<std::mt19937_64>(
      vals, ids, 2, drafts, spec::Walk{drafts, {}}, sp, rejection, rng);
    require(verdict.accepted == 2
        && verdict.tokens == std::vector<int64_t>({5, 6, 9}),
      "greedy verification must accept the matching prefix");
  }
  // Greedy walk follows the chosen predecessor's row: position 0 (row 0)
  // picks 2; position 1 then reads row a=1, which prefers 4 over 3.
  const std::vector<int64_t> candidates{1, 2, 3, 4};
  const std::vector<float>   scores{0, 1, 0, 0, 1, 0, 0, 2};
  auto                       walk =
    spec::walk_candidates<std::mt19937_64>(candidates, scores, 2, 2, 0.0f, rng);
  require(walk.tokens == std::vector<int64_t>({2, 4}) && walk.q.empty(),
    "greedy walk must follow the chosen predecessor row");
}

// ── Scheduler: a host recurrence model with a deterministic drafter ──

// Each physical row stores a prefix recurrence of the slot's tokens, so
// stale rows from rejected drafts change outputs unless they are rewritten.
class SpecRunner : public engine::ModelRunner {
public:
  SpecRunner(int64_t num_draft, int64_t pages)
      : ModelRunner(4), n_(num_draft), map_(config(pages)),
        rows_(map_.storage_rows()) {
    graph_infos_ = {{"prefill", 32, 0, true}};
    if (n_)
      graph_infos_.push_back({"verify", 4 * (n_ + 1), n_ + 1, true, false,
        engine::GraphKind::Verify, 4});
    else
      graph_infos_.push_back(
        {"decode", 4, 1, true, false, engine::GraphKind::Decode, 4});
  }
  int64_t drafted() const {
    return drafted_;
  }
  engine::AdmitResult admit_request(int64_t slot,
    const std::vector<int64_t>             &ids,
    std::vector<mm::MmFeatureSpec>          mm) override {
    ModelRunner::admit_request(slot, ids, std::move(mm));
    return {map_.attach_prefix(slot, ids)};
  }
  bool can_run(
    int graph, const std::vector<engine::SlotStep> &slots) const override {
    return map_.can_fit(pack(graph, slots).counts);
  }
  engine::DraftOutput propose(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    require(graph == 1 && n_ > 0, "draft outside the verify graph");
    require(can_run(graph, slots), "draft for an infeasible plan");
    engine::DraftOutput out{3, std::vector<std::vector<int64_t>>(4),
      std::vector<std::vector<float>>(4)};
    for (size_t sid = 0; sid < 4; ++sid) {
      const auto &slot = slots[sid];
      if (slot.tokens.empty())
        continue;
      require(slot.tokens.size() == size_t(n_ + 1), "draft block width");
      auto value = previous(sid, slot.start_position);
      auto token = slot.tokens[0];
      for (int64_t t = 0; t < n_; ++t) {
        const auto position = slot.start_position + t;
        value               = advance(value, token, position);
        const auto correct  = predict(value);
        const auto wrong    = correct % 997 + 1;
        // Every fourth position prefers a wrong candidate.
        const bool miss = position % 4 == 3;
        out.candidates[sid].insert(
          out.candidates[sid].end(), {correct, wrong, 998});
        for (int a = 0; a < 3; ++a)
          out.scores[sid].insert(out.scores[sid].end(),
            {miss ? 1.0f : 2.0f, miss ? 3.0f : 0.5f, 0.0f});
        token = correct;
      }
      ++drafted_;
    }
    return out;
  }
  engine::StepOutput step(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    return run(graph, slots, /*verifying=*/false);
  }
  engine::StepOutput verify(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    require(graph == 1 && n_ > 0, "verify outside the verify graph");
    return run(graph, slots, /*verifying=*/true);
  }
  engine::StepOutput run(
    int graph, const std::vector<engine::SlotStep> &slots, bool verifying) {
    require(!pending_any(), "step before accept");
    require(can_run(graph, slots), "scheduler executed an infeasible plan");
    const auto batch = pack(graph, slots);
    map_.reserve(batch.counts);
    auto out = engine::empty_step(4);
    if (verifying)
      out.rows.assign(4, 0);
    cache::SlotTokens tokens(4);
    for (size_t sid = 0; sid < 4; ++sid) {
      const auto &slot = slots[sid];
      require(
        slot.tokens.empty() || slot.start_position == map_.positions()[sid],
        "cursor mismatch");
      auto value = previous(sid, slot.start_position);
      for (size_t j = 0; j < slot.tokens.size(); ++j) {
        const auto position          = slot.start_position + int64_t(j);
        value                        = advance(value, slot.tokens[j], position);
        rows_.at(row(sid, position)) = value;
        if (verifying || j + 1 == slot.tokens.size()) {
          out.vals[sid].insert(out.vals[sid].end(), {1.0f, 0.5f, 0.1f});
          out.indices[sid].insert(out.indices[sid].end(),
            {predict(value), int64_t((value + 23) % 997 + 1),
              int64_t((value + 47) % 997 + 1)});
          if (!out.rows.empty())
            ++out.rows[sid];
        }
      }
      if (verifying && !slot.tokens.empty())
        pending_[sid].assign(slot.tokens.begin(), slot.tokens.end());
      else
        tokens[sid] = slot.tokens;
    }
    map_.commit(tokens);
    return out;
  }
  void accept(const std::vector<int64_t> &committed) override {
    require(pending_any(), "accept without pending speculation");
    cache::SlotTokens tokens(4);
    for (size_t sid = 0; sid < 4; ++sid)
      if (!pending_[sid].empty()) {
        require(committed[sid] >= 1
            && committed[sid] <= int64_t(pending_[sid].size()),
          "invalid committed rows");
        tokens[sid] =
          std::span<const int64_t>(pending_[sid]).first(committed[sid]);
      }
    map_.commit(tokens);
    for (auto &p : pending_)
      p.clear();
  }
  void reset_slot(int64_t slot) override {
    require(pending_[slot].empty(), "reset before accept");
    map_.reset_slot(slot);
    clear_request_state(slot);
  }
  cache::KVCacheInfo kv_cache_info() const override {
    return map_.info();
  }

private:
  static cache::SlotMapConfig config(int64_t pages) {
    cache::SlotMapConfig cfg;
    cfg.slots          = 4;
    cfg.capacity       = 384;
    cfg.block_size     = 128;
    cfg.paged          = true;
    cfg.num_pages      = pages;
    cfg.padding_tokens = 32;
    cfg.prefix_caching = false;
    return cfg;
  }
  engine::TokenBatch pack(
    int graph, const std::vector<engine::SlotStep> &slots) const {
    return engine::pack_tokens(graph_infos_.at(graph), slots, 4, graph == 1);
  }
  int64_t row(size_t sid, int64_t position) const {
    return map_.physical_row(int64_t(sid), position);
  }
  uint64_t previous(size_t sid, int64_t start) const {
    return start ? rows_.at(row(sid, start - 1)) : 0;
  }
  static uint64_t advance(uint64_t value, int64_t token, int64_t position) {
    return (value * 17 + uint64_t(token) + uint64_t(position)) % 100003;
  }
  static int64_t predict(uint64_t value) {
    return int64_t(value % 997 + 1);
  }
  bool pending_any() const {
    for (const auto &p : pending_)
      if (!p.empty())
        return true;
    return false;
  }

  int64_t                             n_;
  cache::PagedSlotMap                 map_;
  std::vector<uint64_t>               rows_;
  std::array<std::vector<int64_t>, 4> pending_;
  int64_t                             drafted_ = 0;
};

static std::unique_ptr<server::Request> request(
  int id, int length, float temperature) {
  auto req        = std::make_unique<server::Request>();
  req->request_id = std::to_string(id);
  req->prompt_token_ids.resize(length);
  for (size_t i = 0; i < req->prompt_token_ids.size(); ++i)
    req->prompt_token_ids[i] = (i * 13 + id * 31) % 997 + 1;
  req->sampling.temperature = temperature;
  req->sampling.top_p       = 1;
  req->sampling.top_k       = 3;
  req->sampling.max_tokens  = 20 + id % 7;
  req->sampling.seed        = 100 + id;
  if (id % 3 == 0)
    req->sampling.stop_token_ids = {int64_t(id * 37 % 997 + 1)};
  return req;
}

struct Run {
  std::map<std::string, std::vector<int64_t>> tokens;
  std::map<std::string, server::FinishReason> finished;
  uint64_t                                    preemptions = 0;
  int64_t                                     drafted     = 0;
};

static Run serve(int64_t num_draft, int64_t pages, bool concurrent,
  float temperature, Policy policy = Policy::Strict) {
  server::ServerConfig cfg;
  cfg.max_model_len           = 384;
  cfg.decode_num_seqs         = 4;
  cfg.draft_policy            = policy;
  auto                 runner = std::make_unique<SpecRunner>(num_draft, pages);
  auto                *raw    = runner.get();
  server::Scheduler    scheduler(cfg, std::move(runner));
  tests::RecordingSink sink;
  int                  steps = 0;
  for (int i = 0; i < 10; ++i) {
    // Long prompts force page pressure; short ones decode near the context
    // end only when the prompt is long, so mix both.
    scheduler.handle_add(request(i, i % 2 ? 150 : 9, temperature), sink);
    if (!concurrent)
      while (scheduler.has_work()) {
        require(++steps < 20000, "serial run did not finish");
        scheduler.step(sink);
      }
  }
  while (scheduler.has_work()) {
    require(++steps < 20000, "concurrent run did not finish");
    scheduler.step(sink);
  }
  require(sink.finished.size() == 10, "requests lost");
  return {sink.tokens, sink.finished, scheduler.preemptions(), raw->drafted()};
}

static void scheduler_matches_greedy_decode() {
  const auto reference = serve(0, 8, false, 0.0f);
  for (int64_t n : {1, 3, 7})
    for (int64_t pages : {8, 3})
      for (bool concurrent : {false, true}) {
        const auto run = serve(n, pages, concurrent, 0.0f);
        require(run.drafted > 0, "speculation never ran");
        require(
          run.tokens == reference.tokens && run.finished == reference.finished,
          "greedy speculation changed generated tokens");
        if (pages == 3 && concurrent)
          require(run.preemptions > 0, "pressure never preempted");
      }
}

static void scheduler_sampling_completes() {
  for (auto policy : {Policy::Strict, Policy::Rejection})
    for (bool concurrent : {false, true}) {
      const auto run = serve(3, 3, concurrent, 0.8f, policy);
      for (const auto &[id, tokens] : run.tokens) {
        const auto index = std::stoi(id);
        require(tokens.size() <= size_t(20 + index % 7), "max_tokens exceeded");
        if (run.finished.at(id) == server::FinishReason::Length)
          require(tokens.size() == size_t(20 + index % 7),
            "length finish must emit exactly max_tokens");
      }
      // Same seed and plan: the run is reproducible.
      require(run.tokens == serve(3, 3, concurrent, 0.8f, policy).tokens,
        "seeded speculative sampling is not reproducible");
    }
}

// Per-bucket (decode_num_seqs, num_draft) scheduler check:
// [2:5, 4:3, 8:0] verifies 5 drafts at dec<=2, 3 drafts at dec=3..4, and
// plain decode at dec=5..8, plus near-max_model_len fallback.
class MultiBucketSpecRunner : public engine::ModelRunner {
public:
  explicit MultiBucketSpecRunner(bool speculative)
      : ModelRunner(8), map_(config()), rows_(map_.storage_rows()) {
    graph_infos_ = {
      {"prefill", 64, 0, true, false, engine::GraphKind::Prefill, 0},
    };
    if (speculative) {
      graph_infos_.push_back(
        {"verify_2", 2 * 6, 6, true, false, engine::GraphKind::Verify, 2});
      graph_infos_.push_back(
        {"verify_4", 4 * 4, 4, true, false, engine::GraphKind::Verify, 4});
      graph_infos_.push_back(
        {"decode_8", 8, 1, true, false, engine::GraphKind::Decode, 8});
    } else {
      graph_infos_.push_back(
        {"decode_8", 8, 1, true, false, engine::GraphKind::Decode, 8});
    }
  }
  engine::AdmitResult admit_request(int64_t slot,
    const std::vector<int64_t>             &ids,
    std::vector<mm::MmFeatureSpec>          mm) override {
    ModelRunner::admit_request(slot, ids, std::move(mm));
    return {map_.attach_prefix(slot, ids)};
  }
  bool can_run(
    int graph, const std::vector<engine::SlotStep> &slots) const override {
    return map_.can_fit(pack(graph, slots).counts);
  }
  engine::DraftOutput propose(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    const auto &info = graph_infos_.at(graph);
    require(info.kind == engine::GraphKind::Verify,
      "propose called on non-verify graph");
    const auto n = info.max_tokens_per_slot - 1;
    ++draft_steps_by_n[n];
    engine::DraftOutput out{3, std::vector<std::vector<int64_t>>(8),
      std::vector<std::vector<float>>(8)};
    for (size_t sid = 0; sid < 8; ++sid) {
      const auto &slot = slots[sid];
      if (slot.tokens.empty())
        continue;
      require(slot.tokens.size() == size_t(n + 1), "bucket draft block width");
      auto value = previous(sid, slot.start_position);
      auto token = slot.tokens[0];
      for (int64_t t = 0; t < n; ++t) {
        const auto pos     = slot.start_position + t;
        value              = advance(value, token, pos);
        const auto correct = predict(value);
        const auto wrong   = correct % 997 + 1;
        const bool miss    = pos % 4 == 3;
        out.candidates[sid].insert(
          out.candidates[sid].end(), {correct, wrong, 998});
        for (int a = 0; a < 3; ++a)
          out.scores[sid].insert(out.scores[sid].end(),
            {miss ? 1.0f : 2.0f, miss ? 3.0f : 0.5f, 0.0f});
        token = correct;
      }
      ++verified_blocks;
    }
    return out;
  }
  engine::StepOutput step(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    return run(graph, slots, /*verifying=*/false);
  }
  engine::StepOutput verify(
    int graph, const std::vector<engine::SlotStep> &slots) override {
    require(graph_infos_.at(graph).kind == engine::GraphKind::Verify,
      "verify on a non-verify graph");
    return run(graph, slots, /*verifying=*/true);
  }
  engine::StepOutput run(
    int graph, const std::vector<engine::SlotStep> &slots, bool verifying) {
    const auto &info  = graph_infos_.at(graph);
    const auto  batch = pack(graph, slots);
    ++steps_by_graph[info.name];
    map_.reserve(batch.counts);
    auto out = engine::empty_step(8);
    if (verifying)
      out.rows.assign(8, 0);
    cache::SlotTokens tokens(8);
    for (size_t sid = 0; sid < 8; ++sid) {
      const auto &slot  = slots[sid];
      auto        value = previous(sid, slot.start_position);
      for (size_t j = 0; j < slot.tokens.size(); ++j) {
        const auto pos          = slot.start_position + int64_t(j);
        value                   = advance(value, slot.tokens[j], pos);
        rows_.at(row(sid, pos)) = value;
        if (verifying || j + 1 == slot.tokens.size()) {
          out.vals[sid].insert(out.vals[sid].end(), {1.0f, 0.5f, 0.1f});
          out.indices[sid].insert(out.indices[sid].end(),
            {predict(value), int64_t((value + 23) % 997 + 1),
              int64_t((value + 47) % 997 + 1)});
          if (!out.rows.empty())
            ++out.rows[sid];
        }
      }
      if (verifying && !slot.tokens.empty())
        pending_[sid].assign(slot.tokens.begin(), slot.tokens.end());
      else
        tokens[sid] = slot.tokens;
    }
    map_.commit(tokens);
    return out;
  }
  void accept(const std::vector<int64_t> &committed) override {
    bool any_pending = false;
    for (const auto &p : pending_)
      any_pending |= !p.empty();
    require(any_pending, "accept without pending speculation");
    cache::SlotTokens tokens(8);
    for (size_t sid = 0; sid < 8; ++sid)
      if (!pending_[sid].empty()) {
        tokens[sid] =
          std::span<const int64_t>(pending_[sid]).first(committed[sid]);
      }
    map_.commit(tokens);
    for (auto &p : pending_)
      p.clear();
  }
  void reset_slot(int64_t slot) override {
    map_.reset_slot(slot);
    clear_request_state(slot);
  }
  cache::KVCacheInfo kv_cache_info() const override {
    return map_.info();
  }

  std::map<int64_t, int64_t>     draft_steps_by_n;
  std::map<std::string, int64_t> steps_by_graph;
  int64_t                        verified_blocks = 0;

private:
  static cache::SlotMapConfig config() {
    cache::SlotMapConfig cfg;
    cfg.slots          = 8;
    cfg.capacity       = 256;
    cfg.block_size     = 128;
    cfg.paged          = true;
    cfg.num_pages      = 32;
    cfg.padding_tokens = 64;
    cfg.prefix_caching = false;
    return cfg;
  }
  engine::TokenBatch pack(
    int graph, const std::vector<engine::SlotStep> &slots) const {
    const auto &info = graph_infos_.at(graph);
    return engine::pack_tokens(
      info, slots, 8, info.kind != engine::GraphKind::Prefill);
  }
  int64_t row(size_t sid, int64_t pos) const {
    return map_.physical_row(int64_t(sid), pos);
  }
  uint64_t previous(size_t sid, int64_t start) const {
    return start ? rows_.at(row(sid, start - 1)) : 0;
  }
  static uint64_t advance(uint64_t value, int64_t token, int64_t pos) {
    return (value * 17 + uint64_t(token) + uint64_t(pos)) % 100003;
  }
  static int64_t predict(uint64_t value) {
    return int64_t(value % 997 + 1);
  }

  cache::PagedSlotMap                 map_;
  std::vector<uint64_t>               rows_;
  std::array<std::vector<int64_t>, 8> pending_;
};

static void scheduler_per_bucket_num_draft() {
  auto run_all = [&](bool speculative) {
    server::ServerConfig cfg;
    cfg.max_model_len   = 256;
    cfg.decode_num_seqs = 8;
    auto  runner        = std::make_unique<MultiBucketSpecRunner>(speculative);
    auto *raw           = runner.get();
    server::Scheduler    scheduler(cfg, std::move(runner));
    tests::RecordingSink sink;
    // 8 requests with staggered lengths so active decode drops 8 -> 4 -> 2 ->
    // 0. Request 0 has prompt 246 + max_tokens 15 -> crosses
    // near-max_model_len!
    const int lengths[8] = {246, 20, 20, 20, 20, 20, 20, 20};
    const int max_tok[8] = {15, 45, 25, 25, 8, 8, 8, 8};
    for (int i = 0; i < 8; ++i) {
      auto req                 = request(i, lengths[i], 0.0f);
      req->sampling.max_tokens = max_tok[i];
      req->sampling.stop_token_ids.clear();
      scheduler.handle_add(std::move(req), sink);
    }
    int steps = 0;
    while (scheduler.has_work()) {
      require(++steps < 10000, "per-bucket run did not finish");
      scheduler.step(sink);
    }
    require(sink.finished.size() == 8, "per-bucket requests lost");
    if (speculative) {
      require(raw->steps_by_graph["decode_8"] > 0,
        "dec=5..8 must use plain decode_8 bucket");
      require(
        raw->draft_steps_by_n[3] > 0, "dec=3..4 must propose n=3 via verify_4");
      require(
        raw->draft_steps_by_n[5] > 0, "dec=1..2 must propose n=5 via verify_2");
      require(scheduler.speculation().blocks == raw->verified_blocks,
        "speculation.blocks must accumulate exact verified block count");
    }
    return std::make_pair(sink.tokens, sink.finished);
  };
  const auto ref  = run_all(false);
  const auto spec = run_all(true);
  require(spec == ref,
    "per-bucket speculative scheduler must match plain greedy decode");
}

// vLLM V1 wire contract: FinishReason::Stop must include the terminal stop
// token at the end of new_token_ids (vllm-rs strips the final element via
// split_last() unless include_stop_str_in_output is set). When a speculative
// verify block emits [..., T_last, eos], omitting eos drops T_last.
static void stop_token_wire_contract() {
  struct WireSink : server::OutputSink {
    std::vector<server::Output> outputs;
    void send_outputs(const server::OutputBatch &batch) override {
      for (const auto &out : batch.outputs)
        outputs.push_back(out);
    }
    void send_utility(uint64_t, const nlohmann::json &) override {}
    void sync_tokens(std::vector<int64_t> &) override {}
    bool all_have_capacity(bool local) override {
      return local;
    }
  };

  class ScriptedRunner : public engine::ModelRunner {
  public:
    ScriptedRunner(bool speculative, std::vector<int64_t> seq)
        : ModelRunner(1), seq_(std::move(seq)) {
      graph_infos_.push_back(
        {"prefill", 32, 0, true, false, engine::GraphKind::Prefill, 0});
      if (speculative)
        graph_infos_.push_back(
          {"verify", 4, 4, true, false, engine::GraphKind::Verify, 1});
      else
        graph_infos_.push_back(
          {"decode", 1, 1, true, false, engine::GraphKind::Decode, 1});
    }
    bool can_run(int, const std::vector<engine::SlotStep> &) const override {
      return true;
    }
    void               reset_slot(int64_t) override {}
    engine::StepOutput step(
      int, const std::vector<engine::SlotStep> &slots) override {
      auto out = engine::empty_step(1);
      if (!slots[0].tokens.empty()) {
        out.vals[0]    = {1.0f};
        out.indices[0] = {next_token()};
      }
      return out;
    }
    engine::DraftOutput propose(
      int, const std::vector<engine::SlotStep> &) override {
      engine::DraftOutput out;
      out.top_k = 1;
      out.candidates.resize(1);
      out.scores.resize(1);
      for (int j = 0; j < 3; ++j) {
        const auto tok = pos_ + j < seq_.size() ? seq_[pos_ + j] : int64_t{777};
        out.candidates[0].push_back(tok);
        out.scores[0].push_back(1.0f);
      }
      return out;
    }
    engine::StepOutput verify(
      int, const std::vector<engine::SlotStep> &) override {
      auto out = engine::empty_step(1);
      out.rows = {4};
      for (int j = 0; j < 4; ++j) {
        out.vals[0].push_back(1.0f);
        out.indices[0].push_back(
          pos_ + j < seq_.size() ? seq_[pos_ + j] : int64_t{777});
      }
      return out;
    }
    void accept(const std::vector<int64_t> &committed) override {
      pos_ += static_cast<size_t>(committed[0]);
    }

  private:
    int64_t next_token() {
      return pos_ < seq_.size() ? seq_[pos_++] : int64_t{777};
    }
    std::vector<int64_t> seq_;
    size_t               pos_ = 0;
  };

  auto run_case = [](bool speculative, std::vector<int64_t> seq,
                    int64_t max_tokens) {
    server::ServerConfig cfg;
    cfg.max_model_len   = 64;
    cfg.decode_num_seqs = 1;
    server::Scheduler scheduler(
      cfg, std::make_unique<ScriptedRunner>(speculative, std::move(seq)));
    WireSink sink;
    auto     req               = std::make_unique<server::Request>();
    req->request_id            = "wire";
    req->prompt_token_ids      = {1, 2, 3};
    req->sampling.temperature  = 0.0f;
    req->sampling.top_k        = 1;
    req->sampling.max_tokens   = max_tokens;
    req->sampling.eos_token_id = 999;
    scheduler.handle_add(std::move(req), sink);
    for (int step = 0; scheduler.has_work(); ++step) {
      require(step < 32, "scripted stop wire test did not finish");
      scheduler.step(sink);
    }
    require(!sink.outputs.empty(), "expected at least one wire output");
    return sink.outputs;
  };

  // 1. Speculative block [101, 102, 999] after prefill token 100.
  {
    const auto outs = run_case(true, {100, 101, 102, 999, 103}, 16);
    require(outs.size() == 2, "expected prefill + terminal verify output");
    require(outs[0].new_token_ids == std::vector<int64_t>({100})
        && !outs[0].finish_reason.has_value(),
      "unexpected prefill output");
    const auto &term = outs[1];
    require(term.finish_reason == server::FinishReason::Stop,
      "expected FinishReason::Stop");
    require(term.stop_reason_token == std::optional<int64_t>(999),
      "expected stop_reason_token == eos");
    require(term.new_token_ids == std::vector<int64_t>({101, 102, 999}),
      "speculative Stop must trail new_token_ids with eos so frontend "
      "split_last() preserves 102");
  }

  // 2. Speculative block hitting eos at position 0 ([999]) after prefill 100.
  {
    const auto outs = run_case(true, {100, 999, 101, 102}, 16);
    require(outs.size() == 2, "expected prefill + terminal verify output");
    const auto &term = outs[1];
    require(term.finish_reason == server::FinishReason::Stop
        && term.stop_reason_token == std::optional<int64_t>(999)
        && term.new_token_ids == std::vector<int64_t>({999}),
      "position-0 speculative Stop must emit [eos]");
  }

  // 3. Plain non-speculative decode hitting eos after 100, 101.
  {
    const auto outs = run_case(false, {100, 101, 999}, 16);
    require(outs.size() == 3, "expected prefill + decode + terminal stop");
    const auto &term = outs[2];
    require(term.finish_reason == server::FinishReason::Stop
        && term.stop_reason_token == std::optional<int64_t>(999)
        && term.new_token_ids == std::vector<int64_t>({999}),
      "non-speculative Stop must emit [eos]");
  }

  // 4. Speculative block hitting max_tokens mid-block (100 + [101, 102]).
  {
    const auto outs = run_case(true, {100, 101, 102, 103, 104}, 3);
    require(outs.size() == 2, "expected prefill + terminal length output");
    const auto &term = outs[1];
    require(term.finish_reason == server::FinishReason::Length
        && !term.stop_reason_token.has_value()
        && term.new_token_ids == std::vector<int64_t>({101, 102}),
      "speculative Length must emit exact tokens up to max_tokens");
  }
}

int main() {
  try {
    distribution_is_lossless(false);
    distribution_is_lossless(true);
    greedy_prefix();
    scheduler_matches_greedy_decode();
    scheduler_sampling_completes();
    scheduler_per_bucket_num_draft();
    stop_token_wire_contract();
    std::cout << "PASS speculative sampling: lossless strict/rejection, "
                 "greedy prefix, scheduler parity under preemption, "
                 "per-bucket num_draft, stop/max_tokens wire contract\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
