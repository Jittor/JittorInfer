// Host-only checks for request sampling semantics: stop tokens, minimum
// length masking, and the scheduler paths that consume them.
#include "../server/scheduler.hpp"
#include "recording-sink.hpp"
#include <iostream>

using namespace finer;

static void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

static void stop_tokens() {
  auto require_stop = [](
                        bool ok) { require(ok, "EOS stop contract mismatch"); };
  using finer::server::SamplingParams;
  // The frontend retains model EOS IDs in _all_stop_token_ids even when
  // ignore_eos clears _eos_token_id and omits model stop IDs.
  nlohmann::json ignored{{"_eos_token_id", nullptr},
    {"_all_stop_token_ids", {99, 77, 42}}, {"stop_token_ids", {42}}};
  auto           p = SamplingParams::from_msgpack(ignored);
  require_stop(!p.is_stop_token(99) && !p.is_stop_token(77)
    && p.is_stop_token(42) && !p.is_stop_token(1));
  ignored.erase("_eos_token_id");
  require_stop(!SamplingParams::from_msgpack(ignored).is_stop_token(99));
  auto normal = SamplingParams::from_msgpack({{"_eos_token_id", 99},
    {"_all_stop_token_ids", {99, 77, 42}}, {"stop_token_ids", {77, 42}}});
  require_stop(normal.is_stop_token(99) && normal.is_stop_token(77)
    && normal.is_stop_token(42) && !normal.is_stop_token(1));
}

static void sampling() {
  // Non-contiguous IDs catch confusion between vocabulary IDs and positions.
  const float   vals[] = {100.f, 90.f, 80.f, 1.f, 0.f};
  const int64_t ids[]  = {99, 77, 42, 1234, 5678};
  auto          sp     = server::SamplingParams::from_msgpack(
    {{"min_tokens", 3}, {"_eos_token_id", 99}, {"stop_token_ids", {42}},
                   {"_all_stop_token_ids", {99, 77, 42}}});
  std::mt19937_64 rng(42);
  sp.temperature = 0;
  require(server::sample_logits(vals, ids, 5, sp, rng, 0) == 1234,
    "greedy did not mask all stop IDs");
  require(server::sample_logits(vals, ids, 5, sp, rng, 2) == 1234,
    "EOS unmasked before min_tokens");
  require(server::sample_logits(vals, ids, 5, sp, rng, 3) == 99,
    "EOS not restored at min_tokens");
  sp.temperature = 0.8f;
  sp.top_k       = 1;
  sp.top_p       = 0.1f;
  for (int i = 0; i < 32; ++i)
    require(server::sample_logits(vals, ids, 5, sp, rng, 1) == 1234,
      "mask must precede top-k/top-p");
  sp.top_k = 0;
  sp.top_p = 1;
  for (int i = 0; i < 128; ++i) {
    const auto token = server::sample_logits(vals, ids, 5, sp, rng, 1);
    require(token == 1234 || token == 5678, "stochastic sampled stop ID");
  }
  require(!server::sample_logits(vals, ids, 3, sp, rng, 0),
    "all masked candidates must fail");
  require(!server::sample_logits(vals, ids, 0, sp, rng, 0),
    "empty candidates must fail");
  sp.temperature = 0;
  sp.min_tokens  = 0;
  require(server::sample_logits(vals, ids, 5, sp, rng, 0) == 99,
    "default sampling changed");
  sp.min_tokens   = 3;
  sp.eos_token_id = -1; // ignore_eos retains the complete masking set.
  sp.stop_token_ids.clear();
  require(server::sample_logits(vals, ids, 5, sp, rng, 0) == 1234,
    "ignore_eos lost minimum-length masking");
  require(server::sample_logits(vals, ids, 5, sp, rng, 3) == 99,
    "ignore_eos did not restore EOS sampling");
  sp.all_stop_token_ids.clear();
  sp.eos_token_id = 99;
  sp.stop_token_ids.insert(77);
  require(server::sample_logits(vals, ids, 5, sp, rng, 0) == 42,
    "missing complete stop set lost explicit EOS/stop masking");
}

static void speculative_min_tokens() {
  // 3 rows (N=2 drafts): each row has EOS=99 ranked above 1234.
  const std::vector<float>   vals = {100.f, 1.f, 100.f, 1.f, 100.f, 1.f};
  const std::vector<int64_t> ids  = {99, 1234, 99, 1234, 99, 1234};
  auto                       sp   = server::SamplingParams::from_msgpack(
    {{"min_tokens", 3}, {"_eos_token_id", 99}, {"_all_stop_token_ids", {99}}});
  sp.temperature = 0.0f;
  std::mt19937_64 rng(7);

  // Starting at generated_tokens=1:
  //   row 0 (gen=1 < 3) -> masked EOS, target picks 1234 (draft 1234 accepted)
  //   row 1 (gen=2 < 3) -> masked EOS, target picks 1234 (draft 99 rejected!)
  {
    const std::vector<int64_t> drafts = {1234, 99};
    server::speculative::Walk  walk{drafts, {}};
    const auto                 v = server::speculative::verify(
      vals, ids, 2, drafts, walk, sp, false, rng, /*generated_tokens=*/1);
    require(!v.exhausted && v.accepted == 1
        && v.tokens == std::vector<int64_t>({1234, 1234}),
      "speculative greedy must reject drafted EOS before min_tokens");
  }
  // Starting at generated_tokens=1 with drafts={1234, 1234}:
  //   row 0 (gen=1) -> 1234 accepted
  //   row 1 (gen=2) -> 1234 accepted
  //   row 2 (gen=3 >= 3) -> EOS unmasked, bonus token is 99!
  {
    const std::vector<int64_t> drafts = {1234, 1234};
    server::speculative::Walk  walk{drafts, {}};
    const auto                 v = server::speculative::verify(
      vals, ids, 2, drafts, walk, sp, false, rng, /*generated_tokens=*/1);
    require(!v.exhausted && v.accepted == 2
        && v.tokens == std::vector<int64_t>({1234, 1234, 99}),
      "speculative bonus row must unmask EOS once generated_tokens == "
      "min_tokens");
  }
  // Rejection policy with stochastic temperature must also reject drafted EOS
  // before min_tokens (p(99) == 0).
  {
    sp.temperature                    = 0.8f;
    sp.top_p                          = 1.0f;
    const std::vector<int64_t> drafts = {99, 1234};
    server::speculative::Walk  walk{
      drafts, {{{99, 1234}, {0.99, 0.01}}, {{99, 1234}, {0.5, 0.5}}}};
    for (int i = 0; i < 32; ++i) {
      const auto v = server::speculative::verify(
        vals, ids, 2, drafts, walk, sp, true, rng, /*generated_tokens=*/0);
      require(!v.exhausted && v.accepted == 0
          && v.tokens == std::vector<int64_t>({1234}),
        "speculative rejection must never accept EOS before min_tokens");
    }
  }
  // Exhausted candidates (only EOS in top-k) sets verdict.exhausted.
  {
    const std::vector<float>   only_eos_v = {100.f, 100.f, 100.f};
    const std::vector<int64_t> only_eos_i = {99, 99, 99};
    const std::vector<int64_t> drafts     = {99, 99};
    server::speculative::Walk  walk{drafts, {}};
    const auto v = server::speculative::verify(only_eos_v, only_eos_i, 1,
      drafts, walk, sp, false, rng, /*generated_tokens=*/0);
    require(v.exhausted,
      "speculative verify must flag exhausted when all candidates are masked");
  }
}

class StopRunner : public engine::ModelRunner {
public:
  StopRunner(bool preempt, bool only_eos)
      : ModelRunner(2), preempt_(preempt), only_eos_(only_eos) {
    graph_infos_ = {
      {"prefill", 2, 0, true, false, engine::GraphKind::Prefill, 0},
      {"decode", 2, 1, true, false, engine::GraphKind::Decode, 2},
    };
  }
  bool can_run(int, const std::vector<engine::SlotStep> &slots) const override {
    // Preempt the newest request once both slots are decoding.
    return !(preempt_ && steps_ == 5 && !slots[0].tokens.empty()
      && !slots[1].tokens.empty());
  }
  engine::StepOutput step(
    int, const std::vector<engine::SlotStep> &slots) override {
    ++steps_;
    auto out = engine::empty_step(2);
    for (size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].tokens.empty())
        continue;
      out.vals[i]    = {100.f};
      out.indices[i] = {99};
      if (!only_eos_) {
        out.vals[i].push_back(1.f);
        out.indices[i].push_back(1234);
      }
    }
    return out;
  }
  void reset_slot(int64_t slot) override {
    ++resets;
    clear_request_state(slot);
  }
  int resets = 0;

private:
  int  steps_ = 0;
  bool preempt_, only_eos_;
};

static void scheduler_case(
  int min_tokens, int max_tokens, bool preempt = false, bool only_eos = false) {
  server::ServerConfig cfg;
  cfg.decode_num_seqs         = 2;
  cfg.max_model_len           = 32;
  auto                 runner = std::make_unique<StopRunner>(preempt, only_eos);
  auto                *probe  = runner.get();
  server::Scheduler    scheduler(cfg, std::move(runner));
  tests::RecordingSink sink;
  for (const auto *id : {"first", "second"}) {
    auto req                   = std::make_unique<server::Request>();
    req->request_id            = id;
    req->prompt_token_ids      = {1, 2, 3};
    req->sampling.temperature  = 0;
    req->sampling.min_tokens   = min_tokens;
    req->sampling.max_tokens   = max_tokens;
    req->sampling.eos_token_id = 99;
    scheduler.handle_add(std::move(req), sink);
  }
  for (int i = 0; scheduler.has_work(); ++i) {
    require(i < 40, "minimum length request failed to finish");
    scheduler.step(sink);
  }
  const auto           reason = only_eos ? server::FinishReason::Error
              : min_tokens >= max_tokens ? server::FinishReason::Length
                                         : server::FinishReason::Stop;
  const auto           count  = only_eos ? 0 : std::min(min_tokens, max_tokens);
  std::vector<int64_t> expected(count, 1234);
  if (reason == server::FinishReason::Stop)
    expected.push_back(99);
  for (const auto *id : {"first", "second"}) {
    require(sink.finished.at(id) == reason, "wrong finish reason");
    require(sink.tokens.at(id) == expected,
      "prompt/replay counted toward min_tokens or stop wire token mismatch");
  }
  require(probe->resets == (preempt ? 3 : 2),
    "preemption or request cleanup did not occur");
}

int main() {
  try {
    stop_tokens();
    sampling();
    speculative_min_tokens();
    scheduler_case(0, 8);
    scheduler_case(1, 8);
    scheduler_case(3, 8);
    scheduler_case(3, 8, true);
    scheduler_case(3, 3);
    scheduler_case(3, 2);
    scheduler_case(3, 8, false, true);
    std::cout << "PASS sampling: stop tokens, min_tokens masking, "
                 "speculative verify, preemption and limits\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
