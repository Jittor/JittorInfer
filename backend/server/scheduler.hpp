#pragma once

/// @file scheduler.hpp
/// @brief Slot pool + request scheduler. 调度策略与请求语义的唯一归属地：
/// 谁跑、跑多少、何时停、CPU 采样都在这里；对 runner 的全部认知是
/// graph_infos() 一张表 + admit_request/reset_slot/step 三个入口。

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../engine/model-runner.hpp"
#include "config.hpp"
#include "output-sink.hpp"
#include "sampling.hpp"
#include "speculative.hpp"

namespace finer::server {

/// 调度侧的项视图：只有区间（代价 = length），**没有像素**。scheduler 只知道
/// "本步窗口覆盖到了第几项"；像素、网格、哈希都在 runner 那边（准入时单项 move
/// 过去）。项是原子的：区间就是调度边界，绝不在项内切。
struct MmSpan {
  int64_t offset = 0;
  int64_t length = 0;
};

/// Cumulative speculative decoding counters (one block per slot and step).
struct SpecStats {
  int64_t blocks = 0, proposed = 0, accepted = 0;

  double acceptance() const {
    return proposed ? static_cast<double>(accepted) / proposed : 0.0;
  }
  // Tokens emitted per verified block, including the bonus token.
  double mean_length() const {
    return blocks ? static_cast<double>(accepted + blocks) / blocks : 0.0;
  }
};

struct Slot {
  std::unique_ptr<Request> req;
  SlotStatus               status = SlotStatus::FREE;
  int64_t                  cursor = 0;
  /// 采样随机源：**每个请求一个**，准入时按 `sampling.seed` 播种并在抢占重放
  /// 期间保持不变（仅最后一步新 token 消费 RNG，重放不推进状态）。普通单 token
  /// decode 与 greedy（temperature == 0）下输出与批组成无关；开启投机解码（尤其
  /// 是按活跃并发动态切换 `num_draft` 档位）时，每个已输出 token 消耗的随机步数
  /// 取决于接受轨迹与当前档位宽度，非 greedy 仅在相同调度轨迹下可复现。
  std::mt19937_64 rng;
  /// 本请求的多模态项区间（准入时登记；纯文本为空）。
  std::vector<MmSpan> mm;
  // Replay history includes already emitted generated tokens. Only its final
  // row may produce a new sample; intermediate replay never advances the RNG.
  std::vector<int64_t>        history;
  uint64_t                    arrival = 0;
  bool                        resumed = false; // Readmitted after preemption.
  std::optional<PrefillStats> prefill_stats;

  bool is_free() const {
    return status == SlotStatus::FREE;
  }

  void assign(std::unique_ptr<Request> r) {
    req    = std::move(r);
    status = SlotStatus::PREFILLING;
    cursor = 0;
    req->generated_ids.clear();
    req->next_token = 0;
    history         = req->prompt_token_ids;
    // 播种在此（handle_add 已把缺省值填成 cfg.seed，所以这里必然 >= 0）。
    rng.seed(static_cast<uint64_t>(req->sampling.seed));
    mm.clear();
  }

  void reset() {
    req.reset();
    prefill_stats.reset();
    mm.clear();
    status = SlotStatus::FREE;
    history.clear();
  }
};

class Scheduler {
public:
  Scheduler(
    const ServerConfig &cfg, std::unique_ptr<engine::ModelRunner> runner)
      : cfg_(cfg), slots_(cfg.decode_num_seqs), runner_(std::move(runner)) {
    graph_infos_ = runner_->graph_infos();
  }

  void handle_add(std::unique_ptr<Request> req, OutputSink &transport);
  void handle_abort(
    const std::vector<std::string> &request_ids, OutputSink &transport);
  void handle_utility(
    uint64_t call_id, const std::string &method, OutputSink &transport);

  bool step(OutputSink &transport);
  /// Current gauges plus prefix counters accumulated since the last call.
  SchedulerStats take_stats();

  /// Flush changes even when the last request just finished or was aborted.
  /// Idle polls without changes must not resend additive prefix counters.
  void publish_stats(OutputSink &transport) {
    if (!stats_pending_)
      return;
    auto batch            = make_output_batch();
    batch.scheduler_stats = take_stats();
    transport.send_outputs(batch);
  }

  bool has_work() const {
    return !waiting_.empty() || has_active_slots();
  }
  uint64_t preemptions() const {
    return preemptions_;
  }
  const SpecStats &speculation() const {
    return spec_;
  }

private:
  bool has_active_slots() const {
    for (const auto &s : slots_)
      if (!s.is_free())
        return true;
    return false;
  }

  int64_t allocate_slot();

  // New and suspended requests enter through the same execution-state setup,
  // but the request's sampling/output state is never reinitialized on resume.
  void admit_to_slot(int64_t sid, Slot pending, OutputSink &transport) {
    stats_pending_ = true;
    auto &slot     = pending;
    slot.mm.clear();
    // 调度侧先留一份**区间**视图；重负载（像素/网格）随 mm_features move 给
    // runner —— 准入之后 scheduler 不再持有像素（R2）。
    for (const auto &f : slot.req->mm_features)
      slot.mm.push_back({f.mm_offset, f.mm_length});
    if (!slot.mm.empty())
      spdlog::debug(
        "[mm] request_id={} {} 项", slot.req->request_id, slot.mm.size());
    engine::AdmitResult admit;
    try {
      admit = runner_->admit_request(
        sid, slot.history, std::move(slot.req->mm_features));
    } catch (const engine::RequestRejected &e) {
      spdlog::warn(
        "[request] request_id={} rejected: {}", slot.req->request_id, e.what());
      send_terminal(
        slot.req->request_id, FinishReason::Error, std::nullopt, transport);
      return;
    }
    // 跳过 runner 返回的已计算前缀（不支持复用时为 0）：prefill 的
    // 分配按 prompt.size() - cursor 计算，天然只喂后缀。
    slot.cursor        = admit.cache_hint_len;
    slot.status        = SlotStatus::PREFILLING;
    auto      &stats   = prefix_stats_;
    const auto queries = static_cast<uint64_t>(slot.history.size());
    const auto hits    = static_cast<uint64_t>(admit.cache_hint_len);
    if (slot.resumed) {
      ++stats.preempted_requests;
      stats.preempted_queries += queries;
      stats.preempted_hits += hits;
    } else {
      slot.prefill_stats = PrefillStats{queries, hits};
      ++stats.requests;
      stats.queries += queries;
      stats.hits += hits;
    }
    slots_[sid] = std::move(pending);
  }

  void preempt(int64_t sid) {
    auto &slot = slots_[sid];
    spdlog::debug(
      "[preempt] request_id={} cursor={}", slot.req->request_id, slot.cursor);
    slot.req->mm_features = runner_->take_request_state(sid);
    slot.history          = slot.req->prompt_token_ids;
    slot.history.insert(slot.history.end(), slot.req->generated_ids.begin(),
      slot.req->generated_ids.end());
    runner_->reset_slot(sid);
    auto pending    = std::move(slot);
    slot            = Slot{};
    pending.resumed = true;
    auto it         = std::find_if(waiting_.begin(), waiting_.end(),
              [&](const Slot &other) { return other.arrival > pending.arrival; });
    waiting_.insert(it, std::move(pending));
    ++preemptions_;
    // Drain survivors before readmitting: otherwise the same request can pin
    // its prefix again every step and cause an endless recomputation cycle.
    draining_ = true;
  }

  // Score prefill graphs: prefill can split remaining prompt rows across steps.
  int64_t prefill_score(
    const engine::GraphInfo &g, const std::vector<int64_t> &limits) const {
    if (!g.supports(engine::GraphKind::Prefill))
      return -1;
    const auto budget = g.max_total_tokens;
    int64_t    score  = 0;
    for (auto limit : limits) {
      if (g.max_tokens_per_slot > 0)
        limit = std::min(limit, g.max_tokens_per_slot);
      score += std::min(limit, budget - score);
    }
    return score;
  }

  int select_prefill_graph(const std::vector<int64_t> &limits) const {
    int     best       = -1;
    int64_t best_score = 0;
    for (size_t i = 0; i < graph_infos_.size(); ++i) {
      const auto &g     = graph_infos_[i];
      const auto  score = prefill_score(g, limits);
      if (score <= 0)
        continue;
      if (best < 0 || score > best_score
        || (score == best_score
          && (g.dynamic_shape != graph_infos_[best].dynamic_shape
              ? !g.dynamic_shape
              : g.max_total_tokens < graph_infos_[best].max_total_tokens))) {
        best       = static_cast<int>(i);
        best_score = score;
      }
    }
    if (best < 0)
      throw std::runtime_error("Scheduler: no graph can serve active slots");
    return best;
  }

  // Select the tightest decode/verify bucket that fits num_decode active slots.
  // When Decode and Verify share the same bucket size, prefer Verify; the
  // caller runs 1 token/slot on it if any slot is near max_model_len.
  int select_decode_graph(int64_t num_decode) const {
    using engine::GraphKind;
    int     best      = -1;
    int64_t best_seqs = 0;
    for (size_t i = 0; i < graph_infos_.size(); ++i) {
      const auto &g = graph_infos_[i];
      if (!g.supports(GraphKind::Decode))
        continue;
      assert(g.max_seqs > 0);
      const auto seqs = g.max_seqs;
      if (seqs < num_decode)
        continue;
      bool better = best < 0 || seqs < best_seqs;
      if (!better && seqs == best_seqs) {
        const auto &cur = graph_infos_[best];
        if (g.dynamic_shape != cur.dynamic_shape)
          better = !g.dynamic_shape;
        else if (g.kind != cur.kind)
          better = g.kind == GraphKind::Verify;
        else
          better = g.max_total_tokens < cur.max_total_tokens;
      }
      if (better) {
        best      = static_cast<int>(i);
        best_seqs = seqs;
      }
    }
    if (best < 0)
      throw std::runtime_error("Scheduler: no graph can serve active slots");
    return best;
  }

  struct StepPlan {
    int                               graph_index = -1;
    bool                              verify      = false;
    int64_t                           num_draft   = 0;
    int                               num_prefill = 0;
    int                               num_decode  = 0;
    std::vector<engine::SlotStep>     slot_steps;
    std::vector<std::vector<int64_t>> chunks;

    explicit StepPlan(size_t n) : slot_steps(n), chunks(n) {}
    void reset() {
      graph_index = -1;
      verify      = false;
      num_draft   = 0;
      num_prefill = 0;
      num_decode  = 0;
      std::fill(slot_steps.begin(), slot_steps.end(), engine::SlotStep{});
    }
  };
  using Clock = std::chrono::high_resolution_clock;
  // When the graph was launched and when its outputs reached the host.
  struct GraphTimes {
    Clock::time_point launch, done;
  };

  // Markers sharing sync_tokens() with vocab IDs (rank0's values win).
  static constexpr int64_t kNoToken     = -1; // No output row this step.
  static constexpr int64_t kNoCandidate = -2; // min_tokens masked all of TopK.

  void       plan_prefill(StepPlan &plan) const;
  void       plan_decode(int64_t active_dec, StepPlan &plan) const;
  GraphTimes run_plain(
    const StepPlan &plan, OutputSink &transport, OutputBatch &out_batch);
  GraphTimes run_verify(
    StepPlan &plan, OutputSink &transport, OutputBatch &out_batch);
  void fail_no_candidate(size_t i, OutputSink &transport);

  /// 把本步涉及的多模态项派给 runner。
  void dispatch_vision(const std::vector<engine::SlotStep> &slot_steps);

  void free_slot(int64_t slot_id) {
    stats_pending_ = true;
    slots_[slot_id].reset();
    runner_->reset_slot(slot_id);
  }
  void send_terminal(const std::string &request_id, FinishReason reason,
    std::optional<int64_t> stop_token, OutputSink &transport,
    std::optional<int64_t>      last_token    = std::nullopt,
    std::optional<PrefillStats> prefill_stats = std::nullopt,
    std::span<const int64_t>    leading       = {});
  void process_new_tokens(size_t i, std::span<const int64_t> tokens,
    OutputSink &transport, OutputBatch &out_batch);
  void log_speculation(int64_t proposed, int64_t accepted, int64_t blocks);

  ServerConfig                         cfg_;
  std::vector<Slot>                    slots_;
  std::deque<Slot>                     waiting_;
  uint64_t                             next_arrival_ = 0;
  uint64_t                             preemptions_  = 0;
  bool                                 draining_     = false;
  PrefixCacheStats                     prefix_stats_;
  bool                                 stats_pending_ = false;
  std::unique_ptr<engine::ModelRunner> runner_;
  std::vector<engine::GraphInfo>       graph_infos_; // 构造后不变的规划视图
  // Cumulative speculation counters, logged periodically.
  // TODO: report them to the frontend (vLLM spec_decoding_stats in
  // SchedulerStats) once the wire protocol carries them.
  int64_t   spec_steps_ = 0;
  SpecStats spec_;
};

// Implementation

inline void Scheduler::handle_add(
  std::unique_ptr<Request> req, OutputSink &transport) {
  // wire 层解不通的请求在这里收尾：不占槽、不排队（reason 由 protocol
  // 层给出）。
  if (!req->decode_error.empty()) {
    spdlog::warn(
      "[request] request_id={} 拒绝：{}", req->request_id, req->decode_error);
    send_terminal(
      req->request_id, FinishReason::Error, std::nullopt, transport);
    return;
  }

  // Config defaults for params the client didn't specify
  auto &s = req->sampling;
  if (s.temperature < 0)
    s.temperature = cfg_.temperature;
  if (s.top_p <= 0.0f
    || s.top_p > 1.0f) // 0 会穿过 TopP 的 (0,1] 校验、采样时抛
    s.top_p = cfg_.top_p;
  if (s.top_k < 0)
    s.top_k = cfg_.top_k;
  if (s.max_tokens <= 0)
    s.max_tokens = cfg_.max_new_tokens;
  if (s.seed < 0)
    s.seed = static_cast<int64_t>(cfg_.seed);
  // 惩罚类
  // 只是解析了、没有实现——非默认值时大声说清楚，别静默忽略。
  if (s.frequency_penalty != 0.0f || s.presence_penalty != 0.0f
    || s.repetition_penalty != 1.0f)
    spdlog::warn(
      "[sampling] request_id={} frequency/presence/repetition_penalty "
      "尚未实现，忽略",
      req->request_id);
  if (req->prompt_token_ids
        .empty()) { // 空 prompt 会永久挂在 PREFILLING（无 logits 可采）
    spdlog::warn("[request] request_id={} 空 prompt，拒绝", req->request_id);
    send_terminal(
      req->request_id, FinishReason::Error, std::nullopt, transport);
    return;
  }
  if (req->prompt_token_ids.size() > static_cast<size_t>(cfg_.max_model_len)) {
    spdlog::warn(
      "[request] request_id={} prompt exceeds context", req->request_id);
    send_terminal(
      req->request_id, FinishReason::Error, std::nullopt, transport);
    return;
  }
  spdlog::debug("[request] start request_id={} prompt_len={} max_tokens={}",
    req->request_id, req->prompt_token_ids.size(), s.max_tokens);
  Slot pending;
  pending.assign(std::move(req));
  stats_pending_  = true;
  pending.arrival = next_arrival_++;
  auto sid        = allocate_slot();
  if (sid < 0 || draining_ || !waiting_.empty()) {
    waiting_.push_back(std::move(pending));
    return;
  }
  admit_to_slot(sid, std::move(pending), transport);
}

inline void Scheduler::handle_abort(
  const std::vector<std::string> &request_ids, OutputSink &transport) {
  for (const auto &rid : request_ids) {
    bool found = false;
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
      if (it->req->request_id == rid) {
        waiting_.erase(it);
        stats_pending_ = true;
        found          = true;
        break;
      }
    }
    if (found) {
      send_terminal(rid, FinishReason::Abort, std::nullopt, transport);
      continue;
    }
    for (auto &slot : slots_) {
      if (!slot.is_free() && slot.req->request_id == rid) {
        send_terminal(
          slot.req->request_id, FinishReason::Abort, std::nullopt, transport);
        free_slot(&slot - slots_.data());
        break;
      }
    }
  }
}

inline void Scheduler::handle_utility(
  uint64_t call_id, const std::string &method, OutputSink &transport) {
  using nlohmann::json;
  // vLLM-compat: single-wave DP and no sleep mode; prefix reset is real.
  json result;
  if (method == "is_sleeping" || method == "is_scheduler_paused")
    result = false;
  else if (method == "get_supported_tasks")
    result = json::array({"generate"});
  else if (method == "reset_prefix_cache") {
    // Like vLLM, fails while running requests hold cached blocks; the
    // running-request reset argument is not supported. Every TP rank sees
    // the same request stream, so all ranks reach the same answer.
    const bool reset = runner_->reset_prefix_cache();
    prefix_stats_.reset |= reset;
    stats_pending_ |= reset;
    result = reset;
  } else
    result = nullptr;
  transport.send_utility(call_id, result);
}

inline SchedulerStats Scheduler::take_stats() {
  stats_pending_ = false;
  SchedulerStats stats;
  stats.num_waiting_reqs = waiting_.size();
  for (const auto &s : slots_)
    if (!s.is_free())
      stats.num_running_reqs++;
  stats.kv_cache_usage = runner_->kv_cache_info().usage;
  stats.prefix_cache   = std::exchange(prefix_stats_, {});
  return stats;
}

inline int64_t Scheduler::allocate_slot() {
  for (int64_t i = 0; i < static_cast<int64_t>(slots_.size()); ++i)
    if (slots_[i].is_free())
      return i;
  return -1;
}

inline void Scheduler::send_terminal(const std::string &request_id,
  FinishReason reason, std::optional<int64_t> stop_token, OutputSink &transport,
  std::optional<int64_t> last_token, std::optional<PrefillStats> prefill_stats,
  std::span<const int64_t> leading) {
  OutputBatch batch = make_output_batch();
  Output      out;
  out.request_id    = request_id;
  out.finish_reason = reason;
  out.prefill_stats = prefill_stats;
  if (stop_token.has_value())
    out.stop_reason_token = *stop_token;
  // Tokens accepted earlier in the same speculative block precede the end.
  out.new_token_ids.assign(leading.begin(), leading.end());
  // vLLM V1 wire contract: both Stop and Length trail new_token_ids with their
  // terminal token. The frontend strips the trailing stop token from visible
  // text unless include_stop_str_in_output is set; omitting it causes the
  // frontend to drop the last non-stop token whenever a speculative block
  // accepts [..., T_last, stop_token]. Abort/Error carry none.
  if (reason == FinishReason::Stop && stop_token)
    out.new_token_ids.push_back(*stop_token);
  else if (reason == FinishReason::Length && last_token)
    out.new_token_ids.push_back(*last_token);
  batch.outputs.push_back(std::move(out));
  batch.finished_requests.push_back(request_id);
  // 枚举顺序 = FinishReason 声明顺序；以前非 Stop/Length 一律记成 "abort"，
  // 把 Error 也记成了 abort（wire 值一直是对的，只有日志标签错）。
  static const char *kReasonName[] = {
    "stop", "length", "abort", "error", "repetition"};
  spdlog::debug("[request] finish request_id={} reason={}", request_id,
    kReasonName[static_cast<size_t>(reason)]);
  transport.send_outputs(batch);
}

// One or more newly generated tokens (single decode/prefill or verified block),
// streamed as one output. Stop/max_tokens rules apply token by token; the slot
// is freed at the first terminal token and later tokens are dropped.
inline void Scheduler::process_new_tokens(size_t i,
  std::span<const int64_t> tokens, OutputSink &transport,
  OutputBatch &out_batch) {
  auto      &slot    = slots_[i];
  auto      &r       = *slot.req;
  const auto prefill = std::exchange(slot.prefill_stats, std::nullopt);
  std::vector<int64_t> emitted;
  for (const auto token : tokens) {
    r.next_token = token;
    if (r.sampling.is_stop_token(token)) {
      send_terminal(r.request_id, FinishReason::Stop, token, transport,
        std::nullopt, prefill, emitted);
      free_slot(i);
      return;
    }
    r.generated_ids.push_back(token);
    if (r.generated_ids.size() >= static_cast<size_t>(r.sampling.max_tokens)) {
      send_terminal(r.request_id, FinishReason::Length, std::nullopt, transport,
        token, prefill, emitted);
      free_slot(i);
      return;
    }
    emitted.push_back(token);
  }
  Output out;
  out.request_id    = r.request_id;
  out.prefill_stats = prefill;
  out.new_token_ids = std::move(emitted);
  out_batch.outputs.push_back(std::move(out));
}

inline void Scheduler::log_speculation(
  int64_t proposed, int64_t accepted, int64_t blocks) {
  ++spec_steps_;
  spec_.blocks += blocks;
  spec_.proposed += proposed;
  spec_.accepted += accepted;
  if (spec_steps_ % 256)
    return;
  spdlog::info("[spec] {} verified blocks: acceptance {:.3f}, mean accepted "
               "length {:.3f} (incl. bonus)",
    spec_.blocks, spec_.acceptance(), spec_.mean_length());
}

/// 一步跑图前，把"本步 token 窗口碰到的多模态项"派给 runner，让它保证这些项的
/// embedding 可用（runner 按 identifier 缓存 + 幂等；纯文本 runner 是空操作）。
///
/// 项是**原子**的：一项必须在一次视觉图执行里跑完（patch 间有
/// cross-attention），
/// 所以窗口只要碰到项的区间就要整项带上——重复派发无害（缓存命中即跳过），漏派发
/// 会让 runner 拿不到该项的 embedding（encode_vision 的契约由 runner throw
/// 兜住）。
inline void Scheduler::dispatch_vision(
  const std::vector<engine::SlotStep> &slot_steps) {
  std::vector<mm::VisionJob> jobs;
  for (size_t i = 0; i < slot_steps.size(); ++i) {
    if (slots_[i].mm.empty() || slot_steps[i].tokens.empty())
      continue; // 纯文本槽 / 本步空闲
    const int64_t begin = slot_steps[i].start_position;
    const int64_t end =
      begin + static_cast<int64_t>(slot_steps[i].tokens.size());
    mm::VisionJob job{.slot = static_cast<int64_t>(i)};
    for (size_t j = 0; j < slots_[i].mm.size(); ++j) {
      const auto &sp = slots_[i].mm[j];
      if (sp.offset < end && begin < sp.offset + sp.length) // 区间相交
        job.item_indices.push_back(static_cast<int32_t>(j));
    }
    if (!job.item_indices.empty())
      jobs.push_back(std::move(job));
  }
  if (jobs.empty())
    return; // 纯文本 / 本步没碰到任何项：连调用都不发生
  spdlog::debug("[mm] dispatch encode_vision: {} job(s)", jobs.size());
  runner_->encode_vision(jobs);
}

inline void Scheduler::plan_prefill(StepPlan &plan) const {
  std::vector<int64_t> limits(slots_.size(), 0);
  for (size_t i = 0; i < slots_.size(); ++i) {
    const auto &slot = slots_[i];
    if (slot.status != SlotStatus::PREFILLING)
      continue;
    const auto remaining =
      static_cast<int64_t>(slot.history.size()) - slot.cursor;
    limits[i] = std::max<int64_t>(
      0, std::min(remaining, cfg_.max_model_len - slot.cursor));
    if (const auto checkpoint = runner_->next_checkpoint(i)) {
      if (*checkpoint <= slot.cursor)
        throw std::logic_error("runner returned a stale checkpoint position");
      limits[i] = std::min(limits[i], *checkpoint - slot.cursor);
    }
  }
  plan.graph_index   = select_prefill_graph(limits);
  const auto &graph  = graph_infos_[plan.graph_index];
  auto        budget = graph.max_total_tokens;
  for (size_t i = 0; i < slots_.size(); ++i) {
    auto tq = std::min(budget, limits[i]);
    if (graph.max_tokens_per_slot > 0)
      tq = std::min(tq, graph.max_tokens_per_slot);
    if (tq == 0)
      continue;
    budget -= tq;
    ++plan.num_prefill;
    plan.chunks[i].assign(slots_[i].history.begin() + slots_[i].cursor,
      slots_[i].history.begin() + slots_[i].cursor + tq);
    plan.slot_steps[i] = {slots_[i].cursor, plan.chunks[i]};
  }
}

inline void Scheduler::plan_decode(int64_t active_dec, StepPlan &plan) const {
  plan.graph_index  = select_decode_graph(active_dec);
  const auto &cand  = graph_infos_[plan.graph_index];
  int64_t     width = 1;
  if (cand.kind == engine::GraphKind::Verify) {
    const int64_t n = cand.max_tokens_per_slot - 1;
    assert(n > 0);
    const bool full_blocks =
      std::all_of(slots_.begin(), slots_.end(), [&](const Slot &slot) {
        return slot.status != SlotStatus::DECODING
          || n + 1 <= cfg_.max_model_len - slot.cursor;
      });
    if (full_blocks) {
      plan.verify    = true;
      plan.num_draft = n;
      width          = n + 1;
    }
  }
  // Near-max_model_len fallback reuses `cand` with 1 token/slot (Verify graphs
  // accept 1 token/slot).
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].status != SlotStatus::DECODING)
      continue;
    ++plan.num_decode;
    // Speculative blocks start as [anchor, placeholders...]; drafts are filled
    // in after the capacity probe.
    plan.chunks[i].assign(width, slots_[i].req->next_token);
    plan.slot_steps[i] = {slots_[i].cursor, plan.chunks[i]};
  }
}

inline Scheduler::GraphTimes Scheduler::run_plain(
  const StepPlan &plan, OutputSink &transport, OutputBatch &out_batch) {
  GraphTimes times{Clock::now(), {}};
  auto       result = runner_->step(plan.graph_index, plan.slot_steps);
  stats_pending_    = true;
  times.done        = Clock::now();

  for (size_t i = 0; i < slots_.size(); ++i)
    if (!slots_[i].is_free())
      slots_[i].cursor +=
        static_cast<int64_t>(plan.slot_steps[i].tokens.size());

  std::vector<int64_t> sampled(slots_.size(), kNoToken);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (plan.slot_steps[i].tokens.empty() || result.vals[i].empty())
      continue;
    auto &r = *slots_[i].req;
    if (slots_[i].status == SlotStatus::PREFILLING
      && slots_[i].cursor < static_cast<int64_t>(slots_[i].history.size()))
      continue;
    const auto &v = result.vals[i];
    sampled[i]    = sample_logits(v.data(), result.indices[i].data(), v.size(),
         r.sampling, slots_[i].rng, r.generated_ids.size())
                   .value_or(kNoCandidate);
  }
  transport.sync_tokens(sampled);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (sampled[i] == kNoCandidate) {
      fail_no_candidate(i, transport);
      continue;
    }
    if (sampled[i] == kNoToken)
      continue;
    if (slots_[i].status == SlotStatus::PREFILLING)
      slots_[i].status = SlotStatus::DECODING;
    process_new_tokens(
      i, std::span<const int64_t>(&sampled[i], 1), transport, out_batch);
  }
  return times;
}

inline Scheduler::GraphTimes Scheduler::run_verify(
  StepPlan &plan, OutputSink &transport, OutputBatch &out_batch) {
  // Draft the block, walk candidates with the request RNG, and let rank0's
  // drafts win so every rank verifies the same tokens.
  const auto n     = plan.num_draft;
  const auto draft = runner_->propose(plan.graph_index, plan.slot_steps);
  std::vector<speculative::Walk> walks(slots_.size());
  std::vector<int64_t>           drafted(slots_.size() * n, kNoToken);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (plan.slot_steps[i].tokens.empty())
      continue;
    walks[i] = speculative::walk_candidates<std::mt19937_64>(
      draft.candidates[i], draft.scores[i], n, draft.top_k,
      slots_[i].req->sampling.temperature, slots_[i].rng);
    std::copy(
      walks[i].tokens.begin(), walks[i].tokens.end(), drafted.begin() + i * n);
  }
  transport.sync_tokens(drafted);
  for (size_t i = 0; i < slots_.size(); ++i)
    if (!plan.slot_steps[i].tokens.empty())
      std::copy_n(drafted.begin() + i * n, n, plan.chunks[i].begin() + 1);

  GraphTimes times{Clock::now(), {}};
  auto       result = runner_->verify(plan.graph_index, plan.slot_steps);
  stats_pending_    = true;
  times.done        = Clock::now();

  // Each slot's block: accepted drafts + bonus padded with kNoToken, or a
  // leading kNoCandidate. rank0's verdicts win.
  const auto rejection =
    cfg_.draft_policy == engine::EngineConfig::DraftConfig::Policy::Rejection;
  std::vector<int64_t> verdicts(slots_.size() * (n + 1), kNoToken);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (plan.slot_steps[i].tokens.empty())
      continue;
    assert(result.rows.size() == slots_.size() && result.rows[i] == n + 1);
    const auto &v       = result.vals[i];
    const auto  verdict = speculative::verify<std::mt19937_64>(v,
       result.indices[i], static_cast<int64_t>(v.size()) / (n + 1),
       std::span<const int64_t>(plan.chunks[i]).subspan(1), walks[i],
       slots_[i].req->sampling, rejection, slots_[i].rng,
       slots_[i].req->generated_ids.size());
    if (verdict.exhausted) {
      verdicts[i * (n + 1)] = kNoCandidate;
      continue;
    }
    std::copy(verdict.tokens.begin(), verdict.tokens.end(),
      verdicts.begin() + i * (n + 1));
    if (spdlog::should_log(spdlog::level::debug)) {
      auto join = [](auto first, auto last) {
        std::string text;
        for (auto it = first; it != last; ++it)
          text += (text.empty() ? "" : ",") + std::to_string(*it);
        return text;
      };
      spdlog::debug(
        "[spec] request_id={} cursor={} drafts=[{}] accepted={} emitted=[{}]",
        slots_[i].req->request_id, slots_[i].cursor,
        join(plan.chunks[i].begin() + 1, plan.chunks[i].end()),
        verdict.accepted, join(verdict.tokens.begin(), verdict.tokens.end()));
    }
  }
  transport.sync_tokens(verdicts);

  // Commit before any slot can be freed. An exhausted slot still commits its
  // anchor: that row came from an already emitted token; only sampling past it
  // failed, and the slot is freed right after.
  std::vector<int64_t> committed(slots_.size(), 0);
  int64_t              proposed = 0, accepted = 0, blocks = 0;
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (plan.slot_steps[i].tokens.empty())
      continue;
    const auto first = verdicts.begin() + i * (n + 1);
    if (*first == kNoCandidate) {
      committed[i] = 1;
      continue;
    }
    committed[i] = std::find(first, first + n + 1, kNoToken) - first;
    slots_[i].cursor += committed[i];
    proposed += n;
    accepted += committed[i] - 1;
    ++blocks;
  }
  runner_->accept(committed);
  log_speculation(proposed, accepted, blocks);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (plan.slot_steps[i].tokens.empty())
      continue;
    if (verdicts[i * (n + 1)] == kNoCandidate) {
      fail_no_candidate(i, transport);
      continue;
    }
    process_new_tokens(i,
      std::span<const int64_t>(
        verdicts.data() + i * (n + 1), static_cast<size_t>(committed[i])),
      transport, out_batch);
  }
  return times;
}

inline void Scheduler::fail_no_candidate(size_t i, OutputSink &transport) {
  spdlog::warn("[sampling] request_id={} no candidates after min_tokens "
               "masking; increase engine.logits_topk",
    slots_[i].req->request_id);
  send_terminal(
    slots_[i].req->request_id, FinishReason::Error, std::nullopt, transport);
  free_slot(i);
}

inline bool Scheduler::step(OutputSink &transport) {
  // ── 1. Terminate slots at the engine context limit (n_context) ──
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].status != SlotStatus::PREFILLING
      && slots_[i].status != SlotStatus::DECODING)
      continue;
    if (slots_[i].cursor >= cfg_.max_model_len) {
      spdlog::info("[request] cursor {} reached max_model_len {}, finishing",
        slots_[i].cursor, cfg_.max_model_len);
      send_terminal(slots_[i].req->request_id, FinishReason::Length,
        std::nullopt, transport);
      free_slot(i);
    }
  }

  // ── 2. Slot allocation: waiting → free slots ──
  if (!has_active_slots())
    draining_ = false;
  while (!draining_ && !waiting_.empty()) {
    auto sid = allocate_slot();
    if (sid < 0)
      break;
    admit_to_slot(sid, std::move(waiting_.front()), transport);
    waiting_.pop_front();
  }

  // ── 3. Check for work ──
  if (!has_active_slots())
    return false;

  const auto t0 = Clock::now();
  StepPlan   plan(slots_.size());
  for (;;) {
    plan.reset();
    bool    prefilling = false;
    int64_t active_dec = 0;
    for (const auto &slot : slots_) {
      if (slot.status == SlotStatus::PREFILLING)
        prefilling = true;
      else if (slot.status == SlotStatus::DECODING)
        ++active_dec;
    }
    if (prefilling)
      plan_prefill(plan);
    else
      plan_decode(active_dec, plan);
    if (transport.all_have_capacity(
          runner_->can_run(plan.graph_index, plan.slot_steps)))
      break;
    int64_t victim = -1, active = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].is_free())
        continue;
      ++active;
      if (victim < 0 || slots_[i].arrival > slots_[victim].arrival)
        victim = static_cast<int64_t>(i);
    }
    if (active <= 1)
      throw std::logic_error(
        "Scheduler: single request cannot fit configured KV pool");
    preempt(victim);
  }

  // 多模态：本步窗口覆盖到的项，先让 runner 保证 embedding 可用（幂等；
  // 纯文本请求恒为空，零开销）。
  dispatch_vision(plan.slot_steps);

  auto       out_batch = make_output_batch();
  const auto times     = plan.verify ? run_verify(plan, transport, out_batch)
                                     : run_plain(plan, transport, out_batch);

  if (!out_batch.outputs.empty())
    transport.send_outputs(out_batch);

  const auto t_end    = Clock::now();
  int        total_tq = 0;
  for (const auto &s : plan.slot_steps)
    total_tq += static_cast<int>(s.tokens.size());
  spdlog::debug(
    "[step] graph={} pf:{} dec:{} tq:{} sel:{:.1f} graph:{:.1f} post:{:.1f} "
    "total:{:.1f}ms",
    graph_infos_[static_cast<size_t>(plan.graph_index)].name, plan.num_prefill,
    plan.num_decode, total_tq,
    std::chrono::duration<double, std::milli>(times.launch - t0).count(),
    std::chrono::duration<double, std::milli>(times.done - times.launch)
      .count(),
    std::chrono::duration<double, std::milli>(t_end - times.done).count(),
    std::chrono::duration<double, std::milli>(t_end - t0).count());
  return true;
}

} // namespace finer::server
