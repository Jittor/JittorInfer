#pragma once

/// @file scheduler.hpp
/// @brief Slot pool + request scheduler. 调度策略与请求语义的唯一归属地：
/// 谁跑、跑多少、何时停、CPU 采样都在这里；对 runner 的全部认知是
/// graph_infos() 一张表 + admit_request/reset_slot/step 三个入口。

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../engine/model-runner.hpp"
#include "../engine/sampler/default.hpp"
#include "config.hpp"
#include "output-sink.hpp"

namespace finer::server {

// Graph TopK pre-filters; CPU applies Temp+TopP on sorted candidates.
// Returns a vocab token ID (from `indices`), not position in `vals`.
inline int64_t sample_logits(const float *vals, const int64_t *indices,
  int64_t n, const SamplingParams &sp, std::mt19937_64 &rng) {
  // Callers skip slots with empty results, so n > 0 here; token 0 is only a
  // defensive fallback.
  if (n <= 0)
    return 0;
  if (sp.temperature <= 0.0f)
    return indices[0];
  // Graph TopK already sorted — truncate to sp.top_k before Temp+TopP
  int64_t                 k = (sp.top_k > 0) ? std::min(n, sp.top_k) : n;
  std::vector<float>      copy(vals, vals + k);
  sampler::Default::Param p;
  p.temperature = sp.temperature;
  p.top_p       = sp.top_p;
  p.top_k       = 0; // graph already reduced
  auto span     = std::span<float>(copy);
  return sampler::random_sample(sampler::Default(p).sample(sampler::Logits(
                                  span, std::span<const int64_t>(indices, k))),
    rng);
}

/// 调度侧的项视图：只有区间（代价 = length），**没有像素**。scheduler 只知道
/// "本步窗口覆盖到了第几项"；像素、网格、哈希都在 runner 那边（准入时单项 move
/// 过去）。项是原子的：区间就是调度边界，绝不在项内切。
struct MmSpan {
  int64_t offset = 0;
  int64_t length = 0;
};

struct Slot {
  std::unique_ptr<Request> req;
  SlotStatus               status = SlotStatus::FREE;
  int64_t                  cursor = 0;
  /// 采样随机源：**每个请求一个**，准入时按 `sampling.seed` 播种。这样同一
  /// seed + 同一请求必得同一串 token，且与批组成无关（每槽每步恰好抽一次）。
  std::mt19937_64 rng;
  /// 本请求的多模态项区间（准入时登记；纯文本为空）。
  std::vector<MmSpan> mm;
  // Replay history includes already emitted generated tokens. Only its final
  // row may produce a new sample; intermediate replay never advances the RNG.
  std::vector<int64_t> history;
  std::vector<int64_t> draft_tokens; // K speculative drafts when MTP enabled
  uint64_t             arrival = 0;
  bool                 resumed = false; // Readmitted after preemption.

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
    draft_tokens.clear();
    // 播种在此（handle_add 已把缺省值填成 cfg.seed，所以这里必然 >= 0）。
    rng.seed(static_cast<uint64_t>(req->sampling.seed));
    mm.clear();
  }

  void reset() {
    req.reset();
    mm.clear();
    status = SlotStatus::FREE;
    history.clear();
    draft_tokens.clear();
  }
};

class Scheduler {
public:
  Scheduler(
    const ServerConfig &cfg, std::unique_ptr<engine::ModelRunner> runner)
      : cfg_(cfg), slots_(cfg.max_num_request), runner_(std::move(runner)) {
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
  void admit_to_slot(int64_t sid, Slot pending) {
    stats_pending_ = true;
    slots_[sid]    = std::move(pending);
    auto &slot     = slots_[sid];
    slot.status    = SlotStatus::PREFILLING;
    slot.mm.clear();
    // 调度侧先留一份**区间**视图；重负载（像素/网格）随 mm_features move 给
    // runner —— 准入之后 scheduler 不再持有像素（R2）。
    for (const auto &f : slot.req->mm_features)
      slot.mm.push_back({f.mm_offset, f.mm_length});
    if (!slot.mm.empty())
      spdlog::debug(
        "[mm] request_id={} {} 项", slot.req->request_id, slot.mm.size());
    const auto admit = runner_->admit_request(
      sid, slot.history, std::move(slot.req->mm_features));
    // 跳过 runner 返回的已计算前缀（不支持复用时为 0）：prefill 的
    // 分配按 prompt.size() - cursor 计算，天然只喂后缀。
    slots_[sid].cursor = admit.cache_hint_len;
    auto      &stats   = prefix_stats_;
    const auto queries = static_cast<uint64_t>(slot.history.size());
    const auto hits    = static_cast<uint64_t>(admit.cache_hint_len);
    if (slot.resumed) {
      ++stats.preempted_requests;
      stats.preempted_queries += queries;
      stats.preempted_hits += hits;
    } else {
      ++stats.requests;
      stats.queries += queries;
      stats.hits += hits;
    }
  }

  void preempt(int64_t sid) {
    auto &slot = slots_[sid];
    spdlog::debug(
      "[preempt] request_id={} cursor={}", slot.req->request_id, slot.cursor);
    slot.req->mm_features = runner_->take_request_state(sid);
    slot.history = slot.req->prompt_token_ids;
    slot.history.insert(slot.history.end(), slot.req->generated_ids.begin(),
      slot.req->generated_ids.end());
    slot.draft_tokens.clear();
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

  // 图的总容量和每槽上限必须一起评估，不能跨图合并约束。
  int64_t graph_score(const engine::GraphInfo &g,
    const std::vector<int64_t> &limits, int64_t num_decode) const {
    if (!g.produces_logits || g.max_total_tokens < num_decode)
      return -1;
    int64_t score = 0;
    for (auto limit : limits) {
      if (g.max_tokens_per_slot > 0)
        limit = std::min(limit, g.max_tokens_per_slot);
      score += std::min(limit, g.max_total_tokens - score);
    }
    return score;
  }

  int select_graph(
    const std::vector<int64_t> &limits, int64_t num_decode) const {
    int     best       = -1;
    int64_t best_score = 0;
    for (size_t i = 0; i < graph_infos_.size(); ++i) {
      const auto &g     = graph_infos_[i];
      const auto  score = graph_score(g, limits, num_decode);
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

  std::vector<int64_t> build_prefill_tq(
    const engine::GraphInfo &graph, const std::vector<int64_t> &limits);

  /// 把本步涉及的多模态项派给 runner。
  void dispatch_vision(const std::vector<engine::SlotStep> &slot_steps);

  void free_slot(int64_t slot_id) {
    stats_pending_ = true;
    slots_[slot_id].reset();
    runner_->reset_slot(slot_id);
  }
  void send_terminal(const std::string &request_id, FinishReason reason,
    std::optional<int64_t> stop_token, OutputSink &transport,
    std::optional<int64_t> last_token = std::nullopt);
  void send_terminal_tokens(const std::string &request_id, FinishReason reason,
    std::optional<int64_t> stop_token, OutputSink &transport,
    const std::vector<int64_t> &tokens);
  void process_new_token(
    size_t i, OutputSink &transport, OutputBatch &out_batch);
  bool step_speculative_verify(
    OutputSink &transport, int64_t k_spec, int num_decode);

  ServerConfig                         cfg_;
  std::vector<Slot>                    slots_;
  std::deque<Slot>                     waiting_;
  uint64_t                             next_arrival_ = 0;
  uint64_t                             preemptions_  = 0;
  bool                                 draining_     = false;
  PrefixCacheStats                     prefix_stats_;
  bool                                 stats_pending_ = false;
  uint64_t                             spec_verify_steps_    = 0;
  uint64_t                             spec_verify_slots_    = 0;
  uint64_t                             spec_accepted_tokens_ = 0;
  double                               spec_verify_ms_       = 0.0;
  double                               spec_draft_ms_        = 0.0;
  std::unique_ptr<engine::ModelRunner> runner_;
  std::vector<engine::GraphInfo> graph_infos_; // 构造后不变的规划视图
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
  // 惩罚类与 min_tokens
  // 只是解析了、没有实现——非默认值时大声说清楚，别静默忽略。
  if (s.frequency_penalty != 0.0f || s.presence_penalty != 0.0f
    || s.repetition_penalty != 1.0f || s.min_tokens > 0)
    spdlog::warn(
      "[sampling] request_id={} frequency/presence/repetition_penalty "
      "与 min_tokens 尚未实现，忽略",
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
  admit_to_slot(sid, std::move(pending));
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
  std::optional<int64_t> last_token) {
  std::vector<int64_t> toks;
  if (reason == FinishReason::Length && last_token)
    toks.push_back(*last_token);
  send_terminal_tokens(request_id, reason, stop_token, transport, toks);
}

inline void Scheduler::send_terminal_tokens(const std::string &request_id,
  FinishReason reason, std::optional<int64_t> stop_token, OutputSink &transport,
  const std::vector<int64_t> &tokens) {
  OutputBatch batch = make_output_batch();
  Output      out;
  out.request_id    = request_id;
  out.finish_reason = reason;
  if (stop_token.has_value())
    out.stop_reason_token = *stop_token;
  if (!tokens.empty()
    && (reason == FinishReason::Length || reason == FinishReason::Stop))
    out.new_token_ids = tokens;
  batch.outputs.push_back(std::move(out));
  batch.finished_requests.push_back(request_id);
  static const char *kReasonName[] = {
    "stop", "length", "abort", "error", "repetition"};
  spdlog::debug("[request] finish request_id={} reason={}", request_id,
    kReasonName[static_cast<size_t>(reason)]);
  transport.send_outputs(batch);
}

// Shared by the decode fast path and the mixed path: slot i has just
// produced `next_token` — run stop/max_tokens checks, then emit the
// terminal message or stream the token. Frees the slot on terminal
// conditions; never touches the cursor.
inline void Scheduler::process_new_token(
  size_t i, OutputSink &transport, OutputBatch &out_batch) {
  auto &r = *slots_[i].req;
  if (r.sampling.is_stop_token(r.next_token)) {
    send_terminal(r.request_id, FinishReason::Stop, r.next_token, transport);
    free_slot(i);
    return;
  }
  r.generated_ids.push_back(r.next_token);
  if (r.generated_ids.size() >= static_cast<size_t>(r.sampling.max_tokens)) {
    send_terminal(r.request_id, FinishReason::Length, std::nullopt, transport,
      r.next_token);
    free_slot(i);
    return;
  }
  Output out;
  out.request_id = r.request_id;
  out.new_token_ids.push_back(r.next_token);
  out_batch.outputs.push_back(std::move(out));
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

inline std::vector<int64_t> Scheduler::build_prefill_tq(
  const engine::GraphInfo &graph, const std::vector<int64_t> &limits) {
  // 预算与每槽上限都来自图声明（GraphInfo）：decode 槽各占 1 token，其余按
  // 剩余 prompt 与每槽上限分配给 prefill 槽。RGD-only 的 qwen3.5 每槽上限 = 1
  // → prefill 也逐 token。
  std::vector<int64_t> per_slot_tq(slots_.size(), 0);
  const int64_t        cap    = graph.max_tokens_per_slot; // 0 = 不限
  int64_t              budget = graph.max_total_tokens;

  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].status == SlotStatus::DECODING) {
      per_slot_tq[i] = 1;
      budget -= 1;
    }
  }

  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].status != SlotStatus::PREFILLING)
      continue;
    int64_t give = std::min(budget, limits[i]);
    if (cap > 0)
      give = std::min(give, cap);
    per_slot_tq[i] = std::max<int64_t>(give, 0);
    budget -= per_slot_tq[i];
  }

  return per_slot_tq;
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
    admit_to_slot(sid, std::move(waiting_.front()));
    waiting_.pop_front();
  }

  // ── 3. Check for work ──
  int num_prefill = 0, num_decode = 0;
  for (auto &s : slots_) {
    if (s.status == SlotStatus::PREFILLING)
      num_prefill++;
    if (s.status == SlotStatus::DECODING)
      num_decode++;
  }
  if (num_prefill == 0 && num_decode == 0)
    return false;

  const int64_t k_spec = runner_->num_speculative_tokens();
  if (k_spec > 0 && num_prefill == 0 && num_decode > 0)
    return step_speculative_verify(
      transport, runner_->verify_spec_tokens(num_decode), num_decode);

  auto t0 = std::chrono::high_resolution_clock::now();

  // 每步的规划产物：graph_index + 每槽 token 分配（空闲槽 tokens 为空）。
  std::vector<engine::SlotStep>     slot_steps(slots_.size());
  std::vector<std::vector<int64_t>> chunks(slots_.size());
  std::vector<int64_t>              limits(slots_.size(), 0);
  int                               graph_index = -1;
  for (;;) {
    num_decode = 0;
    std::fill(limits.begin(), limits.end(), 0);
    std::fill(slot_steps.begin(), slot_steps.end(), engine::SlotStep{});
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto &slot = slots_[i];
      if (slot.status == SlotStatus::DECODING) {
        if (k_spec == 0) {
          limits[i] = 1;
          ++num_decode;
        }
      } else if (slot.status == SlotStatus::PREFILLING) {
        const auto remaining =
          static_cast<int64_t>(slot.history.size()) - slot.cursor;
        limits[i] = std::max<int64_t>(
          0, std::min(remaining, cfg_.max_model_len - slot.cursor));
      }
    }
    graph_index = select_graph(limits, num_decode);
    auto per_slot_tokens =
      build_prefill_tq(graph_infos_[graph_index], limits);
    if (k_spec > 0) {
      for (size_t i = 0; i < slots_.size(); ++i)
        if (slots_[i].status == SlotStatus::DECODING)
          per_slot_tokens[i] = 0;
    }
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto tq = per_slot_tokens[i];
      if (tq == 0)
        continue;
      auto &r = *slots_[i].req;
      if (slots_[i].status == SlotStatus::PREFILLING) {
        chunks[i].assign(slots_[i].history.begin() + slots_[i].cursor,
          slots_[i].history.begin() + slots_[i].cursor + tq);
      } else {
        chunks[i] = {r.next_token};
      }
      slot_steps[i] = {slots_[i].cursor, chunks[i]};
    }
    if (transport.all_have_capacity(runner_->can_run(graph_index, slot_steps)))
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
  dispatch_vision(slot_steps);

  auto t_build   = std::chrono::high_resolution_clock::now();
  auto result    = runner_->step(graph_index, slot_steps);
  stats_pending_ = true;
  auto t_graph   = std::chrono::high_resolution_clock::now();

  // ── 6. Advance cursors (all non-free slots by their allocated tq) ──
  std::vector<int64_t> per_slot_tq(slots_.size(), 0);
  for (size_t i = 0; i < slots_.size(); ++i) {
    per_slot_tq[i] = static_cast<int64_t>(slot_steps[i].tokens.size());
    if (!slots_[i].is_free())
      slots_[i].cursor += per_slot_tq[i];
  }

  // ── 7. Sample + process outputs ──
  auto out_batch = make_output_batch();

  // Each rank samples, then rank0's tokens (or -1 for no token) win.
  std::vector<int64_t> sampled(slots_.size(), -1);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].is_free() || result.vals[i].empty())
      continue;
    auto &r = *slots_[i].req;
    if (slots_[i].status == SlotStatus::PREFILLING
      && slots_[i].cursor < static_cast<int64_t>(slots_[i].history.size()))
      continue;
    const auto &v  = result.vals[i];
    const auto &ix = result.indices[i];
    sampled[i] =
      sample_logits(v.data(), ix.data(), v.size(), r.sampling, slots_[i].rng);
  }
  transport.sync_tokens(sampled);

  for (size_t i = 0; i < slots_.size(); ++i) {
    if (sampled[i] < 0)
      continue;
    slots_[i].req->next_token = sampled[i];

    // Transition PREFILLING → DECODING
    if (slots_[i].status == SlotStatus::PREFILLING)
      slots_[i].status = SlotStatus::DECODING;

    process_new_token(i, transport, out_batch);
  }

  if (!out_batch.outputs.empty())
    transport.send_outputs(out_batch);

  if (k_spec > 0) {
    std::vector<int64_t> next_tokens(slots_.size(), 0);
    std::vector<bool>    active_mask(slots_.size(), false);
    std::vector<bool>    prefill_done(slots_.size(), false);
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (per_slot_tq[i] <= 0 || slots_[i].is_free())
        continue;
      if (slots_[i].status == SlotStatus::PREFILLING) {
        active_mask[i]  = true;
        prefill_done[i] = false;
        next_tokens[i]  = slots_[i].history[slots_[i].cursor];
      } else if (slots_[i].status == SlotStatus::DECODING && sampled[i] >= 0) {
        active_mask[i]  = true;
        prefill_done[i] = true;
        next_tokens[i]  = sampled[i];
      }
    }
    auto drafts = runner_->mtp_draft_after_prefill(
      slot_steps, next_tokens, active_mask, prefill_done);
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (prefill_done[i] && !slots_[i].is_free())
        slots_[i].draft_tokens = std::move(drafts[i]);
    }
  }

  auto t_end    = std::chrono::high_resolution_clock::now();
  int  total_tq = 0;
  for (const auto tq : per_slot_tq)
    total_tq += static_cast<int>(tq);
  spdlog::debug(
    "[step] graph={} pf:{} dec:{} tq:{} sel:{:.1f} graph:{:.1f} post:{:.1f} "
    "total:{:.1f}ms",
    graph_infos_[static_cast<size_t>(graph_index)].name, num_prefill,
    num_decode, total_tq,
    std::chrono::duration<double, std::milli>(t_build - t0).count(),
    std::chrono::duration<double, std::milli>(t_graph - t_build).count(),
    std::chrono::duration<double, std::milli>(t_end - t_graph).count(),
    std::chrono::duration<double, std::milli>(t_end - t0).count());
  return true;
}

inline bool Scheduler::step_speculative_verify(
  OutputSink &transport, int64_t k_spec, int num_decode) {
  auto    t0 = std::chrono::high_resolution_clock::now();
  int64_t M  = k_spec + 1;

  std::vector<engine::SlotStep>     verify_steps(slots_.size());
  std::vector<std::vector<int64_t>> token_bufs(slots_.size());
  std::vector<int64_t>              start_positions(slots_.size(), -1);

  for (;;) {
    std::fill(verify_steps.begin(), verify_steps.end(), engine::SlotStep{});
    std::fill(start_positions.begin(), start_positions.end(), -1);
    int     cur_dec    = 0;
    int64_t min_drafts = INT64_MAX;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].status != SlotStatus::DECODING)
        continue;
      ++cur_dec;
      min_drafts = std::min<int64_t>(
        min_drafts, static_cast<int64_t>(slots_[i].draft_tokens.size()));
    }
    if (cur_dec == 0)
      return false;
    k_spec = runner_->verify_spec_tokens(cur_dec, min_drafts);
    M      = k_spec + 1;
    int active_dec = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i].status != SlotStatus::DECODING)
        continue;
      if (static_cast<int64_t>(slots_[i].draft_tokens.size()) < k_spec)
        throw std::logic_error(
          "Scheduler: missing speculative draft tokens for decoding slot");
      token_bufs[i].clear();
      token_bufs[i].reserve(static_cast<size_t>(M));
      token_bufs[i].push_back(slots_[i].req->next_token);
      token_bufs[i].insert(token_bufs[i].end(), slots_[i].draft_tokens.begin(),
        slots_[i].draft_tokens.begin() + k_spec);
      start_positions[i] = slots_[i].cursor;
      verify_steps[i]    = {slots_[i].cursor, token_bufs[i]};
      ++active_dec;
    }
    if (active_dec == 0)
      return false;
    if (transport.all_have_capacity(runner_->can_run_verify(verify_steps)))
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
        "Scheduler: single request cannot fit configured KV pool (verify)");
    preempt(victim);
  }

  auto t_verify0 = std::chrono::high_resolution_clock::now();
  auto vout      = runner_->step_verify(verify_steps);
  stats_pending_ = true;
  auto t_verify1 = std::chrono::high_resolution_clock::now();

  const int64_t        top_k = vout.top_k;
  std::vector<int64_t> flat_accepted(slots_.size() * static_cast<size_t>(M), -1);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (start_positions[i] < 0 || vout.vals[i].empty())
      continue;
    const auto &sp = slots_[i].req->sampling;
    const auto *vs = vout.vals[i].data();
    const auto *ix = vout.indices[i].data();

    int64_t count = 0;
    if (sp.temperature <= 0.0f) {
      for (int64_t j = 0; j < k_spec; ++j) {
        const int64_t target_tok = ix[j * top_k];
        flat_accepted[i * M + count++] = target_tok;
        if (target_tok != slots_[i].draft_tokens[j])
          break;
      }
      if (count == k_spec
        && flat_accepted[i * M + k_spec - 1]
          == slots_[i].draft_tokens[k_spec - 1]) {
        flat_accepted[i * M + count++] = ix[k_spec * top_k];
      }
    } else {
      bool all_accepted = true;
      for (int64_t j = 0; j < k_spec; ++j) {
        const int64_t      k = (sp.top_k > 0) ? std::min(top_k, sp.top_k) : top_k;
        std::vector<float> copy(vs + j * top_k, vs + j * top_k + k);
        sampler::Default::Param p{0, sp.top_p, sp.temperature};
        auto filtered = sampler::Default(p).sample(sampler::Logits(
          std::span<float>(copy), std::span<const int64_t>(ix + j * top_k, k)));
        float max_l = filtered.data[0].logit;
        for (const auto &u : filtered.data)
          max_l = std::max(max_l, u.logit);
        std::vector<double> probs(filtered.data.size());
        double              sum = 0.0;
        for (size_t idx = 0; idx < filtered.data.size(); ++idx) {
          probs[idx] = std::exp(static_cast<double>(filtered.data[idx].logit - max_l));
          sum += probs[idx];
        }
        const int64_t draft_tok = slots_[i].draft_tokens[j];
        double        p_d       = 0.0;
        int64_t       draft_pos = -1;
        for (size_t idx = 0; idx < filtered.data.size(); ++idx) {
          probs[idx] /= sum;
          if (filtered.data[idx].token_id == draft_tok) {
            p_d       = probs[idx];
            draft_pos = static_cast<int64_t>(idx);
          }
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        if (uni(slots_[i].rng) < p_d) {
          flat_accepted[i * M + count++] = draft_tok;
        } else {
          if (draft_pos >= 0)
            probs[static_cast<size_t>(draft_pos)] = 0.0;
          double rem = 0.0;
          for (double pr : probs)
            rem += pr;
          int64_t chosen = filtered.data[0].token_id;
          if (rem > 0.0) {
            double r = uni(slots_[i].rng) * rem;
            double c = 0.0;
            for (size_t idx = 0; idx < probs.size(); ++idx) {
              c += probs[idx];
              if (r <= c) {
                chosen = filtered.data[idx].token_id;
                break;
              }
            }
          }
          flat_accepted[i * M + count++] = chosen;
          all_accepted                   = false;
          break;
        }
      }
      if (all_accepted) {
        flat_accepted[i * M + count++] = sample_logits(
          vs + k_spec * top_k, ix + k_spec * top_k, top_k, sp, slots_[i].rng);
      }
    }
  }
  transport.sync_tokens(flat_accepted);

  auto                              out_batch = make_output_batch();
  std::vector<std::vector<int64_t>> surviving_accepted(slots_.size());
  uint64_t                          step_slots = 0, step_acc = 0;
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (start_positions[i] < 0)
      continue;
    std::vector<int64_t> acc;
    for (int64_t j = 0; j < M; ++j) {
      const int64_t tok = flat_accepted[i * M + j];
      if (tok < 0)
        break;
      acc.push_back(tok);
    }
    if (acc.empty())
      continue;
    ++step_slots;
    step_acc += static_cast<uint64_t>(acc.size());

    auto                &r = *slots_[i].req;
    std::vector<int64_t> emitted;
    emitted.reserve(acc.size());
    bool terminated = false;
    for (int64_t tok : acc) {
      if (r.sampling.is_stop_token(tok)) {
        send_terminal_tokens(
          r.request_id, FinishReason::Stop, tok, transport, emitted);
        free_slot(i);
        terminated = true;
        break;
      }
      r.generated_ids.push_back(tok);
      emitted.push_back(tok);
      slots_[i].cursor += 1;
      if (r.generated_ids.size() >= static_cast<size_t>(r.sampling.max_tokens)
        || slots_[i].cursor >= cfg_.max_model_len) {
        send_terminal_tokens(r.request_id, FinishReason::Length, std::nullopt,
          transport, emitted);
        free_slot(i);
        terminated = true;
        break;
      }
    }
    if (!terminated) {
      r.next_token = emitted.back();
      Output out;
      out.request_id    = r.request_id;
      out.new_token_ids = std::move(emitted);
      out_batch.outputs.push_back(std::move(out));
      surviving_accepted[i] = std::move(acc);
    }
  }

  if (!out_batch.outputs.empty())
    transport.send_outputs(out_batch);

  auto t_draft0  = std::chrono::high_resolution_clock::now();
  auto new_draft = runner_->mtp_commit_and_draft(
    start_positions, surviving_accepted);
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (!surviving_accepted[i].empty() && !slots_[i].is_free())
      slots_[i].draft_tokens = std::move(new_draft[i]);
  }
  auto t_end = std::chrono::high_resolution_clock::now();

  const double verify_ms =
    std::chrono::duration<double, std::milli>(t_verify1 - t_verify0).count();
  const double draft_ms =
    std::chrono::duration<double, std::milli>(t_end - t_draft0).count();
  ++spec_verify_steps_;
  spec_verify_slots_ += step_slots;
  spec_accepted_tokens_ += step_acc;
  spec_verify_ms_ += verify_ms;
  spec_draft_ms_ += draft_ms;
  if (spec_verify_steps_ == 10 || spec_verify_steps_ % 64 == 0
    || !has_active_slots()) {
    spdlog::info(
      "[mtp] steps={} slots={} mean_accept={:.3f}/{} avg_verify={:.2f}ms "
      "avg_draft={:.2f}ms last_verify={:.2f}ms last_draft={:.2f}ms",
      spec_verify_steps_, num_decode,
      spec_verify_slots_ > 0
        ? static_cast<double>(spec_accepted_tokens_)
          / static_cast<double>(spec_verify_slots_)
        : 0.0,
      M, spec_verify_ms_ / static_cast<double>(spec_verify_steps_),
      spec_draft_ms_ / static_cast<double>(spec_verify_steps_), verify_ms,
      draft_ms);
  }
  return true;
}

} // namespace finer::server
