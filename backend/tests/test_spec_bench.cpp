// Benchmark harness driving the production scheduler over MPI/TP:
// - concurrency == 1 (default): each prompt in "bench.prompts" runs alone after
//   one untimed warm-up, "bench.repeat" times in a row (later runs measure
//   prefix-cache hits). Outputs are written so runs can be compared token by
//   token (e.g. speculative vs. baseline at temperature 0).
// - concurrency > 1: after one untimed warm-up and prefix-cache reset, submits
//   "bench.concurrency" concurrent requests (cycling bench.prompts, per-request
//   seed 42 + i), drains the scheduler, and reports total generated tokens,
//   decode wall time (after prefill finishes), aggregate & per-request decode
//   tok/s, mean accepted length, and median decode step time.
//
//   python3 script/mpirun-ge.py 2 -- test_spec_bench CONFIG REPORT.json
#include "../bin/config.hpp"
#include "../models/loader.hpp"
#include "../server/scheduler.hpp"
#include "recording-sink.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <spdlog/cfg/env.h>

using namespace finer;

struct RankSink : tests::RecordingSink {
  void sync_tokens(std::vector<int64_t> &tokens) override {
    MPI_Bcast(tokens.data(), static_cast<int>(tokens.size()), MPI_INT64_T, 0,
      MPI_COMM_WORLD);
  }
  bool all_have_capacity(bool local) override {
    int value = local, result = 0;
    MPI_Allreduce(&value, &result, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return result != 0;
  }
};

int main(int argc, char **argv) {
  int provided, rank, world;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  try {
    if (argc != 3)
      throw std::invalid_argument("usage: test_spec_bench CONFIG REPORT.json");
    spdlog::cfg::load_env_levels();
    auto        json = nlohmann::json::parse(std::ifstream(argv[1]));
    bin::Config cfg(json);
    if (cfg.engine.tp.world_size() != world)
      throw std::runtime_error("TP world mismatch");
    cfg.engine.tp = forch::ProcessGroup(rank, world);
    server::Scheduler scheduler(cfg.server,
      models::load_runner(cfg.model, cfg.engine, cfg.model_options));
    RankSink          sink;
    const auto        bench   = json.at("bench");
    const auto        prompts = bench.at("prompts");
    if (prompts.empty())
      throw std::invalid_argument("bench.prompts must not be empty");

    const int concurrency = bench.value("concurrency", 1);
    if (concurrency <= 0)
      throw std::invalid_argument("bench.concurrency must be positive");

    if (concurrency > 1) {
      // Short untimed warm-up, then clear prefix cache before timed batch.
      {
        auto req                  = std::make_unique<server::Request>();
        req->request_id           = "warmup";
        req->prompt_token_ids     = prompts.at(0).get<std::vector<int64_t>>();
        req->sampling.temperature = bench.value("temperature", 1.0f);
        req->sampling.top_p       = bench.value("top_p", 0.95f);
        req->sampling.top_k       = bench.value("top_k", int64_t{20});
        req->sampling.max_tokens =
          std::min<int64_t>(bench.value("max_tokens", 128), 16);
        req->sampling.seed = 42;
        scheduler.handle_add(std::move(req), sink);
        while (scheduler.has_work())
          scheduler.step(sink);
        scheduler.handle_utility(0, "reset_prefix_cache", sink);
        sink.tokens.clear();
        sink.finished.clear();
      }
      scheduler.take_stats();
      const auto before = scheduler.speculation();
      const auto begin  = std::chrono::steady_clock::now();
      for (int i = 0; i < concurrency; ++i) {
        auto req        = std::make_unique<server::Request>();
        req->request_id = "c_" + std::to_string(i);
        req->prompt_token_ids =
          prompts.at(i % prompts.size()).get<std::vector<int64_t>>();
        req->sampling.temperature = bench.value("temperature", 1.0f);
        req->sampling.top_p       = bench.value("top_p", 0.95f);
        req->sampling.top_k       = bench.value("top_k", int64_t{20});
        req->sampling.max_tokens  = bench.value("max_tokens", 128);
        req->sampling.seed        = 42 + i;
        scheduler.handle_add(std::move(req), sink);
      }
      const auto wave =
        std::min<int64_t>(concurrency, cfg.engine.decode_num_seqs());
      bool                                  prefill_done = false;
      std::chrono::steady_clock::time_point decode_begin{};
      int64_t                               tokens_at_decode_begin = 0;
      int                                   steps = 0, decode_steps = 0;
      std::vector<double>                   decode_step_ms;
      auto                                  count_emitted = [&]() -> int64_t {
        int64_t sum = 0;
        for (const auto &[id, toks] : sink.tokens)
          sum += static_cast<int64_t>(toks.size());
        return sum;
      };
      while (scheduler.has_work()) {
        const auto s0 = std::chrono::steady_clock::now();
        scheduler.step(sink);
        const auto s1 = std::chrono::steady_clock::now();
        ++steps;
        if (!prefill_done) {
          if (static_cast<int64_t>(sink.tokens.size()) >= wave) {
            prefill_done           = true;
            decode_begin           = s1;
            tokens_at_decode_begin = count_emitted();
          }
        } else {
          ++decode_steps;
          decode_step_ms.push_back(
            std::chrono::duration<double, std::milli>(s1 - s0).count());
        }
      }
      const auto   end     = std::chrono::steady_clock::now();
      const double seconds = std::chrono::duration<double>(end - begin).count();
      const double decode_seconds = prefill_done
        ? std::chrono::duration<double>(end - decode_begin).count()
        : seconds;
      const int64_t total_tokens  = count_emitted();
      const int64_t decode_tokens = total_tokens - tokens_at_decode_begin;
      const double  agg_decode_tps =
        decode_seconds > 0 ? decode_tokens / decode_seconds : 0.0;
      const double per_req_decode_tps = agg_decode_tps / concurrency;
      const auto  &spec               = scheduler.speculation();
      const auto   blocks             = spec.blocks - before.blocks;
      const double mean_length        = blocks
               ? double(spec.accepted - before.accepted + blocks) / blocks
               : 1.0;
      double       median_step_ms     = 0.0;
      if (!decode_step_ms.empty()) {
        std::sort(decode_step_ms.begin(), decode_step_ms.end());
        median_step_ms = decode_step_ms[decode_step_ms.size() / 2];
      }
      const auto           preemptions = scheduler.preemptions();
      const nlohmann::json draft_json =
        cfg.engine.draft.draft_buckets.size() > 1
        ? nlohmann::json(cfg.engine.draft.draft_buckets)
        : nlohmann::json(cfg.engine.draft.draft_buckets.empty()
              ? int64_t{0}
              : cfg.engine.draft.draft_buckets[0]);
      nlohmann::json summary{{"concurrency", concurrency},
        {"num_draft", draft_json}, {"total_tokens", total_tokens},
        {"decode_tokens", decode_tokens}, {"steps", steps},
        {"decode_steps", decode_steps}, {"seconds", seconds},
        {"decode_seconds", decode_seconds},
        {"aggregate_decode_tokens_per_second", agg_decode_tps},
        {"per_request_decode_tokens_per_second", per_req_decode_tps},
        {"mean_length", mean_length}, {"median_decode_step_ms", median_step_ms},
        {"preemptions", preemptions}};
      if (rank == 0) {
        std::cout << "CONCURRENT concurrency=" << concurrency
                  << " total_tokens=" << total_tokens
                  << " decode_tokens=" << decode_tokens << " steps=" << steps
                  << " decode_steps=" << decode_steps
                  << " decode_seconds=" << decode_seconds
                  << " agg_decode_tok/s=" << agg_decode_tps
                  << " per_req_decode_tok/s=" << per_req_decode_tps
                  << " mean_length=" << mean_length
                  << " median_step_ms=" << median_step_ms
                  << " preemptions=" << preemptions << std::endl;
        std::ofstream(argv[2]) << summary.dump(2) << '\n';
      }
      MPI_Barrier(MPI_COMM_WORLD);
      MPI_Finalize();
      std::_Exit(0);
    }

    const int      repeat  = bench.value("repeat", 1);
    nlohmann::json results = nlohmann::json::array();
    for (int run = -1; run < static_cast<int>(prompts.size()) * repeat; ++run) {
      const int  id   = run < 0 ? -1 : run / repeat;
      auto       req  = std::make_unique<server::Request>();
      const auto name = id < 0 ? std::string("warmup") : std::to_string(run);
      req->request_id = name;
      req->prompt_token_ids =
        prompts.at(std::max(id, 0)).get<std::vector<int64_t>>();
      req->sampling.temperature = bench.value("temperature", 0.0f);
      req->sampling.top_p       = bench.value("top_p", 1.0f);
      req->sampling.top_k       = bench.value("top_k", int64_t{1});
      req->sampling.max_tokens  = bench.value("max_tokens", 256);
      req->sampling.seed        = 42;
      const auto prompt_len     = req->prompt_token_ids.size();
      scheduler.take_stats();
      const auto before = scheduler.speculation();
      const auto begin  = std::chrono::steady_clock::now();
      scheduler.handle_add(std::move(req), sink);
      int    steps = 0;
      double ttft  = 0;
      while (scheduler.has_work()) {
        scheduler.step(sink);
        ++steps;
        if (!ttft && sink.tokens.contains(name))
          ttft = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - begin)
                   .count();
      }
      const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
          .count();
      const auto hits = scheduler.take_stats().prefix_cache.hits;
      if (id < 0)
        continue;
      const auto  &spec   = scheduler.speculation();
      const auto   blocks = spec.blocks - before.blocks;
      const auto  &tokens = sink.tokens.at(name);
      const double decode =
        tokens.size() > 1 ? (tokens.size() - 1) / (seconds - ttft) : 0.0;
      results.push_back({{"prompt", id}, {"prompt_len", prompt_len},
        {"prefix_hits", hits}, {"tokens", tokens}, {"steps", steps},
        {"seconds", seconds}, {"ttft", ttft},
        {"prefill_tokens_per_second", (prompt_len - hits) / ttft},
        {"decode_tokens_per_second", decode},
        {"mean_length",
          blocks ? double(spec.accepted - before.accepted + blocks) / blocks
                 : 1.0}});
      if (rank == 0)
        std::cout << "BENCH prompt=" << id << " len=" << prompt_len
                  << " hits=" << hits << " ttft=" << ttft
                  << " tokens=" << tokens.size() << " steps=" << steps
                  << " seconds=" << seconds << " decode_tok/s=" << decode
                  << " mean_length=" << results.back()["mean_length"]
                  << std::endl;
    }
    if (rank == 0) {
      const nlohmann::json draft_json =
        cfg.engine.draft.draft_buckets.size() > 1
        ? nlohmann::json(cfg.engine.draft.draft_buckets)
        : nlohmann::json(cfg.engine.draft.draft_buckets.empty()
              ? int64_t{0}
              : cfg.engine.draft.draft_buckets[0]);
      std::ofstream(argv[2]) << nlohmann::json{{"num_draft", draft_json},
        {"results", results}}.dump(2)
                             << '\n';
    }
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    std::_Exit(0);
  } catch (const std::exception &e) {
    std::cerr << "rank " << rank << ": " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
