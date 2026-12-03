// Fixed-context decode microbenchmark. Re-prefill before each sample so KV
// position and recurrent GDN state are identical; restoration is not timed.
#include "../models/qwen3.5/runner-qwen35.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <mpi.h>

int main(int argc, char **argv) {
  int provided, rank, world;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  try {
    if (argc != 2)
      throw std::runtime_error("usage: bench_qwen35_decode config.json");
    auto j = nlohmann::json::parse(std::ifstream(argv[1]));
    finer::engine::EngineConfig cfg(j.at("engine"));
    if (cfg.tp.world_size() != world)
      throw std::runtime_error("requires matching TP world");
    cfg.tp             = forch::ProcessGroup(rank, world);
    const auto &bench  = j.at("benchmark");
    auto        prompt = nlohmann::json::parse(
      std::ifstream(bench.at("prompt_file").get<std::string>()))
                    .at("ids")
                    .get<std::vector<int64_t>>();
    const int warmup         = bench.value("warmup", 3),
              samples        = bench.value("samples", 20),
              steps          = bench.value("decode_steps", 1);
    const int64_t prompt_len = static_cast<int64_t>(prompt.size());
    if (prompt.empty() || samples < 1 || warmup < 0 || steps < 1
      || cfg.n_context < prompt_len + steps)
      throw std::runtime_error(
        "requires a non-empty prompt and valid sample counts fitting context");
    // Long correctness runs stream each step to disk instead of retaining
    // all TopK outputs. Replay reference tokens to isolate numerical drift
    // from autoregressive token-selection differences.
    std::vector<std::vector<int64_t>> replay;
    if (bench.contains("input_tokens_file")) {
      replay = nlohmann::json::parse(
        std::ifstream(bench.at("input_tokens_file").get<std::string>()))
                 .at("tokens")
                 .get<std::vector<std::vector<int64_t>>>();
      if (replay.size() != static_cast<size_t>(steps))
        throw std::runtime_error("replay step count mismatch");
      for (const auto &row : replay)
        if (row.size() != static_cast<size_t>(cfg.decode_num_seqs()))
          throw std::runtime_error("replay batch size mismatch");
    }
    const bool trace_mode = bench.contains("trace_output");
    if (trace_mode && (warmup || samples != 1))
      throw std::runtime_error("trace mode requires one sample and no warmup");
    std::ofstream trace;
    if (trace_mode && rank == 0) {
      trace.open(bench.at("trace_output").get<std::string>());
      if (!trace)
        throw std::runtime_error("cannot open trace output");
    }
    finer::models::qwen35::Qwen35Runner runner(cfg,
      j.at("model").get<std::string>(),
      j.value("model_options", nlohmann::json::object()));
    int                                 prefill = -1, decode = -1;
    const auto                          infos = runner.graph_infos();
    for (size_t i = 0; i < infos.size(); ++i) {
      if (infos[i].name == "qwen35_decode")
        decode = i;
      if (infos[i].produces_logits && infos[i].max_tokens_per_slot == 0
        && infos[i].max_total_tokens
          >= cfg.decode_num_seqs() * int64_t(prompt.size())
        && (prefill < 0
          || infos[i].max_total_tokens < infos[prefill].max_total_tokens))
        prefill = i;
    }
    if (decode < 0 || prefill < 0)
      throw std::runtime_error(
        "requires decode and a prefill graph covering the full batch");
    std::vector<double> times, prefill_times;
    nlohmann::json      reference;
    for (int rep = -warmup; rep < samples; ++rep) {
      std::vector<finer::engine::SlotStep> slots(cfg.decode_num_seqs());
      std::vector<std::vector<int64_t>> prompts(cfg.decode_num_seqs(), prompt);
      for (int64_t sid = 0; sid < cfg.decode_num_seqs(); ++sid)
        runner.reset_slot(sid);
      if (cfg.kv_cache.prefix_caching && !runner.reset_prefix_cache())
        throw std::runtime_error(
          "failed to reset prefix cache between samples");
      for (int64_t sid = 0; sid < cfg.decode_num_seqs(); ++sid) {
        if (bench.value("diverse_prompts", false))
          prompts[sid].back() += sid;
        if (runner.admit_request(sid, prompts[sid], {}).cache_hint_len != 0)
          throw std::runtime_error("unexpected prefix hit");
        slots[sid] = {0, prompts[sid]};
      }
      if (!runner.can_run(prefill, slots))
        throw std::runtime_error("prefill exceeds KV capacity");
      MPI_Barrier(MPI_COMM_WORLD);
      const auto   prefill_start = std::chrono::steady_clock::now();
      auto         before        = runner.step(prefill, slots);
      const double prefill_local = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - prefill_start)
                                     .count();
      double prefill_ms;
      MPI_Allreduce(
        &prefill_local, &prefill_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if (rep >= 0)
        prefill_times.push_back(prefill_ms);
      if (trace_mode && rank == 0)
        trace << nlohmann::json(
          {{"step", -1}, {"indices", before.indices}, {"values", before.vals}})
                   .dump()
              << '\n';
      nlohmann::json current = nlohmann::json::array();
      double         elapsed = 0;
      for (int step = 0; step < steps; ++step) {
        std::vector<int64_t> next_tokens(cfg.decode_num_seqs());
        for (int64_t sid = 0; sid < cfg.decode_num_seqs(); ++sid) {
          next_tokens[sid] = replay.empty() ? before.indices.at(sid).at(0)
                                            : replay.at(step).at(sid);
          slots[sid]       = {
            prompt_len + step, std::span<const int64_t>(&next_tokens[sid], 1)};
        }
        if (!runner.can_run(decode, slots))
          throw std::runtime_error("decode exceeds KV capacity");
        MPI_Barrier(MPI_COMM_WORLD);
        const auto   start    = std::chrono::steady_clock::now();
        auto         after    = runner.step(decode, slots);
        const double local_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start)
                                  .count();
        double step_ms;
        MPI_Allreduce(
          &local_ms, &step_ms, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        for (const auto &row : after.vals)
          for (float v : row)
            if (!std::isfinite(v))
              throw std::runtime_error("nonfinite decode logits");
        if (trace_mode) {
          if (rank == 0) {
            trace << nlohmann::json(
              {{"step", step}, {"tokens", next_tokens},
                {"indices", after.indices}, {"values", after.vals},
                {"step_ms", step_ms}})
                       .dump()
                  << '\n';
            if (!trace)
              throw std::runtime_error("cannot write trace output");
            if ((step + 1) % 64 == 0)
              std::cout << "TRACE decode_steps=" << step + 1 << std::endl;
          }
        } else {
          current.push_back(
            {{"indices", after.indices}, {"values", after.vals}});
        }
        if (step == 0)
          elapsed = step_ms;
        before = std::move(after);
      }
      if (!trace_mode && steps == 1)
        current = current.at(0);
      if (reference.is_null())
        reference = current;
      else if (reference != current)
        throw std::runtime_error(
          "fixed-context repetition changed decode output");
      if (rep >= 0)
        times.push_back(elapsed);
      if (rank == 0)
        std::cout << "DECODE prompt=" << prompt_len << " sample=" << rep
                  << " batch=" << cfg.decode_num_seqs()
                  << " step_ms=" << elapsed << std::endl;
    }
    if (rank == 0) {
      auto sorted = times;
      std::sort(sorted.begin(), sorted.end());
      nlohmann::json result = {{"prompt_tokens", prompt.size()},
        {"batch", cfg.decode_num_seqs()}, {"tp", world}, {"samples_ms", times},
        {"decode_steps", steps}, {"prefill_samples_ms", prefill_times},
        {"p50_ms", sorted[sorted.size() / 2]},
        {"p95_ms",
          sorted[std::min(
            sorted.size() - 1, size_t(std::ceil(sorted.size() * .95) - 1))]},
        {"metric",
          "blocking runner.step; includes input preparation and top-k "
          "readback; max across ranks; state restored before every sample"},
        {"output", reference}, {"config", j}};
      std::ofstream(bench.at("output").get<std::string>())
        << result.dump(2) << '\n';
      std::cout << "PASS fixed-context decode p50_ms=" << result["p50_ms"]
                << std::endl;
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
}
