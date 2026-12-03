// Compare a compact variable-length prefill (including holes and continuation)
// with recurrent token-at-a-time execution of the same checkpoint and session.
#include "../models/qwen3.5/runner-qwen35.hpp"
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <mpi.h>

int main(int argc, char **argv) {
  int provided, rank, world;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  try {
    if (argc != 2)
      throw std::runtime_error("usage: test_qwen35_prefill config.json");
    auto j = nlohmann::json::parse(std::ifstream(argv[1]));
    finer::engine::EngineConfig cfg(j.at("engine"));
    if (cfg.tp.world_size() != world)
      throw std::runtime_error("TP world mismatch");
    cfg.tp = forch::ProcessGroup(rank, world);
    if (cfg.decode_num_seqs() != 3 || cfg.prefill_graph_num_tokens() < 72)
      throw std::runtime_error("requires B=3, T>=72");
    finer::models::qwen35::Qwen35Runner runner(cfg,
      j.at("model").get<std::string>(),
      j.value("model_options", nlohmann::json::object()));
    if (runner.graph_infos().size() != 2
      || runner.graph_infos()[1].max_tokens_per_slot != 0)
      throw std::runtime_error("missing compact prefill graph");
    std::vector<std::vector<int64_t>> prompts(3);
    for (int s = 0; s < 3; ++s)
      for (int i = 0; i < (s == 0 ? 65 : s == 1 ? 3 : 1); ++i)
        prompts[s].push_back(100 + s * 100 + i);
    using Output = finer::engine::StepOutput;
    auto execute = [&](bool compact) {
      std::vector<int64_t> pos(3, 0);
      for (int s = 0; s < 3; ++s) {
        runner.reset_slot(s);
        runner.admit_request(s, prompts[s], {});
      }
      auto step = [&](int                                    graph,
                    const std::vector<std::vector<int64_t>> &tokens) {
        std::vector<finer::engine::SlotStep> slots(3);
        for (int s = 0; s < 3; ++s)
          slots[s] = {pos[s], tokens[s]};
        if (!runner.can_run(graph, slots))
          throw std::runtime_error("test exceeds KV capacity");
        auto out = runner.step(graph, slots);
        for (int s = 0; s < 3; ++s)
          pos[s] += tokens[s].size();
        return out;
      };
      Output prompt_out = finer::engine::empty_step(3);
      if (compact)
        prompt_out = step(1, prompts);
      else
        for (int i = 0; i < 65; ++i) {
          std::vector<std::vector<int64_t>> tokens(3);
          for (int s = 0; s < 3; ++s)
            if (i < int(prompts[s].size()))
              tokens[s] = {prompts[s][i]};
          auto out = step(0, tokens);
          for (int sid = 0; sid < 3; ++sid)
            if (!tokens[sid].empty()) {
              prompt_out.vals[sid]    = out.vals[sid];
              prompt_out.indices[sid] = out.indices[sid];
            }
        }
      // Every slot already owns nonzero state. A hole must preserve it.
      std::vector<std::vector<int64_t>> continuation{
        {401, 402, 403}, {}, {501, 502}};
      if (compact)
        step(1, continuation);
      else
        for (int i = 0; i < 3; ++i) {
          std::vector<std::vector<int64_t>> tokens(3);
          for (int s = 0; s < 3; ++s)
            if (i < int(continuation[s].size()))
              tokens[s] = {continuation[s][i]};
          step(0, tokens);
        }
      // Leading/trailing idle slots and a tiny tail in the same static graph.
      step(compact ? 1 : 0, {{}, {550}, {}});
      std::vector<Output> results{prompt_out};
      for (int i = 0; i < 3; ++i)
        results.push_back(step(0, {{601 + i}, {701 + i}, {801 + i}}));
      return results;
    };
    const auto reference = execute(false), actual = execute(true);
    for (size_t t = 0; t < actual.size(); ++t)
      for (int s = 0; s < 3; ++s) {
        std::map<int64_t, float> want;
        for (size_t i = 0; i < reference[t].indices[s].size(); ++i)
          want[reference[t].indices[s][i]] = reference[t].vals[s][i];
        if (want.size() != static_cast<size_t>(cfg.logits_topk)
          || actual[t].indices[s].size() != want.size())
          throw std::runtime_error("missing top-k output");
        double err = 0, den = 0;
        float  mx     = 0;
        size_t common = 0;
        for (size_t i = 0; i < actual[t].indices[s].size(); ++i) {
          const auto v = actual[t].vals[s][i];
          if (!std::isfinite(v))
            throw std::runtime_error("nonfinite logits");
          auto it = want.find(actual[t].indices[s][i]);
          if (it == want.end())
            continue;
          float d = v - it->second;
          err += d * d;
          den += it->second * it->second;
          mx = std::max(mx, std::abs(d));
          ++common;
        }
        double relative = std::sqrt(err / std::max(den, 1e-30));
        std::cout << "step=" << t << " slot=" << s << " common=" << common
                  << " rel_l2=" << relative << " max_abs=" << mx << std::endl;
        // BF16 kernels and GEMM batching differ; compare token-aligned logits
        // and top-k overlap rather than requiring ties to sort identically.
        if (common * 100 < want.size() * 95 || relative > .02 || mx > .5)
          throw std::runtime_error("compact prefill differs from recurrence");
      }
    std::cout << "PASS compact Qwen35 prefill -> recurrent decode, partial "
                 "batch and idle state\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
  return 0;
}
