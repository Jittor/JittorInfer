// Full-checkpoint oracle: cold execution vs shared GDN snapshots, across slots
// and divergent suffixes, followed by recurrent decode and idle-slot resumes.
#include "../models/qwen3.5/runner-qwen35.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <mpi.h>

using Output = finer::engine::StepOutput;

struct Row {
  std::vector<float>   values;
  std::vector<int64_t> ids;
};

static void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

static Row row(const Output &out, int64_t slot) {
  return {out.vals.at(slot), out.indices.at(slot)};
}

static void compare(
  const Row &actual, const Row &reference, const char *label) {
  require(actual.ids.size() == reference.ids.size() && !actual.ids.empty(),
    "missing top-k output");
  std::map<int64_t, float> expected;
  for (size_t i = 0; i < reference.ids.size(); ++i)
    expected[reference.ids[i]] = reference.values[i];
  double err = 0, den = 0;
  float  mx     = 0;
  size_t common = 0;
  for (size_t i = 0; i < actual.ids.size(); ++i) {
    require(std::isfinite(actual.values[i]), "nonfinite logits");
    auto it = expected.find(actual.ids[i]);
    if (it == expected.end())
      continue;
    require(std::isfinite(it->second), "nonfinite reference");
    const float delta = actual.values[i] - it->second;
    mx                = std::max(mx, std::abs(delta));
    err += delta * delta;
    den += it->second * it->second;
    ++common;
  }
  const double rel = std::sqrt(err / std::max(den, 1e-30));
  std::cout << label << ": common=" << common << " rel_l2=" << rel
            << " max_abs=" << mx << std::endl;
  require(common * 100 >= expected.size() * 95 && rel <= .02 && mx <= .5,
    "snapshot continuation differs from cold execution");
}

int main(int argc, char **argv) {
  int provided, rank, world;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);
  try {
    require(argc == 2, "usage: test_qwen35_prefix config.json");
    auto j = nlohmann::json::parse(std::ifstream(argv[1]));
    finer::engine::EngineConfig cfg(j.at("engine"));
    if (cfg.tp.world_size() != world)
      throw std::runtime_error("TP world mismatch");
    cfg.tp = forch::ProcessGroup(rank, world);
    require(cfg.decode_num_seqs() >= 3 && cfg.prefill_graph_num_tokens() >= 256
        && cfg.n_context >= 280 && cfg.kv_cache.block_size == 128,
      "requires B>=3, T>=256, context>=280, block_size=128");
    require(cfg.kv_cache.gdn_cache_blocks >= 2 * cfg.decode_num_seqs(),
      "requires GDN snapshot block pool");
    // The aligned-prompt case below expects a checkpoint at every KV block.
    require(
      cfg.kv_cache.gdn_checkpoint_policy == cache::GDNSnapshotPolicy::Aligned
        || (cfg.kv_cache.gdn_checkpoint_policy
            == cache::GDNSnapshotPolicy::Interval
          && cfg.kv_cache.gdn_checkpoint_interval == cfg.kv_cache.block_size),
      "requires the default per-block checkpoint policy");
    finer::models::qwen35::Qwen35Runner runner(cfg,
      j.at("model").get<std::string>(),
      j.value("model_options", nlohmann::json::object()));
    const int64_t                       b = cfg.decode_num_seqs();
    std::vector<int64_t>                pos(b, 0);
    auto                                reset = [&](int64_t slot) {
      runner.reset_slot(slot);
      pos[slot] = 0;
    };
    auto clear = [&] {
      for (int64_t sid = 0; sid < b; ++sid)
        reset(sid);
      require(runner.reset_prefix_cache(), "idle cache reset failed");
    };
    auto admit = [&](int64_t sid, const std::vector<int64_t> &prompt) {
      const auto hit = runner.admit_request(sid, prompt, {}).cache_hint_len;
      pos[sid]       = hit;
      return hit;
    };
    auto step = [&](
                  int graph, const std::vector<std::vector<int64_t>> &tokens) {
      std::vector<finer::engine::SlotStep> slots(b);
      for (int64_t sid = 0; sid < b; ++sid)
        slots[sid] = {pos[sid], tokens[sid]};
      require(
        runner.can_run(graph, slots), "insufficient KV capacity for test");
      auto result = runner.step(graph, slots);
      for (int64_t sid = 0; sid < b; ++sid)
        pos[sid] += tokens[sid].size();
      return result;
    };
    auto prefill = [&](int64_t sid, const std::vector<int64_t> &prompt) {
      Output out;
      while (pos[sid] < static_cast<int64_t>(prompt.size())) {
        auto n = std::min<int64_t>(
          cfg.prefill_graph_num_tokens(), prompt.size() - pos[sid]);
        if (const auto checkpoint = runner.next_checkpoint(sid)) {
          require(*checkpoint > pos[sid], "stale checkpoint position");
          if (*checkpoint - pos[sid] <= n)
            n = *checkpoint - pos[sid];
        }
        require(n > 0, "prefill planner made no progress");
        std::vector<std::vector<int64_t>> tokens(b);
        tokens[sid] = {
          prompt.begin() + pos[sid], prompt.begin() + pos[sid] + n};
        out = step(1, tokens);
      }
      return row(out, sid);
    };
    auto cold = [&](const std::vector<int64_t> &prompt, int64_t decode_base) {
      clear();
      require(admit(0, prompt) == 0, "cold request unexpectedly hit cache");
      std::vector<Row> result{prefill(0, prompt)};
      for (int i = 0; i < 4; ++i) {
        std::vector<std::vector<int64_t>> tokens(b);
        tokens[0] = {decode_base + i};
        result.push_back(row(step(0, tokens), 0));
      }
      return result;
    };

    std::vector<int64_t> a(273);
    for (size_t i = 0; i < a.size(); ++i)
      a[i] = 100 + i;
    auto other = a;
    for (size_t i = 256; i < other.size(); ++i)
      other[i] = 400 + i;
    auto shorter     = std::vector<int64_t>(a.begin(), a.begin() + 260);
    shorter.back()   = 900;
    const auto ref_a = cold(a, 1000);
    const auto ref_b = cold(other, 1100);
    const auto ref_c = cold(shorter, 1200);

    clear();
    require(admit(0, a) == 0, "seed must miss");
    compare(prefill(0, a), ref_a[0], "seed");
    require(!runner.reset_prefix_cache(),
      "running requests must prevent cache reset");
    require(admit(1, other) == 256 && admit(2, shorter) == 256,
      "two divergent suffixes must share the live request's checkpoint");
    std::vector<std::vector<int64_t>> mixed(b);
    mixed[0] = {1000};
    mixed[1] = {other.begin() + 256, other.end()};
    mixed[2] = {shorter.begin() + 256, shorter.end()};
    auto out = step(1, mixed);
    compare(row(out, 0), ref_a[1], "live source after snapshot fork");
    compare(row(out, 1), ref_b[0], "shared snapshot suffix B");
    compare(row(out, 2), ref_c[0], "shared snapshot suffix C");
    for (int i = 0; i < 3; ++i) {
      std::vector<std::vector<int64_t>> tokens(b);
      if (i < 2)
        tokens[0] = {1001 + i};
      tokens[1] = {1100 + i};
      tokens[2] = {1200 + i};
      out       = step(0, tokens);
      if (i < 2)
        compare(row(out, 0), ref_a[i + 2], "source decode");
      compare(row(out, 1), ref_b[i + 1], "B decode");
      compare(row(out, 2), ref_c[i + 1], "C decode");
    }
    reset(1);
    require(admit(1, other) == 256, "decode must not mutate the cached source");
    compare(
      prefill(1, other), ref_b[0], "snapshot reused after several decodes");
    std::vector<std::vector<int64_t>> resumed(b);
    resumed[0] = {1003};
    resumed[2] = {1203};
    out        = step(0, resumed);
    compare(row(out, 0), ref_a[4], "idle source resumes");
    compare(row(out, 2), ref_c[4], "idle branch resumes");

    // An identical page-aligned prompt needs a checkpoint BEFORE its last
    // token. The planner must create 128, not merely cache the final state@256.
    const std::vector<int64_t> aligned(a.begin(), a.begin() + 256);
    const auto                 ref_aligned = cold(aligned, 1300);
    reset(0);
    require(
      admit(2, aligned) == 128, "aligned prompt must retain a logits suffix");
    compare(prefill(2, aligned), ref_aligned[0], "identical aligned prompt");
    clear();
    require(
      admit(1, aligned) == 0, "reset must clear KV and state checkpoints");
    compare(prefill(1, aligned), ref_aligned[0], "cold after reset");
    clear();
    require(admit(0, aligned) == 0, "all-slot seed must miss");
    prefill(0, aligned);
    reset(0);
    for (int64_t sid = 0; sid < b; ++sid)
      require(admit(sid, aligned) == 128,
        "every slot must attach the same immutable snapshot");
    while (pos[0] < static_cast<int64_t>(aligned.size())) {
      std::vector<std::vector<int64_t>> tokens(b);
      for (int64_t sid = 0; sid < b; ++sid) {
        const auto count = std::min<int64_t>(
          cfg.prefill_graph_num_tokens() / b, aligned.size() - pos[sid]);
        tokens[sid] = {
          aligned.begin() + pos[sid], aligned.begin() + pos[sid] + count};
      }
      out = step(1, tokens);
    }
    for (int64_t sid = 0; sid < b; ++sid)
      compare(row(out, sid), ref_aligned[0], "all slots fork one snapshot");
    clear();
    std::cout
      << "PASS Qwen35 prefix snapshots: shared forks, mixed prefill/decode, "
         "idle state, aligned prompts and cache reset\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  MPI_Finalize();
  return 0;
}
