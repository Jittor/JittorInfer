/// @file test_dflash2_forward.cpp
/// @brief NPU harness for the DFlash2 drafter alone, dumping candidate IDs
/// and pair scores to JSON for offline verification against reference models.
///
/// It drives the production draft path without the 27B target: a stand-in
/// verify graph writes context keys/values from synthetic "target hidden
/// states" (a closed-form function of position and channel, recomputed by
/// the script), then the draft graph proposes one block per slot. Only the
/// target's embedding and LM head are loaded. Slots cover a short context,
/// a context crossing the sliding window, and an idle slot (padding rows).
///
/// Usage (single card, or TP through forch's launcher):
///   test_dflash2_forward <target_dir> <draft_dir> <out.json> [num_draft]
/// FORCH_RANK_ID / FORCH_WORLD_SIZE select the TP group; rank 0 writes JSON.

#include "../models/common/runner.hpp"
#include "../models/dflash2/draft-kv-ring.hpp"
#include "../models/dflash2/model-dflash2.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>

#include <forch/huggingface/pretrained.hpp>
#include <forch/nn/embedding.hpp>
#include <forch/ops/runtime.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

using namespace finer;
using models::dflash2::DFlash2Config;
using models::dflash2::DFlash2Model;

namespace {

// Synthetic target feature of (position, channel); the script mirrors it.
float feature(int64_t position, int64_t channel) {
  return static_cast<float>(
    std::sin(0.37 * double(position) + 0.011 * double(channel))
    * (1.0 + double(channel % 7)) * 0.5);
}

struct TargetIO : forch::nn::Module {
  forch::nn::Embedding        *embed;
  models::VocabParallelLMHead *head;
  TargetIO(int64_t vocab, int64_t hidden, const engine::EngineConfig &cfg) {
    embed = register_loadable("model.language_model.embed_tokens",
      forch::nn::Embedding(vocab, hidden, forch::DType::BF16));
    head  = register_loadable("lm_head",
       models::VocabParallelLMHead(
        hidden, vocab, cfg.logits_topk, cfg.tp, forch::DType::BF16));
  }
};

class DraftHarness : public models::CacheRunner {
  struct RingParticipant final : models::CacheParticipant {
    models::dflash2::DraftKVRing &ring;
    explicit RingParticipant(models::dflash2::DraftKVRing &r) : ring(r) {}
    void prepare(
      const models::StepContext &ctx, forch::TensorList &inputs) override {
      ring.reserve(ctx.batch.counts, /*is_prefill=*/false);
      ring.feed_write(ctx.batch.counts, ctx.batch.width,
        cache::PackType::SlotOrdered, inputs, ctx.batch.active_slots);
    }
    void commit(
      const models::StepContext &, const cache::SlotTokens &tokens) override {
      std::vector<int64_t> counts(tokens.size());
      for (size_t sid = 0; sid < tokens.size(); ++sid)
        counts[sid] = static_cast<int64_t>(tokens[sid].size());
      ring.commit(counts);
    }
    void on_admit(int64_t slot, const models::AdmitInfo &) override {
      ring.admit_cold(slot);
    }
    void reset_slot(int64_t slot) override {
      ring.reset_slot(slot);
    }
  };

public:
  DraftHarness(const engine::EngineConfig &cfg, const std::string &target,
    const std::string &draft_dir, int64_t width)
      : CacheRunner(cfg), width_(width),
        config_(
          nlohmann::json::parse(std::ifstream(draft_dir + "/config.json"))) {
    auto &target_loader = make_owned<forch::huggingface::Pretrained>(target);
    io_ = &make_owned<TargetIO>(config_.vocab_size, config_.hidden_size, cfg);
    io_->load(&target_loader, "");
    auto &draft_loader = make_owned<forch::huggingface::Pretrained>(draft_dir);
    draft_             = &make_owned<DFlash2Model>(config_, cfg);
    draft_->load(&draft_loader, "");
    const auto slots = cfg.decode_num_seqs();
    create_slot_map(true, cache::AttentionVariant::Full, false, slots * width);
    models::dflash2::DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = slots;
    ring_cfg.window_tokens  = config_.sliding_window;
    ring_cfg.block_size     = cfg.kv_cache.block_size;
    ring_cfg.padding_tokens = slots * width;
    ring_cfg.prefix_caching = false;
    draft_kv_ = &make_owned<models::dflash2::DraftKVRing>(ring_cfg);
    register_participant(make_owned<RingParticipant>(*draft_kv_));
    for (size_t i = 0; i < draft_->layers->size(); ++i) {
      const cache::HeadGeometry g{
        (*draft_->layers)[i]->self_attn->num_key_value_heads, config_.head_dim};
      auto &kv = make_owned<cache::FullAttentionCache>(
        cache::FullAttentionCache::Config{&backend_, draft_kv_->storage_rows(),
          g, g, forch::DType::BF16, "draft" + std::to_string(i)});
      kv.init();
      caches_.push_back(&kv);
    }
    const auto tq   = slots * width;
    const auto feat = static_cast<int64_t>(config_.target_layer_ids.size())
      * config_.hidden_size;
    // Stand-in context-writing graph: context writes from fed features into the
    // independent DraftKVRing, plus dummy logits so it registers like a target.
    build_graph(
      {"verify", tq, width, decode_attention(), cache::PackType::SlotOrdered,
        engine::GraphKind::Decode, slots},
      [&, feat, tq, slots](
        const models::ForwardInputs &in) -> models::ForwardOutput {
        auto features = forch::op::create_input({tq, feat}, forch::DType::FP32)
                          .set_name("features")
          | forch::op::cast(forch::DType::BF16);
        const auto       &ring_w = draft_kv_->write_inputs(tq, slots);
        forch::TensorList trackers;
        draft_->write_context(
          features, in.position_ids, ring_w, caches_, trackers);
        auto acc = trackers[0] | forch::op::cast(forch::DType::FP32);
        for (size_t i = 1; i < trackers.size(); ++i)
          acc = forch::op::add(
            acc, trackers[i] | forch::op::cast(forch::DType::FP32));
        return {io_->head->forward(io_->embed->forward(in.input_ids)),
          {acc.set_name("context_tracker")}};
      });
    auto ids =
      forch::op::create_input({tq}, forch::DType::INT64).set_name("input_ids");
    auto pos = forch::op::create_input({tq}, forch::DType::INT64)
                 .set_name("position_ids");
    const auto &ring_p = draft_kv_->propose_inputs(tq, slots);
    auto        p      = draft_->propose(ids, io_->embed->forward(ids), pos,
                  cache::AttentionType::PagedBSND, ring_p, caches_, width, *io_->head);
    p.scores.set_name("draft_scores");
    p.candidates.set_name("draft_candidates");
    draft_graph_ =
      register_graph(forch::Graph({p.scores, p.candidates}).set_name("draft"));
    compile_and_load_graphs();
  }

  /// Feed one context chunk per slot; features are recomputed per row, or
  /// read from real target features [L, feat] for slot 0 when given.
  void context(const std::vector<engine::SlotStep> &slots,
    const std::vector<float>                       &real = {}) {
    const auto feat = static_cast<int64_t>(config_.target_layer_ids.size())
      * config_.hidden_size;
    std::vector<float> values(slots.size() * width_ * feat, 0.0F);
    for (size_t sid = 0; sid < slots.size(); ++sid)
      for (size_t j = 0; j < slots[sid].tokens.size(); ++j)
        for (int64_t c = 0; c < feat; ++c) {
          const auto p = slots[sid].start_position + int64_t(j);
          values[(sid * width_ + j) * feat + c] =
            sid == 0 && !real.empty() ? real[p * feat + c] : feature(p, c);
        }
    features_ = forch::op::load_from_vector(
      std::move(values), {int64_t(slots.size()) * width_, feat})
                  .set_name("features");
    step(0, slots);
  }

  engine::DraftOutput draft(const std::vector<engine::SlotStep> &slots) {
    std::vector<std::vector<int64_t>> blocks(slots.size());
    std::vector<engine::SlotStep>     plan(slots.size());
    for (size_t sid = 0; sid < slots.size(); ++sid) {
      if (slots[sid].tokens.empty())
        continue;
      blocks[sid].assign(width_, config_.mask_token_id);
      blocks[sid][0] = slots[sid].tokens[0];
      plan[sid]      = {slots[sid].start_position, blocks[sid]};
    }
    const auto batch  = pack(0, plan);
    auto       inputs = engine::token_inputs(batch);
    draft_kv_->reserve(batch.counts, /*is_prefill=*/false);
    draft_kv_->feed_propose(
      batch.counts, batch.width, config_.is_causal, inputs, batch.active_slots);
    for (const auto *kv : caches_)
      kv->feed(inputs);
    auto device_outputs = run_graph(*draft_graph_, inputs);
    auto scores_host =
      device_outputs.get("draft_scores") | forch::to_host(backend_);
    auto cand_host =
      device_outputs.get("draft_candidates") | forch::to_host(backend_);
    auto raw = [](const forch::Tensor &tensor) {
      return dynamic_cast<const forch::op::Runtime *>(tensor.get_op())
        ->get_data();
    };
    const auto          n = width_ - 1, k = config_.selector_top_k;
    const auto         *s = reinterpret_cast<const float *>(raw(scores_host));
    const auto         *c = reinterpret_cast<const int64_t *>(raw(cand_host));
    engine::DraftOutput out{k, {}, {}};
    for (size_t sid = 0; sid < slots.size(); ++sid) {
      out.candidates.emplace_back(c + sid * n * k, c + (sid + 1) * n * k);
      out.scores.emplace_back(s + sid * n * k * k, s + (sid + 1) * n * k * k);
    }
    return out;
  }

private:
  void feed_caches(forch::TensorList &inputs) const override {
    for (const auto *kv : caches_)
      kv->feed(inputs);
    inputs.push_back(*features_);
  }

  int64_t                                  width_;
  DFlash2Config                            config_;
  TargetIO                                *io_       = nullptr;
  DFlash2Model                            *draft_    = nullptr;
  models::dflash2::DraftKVRing            *draft_kv_ = nullptr;
  std::vector<cache::FullAttentionCache *> caches_;
  std::optional<forch::Tensor>             features_;
  std::optional<GraphId>                   draft_graph_;
};

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "usage: " << argv[0]
              << " <target_dir> <draft_dir> <out.json> [num_draft]\n";
    return 2;
  }
  try {
    const int64_t num_draft = argc > 4 ? std::stoll(argv[4]) : 5;
    const auto    env       = [](const char *name, int64_t fallback) {
      const char *v = std::getenv(name);
      return v ? std::stoll(v) : fallback;
    };
    nlohmann::json       j = {{"n_context", 4096}, {"decode_num_seqs", 4},
            {"prefill_graph_num_tokens", 4 * (num_draft + 1)}, {"logits_topk", 16},
            {"kv_cache", {{"paged", true}, {"num_pages", 64}}},
            {"optimization",
              {{"fuse_rope", true}, {"fuse_attention", true},
                {"ge_precision_mode",
            std::getenv("FINER_HARNESS_PRECISION")
                    ? std::getenv("FINER_HARNESS_PRECISION")
                    : "auto_bf16"}}}};
    engine::EngineConfig cfg(j);
    cfg.tp =
      forch::ProcessGroup(env("FORCH_RANK_ID", 0), env("FORCH_WORLD_SIZE", 1));
    const auto   width = num_draft + 1;
    DraftHarness runner(cfg, argv[1], argv[2], width);

    // Slot 0: short context; slot 1: crosses the 2048 window; slot 2:
    // 2600 tokens, wrapping the 18-block (2304) ring buffer and shifting
    // base_pos to 512; slot 3 stays idle. FINER_HARNESS_FEATURES=PREFIX
    // replaces slot 0 by real target features (PREFIX.bin, FP32 [L, feat])
    // with the context and anchor of PREFIX.json.
    std::vector<int64_t>              lengths{23, 2100, 2600, 0};
    std::vector<int64_t>              fed(4, 0);
    std::vector<std::vector<int64_t>> ids(4);
    std::vector<float>                real;
    std::optional<int64_t>            real_anchor;
    const char *features = std::getenv("FINER_HARNESS_FEATURES");
    if (features) {
      const auto meta =
        nlohmann::json::parse(std::ifstream(std::string(features) + ".json"));
      ids[0]      = meta.at("context").get<std::vector<int64_t>>();
      real_anchor = meta.at("anchor").get<int64_t>();
      lengths[0]  = static_cast<int64_t>(ids[0].size());
      std::ifstream bin(std::string(features) + ".bin", std::ios::binary);
      real.resize(
        meta.at("shape")[0].get<size_t>() * meta.at("shape")[1].get<size_t>());
      bin.read(reinterpret_cast<char *>(real.data()),
        static_cast<std::streamsize>(real.size() * sizeof(float)));
    }
    for (int64_t sid = 0; sid < 4; ++sid) {
      if (sid > 0 || !features)
        for (int64_t p = 0; p < lengths[sid]; ++p)
          ids[sid].push_back((p * 131 + sid * 17) % 200000 + 1000);
      if (lengths[sid])
        runner.admit_request(sid, ids[sid], {});
    }
    for (bool more = true; more;) {
      more = false;
      std::vector<engine::SlotStep> plan(4);
      for (int64_t sid = 0; sid < 4; ++sid) {
        const auto take = std::min(width, lengths[sid] - fed[sid]);
        if (take <= 0)
          continue;
        plan[sid] = {
          fed[sid], std::span<const int64_t>(ids[sid]).subspan(fed[sid], take)};
        fed[sid] += take;
        more = true;
      }
      if (more)
        runner.context(plan, real);
    }
    std::vector<std::vector<int64_t>> anchors(4);
    std::vector<engine::SlotStep>     plan(4);
    for (int64_t sid = 0; sid < 4; ++sid) {
      if (!lengths[sid])
        continue;
      anchors[sid].assign(
        width, sid == 0 && real_anchor ? *real_anchor : 4242 + sid);
      plan[sid] = {lengths[sid], anchors[sid]};
    }
    const auto out = runner.draft(plan);
    if (cfg.tp.rank_id() == 0) {
      nlohmann::json report = {{"num_draft", num_draft}, {"top_k", out.top_k},
        {"slots", nlohmann::json::array()}};
      for (int64_t sid = 0; sid < 4; ++sid) {
        if (!lengths[sid])
          continue;
        report["slots"].push_back(
          {{"slot", sid}, {"context", ids[sid]}, {"anchor", anchors[sid][0]},
            {"candidates", out.candidates[sid]}, {"scores", out.scores[sid]},
            {"features", sid == 0 && features ? features : ""}});
      }
      std::ofstream(argv[3]) << report.dump();
      std::cout << "wrote " << argv[3] << '\n';
    }
    std::_Exit(0); // Skip GE teardown subprocess noise, as the server does.
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
