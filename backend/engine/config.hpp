#pragma once

#include "../cache/gdn-snapshot-manager/policy.hpp"
#include "../cache/types.hpp"
#include <algorithm>
#include <cstdint>
#include <forch/backend/forch-ge.hpp>
#include <forch/distributed.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace finer::engine {

struct EngineConfig {
  struct Optimization {
    // use fused kernels for Rotary Positional Embeddings (RoPE)
    bool fuse_rope = false;

    // use fused kernels for attention (e.g., FlashAttention)
    bool fuse_attention = false;

    // Native GDR with BF16 state; false selects FP32 eager recurrence/state.
    bool fused_gdn_attention = true;

    // fused MoE pipeline (gate + sparse dispatch); false = generic eager chain
    bool fuse_moe = false;

    // GDN decode state updates in place over the unified pool (avoids extra
    // gather/scatter copies when fused_gdn_attention is enabled).
    bool gdn_inplace_decode = true;

    // Use ScatterNdUpdate instead of ScatterUpdate on slot-ordered decode.
    bool scatter_nd_decode = true;

    forch::GEBackend::GEBuildOptions::PrecisionMode ge_precision_mode =
      forch::GEBackend::GEBuildOptions::PrecisionMode::Origin;

    Optimization() = default;
    Optimization(const nlohmann::json &j) {
      fuse_rope           = j.value("fuse_rope", false);
      fuse_attention      = j.value("fuse_attention", false);
      fused_gdn_attention = j.value("fused_gdn_attention", true);
      fuse_moe            = j.value("fuse_moe", false);
      gdn_inplace_decode  = j.value("gdn_inplace_decode", true);
      scatter_nd_decode   = j.value("scatter_nd_decode", true);

      if (j.contains("ge_precision_mode")) {
        auto mode_str = j["ge_precision_mode"].get<std::string>();
        if (mode_str == "origin") {
          ge_precision_mode =
            forch::GEBackend::GEBuildOptions::PrecisionMode::Origin;
        } else if (mode_str == "auto_fp16") {
          ge_precision_mode =
            forch::GEBackend::GEBuildOptions::PrecisionMode::AutoToFP16;
        } else if (mode_str == "auto_bf16") {
          ge_precision_mode =
            forch::GEBackend::GEBuildOptions::PrecisionMode::AutoToBF16;
        } else if (mode_str == "force_fp16") {
          ge_precision_mode =
            forch::GEBackend::GEBuildOptions::PrecisionMode::ForceFP16;
        } else {
          spdlog::warn(
            "Unknown ge_precision_mode '{}', using default 'origin'", mode_str);
        }
      }
    }
  } optimization;

  struct KVCacheConfig {
    bool    paged      = true;
    int64_t block_size = 128;
    // Physical data pages per pool, independent of concurrent slot count.
    // Zero chooses the minimum capacity for one full context.
    int64_t               num_pages       = 0;
    cache::EvictionPolicy eviction_policy = cache::EvictionPolicy::LRU;

    bool prefix_caching = true;

    // GDN recurrent state block pool size; 0 uses per-slot storage (no prefix
    // reuse for recurrent layers).
    int64_t gdn_cache_blocks = 0;

    // GDN prefix checkpoint placement strategy:
    // - aligned: every completed KV boundary + prompt tail (default when
    //   gdn_checkpoint_interval == 0)
    // - interval: fixed multiples of gdn_checkpoint_interval (inferred when
    //   gdn_checkpoint_policy is omitted and gdn_checkpoint_interval > 0)
    // - prompt_end: single checkpoint per request at last_prefix_position()
    cache::GDNSnapshotPolicy gdn_checkpoint_policy =
      cache::GDNSnapshotPolicy::Aligned;

    // Fixed token interval for Interval checkpoint policy; must be a positive
    // multiple of block_size when policy is Interval, and 0 otherwise.
    int64_t gdn_checkpoint_interval = 0;

    KVCacheConfig() = default;
    explicit KVCacheConfig(const nlohmann::json &j) {
      paged                   = j.value("paged", true);
      prefix_caching          = j.value("prefix_caching", true);
      block_size              = j.value("block_size", int64_t{128});
      num_pages               = j.value("num_pages", int64_t{0});
      gdn_cache_blocks        = j.value("gdn_cache_blocks", int64_t{0});
      gdn_checkpoint_interval = j.value("gdn_checkpoint_interval", int64_t{0});
      if (num_pages < 0)
        throw std::invalid_argument(
          "engine.kv_cache.num_pages must be nonnegative");
      // The production TND + paged MLA paths have been validated at 128.
      // Reject other sizes until their kernel combinations are verified.
      if (block_size != 128)
        throw std::invalid_argument(
          "engine.kv_cache.block_size: currently only 128 is supported");
      if (gdn_cache_blocks < 0)
        throw std::invalid_argument(
          "engine.kv_cache.gdn_cache_blocks must be nonnegative");
      if (gdn_checkpoint_interval < 0)
        throw std::invalid_argument(
          "engine.kv_cache.gdn_checkpoint_interval must be nonnegative");
      if (gdn_checkpoint_interval > 0
        && gdn_checkpoint_interval % block_size != 0)
        throw std::invalid_argument(
          "engine.kv_cache.gdn_checkpoint_interval must be a multiple of "
          "engine.kv_cache.block_size");
      if (j.contains("gdn_checkpoint_policy")) {
        const auto ckpt_policy = j.at("gdn_checkpoint_policy").get<std::string>();
        if (ckpt_policy == "aligned")
          gdn_checkpoint_policy = cache::GDNSnapshotPolicy::Aligned;
        else if (ckpt_policy == "interval")
          gdn_checkpoint_policy = cache::GDNSnapshotPolicy::Interval;
        else if (ckpt_policy == "prompt_end")
          gdn_checkpoint_policy = cache::GDNSnapshotPolicy::PromptEnd;
        else
          throw std::invalid_argument(
            "engine.kv_cache.gdn_checkpoint_policy: expected aligned, "
            "interval or prompt_end");
      } else if (gdn_checkpoint_interval > 0) {
        gdn_checkpoint_policy = cache::GDNSnapshotPolicy::Interval;
      }
      if (gdn_checkpoint_policy == cache::GDNSnapshotPolicy::Interval
        && gdn_checkpoint_interval <= 0)
        throw std::invalid_argument(
          "engine.kv_cache.gdn_checkpoint_policy=interval requires positive "
          "gdn_checkpoint_interval");
      if (gdn_checkpoint_policy != cache::GDNSnapshotPolicy::Interval
        && gdn_checkpoint_interval != 0)
        throw std::invalid_argument(
          "engine.kv_cache.gdn_checkpoint_interval is only valid when "
          "gdn_checkpoint_policy is interval");
      const auto policy = j.value("eviction_policy", std::string("lru"));
      if (policy == "lru")
        eviction_policy = cache::EvictionPolicy::LRU;
      else if (policy == "lfu")
        eviction_policy = cache::EvictionPolicy::LFU;
      else if (policy == "fifo")
        eviction_policy = cache::EvictionPolicy::FIFO;
      else
        throw std::invalid_argument(
          "engine.kv_cache.eviction_policy: expected lru, lfu or fifo");
    }
  } kv_cache;

  // Speculative decoding with per-bucket draft token counts.
  struct DraftConfig {
    enum class Policy { Strict, Rejection };

    std::string arch;
    std::string model;
    // Aligned 1-to-1 with decode_seq_buckets (each entry in [0, 7]); empty
    // disables speculation.
    std::vector<int64_t> draft_buckets;
    Policy               policy = Policy::Strict;
    // Independent DraftKVRing page count; 0 selects the bounded default pool.
    int64_t kv_pages = 0;

    bool enabled() const {
      return std::any_of(draft_buckets.begin(), draft_buckets.end(),
        [](int64_t d) { return d > 0; });
    }

    int64_t num_draft_for_bucket(size_t idx) const {
      return draft_buckets.at(idx);
    }

    DraftConfig() = default;
    explicit DraftConfig(const nlohmann::json &j, size_t bucket_count = 0) {
      arch  = j.value("arch", std::string{});
      model = j.value("model", std::string{});
      if (arch != "dflash2")
        throw std::invalid_argument("engine.draft.arch: expected dflash2");
      if (model.empty())
        throw std::invalid_argument("engine.draft.model is required");
      if (!j.contains("num_draft"))
        throw std::invalid_argument("engine.draft.num_draft must be in [1, 7]");
      const auto &nd = j.at("num_draft");
      // The GDN recurrence kernel takes at most 8 rows per sequence, and the
      // verified block is the anchor plus num_draft drafts.
      if (nd.is_number_integer()) {
        const auto d = nd.get<int64_t>();
        if (d < 1 || d > 7)
          throw std::invalid_argument(
            "engine.draft.num_draft must be in [1, 7]");
        draft_buckets.assign(bucket_count ? bucket_count : 1, d);
      } else if (nd.is_array()) {
        if (nd.empty())
          throw std::invalid_argument(
            "engine.draft.num_draft array must not be empty");
        if (bucket_count && nd.size() != bucket_count)
          throw std::invalid_argument(
            "engine.draft.num_draft array length must match "
            "decode_num_seqs length");
        draft_buckets.reserve(nd.size());
        bool any_positive = false;
        for (const auto &item : nd) {
          if (!item.is_number_integer())
            throw std::invalid_argument(
              "engine.draft.num_draft entries must be integers in [0, 7]");
          const auto d = item.get<int64_t>();
          if (d < 0 || d > 7)
            throw std::invalid_argument(
              "engine.draft.num_draft entries must be integers in [0, 7]");
          any_positive |= d > 0;
          draft_buckets.push_back(d);
        }
        if (!any_positive)
          throw std::invalid_argument(
            "engine.draft.num_draft array must contain at least one "
            "positive value");
      } else {
        throw std::invalid_argument(
          "engine.draft.num_draft must be an integer in [1, 7] or an "
          "integer array matching decode_num_seqs");
      }
      const auto name = j.value("policy", std::string("strict"));
      if (name == "strict")
        policy = Policy::Strict;
      else if (name == "rejection")
        policy = Policy::Rejection;
      else
        throw std::invalid_argument(
          "engine.draft.policy: expected strict or rejection");
      kv_pages = j.value("kv_pages", int64_t{0});
      if (kv_pages < 0)
        throw std::invalid_argument(
          "engine.draft.kv_pages must be nonnegative");
    }
  } draft;

  // overall context size for all batches
  int64_t n_context = 4096;

  // Sorted unique decode sequence buckets; back() is the shared request slot
  // pool size.
  std::vector<int64_t> decode_seq_buckets = {4};

  // NPU-side TopK for logits reduction. Must be > 0; for full logits set it
  // manually to == vocab_size (runners build topk(top_k_, ...)
  // unconditionally).
  int64_t logits_topk = 2048;

  // Sorted unique prefill token budgets; back() is the maximum prefill budget.
  std::vector<int64_t> prefill_token_budgets = {2048};

  int64_t decode_num_seqs() const {
    return decode_seq_buckets.back();
  }
  int64_t prefill_graph_num_tokens() const {
    return prefill_token_budgets.back();
  }

  // Maximum concurrent GE build/compile jobs during model startup.
  int64_t graph_build_threads = 2;

  // only compute a prefix of layers for debugging
  // -1 means all layers
  int64_t n_model_layers = -1;

  // Tensor-parallel group. JSON gives only the size; bin/ fills in the rank
  // after checking it against the launched MPI world.
  forch::ProcessGroup tp;

  // GE must join the same group the model graphs are built for.
  forch::GEBackend::Options ge_options() const {
    auto options  = forch::GEBackend::Options::from_env();
    options.group = tp;
    return options;
  }

  EngineConfig() = default;
  EngineConfig(const nlohmann::json &j) {
    if (j.contains("kv_cache"))
      kv_cache = KVCacheConfig(j["kv_cache"]);
    if (j.contains("optimization")) {
      optimization = Optimization(j["optimization"]);
    }
    n_context = j.value("n_context", 4096);
    if (n_context <= 0)
      throw std::invalid_argument("EngineConfig: n_context must be positive");
    if (j.contains("max_num_request") || j.contains("max_num_batched_tokens"))
      throw std::invalid_argument("EngineConfig: use decode_num_seqs and "
                                  "prefill_graph_num_tokens");
    if (j.contains("prefill_token_budgets"))
      throw std::invalid_argument(
        "EngineConfig: pass an array to prefill_graph_num_tokens instead of "
        "prefill_token_budgets");
    auto parse_raw_buckets = [&](const char *key,
                               int64_t       fallback) -> std::vector<int64_t> {
      if (!j.contains(key))
        return {fallback};
      const auto &node = j.at(key);
      if (node.is_number_integer()) {
        const auto value = node.get<int64_t>();
        if (value <= 0)
          throw std::invalid_argument(
            std::string("EngineConfig: ") + key + " must be positive");
        return {value};
      }
      if (node.is_array()) {
        if (node.empty())
          throw std::invalid_argument(
            std::string("EngineConfig: ") + key + " array must not be empty");
        std::vector<int64_t> values;
        values.reserve(node.size());
        for (const auto &item : node) {
          if (!item.is_number_integer())
            throw std::invalid_argument(std::string("EngineConfig: ") + key
              + " entries must be positive integers");
          const auto value = item.get<int64_t>();
          if (value <= 0)
            throw std::invalid_argument(std::string("EngineConfig: ") + key
              + " entries must be positive integers");
          values.push_back(value);
        }
        return values;
      }
      throw std::invalid_argument(std::string("EngineConfig: ") + key
        + " must be a positive integer or array of positive integers");
    };
    auto raw_decode = parse_raw_buckets("decode_num_seqs", 4);
    if (j.contains("draft"))
      draft = DraftConfig(j["draft"], raw_decode.size());
    // Sort decode_num_seqs ascending while keeping 1-to-1 draft_buckets paired.
    if (draft.enabled()) {
      std::vector<std::pair<int64_t, int64_t>> pairs;
      pairs.reserve(raw_decode.size());
      for (size_t i = 0; i < raw_decode.size(); ++i)
        pairs.emplace_back(raw_decode[i], draft.draft_buckets[i]);
      std::ranges::sort(
        pairs, [](const auto &a, const auto &b) { return a.first < b.first; });
      decode_seq_buckets.clear();
      draft.draft_buckets.clear();
      for (const auto &[seq, d] : pairs) {
        decode_seq_buckets.push_back(seq);
        draft.draft_buckets.push_back(d);
      }
    } else {
      decode_seq_buckets = std::move(raw_decode);
      std::ranges::sort(decode_seq_buckets);
    }
    if (std::adjacent_find(decode_seq_buckets.begin(), decode_seq_buckets.end())
      != decode_seq_buckets.end())
      throw std::invalid_argument(
        "EngineConfig: decode_num_seqs array must contain unique capacities");

    prefill_token_budgets = parse_raw_buckets("prefill_graph_num_tokens", 2048);
    std::ranges::sort(prefill_token_budgets);
    if (std::adjacent_find(
          prefill_token_budgets.begin(), prefill_token_budgets.end())
      != prefill_token_budgets.end())
      throw std::invalid_argument(
        "EngineConfig: prefill_graph_num_tokens array must contain unique "
        "capacities");
    if (decode_seq_buckets.size() > 1
      && (!kv_cache.paged || !optimization.fuse_attention))
      throw std::invalid_argument(
        "EngineConfig: multi-bucket decode_num_seqs requires kv_cache.paged "
        "and optimization.fuse_attention");
    logits_topk = j.value("logits_topk", 2048);
    if (logits_topk <= 0)
      throw std::invalid_argument(
        "EngineConfig: logits_topk 必须为正；需要全量 logits 时请手动设置为 "
        ">= vocab_size");
    graph_build_threads = j.value("graph_build_threads", int64_t{2});
    if (graph_build_threads <= 0)
      throw std::invalid_argument(
        "engine.graph_build_threads must be positive");
    n_model_layers = j.value("n_model_layers", -1);
    tp             = forch::ProcessGroup(0, j.value("tensor_parallel_size", 1));
  }
};

} // namespace finer::engine
