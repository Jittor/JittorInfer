#pragma once

/// @file runner-qwen35.hpp
/// @brief Qwen35Runner: hybrid stack of full-attention layers
/// (FullAttentionCache) and Gated DeltaNet layers (GDNCache: state + conv
/// pools). One-token decode and up-to-eight-token prefill share per-slot
/// state; prefill capacity = max_num_request * k, k <= 8.
///
/// Recurrent state cannot be reused across requests, so prefix reuse is off
/// even when paging is on; full-attention layers still use paged storage.
/// Device state is zeroed at admission; releasing a slot only resets host
/// bookkeeping, avoiding a second reset graph execution.
///
/// Two hard GE constraints (do not change):
///   1) GDN write-back scatters only run when registered as graph outputs,
///      and must be folded into one output: GE's OutputCopy has a fixed cost
///      per output (36 write-backs ~ 1.2ms/step).
///   2) The reset graph must be built before the main graphs: adding and
///      compiling a graph after the main graph in the same session crashes
///      the TBE compiler subprocess.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <malloc.h>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <variant>
#include <vector>

#include <forch/huggingface/pretrained.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/slice.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "../common/runner.hpp"
#include "config-qwen3.5.hpp"
#include "model-dspark.hpp"
#include "model-qwen3.5-moe.hpp"
#include "model-qwen3.5.hpp"

namespace finer::models::qwen35 {

class Qwen35Runner : public CacheRunner {
public:
  Qwen35Runner(const engine::EngineConfig &cfg,
    const std::filesystem::path           &model_dir,
    const nlohmann::json &model_options = nlohmann::json::object())
      : CacheRunner(cfg) {
    const bool fused_gdn = cfg.optimization.fused_gdn_attention;
    if (cfg.max_num_batched_tokens < cfg.max_num_request)
      throw std::invalid_argument(
        "Qwen3.5 requires max_num_batched_tokens >= max_num_request");
    if (!fused_gdn
      && cfg.optimization.ge_precision_mode
        != forch::GEBackend::GEBuildOptions::PrecisionMode::Origin)
      throw std::invalid_argument(
        "FP32 eager GDR requires ge_precision_mode=origin");

    // gdn_param_dtype (model_options): A_log / gated-norm weights are F32 in
    // 0.8B/27B checkpoints and BF16 in the Qwen3.8 family.
    const Qwen35Config config(
      nlohmann::json::parse(std::ifstream(model_dir / "config.json")),
      model_options);
    // Weight tensors alias the mmapped checkpoint: register it first so it
    // is released after the model.
    auto &loader =
      make_owned<forch::huggingface::Pretrained>(model_dir.string());
    if (config.is_moe)
      model_ = &make_owned<Qwen35MoeForCausalLM>(config, cfg);
    else
      model_ = &make_owned<Qwen35ForCausalLM>(config, cfg);
    std::visit([&](auto *model) { model->load(&loader, ""); }, model_);
    if (cfg.optimization.use_mxfp8 || cfg.optimization.bf16_to_mxfp8) {
      const auto t0 = std::chrono::steady_clock::now();
      std::visit(
        [&](auto *model) {
          if constexpr (std::is_same_v<std::decay_t<decltype(*model)>,
                          Qwen35ForCausalLM>) {
            model->convert_to_mxfp8(backend_, cfg.optimization.bf16_to_mxfp8);
            if (cfg.optimization.mxfp8_lm_head)
              model->lm_head->init_mxfp8_draft(
                backend_, /*use_for_main=*/true);
          }
        },
        model_);
      loader.drop_page_cache();
      malloc_trim(0);
      const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
      spdlog::info(
        "Qwen35Runner: converted weights to device-resident MXFP8 (bf16_to_mxfp8={}) in {:.2f}s",
        cfg.optimization.bf16_to_mxfp8, secs);
    }
    const auto layers = std::visit(
      [](auto *model) {
        return static_cast<int64_t>(
          model->model->language_model->layers->size());
      },
      model_);

    std::optional<DSparkConfig> dspark_cfg;
    if (!cfg.draft_model_path.empty()) {
      const std::filesystem::path draft_dir(cfg.draft_model_path);
      const auto draft_json =
        nlohmann::json::parse(std::ifstream(draft_dir / "config.json"));
      if (!DSparkConfig::is_dspark_json(draft_json))
        throw std::invalid_argument(
          "Qwen35Runner: draft_model_path is not a DSparkDraftModel: "
          + cfg.draft_model_path);
      if (config.is_moe || !fused_gdn || !cfg.optimization.fuse_attention)
        throw std::invalid_argument(
          "Qwen35Runner: DSpark2 requires dense fused-GDN + fuse_attention");
      dspark_cfg.emplace(draft_json);
      num_spec_tokens_ = cfg.num_speculative_tokens > 0
        ? cfg.num_speculative_tokens
        : dspark_cfg->block_size;
      if (num_spec_tokens_ <= 0 || num_spec_tokens_ > 7)
        throw std::invalid_argument(
          "Qwen35Runner: DSpark2 num_speculative_tokens must be in [1, 7] "
          "(verify_m <= 8)");
    } else if (cfg.num_speculative_tokens > 0) {
      if (config.mtp_num_hidden_layers > 0 && !config.is_moe && fused_gdn) {
        num_spec_tokens_ = cfg.num_speculative_tokens;
      } else {
        spdlog::warn("Qwen35Runner: num_speculative_tokens={} requested, but "
                     "MTP requires dense fused-GDN model with "
                     "mtp_num_hidden_layers > 0 (got mtp_layers={}, moe={}, "
                     "fused_gdn={}); disabling MTP",
          cfg.num_speculative_tokens, config.mtp_num_hidden_layers,
          config.is_moe, fused_gdn);
      }
    }
    const int64_t verify_m = num_spec_tokens_ > 0 ? (num_spec_tokens_ + 1) : 1;
    gdn_state_offset_.assign(cfg.max_num_request, 0);
    gdn_state_bank_.assign(cfg.max_num_request, 0);
    gdn_replay_len_.assign(cfg.max_num_request, 0);
    last_prefill_slot_row_.assign(cfg.max_num_request, -1);
    last_verify_slot_row_.assign(cfg.max_num_request, -1);

    create_slot_map(cfg.optimization.fuse_attention,
      cache::AttentionVariant::Full, /*prefix_reuse=*/false,
      /*extra_capacity=*/num_spec_tokens_);
    create_gdn_metadata(config.linear_conv_kernel_dim);
    int64_t full_layers = 0;
    for (int64_t i = 0; i < layers; ++i) {
      const auto label = "L" + std::to_string(i);
      // Cache geometry follows this rank's heads.
      if (config.layer_is_full_attention.at(i)) {
        const auto *attention = std::visit(
          [&](auto *model) {
            return (*model->model->language_model->layers)[i]->self_attn;
          },
          model_);
        const cache::HeadGeometry geometry{
          attention->num_key_value_heads, config.head_dim};
        auto &kv = make_owned<cache::FullAttentionCache>(
          cache::FullAttentionCache::Config{&backend_, storage_rows(), geometry,
            geometry, forch::DType::BF16, label});
        kv.init();
        kv_caches_.push_back(&kv);
        views_.push_back({.kv = &kv});
        ++full_layers;
      } else {
        const auto *linear = std::visit(
          [&](auto *model) {
            return (*model->model->language_model->layers)[i]->linear_attn;
          },
          model_);
        auto &gdn = make_owned<cache::GDNCache>(&backend_,
          cache::GDNGeometry{cfg.max_num_request, linear->num_v_heads,
            config.linear_value_head_dim, config.linear_key_head_dim,
            linear->conv_channels, config.linear_conv_kernel_dim,
            fused_gdn ? (config.linear_conv_kernel_dim - 1)
                      : config.linear_conv_kernel_dim,
            verify_m},
          fused_gdn ? forch::DType::BF16 : forch::DType::FP32, "gdn_" + label);
        gdn.init();
        gdn_caches_.push_back(&gdn);
        views_.push_back({.kv = nullptr, .gdn = &gdn});
      }
    }

    int64_t max_hid_rows = 0;
    if (dspark_cfg.has_value()) {
      auto *dense_model = std::get<Qwen35ForCausalLM *>(model_);
      auto &dspark_loader =
        make_owned<forch::huggingface::Pretrained>(cfg.draft_model_path);
      dspark_model_ = &make_owned<DSparkDraftModel>(*dspark_cfg, cfg,
        dense_model->model->language_model->embed_tokens,
        dense_model->lm_head);
      dspark_model_->load(&dspark_loader, "");
      if (cfg.optimization.use_mxfp8 || cfg.optimization.bf16_to_mxfp8) {
        const auto td0 = std::chrono::steady_clock::now();
        dspark_model_->convert_to_mxfp8(backend_);
        const double dsecs =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - td0)
            .count();
        spdlog::info(
          "Qwen35Runner: converted DSpark2 draft weights to MXFP8 in {:.2f}s",
          dsecs);
      }
      dspark_loader.drop_page_cache();
      malloc_trim(0);

      max_hid_rows = std::max(
        cfg.max_num_batched_tokens, cfg.max_num_request * verify_m);
      cache::SlotMapConfig d_map;
      d_map.slots    = cfg.max_num_request;
      d_map.capacity = cfg.n_context + verify_m + num_spec_tokens_ + 4;
      d_map.block_size = cfg.kv_cache.block_size;
      d_map.paged      = cfg.kv_cache.paged;
      if (d_map.paged) {
        const int64_t min_pages =
          cache::ceil_div(d_map.capacity, d_map.block_size);
        d_map.num_pages =
          std::max(cfg.kv_cache.num_pages, min_pages) + 2 * cfg.max_num_request;
      }
      d_map.padding_tokens = std::max(
        max_hid_rows, cfg.max_num_request * (verify_m + num_spec_tokens_));
      d_map.eviction_policy = cfg.kv_cache.eviction_policy;
      d_map.prefix_caching  = false;
      mtp_slot_map_         = cache::make_slot_map(d_map);

      for (int64_t i = 0; i < dspark_cfg->num_hidden_layers; ++i) {
        const auto *attn = (*dspark_model_->layers)[i]->self_attn;
        const cache::HeadGeometry geometry{
          attn->num_key_value_heads, dspark_cfg->head_dim};
        auto &kv = make_owned<cache::FullAttentionCache>(
          cache::FullAttentionCache::Config{&backend_,
            mtp_slot_map_->storage_rows(), geometry, geometry,
            forch::DType::BF16, "dspark_L" + std::to_string(i)});
        kv.init();
        mtp_kv_caches_.push_back(&kv);
      }
      mtp_hidden_pool_ = &make_owned<cache::Pool>(&backend_, "dspark_ctx_hidden",
        max_hid_rows, dspark_cfg->hidden_size, forch::DType::BF16);
      mtp_hidden_pool_->init();
    } else if (num_spec_tokens_ > 0) {
      auto *dense_model = std::get<Qwen35ForCausalLM *>(model_);
      mtp_model_        = &make_owned<Qwen35MtpModel>(config, cfg,
               dense_model->model->language_model->embed_tokens,
               dense_model->lm_head);
      mtp_model_->load(&loader, "mtp");
      if (cfg.optimization.use_mxfp8 || cfg.optimization.bf16_to_mxfp8) {
        mtp_model_->convert_to_mxfp8(backend_, cfg.optimization.bf16_to_mxfp8);
      }
      loader.drop_page_cache();
      malloc_trim(0);

      max_hid_rows = std::max(
        cfg.max_num_batched_tokens, cfg.max_num_request * verify_m);
      cache::SlotMapConfig mtp_map;
      mtp_map.slots      = cfg.max_num_request;
      mtp_map.capacity   = cfg.n_context + num_spec_tokens_ + 2;
      mtp_map.block_size = cfg.optimization.fuse_attention
        ? cfg.kv_cache.block_size
        : 0;
      mtp_map.paged      = cfg.optimization.fuse_attention && cfg.kv_cache.paged;
      if (mtp_map.paged) {
        const int64_t min_pages =
          cache::ceil_div(mtp_map.capacity, mtp_map.block_size);
        mtp_map.num_pages =
          std::max(cfg.kv_cache.num_pages, min_pages) + cfg.max_num_request;
      }
      mtp_map.padding_tokens  = max_hid_rows;
      mtp_map.eviction_policy = cfg.kv_cache.eviction_policy;
      mtp_map.prefix_caching  = false;
      mtp_slot_map_           = cache::make_slot_map(mtp_map);
      mtp_attention_          = std::make_unique<cache::AttentionMetadata>(
        *mtp_slot_map_, cache::AttentionVariant::Full, "mtp_attn");

      for (int64_t i = 0; i < config.mtp_num_hidden_layers; ++i) {
        const auto *attn = (*mtp_model_->layers)[i]->self_attn;
        const cache::HeadGeometry geometry{
          attn->num_key_value_heads, config.head_dim};
        auto &kv = make_owned<cache::FullAttentionCache>(
          cache::FullAttentionCache::Config{&backend_,
            mtp_slot_map_->storage_rows(), geometry, geometry,
            forch::DType::BF16, "mtp_L" + std::to_string(i)});
        kv.init();
        mtp_kv_caches_.push_back(&kv);
        mtp_views_.push_back({.kv = &kv});
      }
      mtp_hidden_pool_ = &make_owned<cache::Pool>(&backend_, "mtp_hidden",
        max_hid_rows, config.hidden_size, forch::DType::BF16);
      mtp_hidden_pool_->init();
      mtp_draft_hidden_pool_ = &make_owned<cache::Pool>(&backend_,
        "mtp_draft_hidden", 2 * cfg.max_num_request, config.hidden_size,
        forch::DType::BF16);
      mtp_draft_hidden_pool_->init();
    }

    spdlog::info("Qwen35Runner: {} layers ({} full-attention / {} GDN), "
                 "gdn_param_dtype={}, {}, spec_mode={}, spec_tokens={}",
      layers, full_layers, layers - full_layers,
      config.gdn_param_dtype == forch::DType::FP32 ? "fp32" : "bf16",
      fused_gdn ? "native fused GDR with BF16 state"
                : "FP32 eager GDR, single-token graphs, origin precision",
      dspark_model_ ? "dspark2" : (num_spec_tokens_ > 0 ? "mtp" : "none"),
      num_spec_tokens_);

    if (!gdn_caches_.empty() && gdn_caches_[0]->reset_slot_direct(0)) {
      backend_.sync_zero_device();
      use_direct_reset_ = true;
      spdlog::info(
        "Qwen35Runner: using async direct device memset for slot reset ({} GDN layers)",
        gdn_caches_.size());
    } else {
      build_reset_graph(); // Must precede the main graphs; see file header.
    }

    std::optional<forch::Tensor> pending_hidden_wb;
    const auto                   forward = [&, fused_gdn](const ForwardInputs &in) {
      pending_hidden_wb.reset();
      if (dspark_model_) {
        auto *dense_model = std::get<Qwen35ForCausalLM *>(model_);
        auto [topk, taps] = dense_model->forward_with_taps(
          in, views_, fused_gdn, dspark_model_->config.target_layer_ids);
        auto          ctx_hidden = dspark_model_->project_target_hidden(taps);
        const int64_t rows       = ctx_hidden.shape()[0];
        pending_hidden_wb        = slice_tracker(
          mtp_hidden_pool_->overwrite_prefix(ctx_hidden, rows), "dspark_ctx_wb");
        return topk;
      }
      if (num_spec_tokens_ > 0) {
        auto [topk, full_hidden] = std::visit(
          [&](auto *model) {
            return model->forward_with_hidden(in, views_, fused_gdn);
          },
          model_);
        const int64_t rows = full_hidden.shape()[0];
        pending_hidden_wb  = slice_tracker(
          mtp_hidden_pool_->overwrite_prefix(full_hidden, rows), "mtp_hid_wb");
        return topk;
      }
      return std::visit(
        [&](auto *model) { return model->forward(in, views_, fused_gdn); },
        model_);
    };
    const auto write_back = [&](forch::TensorList &outputs) {
      forch::TensorList parts;
      for (const auto *gdn : gdn_caches_)
        gdn->append_write_back(parts);
      if (pending_hidden_wb) {
        parts.push_back(*pending_hidden_wb);
        pending_hidden_wb.reset();
      }
      if (!parts.empty())
        outputs.push_back(fold_trackers(parts, "qwen35_wb"));
    };

    if (num_spec_tokens_ > 0) {
      // MTP mode: host-RAM-aware Verify + Prefill buckets + lightweight 1L MTP
      // draft/extend graphs.
      const auto pf_attn = cfg.optimization.fuse_attention
        ? cache::AttentionType::TND
        : cache::AttentionType::Eager;

      uint64_t host_ram_gib = 64;
      {
        const long pages     = sysconf(_SC_PHYS_PAGES);
        const long page_size = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page_size > 0) {
          host_ram_gib =
            (static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size))
            >> 30;
        }
      }

      std::set<int64_t> d_buckets;
      if (cfg.max_num_request >= 64) {
        if (host_ram_gib > 40) {
          for (int64_t d : {int64_t{1}, int64_t{8}, int64_t{16}, int64_t{32}})
            if (d < cfg.max_num_request)
              d_buckets.insert(d);
        } else {
          // Stay within 32 GiB host RAM (same 4 verify graphs as bs=32) while
          // unlocking bs=64 to saturate Ascend 950PR's FP8 compute ridge point.
          for (int64_t d : {int64_t{1}, int64_t{16}, int64_t{32}})
            if (d < cfg.max_num_request)
              d_buckets.insert(d);
        }
      } else {
        for (int64_t d : {int64_t{1}, int64_t{8}, int64_t{16}}) {
          if (d < cfg.max_num_request)
            d_buckets.insert(d);
        }
      }
      d_buckets.insert(cfg.max_num_request);

      bool dropped_after_first = false;
      for (int64_t d : d_buckets) {
        const int64_t vm =
          dspark_model_ ? dspark_verify_m_for_d(d, num_spec_tokens_) : verify_m;
        build_verify_graph(d, vm, pf_attn, forward, write_back);
        if (!dropped_after_first) {
          loader.drop_page_cache();
          malloc_trim(0);
          dropped_after_first = true;
        }
      }

      std::set<int64_t> pf_buckets;
      if (int64_t{128} < cfg.max_num_batched_tokens)
        pf_buckets.insert(128);
      if (int64_t{1024} < cfg.max_num_batched_tokens
        && (d_buckets.size() <= 3 || cfg.max_num_batched_tokens <= 2048
          || host_ram_gib > 40))
        pf_buckets.insert(1024);
      if (int64_t{2048} < cfg.max_num_batched_tokens)
        pf_buckets.insert(2048);
      pf_buckets.insert(cfg.max_num_batched_tokens);
      for (int64_t tq : pf_buckets) {
        build_graph({"qwen35_prefill_" + std::to_string(tq), tq, 0, pf_attn,
                      cache::PackType::Compact, /*select_output_rows=*/true},
          forward, write_back);
      }

      if (dspark_model_) {
        for (int64_t tq : pf_buckets)
          build_dspark_prefill_inject_graph(tq);
        for (int64_t d : d_buckets) {
          const int64_t vm = dspark_verify_m_for_d(d, num_spec_tokens_);
          build_dspark_commit_draft_graph(d, vm);
        }
      } else {
        // 1-layer MTP draft graphs (Compact PagedBSND)
        const auto mtp_draft_attn = cfg.optimization.fuse_attention
          ? (mtp_slot_map_->paged() ? cache::AttentionType::PagedBSND
                                    : cache::AttentionType::BSND)
          : cache::AttentionType::Eager;
        for (int64_t d : d_buckets)
          build_mtp_draft_graph(d, mtp_draft_attn);

        // 1-layer MTP extend graphs (varlen TND)
        std::set<int64_t> ext_buckets;
        for (int64_t d : d_buckets)
          ext_buckets.insert(d * verify_m);
        for (int64_t b : pf_buckets) {
          if (b < max_hid_rows)
            ext_buckets.insert(b);
        }
        ext_buckets.insert(max_hid_rows);
        for (int64_t tq : ext_buckets)
          build_mtp_extend_graph(tq, pf_attn);
      }
    } else {
      // Non-MTP mode: exact original multi-bucket Compact Decode + Prefill.
      if (fused_gdn) {
        build_graph({"qwen35_decode", cfg.max_num_request, 1,
                      decode_attention(), cache::PackType::Compact,
                      /*select_output_rows=*/false},
          forward, write_back);
        loader.drop_page_cache();
        malloc_trim(0);
        for (int64_t d : {int64_t{1}, int64_t{8}}) {
          if (d < cfg.max_num_request) {
            build_graph({"qwen35_decode_" + std::to_string(d), d, 1,
                          decode_attention(), cache::PackType::Compact,
                          /*select_output_rows=*/false},
              forward, write_back);
          }
        }
      } else {
        build_graph({"qwen35_decode", cfg.max_num_request, 1,
                      decode_attention(), cache::PackType::SlotOrdered,
                      /*select_output_rows=*/false},
          forward, write_back);
      }
      if (fused_gdn && cfg.max_num_batched_tokens > cfg.max_num_request) {
        std::vector<int64_t> buckets;
        for (int64_t b : {int64_t{128}, int64_t{1024}, int64_t{2048}}) {
          if (b > cfg.max_num_request && b < cfg.max_num_batched_tokens)
            buckets.push_back(b);
        }
        buckets.push_back(cfg.max_num_batched_tokens);
        const auto pf_attn = cfg.optimization.fuse_attention
          ? cache::AttentionType::TND
          : cache::AttentionType::Eager;
        for (int64_t tq : buckets) {
          build_graph({"qwen35_prefill_" + std::to_string(tq), tq, 0, pf_attn,
                        cache::PackType::Compact, /*select_output_rows=*/true},
            forward, write_back);
        }
      }
    }
    loader.drop_page_cache();
    malloc_trim(0);
    {
      std::ifstream st("/proc/self/status");
      std::string   line, summary;
      while (std::getline(st, line)) {
        if (line.rfind("VmRSS:", 0) == 0 || line.rfind("RssAnon:", 0) == 0
          || line.rfind("RssFile:", 0) == 0 || line.rfind("VmSwap:", 0) == 0) {
          if (!summary.empty())
            summary += " | ";
          summary += line;
        }
      }
      if (!summary.empty())
        spdlog::info("Qwen35Runner host memory after compile: {}", summary);
    }
  }

  ~Qwen35Runner() override {
    verify_graphs_.clear();
    mtp_extend_graphs_.clear();
    mtp_draft_graphs_.clear();
    dspark_prefill_inject_graphs_.clear();
    dspark_commit_draft_graphs_.clear();
    reset_graph_.reset();
  }

  int64_t num_speculative_tokens() const override {
    return num_spec_tokens_;
  }

  int64_t verify_spec_tokens(
    int64_t num_decode, int64_t min_avail_drafts = INT64_MAX) const override {
    if (num_spec_tokens_ <= 0)
      return 0;
    for (const auto &g : verify_graphs_) {
      if (g.d_slots >= num_decode && (g.verify_m - 1) <= min_avail_drafts)
        return g.verify_m - 1;
    }
    return verify_graphs_.empty() ? num_spec_tokens_
                                  : (verify_graphs_.back().verify_m - 1);
  }

  void reset_slot(int64_t slot) override {
    CacheRunner::reset_slot(slot);
    if (slot >= 0 && slot < static_cast<int64_t>(gdn_state_offset_.size())) {
      gdn_state_offset_[slot] = 0;
      gdn_state_bank_[slot]   = 0;
      gdn_replay_len_[slot]   = 0;
    }
    if (mtp_slot_map_)
      mtp_slot_map_->reset_slot(slot);
  }

  bool can_run_verify(
    const std::vector<engine::SlotStep> &verify_steps) const override {
    if (num_spec_tokens_ <= 0 || !slot_map())
      return false;
    std::vector<int64_t> counts(cfg_.max_num_request, 0);
    for (int64_t sid = 0; sid < cfg_.max_num_request; ++sid)
      counts[sid] = static_cast<int64_t>(verify_steps[sid].tokens.size());
    return slot_map()->can_fit(counts);
  }

  engine::VerifyStepOutput step_verify(
    const std::vector<engine::SlotStep> &verify_steps) override {
    if (num_spec_tokens_ <= 0)
      throw std::logic_error("Qwen35Runner: MTP not enabled");
    const int64_t B = cfg_.max_num_request;

    std::vector<int64_t> counts(B, 0);
    int64_t              num_active = 0;
    int64_t              m_in       = 0;
    for (int64_t sid = 0; sid < B; ++sid) {
      counts[sid] = static_cast<int64_t>(verify_steps[sid].tokens.size());
      if (counts[sid] > 0) {
        if (m_in == 0)
          m_in = counts[sid];
        else if (counts[sid] != m_in)
          throw std::runtime_error(
            "Qwen35Runner::step_verify: mixed token counts in verify batch");
        ++num_active;
      }
    }
    engine::VerifyStepOutput out;
    out.vals.resize(B);
    out.indices.resize(B);
    out.top_k = cfg_.logits_topk;
    if (num_active == 0) {
      out.tokens_per_slot = num_spec_tokens_ + 1;
      return out;
    }

    const VerifyGraph *vg = nullptr;
    for (const auto &g : verify_graphs_) {
      if (g.d_slots >= num_active && g.verify_m == m_in) {
        vg = &g;
        break;
      }
    }
    if (!vg)
      throw std::runtime_error("Qwen35Runner: no verify graph fits batch (D="
        + std::to_string(num_active) + ", M=" + std::to_string(m_in) + ")");

    const int64_t M     = vg->verify_m;
    last_verify_m_      = M;
    out.tokens_per_slot = M;

    const int64_t        D = vg->d_slots;
    const int64_t        T = D * M;
    std::vector<int64_t> ids(T, 0);
    std::vector<int64_t> positions(T, 0);
    std::fill(last_verify_slot_row_.begin(), last_verify_slot_row_.end(), -1);
    int64_t active_idx = 0;
    for (int64_t sid = 0; sid < B; ++sid) {
      if (counts[sid] == 0)
        continue;
      const int64_t base         = active_idx * M;
      last_verify_slot_row_[sid] = base;
      for (int64_t j = 0; j < M; ++j) {
        ids[base + j]       = verify_steps[sid].tokens[j];
        positions[base + j] = verify_steps[sid].start_position + j;
      }
      ++active_idx;
    }

    slot_map()->reserve(counts);
    forch::TensorList inputs;
    inputs.push_back(
      forch::op::load_from_vector(std::move(ids), {T}).set_name("input_ids"));
    inputs.push_back(forch::op::load_from_vector(std::move(positions), {T})
                       .set_name("position_ids"));
    attention()->feed(counts, T, cache::PackType::Compact, vg->attention_type,
      inputs, /*compact_decode=*/false);
    gdn()->feed_verify(counts, gdn_state_offset_, gdn_state_bank_,
      gdn_replay_len_, D, M, inputs);
    feed_caches(inputs);
    for (const auto *gdn_c : gdn_caches_)
      gdn_c->feed_replay(inputs);

    auto        outputs = vg->executable->run(inputs);
    const auto &v       = outputs.get("vals");
    const auto &ix      = outputs.get("indices");
    const auto *vr      = dynamic_cast<const forch::op::Runtime *>(v.get_op());
    const auto *ir      = dynamic_cast<const forch::op::Runtime *>(ix.get_op());
    const int64_t k     = cfg_.logits_topk;
    if (!vr || !ir || v.dtype() != forch::DType::FP32
      || ix.dtype() != forch::DType::INT64 || v.shape().size() != 2
      || ix.shape() != v.shape() || v.shape()[0] != T || v.shape()[1] != k)
      throw std::runtime_error("Qwen35Runner: invalid verify top-k outputs");
    const auto *vals_ptr = reinterpret_cast<const float *>(vr->get_data());
    const auto *ids_ptr  = reinterpret_cast<const int64_t *>(ir->get_data());
    for (int64_t sid = 0; sid < B; ++sid) {
      const int64_t base = last_verify_slot_row_[sid];
      if (base < 0)
        continue;
      const int64_t begin = base * k;
      const int64_t end   = (base + M) * k;
      for (int64_t p = begin; p < end; ++p)
        if (!std::isfinite(vals_ptr[p]))
          throw std::runtime_error(
            "Qwen35Runner: nonfinite verify logit (sid=" + std::to_string(sid)
            + " p=" + std::to_string(p - begin) + ")");
      out.vals[sid].assign(vals_ptr + begin, vals_ptr + end);
      out.indices[sid].assign(ids_ptr + begin, ids_ptr + end);
    }

    cache::SlotTokens st(B);
    for (int64_t sid = 0; sid < B; ++sid)
      st[sid] = verify_steps[sid].tokens;
    slot_map()->commit(st);
    return out;
  }

  std::vector<std::vector<int64_t>> mtp_draft_after_prefill(
    const std::vector<engine::SlotStep> &prefill_steps,
    const std::vector<int64_t>          &next_tokens,
    const std::vector<bool>             &active_mask,
    const std::vector<bool>             &prefill_done) override {
    const int64_t                     B = cfg_.max_num_request;
    std::vector<std::vector<int64_t>> drafts(B);
    if (num_spec_tokens_ <= 0)
      return drafts;

    if (dspark_model_) {
      std::vector<int64_t>              counts(B, 0);
      std::vector<int64_t>              positions, hidden_indices;
      std::vector<std::vector<int64_t>> slot_tok_buf(B);
      std::vector<int64_t>              draft_sids;
      std::vector<int64_t>              anchor_for_sid(B, 0);
      for (int64_t sid = 0; sid < B; ++sid) {
        if (!active_mask[sid] || prefill_steps[sid].tokens.empty())
          continue;
        const int64_t n =
          static_cast<int64_t>(prefill_steps[sid].tokens.size());
        const int64_t h_base = last_prefill_slot_row_[sid];
        if (h_base < 0)
          throw std::logic_error("Qwen35Runner: missing prefill hidden base");
        counts[sid] = n;
        slot_tok_buf[sid].assign(
          prefill_steps[sid].tokens.begin(), prefill_steps[sid].tokens.end());
        for (int64_t j = 0; j < n; ++j) {
          positions.push_back(prefill_steps[sid].start_position + j);
          hidden_indices.push_back(h_base + j);
        }
        if (prefill_done[sid]) {
          draft_sids.push_back(sid);
          anchor_for_sid[sid] = next_tokens[sid];
        }
      }
      if (!positions.empty()) {
        run_dspark_prefill_inject(
          counts, std::move(positions), std::move(hidden_indices), slot_tok_buf);
      }
      if (!draft_sids.empty()) {
        std::vector<int64_t> zero_ctx(B, 0);
        drafts = run_dspark_commit_and_draft(
          draft_sids, zero_ctx, last_prefill_slot_row_, anchor_for_sid);
      }
      return drafts;
    }

    std::vector<int64_t>              counts(B, 0);
    std::vector<int64_t>              ids, positions, hidden_indices;
    std::vector<int64_t>              output_rows(B, 0);
    std::vector<int64_t>              out_slot_ids(B, 0);
    std::vector<std::vector<int64_t>> slot_tok_buf(B);
    std::vector<int64_t>              draft_sids;
    int64_t                           offset = 0;
    for (int64_t sid = 0; sid < B; ++sid) {
      out_slot_ids[sid] = B + sid; // unique dummy row
      if (!active_mask[sid] || prefill_steps[sid].tokens.empty())
        continue;
      const int64_t n      = static_cast<int64_t>(prefill_steps[sid].tokens.size());
      const int64_t h_base = last_prefill_slot_row_[sid];
      if (h_base < 0)
        throw std::logic_error("Qwen35Runner: missing prefill hidden base");
      counts[sid] = n;
      slot_tok_buf[sid].reserve(static_cast<size_t>(n));
      for (int64_t j = 0; j < n; ++j) {
        const int64_t tok =
          (j + 1 < n) ? prefill_steps[sid].tokens[j + 1] : next_tokens[sid];
        ids.push_back(tok);
        slot_tok_buf[sid].push_back(tok);
        positions.push_back(prefill_steps[sid].start_position + j);
        hidden_indices.push_back(h_base + j);
      }
      output_rows[sid]  = offset + n - 1;
      out_slot_ids[sid] = sid;
      offset += n;
      if (prefill_done[sid])
        draft_sids.push_back(sid);
    }
    if (offset == 0)
      return drafts;

    auto d1 = run_mtp_extend(counts, std::move(ids), std::move(positions),
      std::move(hidden_indices), std::move(output_rows),
      std::move(out_slot_ids), slot_tok_buf);
    if (!draft_sids.empty())
      drafts = run_mtp_draft_loop(draft_sids, d1);
    return drafts;
  }

  std::vector<std::vector<int64_t>> mtp_commit_and_draft(
    const std::vector<int64_t>              &start_positions,
    const std::vector<std::vector<int64_t>> &accepted_tokens) override {
    const int64_t                     B = cfg_.max_num_request;
    std::vector<std::vector<int64_t>> drafts(B);
    if (num_spec_tokens_ <= 0)
      return drafts;

    if (dspark_model_) {
      std::vector<int64_t> ctx_counts(B, 0);
      std::vector<int64_t> anchor_for_sid(B, 0);
      std::vector<int64_t> draft_sids;
      for (int64_t sid = 0; sid < B; ++sid) {
        if (accepted_tokens[sid].empty())
          continue;
        const int64_t a = static_cast<int64_t>(accepted_tokens[sid].size());
        slot_map()->rewind(sid, start_positions[sid] + a);
        gdn_state_offset_[sid] = a - 1;
        if (a == last_verify_m_) {
          gdn_state_bank_[sid] ^= 1;
          gdn_replay_len_[sid] = 0;
        } else {
          gdn_replay_len_[sid] = a;
        }
        if (last_verify_slot_row_[sid] < 0)
          throw std::logic_error("Qwen35Runner: missing verify hidden base");
        if (mtp_slot_map_->positions()[sid] != start_positions[sid])
          throw std::logic_error("Qwen35Runner: DSpark draft KV cursor mismatch");
        ctx_counts[sid]     = a;
        anchor_for_sid[sid] = accepted_tokens[sid].back();
        draft_sids.push_back(sid);
      }
      if (!draft_sids.empty()) {
        drafts = run_dspark_commit_and_draft(
          draft_sids, ctx_counts, last_verify_slot_row_, anchor_for_sid);
      }
      return drafts;
    }

    std::vector<int64_t> counts(B, 0);
    std::vector<int64_t> ids, positions, hidden_indices;
    std::vector<int64_t> output_rows(B, 0);
    std::vector<int64_t> out_slot_ids(B, 0);
    std::vector<int64_t> draft_sids;
    int64_t              offset = 0;
    for (int64_t sid = 0; sid < B; ++sid) {
      out_slot_ids[sid] = B + sid;
      if (accepted_tokens[sid].empty())
        continue;
      const int64_t a = static_cast<int64_t>(accepted_tokens[sid].size());
      // 1) Rewind main KV cursor to start_pos + a, select conv snapshot a - 1,
      //    and update lazy-commit 2-bank GDN state (swap bank if all M accepted,
      //    else keep bank and schedule a replay steps on the next verify).
      slot_map()->rewind(sid, start_positions[sid] + a);
      gdn_state_offset_[sid] = a - 1;
      if (a == num_spec_tokens_ + 1) {
        gdn_state_bank_[sid] ^= 1;
        gdn_replay_len_[sid] = 0;
      } else {
        gdn_replay_len_[sid] = a;
      }

      const int64_t h_base = last_verify_slot_row_[sid];
      if (h_base < 0)
        throw std::logic_error("Qwen35Runner: missing verify hidden base");
      counts[sid] = a;
      for (int64_t j = 0; j < a; ++j) {
        ids.push_back(accepted_tokens[sid][j]);
        positions.push_back(start_positions[sid] + j);
        hidden_indices.push_back(h_base + j);
      }
      output_rows[sid]  = offset + a - 1;
      out_slot_ids[sid] = sid;
      offset += a;
      draft_sids.push_back(sid);
    }
    if (offset == 0)
      return drafts;

    auto d1 = run_mtp_extend(counts, std::move(ids), std::move(positions),
      std::move(hidden_indices), std::move(output_rows),
      std::move(out_slot_ids), accepted_tokens);
    drafts = run_mtp_draft_loop(draft_sids, d1);
    return drafts;
  }

private:
  struct VerifyGraph {
    int64_t                                    d_slots        = 0;
    int64_t                                    verify_m       = 0;
    cache::AttentionType                       attention_type = cache::AttentionType::TND;
    std::unique_ptr<forch::GEBackend::GEGraph> executable;
  };
  struct MtpExtendGraph {
    int64_t                                    tokens         = 0;
    cache::AttentionType                       attention_type = cache::AttentionType::TND;
    std::unique_ptr<forch::GEBackend::GEGraph> executable;
  };
  struct MtpDraftGraph {
    int64_t                                    d_slots        = 0;
    cache::AttentionType                       attention_type = cache::AttentionType::PagedBSND;
    std::unique_ptr<forch::GEBackend::GEGraph> executable;
  };
  struct DSparkPrefillInjectGraph {
    int64_t                                    tokens = 0;
    std::unique_ptr<forch::GEBackend::GEGraph> executable;
  };
  struct DSparkCommitDraftGraph {
    int64_t                                    d_slots  = 0;
    int64_t                                    verify_m = 0;
    int64_t                                    k_draft  = 0;
    std::unique_ptr<forch::GEBackend::GEGraph> executable;
  };

  static int64_t dspark_verify_m_for_d(int64_t d, int64_t max_spec) {
    // At D <= 16 (T <= 128), target Verify is still below Ascend 950PR's FP8
    // compute ridge point, so keep full M = max_spec + 1 (e.g. 8) for maximum
    // acceptance length. At D >= 32, drop to M = 4 so target Verify halves
    // compute and GdnVerifyFused950 uses its 1-pass fast path.
    if (d >= 32)
      return std::min<int64_t>(max_spec, 3) + 1;
    return max_spec + 1;
  }

  static forch::Tensor slice_tracker(
    const forch::Tensor &pool, const std::string &name) {
    return (pool
      | forch::op::slice(
        {forch::op::Slice::Interval{0, 1}, forch::op::Slice::Interval{0, 1}}))
      .set_name(name);
  }

  void build_verify_graph(int64_t d, int64_t m, cache::AttentionType attn_type,
    const Forward                                  &forward,
    const std::function<void(forch::TensorList &)> &write_back) {
    const int64_t     tq   = d * m;
    const std::string name = "qwen35_verify_" + std::to_string(d);
    ForwardInputs     in{
          forch::op::create_input({tq}, forch::DType::INT64).set_name("input_ids"),
          forch::op::create_input({tq}, forch::DType::INT64)
            .set_name("position_ids"),
          attn_type, &attention()->inputs(tq, /*compact_decode=*/false),
          &gdn()->verify_inputs(d, m), std::nullopt};
    auto topk    = forward(in);
    auto vals    = (topk.values | forch::op::cast(forch::DType::FP32)).set_name("vals");
    auto indices = topk.indices.set_name("indices");
    forch::TensorList outputs{vals, indices};
    write_back(outputs);
    auto exec = std::make_unique<forch::GEBackend::GEGraph>(
      backend_.build(forch::Graph(outputs).set_name(name),
        {.precision_mode = cfg_.optimization.ge_precision_mode,
          .enable_host_input_indexes =
            host_input_indexes_ && !cfg_.optimization.fuse_attention}));
    exec->compile();
    exec->load();
    verify_graphs_.push_back({d, m, attn_type, std::move(exec)});
    spdlog::info("{}: graph compiled (D={}, M={}, tq={}, attention={})", name,
      d, m, tq, static_cast<int>(attn_type));
  }

  void build_mtp_extend_graph(int64_t tq, cache::AttentionType attn_type) {
    const int64_t     out_b = std::min(cfg_.max_num_request, tq);
    const std::string name  = "mtp_extend_" + std::to_string(tq);
    auto              input_ids =
      forch::op::create_input({tq}, forch::DType::INT64).set_name("input_ids");
    auto position_ids = forch::op::create_input({tq}, forch::DType::INT64)
                          .set_name("position_ids");
    auto hidden_indices = forch::op::create_input({tq}, forch::DType::INT64)
                            .set_name("hidden_indices");
    auto output_rows = forch::op::create_input({out_b}, forch::DType::INT64)
                         .set_name("output_rows");
    auto out_slot_ids = forch::op::create_input({out_b}, forch::DType::INT64)
                          .set_name("out_slot_ids");
    auto prev_hidden =
      forch::op::index_select(0)(mtp_hidden_pool_->input(), hidden_indices);
    ForwardInputs in{input_ids, position_ids, attn_type,
      &mtp_attention_->inputs(tq, /*compact_decode=*/false), nullptr,
      std::nullopt};
    auto [topk1, sel_hidden] = mtp_model_->forward(
      input_ids, prev_hidden, position_ids, mtp_views_, in, output_rows);
    auto indices = topk1.indices.set_name("indices");
    auto wb      = slice_tracker(
      mtp_draft_hidden_pool_->scatter(out_slot_ids, sel_hidden), "mtp_ext_wb");
    auto exec = std::make_unique<forch::GEBackend::GEGraph>(
      backend_.build(forch::Graph({indices, wb}).set_name(name),
        {.precision_mode = cfg_.optimization.ge_precision_mode,
          .enable_host_input_indexes =
            host_input_indexes_ && !cfg_.optimization.fuse_attention}));
    exec->compile();
    exec->load();
    mtp_extend_graphs_.push_back({tq, attn_type, std::move(exec)});
    spdlog::info("{}: graph compiled (tq={}, out_b={}, attention={})", name,
      tq, out_b, static_cast<int>(attn_type));
  }

  void build_mtp_draft_graph(int64_t d, cache::AttentionType attn_type) {
    const std::string name = "mtp_draft_" + std::to_string(d);
    auto              input_ids =
      forch::op::create_input({d}, forch::DType::INT64).set_name("input_ids");
    auto position_ids = forch::op::create_input({d}, forch::DType::INT64)
                          .set_name("position_ids");
    auto draft_slot_ids = forch::op::create_input({d}, forch::DType::INT64)
                            .set_name("draft_slot_ids");
    auto prev_hidden = forch::op::index_select(0)(
      mtp_draft_hidden_pool_->input(), draft_slot_ids);
    ForwardInputs in{input_ids, position_ids, attn_type,
      &mtp_attention_->inputs(d, /*compact_decode=*/true), nullptr,
      std::nullopt};
    auto [topk1, out_hidden] = mtp_model_->forward(
      input_ids, prev_hidden, position_ids, mtp_views_, in, std::nullopt);
    auto indices = topk1.indices.set_name("indices");
    auto wb      = slice_tracker(
      mtp_draft_hidden_pool_->scatter(draft_slot_ids, out_hidden),
      "mtp_draft_wb");
    auto exec = std::make_unique<forch::GEBackend::GEGraph>(
      backend_.build(forch::Graph({indices, wb}).set_name(name),
        {.precision_mode = cfg_.optimization.ge_precision_mode,
          .enable_host_input_indexes =
            host_input_indexes_ && !cfg_.optimization.fuse_attention}));
    exec->compile();
    exec->load();
    mtp_draft_graphs_.push_back({d, attn_type, std::move(exec)});
    spdlog::info("{}: graph compiled (D={}, attention={})", name, d,
      static_cast<int>(attn_type));
  }

  std::vector<int64_t> run_mtp_extend(const std::vector<int64_t> &counts,
    std::vector<int64_t> ids, std::vector<int64_t> positions,
    std::vector<int64_t> hidden_indices, std::vector<int64_t> output_rows,
    std::vector<int64_t> /*out_slot_ids*/,
    const std::vector<std::vector<int64_t>> &slot_tokens) {
    const int64_t B     = cfg_.max_num_request;
    const int64_t total = static_cast<int64_t>(ids.size());
    const MtpExtendGraph *eg = nullptr;
    for (const auto &g : mtp_extend_graphs_) {
      if (g.tokens >= total) {
        eg = &g;
        break;
      }
    }
    if (!eg)
      throw std::runtime_error("Qwen35Runner: no mtp_extend graph fits total="
        + std::to_string(total));
    const int64_t T     = eg->tokens;
    const int64_t out_b = std::min(B, T);
    ids.resize(static_cast<size_t>(T), 0);
    positions.resize(static_cast<size_t>(T), 0);
    hidden_indices.resize(static_cast<size_t>(T), 0);

    // Pack only active slots into [0..num_active-1] for out_b rows.
    std::vector<int64_t> packed_out_rows(static_cast<size_t>(out_b), 0);
    std::vector<int64_t> packed_slot_ids(static_cast<size_t>(out_b), 0);
    std::vector<int64_t> active_sids;
    int64_t              idx = 0;
    for (int64_t sid = 0; sid < B; ++sid) {
      if (counts[sid] == 0)
        continue;
      packed_out_rows[idx] = output_rows[sid];
      packed_slot_ids[idx] = sid;
      active_sids.push_back(sid);
      ++idx;
    }
    for (; idx < out_b; ++idx)
      packed_slot_ids[idx] = B + idx; // unique dummy row

    mtp_slot_map_->reserve(counts);
    forch::TensorList inputs;
    inputs.push_back(
      forch::op::load_from_vector(std::move(ids), {T}).set_name("input_ids"));
    inputs.push_back(forch::op::load_from_vector(std::move(positions), {T})
                       .set_name("position_ids"));
    inputs.push_back(forch::op::load_from_vector(std::move(hidden_indices), {T})
                       .set_name("hidden_indices"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(packed_out_rows), {out_b})
        .set_name("output_rows"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(packed_slot_ids), {out_b})
        .set_name("out_slot_ids"));
    mtp_attention_->feed(counts, T, cache::PackType::Compact,
      eg->attention_type, inputs, /*compact_decode=*/false);
    inputs.push_back(mtp_hidden_pool_->tensor());
    inputs.push_back(mtp_draft_hidden_pool_->tensor());
    for (const auto *kv : mtp_kv_caches_)
      kv->feed(inputs);

    auto        outputs = eg->executable->run(inputs);
    const auto &ix      = outputs.get("indices");
    const auto *ir      = dynamic_cast<const forch::op::Runtime *>(ix.get_op());
    if (!ir || ix.dtype() != forch::DType::INT64 || ix.shape().size() != 2
      || ix.shape()[0] != out_b || ix.shape()[1] != 1)
      throw std::runtime_error("Qwen35Runner: invalid mtp_extend outputs");
    const auto          *ids_ptr = reinterpret_cast<const int64_t *>(ir->get_data());
    std::vector<int64_t> d1(B, 0);
    for (size_t i = 0; i < active_sids.size(); ++i)
      d1[active_sids[i]] = ids_ptr[i];

    cache::SlotTokens st(B);
    for (int64_t sid = 0; sid < B; ++sid)
      st[sid] = slot_tokens[sid];
    mtp_slot_map_->commit(st);
    return d1;
  }

  std::vector<std::vector<int64_t>> run_mtp_draft_loop(
    const std::vector<int64_t> &active_sids,
    const std::vector<int64_t> &d1_tokens) {
    const int64_t                     B = cfg_.max_num_request;
    std::vector<std::vector<int64_t>> drafts(B);
    for (int64_t sid : active_sids)
      drafts[sid].push_back(d1_tokens[sid]);
    if (active_sids.empty() || num_spec_tokens_ <= 1)
      return drafts;

    const int64_t        num_active = static_cast<int64_t>(active_sids.size());
    const MtpDraftGraph *dg         = nullptr;
    for (const auto &g : mtp_draft_graphs_) {
      if (g.d_slots >= num_active) {
        dg = &g;
        break;
      }
    }
    if (!dg)
      throw std::runtime_error("Qwen35Runner: no mtp_draft graph fits batch");
    const int64_t D = dg->d_slots;

    std::vector<int64_t> saved_pos(num_active);
    std::vector<int64_t> cur_tok(num_active);
    for (int64_t i = 0; i < num_active; ++i) {
      saved_pos[i] = mtp_slot_map_->positions()[active_sids[i]];
      cur_tok[i]   = d1_tokens[active_sids[i]];
    }

    for (int64_t step_k = 1; step_k < num_spec_tokens_; ++step_k) {
      std::vector<int64_t> counts(B, 0);
      std::vector<int64_t> ids(D, 0);
      std::vector<int64_t> positions(D, 0);
      std::vector<int64_t> draft_slot_ids(D, 0);
      for (int64_t i = 0; i < num_active; ++i) {
        const int64_t sid = active_sids[i];
        counts[sid]       = 1;
        ids[i]            = cur_tok[i];
        positions[i]      = mtp_slot_map_->positions()[sid];
        draft_slot_ids[i] = sid;
      }
      for (int64_t i = num_active; i < D; ++i)
        draft_slot_ids[i] = B + i;

      mtp_slot_map_->reserve(counts);
      forch::TensorList inputs;
      inputs.push_back(
        forch::op::load_from_vector(std::move(ids), {D}).set_name("input_ids"));
      inputs.push_back(forch::op::load_from_vector(std::move(positions), {D})
                         .set_name("position_ids"));
      inputs.push_back(
        forch::op::load_from_vector(std::move(draft_slot_ids), {D})
          .set_name("draft_slot_ids"));
      mtp_attention_->feed(counts, D, cache::PackType::Compact,
        dg->attention_type, inputs, /*compact_decode=*/true);
      inputs.push_back(mtp_draft_hidden_pool_->tensor());
      for (const auto *kv : mtp_kv_caches_)
        kv->feed(inputs);

      auto        outputs = dg->executable->run(inputs);
      const auto &ix      = outputs.get("indices");
      const auto *ir      = dynamic_cast<const forch::op::Runtime *>(ix.get_op());
      if (!ir || ix.dtype() != forch::DType::INT64 || ix.shape().size() != 2
        || ix.shape()[0] != D || ix.shape()[1] != 1)
        throw std::runtime_error("Qwen35Runner: invalid mtp_draft outputs");
      const auto *ids_ptr = reinterpret_cast<const int64_t *>(ir->get_data());

      // Commit the drafted token into MTP KV so the next draft step sees it.
      std::vector<std::vector<int64_t>> step_toks(B);
      cache::SlotTokens                 st(B);
      for (int64_t i = 0; i < num_active; ++i) {
        step_toks[active_sids[i]] = {cur_tok[i]};
        st[active_sids[i]]        = step_toks[active_sids[i]];
        cur_tok[i]                = ids_ptr[i];
        drafts[active_sids[i]].push_back(cur_tok[i]);
      }
      mtp_slot_map_->commit(st);
    }

    // Rewind MTP KV back to the committed pre-draft position.
    for (int64_t i = 0; i < num_active; ++i)
      mtp_slot_map_->rewind(active_sids[i], saved_pos[i]);
    return drafts;
  }

  void build_dspark_prefill_inject_graph(int64_t tq) {
    const std::string name = "dspark_pf_inject_" + std::to_string(tq);
    auto              position_ids =
      forch::op::create_input({tq}, forch::DType::INT64).set_name("position_ids");
    auto hidden_indices = forch::op::create_input({tq}, forch::DType::INT64)
                            .set_name("hidden_indices");
    auto write_rows = forch::op::create_input({tq}, forch::DType::INT64, true)
                        .set_name("write_rows");
    auto ctx_hidden =
      forch::op::index_select(0)(mtp_hidden_pool_->input(), hidden_indices);
    auto trackers = dspark_model_->inject_ctx_kv(
      ctx_hidden, position_ids, write_rows, mtp_kv_caches_);
    auto wb   = fold_trackers(trackers, "dspark_pf_inj_wb");
    auto exec = std::make_unique<forch::GEBackend::GEGraph>(
      backend_.build(forch::Graph({wb}).set_name(name),
        {.precision_mode = cfg_.optimization.ge_precision_mode,
          .enable_host_input_indexes = false}));
    exec->compile();
    exec->load();
    dspark_prefill_inject_graphs_.push_back({tq, std::move(exec)});
    spdlog::info("{}: graph compiled (tq={})", name, tq);
  }

  void build_dspark_commit_draft_graph(int64_t d, int64_t verify_m) {
    const int64_t     gamma   = num_spec_tokens_;
    const int64_t     k_draft = std::min(gamma, std::max<int64_t>(1, verify_m - 1));
    const int64_t     t_ctx   = d * verify_m;
    const int64_t     t_noise = d * gamma;
    const int64_t     cols    = mtp_slot_map_->table_columns();
    const int64_t     blk     = mtp_slot_map_->block_size();
    const std::string name    = "dspark_commit_draft_" + std::to_string(d);

    auto ctx_hidden_indices =
      forch::op::create_input({t_ctx}, forch::DType::INT64)
        .set_name("ctx_hidden_indices");
    auto ctx_position_ids =
      forch::op::create_input({t_ctx}, forch::DType::INT64)
        .set_name("ctx_position_ids");
    auto ctx_write_rows =
      forch::op::create_input({t_ctx}, forch::DType::INT64, true)
        .set_name("ctx_write_rows");
    auto noise_input_ids =
      forch::op::create_input({t_noise}, forch::DType::INT64)
        .set_name("noise_input_ids");
    auto noise_position_ids =
      forch::op::create_input({t_noise}, forch::DType::INT64)
        .set_name("noise_position_ids");
    auto noise_write_rows =
      forch::op::create_input({t_noise}, forch::DType::INT64, true)
        .set_name("noise_write_rows");
    auto anchor_tokens = forch::op::create_input({d}, forch::DType::INT64)
                           .set_name("anchor_tokens");
    auto kv_lengths = forch::op::create_input({d}, forch::DType::INT64, true)
                        .set_name("kv_lengths");
    auto block_table =
      forch::op::create_input({d, cols}, forch::DType::INT32)
        .set_name("block_table");

    auto ctx_hidden = forch::op::index_select(0)(
      mtp_hidden_pool_->input(), ctx_hidden_indices);
    auto draft_tokens =
      dspark_model_
        ->forward_commit_and_draft(ctx_hidden, ctx_position_ids, ctx_write_rows,
          noise_input_ids, noise_position_ids, noise_write_rows, anchor_tokens,
          kv_lengths, block_table, d, gamma, k_draft, blk, mtp_kv_caches_)
        .set_name("draft_tokens");

    auto exec = std::make_unique<forch::GEBackend::GEGraph>(
      backend_.build(forch::Graph({draft_tokens}).set_name(name),
        {.precision_mode = cfg_.optimization.ge_precision_mode,
          .enable_host_input_indexes = false}));
    exec->compile();
    exec->load();
    dspark_commit_draft_graphs_.push_back({d, verify_m, k_draft, std::move(exec)});
    spdlog::info(
      "{}: graph compiled (D={}, gamma={}, k_draft={}, t_ctx={}, t_noise={})",
      name, d, gamma, k_draft, t_ctx, t_noise);
  }

  void run_dspark_prefill_inject(const std::vector<int64_t> &counts,
    std::vector<int64_t> positions, std::vector<int64_t> hidden_indices,
    const std::vector<std::vector<int64_t>> &slot_tokens) {
    const int64_t                   B     = cfg_.max_num_request;
    const int64_t                   total = static_cast<int64_t>(positions.size());
    const DSparkPrefillInjectGraph *ig    = nullptr;
    for (const auto &g : dspark_prefill_inject_graphs_) {
      if (g.tokens >= total) {
        ig = &g;
        break;
      }
    }
    if (!ig)
      throw std::runtime_error(
        "Qwen35Runner: no dspark_pf_inject graph fits total="
        + std::to_string(total));
    const int64_t T = ig->tokens;
    positions.resize(static_cast<size_t>(T), 0);
    hidden_indices.resize(static_cast<size_t>(T), 0);

    mtp_slot_map_->reserve(counts);
    auto write_rows =
      mtp_slot_map_->write_rows(counts, T, cache::PackType::Compact);

    forch::TensorList inputs;
    inputs.push_back(forch::op::load_from_vector(std::move(positions), {T})
                       .set_name("position_ids"));
    inputs.push_back(forch::op::load_from_vector(std::move(hidden_indices), {T})
                       .set_name("hidden_indices"));
    inputs.push_back(forch::op::load_from_vector(std::move(write_rows), {T})
                       .set_name("write_rows"));
    inputs.push_back(mtp_hidden_pool_->tensor());
    for (const auto *kv : mtp_kv_caches_)
      kv->feed(inputs);

    ig->executable->run(inputs);

    cache::SlotTokens st(B);
    for (int64_t sid = 0; sid < B; ++sid)
      st[sid] = slot_tokens[sid];
    mtp_slot_map_->commit(st);
  }

  std::vector<std::vector<int64_t>> run_dspark_commit_and_draft(
    const std::vector<int64_t> &active_sids,
    const std::vector<int64_t> &ctx_counts,
    const std::vector<int64_t> &ctx_h_bases,
    const std::vector<int64_t> &anchor_for_sid) {
    const int64_t                     B          = cfg_.max_num_request;
    const int64_t                     gamma      = num_spec_tokens_;
    const int64_t                     num_active = static_cast<int64_t>(active_sids.size());
    std::vector<std::vector<int64_t>> drafts(B);
    if (num_active == 0)
      return drafts;

    const DSparkCommitDraftGraph *cg = nullptr;
    for (const auto &g : dspark_commit_draft_graphs_) {
      if (g.d_slots >= num_active) {
        cg = &g;
        break;
      }
    }
    if (!cg)
      throw std::runtime_error(
        "Qwen35Runner: no dspark_commit_draft graph fits batch");

    const int64_t D       = cg->d_slots;
    const int64_t M       = cg->verify_m;
    const int64_t t_ctx   = D * M;
    const int64_t t_noise = D * gamma;
    const int64_t cols    = mtp_slot_map_->table_columns();
    const int64_t mask_id = dspark_model_->config.mask_token_id;

    // Reserve both newly committed context tokens (ctx_counts[sid]) and
    // temporary noise tokens (gamma) in one atomic reservation.
    std::vector<int64_t> res_counts(B, 0);
    std::vector<int64_t> cur_pos(num_active, 0);
    for (int64_t i = 0; i < num_active; ++i) {
      const int64_t sid = active_sids[i];
      cur_pos[i]        = mtp_slot_map_->positions()[sid];
      res_counts[sid]   = ctx_counts[sid] + gamma;
    }
    mtp_slot_map_->reserve(res_counts);

    std::vector<int64_t> ctx_hidden_indices(static_cast<size_t>(t_ctx), 0);
    std::vector<int64_t> ctx_position_ids(static_cast<size_t>(t_ctx), 0);
    std::vector<int64_t> ctx_write_rows(static_cast<size_t>(t_ctx), 0);
    int64_t              ctx_k   = 0;
    int64_t              pad_idx = 0;
    for (int64_t i = 0; i < num_active; ++i) {
      const int64_t sid = active_sids[i];
      const int64_t a   = ctx_counts[sid];
      for (int64_t j = 0; j < a; ++j) {
        if (ctx_k >= t_ctx)
          throw std::runtime_error("Qwen35Runner: DSpark ctx_k overflow");
        ctx_hidden_indices[ctx_k] = ctx_h_bases[sid] + j;
        ctx_position_ids[ctx_k]   = cur_pos[i] + j;
        ctx_write_rows[ctx_k]     = mtp_slot_map_->physical_row(sid, cur_pos[i] + j);
        ++ctx_k;
      }
    }
    for (; ctx_k < t_ctx; ++ctx_k)
      ctx_write_rows[ctx_k] = mtp_slot_map_->padding_row(pad_idx++);

    const auto           full_tbl = mtp_slot_map_->block_table(B);
    std::vector<int64_t> noise_input_ids(static_cast<size_t>(t_noise), mask_id);
    std::vector<int64_t> noise_position_ids(static_cast<size_t>(t_noise), 0);
    std::vector<int64_t> noise_write_rows(static_cast<size_t>(t_noise), 0);
    std::vector<int64_t> anchor_tokens(static_cast<size_t>(D), 0);
    std::vector<int64_t> kv_lengths(static_cast<size_t>(D), gamma);
    std::vector<int32_t> block_table(static_cast<size_t>(D * cols), 0);

    for (int64_t i = 0; i < num_active; ++i) {
      const int64_t sid         = active_sids[i];
      const int64_t new_ctx_len = cur_pos[i] + ctx_counts[sid];
      const int64_t anchor      = anchor_for_sid[sid];
      anchor_tokens[i]          = anchor;
      kv_lengths[i]             = new_ctx_len + gamma;
      std::copy_n(
        full_tbl.data() + sid * cols, cols, block_table.data() + i * cols);
      for (int64_t g = 0; g < gamma; ++g) {
        noise_input_ids[i * gamma + g]    = (g == 0) ? anchor : mask_id;
        noise_position_ids[i * gamma + g] = new_ctx_len + g;
        noise_write_rows[i * gamma + g] =
          mtp_slot_map_->physical_row(sid, new_ctx_len + g);
      }
    }
    for (int64_t i = num_active; i < D; ++i) {
      for (int64_t g = 0; g < gamma; ++g) {
        noise_position_ids[i * gamma + g] = g;
        noise_write_rows[i * gamma + g]   = mtp_slot_map_->padding_row(pad_idx++);
      }
    }

    forch::TensorList inputs;
    inputs.push_back(
      forch::op::load_from_vector(std::move(ctx_hidden_indices), {t_ctx})
        .set_name("ctx_hidden_indices"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(ctx_position_ids), {t_ctx})
        .set_name("ctx_position_ids"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(ctx_write_rows), {t_ctx})
        .set_name("ctx_write_rows"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(noise_input_ids), {t_noise})
        .set_name("noise_input_ids"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(noise_position_ids), {t_noise})
        .set_name("noise_position_ids"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(noise_write_rows), {t_noise})
        .set_name("noise_write_rows"));
    inputs.push_back(forch::op::load_from_vector(std::move(anchor_tokens), {D})
                       .set_name("anchor_tokens"));
    inputs.push_back(forch::op::load_from_vector(std::move(kv_lengths), {D})
                       .set_name("kv_lengths"));
    inputs.push_back(
      forch::op::load_from_vector(std::move(block_table), {D, cols})
        .set_name("block_table"));
    inputs.push_back(mtp_hidden_pool_->tensor());
    for (const auto *kv : mtp_kv_caches_)
      kv->feed(inputs);

    const int64_t k_draft = cg->k_draft;
    auto          outputs = cg->executable->run(inputs);
    const auto   &dt      = outputs.get("draft_tokens");
    const auto   *dr      = dynamic_cast<const forch::op::Runtime *>(dt.get_op());
    if (!dr || dt.dtype() != forch::DType::INT64 || dt.shape().size() != 2
      || dt.shape()[0] != D || dt.shape()[1] != k_draft)
      throw std::runtime_error("Qwen35Runner: invalid dspark draft_tokens");
    const auto *tok_ptr = reinterpret_cast<const int64_t *>(dr->get_data());
    for (int64_t i = 0; i < num_active; ++i) {
      const int64_t sid = active_sids[i];
      drafts[sid].assign(tok_ptr + i * k_draft, tok_ptr + (i + 1) * k_draft);
    }

    // Commit reserved tokens and rewind back past the temporary noise block
    // so only the newly accepted context tokens remain committed.
    std::vector<std::vector<int64_t>> dummy_toks(B);
    cache::SlotTokens                 st(B);
    for (int64_t i = 0; i < num_active; ++i) {
      const int64_t sid = active_sids[i];
      dummy_toks[sid].assign(static_cast<size_t>(res_counts[sid]), 0);
      st[sid] = dummy_toks[sid];
    }
    mtp_slot_map_->commit(st);
    for (int64_t i = 0; i < num_active; ++i) {
      const int64_t sid = active_sids[i];
      mtp_slot_map_->rewind(sid, cur_pos[i] + ctx_counts[sid]);
    }
    return drafts;
  }

  void on_step_packed(const engine::TokenBatch &batch) override {
    if (num_spec_tokens_ <= 0)
      return;
    const int64_t B = cfg_.max_num_request;
    std::fill(last_prefill_slot_row_.begin(), last_prefill_slot_row_.end(), -1);
    for (int64_t sid = 0; sid < B; ++sid) {
      if (batch.counts[sid] > 0 && batch.output_rows[sid] >= 0)
        last_prefill_slot_row_[sid] =
          batch.output_rows[sid] - batch.counts[sid] + 1;
    }
  }

  void feed_caches(forch::TensorList &inputs) const override {
    for (const auto &view : views_)
      view.kv ? view.kv->feed(inputs) : view.gdn->feed(inputs);
    if (mtp_hidden_pool_)
      inputs.push_back(mtp_hidden_pool_->tensor());
  }

  // A reused slot still holds the previous request's state; zero it so the
  // first token starts from clean history.
  void on_admit(int64_t slot) override {
    if (slot >= 0 && slot < static_cast<int64_t>(gdn_state_offset_.size())) {
      gdn_state_offset_[slot] = 0;
      gdn_state_bank_[slot]   = 0;
      gdn_replay_len_[slot]   = 0;
    }
    if (mtp_slot_map_)
      mtp_slot_map_->reset_slot(slot);
    if (use_direct_reset_) {
      for (const auto *gdn : gdn_caches_)
        gdn->reset_slot_direct(slot);
      backend_.sync_zero_device();
      return;
    }
    if (!reset_graph_)
      return;
    forch::TensorList inputs;
    for (const auto *gdn : gdn_caches_)
      gdn->feed(inputs);
    inputs.push_back(
      forch::op::load_from_vector(std::vector<int64_t>{slot}, {1})
        .set_name("reset_slot_id"));
    reset_graph_->run(inputs);
  }

  // Fold every GDN pool's single-slot zeroing into one output.
  void build_reset_graph() {
    auto slot = forch::op::create_input({1}, forch::DType::INT64,
      /*forch_ge_enable_auto_H2D_copy=*/true)
                  .set_name("reset_slot_id");
    forch::TensorList parts;
    for (auto *gdn : gdn_caches_)
      gdn->append_reset_updates(slot, parts);
    if (parts.empty())
      return;
    reset_graph_ = std::make_unique<forch::GEBackend::GEGraph>(
      backend_.build(forch::Graph({fold_trackers(parts, "slot_reset_tracker")})
                       .set_name("qwen35_slot_reset"),
        {.precision_mode = cfg_.optimization.ge_precision_mode}));
    reset_graph_->compile();
    reset_graph_->load();
    spdlog::info(
      "Qwen35Runner: slot-reset graph compiled ({} pools)", parts.size());
  }

  // Values nobody reads, only there to force execution: fold to one output.
  static forch::Tensor fold_trackers(
    const forch::TensorList &parts, const std::string &tag) {
    bool all_bf16 = true;
    for (const auto &p : parts)
      if (p.dtype() != forch::DType::BF16) {
        all_bf16 = false;
        break;
      }
    if (all_bf16) {
      forch::Tensor acc = parts[0];
      for (size_t i = 1; i < parts.size(); ++i)
        acc = forch::op::add(acc, parts[i]);
      return acc.set_name(tag);
    }
    // Trackers may mix FP32 recurrent state and BF16 history.
    forch::Tensor acc = parts[0] | forch::op::cast(forch::DType::FP32);
    for (size_t i = 1; i < parts.size(); ++i)
      acc = forch::op::add(acc, parts[i] | forch::op::cast(forch::DType::FP32));
    return acc.set_name(tag);
  }

  std::variant<Qwen35ForCausalLM *, Qwen35MoeForCausalLM *> model_;
  std::vector<cache::FullAttentionCache *>                  kv_caches_;
  std::vector<cache::GDNCache *>                            gdn_caches_;
  std::vector<Qwen35CacheView>                              views_;

  int64_t                                   num_spec_tokens_ = 0;
  int64_t                                   last_verify_m_   = 1;
  Qwen35MtpModel                           *mtp_model_       = nullptr;
  DSparkDraftModel                         *dspark_model_    = nullptr;
  std::unique_ptr<cache::SlotMap>           mtp_slot_map_;
  std::unique_ptr<cache::AttentionMetadata> mtp_attention_;
  std::vector<cache::FullAttentionCache *>  mtp_kv_caches_;
  std::vector<Qwen35CacheView>              mtp_views_;
  cache::Pool                              *mtp_hidden_pool_       = nullptr;
  cache::Pool                              *mtp_draft_hidden_pool_ = nullptr;
  std::vector<int64_t>                      gdn_state_offset_;
  std::vector<int64_t>                      gdn_state_bank_;
  std::vector<int64_t>                      gdn_replay_len_;
  std::vector<int64_t>                      last_prefill_slot_row_;
  std::vector<int64_t>                      last_verify_slot_row_;

  // Unloaded by ~Qwen35Runner(), before the base releases pools and weights.
  bool                                       use_direct_reset_ = false;
  std::unique_ptr<forch::GEBackend::GEGraph> reset_graph_;
  std::vector<VerifyGraph>                   verify_graphs_;
  std::vector<MtpExtendGraph>                mtp_extend_graphs_;
  std::vector<MtpDraftGraph>                 mtp_draft_graphs_;
  std::vector<DSparkPrefillInjectGraph>      dspark_prefill_inject_graphs_;
  std::vector<DSparkCommitDraftGraph>        dspark_commit_draft_graphs_;
};

} // namespace finer::models::qwen35
