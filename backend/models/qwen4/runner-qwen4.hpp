#pragma once

#include "../common/runner.hpp"
#include "config-qwen4.hpp"
#include "model-qwen4.hpp"

#include <forch/huggingface/pretrained.hpp>
#include <forch/ops/slice.hpp>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <malloc.h>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

namespace finer::models::qwen4 {

class Qwen4Runner : public CacheRunner {
public:
  Qwen4Runner(const engine::EngineConfig &cfg,
    const std::filesystem::path          &model_dir,
    const nlohmann::json &model_options = nlohmann::json::object())
      : CacheRunner(cfg),
        config_(
          nlohmann::json::parse(std::ifstream(model_dir / "config.json")),
          model_options) {
    const bool fused_gdn = cfg.optimization.fused_gdn_attention;
    if (!fused_gdn) {
      throw std::invalid_argument("Qwen4Runner requires fused_gdn_attention=true");
    }
    if (cfg.max_num_batched_tokens < cfg.max_num_request) {
      throw std::invalid_argument(
        "Qwen4Runner requires max_num_batched_tokens >= max_num_request");
    }
    if (cfg.n_context > config_.indexer_budget) {
      spdlog::warn("Qwen4Runner: n_context={} exceeds indexer_budget={}; "
                   "using full causal FIA on attention layers",
        cfg.n_context, config_.indexer_budget);
    }

    auto &loader =
      make_owned<forch::huggingface::Pretrained>(model_dir.string());
    model_ = &make_owned<Qwen4ForCausalLM>(config_, cfg);
    model_->load(&loader, "");
    model_->load_fp8_experts(loader, backend_);
    if (cfg.optimization.bf16_to_mxfp8) {
      model_->convert_dense_to_mxfp8(backend_);
    }
    if (cfg.optimization.mxfp8_lm_head) {
      model_->lm_head->init_mxfp8_draft(backend_, /*use_for_main=*/true);
    }
    if (!config_.ple_layer_ids.empty()) {
      const int64_t ple_layer = config_.ple_layer_ids.front() - 1;
      ple_table_.emplace();
      ple_table_->load_and_upload(&loader, config_,
        "model.language_model.layers." + std::to_string(ple_layer)
          + ".ple.ple_embedding",
        backend_);
    }
    loader.drop_page_cache();
    malloc_trim(0);

    const int64_t layers = static_cast<int64_t>(
      model_->model->language_model->layers->size());
    create_slot_map(cfg.optimization.fuse_attention,
      cache::AttentionVariant::Full, /*prefix_reuse=*/false);
    create_gdn_metadata(config_.base.linear_conv_kernel_dim);

    int64_t full_layers = 0;
    for (int64_t i = 0; i < layers; ++i) {
      const auto label = "L" + std::to_string(i);
      if (config_.base.layer_is_full_attention.at(static_cast<size_t>(i))) {
        const auto *attn = (*model_->model->language_model->layers)[i]->self_attn;
        const cache::HeadGeometry geometry{
          attn->num_key_value_heads, config_.base.head_dim};
        auto &kv = make_owned<cache::FullAttentionCache>(
          cache::FullAttentionCache::Config{&backend_, storage_rows(), geometry,
            geometry, forch::DType::BF16, label});
        kv.init();
        kv_caches_.push_back(&kv);
        views_.push_back({.kv = &kv});
        ++full_layers;
      } else {
        const auto *lin =
          (*model_->model->language_model->layers)[i]->linear_attn;
        auto &gdn = make_owned<cache::GDNCache>(&backend_,
          cache::GDNGeometry{cfg.max_num_request, lin->num_v_heads,
            config_.base.linear_value_head_dim,
            config_.base.linear_key_head_dim, lin->conv_channels,
            config_.base.linear_conv_kernel_dim,
            config_.base.linear_conv_kernel_dim - 1, /*verify_m=*/1},
          forch::DType::BF16, "gdn_" + label);
        gdn.init();
        gdn_caches_.push_back(&gdn);
        views_.push_back({.kv = nullptr, .gdn = &gdn});
      }
    }

    if (ple_table_.has_value()) {
      ple_state_len_ =
        (config_.ple_conv_kernel_size - 1) * config_.ngram_size; // 9
      ple_hc_dim_ = config_.hc_count * config_.base.hidden_size; // 8192
      ple_conv_pool_ = &make_owned<cache::Pool>(&backend_, "qwen4_ple_conv",
        1 + cfg.max_num_request * ple_state_len_, ple_hc_dim_,
        forch::DType::BF16);
      ple_conv_pool_->init();
      ngram_history_.assign(static_cast<size_t>(cfg.max_num_request),
        {config_.eos_token_id, config_.eos_token_id});
      ple_next_dst_vec_.resize(
        static_cast<size_t>(cfg.max_num_request * ple_state_len_));
      for (int64_t i = 0; i < cfg.max_num_request * ple_state_len_; ++i) {
        ple_next_dst_vec_[static_cast<size_t>(i)] = 1 + i;
      }
    }

    if (!gdn_caches_.empty() && gdn_caches_[0]->reset_slot_direct(0)) {
      backend_.sync_zero_device();
      use_direct_reset_ = true;
    }

    spdlog::info(
      "Qwen4Runner: {} layers ({} full-attn / {} GDN), hc={}, experts={}x{}, "
      "ple_hbm={}, mxfp8_dense={}, direct_reset={}",
      layers, full_layers, layers - full_layers, config_.hc_count,
      config_.base.num_experts, config_.base.num_experts_per_tok,
      ple_table_.has_value(), cfg.optimization.bf16_to_mxfp8, use_direct_reset_);

    std::optional<forch::Tensor> pending_ple_tracker;
    const auto                   forward = [&, fused_gdn](const ForwardInputs &in) {
      pending_ple_tracker.reset();
      std::optional<PleStepInputs> ple_in;
      if (ple_table_.has_value()) {
        const int64_t tq = in.input_ids.shape()[0];
        const int64_t ns = cfg.max_num_request * ple_state_len_;
        ple_in.emplace(PleStepInputs{
          *ple_table_->table_dev_,
          *ple_table_->lut_dev_,
          forch::op::create_input({tq, ple_table_->ngram_heads},
            forch::DType::INT64)
            .set_name("ple_ids"),
          forch::op::create_input({tq}, forch::DType::INT64).set_name("ple_tap0"),
          forch::op::create_input({tq}, forch::DType::INT64).set_name("ple_tap1"),
          forch::op::create_input({tq}, forch::DType::INT64).set_name("ple_tap2"),
          forch::op::create_input({ns}, forch::DType::INT64)
            .set_name("ple_next_src"),
          forch::op::create_input({ns}, forch::DType::INT64)
            .set_name("ple_next_dst"),
          forch::op::create_input({tq, 1}, forch::DType::BF16)
            .set_name("ple_valid"),
          ple_conv_pool_,
        });
      }
      return model_->forward(
        in, views_, fused_gdn, ple_in ? &*ple_in : nullptr, pending_ple_tracker);
    };
    const auto write_back = [&](forch::TensorList &outputs) {
      forch::TensorList parts;
      for (const auto *gdn : gdn_caches_)
        gdn->append_write_back(parts);
      if (pending_ple_tracker) {
        parts.push_back(*pending_ple_tracker);
        pending_ple_tracker.reset();
      }
      if (!parts.empty()) {
        forch::Tensor acc = parts[0];
        for (size_t i = 1; i < parts.size(); ++i)
          acc = forch::op::add(acc, parts[i]);
        outputs.push_back(acc.set_name("qwen4_wb"));
      }
    };

    // Multi-bucket Compact Decode graphs
    build_graph({"qwen4_decode", cfg.max_num_request, 1, decode_attention(),
                  cache::PackType::Compact, /*select_output_rows=*/false},
      forward, write_back);
    loader.drop_page_cache();
    malloc_trim(0);
    for (int64_t d : {int64_t{1}, int64_t{8}, int64_t{16}, int64_t{32}}) {
      if (d < cfg.max_num_request) {
        build_graph({"qwen4_decode_" + std::to_string(d), d, 1,
                      decode_attention(), cache::PackType::Compact,
                      /*select_output_rows=*/false},
          forward, write_back);
      }
    }

    // Multi-bucket Compact Prefill graphs
    if (cfg.max_num_batched_tokens > cfg.max_num_request) {
      std::set<int64_t> pf_buckets;
      for (int64_t b : {int64_t{128}, int64_t{1024}, int64_t{2048}}) {
        if (b > cfg.max_num_request && b < cfg.max_num_batched_tokens)
          pf_buckets.insert(b);
      }
      pf_buckets.insert(cfg.max_num_batched_tokens);
      const auto pf_attn = cfg.optimization.fuse_attention
        ? cache::AttentionType::TND
        : cache::AttentionType::Eager;
      for (int64_t tq : pf_buckets) {
        build_graph({"qwen4_prefill_" + std::to_string(tq), tq, 0, pf_attn,
                      cache::PackType::Compact, /*select_output_rows=*/true},
          forward, write_back);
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
        spdlog::info("Qwen4Runner host memory after compile: {}", summary);
    }
  }

  void reset_slot(int64_t slot) override {
    CacheRunner::reset_slot(slot);
    if (ple_table_.has_value() && slot >= 0
      && slot < static_cast<int64_t>(ngram_history_.size())) {
      ngram_history_[static_cast<size_t>(slot)] = {
        config_.eos_token_id, config_.eos_token_id};
    }
  }

private:
  void on_admit(int64_t slot) override {
    if (use_direct_reset_) {
      for (const auto *gdn : gdn_caches_)
        gdn->reset_slot_direct(slot);
      if (ple_conv_pool_) {
        const size_t row_bytes = static_cast<size_t>(ple_hc_dim_) * 2;
        const size_t offset =
          static_cast<size_t>(1 + slot * ple_state_len_) * row_bytes;
        const size_t bytes = static_cast<size_t>(ple_state_len_) * row_bytes;
        backend_.zero_device_region(ple_conv_pool_->tensor(), offset, bytes);
      }
      backend_.sync_zero_device();
    }
    if (ple_table_.has_value() && slot >= 0
      && slot < static_cast<int64_t>(ngram_history_.size())) {
      ngram_history_[static_cast<size_t>(slot)] = {
        config_.eos_token_id, config_.eos_token_id};
    }
  }

  void on_step_packed(const engine::TokenBatch &batch) override {
    if (!ple_table_.has_value())
      return;
    const int64_t B         = cfg_.max_num_request;
    const int64_t T         = batch.width;
    const int64_t H_ng      = ple_table_->ngram_heads;
    const int64_t S         = ple_state_len_; // 9
    const int64_t x_buf_off = 1 + B * S;

    cur_ple_ids_.assign(static_cast<size_t>(T * H_ng), 0);
    cur_ple_tap0_.assign(static_cast<size_t>(T), 0);
    cur_ple_tap1_.assign(static_cast<size_t>(T), 0);
    cur_ple_tap2_.assign(static_cast<size_t>(T), 0);
    cur_ple_valid_.assign(static_cast<size_t>(T), 0);
    cur_ple_next_src_.resize(static_cast<size_t>(B * S));

    const uint16_t bf16_one = detail::f32_to_bf16(1.0F);
    int64_t        cursor   = 0;
    for (int64_t sid = 0; sid < B; ++sid) {
      const int64_t c = batch.counts[static_cast<size_t>(sid)];
      if (c == 0) {
        for (int64_t p = 0; p < S; ++p) {
          cur_ple_next_src_[static_cast<size_t>(sid * S + p)] =
            1 + sid * S + p;
        }
        continue;
      }
      const int64_t row_base = cursor;
      auto         &hist     = ngram_history_[static_cast<size_t>(sid)];
      for (int64_t j = 0; j < c; ++j) {
        const int64_t row = row_base + j;
        const int64_t tok = batch.ids[static_cast<size_t>(row)];
        ple_table_->hash_window(hist[0], hist[1], tok,
          cur_ple_ids_.data() + static_cast<size_t>(row * H_ng));
        hist[0] = hist[1];
        hist[1] = tok;

        auto tap_idx = [&](int64_t lag) -> int64_t {
          if (j >= lag)
            return x_buf_off + row_base + (j - lag);
          return 1 + sid * S + (S - (lag - j));
        };
        cur_ple_tap0_[static_cast<size_t>(row)]  = tap_idx(9);
        cur_ple_tap1_[static_cast<size_t>(row)]  = tap_idx(6);
        cur_ple_tap2_[static_cast<size_t>(row)]  = tap_idx(3);
        cur_ple_valid_[static_cast<size_t>(row)] = bf16_one;
      }
      for (int64_t p = 0; p < S; ++p) {
        const int64_t rel = c - S + p;
        cur_ple_next_src_[static_cast<size_t>(sid * S + p)] =
          (rel >= 0) ? (x_buf_off + row_base + rel) : (1 + sid * S + (S + rel));
      }
      cursor += c;
    }
    cur_ple_t_ = T;
  }

  void feed_caches(forch::TensorList &inputs) const override {
    for (const auto &view : views_)
      view.kv ? view.kv->feed(inputs) : view.gdn->feed(inputs);
    if (ple_table_.has_value()) {
      const int64_t T    = cur_ple_t_;
      const int64_t H_ng = ple_table_->ngram_heads;
      const int64_t ns   = cfg_.max_num_request * ple_state_len_;

      auto make_bf16_vec = [](const std::vector<uint16_t> &v,
                             forch::Shape sh, const char *name) {
        std::vector<uint8_t> bytes(v.size() * 2);
        std::memcpy(bytes.data(), v.data(), bytes.size());
        return forch::Tensor({},
          std::make_unique<forch::nn::WeightShard::ShardConstant>(
            std::move(bytes), std::move(sh), forch::DType::BF16))
          .set_name(name);
      };
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(cur_ple_ids_), {T, H_ng}).set_name("ple_ids"));
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(cur_ple_tap0_), {T}).set_name("ple_tap0"));
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(cur_ple_tap1_), {T}).set_name("ple_tap1"));
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(cur_ple_tap2_), {T}).set_name("ple_tap2"));
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(cur_ple_next_src_), {ns}).set_name("ple_next_src"));
      inputs.push_back(forch::op::load_from_vector(
        std::vector<int64_t>(ple_next_dst_vec_), {ns}).set_name("ple_next_dst"));
      inputs.push_back(make_bf16_vec(cur_ple_valid_, {T, 1}, "ple_valid"));
      inputs.push_back(ple_conv_pool_->tensor());
    }
  }

  Qwen4Config                              config_;
  Qwen4ForCausalLM                        *model_ = nullptr;
  std::vector<cache::FullAttentionCache *> kv_caches_;
  std::vector<cache::GDNCache *>           gdn_caches_;
  std::vector<qwen35::Qwen35CacheView>     views_;

  std::optional<Qwen4PleHbmTable>     ple_table_;
  cache::Pool                        *ple_conv_pool_ = nullptr;
  int64_t                             ple_state_len_ = 9;
  int64_t                             ple_hc_dim_    = 8192;
  std::vector<std::array<int64_t, 2>> ngram_history_;
  std::vector<int64_t>                ple_next_dst_vec_;

  int64_t               cur_ple_t_ = 0;
  std::vector<int64_t>  cur_ple_ids_;
  std::vector<int64_t>  cur_ple_tap0_;
  std::vector<int64_t>  cur_ple_tap1_;
  std::vector<int64_t>  cur_ple_tap2_;
  std::vector<int64_t>  cur_ple_next_src_;
  std::vector<uint16_t> cur_ple_valid_;

  bool use_direct_reset_ = false;
};

} // namespace finer::models::qwen4
