#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "../engine/config.hpp"

namespace finer::server {

struct ServerConfig {
  // --- Transport / handshake (JSON "transport", optional) ---
  std::string handshake_address = "tcp://127.0.0.1:29550";
  uint32_t    engine_index      = 0;

  // --- ReadyResponse metadata (reported to the vLLM-compat frontend) ---
  int64_t     max_model_len = 4096;
  std::string vllm_version  = "finer-engine-0.1";

  // --- Scheduler ---
  // Mirrors engine::EngineConfig so the slot layout matches the compiled
  // graph — no second parse of the "engine" section, see the ctor.
  int64_t decode_num_seqs = 4;
  // Verification policy of speculative decoding; the draft count comes from
  // the runner that compiled the graphs.
  engine::EngineConfig::DraftConfig::Policy draft_policy =
    engine::EngineConfig::DraftConfig::Policy::Strict;

  // --- Generation fallback defaults (JSON "generation", optional) ---
  // Used only when a direct ZMQ client omits parameters / sends max_tokens <= 0
  // or when running standalone tools such as test_model_forward.
  int64_t  max_new_tokens = 512;
  float    temperature    = 1.0f;
  float    top_p          = 0.9f;
  int64_t  top_k          = 50;
  uint64_t seed           = 42;

  ServerConfig() = default;
  ServerConfig(
    const nlohmann::json &j, const engine::EngineConfig &engine_cfg) {
    // Scheduler limits always come from the engine config used to compile
    // the graphs, regardless of whether optional sections are present.
    max_model_len   = engine_cfg.n_context;
    decode_num_seqs = engine_cfg.decode_num_seqs();
    draft_policy    = engine_cfg.draft.policy;

    if (j.contains("transport")) {
      const auto &t = j.at("transport");
      if (!t.is_object())
        throw std::invalid_argument("transport must be a JSON object");
      handshake_address = t.value("handshake_address", handshake_address);
      vllm_version      = t.value("vllm_version", vllm_version);
    }

    if (j.contains("generation")) {
      const auto &g = j.at("generation");
      if (!g.is_object())
        throw std::invalid_argument("generation must be a JSON object");
      max_new_tokens = g.value("max_new_tokens", max_new_tokens);
      temperature    = g.value("temperature", temperature);
      top_p          = g.value("top_p", top_p);
      top_k          = g.value("top_k", top_k);
      seed           = g.value("seed", seed);
    }
  }
};

} // namespace finer::server
