#pragma once

#include "../engine/config.hpp"
#include "../server/config.hpp"

#include <filesystem>
#include <stdexcept>

namespace finer::bin {

struct Config {
  // required: model path
  std::filesystem::path model;

  // optional: engine-specific configuration
  engine::EngineConfig engine;

  // Model-specific static metadata (opaque dict): checkpoint format or
  // architecture-specific options (e.g. gdn_param_dtype, vision_canvases).
  // Generic kernel/graph optimization flags belong in engine.optimization.
  nlohmann::json model_options = nlohmann::json::object();

  // Backend transport, scheduler limits, and fallback sampling defaults.
  // Always mirrors the engine limits above even when transport/generation
  // sections are omitted.
  server::ServerConfig server;

  Config(const nlohmann::json &j) {
    model = j.at("model").get<std::string>();
    if (j.contains("model_options")) {
      if (!j.at("model_options").is_object())
        throw std::invalid_argument("model_options must be a JSON object");
      model_options = j.at("model_options");
    }
    if (j.contains("engine")) {
      if (!j.at("engine").is_object())
        throw std::invalid_argument("engine must be a JSON object");
      engine = engine::EngineConfig(j.at("engine"));
    }
    server = server::ServerConfig(j, engine);
  }
};

} // namespace finer::bin
