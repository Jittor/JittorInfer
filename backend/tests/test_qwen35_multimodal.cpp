// Manual full-checkpoint smoke test. Requests contain ids and optional image
// entries with offset, grid [1,H,W], and a raw FP32 patch file (relative to
// JSON).
#include "../bin/config.hpp"
#include "../models/qwen3.5/runner-qwen35.hpp"
#include <iostream>
#include <spdlog/cfg/env.h>

static std::vector<finer::mm::MmFeatureSpec> image_features(
  const nlohmann::json &request, const std::filesystem::path &request_path) {
  std::vector<finer::mm::MmFeatureSpec> features;
  for (const auto &image : request.value("images", nlohmann::json::array())) {
    finer::mm::MmFeatureSpec f;
    f.mm_offset      = image.at("offset").get<int64_t>();
    f.image_grid_thw = image.at("grid").get<std::vector<int64_t>>();
    f.mm_length      = f.image_grid_thw[1] * f.image_grid_thw[2] / 4;
    f.pixel_shape    = {f.image_grid_thw[1] * f.image_grid_thw[2], 1536};
    f.pixel_dtype    = forch::DType::FP32;
    auto path =
      request_path.parent_path() / image.at("pixels").get<std::string>();
    std::ifstream pixels(path, std::ios::binary);
    if (!pixels)
      throw std::runtime_error("cannot open pixel file");
    f.pixel_bytes.assign(std::istreambuf_iterator<char>(pixels), {});
    features.push_back(std::move(f));
  }
  return features;
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr
      << "usage: test_qwen35_multimodal CONFIG REQUESTS_JSON OUTPUT_JSON\n";
    return 2;
  }
  spdlog::cfg::load_env_levels();
  auto               config = nlohmann::json::parse(std::ifstream(argv[1]));
  finer::bin::Config bin(config);
  const auto        &ec = bin.engine;
  auto runner           = std::make_unique<finer::models::qwen35::Qwen35Runner>(
    ec, bin.model, bin.model_options);
  const auto &graphs = runner->graph_infos();
  const auto  prefill =
    std::find_if(graphs.begin(), graphs.end(), [](const auto &g) {
      return g.supports(finer::engine::GraphKind::Prefill);
    });
  if (prefill == graphs.end())
    throw std::runtime_error("runner is missing a prefill graph");
  const auto prefill_graph = static_cast<int>(prefill - graphs.begin());
  const auto budget =
    std::min(prefill->max_total_tokens, ec.prefill_graph_num_tokens());
  auto       chunk_size = budget;
  const auto per_slot   = prefill->max_tokens_per_slot;
  if (per_slot > 0)
    chunk_size = std::min(chunk_size, per_slot);
  auto pick_prefill = [&](int64_t count) {
    auto        best  = prefill_graph;
    const auto &infos = runner->graph_infos();
    for (size_t i = 0; i < infos.size(); ++i) {
      const auto &info = infos[i];
      if (info.max_total_tokens >= count
        && (info.max_tokens_per_slot == 0 || info.max_tokens_per_slot >= count)
        && info.max_total_tokens < infos[best].max_total_tokens)
        best = static_cast<int>(i);
    }
    return best;
  };
  auto           requests = nlohmann::json::parse(std::ifstream(argv[2]));
  nlohmann::json results  = nlohmann::json::array();
  for (const auto &request : requests) {
    auto ids      = request.at("ids").get<std::vector<int64_t>>();
    auto features = image_features(request, argv[2]);
    if (ids.size() + request.value("max_tokens", 16)
      > static_cast<size_t>(ec.n_context))
      throw std::runtime_error("request exceeds context");
    runner->admit_request(0, ids, features);
    std::vector<int32_t> items(features.size());
    std::iota(items.begin(), items.end(), 0);
    if (!items.empty())
      runner->encode_vision({{0, items}});
    finer::engine::StepOutput output;
    for (size_t offset = 0; offset < ids.size();) {
      auto count = std::min<size_t>(chunk_size, ids.size() - offset);
      std::vector<finer::engine::SlotStep> slots(ec.decode_num_seqs());
      slots[0]   = {static_cast<int64_t>(offset),
          std::span<const int64_t>(ids).subspan(offset, count)};
      auto graph = pick_prefill(count);
      if (!runner->can_run(graph, slots))
        throw std::runtime_error("prefill capacity exceeded");
      output = runner->step(graph, slots);
      offset += count;
    }
    std::vector<int64_t> generated;
    const auto           first_values  = output.vals[0];
    const auto           first_indices = output.indices[0];
    for (int i = 0; i < request.value("max_tokens", 16); ++i) {
      auto id = output.indices[0][0];
      generated.push_back(id);
      if (id == 248044)
        break;
      std::vector<int64_t>                 token{id};
      std::vector<finer::engine::SlotStep> slots(ec.decode_num_seqs());
      slots[0] = {static_cast<int64_t>(ids.size() + i), token};
      output   = runner->step(0, slots);
    }
    results.push_back(
      {{"name", request.value("name", std::string{})}, {"generated", generated},
        {"first_indices", first_indices}, {"first_values", first_values}});
    runner->reset_slot(0);
    // Preemption re-admits the original multimodal prompt and recomputes state.
    runner->admit_request(0, ids, features);
    if (!items.empty())
      runner->encode_vision({{0, items}});
    for (size_t offset = 0; offset < ids.size();) {
      auto count = std::min<size_t>(chunk_size, ids.size() - offset);
      std::vector<finer::engine::SlotStep> slots(ec.decode_num_seqs());
      slots[0] = {static_cast<int64_t>(offset),
        std::span<const int64_t>(ids).subspan(offset, count)};
      output   = runner->step(pick_prefill(count), slots);
      offset += count;
    }
    if (output.indices[0] != first_indices || output.vals[0] != first_values)
      throw std::runtime_error("multimodal replay differs after slot reset");
    runner->reset_slot(0);
    std::ofstream(argv[3]) << results.dump(2);
    std::cout << request.value("name", std::string{}) << ": "
              << nlohmann::json(generated) << '\n';
  }

  // Mix an image request and a text-only request in different slots. Compact
  // packing must keep both visual rows and MRoPE positions request-relative.
  if (ec.decode_num_seqs() >= 2 && requests.size() >= 2 && budget >= 2) {
    std::vector<size_t>               selected{0, requests.size() - 1};
    std::vector<std::vector<int64_t>> ids(2);
    std::vector<size_t>               offsets(2);
    std::vector<int64_t>              first(2, -1);
    for (int slot = 0; slot < 2; ++slot) {
      ids[slot] =
        requests[selected[slot]].at("ids").get<std::vector<int64_t>>();
      auto features = image_features(requests[selected[slot]], argv[2]);
      runner->admit_request(slot, ids[slot], features);
      std::vector<int32_t> items(features.size());
      std::iota(items.begin(), items.end(), 0);
      if (!items.empty())
        runner->encode_vision({{slot, items}});
    }
    while (offsets[0] < ids[0].size() || offsets[1] < ids[1].size()) {
      std::vector<finer::engine::SlotStep> slots(ec.decode_num_seqs());
      for (int slot = 0; slot < 2; ++slot) {
        auto count = std::min<size_t>(
          std::min(chunk_size, budget / 2), ids[slot].size() - offsets[slot]);
        slots[slot] = {static_cast<int64_t>(offsets[slot]),
          std::span<const int64_t>(ids[slot]).subspan(offsets[slot], count)};
        offsets[slot] += count;
      }
      auto output = runner->step(prefill_graph, slots);
      for (int slot = 0; slot < 2; ++slot)
        if (!slots[slot].tokens.empty() && offsets[slot] == ids[slot].size())
          first[slot] = output.indices[slot][0];
    }
    for (int slot = 0; slot < 2; ++slot) {
      if (first[slot]
        != results[selected[slot]]["first_indices"][0].get<int64_t>())
        throw std::runtime_error(
          "mixed multimodal batch differs from isolated request");
      runner->reset_slot(slot);
    }
    std::cout << "mixed batch and replay checks passed\n";
  }
}
