// Uses synthetic images and compares cold execution with image-prefix hits.
#include "../models/loader.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>

static void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

struct Row {
  std::vector<float>   values;
  std::vector<int64_t> ids;
};

static void compare(const Row &actual, const Row &expected) {
  require(actual.ids.size() == expected.ids.size() && !actual.ids.empty(),
    "missing logits");
  std::map<int64_t, float> reference;
  for (size_t i = 0; i < expected.ids.size(); ++i)
    reference[expected.ids[i]] = expected.values[i];
  size_t common = 0;
  double err = 0, den = 0, maximum = 0;
  for (size_t i = 0; i < actual.ids.size(); ++i) {
    require(std::isfinite(actual.values[i]), "nonfinite output");
    const auto it = reference.find(actual.ids[i]);
    if (it == reference.end())
      continue;
    require(std::isfinite(it->second), "nonfinite reference");
    const double difference = actual.values[i] - it->second;
    maximum                 = std::max(maximum, std::abs(difference));
    err += difference * difference;
    den += it->second * it->second;
    ++common;
  }
  const auto relative = std::sqrt(err / std::max(den, 1e-30));
  std::cout << "common=" << common << " rel_l2=" << relative
            << " max_abs=" << maximum << std::endl;
  require(
    common * 100 >= reference.size() * 95 && relative <= .02 && maximum <= .5,
    "multimodal prefix continuation differs from cold");
}

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: test_qwen35_multimodal_prefix CONFIG");
    auto json = nlohmann::json::parse(std::ifstream(argv[1]));
    finer::engine::EngineConfig cfg(json.at("engine"));
    require(cfg.tp.world_size() == 1 && cfg.decode_num_seqs() >= 3
        && cfg.prefill_graph_num_tokens() >= 256 && cfg.n_context >= 280
        && cfg.kv_cache.block_size == 128,
      "requires TP1, B>=3, T>=256, context>=280, block=128");
    require(
      json.contains("model_options"), "requires model_options.vision_canvases");
    auto                        options   = json.at("model_options");
    const std::filesystem::path model_dir = json.at("model").get<std::string>();
    const auto                  hf =
      nlohmann::json::parse(std::ifstream(model_dir / "config.json"));
    require(options.value("vision_canvases", std::vector<int64_t>{})
        == std::vector<int64_t>{256},
      "requires vision_canvases=[256]");
    require(
      hf.at("model_type") == "qwen3_vl" || hf.at("model_type") == "qwen3_5",
      "requires a Qwen3-VL or dense Qwen3.5 checkpoint");
    if (hf.at("model_type") == "qwen3_5")
      require(cfg.kv_cache.gdn_cache_blocks >= 2 * cfg.decode_num_seqs(),
        "requires a GDN snapshot pool");
    auto        runner    = finer::models::load_runner(model_dir, cfg, options);
    const auto &graphs    = runner->graph_infos();
    auto        graph_for = [&](int64_t per_slot) {
      auto it = std::find_if(graphs.begin(), graphs.end(),
               [&](const auto &g) { return g.max_tokens_per_slot == per_slot; });
      require(it != graphs.end(), "missing prefill or decode graph");
      return static_cast<int>(it - graphs.begin());
    };
    const int  prefill_graph = graph_for(0), decode_graph = graph_for(1);
    const auto b = cfg.decode_num_seqs();
    std::vector<int64_t> positions(b);
    std::vector<int>     encoded(b);
    auto                 reset = [&](int sid) {
      runner->reset_slot(sid);
      positions[sid] = 0;
      encoded[sid]   = 0;
    };
    auto clear = [&] {
      for (int sid = 0; sid < b; ++sid)
        reset(sid);
      require(runner->reset_prefix_cache(), "cache reset failed");
    };
    auto admit = [&](int sid, const auto &tokens, const auto &feature) {
      const auto hit =
        runner->admit_request(sid, tokens, {feature}).cache_hint_len;
      positions[sid] = hit;
      encoded[sid]   = 0;
      return hit;
    };
    auto step = [&](int sid, int graph, std::span<const int64_t> tokens) {
      std::vector<finer::engine::SlotStep> slots(b);
      slots[sid] = {positions[sid], tokens};
      require(runner->can_run(graph, slots), "insufficient test KV pages");
      const auto output = runner->step(graph, slots);
      positions[sid] += tokens.size();
      return Row{output.vals[sid], output.indices[sid]};
    };
    auto prefill = [&](int sid, const auto &tokens, const auto &feature,
                     int64_t end) {
      Row output;
      while (positions[sid] < end) {
        auto count =
          std::min(cfg.prefill_graph_num_tokens(), end - positions[sid]);
        if (const auto checkpoint = runner->next_checkpoint(sid))
          if (*checkpoint - positions[sid] <= count)
            count = *checkpoint - positions[sid];
        require(count > 0, "checkpoint stalled prefill");
        if (!encoded[sid] && feature.mm_offset < positions[sid] + count
          && positions[sid] < feature.mm_offset + feature.mm_length) {
          runner->encode_vision({{sid, {0}}});
          ++encoded[sid];
        }
        output = step(sid, prefill_graph,
          std::span<const int64_t>(tokens).subspan(positions[sid], count));
      }
      return output;
    };
    const std::vector<int64_t> decode_token{701};
    for (int64_t offset : {112, 96, 80, 160}) {
      finer::mm::MmFeatureSpec feature;
      feature.identifier     = "intentionally-shared-identifier";
      feature.mm_offset      = offset;
      feature.mm_length      = 64;
      feature.image_grid_thw = {1, 16, 16};
      feature.pixel_shape    = {256, 1536};
      feature.pixel_dtype    = forch::DType::FP32;
      feature.pixel_bytes.resize(256 * 1536 * sizeof(float));
      for (size_t i = 0; i < 256 * 1536; ++i) {
        const float value = float(int(i % 97) - 48) / 48;
        std::memcpy(feature.pixel_bytes.data() + i * sizeof(float), &value,
          sizeof(float));
      }
      auto different = feature;
      std::fill(different.pixel_bytes.begin(), different.pixel_bytes.end(), 0);
      std::vector<int64_t> tokens(273, 100);
      tokens[offset - 1] = hf.at("vision_start_token_id").get<int64_t>();
      std::fill_n(
        tokens.begin() + offset, 64, hf.at("image_token_id").get<int64_t>());
      tokens[offset + 64] = hf.at("vision_end_token_id").get<int64_t>();
      auto cold           = [&](const auto &image) {
        clear();
        require(admit(0, tokens, image) == 0, "cold request hit");
        prefill(0, tokens, image, 128);
        auto prompt = prefill(0, tokens, image, tokens.size());
        require(encoded[0] == 1, "cold vision not encoded");
        auto decode = step(0, decode_graph, decode_token);
        return std::pair{prompt, decode};
      };
      const auto reference = cold(feature), other_reference = cold(different);
      require(reference.first.ids != other_reference.first.ids
          || reference.first.values != other_reference.first.values,
        "different images did not affect model output; vision may be missing");
      clear();
      require(admit(0, tokens, feature) == 0, "seed hit");
      prefill(0, tokens, feature, 128);
      // Drop the seed request's pixels and encoded embeddings. Only published
      // KV pages and GDN snapshots may survive to serve the new request.
      reset(0);
      const auto hit = admit(1, tokens, feature);
      require(hit == 128, "128-token checkpoint miss");
      const auto cached_image_tokens =
        std::clamp(hit - offset, int64_t{0}, feature.mm_length);
      std::cout << "CASE image_offset=" << offset << " checkpoint=" << hit
                << " cached_image_tokens=" << cached_image_tokens
                << " remaining_image_tokens="
                << feature.mm_length - cached_image_tokens
                << " seed_request_released=1" << std::endl;
      compare(prefill(1, tokens, feature, tokens.size()), reference.first);
      require(
        encoded[1] == 1, "image intersecting uncached suffix not encoded");
      compare(step(1, decode_graph, decode_token), reference.second);
      reset(1);
      require(admit(2, tokens, feature) == 256, "post-image checkpoint miss");
      compare(prefill(2, tokens, feature, tokens.size()), reference.first);
      require(encoded[2] == 0, "fully cached image was unnecessarily encoded");
      compare(step(2, decode_graph, decode_token), reference.second);
      reset(2);
      require(admit(2, tokens, different) == offset / 128 * 128,
        "different pixels must reuse only the checkpoint before the image");
      prefill(2, tokens, different, 128);
      compare(
        prefill(2, tokens, different, tokens.size()), other_reference.first);
      compare(step(2, decode_graph, decode_token), other_reference.second);
      std::cout << "PASS image offset=" << offset
                << ": cold, shared checkpoint, MRoPE resume, image isolation\n";
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
