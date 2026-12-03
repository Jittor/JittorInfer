#pragma once

/// @file sampling.hpp
/// @brief Host-side sampling over graph TopK rows, shared by plain decoding
/// and speculative verification so both see the same target distribution.

#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "../engine/sampler/default.hpp"
#include "protocol.hpp"

namespace finer::server {

/// Request-level candidates of one row: min_tokens masking, then the request's
/// top_k (1 for greedy). Temperature and top_p apply afterwards.
struct Candidates {
  std::vector<float>   logits;
  std::vector<int64_t> ids;
};

/// `vals` / `indices` are one sorted graph TopK row; returns vocab token IDs
/// (from `indices`), never positions in `vals`.
inline Candidates filter_candidates(const float *vals, const int64_t *indices,
  int64_t n, const SamplingParams &sp, size_t generated_tokens) {
  // Mask before truncating to top_k so a withheld EOS cannot consume the only
  // candidate of a greedy or top_k=1 request.
  const int64_t k = sp.temperature <= 0.0f ? 1
    : sp.top_k > 0                         ? std::min(n, sp.top_k)
                                           : n;
  Candidates    out;
  out.logits.reserve(static_cast<size_t>(std::max<int64_t>(k, 0)));
  out.ids.reserve(static_cast<size_t>(std::max<int64_t>(k, 0)));
  for (int64_t i = 0; i < n && static_cast<int64_t>(out.ids.size()) < k; ++i) {
    if (sp.withheld_by_min_tokens(indices[i], generated_tokens))
      continue;
    out.logits.push_back(vals[i]);
    out.ids.push_back(indices[i]);
  }
  return out;
}

/// Temperature + top_p over already filtered candidates (sorted, nonempty).
inline sampler::Logits apply_temperature_top_p(
  Candidates &candidates, const SamplingParams &sp) {
  sampler::Default::Param p;
  p.temperature = sp.temperature;
  p.top_p       = sp.top_p;
  p.top_k       = 0; // filter_candidates already truncated
  return sampler::Default(p).sample(
    sampler::Logits(std::span<float>(candidates.logits),
      std::span<const int64_t>(candidates.ids)));
}

/// Samples one row; nullopt when min_tokens masking leaves no candidate.
inline std::optional<int64_t> sample_logits(const float *vals,
  const int64_t *indices, int64_t n, const SamplingParams &sp,
  std::mt19937_64 &rng, size_t generated_tokens) {
  auto candidates = filter_candidates(vals, indices, n, sp, generated_tokens);
  if (candidates.ids.empty())
    return std::nullopt;
  if (sp.temperature <= 0.0f)
    return candidates.ids.front();
  return sampler::random_sample(apply_temperature_top_p(candidates, sp), rng);
}

} // namespace finer::server
