#pragma once

/// @file speculative.hpp
/// @brief Host side of speculative decoding: walking the drafter's
/// candidate scores and verifying a drafted block against target top-k rows.
/// Pure functions of their inputs and the request RNG.
///
/// Target distributions follow sample_logits(): graph top-k, then the
/// request's top_k, temperature and top_p. Temperature 0 is greedy, and
/// both policies then accept the longest prefix matching the target argmax.
///   - strict: sample the target at each row; accept the draft iff it equals
///     the sample. The first mismatching sample is the bonus token.
///   - rejection: accept draft d with probability min(1, p(d)/q(d)), where q
///     is the selector's distribution over the position's candidates; on
///     rejection resample from normalize(max(p - q, 0)).
/// Both emit exactly the target distribution.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

#include "protocol.hpp"
#include "sampling.hpp"

namespace finer::server::speculative {

/// Sparse distribution over vocabulary ids.
struct Distribution {
  std::vector<int64_t> ids;
  std::vector<double>  probs;

  double at(int64_t id) const {
    for (size_t i = 0; i < ids.size(); ++i)
      if (ids[i] == id)
        return probs[i];
    return 0.0;
  }
};

template <class Gen>
int64_t draw(const Distribution &d, Gen &rng) {
  double total = 0.0;
  for (double p : d.probs)
    total += p;
  std::uniform_real_distribution<double> dist(0.0, total);
  const double                           r          = dist(rng);
  double                                 cumulative = 0.0;
  for (size_t i = 0; i < d.probs.size(); ++i) {
    cumulative += d.probs[i];
    if (r <= cumulative && d.probs[i] > 0.0)
      return d.ids[i];
  }
  for (size_t i = d.probs.size(); i-- > 0;)
    if (d.probs[i] > 0.0)
      return d.ids[i];
  return d.ids.back();
}

/// Target distribution of one sorted top-k row, exactly what sample_logits()
/// samples from; empty if min_tokens masking leaves no candidate.
inline Distribution target_distribution(const float *vals,
  const int64_t *indices, int64_t n, const SamplingParams &sp,
  size_t generated_tokens = 0) {
  Distribution out;
  auto candidates = filter_candidates(vals, indices, n, sp, generated_tokens);
  if (candidates.ids.empty())
    return out;
  if (sp.temperature <= 0.0f) {
    out.ids   = {candidates.ids.front()};
    out.probs = {1.0};
    return out;
  }
  const auto kept      = apply_temperature_top_p(candidates, sp);
  float      max_logit = kept.data.front().logit;
  for (const auto &unit : kept.data)
    max_logit = std::max(max_logit, unit.logit);
  double total = 0.0;
  for (const auto &unit : kept.data) {
    out.ids.push_back(unit.token_id);
    out.probs.push_back(std::exp(double(unit.logit - max_logit)));
    total += out.probs.back();
  }
  for (auto &prob : out.probs)
    prob /= total;
  return out;
}

/// Drafted tokens and, for sampled walks, the selector distribution of
/// each position over its candidates.
struct Walk {
  std::vector<int64_t>      tokens;
  std::vector<Distribution> q;
};

/// Walk the pair scores of one slot: position 0 follows the anchor (row 0),
/// position t follows the candidate chosen at t-1. Temperature 0 is greedy;
/// otherwise each position samples softmax(scores / temperature), as the
/// reference selector does (top-p/top-k apply only to the target).
template <class Gen>
Walk walk_candidates(std::span<const int64_t> candidates,
  std::span<const float> scores, int64_t n, int64_t k, float temperature,
  Gen &rng) {
  Walk    walk;
  int64_t previous = 0;
  for (int64_t t = 0; t < n; ++t) {
    const float   *row  = scores.data() + (t * k + previous) * k;
    const int64_t *cand = candidates.data() + t * k;
    int64_t        pick = 0;
    if (temperature <= 0.0f) {
      for (int64_t b = 1; b < k; ++b)
        if (row[b] > row[pick])
          pick = b;
    } else {
      Distribution q;
      float        max_score = row[0];
      for (int64_t b = 1; b < k; ++b)
        max_score = std::max(max_score, row[b]);
      double total = 0.0;
      for (int64_t b = 0; b < k; ++b) {
        q.ids.push_back(cand[b]);
        q.probs.push_back(std::exp(double(row[b] - max_score) / temperature));
        total += q.probs.back();
      }
      for (auto &prob : q.probs)
        prob /= total;
      std::uniform_real_distribution<double> dist(0.0, 1.0);
      const double                           r          = dist(rng);
      double                                 cumulative = 0.0;
      pick                                              = k - 1;
      for (int64_t b = 0; b < k; ++b) {
        cumulative += q.probs[b];
        if (r <= cumulative) {
          pick = b;
          break;
        }
      }
      walk.q.push_back(std::move(q));
    }
    walk.tokens.push_back(cand[pick]);
    previous = pick;
  }
  return walk;
}

/// Accepted drafts followed by one target token.
struct Verdict {
  int64_t              accepted  = 0;
  bool                 exhausted = false;
  std::vector<int64_t> tokens; // accepted drafts + bonus
};

/// rows: N+1 sorted top-k rows of width k for [anchor, d1..dN]; row j is the
/// target distribution of the token after position j.
template <class Gen>
Verdict verify(std::span<const float> vals, std::span<const int64_t> indices,
  int64_t k, std::span<const int64_t> drafts, const Walk &walk,
  const SamplingParams &sp, bool rejection, Gen &rng,
  size_t generated_tokens = 0) {
  const auto n = static_cast<int64_t>(drafts.size());
  Verdict    out;
  auto       row = [&](int64_t j) {
    return target_distribution(vals.data() + j * k, indices.data() + j * k, k,
            sp, generated_tokens + static_cast<size_t>(j));
  };
  for (int64_t j = 0; j <= n; ++j) {
    auto p = row(j);
    if (p.ids.empty()) {
      out.exhausted = true;
      break;
    }
    if (j == n) {
      out.tokens.push_back(draw(p, rng));
      break;
    }
    const auto draft = drafts[j];
    if (!rejection || sp.temperature <= 0.0f || walk.q.empty()) {
      const auto token = draw(p, rng);
      out.tokens.push_back(token);
      if (token != draft)
        break;
      ++out.accepted;
      continue;
    }
    const auto                            &q  = walk.q[j];
    const double                           pd = p.at(draft), qd = q.at(draft);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    if (dist(rng) * qd < pd) {
      out.tokens.push_back(draft);
      ++out.accepted;
      continue;
    }
    Distribution residual = p;
    double       total    = 0.0;
    for (size_t i = 0; i < residual.ids.size(); ++i) {
      residual.probs[i] =
        std::max(0.0, residual.probs[i] - q.at(residual.ids[i]));
      total += residual.probs[i];
    }
    out.tokens.push_back(draw(total > 0.0 ? residual : p, rng));
    break;
  }
  return out;
}

} // namespace finer::server::speculative
