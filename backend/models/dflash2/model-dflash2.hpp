#pragma once

/// @file model-dflash2.hpp
/// @brief DFlash2 block drafter (z-lab/dflash `DFlash2DraftModel`).
///
/// The drafter has no embedding or LM head: it reuses the target's. Its
/// attention keys come from two sources that share one KV pool per layer:
///   - context: target hidden states of committed tokens at the
///     target_layer_ids, concatenated, projected by fc and hidden_norm, then
///     each layer's k/v projection. They depend only on the target, so the
///     target graphs write them (write_context) at the target's own rows.
///   - noise: the verified block [anchor, mask * N], written by the draft
///     graph at the next N+1 rows. Verification overwrites those rows.
/// Every noise query sees all context before the block and the whole block
/// (non-causal), bounded by the sliding window.
///
/// Two-tap grouped dynamic convolutions wrap each attention and MLP
/// sublayer: row t mixes rows t and t-1 of the same block with a learned
/// base kernel plus a correction computed from the sublayer input. The
/// anchor row reads zero as its predecessor.
///
/// The candidate selector scores adjacent candidate pairs in the graph:
/// S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>, with U the drafter's logit
/// of top-k candidate b; the host walks a path through the scores.
///
/// TP follows the target: attention uses QKV/Row parallel linears and the
/// MLP column/row parallel linears; every other linear is column parallel
/// with its output gathered. Codebooks and base kernels are replicated.

#include "../../cache/full-attention.hpp"
#include "../../engine/config.hpp"
#include "../common/attention/attention.hpp"
#include "../common/lm-head.hpp"
#include "../common/mlp.hpp"
#include "../common/norm.hpp"
#include "../common/qkv-parallel-linear.hpp"
#include "../common/rope.hpp"
#include "config-dflash2.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <forch/forch.hpp>
#include <forch/nn/module.hpp>
#include <forch/nn/parallel_linear.hpp>
#include <forch/nn/parameter.hpp>
#include <forch/ops/batched_mat_mul.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/collective.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/function.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/mat_mul.hpp>
#include <forch/ops/permute.hpp>
#include <forch/ops/repeat.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/rotary_position_embedding.hpp>
#include <forch/ops/slice.hpp>

namespace finer::models::dflash2 {

using forch::op::Slice;

/// Column-parallel output [T, local] -> full [T, world * local].
inline forch::Tensor gather_columns(
  const forch::Tensor &x, const forch::ProcessGroup &group) {
  const auto world = group.world_size();
  if (world == 1)
    return x;
  const auto rows = x.shape()[0], local = x.shape()[1];
  return forch::op::all_gather(x, group)
    | forch::op::reshape({world, rows, local}) | forch::op::permute({1, 0, 2})
    | forch::op::reshape({rows, world * local});
}

// Keeps the checkpoint key of the wrapped linear (no child key, as with
// QKVParallelLinear).
struct GatheredLinear : public forch::nn::Module {
  forch::nn::ColumnParallelLinear linear;
  forch::ProcessGroup             group;

  GatheredLinear(int64_t in, int64_t out, const forch::ProcessGroup &group)
      : linear(in, out, group, false, forch::DType::BF16), group(group) {}
  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    linear.load(loader, prefix);
  }
  forch::Tensor forward(const forch::Tensor &x) const {
    return gather_columns(linear.forward(x), group);
  }
};

/// Two-tap grouped dynamic causal convolution over slot-ordered blocks.
struct GroupedDynamicConv : public forch::nn::Module {
  int64_t                          hidden, kernel, group_size, groups;
  forch::nn::Parameter            *base_kernel; // [2, K, H]
  forch::nn::ColumnParallelLinear *kernel_projection;
  forch::ProcessGroup              tp;

  GroupedDynamicConv(const DFlash2Config &c, const forch::ProcessGroup &tp)
      : hidden(c.hidden_size), kernel(c.conv_kernel_size),
        group_size(c.conv_group_size), groups(c.conv_groups()), tp(tp) {
    base_kernel       = register_loadable("base_kernel",
            forch::nn::Parameter({2, kernel, hidden}, forch::DType::BF16));
    kernel_projection = register_loadable("kernel_projection",
      forch::nn::ColumnParallelLinear(
        hidden, 2 * kernel * groups, tp, false, forch::DType::BF16));
  }

  /// Returns the convolved input and the kernel correction of finish().
  std::pair<forch::Tensor, forch::Tensor> prepare(
    const forch::Tensor &x, int64_t width) const {
    const auto rows    = x.shape()[0];
    auto       dynamic = gather_columns(kernel_projection->forward(x), tp)
      | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({rows, 2, kernel * groups});
    auto part = [&](int64_t i) {
      return dynamic
        | forch::op::slice({Slice::IntervalAll{}, Slice::Interval{i, i + 1},
          Slice::IntervalAll{}})
        | forch::op::reshape({rows, kernel, groups});
    };
    return {convolve(x, part(0), 0, width), part(1)};
  }
  forch::Tensor finish(
    const forch::Tensor &x, const forch::Tensor &dynamic, int64_t width) const {
    return convolve(x, dynamic, 1, width);
  }

private:
  // out_t = sum_o (base[o] + dynamic_t[o]) * x_{t-o}, zero before the block.
  forch::Tensor convolve(const forch::Tensor &x, const forch::Tensor &dynamic,
    int64_t which, int64_t width) const {
    const auto rows = x.shape()[0], blocks = rows / width;
    auto       values = x | forch::op::cast(forch::DType::FP32)
      | forch::op::reshape({blocks, width, groups, group_size});
    auto base = base_kernel->get() | forch::op::cast(forch::DType::FP32);
    std::optional<forch::Tensor> out;
    for (int64_t offset = 0; offset < kernel && offset < width; ++offset) {
      auto shifted = values;
      if (offset) {
        auto zeros = forch::op::load_from_vector(
          std::vector<float>(
            static_cast<size_t>(blocks * offset * groups * group_size), 0.0F),
          {blocks, offset, groups, group_size});
        shifted = forch::op::cat(1)(zeros,
          values
            | forch::op::slice(
              {Slice::IntervalAll{}, Slice::Interval{0, width - offset},
                Slice::IntervalAll{}, Slice::IntervalAll{}}));
      }
      auto fixed = base
        | forch::op::slice({Slice::Interval{which, which + 1},
          Slice::Interval{offset, offset + 1}, Slice::IntervalAll{}})
        | forch::op::reshape({1, 1, groups, group_size});
      auto correction = dynamic
        | forch::op::slice({Slice::IntervalAll{},
          Slice::Interval{offset, offset + 1}, Slice::IntervalAll{}})
        | forch::op::reshape({blocks, width, groups, 1});
      auto term = forch::op::mul(shifted, forch::op::add(fixed, correction));
      out       = out ? forch::op::add(*out, term) : term;
    }
    return *out | forch::op::reshape({rows, hidden})
      | forch::op::cast(x.dtype());
  }
};

/// Standard Qwen3 RoPE over the full head dimension, [T, D] cos/sin.
inline std::pair<forch::Tensor, forch::Tensor> rope_tables(
  const forch::Tensor &positions, int64_t head_dim, float theta) {
  std::vector<float> inv(static_cast<size_t>(head_dim / 2));
  for (size_t i = 0; i < inv.size(); ++i)
    inv[i] = 1.0F
      / std::pow(
        theta, static_cast<float>(i * 2) / static_cast<float>(head_dim));
  auto freq = forch::op::load_from_vector(std::move(inv), {1, head_dim / 2});
  auto p    = positions | forch::op::cast(forch::DType::FP32)
    | forch::op::reshape({positions.shape()[0], 1});
  auto emb = forch::op::mat_mul()(p, freq) | forch::op::repeat({1, 2});
  return {emb | forch::op::cos | forch::op::cast(forch::DType::BF16),
    emb | forch::op::sin | forch::op::cast(forch::DType::BF16)};
}

struct DFlash2Attention : public forch::nn::Module {
  int64_t head_dim, num_heads, num_key_value_heads;
  float   scaling;
  bool    fuse_rope;

  QKVParallelLinear             qkv_proj;
  forch::nn::RowParallelLinear *o_proj;
  RMSNorm                      *q_norm;
  RMSNorm                      *k_norm;

  DFlash2Attention(const DFlash2Config &c, const engine::EngineConfig &engine)
      : head_dim(c.head_dim),
        scaling(1.0F / std::sqrt(static_cast<float>(c.head_dim))),
        fuse_rope(engine.optimization.fuse_rope),
        qkv_proj(c.hidden_size, c.num_attention_heads, c.num_key_value_heads,
          c.head_dim, engine.tp, c.attention_bias, forch::DType::BF16) {
    num_heads           = qkv_proj.local_query_heads();
    num_key_value_heads = qkv_proj.local_key_value_heads();
    o_proj              = register_loadable("o_proj",
                   forch::nn::RowParallelLinear(c.num_attention_heads * c.head_dim,
                     c.hidden_size, engine.tp, c.attention_bias, forch::DType::BF16));
    q_norm              = register_loadable(
      "q_norm", RMSNorm(c.head_dim, c.rms_norm_eps, forch::DType::BF16));
    k_norm = register_loadable(
      "k_norm", RMSNorm(c.head_dim, c.rms_norm_eps, forch::DType::BF16));
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    Module::load(loader, prefix);
    qkv_proj.load(loader, prefix);
  }

  forch::Tensor rope(const forch::Tensor          &x,
    const std::pair<forch::Tensor, forch::Tensor> &table) const {
    const auto rows = x.shape()[0];
    auto       cos  = table.first | forch::op::reshape({rows, 1, head_dim});
    auto       sin  = table.second | forch::op::reshape({rows, 1, head_dim});
    if (fuse_rope)
      return forch::op::rotary_position_embedding(
        forch::op::RotaryPositionEmbedding::Mode::Half)(x, cos, sin);
    return apply_rope_half(x, cos, sin);
  }

  /// Keys/values of context rows; returns the updated pools.
  std::pair<forch::Tensor, forch::Tensor> write_context(
    const forch::Tensor                           &context,
    const std::pair<forch::Tensor, forch::Tensor> &table,
    cache::FullAttentionCache &kv, const cache::AttentionInputs &in) const {
    const auto rows     = context.shape()[0];
    auto [k_raw, v_raw] = qkv_proj.key_value(context);
    auto k = k_raw | forch::op::reshape({rows, num_key_value_heads, head_dim})
      | *k_norm;
    auto v = v_raw | forch::op::reshape({rows, num_key_value_heads, head_dim});
    return kv.update(rope(k, table), v, in);
  }

  forch::Tensor forward(const forch::Tensor       &x,
    const std::pair<forch::Tensor, forch::Tensor> &table,
    cache::FullAttentionCache &kv, cache::AttentionType type,
    const cache::AttentionInputs &in) const {
    const auto rows            = x.shape()[0];
    auto [q_raw, k_raw, v_raw] = qkv_proj.forward(x);
    auto q = q_raw | forch::op::reshape({rows, num_heads, head_dim}) | *q_norm;
    auto k = k_raw | forch::op::reshape({rows, num_key_value_heads, head_dim})
      | *k_norm;
    auto v = v_raw | forch::op::reshape({rows, num_key_value_heads, head_dim});
    auto [keys, values] = kv.update(rope(k, table), v, in);
    auto out = full_attention(type, in, rope(q, table), keys, values, scaling);
    return out | forch::op::reshape({rows, num_heads * head_dim}) | *o_proj;
  }
};

struct DFlash2Layer : public forch::nn::Module {
  DFlash2Attention   *self_attn;
  MLP                *mlp;
  RMSNorm            *input_layernorm;
  RMSNorm            *post_attention_layernorm;
  GroupedDynamicConv *attention_conv;
  GroupedDynamicConv *mlp_conv;

  DFlash2Layer(const DFlash2Config &c, const engine::EngineConfig &engine) {
    self_attn = register_loadable("self_attn", DFlash2Attention(c, engine));
    mlp       = register_loadable("mlp",
            MLP(c.hidden_size, c.intermediate_size, engine.tp, forch::DType::BF16));
    input_layernorm          = register_loadable("input_layernorm",
               RMSNorm(c.hidden_size, c.rms_norm_eps, forch::DType::BF16));
    post_attention_layernorm = register_loadable("post_attention_layernorm",
      RMSNorm(c.hidden_size, c.rms_norm_eps, forch::DType::BF16));
    attention_conv =
      register_loadable("attention_conv", GroupedDynamicConv(c, engine.tp));
    mlp_conv = register_loadable("mlp_conv", GroupedDynamicConv(c, engine.tp));
  }

  forch::Tensor forward(const forch::Tensor       &hidden,
    const std::pair<forch::Tensor, forch::Tensor> &table,
    cache::FullAttentionCache &kv, cache::AttentionType type,
    const cache::AttentionInputs &in, int64_t width) const {
    auto [x, attn_kernel] =
      attention_conv->prepare(input_layernorm->forward(hidden), width);
    x = self_attn->forward(x, table, kv, type, in);
    x = forch::op::add(hidden, attention_conv->finish(x, attn_kernel, width));
    auto [y, mlp_kernel] =
      mlp_conv->prepare(post_attention_layernorm->forward(x), width);
    y = mlp_conv->finish(mlp->forward(y), mlp_kernel, width);
    return forch::op::add(x, y);
  }
};

struct CandidateSelector : public forch::nn::Module {
  forch::nn::Parameter *predecessor_codebook; // [V, r]
  forch::nn::Parameter *successor_codebook;   // [V, r]
  GatheredLinear       *hidden_projection;

  CandidateSelector(const DFlash2Config &c, const forch::ProcessGroup &tp) {
    predecessor_codebook = register_loadable("predecessor_codebook",
      forch::nn::Parameter(
        {c.vocab_size, c.selector_rank}, forch::DType::BF16));
    successor_codebook   = register_loadable("successor_codebook",
        forch::nn::Parameter(
        {c.vocab_size, c.selector_rank}, forch::DType::BF16));
    hidden_projection    = register_loadable(
      "hidden_projection", GatheredLinear(c.hidden_size, c.selector_rank, tp));
  }
};

/// Pair scores [B*N, K, K] (FP32) and candidates [B*N, K] (INT64).
struct DraftScores {
  forch::Tensor scores;
  forch::Tensor candidates;
};

struct DFlash2Model : public forch::nn::Module {
  DFlash2Config                        config;
  forch::nn::ModuleList<DFlash2Layer> *layers;
  RMSNorm                             *norm;
  RMSNorm                             *hidden_norm;
  GatheredLinear                      *fc;
  CandidateSelector                   *candidate_selector;

  DFlash2Model(const DFlash2Config &c, const engine::EngineConfig &engine)
      : config(c) {
    std::vector<std::unique_ptr<DFlash2Layer>> list;
    for (int64_t i = 0; i < c.num_hidden_layers; ++i)
      list.push_back(std::make_unique<DFlash2Layer>(c, engine));
    layers = register_loadable(
      "layers", forch::nn::ModuleList<DFlash2Layer>(std::move(list)));
    norm = register_loadable(
      "norm", RMSNorm(c.hidden_size, c.rms_norm_eps, forch::DType::BF16));
    hidden_norm = register_loadable("hidden_norm",
      RMSNorm(c.hidden_size, c.rms_norm_eps, forch::DType::BF16));
    fc          = register_loadable("fc",
               GatheredLinear(
        static_cast<int64_t>(c.target_layer_ids.size()) * c.hidden_size,
        c.hidden_size, engine.tp));
    candidate_selector =
      register_loadable("candidate_selector", CandidateSelector(c, engine.tp));
  }

  /// fc over the concatenated target hidden states, computed per tap
  /// (fc(cat(h_i)) = sum_i h_i W_i^T). GE fuses each residual add into an
  /// in-place AddRmsNorm that overwrites the residual buffer at the next
  /// layer, and does not order reads that cross its graph partitions before
  /// that write: a tap kept alive until a later concat reads a later layer's
  /// values. A tap consumed by its own matmul is read before the overwrite.
  forch::Tensor project_taps(const std::vector<forch::Tensor> &taps) const {
    if (taps.size() != config.target_layer_ids.size())
      throw forch::exception("dflash2: tap count mismatch");
    const auto                   h = config.hidden_size;
    std::optional<forch::Tensor> acc;
    for (size_t i = 0; i < taps.size(); ++i) {
      const auto first  = static_cast<int64_t>(i) * h;
      auto       weight = fc->linear.weight()
        | forch::op::slice(
          {Slice::IntervalAll{}, Slice::Interval{first, first + h}});
      auto part = forch::op::mat_mul(false, true)(taps[i], weight)
        | forch::op::cast(forch::DType::FP32);
      acc = acc ? forch::op::add(*acc, part) : part;
    }
    return gather_columns(
      *acc | forch::op::cast(forch::DType::BF16), fc->group);
  }

  /// Context keys/values of rows whose target hidden states at
  /// target_layer_ids are concatenated in features [T, L * H]. Appends one
  /// tracker per written pool: the scatters only run if they reach a graph
  /// output.
  void write_context(const forch::Tensor &features,
    const forch::Tensor &positions, const cache::AttentionInputs &in,
    const std::vector<cache::FullAttentionCache *> &caches,
    forch::TensorList                              &trackers) const {
    write_projected(fc->forward(features), positions, in, caches, trackers);
  }
  /// Same, from the target's per-layer taps (see project_taps).
  void write_context(const std::vector<forch::Tensor> &taps,
    const forch::Tensor &positions, const cache::AttentionInputs &in,
    const std::vector<cache::FullAttentionCache *> &caches,
    forch::TensorList                              &trackers) const {
    write_projected(project_taps(taps), positions, in, caches, trackers);
  }

  void write_projected(const forch::Tensor &projected,
    const forch::Tensor &positions, const cache::AttentionInputs &in,
    const std::vector<cache::FullAttentionCache *> &caches,
    forch::TensorList                              &trackers) const {
    auto context = hidden_norm->forward(projected);
    auto table   = rope_tables(positions, config.head_dim, config.rope_theta);
    for (size_t i = 0; i < layers->size(); ++i) {
      auto [k, v] =
        (*layers)[i]->self_attn->write_context(context, table, *caches[i], in);
      for (const auto &pool : {k, v})
        trackers.push_back(pool
          | forch::op::slice({Slice::Interval{0, 1}, Slice::Interval{0, 1},
            Slice::Interval{0, 1}})
          | forch::op::reshape({1, 1}));
    }
  }

  /// Draft one slot-ordered block per slot. ids [B*W] hold [anchor, mask..];
  /// embeddings are the target's for those ids.
  DraftScores propose(const forch::Tensor &ids, const forch::Tensor &embeddings,
    const forch::Tensor &positions, cache::AttentionType type,
    const cache::AttentionInputs                   &in,
    const std::vector<cache::FullAttentionCache *> &caches, int64_t width,
    const VocabParallelLMHead &head) const {
    const auto rows = ids.shape()[0], blocks = rows / width, n = width - 1;
    const auto k = config.selector_top_k, r = config.selector_rank;
    auto table  = rope_tables(positions, config.head_dim, config.rope_theta);
    auto hidden = embeddings;
    for (size_t i = 0; i < layers->size(); ++i)
      hidden =
        (*layers)[i]->forward(hidden, table, *caches[i], type, in, width);
    hidden = norm->forward(hidden)
      | forch::op::reshape({blocks, width, config.hidden_size})
      | forch::op::slice(
        {Slice::IntervalAll{}, Slice::Interval{1, width}, Slice::IntervalAll{}})
      | forch::op::reshape({blocks * n, config.hidden_size});

    auto top        = head.forward(hidden, k);
    auto unary      = top.values | forch::op::cast(forch::DType::FP32);
    auto candidates = top.indices.dtype() == forch::DType::INT64
      ? top.indices
      : top.indices | forch::op::cast(forch::DType::INT64);
    auto context    = candidate_selector->hidden_projection->forward(hidden)
      | forch::op::reshape({blocks * n, 1, r});

    // Predecessors: the anchor for position 0, else the previous position's
    // candidates (all K anchors are identical; the host reads row 0).
    auto anchors = ids | forch::op::reshape({blocks, width})
      | forch::op::slice({Slice::IntervalAll{}, Slice::Interval{0, 1}})
      | forch::op::reshape({blocks, 1, 1}) | forch::op::repeat({1, 1, k});
    auto previous = anchors;
    if (n > 1)
      previous = forch::op::cat(1)(anchors,
        candidates | forch::op::reshape({blocks, n, k})
          | forch::op::slice({Slice::IntervalAll{}, Slice::Interval{0, n - 1},
            Slice::IntervalAll{}}));
    auto lookup = [&](
                    const forch::nn::Parameter *book, const forch::Tensor &x) {
      return forch::op::index_select(0)(
               book->get(), x | forch::op::reshape({blocks * n * k}))
        | forch::op::reshape({blocks * n, k, r});
    };
    auto pred = forch::op::mul(
      lookup(candidate_selector->predecessor_codebook, previous), context);
    auto succ  = lookup(candidate_selector->successor_codebook, candidates);
    auto pairs = forch::op::batched_mat_mul(false, true)(pred, succ)
      | forch::op::cast(forch::DType::FP32);
    auto scores =
      forch::op::add(pairs, unary | forch::op::reshape({blocks * n, 1, k}));
    return {scores, candidates};
  }
};

} // namespace finer::models::dflash2
