#pragma once

#include <array>
#include <cstdint>
#include <string>

#include <forch/nn/linear.hpp>
#include <forch/nn/parallel_linear.hpp>

namespace finer::models {

// Checkpoints store separate q_proj, k_proj and v_proj tensors. A Q head
// may pack multiple components, such as Qwen3.5's query and output gate.
class QKVParallelLinear : public forch::nn::Module {
public:
  QKVParallelLinear(int64_t in_features, int64_t q_heads, int64_t kv_heads,
    int64_t head_dim, forch::ProcessGroup group, bool bias, forch::DType dtype,
    int64_t q_components = 1)
      : in_(in_features), q_heads_(q_heads), kv_heads_(kv_heads),
        head_dim_(head_dim), q_components_(q_components), group_(group) {
    const auto size = group_.world_size();
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads || q_heads % size
      || (kv_heads >= size ? kv_heads % size : size % kv_heads))
      throw forch::exception(
        "QKVParallelLinear: incompatible Q/KV heads and TP size");
    if (in_ <= 0 || head_dim_ <= 0 || q_components_ <= 0)
      throw forch::exception(
        "QKVParallelLinear: feature sizes must be positive");

    local_q_  = q_heads / size;
    local_kv_ = kv_heads >= size ? kv_heads / size : 1;
    // When ranks outnumber KV heads, adjacent ranks load the same KV head.
    kv_start_ = kv_heads >= size ? group_.rank_id() * local_kv_
                                 : group_.rank_id() / (size / kv_heads);
    q_proj_   = register_loadable("q_proj",
        forch::nn::Linear(
        in_, local_q_ * head_dim_ * q_components_, bias, dtype));
    k_proj_   = register_loadable(
      "k_proj", forch::nn::Linear(in_, local_kv_ * head_dim_, bias, dtype));
    v_proj_ = register_loadable(
      "v_proj", forch::nn::Linear(in_, local_kv_ * head_dim_, bias, dtype));
  }

  int64_t local_query_heads() const {
    return local_q_;
  }
  int64_t local_key_value_heads() const {
    return local_kv_;
  }

  std::array<forch::Tensor, 3> forward(const forch::Tensor &input) const {
    check(input);
    return {q_proj_->forward(input), k_proj_->forward(input),
      v_proj_->forward(input)};
  }

  /// Keys and values without a query, as a drafter projects the target's
  /// hidden states for context rows it never attends from.
  std::pair<forch::Tensor, forch::Tensor> key_value(
    const forch::Tensor &input) const {
    check(input);
    return {k_proj_->forward(input), v_proj_->forward(input)};
  }

  void load(
    forch::nn::Loader *loader, const std::string &prefix = "") override {
    if (!loader)
      throw forch::exception("QKVParallelLinear: null loader");
    ShardLoader shards(loader, *this, prefix);
    Module::load(&shards, prefix);
  }

private:
  void check(const forch::Tensor &input) const {
    if (input.dim() < 2 || input.shape().back() != in_)
      throw forch::exception(
        "QKVParallelLinear: input must end in in_features");
  }

  struct ShardLoader : forch::nn::Loader {
    ShardLoader(forch::nn::Loader *source, const QKVParallelLinear &layer,
      const std::string &prefix)
        : source(source), layer(layer),
          prefix(prefix.empty() ? "" : prefix + ".") {}

    forch::Tensor load(const std::string &name) override {
      const auto suffix = name.substr(prefix.size());
      const bool q      = suffix == "q_proj.weight" || suffix == "q_proj.bias";
      const bool weight = suffix.ends_with(".weight");
      const auto width  = layer.head_dim_ * (q ? layer.q_components_ : 1);
      const auto heads  = q ? layer.q_heads_ : layer.kv_heads_;
      auto       tensor = source->load(name);
      if (tensor.shape()
        != (weight ? forch::Shape{heads * width, layer.in_}
                   : forch::Shape{heads * width}))
        throw forch::exception(
          "QKVParallelLinear: checkpoint shape mismatch for " + name);
      const auto count = q ? layer.local_q_ : layer.local_kv_;
      const auto start = q ? layer.group_.rank_id() * count : layer.kv_start_;
      return forch::nn::WeightShard::shard(
        tensor, 0, start * width, count * width);
    }

    forch::nn::Loader       *source;
    const QKVParallelLinear &layer;
    std::string              prefix;
  };

  int64_t             in_, q_heads_, kv_heads_, head_dim_, q_components_;
  int64_t             local_q_, local_kv_, kv_start_;
  forch::ProcessGroup group_;
  forch::nn::Linear  *q_proj_, *k_proj_, *v_proj_;
};

} // namespace finer::models
