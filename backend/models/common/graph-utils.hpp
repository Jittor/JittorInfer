#pragma once

/// @file graph-utils.hpp
/// @brief Small helpers shared by runners and participants that build graphs.

#include <forch/forch.hpp>
#include <forch/ops/cast.hpp>
#include <forch/ops/function.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace finer::models {

/// Observes each decoder layer's output while a forward is traced. Consumers
/// must read the tensor before the next layer: GE may update the residual
/// buffer in place (see dflash2 project_taps).
using LayerHook = std::function<void(int64_t layer, const forch::Tensor &)>;

/// Graph name of one capacity bucket; unsuffixed when it is the only bucket.
inline std::string bucket_name(
  std::string_view prefix, int64_t value, bool multi) {
  return multi ? std::string(prefix) + "_" + std::to_string(value)
               : std::string(prefix);
}

/// Values nobody reads, only there to force side effects (pool scatters):
/// fold to one output to avoid GE's fixed OutputCopy cost per output.
inline forch::Tensor fold_trackers(
  const forch::TensorList &parts, const std::string &tag) {
  // Trackers may mix FP32 recurrent state and BF16 history.
  forch::Tensor acc = parts[0] | forch::op::cast(forch::DType::FP32);
  for (size_t i = 1; i < parts.size(); ++i)
    acc = forch::op::add(acc, parts[i] | forch::op::cast(forch::DType::FP32));
  return acc.set_name(tag);
}

} // namespace finer::models
