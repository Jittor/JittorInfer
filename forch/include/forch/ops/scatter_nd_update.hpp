#pragma once

#include "forch/ops/function.hpp"

namespace forch::op {

// In-place assignment to the indexed slices of var. For indices [..., K],
// updates has shape [..., var.shape[K:]]. Callers supply distinct, in-range
// indices; ordering for duplicate indices is not defined.
struct ScatterNdUpdate : Function {
  Shape shape(const TensorList &inputs) const override {
    if (inputs.size() != 3)
      throw exception("scatter_nd_update: requires var, indices, updates");
    const auto &var = inputs[0].shape(), &indices = inputs[1].shape();
    if (indices.size() < 2 || indices.back() < 1
      || indices.back() > static_cast<int64_t>(var.size()))
      throw exception("scatter_nd_update: invalid index depth");
    Shape expected(indices.begin(), indices.end() - 1);
    expected.insert(expected.end(), var.begin() + indices.back(), var.end());
    if (inputs[2].shape() != expected)
      throw exception("scatter_nd_update: updates shape mismatch");
    return var;
  }
  DType dtype(const TensorList &inputs) const override {
    if (inputs.size() != 3)
      throw exception("scatter_nd_update: requires var, indices, updates");
    if (inputs[1].dtype() != DType::INT32 && inputs[1].dtype() != DType::INT64)
      throw exception("scatter_nd_update: indices must be INT32 or INT64");
    if (inputs[0].dtype() != inputs[2].dtype())
      throw exception("scatter_nd_update: var and updates dtype mismatch");
    return inputs[0].dtype();
  }
};

inline auto scatter_nd_update() {
  return TensorBuildCurry<3>{std::make_unique<ScatterNdUpdate>()};
}

} // namespace forch::op
