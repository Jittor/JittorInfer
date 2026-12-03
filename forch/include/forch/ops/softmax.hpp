#pragma once

#include "forch/ops/function.hpp"

namespace forch::op {

struct Softmax : public Function {
  int64_t dim;
  bool    half_to_float;

  Softmax(int64_t dim, bool half_to_float = false)
      : dim(dim), half_to_float(half_to_float) {}

  Shape shape(const TensorList &input) const override {
    if (dim < 0 || dim >= input[0].dim()) {
      throw exception("softmax: dim out of range");
    }

    return input[0].shape();
  }
};

inline auto softmax(int64_t dim, bool half_to_float = false) {
  return TensorBuildCurry<1>{std::make_unique<Softmax>(dim, half_to_float)};
}

} // namespace forch::op