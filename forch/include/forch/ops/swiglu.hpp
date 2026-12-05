#pragma once

#include "forch/exception.hpp"
#include "forch/ops/function.hpp"

#include <cstdint>
#include <ostream>

namespace forch::op {

/**
 * Fused SwiGLU activation: splits input along `dim` into [gate, up] of equal
 * size and computes silu(gate) * up in a single AI Core kernel.
 */
struct SwiGlu : public Function {
  int64_t dim = -1;

  explicit SwiGlu(int64_t dim_ = -1) : dim(dim_) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 1) {
      throw exception("swiglu: expected 1 input");
    }
    auto    s    = input[0].shape();
    int64_t axis = dim < 0 ? static_cast<int64_t>(s.size()) + dim : dim;
    if (axis < 0 || axis >= static_cast<int64_t>(s.size())) {
      throw exception("swiglu: dim out of range");
    }
    if (s[axis] <= 0 || s[axis] % 2 != 0) {
      throw exception("swiglu: split dimension must be positive and even");
    }
    s[axis] /= 2;
    return s;
  }

  DType dtype(const TensorList &input) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "SwiGlu(dim=" << dim << ')';
  }
};

inline auto swiglu(int64_t dim = -1) {
  return TensorBuildCurry<1>{std::make_unique<SwiGlu>(dim)};
}

} // namespace forch::op
