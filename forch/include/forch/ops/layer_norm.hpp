#pragma once

#include "forch/exception.hpp"
#include "forch/ops/function.hpp"

#include <string>

namespace forch::op {

struct LayerNorm : public Function {
  int64_t normalized_shape;
  float   eps;

  LayerNorm(int64_t normalized_shape, float eps = 1e-5)
      : normalized_shape(normalized_shape), eps(eps) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 3) {
      throw exception(
        "layer_norm: requires exactly 3 inputs (x, gamma, beta), got "
        + std::to_string(input.size()));
    }
    if (normalized_shape <= 0) {
      throw exception("layer_norm: normalized_shape must be > 0, got "
        + std::to_string(normalized_shape));
    }
    const auto &x_shape = input[0].shape();
    if (x_shape.empty()) {
      throw exception("layer_norm: input x must have rank >= 1");
    }
    if (x_shape.back() != normalized_shape) {
      throw exception("layer_norm: last dim of x ("
        + std::to_string(x_shape.back()) + ") != normalized_shape ("
        + std::to_string(normalized_shape) + ")");
    }
    const Shape expected_param = {normalized_shape};
    if (input[1].shape() != expected_param) {
      throw exception("layer_norm: gamma shape mismatch, expected {"
        + std::to_string(normalized_shape) + "}");
    }
    if (input[2].shape() != expected_param) {
      throw exception("layer_norm: beta shape mismatch, expected {"
        + std::to_string(normalized_shape) + "}");
    }
    return x_shape;
  }
};

inline auto layer_norm(int64_t normalized_shape, float eps = 1e-5) {
  return TensorBuildCurry<3>{
    std::make_unique<LayerNorm>(normalized_shape, eps)};
}

} // namespace forch::op
