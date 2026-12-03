#pragma once

#include "forch/ops/function.hpp"

namespace forch::op {

struct Gelu : public Function {
  enum class Approximate {
    None,
    Tanh,
  };

  Approximate approximate;

  Gelu(Approximate approximate = Approximate::Tanh)
      : approximate(approximate) {}

  Shape shape(const TensorList &input) const override {
    return input[0].shape();
  }
};

inline auto gelu(Gelu::Approximate approximate = Gelu::Approximate::Tanh) {
  return TensorBuildCurry<1>{std::make_unique<Gelu>(approximate)};
}

} // namespace forch::op
