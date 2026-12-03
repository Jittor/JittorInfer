#pragma once

#include <utility>

#include "forch/forch.hpp"
#include "forch/ops.hpp"

namespace forch::op {

// Source storage is part of the input contract, independent of the backend.
enum class InputPlacement { Host, Device };

struct Input : public Base {
  Input(Shape shape, DType dtype, InputPlacement placement)
      : _shape(std::move(shape)), _dtype(dtype), _placement(placement) {}

  void accept(Visitor *visitor, const Tensor &self) const override {
    visitor->visit(this, self);
  }

  Shape shape(const TensorList & /*unused*/ = {}) const override {
    return _shape;
  }

  DType dtype(const TensorList & /*unused*/ = {}) const override {
    return _dtype;
  }

  InputPlacement placement() const {
    return _placement;
  }

private:
  Shape          _shape;
  DType          _dtype;
  InputPlacement _placement;
};

// Host inputs reserve Device staging at load and copy before each run. Device
// inputs borrow caller-owned Device tensors and reserve no staging (e.g.
// cache). Runtime placement must match this declaration. Host shapes must be
// fixed.
inline Tensor create_input(
  Shape shape, DType dtype, InputPlacement placement = InputPlacement::Host) {
  return {{}, std::make_unique<Input>(std::move(shape), dtype, placement)};
}

} // namespace forch::op
