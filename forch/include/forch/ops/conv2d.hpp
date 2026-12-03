#pragma once

#include "forch/exception.hpp"
#include "forch/ops/function.hpp"

#include <string>

namespace forch::op {

struct Conv2d : public Function {
  int64_t in_channels;
  int64_t out_channels;
  int64_t kernel_size;
  int64_t stride;
  int64_t padding;
  bool    has_bias;

  Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel_size,
    int64_t stride = 1, int64_t padding = 0, bool has_bias = true)
      : in_channels(in_channels), out_channels(out_channels),
        kernel_size(kernel_size), stride(stride), padding(padding),
        has_bias(has_bias) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() < 2) {
      throw exception("conv2d: requires at least 2 inputs (weight, input), got "
        + std::to_string(input.size()));
    }
    if (stride <= 0) {
      throw exception(
        "conv2d: stride must be > 0, got " + std::to_string(stride));
    }
    if (kernel_size <= 0) {
      throw exception(
        "conv2d: kernel_size must be > 0, got " + std::to_string(kernel_size));
    }
    if (padding < 0) {
      throw exception(
        "conv2d: padding must be >= 0, got " + std::to_string(padding));
    }

    const Shape expected_weight = {
      out_channels, in_channels, kernel_size, kernel_size};
    if (input[0].shape() != expected_weight) {
      throw exception("conv2d: weight shape mismatch, expected {"
        + std::to_string(out_channels) + "," + std::to_string(in_channels) + ","
        + std::to_string(kernel_size) + "," + std::to_string(kernel_size)
        + "}");
    }

    const auto &img_shape = input[1].shape();
    if (img_shape.size() != 3 && img_shape.size() != 4) {
      throw exception("conv2d: input must be 3D (C,H,W) or 4D (N,C,H,W)");
    }
    const bool has_batch = (img_shape.size() == 4);
    int64_t    H_in      = has_batch ? img_shape[2] : img_shape[1];
    int64_t    W_in      = has_batch ? img_shape[3] : img_shape[2];

    int64_t H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int64_t W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    if (has_batch) {
      return {img_shape[0], out_channels, H_out, W_out};
    }
    return {out_channels, H_out, W_out};
  }
};

inline auto conv2d(int64_t in_channels, int64_t out_channels,
  int64_t kernel_size, int64_t stride = 1, int64_t padding = 0,
  bool has_bias = true) {
  return TensorBuildCurry<3>{std::make_unique<Conv2d>(
    in_channels, out_channels, kernel_size, stride, padding, has_bias)};
}

} // namespace forch::op
