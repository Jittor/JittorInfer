#pragma once

#include "forch/exception.hpp"
#include "forch/ops/multi_output.hpp"

#include <memory>
#include <ostream>
#include <string>

namespace forch::op {

struct DynamicBlockQuantNode : public MultiOutputBase {
  int64_t     row_block_size;
  int64_t     col_block_size;
  DType       dst_dtype;
  float       min_scale;
  std::string round_mode;
  float       dst_type_max;

  DynamicBlockQuantNode(int64_t row_block_size, int64_t col_block_size,
    DType dst_dtype, float min_scale, std::string round_mode,
    float dst_type_max)
      : row_block_size(row_block_size), col_block_size(col_block_size),
        dst_dtype(dst_dtype), min_scale(min_scale),
        round_mode(std::move(round_mode)), dst_type_max(dst_type_max) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 1) {
      throw exception("dynamic_block_quant: expects 1 input");
    }
    const auto &x_shape = input[0].shape();
    if (x_shape.size() < 2) {
      throw exception("dynamic_block_quant: input must be at least 2D");
    }
    if (index == 0) {
      return x_shape;
    }
    auto scale_shape = x_shape;
    const size_t r = scale_shape.size();
    if (row_block_size <= 0 || col_block_size <= 0) {
      throw exception("dynamic_block_quant: block sizes must be positive");
    }
    if (scale_shape[r - 2] % row_block_size != 0
      || scale_shape[r - 1] % col_block_size != 0) {
      throw exception(
        "dynamic_block_quant: last two dims must be divisible by block sizes");
    }
    scale_shape[r - 2] /= row_block_size;
    scale_shape[r - 1] /= col_block_size;
    return scale_shape;
  }

  DType dtype(const TensorList & /*input*/, size_t index) const override {
    return index == 0 ? dst_dtype : DType::FP32;
  }

  void dump(std::ostream &os) const override {
    os << "DynamicBlockQuantNode(row_block=" << row_block_size
       << ", col_block=" << col_block_size << ')';
  }
};

struct DynamicBlockQuantOutputs {
  Tensor y;
  Tensor scale;
};

struct DynamicBlockQuantBuilder {
  int64_t     row_block_size = 1;
  int64_t     col_block_size = 128;
  DType       dst_dtype      = DType::FP8_E4M3;
  float       min_scale      = 0.0F;
  std::string round_mode     = "rint";
  float       dst_type_max   = 0.0F;

  DynamicBlockQuantOutputs operator()(const Tensor &x) const {
    auto node = std::make_shared<DynamicBlockQuantNode>(row_block_size,
      col_block_size, dst_dtype, min_scale, round_mode, dst_type_max);
    TensorList inputs{x};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline DynamicBlockQuantBuilder dynamic_block_quant(
  int64_t row_block_size = 1, int64_t col_block_size = 128,
  DType dst_dtype = DType::FP8_E4M3, float min_scale = 0.0F,
  std::string round_mode = "rint", float dst_type_max = 0.0F) {
  return {row_block_size, col_block_size, dst_dtype, min_scale,
    std::move(round_mode), dst_type_max};
}

} // namespace forch::op
