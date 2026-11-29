#pragma once

#include "forch/exception.hpp"
#include "forch/ops/function.hpp"

#include <cstdint>

namespace forch::op {

inline constexpr int64_t encode_quant_group_size(
  int64_t m_block, int64_t n_block, int64_t k_block) {
  return (m_block << 32) | (n_block << 16) | k_block;
}

inline constexpr int64_t kGroupSizeBlock128 =
  encode_quant_group_size(1, 128, 128);
inline constexpr int64_t kGroupSizeMxFp8 = encode_quant_group_size(1, 1, 32);

struct QuantMatMul : public Function {
  DType   out_dtype;
  bool    transpose_x1;
  bool    transpose_x2;
  int64_t group_size;

  QuantMatMul(DType out_dtype, bool transpose_x1, bool transpose_x2,
    int64_t group_size)
      : out_dtype(out_dtype), transpose_x1(transpose_x1),
        transpose_x2(transpose_x2), group_size(group_size) {}

  Shape shape(const TensorList &input) const override {
    if (input.size() != 4 && input.size() != 5) {
      throw exception("quant_mat_mul: expects 4 or 5 inputs "
                      "(x1, x2, x1_scale, x2_scale[, bias])");
    }
    auto shape_a = input[0].shape();
    auto shape_b = input[1].shape();
    if (shape_a.size() != 2 || shape_b.size() != 2) {
      throw exception("quant_mat_mul: x1 and x2 must be 2D");
    }
    if (transpose_x1) {
      std::swap(shape_a[0], shape_a[1]);
    }
    if (transpose_x2) {
      std::swap(shape_b[0], shape_b[1]);
    }
    if (shape_a[1] != shape_b[0]) {
      throw exception(
        "quant_mat_mul: inner dimensions must match after transpose");
    }
    return {shape_a[0], shape_b[1]};
  }

  DType dtype(const TensorList & /*input*/) const override {
    return out_dtype;
  }
};

inline Tensor quant_mat_mul(const Tensor &x1, const Tensor &x2,
  const Tensor &x1_scale, const Tensor &x2_scale,
  DType out_dtype = DType::BF16, bool transpose_x1 = false,
  bool transpose_x2 = true, int64_t group_size = kGroupSizeBlock128) {
  return Tensor({x1, x2, x1_scale, x2_scale},
    std::make_unique<QuantMatMul>(
      out_dtype, transpose_x1, transpose_x2, group_size));
}

inline Tensor quant_mat_mul(const Tensor &x1, const Tensor &x2,
  const Tensor &x1_scale, const Tensor &x2_scale, const Tensor &bias,
  DType out_dtype = DType::BF16, bool transpose_x1 = false,
  bool transpose_x2 = true, int64_t group_size = kGroupSizeBlock128) {
  return Tensor({x1, x2, x1_scale, x2_scale, bias},
    std::make_unique<QuantMatMul>(
      out_dtype, transpose_x1, transpose_x2, group_size));
}

} // namespace forch::op
