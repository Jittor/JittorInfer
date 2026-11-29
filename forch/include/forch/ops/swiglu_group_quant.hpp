#pragma once

#include "forch/exception.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstdint>
#include <memory>
#include <ostream>

namespace forch::op {

/**
 * Fused SwiGLU + block-wise dynamic FP8 quantization (CANN 9.2 SwigluGroupQuant).
 * Input:  x [..., 2*D] (BF16/FP16)
 * Output: y [..., D] (FP8_E4M3), y_scale [..., D / block_size] (FP32)
 */
struct SwigluGroupQuantNode : public MultiOutputBase {
  DType   dst_dtype    = DType::FP8_E4M3;
  int64_t quant_mode   = 0;
  int64_t block_size   = 128;
  bool    round_scale  = false;
  float   clamp_limit  = -1.0F;
  float   dst_type_max = 448.0F;
  bool    output_origin = false;
  float   alpha        = 1.0F;
  float   bias         = 0.0F;

  SwigluGroupQuantNode(DType dst_dtype_, int64_t quant_mode_,
    int64_t block_size_, bool round_scale_, float clamp_limit_,
    float dst_type_max_, bool output_origin_, float alpha_, float bias_)
      : dst_dtype(dst_dtype_), quant_mode(quant_mode_), block_size(block_size_),
        round_scale(round_scale_), clamp_limit(clamp_limit_),
        dst_type_max(dst_type_max_), output_origin(output_origin_),
        alpha(alpha_), bias(bias_) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 1) {
      throw exception("swiglu_group_quant: expects 1 input");
    }
    const auto &x_shape = input[0].shape();
    if (x_shape.size() < 2) {
      throw exception("swiglu_group_quant: input must be at least 2D");
    }
    const int64_t last = x_shape.back();
    if (last <= 0 || last % 2 != 0) {
      throw exception("swiglu_group_quant: last dim must be positive and even");
    }
    auto out_shape   = x_shape;
    out_shape.back() = last / 2;
    if (index == 0) {
      return out_shape;
    }
    if (block_size <= 0 || out_shape.back() % block_size != 0) {
      throw exception(
        "swiglu_group_quant: half last dim must be divisible by block_size");
    }
    out_shape.back() /= block_size;
    return out_shape;
  }

  DType dtype(const TensorList & /*input*/, size_t index) const override {
    return index == 0 ? dst_dtype : DType::FP32;
  }

  void dump(std::ostream &os) const override {
    os << "SwigluGroupQuantNode(block_size=" << block_size
       << ", quant_mode=" << quant_mode << ')';
  }
};

struct SwigluGroupQuantOutputs {
  Tensor y;
  Tensor scale;
};

struct SwigluGroupQuantBuilder {
  DType   dst_dtype    = DType::FP8_E4M3;
  int64_t quant_mode   = 0;
  int64_t block_size   = 128;
  bool    round_scale  = false;
  float   clamp_limit  = -1.0F;
  float   dst_type_max = 448.0F;
  bool    output_origin = false;
  float   alpha        = 1.0F;
  float   bias         = 0.0F;

  SwigluGroupQuantOutputs operator()(const Tensor &x) const {
    auto node = std::make_shared<SwigluGroupQuantNode>(dst_dtype, quant_mode,
      block_size, round_scale, clamp_limit, dst_type_max, output_origin, alpha,
      bias);
    TensorList inputs{x};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline SwigluGroupQuantBuilder swiglu_group_quant(
  int64_t block_size = 128, DType dst_dtype = DType::FP8_E4M3,
  int64_t quant_mode = 0, float dst_type_max = 448.0F,
  bool round_scale = false, float clamp_limit = -1.0F,
  bool output_origin = false, float alpha = 1.0F, float bias = 0.0F) {
  return {dst_dtype, quant_mode, block_size, round_scale, clamp_limit,
    dst_type_max, output_origin, alpha, bias};
}

} // namespace forch::op
