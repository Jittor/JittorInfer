#pragma once

#include "forch/forch.hpp"
#include "forch/ops/batched_mat_mul.hpp"
#include "forch/ops/cast.hpp"
#include "forch/ops/dynamic_block_quant.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/mat_mul.hpp"
#include "forch/ops/mxfp8_ops.hpp"
#include "forch/ops/quant_mat_mul.hpp"
#include "forch/ops/reshape.hpp"

#include "forch/nn/module.hpp"
#include "forch/nn/parameter.hpp"

#include <optional>
#include <string>

namespace forch::nn {

inline constexpr int64_t kFp8BlockSize = 128;

struct Fp8QuantizedInput {
  Tensor q_2d;
  Tensor scale_2d;
  Shape  orig_shape;
  DType  out_dtype;
  bool   is_mxfp8 = false;
};

inline Fp8QuantizedInput fp8_quantize_input(const Tensor &input) {
  const auto &shape = input.shape();
  if (shape.size() < 2) {
    throw exception("fp8_linear: input must be at least 2D");
  }
  const int64_t k = shape.back();
  if (k % kFp8BlockSize != 0) {
    throw exception("fp8_linear: input last dim must be divisible by 128");
  }
  Tensor x2d = input;
  if (shape.size() > 2) {
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
      rows *= shape[i];
    }
    x2d = input | op::reshape({rows, k});
  }
  auto qx = op::dynamic_block_quant(1, kFp8BlockSize, DType::FP8_E4M3)(x2d);
  return {std::move(qx.y), std::move(qx.scale), shape, input.dtype(), false};
}

inline Fp8QuantizedInput fp8_quantize_input_mx(const Tensor &input) {
  const auto &shape = input.shape();
  if (shape.size() < 2) {
    throw exception("mxfp8_linear: input must be at least 2D");
  }
  const int64_t k = shape.back();
  if (k % 64 != 0) {
    throw exception("mxfp8_linear: input last dim must be divisible by 64");
  }
  Tensor x2d = input;
  if (shape.size() > 2) {
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
      rows *= shape[i];
    }
    x2d = input | op::reshape({rows, k});
  }
  auto qx = op::dynamic_mx_quant(32, DType::FP8_E4M3)(x2d);
  return {std::move(qx.y), std::move(qx.mxscale), shape, input.dtype(), true};
}

inline Tensor fp8_matmul_prequant(const Fp8QuantizedInput &qx,
  const Tensor &weight, const Tensor &scale_inv, const Tensor *bias = nullptr) {
  Tensor out = qx.is_mxfp8
    ? op::quant_mat_mul(qx.q_2d, weight, qx.scale_2d, scale_inv, qx.out_dtype,
        /*transpose_x1=*/false, /*transpose_x2=*/true, op::kGroupSizeMxFp8)
    : op::quant_mat_mul(qx.q_2d, weight, qx.scale_2d,
        scale_inv.dtype() == DType::FP32
          ? scale_inv
          : (scale_inv | op::cast(DType::FP32)),
        qx.out_dtype, /*transpose_x1=*/false, /*transpose_x2=*/true,
        op::kGroupSizeBlock128);
  if (bias != nullptr) {
    out = op::add(out, *bias);
  }
  if (qx.orig_shape.size() > 2) {
    auto out_shape   = qx.orig_shape;
    out_shape.back() = weight.shape()[0];
    out              = out | op::reshape(out_shape);
  }
  return out;
}

inline void validate_fp8_weight_and_scale(const Tensor &weight,
  const Tensor &scale, int64_t out_features, int64_t in_features,
  const std::string &name) {
  if (weight.shape() != Shape{out_features, in_features}) {
    throw exception("FP8 Linear weight shape mismatch for " + name);
  }
  if (out_features % kFp8BlockSize != 0 || in_features % kFp8BlockSize != 0) {
    throw exception("FP8 Linear requires dims divisible by 128 for " + name);
  }
  const Shape expected_scale{
    out_features / kFp8BlockSize, in_features / kFp8BlockSize};
  if (scale.shape() != expected_scale) {
    throw exception("FP8 Linear scale shape mismatch for " + name);
  }
  if (scale.dtype() != DType::FP32 && scale.dtype() != DType::BF16
    && scale.dtype() != DType::FP16) {
    throw exception("FP8 Linear scale dtype must be FP32/BF16/FP16 for " + name);
  }
}

class Linear : public Module {
public:
  int64_t in_features;
  int64_t out_features;

  Linear(int64_t in_features, int64_t out_features, bool bias = true,
    DType dtype = DType::FP32)
      : in_features(in_features), out_features(out_features), use_bias(bias) {
    weight = register_loadable(
      "weight", Parameter({out_features, in_features}, dtype));

    if (bias) {
      this->bias = register_loadable("bias", Parameter({out_features}, dtype));
    } else {
      this->bias = nullptr;
    }
  }

  bool is_fp8() const {
    return is_fp8_;
  }
  bool is_mxfp8() const {
    return is_mxfp8_;
  }
  bool has_bias() const {
    return use_bias;
  }
  const Tensor &raw_weight() const {
    return is_fp8_ ? *fp8_weight_ : weight->get();
  }
  const Tensor &fp8_scale_inv() const {
    return *fp8_scale_inv_;
  }
  const Tensor &raw_bias() const {
    return bias->get();
  }

  template <typename BackendT> void convert_to_mxfp8(BackendT &backend) {
    if (!is_fp8_ || is_mxfp8_)
      return;
    auto [w_mx, s_mx] =
      backend.upload_mxfp8_from_block128(*fp8_weight_, *fp8_scale_inv_);
    fp8_weight_    = std::move(w_mx);
    fp8_scale_inv_ = std::move(s_mx);
    is_mxfp8_      = true;
  }

  template <typename BackendT> void convert_bf16_to_mxfp8(BackendT &backend) {
    if (is_mxfp8_)
      return;
    if (is_fp8_) {
      convert_to_mxfp8(backend);
      return;
    }
    if (weight->get().dtype() != DType::BF16 || in_features % 64 != 0)
      return;
    auto [w_mx, s_mx] = backend.upload_mxfp8_from_bf16(weight->get());
    fp8_weight_       = std::move(w_mx);
    fp8_scale_inv_    = std::move(s_mx);
    is_fp8_           = true;
    is_mxfp8_         = true;
  }

  void release_fp8_host_weights() {
    fp8_weight_.reset();
    fp8_scale_inv_.reset();
  }

  void load(Loader *loader, const std::string &prefix = "") override {
    set_prefix_name(prefix);
    const auto w_key = prefix_name("weight");
    auto       w     = loader->load(w_key);
    if (w.dtype() == DType::FP8_E4M3) {
      auto s = loader->load(w_key + "_scale_inv");
      validate_fp8_weight_and_scale(w, s, out_features, in_features, w_key);
      fp8_weight_    = std::move(w);
      fp8_scale_inv_ = std::move(s);
      is_fp8_        = true;
      is_mxfp8_      = false;
    } else {
      weight->set(std::move(w), w_key);
      is_fp8_   = false;
      is_mxfp8_ = false;
    }
    if (use_bias) {
      bias->load(loader, prefix_name("bias"));
    }
  }

  Tensor forward_prequant(const Fp8QuantizedInput &qx) const {
    if (!is_fp8_) {
      throw exception("Linear::forward_prequant called on non-FP8 layer");
    }
    const Tensor *b = use_bias ? &bias->get() : nullptr;
    return fp8_matmul_prequant(qx, *fp8_weight_, *fp8_scale_inv_, b);
  }

  Tensor forward(const Tensor &input) const {
    if (is_fp8_) {
      return forward_prequant(
        is_mxfp8_ ? fp8_quantize_input_mx(input) : fp8_quantize_input(input));
    }
    Tensor x = (input.shape().size() > 2
        ? op::batched_mat_mul(false, true)
        : op::mat_mul(false, true))(input, weight->get());
    if (use_bias) {
      x = op::add(x, bias->get());
    }
    return x;
  }

private:
  bool                  use_bias;
  bool                  is_fp8_   = false;
  bool                  is_mxfp8_ = false;
  Parameter            *weight;
  Parameter            *bias;
  std::optional<Tensor> fp8_weight_;
  std::optional<Tensor> fp8_scale_inv_;
};

} // namespace forch::nn
