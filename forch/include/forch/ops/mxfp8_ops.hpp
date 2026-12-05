#pragma once

#include "forch/exception.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <utility>

namespace forch::op {

/**
 * Lightweight handle referencing a constant already uploaded into GEBackend's
 * device_const_cache (HBM). Occupies ~64 bytes on Host RAM and binds directly
 * to GE graph inputs with zero host copy and zero hashing.
 */
struct DeviceConstRef final : public Const {
  std::string key;
  Shape       shape_;
  DType       dtype_;

  DeviceConstRef(std::string k, Shape s, DType dt)
      : key(std::move(k)), shape_(std::move(s)), dtype_(dt) {}

  Shape shape(const TensorList & = {}) const override {
    return shape_;
  }
  DType dtype(const TensorList & = {}) const override {
    return dtype_;
  }
  Buffer buffer() const override {
    throw exception("DeviceConstRef: device-resident tensor has no host buffer");
  }
  void dump(std::ostream &os) const override {
    os << "DeviceConstRef(key=" << key << ')';
  }
};

inline Tensor make_device_const_ref(std::string key, Shape shape, DType dtype) {
  return Tensor({},
    std::make_unique<DeviceConstRef>(std::move(key), std::move(shape), dtype));
}

/**
 * CANN 9.2 native Ascend 950 DynamicMxQuant (OCP MXFP8, blocksize=32, E8M0).
 * Input:  x [..., K] BF16/FP16 (K % 64 == 0)
 * Output: y [..., K] FP8_E4M3, mxscale [..., K/64, 2] FP8_E8M0
 */
struct DynamicMxQuantNode : public MultiOutputBase {
  int64_t     axis         = -1;
  std::string round_mode   = "rint";
  DType       dst_dtype    = DType::FP8_E4M3;
  int64_t     blocksize    = 32;
  int64_t     scale_alg    = 0;
  float       dst_type_max = 0.0F;
  float       max_low_bound = 0.0F;

  DynamicMxQuantNode(int64_t axis_, std::string round_mode_, DType dst_dtype_,
    int64_t blocksize_, int64_t scale_alg_, float dst_type_max_,
    float max_low_bound_)
      : axis(axis_), round_mode(std::move(round_mode_)), dst_dtype(dst_dtype_),
        blocksize(blocksize_), scale_alg(scale_alg_),
        dst_type_max(dst_type_max_), max_low_bound(max_low_bound_) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 1)
      throw exception("dynamic_mx_quant: expects 1 input");
    const auto &xs = input[0].shape();
    if (xs.size() < 2 || xs.back() % (2 * blocksize) != 0)
      throw exception("dynamic_mx_quant: last dim must divide 2*blocksize");
    if (index == 0)
      return xs;
    Shape ss = xs;
    ss.back() /= (2 * blocksize);
    ss.push_back(2);
    return ss;
  }

  DType dtype(const TensorList & /*input*/, size_t index) const override {
    return index == 0 ? dst_dtype : DType::FP8_E8M0;
  }

  void dump(std::ostream &os) const override {
    os << "DynamicMxQuantNode(blocksize=" << blocksize << ')';
  }
};

struct DynamicMxQuantOutputs {
  Tensor y;
  Tensor mxscale;
};

struct DynamicMxQuantBuilder {
  int64_t     axis          = -1;
  std::string round_mode    = "rint";
  DType       dst_dtype     = DType::FP8_E4M3;
  int64_t     blocksize     = 32;
  int64_t     scale_alg     = 0;
  float       dst_type_max  = 0.0F;
  float       max_low_bound = 0.0F;

  DynamicMxQuantOutputs operator()(const Tensor &x) const {
    auto node = std::make_shared<DynamicMxQuantNode>(axis, round_mode,
      dst_dtype, blocksize, scale_alg, dst_type_max, max_low_bound);
    TensorList inputs{x};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline DynamicMxQuantBuilder dynamic_mx_quant(
  int64_t blocksize = 32, DType dst_dtype = DType::FP8_E4M3,
  int64_t scale_alg = 0, std::string round_mode = "rint") {
  return {-1, std::move(round_mode), dst_dtype, blocksize, scale_alg, 0.0F,
    0.0F};
}

/**
 * CANN 9.2 fused Residual Add + RMSNorm + DynamicMxQuant.
 * Inputs:  x1 [..., H] BF16, x2 [..., H] BF16, gamma [H] BF16 (H % 64 == 0)
 * Outputs: y [..., H] FP8_E4M3, res_out [..., H] BF16, mxscale [..., H/64, 2] FP8_E8M0
 */
struct AddRmsNormDynamicMxQuantNode : public MultiOutputBase {
  float       epsilon    = 1e-6F;
  int64_t     scale_alg  = 0;
  std::string round_mode = "rint";
  DType       dst_dtype  = DType::FP8_E4M3;

  AddRmsNormDynamicMxQuantNode(
    float eps_, int64_t alg_, std::string rm_, DType dt_)
      : epsilon(eps_), scale_alg(alg_), round_mode(std::move(rm_)),
        dst_dtype(dt_) {}

  size_t n_outputs() const override {
    return 3;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 3)
      throw exception("add_rms_norm_dynamic_mx_quant: expects 3 inputs");
    const auto &xs = input[0].shape();
    if (xs.size() < 2 || xs.back() % 64 != 0)
      throw exception("add_rms_norm_dynamic_mx_quant: last dim must divide 64");
    if (index == 2) {
      Shape ss = xs;
      ss.back() /= 64;
      ss.push_back(2);
      return ss;
    }
    return xs;
  }

  DType dtype(const TensorList &input, size_t index) const override {
    if (index == 0)
      return dst_dtype;
    if (index == 1)
      return input[0].dtype();
    return DType::FP8_E8M0;
  }

  void dump(std::ostream &os) const override {
    os << "AddRmsNormDynamicMxQuantNode(eps=" << epsilon << ')';
  }
};

struct AddRmsNormDynamicMxQuantOutputs {
  Tensor y;
  Tensor res_out;
  Tensor mxscale;
};

struct AddRmsNormDynamicMxQuantBuilder {
  float       epsilon    = 1e-6F;
  int64_t     scale_alg  = 0;
  std::string round_mode = "rint";
  DType       dst_dtype  = DType::FP8_E4M3;

  AddRmsNormDynamicMxQuantOutputs operator()(
    const Tensor &x1, const Tensor &x2, const Tensor &gamma) const {
    auto node = std::make_shared<AddRmsNormDynamicMxQuantNode>(
      epsilon, scale_alg, round_mode, dst_dtype);
    TensorList inputs{x1, x2, gamma};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs),
      make_port(node, 2, inputs)};
  }
};

inline AddRmsNormDynamicMxQuantBuilder add_rms_norm_dynamic_mx_quant(
  float epsilon = 1e-6F, int64_t scale_alg = 0, std::string round_mode = "rint",
  DType dst_dtype = DType::FP8_E4M3) {
  return {epsilon, scale_alg, std::move(round_mode), dst_dtype};
}

/**
 * CANN 9.2 fused SwiGLU + DynamicMxQuant.
 * Input:  x [..., 2*I] BF16 (I % 64 == 0)
 * Output: y [..., I] FP8_E4M3, mxscale [..., I/64, 2] FP8_E8M0
 */
struct SwigluMxQuantNode : public MultiOutputBase {
  int64_t     activate_dim    = -1;
  bool        activate_left   = true;
  int64_t     swiglu_mode     = 0;
  float       clamp_limit     = 7.0F;
  float       glu_alpha       = 1.702F;
  float       glu_bias        = 1.0F;
  int64_t     group_mode      = 0;
  int64_t     axis            = -1;
  DType       dst_dtype       = DType::FP8_E4M3;
  std::string round_mode      = "rint";
  int64_t     scale_alg       = 0;
  float       max_dtype_value = 0.0F;

  SwigluMxQuantNode(bool act_left_, DType dt_, int64_t alg_, std::string rm_)
      : activate_left(act_left_), dst_dtype(dt_), round_mode(std::move(rm_)),
        scale_alg(alg_) {}

  size_t n_outputs() const override {
    return 2;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 1)
      throw exception("swiglu_mx_quant: expects 1 input");
    const auto &xs = input[0].shape();
    if (xs.size() < 2 || xs.back() % 128 != 0)
      throw exception("swiglu_mx_quant: last dim must divide 128");
    Shape out = xs;
    out.back() /= 2;
    if (index == 0)
      return out;
    out.back() /= 64;
    out.push_back(2);
    return out;
  }

  DType dtype(const TensorList & /*input*/, size_t index) const override {
    return index == 0 ? dst_dtype : DType::FP8_E8M0;
  }

  void dump(std::ostream &os) const override {
    os << "SwigluMxQuantNode(activate_left=" << activate_left << ')';
  }
};

struct SwigluMxQuantOutputs {
  Tensor y;
  Tensor mxscale;
};

struct SwigluMxQuantBuilder {
  bool        activate_left = true;
  DType       dst_dtype     = DType::FP8_E4M3;
  int64_t     scale_alg     = 0;
  std::string round_mode    = "rint";

  SwigluMxQuantOutputs operator()(const Tensor &x) const {
    auto node = std::make_shared<SwigluMxQuantNode>(
      activate_left, dst_dtype, scale_alg, round_mode);
    TensorList inputs{x};
    return {make_port(node, 0, inputs), make_port(node, 1, inputs)};
  }
};

inline SwigluMxQuantBuilder swiglu_mx_quant(bool activate_left = true,
  DType dst_dtype = DType::FP8_E4M3, int64_t scale_alg = 0,
  std::string round_mode = "rint") {
  return {activate_left, dst_dtype, scale_alg, std::move(round_mode)};
}

} // namespace forch::op
