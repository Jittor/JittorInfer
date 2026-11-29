#pragma once

#include "forch/exception.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/multi_output.hpp"

#include <cstdint>
#include <memory>
#include <numeric>
#include <ostream>
#include <vector>

namespace forch::op {

/**
 * Equal split along `dim` into `num_split` outputs (CANN SplitD).
 */
struct SplitDNode : public MultiOutputBase {
  int64_t num_split;
  int64_t dim;

  SplitDNode(int64_t num_split_, int64_t dim_)
      : num_split(num_split_), dim(dim_) {}

  size_t n_outputs() const override {
    return static_cast<size_t>(num_split);
  }

  int64_t normalized_dim(const Shape &s) const {
    const int64_t axis = dim < 0 ? static_cast<int64_t>(s.size()) + dim : dim;
    if (axis < 0 || axis >= static_cast<int64_t>(s.size())) {
      throw exception("split_d: dim out of range");
    }
    return axis;
  }

  Shape shape(const TensorList &input, size_t /*index*/) const override {
    if (input.size() != 1) {
      throw exception("split_d: expects 1 input");
    }
    auto          s    = input[0].shape();
    const int64_t axis = normalized_dim(s);
    if (num_split <= 0 || s[axis] % num_split != 0) {
      throw exception("split_d: axis dim must be divisible by num_split");
    }
    s[axis] /= num_split;
    return s;
  }

  DType dtype(const TensorList &input, size_t /*index*/) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "SplitDNode(num_split=" << num_split << ", dim=" << dim << ')';
  }
};

/**
 * Unequal split along `dim` with sizes `size_splits` (CANN SplitV).
 * Inputs: [0] x, [1] size_splits (INT32 1D), [2] split_dim (INT32 scalar).
 */
struct SplitVNode : public MultiOutputBase {
  std::vector<int64_t> size_splits;
  int64_t              dim;

  SplitVNode(std::vector<int64_t> size_splits_, int64_t dim_)
      : size_splits(std::move(size_splits_)), dim(dim_) {}

  size_t n_outputs() const override {
    return size_splits.size();
  }

  int64_t normalized_dim(const Shape &s) const {
    const int64_t axis = dim < 0 ? static_cast<int64_t>(s.size()) + dim : dim;
    if (axis < 0 || axis >= static_cast<int64_t>(s.size())) {
      throw exception("split_v: dim out of range");
    }
    return axis;
  }

  Shape shape(const TensorList &input, size_t index) const override {
    if (input.size() != 3) {
      throw exception("split_v: expects 3 inputs (x, size_splits, split_dim)");
    }
    auto          s    = input[0].shape();
    const int64_t axis = normalized_dim(s);
    int64_t       sum  = 0;
    for (auto v : size_splits) {
      if (v <= 0)
        throw exception("split_v: split sizes must be positive");
      sum += v;
    }
    if (sum != s[axis]) {
      throw exception("split_v: sum of size_splits does not match axis dim");
    }
    s[axis] = size_splits.at(index);
    return s;
  }

  DType dtype(const TensorList &input, size_t /*index*/) const override {
    return input[0].dtype();
  }

  void dump(std::ostream &os) const override {
    os << "SplitVNode(n=" << size_splits.size() << ", dim=" << dim << ')';
  }
};

inline TensorList split_d(const Tensor &x, int64_t num_split, int64_t dim = -1) {
  auto       node = std::make_shared<SplitDNode>(num_split, dim);
  TensorList inputs{x};
  TensorList outs;
  outs.reserve(static_cast<size_t>(num_split));
  for (int64_t i = 0; i < num_split; ++i)
    outs.push_back(make_port(node, static_cast<size_t>(i), inputs));
  return outs;
}

inline TensorList split_v(
  const Tensor &x, std::vector<int64_t> size_splits, int64_t dim = -1) {
  const int64_t rank = static_cast<int64_t>(x.shape().size());
  const int64_t axis = dim < 0 ? rank + dim : dim;
  if (axis < 0 || axis >= rank) {
    throw exception("split_v: dim out of range");
  }
  std::vector<int32_t> sz32(size_splits.size());
  for (size_t i = 0; i < size_splits.size(); ++i)
    sz32[i] = static_cast<int32_t>(size_splits[i]);
  auto splits_t = load_from_vector(
    std::move(sz32), {static_cast<int64_t>(size_splits.size())});
  auto dim_t = load_from_vector(
    std::vector<int32_t>{static_cast<int32_t>(axis)}, {});
  auto       node = std::make_shared<SplitVNode>(std::move(size_splits), axis);
  TensorList inputs{x, splits_t, dim_t};
  TensorList outs;
  outs.reserve(node->n_outputs());
  for (size_t i = 0; i < node->n_outputs(); ++i)
    outs.push_back(make_port(node, i, inputs));
  return outs;
}

} // namespace forch::op
