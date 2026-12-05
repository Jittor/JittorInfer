#pragma once

#include "forch/forch.hpp"
#include "forch/ops.hpp"

#include <cstring>
#include <vector>

namespace forch::op {

struct Const : public Base {
  virtual Buffer buffer() const = 0;

  void accept(Visitor *visitor, const Tensor &self) const override {
    visitor->visit(this, self);
  }

  Shape shape(const TensorList & /*unused*/ = {}) const override = 0;
};

struct ConstFromBuffer : public Const {
  ConstFromBuffer(Buffer buffer, Shape shape, DType dtype)
      : _buffer(buffer), _shape(std::move(shape)), _dtype(dtype) {}

  Shape shape(const TensorList & /*unused*/) const override {
    return _shape;
  }

  DType dtype(const TensorList & /*unused*/) const override {
    return _dtype;
  }

  Buffer buffer() const override {
    return _buffer;
  }

private:
  Buffer _buffer;
  Shape  _shape;
  DType  _dtype;
};

template <class T, DType = to_dtype<T>()>
struct ConstFromVector : public Const {
  ConstFromVector(std::vector<T> &&data, Shape shape)
      : data(std::move(data)), _shape(std::move(shape)) {}
  ConstFromVector(ConstFromVector &)             = delete;
  ConstFromVector &operator=(ConstFromVector &)  = delete;
  ConstFromVector(ConstFromVector &&)            = default;
  ConstFromVector &operator=(ConstFromVector &&) = default;

  Shape shape(const TensorList & /*unused*/) const override {
    return _shape;
  }

  DType dtype(const TensorList & /*unused*/) const override {
    return to_dtype<T>();
  }

  Buffer buffer() const override {
    return reinterpret_cast<Buffer>(data.data());
  }

private:
  mutable std::vector<T> data;

  Shape _shape;
};

/**
 * 从 buffer 新建一个 Const Tensor，buffer 需要存活到 Graph 运行结束。
 */
inline Tensor load_from_buffer(Buffer buffer, Shape shape, DType dtype) {
  return {
    {}, std::make_unique<ConstFromBuffer>(buffer, std::move(shape), dtype)};
}

/**
 * create Const Tensor from vector,
 * and take ownership of the vector.
 */
template <class T>
inline Tensor load_from_vector(std::vector<T> &&data, Shape shape) {
  return {{},
    std::make_unique<ConstFromVector<T>>(std::move(data), std::move(shape))};
}

template <class T>
inline Tensor load_from_vector(std::vector<T> &&data) {
  const auto size = data.size();
  return {{},
    std::make_unique<ConstFromVector<T>>(
      std::move(data), Shape{static_cast<int64_t>(size)})};
}

/**
 * Zero-copy dim-0 concatenation of Const tensors (e.g. merging mmapped FP8
 * gate+up, Q+K+V, or QKV+Z weights). GEBackend hashes and copies each part
 * directly to a single contiguous NPU HBM buffer with zero Host RAM copy.
 */
struct ConstConcat : public Const {
  std::vector<Tensor>          parts;
  std::vector<size_t>          part_bytes;
  Shape                        _shape;
  DType                        _dtype;
  mutable std::vector<uint8_t> materialized_;

  ConstConcat(std::vector<Tensor> parts_, std::vector<size_t> bytes_,
    Shape shape_, DType dtype_)
      : parts(std::move(parts_)), part_bytes(std::move(bytes_)),
        _shape(std::move(shape_)), _dtype(dtype_) {}

  Shape shape(const TensorList & /*unused*/ = {}) const override {
    return _shape;
  }

  DType dtype(const TensorList & /*unused*/ = {}) const override {
    return _dtype;
  }

  Buffer buffer() const override {
    if (materialized_.empty()) {
      size_t total = 0;
      for (auto b : part_bytes)
        total += b;
      materialized_.resize(total);
      size_t off = 0;
      for (size_t i = 0; i < parts.size(); ++i) {
        auto *c = dynamic_cast<const Const *>(parts[i].get_op());
        std::memcpy(materialized_.data() + off, c->buffer(), part_bytes[i]);
        off += part_bytes[i];
      }
    }
    return reinterpret_cast<Buffer>(materialized_.data());
  }
};

inline size_t const_dtype_bytes(DType dtype) {
  switch (dtype) {
  case DType::FP64:
  case DType::INT64:
    return 8;
  case DType::FP32:
  case DType::INT32:
    return 4;
  case DType::FP16:
  case DType::BF16:
    return 2;
  case DType::FP8_E4M3:
  case DType::FP8_E5M2:
  case DType::FP8_E8M0:
  case DType::INT8:
  case DType::BOOL:
    return 1;
  }
  throw exception("concat_consts_dim0: unsupported dtype");
}

inline Tensor concat_consts_dim0(std::vector<Tensor> parts) {
  if (parts.empty())
    throw exception("concat_consts_dim0: empty parts");
  const auto *c0 = dynamic_cast<const Const *>(parts[0].get_op());
  if (!c0)
    throw exception("concat_consts_dim0: part 0 is not Const");
  Shape               out_shape = c0->shape();
  const DType         dt        = c0->dtype();
  const size_t        elem_sz   = const_dtype_bytes(dt);
  std::vector<size_t> bytes;
  bytes.reserve(parts.size());
  out_shape[0] = 0;
  for (const auto &p : parts) {
    const auto *cp = dynamic_cast<const Const *>(p.get_op());
    if (!cp)
      throw exception("concat_consts_dim0: all parts must be Const");
    const auto ps = cp->shape();
    if (cp->dtype() != dt || ps.size() != out_shape.size())
      throw exception("concat_consts_dim0: dtype or rank mismatch");
    size_t elems = 1;
    for (size_t d = 0; d < ps.size(); ++d) {
      if (d > 0 && ps[d] != out_shape[d])
        throw exception("concat_consts_dim0: trailing dim mismatch");
      elems *= static_cast<size_t>(ps[d]);
    }
    out_shape[0] += ps[0];
    bytes.push_back(elems * elem_sz);
  }
  return {{},
    std::make_unique<ConstConcat>(
      std::move(parts), std::move(bytes), std::move(out_shape), dt)};
}

} // namespace forch::op