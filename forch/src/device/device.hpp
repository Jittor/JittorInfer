#pragma once

#include "forch/device/device.hpp"

namespace forch {

struct Device::Impl {
  virtual ~Impl()                              = default;
  virtual void *allocate(size_t bytes) const   = 0;
  virtual void  free(void *ptr) const noexcept = 0;
  virtual void  host_to_device(
     void *dst, const void *src, size_t bytes) const = 0;
  virtual void host_to_device_batch(
    std::span<const Device::Copy> copies) const {
    for (const auto &copy : copies)
      if (copy.bytes)
        host_to_device(copy.dst, copy.src, copy.bytes);
  }
  virtual void device_to_host(
    void *dst, const void *src, size_t bytes) const = 0;
  virtual void device_to_device(
    void *dst, const void *src, std::size_t bytes) const = 0;
};

} // namespace forch
