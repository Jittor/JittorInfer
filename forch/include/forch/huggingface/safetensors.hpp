#pragma once

#include "forch/forch.hpp"
#include <memory>

namespace forch::huggingface {

struct Safetensors {
  explicit Safetensors(const std::string &path);
  Tensor load(const std::string &name);
  void   drop_page_cache() const;

private:
  struct Impl;
  std::shared_ptr<Impl> impl;
};

} // namespace forch::huggingface