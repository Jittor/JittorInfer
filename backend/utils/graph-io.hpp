#pragma once

#include <algorithm>
#include <chrono>
#include <forch/graph.hpp>
#include <memory>
#include <span>
#include <spdlog/spdlog.h>

namespace finer::utils {

// Run graphs serially and consume each result before reusing the output buffer.
inline void load_graphs(
  const forch::Device &device, std::span<forch::Backend::Graph *const> graphs) {
  const auto start       = std::chrono::steady_clock::now();
  size_t     input_bytes = 0, output_bytes = 0;
  for (auto *graph : graphs) {
    const auto sizes = graph->memory_requirements();
    input_bytes      = std::max(input_bytes, sizes.input_bytes);
    output_bytes     = std::max(output_bytes, sizes.output_bytes);
  }
  auto allocate = [&](size_t bytes) {
    return bytes
      ? std::make_shared<forch::Device::Buffer>(device.allocate(bytes))
      : nullptr;
  };
  auto input  = allocate(input_bytes);
  auto output = allocate(output_bytes);
  for (auto *graph : graphs)
    graph->load(input, output);
  spdlog::info(
    "Loaded {} GE graphs in {:.3f}s: shared input={} bytes, output={} bytes",
    graphs.size(),
    std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count(),
    input_bytes, output_bytes);
}

} // namespace finer::utils
