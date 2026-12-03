#include "forch/backend/forch-ge.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mat_mul.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>

namespace {
constexpr int width = 256;
struct ReadOnlyWeight {
  size_t bytes = width * width * sizeof(float);
  float *data  = static_cast<float *>(mmap(nullptr, bytes,
     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ReadOnlyWeight() {
    if (data == MAP_FAILED)
      throw std::runtime_error("mmap failed");
    for (int i = 0; i < width; ++i)
      data[i * width + i] = 1;
    if (mprotect(data, bytes, PROT_READ) != 0) {
      munmap(data, bytes);
      throw std::runtime_error("mprotect failed");
    }
  }
  ~ReadOnlyWeight() {
    munmap(data, bytes);
  }
};
} // namespace

int main() {
  try {
    using namespace forch;
    // Any GE write into borrowed weights faults, including during folding.
    // The mapping outlives all GE graphs and the backend session.
    ReadOnlyWeight storage;
    auto           device = AscendDevice::from_env();
    GEBackend      backend(device);
    auto           borrowed = op::load_from_buffer(
      reinterpret_cast<Buffer>(storage.data), {width, width}, DType::FP32);
    std::vector<std::future<GEBackend::GEGraph>> pending;
    for (int i = 0; i < 8; ++i) {
      pending.push_back(std::async(std::launch::async, [&, i] {
        auto weight = borrowed;
        if (i >= 4) {
          std::vector<float> identity(width * width, 0);
          for (int j = 0; j < width; ++j)
            identity[j * width + j] = 1;
          // This local owning Tensor must survive through the retained DAG.
          weight = op::load_from_vector(std::move(identity), {width, width});
        }
        if (i % 2)
          weight =
            op::mul(weight, op::load_from_vector(std::vector<float>{2}, {1}));
        auto x = op::create_input({i + 1, width}, DType::FP32).set_name("x");
        auto y = op::mat_mul()(x, weight).set_name("y");
        auto graph = backend.build(
          Graph({y}).set_name("const_storage_" + std::to_string(i)), {});
        graph.compile();
        return graph;
      }));
    }
    std::vector<GEBackend::GEGraph> graphs;
    size_t                          input_bytes = 0, output_bytes = 0;
    for (auto &p : pending) {
      graphs.push_back(p.get());
      auto requirements = graphs.back().memory_requirements();
      input_bytes       = std::max(input_bytes, requirements.input_bytes);
      output_bytes      = std::max(output_bytes, requirements.output_bytes);
    }
    auto input = std::make_shared<Device::Buffer>(device.allocate(input_bytes));
    auto output =
      std::make_shared<Device::Buffer>(device.allocate(output_bytes));
    for (auto &g : graphs)
      g.load(input, output);
    for (int round = 0; round < 3; ++round) {
      for (int i = 7; i >= 0; --i) {
        const float value = float(i + round + 1);
        auto        x     = op::load_from_vector(
          std::vector<float>((i + 1) * width, value), {i + 1, width})
                   .set_name("x");
        auto y = graphs[i].run({x}).get("y") | to_host(backend);
        if (y.shape() != Shape{i + 1, width} || y.dtype() != DType::FP32)
          throw std::runtime_error("output metadata mismatch");
        const float expected = value * (i % 2 ? 2 : 1);
        for (int j = 0; j < (i + 1) * width; ++j) {
          float actual = static_cast<const float *>(y.get_data())[j];
          if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-5f)
            throw std::runtime_error("Const output mismatch");
        }
      }
    }
    graphs.clear();
    for (int i = 0; i < width; ++i)
      for (int j = 0; j < width; ++j)
        if (storage.data[i * width + j] != (i == j ? 1.f : 0.f))
          throw std::runtime_error("borrowed weight was modified");
    std::puts("const_storage: PASS (read-only, folding, owning lifetime, 8 "
              "parallel graphs)");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
