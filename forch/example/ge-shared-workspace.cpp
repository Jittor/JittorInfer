// Allocate input/output buffers separately, then share each across graphs.
#include "forch/backend/forch-ge.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/softmax.hpp"
#include <algorithm>
#include <cstdio>
#include <vector>

int main() {
  try {
    using namespace forch;
    auto      device = AscendDevice::from_env();
    GEBackend backend(device);
    auto      make_buffer = [&](size_t bytes) {
      return std::make_shared<forch::Device::Buffer>(device.allocate(bytes));
    };
    auto build = [&](int rows) {
      auto x = op::create_input({rows, 256}, DType::FP32).set_name("x");
      auto y = op::softmax(1)(op::add(x, x)).set_name("y");
      return backend.build(forch::Graph({y}), {});
    };
    auto small = build(128), large = build(512);
    small.compile();
    large.compile();
    auto small_memory = small.memory_requirements();
    auto large_memory = large.memory_requirements();
    auto input_buffer =
      make_buffer(std::max(small_memory.input_bytes, large_memory.input_bytes));
    auto output_buffer = make_buffer(
      std::max(small_memory.output_bytes, large_memory.output_bytes));
    small.load(input_buffer, output_buffer);
    large.load(input_buffer, output_buffer);
    auto input = [](int rows) {
      return op::load_from_vector(
        std::vector<float>(rows * 256, 1), {rows, 256})
        .set_name("x");
    };
    // run() blocks. Read back any output that must survive a later run.
    auto first  = small.run({input(128)}).get("y") | to_host(backend);
    auto second = large.run({input(512)}).get("y") | to_host(backend);
    auto third  = small.run({input(128)}).get("y") | to_host(backend);
    std::printf("shared workspace: %zu bytes; outputs: %g, %g, %g\n",
      input_buffer->size() + output_buffer->size(),
      *static_cast<const float *>(first.get_data()),
      *static_cast<const float *>(second.get_data()),
      *static_cast<const float *>(third.get_data()));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
