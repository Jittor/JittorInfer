#include "forch/backend/forch-ge.hpp"
#include "forch/forch.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace forch;

static void require(bool value) {
  if (!value)
    throw std::runtime_error("stream_io check failed");
}

static Tensor host(float value, size_t n, const char *name) {
  return op::load_from_vector(
    std::vector<float>(n, value), {static_cast<int64_t>(n)})
    .set_name(name);
}

static void check(const Tensor &tensor, float expected, size_t n) {
  auto *data = static_cast<const float *>(tensor.get_data());
  for (size_t i = 0; i < n; ++i)
    require(std::isfinite(data[i]) && std::fabs(data[i] - expected) < 1e-5f);
}

static void rejects(auto call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected);
}

int main() {
  try {
    auto             device = forch::AscendDevice::from_env();
    GEBackend        backend(device);
    constexpr size_t n          = 4097;
    auto             make_graph = [&](bool device_inputs) {
      auto placement =
        device_inputs ? op::InputPlacement::Device : op::InputPlacement::Host;
      auto a = op::create_input({n}, DType::FP32, placement).set_name("a");
      auto b = op::create_input({n}, DType::FP32, placement).set_name("b");
      auto c = op::create_input({1}, DType::FP32).set_name("c");
      return backend.build(
        forch::Graph({op::add(a, op::mul(b, c)).set_name("y")}), {});
    };
    auto mixed = make_graph(true);
    mixed.compile();
    require(mixed.memory_requirements().input_bytes == 32);
    {
      const auto memory       = mixed.memory_requirements();
      auto       buffer_input = std::make_shared<forch::Device::Buffer>(
        device.allocate(memory.input_bytes));
      auto buffer_output = std::make_shared<forch::Device::Buffer>(
        device.allocate(memory.output_bytes));
      mixed.load(buffer_input, buffer_output);
    }
    auto da = host(1.25f, n, "a") | to_device(backend);
    auto db = host(2.5f, n, "b") | to_device(backend);
    auto first =
      mixed.run({da, db, host(.5f, 1, "c")}).get("y") | to_host(backend);
    check(first, 2.5f, n);
    check(mixed.run({db, host(-2, 1, "c"), da}).get("y") | to_host(backend),
      -3.75f, n);
    check(first, 2.5f, n);
    rejects([&] { mixed.run({host(1, n, "a"), db, host(1, 1, "c")}); });
    rejects([&] { mixed.run({da, db, host(1, 1, "c") | to_device(backend)}); });
    rejects([&] { mixed.run({da, db}); });
    rejects([&] { mixed.run({da, db, host(1, 2, "c")}); });
    rejects([&] {
      mixed.run(
        {da, db, op::load_from_vector<int32_t>({1}, {1}).set_name("c")});
    });
    // Input validation failures must leave the loaded graph reusable.
    check(mixed.run({da, db, host(1, 1, "c")}).get("y") | to_host(backend),
      3.75f, n);
    // Every Host input reserves a slot, including unannotated inputs. Their
    // disjoint source allocations are copied directly with one batch API call.
    auto batch = make_graph(false);
    batch.compile();
    require(batch.memory_requirements().input_bytes
      == 2 * ((n * 4 + 31) / 32 * 32) + 32);
    {
      const auto memory       = batch.memory_requirements();
      auto       buffer_input = std::make_shared<forch::Device::Buffer>(
        device.allocate(memory.input_bytes));
      auto buffer_output = std::make_shared<forch::Device::Buffer>(
        device.allocate(memory.output_bytes));
      batch.load(buffer_input, buffer_output);
    }
    check(
      batch.run({host(1, n, "a"), host(2, n, "b"), host(3, 1, "c")}).get("y")
        | to_host(backend),
      7, n);
    auto runtime_host = first;
    runtime_host.set_name("a");
    check(batch.run({host(2, 1, "c"), host(3, n, "b"), runtime_host}).get("y")
        | to_host(backend),
      8.5f, n);
    check(
      batch.run({host(4, n, "a"), host(-2, n, "b"), host(3, 1, "c")}).get("y")
        | to_host(backend),
      -2, n);
    rejects([&] { batch.run({da, host(2, n, "b"), host(3, 1, "c")}); });
    // An all-Device graph has no input staging at all.
    auto a = op::create_input({n}, DType::FP32, op::InputPlacement::Device)
               .set_name("a");
    auto b = op::create_input({n}, DType::FP32, op::InputPlacement::Device)
               .set_name("b");
    auto direct =
      backend.build(forch::Graph({op::add(a, b).set_name("y")}), {});
    direct.compile();
    require(direct.memory_requirements().input_bytes == 0);
    {
      const auto memory       = direct.memory_requirements();
      auto       buffer_input = std::make_shared<forch::Device::Buffer>(
        device.allocate(memory.input_bytes));
      auto buffer_output = std::make_shared<forch::Device::Buffer>(
        device.allocate(memory.output_bytes));
      direct.load(buffer_input, buffer_output);
    }
    check(direct.run({da, db}).get("y") | to_host(backend), 3.75f, n);
    std::puts("stream_io: PASS placement contracts, reserved slots, batched "
              "H2D, runtime Host inputs");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
