#include "forch/backend/forch-ge.hpp"
#include "forch/exception.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/mat_mul.hpp"
#include "forch/ops/scatter_update.hpp"
#include "forch/ops/softmax.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace forch;

static void require(bool value, const char *message) {
  if (!value)
    throw exception(message);
}
static void rejects(const std::function<void()> &call, const char *message) {
  try {
    call();
  } catch (const exception &e) {
    require(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  throw exception("shared_workspace: expected exception");
}
static GEBackend::GEGraph make_graph(
  GEBackend &backend, int rows, bool hybrid, int scale) {
  auto x = op::create_input({rows, 256}, DType::FP32).set_name("x");
  if (hybrid) {
    // Dynamic Device inputs force a hybrid GE plan with fixed IO staging.
    auto index =
      op::create_input({-1}, DType::INT32, op::InputPlacement::Device)
        .set_name("index");
    auto update =
      op::create_input({-1, 256}, DType::FP32, op::InputPlacement::Device)
        .set_name("update");
    x = op::scatter_update()(x, index, update);
  }
  std::vector<float> a(256 * 4096), b(4096 * 16);
  for (size_t k = 0; k < a.size(); ++k)
    a[k] = float(int((k % 4096) % 17) - 8) / 256;
  for (size_t k = 0; k < b.size(); ++k)
    b[k] = float((k / 16 % 7 + 1) * (k % 16 + 1) * scale) / 16;
  auto w1 = op::load_from_vector(std::move(a), {256, 4096});
  auto w2 = op::load_from_vector(std::move(b), {4096, 16});
  auto y =
    op::mat_mul()(op::softmax(1)(op::mat_mul()(x, w1)), w2).set_name("y");
  GEBackend::GEBuildOptions options;
  // Exercise graph-owned weights alongside GE-managed activations.
  options.const_lifecycle = GEBackend::GEBuildOptions::ConstLifecycle::Graph;
  return backend.build(
    forch::Graph({y}).set_name("shared-workspace-" + std::to_string(rows)),
    options);
}
static TensorList inputs(GEBackend &backend, int rows, bool hybrid, int step) {
  std::vector<float> x(rows * 256);
  for (int r = 0; r < rows; ++r)
    std::fill(x.begin() + r * 256, x.begin() + (r + 1) * 256,
      float((r + step) % 31 - 15) / 32);
  TensorList result{
    op::load_from_vector(std::move(x), {rows, 256}).set_name("x")};
  if (hybrid) {
    const int            count = step % 2 + 1;
    std::vector<int32_t> index(count);
    std::vector<float>   update(count * 256);
    for (int i = 0; i < count; ++i) {
      index[i] = i;
      std::fill(update.begin() + i * 256, update.begin() + (i + 1) * 256,
        float(i + step) / 32);
    }
    result.push_back(
      (op::load_from_vector(std::move(index), {count}) | to_device(backend))
        .set_name("index"));
    result.push_back((op::load_from_vector(std::move(update), {count, 256})
      | to_device(backend))
                       .set_name("update"));
  }
  return result;
}
static void check(GEBackend &backend, GEBackend::GEGraph &graph, int rows,
  bool hybrid, int scale, int step) {
  auto output =
    graph.run(inputs(backend, rows, hybrid, step)).get("y") | to_host(backend);
  auto  *data      = static_cast<const float *>(output.get_data());
  double max_error = 0;
  for (int r = 0; r < rows; ++r) {
    const double value = hybrid && r < step % 2 + 1
      ? double(r + step) / 32
      : double((r + step) % 31 - 15) / 32;
    double       sum = 0, weighted = 0;
    for (int j = 0; j < 4096; ++j) {
      double e = std::exp(value * (j % 17 - 8));
      sum += e;
      weighted += e * (j % 7 + 1);
    }
    for (int j = 0; j < 16; ++j) {
      double expected = weighted / sum * scale * (j + 1) / 16;
      double error    = std::abs(data[r * 16 + j] - expected);
      require(std::isfinite(data[r * 16 + j]) && error < 0.02,
        "shared_workspace: incorrect result");
      max_error = std::max(max_error, error);
    }
  }
  std::printf("correct rows=%d hybrid=%d step=%d error=%g\n", rows, hybrid,
    step, max_error);
}
int main() {
  try {
    auto      device = AscendDevice::from_env();
    GEBackend backend(device);
    auto      make_buffer = [&](size_t bytes) {
      return std::make_shared<forch::Device::Buffer>(device.allocate(bytes));
    };

    std::optional<GEBackend::GEGraph> a(make_graph(backend, 128, false, 1));
    auto                              b = make_graph(backend, 512, false, 2);
    rejects([&] { a->workspace_size(); }, "compile graph");
    a->compile();
    b.compile();
    const auto capacity        = std::max(a->memory_requirements().input_bytes,
             b.memory_requirements().input_bytes);
    const auto output_capacity = std::max(a->memory_requirements().output_bytes,
      b.memory_requirements().output_bytes);
    require(capacity > 1, "test needs IO memory");
    auto tiny = make_buffer(1);
    rejects([&] { a->load(tiny, tiny); }, "input buffer too small");
    {
      auto workspace = make_buffer(capacity);
      require(workspace->size() == capacity, "workspace capacity changed");
      auto output_workspace = make_buffer(output_capacity);
      a->load(workspace, output_workspace);
      b.load(workspace, output_workspace);
    } // Loaded graphs retain the arena after the caller drops its handle.
    for (int i = 0; i < 6; ++i) {
      check(backend, *a, 128, false, 1, i);
      check(backend, b, 512, false, 2, i);
    }
    a.reset();
    check(backend, b, 512, false, 2, 7);

    std::optional<GEBackend::GEGraph> h(make_graph(backend, 128, true, 1));
    auto                              k = make_graph(backend, 512, true, 2);
    auto static_peer                    = make_graph(backend, 256, false, 3);
    h->compile();
    k.compile();
    static_peer.compile();
    auto workspace = make_buffer(std::max({h->memory_requirements().input_bytes,
      k.memory_requirements().input_bytes,
      static_peer.memory_requirements().input_bytes}));
    require(h->memory_requirements().input_bytes == 128 * 1024,
      "Host staging input requirement");
    auto output_workspace =
      make_buffer(std::max({h->memory_requirements().output_bytes,
        k.memory_requirements().output_bytes,
        static_peer.memory_requirements().output_bytes}));
    h->load(workspace, output_workspace);
    k.load(workspace, output_workspace);
    static_peer.load(workspace, output_workspace);
    rejects([&] { h->run({}); }, "missing");
    for (int i = 0; i < 6; ++i) {
      check(backend, *h, 128, true, 1, i);
      check(backend, k, 512, true, 2, i);
      check(backend, static_peer, 256, false, 3, i);
    }
    h.reset();
    check(backend, k, 512, true, 2, 7);

    // Batched Host inputs, an external Device input and forwarded outputs must
    // use the declared IO capacity, including fixed output slots.
    auto pa = op::create_input({8}, DType::FP32).set_name("a");
    auto pb = op::create_input({8}, DType::FP32).set_name("b");
    auto pc = op::create_input({8}, DType::FP32, op::InputPlacement::Device)
                .set_name("c");
    auto batched = backend.build(
      forch::Graph({pa, op::add(op::add(pa, pb), pc).set_name("sum")}), {});
    batched.compile();
    const auto requirement = batched.memory_requirements();
    require(requirement.input_bytes == 64 && requirement.output_bytes == 64,
      "unexpected IO layout");
    require(batched.workspace_size() == 128, "IO size includes non-IO memory");
    auto input_arena = make_buffer(requirement.input_bytes);
    auto arena       = make_buffer(requirement.output_bytes);
    rejects(
      [&] { batched.load(make_buffer(requirement.input_bytes - 1), arena); },
      "input buffer too small");
    rejects(
      [&] {
        batched.load(input_arena, make_buffer(requirement.output_bytes - 1));
      },
      "output buffer too small");
    batched.load(input_arena, arena);
    auto make_host = [](const char *name, float value) {
      return op::load_from_vector(std::vector<float>(8, value), {8})
        .set_name(name);
    };
    rejects(
      [&] {
        batched.run({make_host("a", 1), make_host("b", 2), make_host("c", 3)});
      },
      "on Device");
    auto c = (make_host("c", 3) | to_device(backend)).set_name("c");
    for (int step = 0; step < 3; ++step) {
      auto out =
        batched.run({make_host("a", float(step)), make_host("b", 2), c});
      auto sum  = out.get("sum");
      auto base = static_cast<uint8_t *>(arena->data());
      require(out.get("a").get_data() == base,
        "forwarded output not collected into its reserved slot");
      require(sum.get_data() == base + 32,
        "sum output not collected into its reserved slot");
      auto host = sum | to_host(backend);
      require(*static_cast<const float *>(host.get_data()) == step + 5,
        "batched output incorrect");
      auto identity = out.get("a") | to_host(backend);
      require(*static_cast<const float *>(identity.get_data()) == step,
        "forwarded output incorrect");
    }
    std::puts("shared_workspace: PASS static/hybrid/mixed sharing, ownership, "
              "exact IO sizing");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
