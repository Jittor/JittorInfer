#include "forch/backend/forch-ge.hpp"
#include "forch/exception.hpp"
#include "forch/ops/const.hpp"
#include "forch/ops/function.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/scatter_update.hpp"
#include <algorithm>
#include <cstdio>
#include <optional>
#include <vector>

using namespace forch;

static Tensor host(float value, const char *name) {
  return op::load_from_vector(std::vector<float>(8, value), {8}).set_name(name);
}

static void check(const Tensor &tensor, const std::vector<float> &expected) {
  const auto *data = static_cast<const float *>(tensor.get_data());
  if (!std::equal(expected.begin(), expected.end(), data))
    throw exception("device_output: incorrect result");
}

int main() {
  try {
    auto                  device = forch::AscendDevice::from_env();
    std::optional<Tensor> retained_host;
    {
      GEBackend backend(device);
      auto      x = op::create_input({8}, DType::FP32).set_name("x");
      auto      y = op::add(x, x).set_name("y");
      {
        auto graph =
          backend.build(forch::Graph({y, op::mul(x, x).set_name("square")}));
        graph.compile();
        {
          const auto memory       = graph.memory_requirements();
          auto       buffer_input = std::make_shared<forch::Device::Buffer>(
            device.allocate(memory.input_bytes));
          auto buffer_output = std::make_shared<forch::Device::Buffer>(
            device.allocate(memory.output_bytes));
          graph.load(buffer_input, buffer_output);
        }
        // The consumer has separate storage: its run must not overwrite the
        // producer's Device output while borrowing it as input.
        auto device_input =
          op::create_input({8}, DType::FP32, op::InputPlacement::Device)
            .set_name("device_input");
        auto device_consumer = backend.build(forch::Graph(
          {op::add(device_input, device_input).set_name("doubled")}));
        device_consumer.compile();
        const auto consumer_memory = device_consumer.memory_requirements();
        if (consumer_memory.input_bytes != 0)
          throw exception("device_output: Device input reserved staging");
        auto consumer_buffer = std::make_shared<forch::Device::Buffer>(
          device.allocate(consumer_memory.output_bytes));
        device_consumer.load(nullptr, consumer_buffer);
        for (float value : {1.0f, 2.0f, 3.0f}) {
          auto produced = graph.run({host(value, "x")}).get("y");
          auto feed     = produced.set_name("device_input");
          auto consumed = device_consumer.run({feed}).get("doubled");
          check(consumed | to_host(backend), std::vector<float>(8, 4 * value));
          check(produced | to_host(backend), std::vector<float>(8, 2 * value));
        }
        auto first        = graph.run({host(3, "x")});
        auto first_y      = first.get("y") | to_host(backend);
        auto first_square = first.get("square") | to_host(backend);
        auto second       = graph.run({host(4, "x")});
        auto second_y     = second.get("y") | to_host(backend);
        check(first_y, std::vector<float>(8, 6));
        check(first_square, std::vector<float>(8, 9));
        check(second_y, std::vector<float>(8, 8));
        auto result   = graph.run({host(5, "x")});
        retained_host = result.get("y") | to_host(backend);
        check(*retained_host, std::vector<float>(8, 10));
        // Feedback uses the readback, independent of earlier Device outputs.
        auto feed       = first_y.set_name("x");
        auto feedback   = graph.run({feed});
        auto feedback_y = feedback.get("y") | to_host(backend);
        check(feedback_y, std::vector<float>(8, 12));
      }
      // Two shape groups, each sharing its own arena. Device outputs bridge
      // the groups without CPU readback or overlapping producer storage.
      std::vector<Backend::Graph> producers, consumers;
      size_t producer_input_bytes = 0, producer_output_bytes = 0,
             consumer_bytes = 0;
      for (int rows : {8, 16}) {
        auto input = op::create_input({rows}, DType::FP32).set_name("x");
        producers.push_back(backend.build(
          forch::Graph({op::add(input, input).set_name("embedding")})));
        auto embedded =
          op::create_input({rows}, DType::FP32, op::InputPlacement::Device)
            .set_name("embedding");
        consumers.push_back(backend.build(
          forch::Graph({op::mul(embedded, embedded).set_name("result")})));
        producers.back().compile();
        consumers.back().compile();
        producer_input_bytes  = std::max(producer_input_bytes,
           producers.back().memory_requirements().input_bytes);
        producer_output_bytes = std::max(producer_output_bytes,
          producers.back().memory_requirements().output_bytes);
        consumer_bytes =
          std::max(consumer_bytes, consumers.back().workspace_size());
      }
      auto producer_input_buffer =
        std::make_shared<Device::Buffer>(device.allocate(producer_input_bytes));
      auto producer_buffer = std::make_shared<forch::Device::Buffer>(
        device.allocate(producer_output_bytes));
      auto consumer_buffer = std::make_shared<forch::Device::Buffer>(
        device.allocate(consumer_bytes));
      for (auto &graph : producers)
        graph.load(producer_input_buffer, producer_buffer);
      for (auto &graph : consumers)
        graph.load(nullptr, consumer_buffer);
      for (int step = 0; step < 6; ++step) {
        const int   i = step % 2, rows = i == 0 ? 8 : 16;
        const float value = float(step + 1);
        auto        input =
          op::load_from_vector(std::vector<float>(rows, value), {rows})
            .set_name("x");
        auto embedding = producers[i].run({input}).get("embedding");
        auto result    = consumers[i].run({embedding}).get("result");
        check(result | to_host(backend),
          std::vector<float>(rows, 4 * value * value));
        check(
          embedding | to_host(backend), std::vector<float>(rows, 2 * value));
      }
      auto consumer = backend.build(forch::Graph({y}));
      consumer.compile();
      {
        const auto memory       = consumer.memory_requirements();
        auto       buffer_input = std::make_shared<forch::Device::Buffer>(
          device.allocate(memory.input_bytes));
        auto buffer_output = std::make_shared<forch::Device::Buffer>(
          device.allocate(memory.output_bytes));
        consumer.load(buffer_input, buffer_output);
      }
      auto feed        = retained_host->set_name("x");
      auto result      = consumer.run({feed});
      auto result_host = result.get("y") | to_host(backend);
      check(result_host, std::vector<float>(8, 20));

      auto identity = backend.build(forch::Graph({x}));
      identity.compile();
      {
        const auto memory       = identity.memory_requirements();
        auto       buffer_input = std::make_shared<forch::Device::Buffer>(
          device.allocate(memory.input_bytes));
        auto buffer_output = std::make_shared<forch::Device::Buffer>(
          device.allocate(memory.output_bytes));
        identity.load(buffer_input, buffer_output);
      }
      auto identity_outputs = identity.run({host(7, "x")});
      auto snapshot         = identity_outputs.get("x") | to_host(backend);
      identity.run({host(8, "x")});
      check(snapshot, std::vector<float>(8, 7));

      auto cache_input =
        op::create_input({8}, DType::FP32, op::InputPlacement::Device)
          .set_name("x");
      auto idx =
        op::create_input({-1}, DType::INT32, op::InputPlacement::Device)
          .set_name("idx");
      auto upd = op::create_input({-1}, DType::FP32, op::InputPlacement::Device)
                   .set_name("upd");
      auto scatter = backend.build(forch::Graph(
        {op::scatter_update()(cache_input, idx, upd).set_name("updated")}));
      scatter.compile();
      {
        const auto memory       = scatter.memory_requirements();
        auto       buffer_input = std::make_shared<forch::Device::Buffer>(
          device.allocate(memory.input_bytes));
        auto buffer_output = std::make_shared<forch::Device::Buffer>(
          device.allocate(memory.output_bytes));
        scatter.load(buffer_input, buffer_output);
      }
      auto cache = host(0, "x") | to_device(backend);
      auto index =
        op::load_from_vector(std::vector<int32_t>{0}, {1}).set_name("idx")
        | to_device(backend);
      auto update = [&](float value) {
        return op::load_from_vector(std::vector<float>{value}, {1})
                 .set_name("upd")
          | to_device(backend);
      };
      auto               first      = scatter.run({cache, index, update(11)});
      auto               saved      = first.get("updated") | to_host(backend);
      auto               second     = scatter.run({cache, index, update(22)});
      auto               updated    = second.get("updated") | to_host(backend);
      auto               cache_host = cache | to_host(backend);
      std::vector<float> expected(8, 0);
      expected[0] = 11;
      check(saved, expected);
      expected[0] = 22;
      check(updated, expected);
      check(cache_host, expected);
    }
    // Host readbacks remain valid independently of graphs and backend lifetime.
    check(*retained_host, std::vector<float>(8, 10));
    std::puts("device_output: PASS");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
