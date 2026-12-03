#include "forch/backend/forch-ge.hpp"
#include "forch/ops/input.hpp"
#include "forch/ops/recurrent_gated_delta_rule.hpp"
#include "forch/ops/reshape.hpp"
#include "forch/ops/scatter_nd_update.hpp"
#include "forch/ops/scatter_update.hpp"
#include "forch/ops/slice.hpp"
#include "multirank/mr_common.hpp"
#include <iostream>

using namespace forch;

void run(GEBackend &backend, const Device &device, const std::string &name,
  int64_t rows, int64_t width, int64_t count, bool constant_iota = false,
  bool alias = false) {
  mr::FeedArena      arena;
  std::vector<float> original(rows * width, 0.25F), updates(count * width);
  for (size_t i = 0; i < updates.size(); ++i)
    updates[i] = float(int(i % 17) - 8) / 32;
  std::vector<int64_t> indices(count);
  for (int64_t i = 0; i < count; ++i)
    indices[i] = constant_iota ? i : rows - 1 - i;
  auto var =
    op::create_input({rows, width}, DType::BF16, op::InputPlacement::Device)
      .set_name("var");
  auto idx = op::create_input({count}, DType::INT64, op::InputPlacement::Device)
               .set_name("idx");
  auto upd =
    op::create_input({count, width}, DType::BF16, op::InputPlacement::Device)
      .set_name("upd");
  auto index  = constant_iota
     ? op::load_from_vector(std::vector<int64_t>(indices), {count})
     : idx;
  auto source = alias ? var : upd;
  auto track  = [](Tensor x) {
    return (
      x | op::slice({op::Slice::Interval{0, 1}, op::Slice::Interval{0, 1}}))
      .set_name("tracker");
  };
  auto a =
    backend.build(Graph({track(op::scatter_update()(var, index, source))})
                    .set_name(name + "_update"));
  auto b = backend.build(Graph({track(op::scatter_nd_update()(var,
                                 index | op::reshape({count, 1}), source))})
                           .set_name(name + "_nd"));
  a.compile();
  b.compile();
  auto out = std::make_shared<Device::Buffer>(
    device.allocate(std::max(a.memory_requirements().output_bytes,
      b.memory_requirements().output_bytes)));
  a.load(nullptr, out);
  b.load(nullptr, out);
  auto iv =
    (op::load_from_vector(std::move(indices), {count}) | to_device(backend))
      .set_name("idx");
  auto uv = (arena.feed({count, width}, DType::BF16, updates, "upd")
    | to_device(backend))
              .set_name("upd");
  auto fresh = [&] {
    return (arena.feed({rows, width}, DType::BF16, original, "var")
      | to_device(backend))
      .set_name("var");
  };
  auto av = fresh(), bv = fresh();
  auto feed = [&](Tensor &v) {
    TensorList f{v};
    if (!constant_iota)
      f.push_back(iv);
    if (!alias)
      f.push_back(uv);
    return f;
  };
  a.run(feed(av));
  b.run(feed(bv));
  for (auto &tensor : {av, bv}) {
    auto host = tensor | to_host(backend);
    auto data = mr::read_back(host.get_data(), rows * width, DType::BF16);
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < width; ++c) {
        auto expected = alias ? 0.25F
          : constant_iota
          ? (r < count ? updates[r * width + c] : 0.25F)
          : (r >= rows - count ? updates[(rows - 1 - r) * width + c] : 0.25F);
        if (data[r * width + c] != expected)
          throw exception("scatter alias/update mismatch");
      }
  }
  std::cout << "PASS scatter updates and aliases: " << name << std::endl;
}
void nd_contract(GEBackend &backend, const Device &device) {
  auto var =
    op::create_input({2, 3, 2}, DType::FP32, op::InputPlacement::Device)
      .set_name("var");
  auto indices = op::load_from_vector(std::vector<int32_t>{0, 2, 1, 0}, {2, 2});
  auto updates = op::load_from_vector(std::vector<float>{1, 2, 3, 4}, {2, 2});
  auto result  = op::scatter_nd_update()(var, indices, updates);
  if (result.shape() != var.shape() || result.dtype() != var.dtype())
    throw exception("ND metadata mismatch");
  auto graph = backend.build(Graph({result}).set_name("nd_depth_two"));
  graph.compile();
  auto output = std::make_shared<Device::Buffer>(
    device.allocate(graph.memory_requirements().output_bytes));
  graph.load(nullptr, output);
  auto input = (op::load_from_vector(std::vector<float>(12, 0), {2, 3, 2})
    | to_device(backend))
                 .set_name("var");
  graph.run({input});
  auto host   = input | to_host(backend);
  auto actual = mr::read_back(host.get_data(), 12, DType::FP32);
  if (actual != std::vector<float>{0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0})
    throw exception("ND depth-two numerical mismatch");
  auto rejects = [&](Tensor idx, Tensor upd) {
    try {
      auto invalid = op::scatter_nd_update()(var, idx, upd);
    } catch (const forch::exception &) {
      return;
    }
    throw exception("ND accepted invalid metadata");
  };
  rejects(op::create_input({2, 2}, DType::FP32), updates);
  rejects(op::create_input({2, 4}, DType::INT32), updates);
  rejects(indices, op::create_input({2, 3}, DType::FP32));
  rejects(indices, op::create_input({2, 2}, DType::BF16));
  std::cout << "PASS ND INT32 depth-two updates and metadata rejection"
            << std::endl;
}

// Check the actual GE reference-output contract before removing a write-back.
void recurrent_alias(GEBackend &backend, const Device &device) {
  mr::FeedArena arena;
  auto          q = arena.feed(
    {4, 2, 32}, DType::BF16, std::vector<float>(4 * 2 * 32, 0.03125F), "q");
  auto v = arena.feed(
    {4, 4, 32}, DType::BF16, std::vector<float>(4 * 4 * 32, 0.5F), "v");
  std::vector<float> beta_values(16, 0.5F);
  std::fill(
    beta_values.begin() + 12, beta_values.end(), 0.F); // Idle fourth slot.
  auto beta = arena.feed({4, 4}, DType::BF16, beta_values, "beta");
  // The kernel takes per-sequence lengths, not cumulative offsets.
  auto lengths = op::load_from_vector(std::vector<int32_t>{1, 1, 1, 1}, {4});
  auto indices = op::load_from_vector(std::vector<int32_t>{0, 1, 2, 3}, {4});
  auto state =
    op::create_input({4, 4, 32, 32}, DType::BF16, op::InputPlacement::Device)
      .set_name("state");
  auto pair = op::recurrent_gated_delta_rule(0.1767766953F, false)(
    q, q, v, beta, state, lengths, indices);
  auto graph = backend.build(
    Graph({pair.out, pair.ref_state}).set_name("recurrent_alias"));
  graph.compile();
  auto output = std::make_shared<Device::Buffer>(
    device.allocate(graph.memory_requirements().output_bytes));
  graph.load(nullptr, output);
  auto input = (arena.feed({4, 4, 32, 32}, DType::BF16,
                  std::vector<float>(4 * 4 * 32 * 32, 0.25F), "state")
    | to_device(backend))
                 .set_name("state");
  std::vector<float> previous(4 * 4 * 32 * 32, 0.25F);
  for (int i = 0; i < 3; ++i) {
    auto result      = graph.run({input});
    auto state_host  = input | to_host(backend);
    auto result_host = result[1] | to_host(backend);
    auto actual =
      mr::read_back(state_host.get_data(), previous.size(), DType::BF16);
    auto expected =
      mr::read_back(result_host.get_data(), previous.size(), DType::BF16);
    if (actual != expected || actual == previous)
      throw exception("Recurrent GDN did not update its Device input in place");
    // All 32 keys are 1/32, so k*S == S for these uniform states.
    // S' = S + k * beta * (v - k*S), quantized once to BF16.
    for (size_t j = 0; j < actual.size(); ++j) {
      float want = previous[j];
      if (j < 3 * 4 * 32 * 32)
        want = mr::bf16_to_f32(
          mr::f32_to_bf16(want + 0.03125F * 0.5F * (0.5F - want)));
      if (actual[j] != want)
        throw exception("Recurrent GDN state differs from CPU recurrence or "
                        "changed idle slot");
    }
    previous = actual;
  }
  std::cout << "PASS recurrent state input updated in place across 3 runs "
               "without scatter"
            << std::endl;
}
int main() {
  try {
    auto      device = AscendDevice::from_env();
    GEBackend backend(device);
    nd_contract(backend, device);
    recurrent_alias(backend, device);
    run(backend, device, "small_partial", 8, 16, 3);
    run(backend, device, "gdn_state", 64, 24 * 128 * 128, 64);
    run(backend, device, "gdn_state_iota", 64, 24 * 128 * 128, 64, true);
    run(backend, device, "gdn_state_alias", 64, 24 * 128 * 128, 64, true, true);
    run(backend, device, "gdn_conv", 64, 5120 * 4, 64);
    run(backend, device, "kv_decode", 65536, 512, 64);
    run(backend, device, "kv_prefill", 65536, 512, 192);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
