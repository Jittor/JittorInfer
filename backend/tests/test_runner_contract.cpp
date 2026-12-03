// Host-only checks for token packing, shared write rows, attention metadata
// and block tables. Expected values are explicit, not derived from the
// implementation.
#include "../bin/config.hpp"
#include "../cache/attention-metadata.hpp"
#include "../cache/gdn.hpp"
#include "../engine/config.hpp"
#include "../engine/model-runner.hpp"
#include "../models/common/attention/eager-attention-gdn-decode.hpp"
#include "../models/common/runner.hpp"
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F>
void rejects(F &&fn) {
  bool rejected = false;
  try {
    fn();
  } catch (const std::exception &) {
    rejected = true;
  }
  require(rejected, "expected invalid input to be rejected");
}
template <class T>
std::vector<T> values(const forch::Tensor &tensor) {
  auto *host = dynamic_cast<const forch::op::Const *>(tensor.get_op());
  require(host != nullptr, "expected host tensor");
  int64_t count = 1;
  for (auto d : tensor.shape())
    count *= d;
  const auto *data = reinterpret_cast<const T *>(host->buffer());
  return {data, data + count};
}
const forch::Tensor &named(
  const forch::TensorList &list, const std::optional<forch::Tensor> &input) {
  for (const auto &t : list)
    if (t.get_name() == input->get_name())
      return t;
  throw std::runtime_error("metadata input was not fed");
}
// Positions are committed through the public API, as runners do.
void advance(cache::SlotMap &map, std::vector<int64_t> counts) {
  std::vector<std::vector<int64_t>> tokens;
  cache::SlotTokens                 spans;
  for (auto count : counts)
    tokens.emplace_back(count, 7);
  for (auto &row : tokens)
    spans.push_back(row);
  map.reserve(counts);
  map.commit(spans);
}

void packing() {
  using namespace finer;
  std::vector<int64_t>          a{11, 12, 13}, b{21};
  std::vector<engine::SlotStep> slots{{10, a}, {0, {}}, {20, b}};
  auto batch = engine::pack_tokens({"packed", 8, 0, true}, slots, 3, false);
  require(batch.ids == std::vector<int64_t>({11, 12, 13, 21, 0, 0, 0, 0}),
    "packed token order");
  require(batch.output_rows == std::vector<int64_t>({2, -1, 3}),
    "packed last-token rows");
  slots = {{0, {}}, {8, b}, {9, b}};
  batch = engine::pack_tokens({"decode", 3, 1, true}, slots, 3, true);
  require(batch.ids == std::vector<int64_t>({0, 21, 21}), "slot token order");
  require(
    batch.output_rows == std::vector<int64_t>({-1, 1, 2}), "slot output rows");
  rejects([&] { engine::pack_tokens({"bad", 2, 0, true}, slots, 3, true); });
  rejects([&] { engine::pack_tokens({"bad", 1, 0, true}, slots, 3, false); });
  slots = {{10, a}, {0, {}}, {20, b}};
  batch = engine::pack_tokens({"slot_prefill", 24, 8, true}, slots, 3, true);
  require(batch.ids[0] == 11 && batch.ids[2] == 13 && batch.ids[16] == 21
      && batch.ids[8] == 0,
    "prefill retains fixed per-slot rows");
  require(batch.output_rows == std::vector<int64_t>({2, -1, 16}),
    "prefill output rows skip slot padding");
}

// Every real/padding destination of 3 slots x {compact, slot-ordered} x
// active subsets, for unaligned, guard-aligned and exactly aligned slots.
size_t write_rows() {
  size_t checked = 0;
  for (const auto capacity : {int64_t{5}, int64_t{127}, int64_t{128}})
    for (const auto block : {int64_t{0}, int64_t{128}}) {
      cache::DenseSlotMap map(3, capacity, block);
      advance(map, {2, 3, 4});
      const auto                 stride  = map.slot_stride();
      const std::vector<int64_t> padding = !block
        ? std::vector<int64_t>{3 * capacity, 3 * capacity, 3 * capacity}
        : capacity == 127
        ? std::vector<int64_t>{127, 255, 383}
        : std::vector<int64_t>{capacity, capacity + 1, capacity + 2};
      require(map.storage_rows() == (block ? 3 * stride : 3 * capacity + 1),
        "dense storage rows");
      for (int bits = 0; bits < 8; ++bits) {
        const std::vector<int64_t> counts{
          bits & 1, (bits >> 1) & 1, (bits >> 2) & 1};
        const std::vector<int64_t> positions{2, 3, 4};
        std::vector<int64_t>       compact, ordered(3);
        for (int64_t sid = 0; sid < 3; ++sid)
          if (counts[sid])
            compact.push_back(sid * stride + positions[sid]);
        int64_t next = 0;
        for (int64_t sid = 0; sid < 3; ++sid) {
          if (counts[sid]) {
            ordered[sid] = sid * stride + positions[sid];
          } else {
            ordered[sid] = padding[next++];
            compact.push_back(ordered[sid]);
          }
        }
        require(map.write_rows(counts, 3, cache::PackType::Compact) == compact,
          "compact destinations changed");
        require(
          map.write_rows(counts, 3, cache::PackType::SlotOrdered) == ordered,
          "slot-ordered destinations changed");
        checked += 2;
      }
      rejects(
        [&] { map.write_rows({2, 0, 0}, 3, cache::PackType::SlotOrdered); });
      rejects(
        [&] { map.write_rows({1, 0, 0}, 2, cache::PackType::SlotOrdered); });
      rejects(
        [&] { map.write_rows({-1, 0, 0}, 3, cache::PackType::SlotOrdered); });
      rejects([&] { map.write_rows({0, 0}, 3, cache::PackType::Compact); });
      map.reset_slot(0);
      map.reset_slot(1);
      map.reset_slot(2);
      advance(map, {capacity, capacity - 1, 0});
      require(map.write_rows({0, 1, 0}, 3, cache::PackType::SlotOrdered)
          == std::vector<int64_t>{padding[0], stride + capacity - 1,
            padding[1]},
        "near-full guard mapping changed");
      rejects(
        [&] { map.write_rows({1, 0, 0}, 3, cache::PackType::SlotOrdered); });
    }
  return checked;
}

void token_metadata() {
  for (bool paged : {false, true}) {
    cache::SlotMapConfig cfg;
    cfg.slots      = 3;
    cfg.capacity   = 256;
    cfg.block_size = 128;
    cfg.num_pages  = 6;
    cfg.paged      = paged;
    auto map       = cache::make_slot_map(cfg);
    advance(*map, {10, 20, 30});
    cache::AttentionMetadata meta(*map, cache::AttentionVariant::Full);
    const auto              &in = meta.inputs(8);
    map->reserve({3, 0, 2});
    forch::TensorList feed;
    meta.feed({3, 0, 2}, 8, cache::PackType::Compact,
      cache::AttentionType::TokenBSND, feed);
    require(values<int64_t>(named(feed, in.token_kv_lengths))
        == std::vector<int64_t>({11, 12, 13, 31, 32, 1, 1, 1}),
      "TokenBSND encodes causal boundaries and neutral padding lengths");
    const auto blocks = values<int32_t>(named(feed, in.token_block_table));
    const auto slots  = map->block_table(3);
    for (int row = 0; row < 8; ++row)
      for (int col = 0; col < 3; ++col)
        require(blocks[row * 3 + col]
            == (row < 3   ? slots[col]
                : row < 5 ? slots[6 + col]
                          : 0),
          "TokenBSND routes compact queries to the owning slot pages");
    rejects([&] {
      meta.feed({1, 0, 1}, 8, cache::PackType::SlotOrdered,
        cache::AttentionType::TokenBSND, feed);
    });
  }
}

void full_metadata() {
  // Two maps with different capacities and cursors stay independent.
  cache::DenseSlotMap x_map(3, 64, 128), y_map(3, 256, 128);
  advance(x_map, {10, 20, 30});
  advance(y_map, {100, 120, 180});
  cache::AttentionMetadata x(x_map, cache::AttentionVariant::Full, "x"),
    y(y_map, cache::AttentionVariant::Full, "y");
  const auto       &xd = x.inputs(3);
  const auto       &yd = y.inputs(3);
  forch::TensorList xi, yi;
  x.feed(
    {0, 1, 1}, 3, cache::PackType::SlotOrdered, cache::AttentionType::BSND, xi);
  y.feed(
    {0, 1, 1}, 3, cache::PackType::SlotOrdered, cache::AttentionType::BSND, yi);
  require(values<int64_t>(named(xi, xd.decode_kv_lengths))
      == std::vector<int64_t>({1, 21, 31}),
    "short cache lengths");
  require(values<int64_t>(named(yi, yd.decode_kv_lengths))
      == std::vector<int64_t>({1, 121, 181}),
    "long cache lengths");
  require(xd.decode_kv_lengths->get_name() != yd.decode_kv_lengths->get_name(),
    "independent metadata names");
  x_map.reset_slot(1);
  xi.clear();
  x.feed(
    {0, 1, 1}, 3, cache::PackType::SlotOrdered, cache::AttentionType::BSND, xi);
  require(values<int64_t>(named(xi, xd.decode_kv_lengths))
      == std::vector<int64_t>({1, 1, 31}),
    "reset uses map cursor");
  require(values<int64_t>(named(xi, xd.write_rows))
      == std::vector<int64_t>({64, 128, 256 + 30}),
    "write rows follow cursors and guards");

  const auto &xp = x.inputs(8);
  xi.clear();
  x.feed({3, 0, 2}, 8, cache::PackType::Compact, cache::AttentionType::TND, xi);
  require(values<int64_t>(named(xi, xp.query_lengths))
      == std::vector<int64_t>({3, 3, 5, 8}),
    "dummy query budget");
  require(values<int64_t>(named(xi, xp.kv_lengths))
      == std::vector<int64_t>({13, 0, 32, 3}),
    "independent prefill cursor");
  require(xp.block_table->shape() == forch::Shape{4, 1}
      && values<int32_t>(*xp.block_table) == std::vector<int32_t>({0, 1, 2, 0}),
    "dense TND table is a constant with a dummy row");

  const auto &chunk = x.inputs(24);
  xi.clear();
  x.feed({3, 0, 2}, 24, cache::PackType::SlotOrdered,
    cache::AttentionType::BSND, xi);
  require(values<int64_t>(named(xi, chunk.decode_kv_lengths))
      == std::vector<int64_t>({13, 1, 32}),
    "BSND chunk lengths exclude per-slot padding");
  require(chunk.decode_mask->shape() == forch::Shape{3, 1, 8, 128},
    "BSND chunk uses a per-slot causal mask");
  const auto cm = values<int8_t>(named(xi, chunk.decode_mask));
  require(cm[12] == 1 && cm[128 + 11] == 0 && cm[128 + 12] == 1,
    "BSND chunk masks future tokens inside the chunk");

  // Eager/DenseFIA masks cover physical rows of the shared pool.
  const auto &x5 = x.inputs(5);
  const auto &y7 = y.inputs(7);
  xi.clear();
  yi.clear();
  x.feed(
    {3, 0, 2}, 5, cache::PackType::Compact, cache::AttentionType::Eager, xi);
  y.feed(
    {3, 0, 2}, 7, cache::PackType::Compact, cache::AttentionType::Eager, yi);
  require(xi.size() == 2 && yi.size() == 2
      && named(xi, x5.eager_mask).shape()
        == forch::Shape{5, x_map.storage_rows()}
      && named(yi, y7.eager_mask).shape()
        == forch::Shape{7, y_map.storage_rows()},
    "eager feeds write rows plus one mask of graph budget x pool rows");
  forch::TensorList dense;
  x.feed({3, 0, 2}, 5, cache::PackType::Compact, cache::AttentionType::DenseFIA,
    dense);
  require(dense.size() == 2
      && named(dense, x5.fia_mask).dtype() == forch::DType::INT8,
    "DenseFIA feeds its INT8 mask rather than lengths");

  const auto fv = values<float>(
    x.mask({3, 0, 2}, 7, cache::PackType::Compact, forch::DType::FP32));
  const auto iv = values<int8_t>(
    x.mask({3, 0, 2}, 7, cache::PackType::Compact, forch::DType::INT8));
  const auto width = x_map.storage_rows();
  require(fv[10] == 0 && std::isinf(fv[11]) && fv[11] < 0
      && fv[2 * width + 12] == 0 && std::isinf(fv[2 * width + 13]),
    "causal prefix grows within the slot");
  require(fv[3 * width + 256 + 30] == 0 && std::isinf(fv[3 * width + 255])
      && std::isinf(fv[3 * width + 256 + 31]) && std::isinf(fv[64])
      && std::isinf(fv[128]),
    "slot isolation and guards stay masked");
  for (int64_t row = 5; row < 7; ++row)
    for (int64_t col = 0; col < width; ++col)
      require(col == 0 ? fv[row * width + col] == 0
                       : std::isinf(fv[row * width + col]),
        "padding rows attend only position zero");
  for (int64_t i = 0; i < 7 * width; ++i)
    require(iv[i] == (std::isinf(fv[i]) ? 1 : 0),
      "eager and FIA masks have identical visibility");
  rejects([&] {
    x.mask({3, 0, 2}, 4, cache::PackType::Compact, forch::DType::FP32);
  });
  rejects([&] {
    x.mask({65, 0, 0}, 65, cache::PackType::Compact, forch::DType::FP32);
  });
  rejects([&] {
    x.mask({1, 0, 0}, 1, cache::PackType::Compact, forch::DType::BF16);
  });
  require(&xp == &x.inputs(8), "stable memoized tensor group");
  rejects([&] { x.inputs(0); });
  rejects([&] {
    forch::TensorList in;
    x.feed(
      {8, 0, 1}, 8, cache::PackType::Compact, cache::AttentionType::TND, in);
  });
  rejects([&] {
    forch::TensorList in;
    x.feed({1, 1, 1}, 8, cache::PackType::SlotOrdered,
      cache::AttentionType::BSND, in);
  });
  rejects([&] {
    forch::TensorList in;
    x.feed({0, 1, 1}, 3, cache::PackType::SlotOrdered,
      cache::AttentionType::PagedBSND, in);
  });
  cache::DenseSlotMap      eager_map(3, 64, 0);
  cache::AttentionMetadata eager(eager_map, cache::AttentionVariant::Full);
  eager.inputs(3);
  rejects([&] {
    forch::TensorList in;
    eager.feed({1, 1, 1}, 3, cache::PackType::SlotOrdered,
      cache::AttentionType::BSND, in);
  });
}

void paged_metadata() {
  cache::SlotMapConfig cfg;
  cfg.slots      = 2;
  cfg.capacity   = 256;
  cfg.block_size = 128;
  cfg.paged      = true;
  cfg.num_pages  = 4;
  cache::PagedSlotMap      map(cfg);
  cache::AttentionMetadata full(map, cache::AttentionVariant::Full, "full");
  cache::AttentionMetadata mla(map, cache::AttentionVariant::MLA, "mla");
  const auto              &fp = full.inputs(8);
  const auto              &md = mla.inputs(2);
  require(!dynamic_cast<const forch::op::Const *>(fp.block_table->get_op()),
    "paged tables are runtime inputs");
  // Slot 1 takes two pages, slot 0 one: allocation order is deterministic.
  map.reserve({0, 129});
  map.reserve({1, 129});
  forch::TensorList in;
  full.feed({1, 0}, 8, cache::PackType::Compact, cache::AttentionType::TND, in);
  const auto table = values<int32_t>(named(in, fp.block_table));
  require(table.size() == 3 * 3 && table[0] == 3 && table[3] == 1
      && table[4] == 2 && table[6] == 0 && table[8] == 0,
    "paged table maps slots and dummy rows to physical pages");
  const auto rows = values<int64_t>(named(in, fp.write_rows));
  require(rows[0] == 3 * 128 && rows[1] == 5 * 128 && rows[7] == 5 * 128 + 6,
    "paged writes use page rows and a separate padding region");
  require(map.storage_rows() == (1 + 4 + 2) * 128,
    "paged pool = dummy + data + padding pages");
  map.commit({std::span<const int64_t>{}, std::span<const int64_t>{}});
  advance(map, {1, 129});
  in.clear();
  mla.feed({0, 1}, 2, cache::PackType::SlotOrdered,
    cache::AttentionType::PagedBSND, in);
  require(in.size() == 3
      && values<int64_t>(named(in, md.decode_kv_lengths))
        == std::vector<int64_t>({1, 130}),
    "paged MLA decode feeds rows, independent lengths and the slot table");
  require(md.decode_mask->shape() == forch::Shape{2, 1, 384},
    "MLA mask spans one slot stride");

  // Multi-query paged causal BSND omits decode_mask and sets kv_len = pos + W
  // for active slots (including 1 < W near-context-end fallback) and W for
  // idle.
  const auto &fv = full.inputs(8);
  require(!fv.decode_mask, "paged multi-query full BSND omits decode_mask");
  in.clear();
  full.feed({1, 0}, 8, cache::PackType::SlotOrdered,
    cache::AttentionType::PagedBSND, in);
  require(in.size() == 3
      && values<int64_t>(named(in, fv.decode_kv_lengths))
        == std::vector<int64_t>({5, 4}),
    "paged causal BSND feeds rows, pos+W/W lengths and slot table only");
  // Advance slot 0 to pos=255 (1 token from capacity=256) and verify 1-token
  // fallback fits strictly within slot_stride=384.
  advance(map, {254, 0});
  in.clear();
  full.feed({1, 0}, 8, cache::PackType::SlotOrdered,
    cache::AttentionType::PagedBSND, in);
  require(values<int64_t>(named(in, fv.decode_kv_lengths))
      == std::vector<int64_t>({259, 4}),
    "near-context-end 1-token fallback sets kv_len = pos + W <= slot_stride");

  // Unaligned capacity where capacity - 1 + W > slot_stride falls back safely
  // to explicit decode_mask instead of exceeding block_table columns.
  cache::SlotMapConfig tight_cfg = cfg;
  tight_cfg.capacity             = 255;
  cache::PagedSlotMap      tight_map(tight_cfg);
  cache::AttentionMetadata tight_full(tight_map, cache::AttentionVariant::Full);
  require(tight_full.inputs(16).decode_mask.has_value(),
    "tight unaligned capacity falls back to explicit decode_mask");
}

void dense_mla_workaround() {
  cache::DenseSlotMap      map(2, 128, 128);
  cache::AttentionMetadata mla(map, cache::AttentionVariant::MLA);
  advance(map, {5, 40});
  const auto       &in = mla.inputs(2);
  forch::TensorList out;
  mla.feed(
    {1, 0}, 2, cache::PackType::SlotOrdered, cache::AttentionType::BSND, out);
  require(values<int64_t>(named(out, in.decode_kv_lengths))
      == std::vector<int64_t>({6, 6}),
    "dense MLA scans one uniform length");
  const auto mask = values<int8_t>(named(out, in.decode_mask));
  require(mask[5] == 0 && mask[6] == 1 && mask[256] == 0 && mask[257] == 1,
    "dense MLA masks each slot's real length");
  rejects([&] {
    forch::TensorList bad;
    mla.inputs(4);
    mla.feed(
      {1, 0}, 4, cache::PackType::SlotOrdered, cache::AttentionType::BSND, bad);
  });
}
void gdn_compact_metadata() {
  cache::GDNMetadata meta(3, 4);
  const auto        &in = meta.inputs(12, cache::PackType::Compact);
  forch::TensorList  feed;
  meta.feed({7, 2, 1}, 12, cache::PackType::Compact, feed);
  require(
    values<int32_t>(named(feed, in.lengths)) == std::vector<int32_t>({7, 2, 3}),
    "compact GDN attaches padding to last active sequence");
  require(values<float>(named(feed, in.valid))
      == std::vector<float>({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0}),
    "compact GDN masks only tail padding");
  auto read = values<int64_t>(named(feed, in.conv_read));
  require(std::vector<int64_t>(read.begin() + 28, read.begin() + 32)
      == std::vector<int64_t>({5, 6, 7, 19}),
    "new sequence starts with its own convolution history");
  require(values<int64_t>(named(feed, in.conv_write))
      == std::vector<int64_t>({15, 16, 17, 18, 6, 7, 19, 20, 9, 10, 11, 21}),
    "convolution history ends at each last real token");
  feed.clear();
  meta.feed({7, 0, 1}, 12, cache::PackType::Compact, feed);
  require(
    values<int32_t>(named(feed, in.lengths)) == std::vector<int32_t>({7, 0, 5}),
    "idle middle slot has no token rows");
  require(
    values<float>(named(feed, in.active)) == std::vector<float>({1, 0, 1}),
    "idle state must be preserved explicitly");
  auto write = values<int64_t>(named(feed, in.conv_write));
  require(std::vector<int64_t>(write.begin() + 4, write.begin() + 8)
      == std::vector<int64_t>({4, 5, 6, 7}),
    "idle convolution history remains unchanged");
  feed.clear();
  meta.feed({0, 7, 0}, 12, cache::PackType::Compact, feed);
  require(values<int32_t>(named(feed, in.lengths))
      == std::vector<int32_t>({0, 12, 0}),
    "padding belongs to last active slot, not necessarily last slot");
  rejects([&] { meta.feed({13, 0, 0}, 12, cache::PackType::Compact, feed); });
  rejects([&] { meta.feed({-1, 2, 0}, 12, cache::PackType::Compact, feed); });
  rejects([&] { meta.feed({1, 2}, 12, cache::PackType::Compact, feed); });

  cache::GDNMetadata eager(3, 4, {.eager_prefill = true});
  for (const int64_t width : {2, 5}) {
    const auto &layout = eager.inputs(width, cache::PackType::Compact);
    auto        q = forch::op::create_input({width, 1, 2}, forch::DType::BF16);
    auto        beta = forch::op::create_input({width, 1}, forch::DType::BF16);
    auto        g    = forch::op::create_input({width, 1}, forch::DType::FP32);
    auto state = forch::op::create_input({3, 1, 2, 2}, forch::DType::FP32);
    auto [output, next] =
      finer::models::eager_attention_gdn_prefill(q, q, q, beta, g, state,
        layout.valid, *layout.eager_slots, *layout.eager_state_rows);
    require(output.shape() == q.shape() && next.shape() == state.shape(),
      "eager GDN output and state retain their independent graph sizes");
    feed.clear();
    eager.feed({0, 1, 1}, width, cache::PackType::Compact, feed);
    auto source = std::vector<int64_t>{1, 2};
    source.resize(std::min<int64_t>(width, 3));
    require(values<int64_t>(named(feed, layout.eager_slots)) == source,
      "eager prefill gathers states in compact row order");
    require(values<int64_t>(named(feed, layout.eager_state_rows))
        == std::vector<int64_t>({0, 3, 4}),
      "eager prefill keeps the saved state of the paused slot");
    rejects(
      [&] { eager.feed({0, 2, 0}, width, cache::PackType::Compact, feed); });
  }
}
void gdn_inplace_block_metadata() {
  cache::GDNMetadata meta(3, 4, {.block_state = true, .inplace_decode = true});
  const auto        &dec = meta.inputs(3, cache::PackType::SlotOrdered);
  const auto        &pf  = meta.inputs(12, cache::PackType::Compact);
  require(dec.state_inplace && !pf.state_inplace,
    "inplace decode must enable only on single-token slot-ordered decode");
  require(dec.indices
      && !dynamic_cast<const forch::op::Const *>(dec.indices->get_op()),
    "block-pool inplace decode requires runtime ssm_state_indices");
  meta.set_state_blocks({5, 2, 7}, {8, 2, 9});
  forch::TensorList feed;
  meta.feed({1, 0, 1}, 3, cache::PackType::SlotOrdered, feed);
  require(values<int32_t>(named(feed, dec.indices))
      == std::vector<int32_t>({8, 2, 9}),
    "block-pool inplace decode must index write_blocks");
  require(values<int64_t>(named(feed, dec.state_read))
      == std::vector<int64_t>({5, 2, 7}),
    "state_read must remain fed for convolution history");
  require(values<int64_t>(named(feed, dec.state_write))
      == std::vector<int64_t>({8, 2, 9}),
    "state_write must remain fed for convolution writeback");
}

void multi_bucket_config_and_subset_compaction() {
  // 1. Scalar & array parsing for decode_num_seqs & prefill_graph_num_tokens.
  const finer::engine::EngineConfig scalar(
    nlohmann::json{{"decode_num_seqs", 4}, {"prefill_graph_num_tokens", 256}});
  require(scalar.decode_num_seqs() == 4
      && scalar.decode_seq_buckets == std::vector<int64_t>({4})
      && scalar.prefill_graph_num_tokens() == 256
      && scalar.prefill_token_budgets == std::vector<int64_t>({256}),
    "scalar config buckets mismatch");

  const finer::engine::EngineConfig multi(
    nlohmann::json{{"decode_num_seqs", {8, 2, 4}},
      {"prefill_graph_num_tokens", {512, 128, 256}},
      {"kv_cache", {{"paged", true}}},
      {"optimization", {{"fuse_attention", true}}}});
  require(multi.decode_num_seqs() == 8
      && multi.decode_seq_buckets == std::vector<int64_t>({2, 4, 8})
      && multi.prefill_graph_num_tokens() == 512
      && multi.prefill_token_budgets == std::vector<int64_t>({128, 256, 512}),
    "array config buckets must sort and expose max");

  // Reject deprecated prefill_token_budgets, duplicates, empty, non-paged
  // multi.
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"prefill_token_budgets", {128, 256}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(nlohmann::json{{"decode_num_seqs", {2, 2}},
      {"kv_cache", {{"paged", true}}},
      {"optimization", {{"fuse_attention", true}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"prefill_graph_num_tokens", nlohmann::json::array()}});
  });
  rejects([&] {
    finer::engine::EngineConfig(nlohmann::json{{"decode_num_seqs", {2, 4}},
      {"kv_cache", {{"paged", false}}},
      {"optimization", {{"fuse_attention", true}}}});
  });

  // 2. Subset slot compaction across pack_tokens, SlotMap, AttentionMetadata,
  //    and GDNMetadata (b=2 < max_slots=4, active slots 1 and 3).
  cache::SlotMapConfig cfg;
  cfg.slots          = 4;
  cfg.capacity       = 256;
  cfg.block_size     = 128;
  cfg.paged          = true;
  cfg.num_pages      = 16;
  cfg.padding_tokens = 16;
  cache::PagedSlotMap        kv(cfg);
  const std::vector<int64_t> init_a{10, 11}, init_b{20, 21, 22};
  kv.reserve({0, 2, 0, 3});
  kv.commit({{}, init_a, {}, init_b});

  const finer::engine::GraphInfo verify_b2{
    "verify_2", 6, 3, true, false, finer::engine::GraphKind::Verify, 2};
  const std::vector<int64_t>           t1{101, 102, 103}, t3{301, 302};
  std::vector<finer::engine::SlotStep> slots(4);
  slots[1]         = {2, t1};
  slots[3]         = {3, t3};
  const auto batch = finer::engine::pack_tokens(verify_b2, slots, 4, true);
  require(batch.active_slots == std::vector<int64_t>({1, 3}),
    "compacted active_slots must select active slots 1 and 3");
  require(batch.output_rows == std::vector<int64_t>({-1, 2, -1, 4}),
    "compacted output_rows must map back to real slot IDs");
  require(batch.ids == std::vector<int64_t>({101, 102, 103, 301, 302, 0}),
    "compacted token IDs mismatch");

  kv.reserve(batch.counts);
  const auto rows = kv.write_rows(batch.counts, batch.width,
    cache::PackType::SlotOrdered, batch.active_slots);
  require(rows[0] == kv.physical_row(1, 2) && rows[2] == kv.physical_row(1, 4)
      && rows[3] == kv.physical_row(3, 3) && rows[4] == kv.physical_row(3, 4)
      && rows[5] == kv.padding_row(0),
    "subset write_rows mismatch");

  cache::AttentionMetadata attn(kv, cache::AttentionVariant::Full);
  const auto              &ain = attn.inputs(6, 2);
  require(!ain.decode_mask, "subset paged verify omits explicit decode_mask");
  forch::TensorList afeed;
  attn.feed(batch.counts, 6, cache::PackType::SlotOrdered,
    cache::AttentionType::PagedBSND, afeed, batch.active_slots);
  require(afeed.size() == 3
      && values<int64_t>(named(afeed, ain.decode_kv_lengths))
        == std::vector<int64_t>({5, 6}),
    "subset paged causal decode_kv_lengths must use pos + width");
  const auto tbl = values<int32_t>(named(afeed, ain.slot_block_table));
  require(tbl.size() == size_t(2 * kv.table_columns())
      && tbl[0] == kv.physical_row(1, 0) / 128
      && tbl[kv.table_columns()] == kv.physical_row(3, 0) / 128,
    "subset slot_block_table must match slots 1 and 3");

  // GDN subset compaction in speculative block-pool mode (b=2 < slots=4).
  cache::GDNMetadata gdn(4, 4, {.block_state = true, .spec_width = 3});
  const auto        &gin = gdn.inputs(6, cache::PackType::SlotOrdered, 2);
  gdn.set_state_blocks({1, 2, 3, 4}, {1, 2, 3, 4});
  gdn.set_spec_blocks({{}, {2, 5, 6}, {}, {4, 7}});
  forch::TensorList gfeed;
  gdn.feed(
    batch.counts, 6, cache::PackType::SlotOrdered, gfeed, batch.active_slots);
  require(values<int64_t>(named(gfeed, gin.state_read))
      == std::vector<int64_t>({2, 4}),
    "subset GDN state_read must match active slots 1 and 3");
  require(values<int32_t>(named(gfeed, gin.indices))
      == std::vector<int32_t>({2, 5, 6, 4, 7, 0}),
    "subset GDN indices mismatch");
  require(values<int64_t>(named(gfeed, gin.spec_conv_write))
      == std::vector<int64_t>({2, 5, 6, 4, 7, 0}),
    "subset GDN spec_conv_write mismatch");

  // 3. 1-to-1 (decode_num_seqs, num_draft) config pairing & validation.
  const auto make_draft = [](nlohmann::json seqs, nlohmann::json nd) {
    return finer::engine::EngineConfig(nlohmann::json{
      {"decode_num_seqs", std::move(seqs)}, {"kv_cache", {{"paged", true}}},
      {"optimization", {{"fuse_attention", true}}},
      {"draft",
        {{"arch", "dflash2"}, {"model", "/tmp/d"},
          {"num_draft", std::move(nd)}}}});
  };
  const auto scalar_draft = make_draft({4, 16, 64}, 5);
  require(scalar_draft.draft.enabled()
      && scalar_draft.draft.draft_buckets == std::vector<int64_t>({5, 5, 5})
      && scalar_draft.draft.num_draft_for_bucket(0) == 5
      && scalar_draft.draft.num_draft_for_bucket(2) == 5,
    "scalar num_draft must broadcast to every decode bucket");

  const auto paired = make_draft({64, 4, 32, 16}, {3, 5, 3, 4});
  require(paired.decode_seq_buckets == std::vector<int64_t>({4, 16, 32, 64})
      && paired.draft.draft_buckets == std::vector<int64_t>({5, 4, 3, 3})
      && paired.draft.num_draft_for_bucket(0) == 5
      && paired.draft.num_draft_for_bucket(1) == 4
      && paired.draft.num_draft_for_bucket(2) == 3
      && paired.draft.num_draft_for_bucket(3) == 3,
    "unsorted (decode_num_seqs, num_draft) pairs must sort together");

  const auto mixed_zero = make_draft({2, 4, 8}, {5, 3, 0});
  require(mixed_zero.draft.enabled()
      && mixed_zero.draft.draft_buckets == std::vector<int64_t>({5, 3, 0})
      && mixed_zero.draft.num_draft_for_bucket(0) == 5
      && mixed_zero.draft.num_draft_for_bucket(2) == 0,
    "mixed positive and zero num_draft array must be accepted");

  // Rejections: length mismatch, all zeros, scalar 0, out of range, empty, dup.
  rejects([&] { make_draft({2, 4, 8}, {5, 3}); });
  rejects([&] { make_draft({2, 4}, {0, 0}); });
  rejects([&] { make_draft({2, 4}, 0); });
  rejects([&] { make_draft({2, 4}, {5, 8}); });
  rejects([&] { make_draft({2, 4}, {-1, 3}); });
  rejects([&] { make_draft({2, 4}, nlohmann::json::array()); });
  rejects([&] { make_draft({4, 4}, {5, 3}); });

  // engine.kv_cache.{gdn_cache_blocks, gdn_checkpoint_policy,
  // gdn_checkpoint_interval} parsing.
  const finer::engine::EngineConfig default_kv_cfg(
    nlohmann::json{{"decode_num_seqs", 4}});
  require(default_kv_cfg.kv_cache.gdn_cache_blocks == 0
      && default_kv_cfg.kv_cache.gdn_checkpoint_policy
        == cache::GDNSnapshotPolicy::Aligned
      && default_kv_cfg.kv_cache.gdn_checkpoint_interval == 0,
    "gdn_cache_blocks, gdn_checkpoint_policy and gdn_checkpoint_interval "
    "defaults mismatch");
  // Legacy config: positive gdn_checkpoint_interval without explicit policy
  // infers Interval.
  const finer::engine::EngineConfig gdn_kv_cfg(
    nlohmann::json{{"decode_num_seqs", 4},
      {"kv_cache",
        {{"paged", true}, {"block_size", 128}, {"gdn_cache_blocks", 320},
          {"gdn_checkpoint_interval", 2048}}}});
  require(gdn_kv_cfg.kv_cache.gdn_cache_blocks == 320
      && gdn_kv_cfg.kv_cache.gdn_checkpoint_policy
        == cache::GDNSnapshotPolicy::Interval
      && gdn_kv_cfg.kv_cache.gdn_checkpoint_interval == 2048,
    "engine.kv_cache GDN fields must infer interval policy");
  const finer::engine::EngineConfig prompt_end_kv_cfg(
    nlohmann::json{{"decode_num_seqs", 4},
      {"kv_cache",
        {{"paged", true}, {"block_size", 128}, {"gdn_cache_blocks", 320},
          {"gdn_checkpoint_policy", "prompt_end"}}}});
  require(prompt_end_kv_cfg.kv_cache.gdn_checkpoint_policy
        == cache::GDNSnapshotPolicy::PromptEnd
      && prompt_end_kv_cfg.kv_cache.gdn_checkpoint_interval == 0,
    "engine.kv_cache must parse prompt_end checkpoint policy");
  const finer::engine::EngineConfig explicit_interval_cfg(
    nlohmann::json{{"decode_num_seqs", 4},
      {"kv_cache",
        {{"paged", true}, {"block_size", 128}, {"gdn_cache_blocks", 320},
          {"gdn_checkpoint_policy", "interval"},
          {"gdn_checkpoint_interval", 1024}}}});
  require(explicit_interval_cfg.kv_cache.gdn_checkpoint_policy
        == cache::GDNSnapshotPolicy::Interval
      && explicit_interval_cfg.kv_cache.gdn_checkpoint_interval == 1024,
    "engine.kv_cache must parse explicit interval checkpoint policy");
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"kv_cache", {{"gdn_cache_blocks", -1}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"kv_cache", {{"gdn_checkpoint_interval", -128}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(nlohmann::json{
      {"kv_cache", {{"block_size", 128}, {"gdn_checkpoint_interval", 100}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(nlohmann::json{
      {"kv_cache", {{"block_size", 128}, {"gdn_checkpoint_interval", 2000}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(nlohmann::json{
      {"kv_cache", {{"gdn_checkpoint_policy", "unknown_policy"}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"kv_cache", {{"gdn_checkpoint_policy", "interval"}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"kv_cache",
        {{"gdn_checkpoint_policy", "prompt_end"},
          {"gdn_checkpoint_interval", 2048}}}});
  });
  rejects([&] {
    finer::engine::EngineConfig(
      nlohmann::json{{"kv_cache",
        {{"gdn_checkpoint_policy", "aligned"},
          {"gdn_checkpoint_interval", 2048}}}});
  });

  // engine.draft.kv_pages parsing and rejection.
  const finer::engine::EngineConfig draft_pages_cfg(
    nlohmann::json{{"decode_num_seqs", 4},
      {"draft",
        {{"arch", "dflash2"}, {"model", "/tmp/d"}, {"num_draft", 3},
          {"kv_pages", 128}}}});
  require(draft_pages_cfg.draft.kv_pages == 128,
    "engine.draft.kv_pages must parse positive values");
  require(scalar_draft.draft.kv_pages == 0,
    "engine.draft.kv_pages must default to 0");
  rejects([&] {
    finer::engine::EngineConfig(nlohmann::json{{"decode_num_seqs", 4},
      {"draft",
        {{"arch", "dflash2"}, {"model", "/tmp/d"}, {"num_draft", 3},
          {"kv_pages", -1}}}});
  });

  // decode_num_seqs > prefill_graph_num_tokens: SlotMap padding budget must
  // still cover a full decode bucket with only 1 active slot (255 padded rows).
  const finer::engine::EngineConfig wide_decode_cfg(
    nlohmann::json{{"decode_num_seqs", 256}, {"prefill_graph_num_tokens", 128},
      {"n_context", 256},
      {"kv_cache", {{"paged", true}, {"num_pages", 512}, {"block_size", 128}}},
      {"optimization", {{"fuse_attention", true}}}});
  cache::SlotMapConfig wide_map_cfg;
  wide_map_cfg.slots      = wide_decode_cfg.decode_num_seqs();
  wide_map_cfg.capacity   = wide_decode_cfg.n_context;
  wide_map_cfg.block_size = wide_decode_cfg.kv_cache.block_size;
  wide_map_cfg.paged      = true;
  wide_map_cfg.num_pages  = wide_decode_cfg.kv_cache.num_pages;
  wide_map_cfg.padding_tokens =
    std::max({wide_decode_cfg.prefill_graph_num_tokens(),
      wide_decode_cfg.decode_num_seqs()});
  auto                 wide_map = cache::make_slot_map(wide_map_cfg);
  std::vector<int64_t> single_active(256, 0);
  single_active[0] = 1;
  wide_map->reserve(single_active);
  const auto wide_rows =
    wide_map->write_rows(single_active, 256, cache::PackType::SlotOrdered);
  require(wide_rows.size() == 256 && wide_map->padding_capacity() >= 256,
    "decode_num_seqs > prefill_graph_num_tokens must not exhaust padding rows");
}

struct HostRuntimeBuffer final : forch::op::Runtime {
  std::vector<uint8_t> bytes;
  forch::Shape         dims;
  forch::DType         type;
  HostRuntimeBuffer(
    std::vector<uint8_t> data, forch::Shape shape, forch::DType dtype)
      : bytes(std::move(data)), dims(std::move(shape)), type(dtype) {}
  forch::Shape shape(const forch::TensorList & = {}) const override {
    return dims;
  }
  forch::DType dtype(const forch::TensorList & = {}) const override {
    return type;
  }
  const void *get_data() const override {
    return bytes.data();
  }
};

template <class T>
forch::Tensor make_runtime_tensor(
  const std::vector<T> &data, forch::Shape shape, forch::DType dtype) {
  std::vector<uint8_t> bytes(data.size() * sizeof(T));
  std::memcpy(bytes.data(), data.data(), bytes.size());
  return forch::Tensor({},
    std::make_unique<HostRuntimeBuffer>(
      std::move(bytes), std::move(shape), dtype));
}

void prefill_output_gather() {
  using namespace finer;
  // Compact prefill batch with active slots 0 and 2, idle slot 1.
  std::vector<int64_t>          a{11, 12, 13}, c{31, 32};
  std::vector<engine::SlotStep> slots{{0, a}, {0, {}}, {5, c}};
  const auto                    batch =
    engine::pack_tokens({"prefill", 16, 0, true}, slots, 3, false);
  require(batch.output_rows == std::vector<int64_t>({2, -1, 4}),
    "compact output_rows baseline");
  require(engine::gather_output_indices(batch.output_rows)
      == std::vector<int64_t>({2, 0, 4}),
    "gather_output_indices must select active last rows and 0 for idle slots");
  require(engine::gather_output_indices({-1, -1, -1})
      == std::vector<int64_t>({0, 0, 0}),
    "all-idle gather_output_indices must stay in bounds at row 0");
  const auto idx_tensor = engine::output_indices_input(batch.output_rows);
  require(idx_tensor.get_name() == "output_indices"
      && idx_tensor.shape() == forch::Shape{3}
      && idx_tensor.dtype() == forch::DType::INT64
      && values<int64_t>(idx_tensor) == std::vector<int64_t>({2, 0, 4}),
    "output_indices_input must produce named INT64 [B] tensor");
  const auto mapped = engine::gathered_output_rows(batch.output_rows);
  require(mapped == std::vector<int64_t>({0, -1, 2}),
    "gathered_output_rows must remap active slots to slot indices");

  // select_output_hidden: passthrough without indices, IndexSelect(0) with
  // them.
  for (auto dtype : {forch::DType::BF16, forch::DType::FP16}) {
    auto hidden = forch::op::create_input({16, 8}, dtype);
    auto pass   = models::select_output_hidden(hidden, std::nullopt);
    require(pass.shape() == forch::Shape{16, 8} && pass.dtype() == dtype,
      "select_output_hidden without indices must pass through");
    auto gathered = models::select_output_hidden(
      hidden, forch::op::create_input({3}, forch::DType::INT64));
    const auto *op =
      dynamic_cast<const forch::op::IndexSelect *>(gathered.get_op());
    require(op && op->dim == 0 && gathered.shape() == forch::Shape{3, 8}
        && gathered.dtype() == dtype,
      "select_output_hidden must apply IndexSelect(0) and preserve dtype");
  }

  // read_topk on gathered [B=3, K=2] outputs extracts active slots at sid and
  // leaves idle slot 1 empty (even with sentinel values at row 1).
  struct MockOutputs {
    forch::Tensor        vals, indices;
    const forch::Tensor &get(const std::string &name) const {
      return name == "vals" ? vals : indices;
    }
  } outputs{
    make_runtime_tensor<float>(
      {1.5F, 0.5F, -99.0F, -99.0F, 3.25F, 2.75F}, {3, 2}, forch::DType::FP32),
    make_runtime_tensor<int64_t>(
      {100, 101, 999, 998, 200, 201}, {3, 2}, forch::DType::INT64)};
  const auto out = engine::read_topk(outputs, mapped, 2);
  require(out.vals[0] == std::vector<float>({1.5F, 0.5F})
      && out.indices[0] == std::vector<int64_t>({100, 101})
      && out.vals[1].empty() && out.indices[1].empty()
      && out.vals[2] == std::vector<float>({3.25F, 2.75F})
      && out.indices[2] == std::vector<int64_t>({200, 201}),
    "read_topk must extract gathered slot rows and skip idle slots");
}

void bin_config_layering() {
  using namespace finer;
  // Minimal serving config: transport, generation, and model_options omitted.
  // ServerConfig must still mirror engine.n_context / decode_num_seqs instead
  // of falling back to 4096 / 4.
  const bin::Config minimal(nlohmann::json{
    {"model", "/models/qwen"},
    {"engine",
      {{"n_context", 131072}, {"decode_num_seqs", {4, 64}},
        {"optimization", {{"fuse_attention", true}}}}},
    {"frontend",
      {{"served_model_name", "qwen"}, {"tool_call_parser", "qwen3_coder"}}}});
  require(minimal.server.max_model_len == 131072
      && minimal.server.decode_num_seqs == 64
      && minimal.server.handshake_address == "tcp://127.0.0.1:29550"
      && minimal.server.vllm_version == "finer-engine-0.1"
      && minimal.server.max_new_tokens == 512,
    "bin::Config must mirror engine limits when transport/generation omitted");
  require(minimal.engine.optimization.gdn_inplace_decode
      && minimal.engine.optimization.scatter_nd_decode,
    "GDN decode optimizations must default to true in engine.optimization");

  // Explicit transport, generation, and optimization overrides.
  const bin::Config full(nlohmann::json{
    {"model", "/models/qwen"},
    {"engine",
      {{"n_context", 8192},
        {"optimization",
          {{"gdn_inplace_decode", false}, {"scatter_nd_decode", false}}}}},
    {"transport",
      {{"handshake_address", "tcp://127.0.0.1:29600"},
        {"vllm_version", "finer-custom"}}},
    {"generation", {{"max_new_tokens", 256}, {"temperature", 0.0}, {"seed", 7}}}});
  require(!full.engine.optimization.gdn_inplace_decode
      && !full.engine.optimization.scatter_nd_decode,
    "engine.optimization must honor explicit false overrides");
  require(full.server.handshake_address == "tcp://127.0.0.1:29600"
      && full.server.vllm_version == "finer-custom"
      && full.server.max_new_tokens == 256 && full.server.temperature == 0.0f
      && full.server.seed == 7,
    "bin::Config must parse explicit transport and generation sections");

  rejects([&] {
    bin::Config(nlohmann::json{{"model", "/m"}, {"transport", "bad"}});
  });
  rejects([&] {
    bin::Config(nlohmann::json{{"model", "/m"}, {"generation", 123}});
  });
  rejects([&] {
    bin::Config(nlohmann::json{{"model", "/m"}, {"model_options", {1, 2}}});
  });
}
} // namespace

int main() {
  try {
    packing();
    bin_config_layering();
    prefill_output_gather();
    gdn_compact_metadata();
    gdn_inplace_block_metadata();
    multi_bucket_config_and_subset_compaction();
    const auto rows = write_rows();
    full_metadata();
    token_metadata();
    paged_metadata();
    dense_mla_workaround();
    std::cout << "PASS runner contract: packing, " << rows
              << " write-row layouts, masks, TND/BSND/MLA metadata, dense and "
                 "paged block tables\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
