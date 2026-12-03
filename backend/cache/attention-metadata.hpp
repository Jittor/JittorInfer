#pragma once

/// AttentionMetadata: everything an attention kernel needs besides Q/K/V,
/// derived once per step from the shared SlotMap and consumed by every layer.
/// Graph-side placeholders are created per token budget; feed() produces only
/// the selected scheme's runtime values. Values come from real cursors and
/// page mappings, so the step's pages must be reserved first.

#include "slot-map.hpp"

#include <forch/exception.hpp>
#include <forch/forch.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/input.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cache {

// Full attention and absorbed MLA bind different decode masks/lengths.
enum class AttentionVariant { Full, MLA };

/// Graph tensors of one token budget T. Builders declare alternatives; only
/// nodes reachable from graph outputs become executable inputs.
struct AttentionInputs {
  int64_t tokens     = 0;
  int64_t slots      = 0;
  int64_t block_size = 0; // Zero for unaligned dense storage.
  // INT64 [T]: scatter destination of each row, shared by every token pool.
  std::optional<forch::Tensor> write_rows;
  std::optional<forch::Tensor> eager_mask;    // FP32 [T, rows], 0 / -inf.
  std::optional<forch::Tensor> fia_mask;      // INT8 [T, rows], 0 / 1.
  std::optional<forch::Tensor> causal_mask;   // INT8 [2048,2048] template.
  std::optional<forch::Tensor> query_lengths; // INT64 [sequences], cumulative.
  std::optional<forch::Tensor> kv_lengths;    // INT64 [sequences].
  std::optional<forch::Tensor> decode_kv_lengths; // INT64 [B].
  // Full: INT8 [B,1,Q,stride] for dense or non-causal multi-query slot chunks
  // (paged causal multi-query uses causal_mask with RightAlignedCausal).
  // MLA: INT8 [B,1,stride], the dense decode workaround.
  std::optional<forch::Tensor> decode_mask;
  // INT32 [sequences, columns] (TND) and [B, columns] (paged BSND). Dense
  // tables never change and are constants; paged tables are fed per step.
  std::optional<forch::Tensor> block_table;
  std::optional<forch::Tensor> slot_block_table;
  // One BSND batch per compact query; length encodes its causal boundary.
  std::optional<forch::Tensor> token_kv_lengths;  // INT64 [T].
  std::optional<forch::Tensor> token_block_table; // INT32 [T, columns].
};

class AttentionMetadata {
public:
  // TND padding queries form dummy sequences of at most this many rows. The
  // dummy KV length stays inside block-table entry zero (one block).
  static constexpr int64_t kDummyChunk = 32;

  AttentionMetadata(const SlotMap &map, AttentionVariant variant,
    std::string name = "attention")
      : map_(map), variant_(variant), name_(std::move(name)) {}

  AttentionVariant variant() const {
    return variant_;
  }

  int64_t tnd_sequences(int64_t tq) const {
    const auto chunk = dummy_chunk();
    return map_.slots() + (tq + chunk - 1) / chunk;
  }

  /// Build-time placeholders for token budget tq (and optional decode bucket
  /// size batch_slots <= map_.slots()), memoized per (tq, b).
  const AttentionInputs &inputs(int64_t tq, int64_t batch_slots = 0) {
    const auto b = batch_slots > 0 ? batch_slots : map_.slots();
    if (b <= 0 || b > map_.slots())
      throw forch::exception("attention metadata: invalid decode bucket size");
    const auto key = std::make_pair(tq, b);
    if (auto it = groups_.find(key); it != groups_.end())
      return it->second;
    if (tq <= 0)
      throw forch::exception(
        "attention metadata: token budget must be positive");
    const auto rows = map_.storage_rows();
    const auto name = name_ + "_t" + std::to_string(tq)
      + (b == map_.slots() ? std::string{} : "_b" + std::to_string(b));
    AttentionInputs in;
    in.tokens     = tq;
    in.slots      = b;
    in.block_size = map_.block_size();
    in.write_rows = forch::op::create_input({tq}, forch::DType::INT64)
                      .set_name(name + "_write_rows");
    in.eager_mask = forch::op::create_input({tq, rows}, forch::DType::FP32)
                      .set_name(name + "_eager_mask");
    in.fia_mask = forch::op::create_input({tq, rows}, forch::DType::INT8)
                    .set_name(name + "_fia_mask");
    in.causal_mask       = causal_template();
    const auto sequences = tnd_sequences(tq);
    in.query_lengths = forch::op::create_input({sequences}, forch::DType::INT64)
                         .set_name(name + "_query_lengths");
    in.kv_lengths = forch::op::create_input({sequences}, forch::DType::INT64)
                      .set_name(name + "_kv_lengths");
    in.decode_kv_lengths = forch::op::create_input({b}, forch::DType::INT64)
                             .set_name(name + "_decode_kv_lengths");
    if (map_.block_size()) {
      const auto stride = map_.slot_stride();
      if (variant_ == AttentionVariant::MLA)
        in.decode_mask =
          forch::op::create_input({b, 1, stride}, forch::DType::INT8)
            .set_name(name + "_decode_mask");
      else if (tq > b && tq % b == 0 && !paged_causal_bsnd(tq, b))
        in.decode_mask =
          forch::op::create_input({b, 1, tq / b, stride}, forch::DType::INT8)
            .set_name(name + "_decode_mask");
      in.block_table = table_input(sequences);
      if (b == map_.slots() || map_.paged())
        in.slot_block_table = table_input(b);
      if (variant_ == AttentionVariant::Full) {
        in.token_kv_lengths = forch::op::create_input({tq}, forch::DType::INT64)
                                .set_name(name + "_token_kv_lengths");
        in.token_block_table = forch::op::create_input(
          {tq, map_.table_columns()}, forch::DType::INT32)
                                 .set_name(name + "_token_blocks");
      }
    }
    return groups_.emplace(key, std::move(in)).first->second;
  }

  /// Runtime values for one step plan under the selected scheme.
  void feed(const std::vector<int64_t> &counts, int64_t tq, PackType pack,
    AttentionType type, forch::TensorList &out,
    std::span<const int64_t> active_slots = {}) const {
    const auto  b  = active_slots.empty()
        ? map_.slots()
        : static_cast<int64_t>(active_slots.size());
    const auto &in = groups_.at({tq, b});
    out.push_back(forch::op::load_from_vector(
      map_.write_rows(counts, tq, pack, active_slots), {tq})
        .set_name(in.write_rows->get_name()));
    switch (type) {
    case AttentionType::Eager:
      out.push_back(build_mask(counts, tq, pack, forch::DType::FP32)
          .set_name(in.eager_mask->get_name()));
      return;
    case AttentionType::DenseFIA:
      out.push_back(build_mask(counts, tq, pack, forch::DType::INT8)
          .set_name(in.fia_mask->get_name()));
      return;
    case AttentionType::TND:
      require_aligned(type);
      if (pack != PackType::Compact)
        throw forch::exception("TND requires compact packing");
      feed_tnd(in, counts, tq, out);
      if (map_.paged())
        out.push_back(table(in.block_table->get_name(), tnd_sequences(tq)));
      return;
    case AttentionType::TokenBSND:
      require_aligned(type);
      if (variant_ != AttentionVariant::Full || pack != PackType::Compact)
        throw forch::exception("TokenBSND requires compact full attention");
      feed_token_bsnd(in, counts, tq, out);
      return;
    case AttentionType::BSND:
    case AttentionType::PagedBSND:
      require_aligned(type);
      if (pack != PackType::SlotOrdered)
        throw forch::exception("BSND requires slot-ordered packing");
      if ((type == AttentionType::PagedBSND) != map_.paged())
        throw forch::exception(
          "attention metadata: BSND storage does not match the pool");
      if (variant_ == AttentionVariant::MLA)
        feed_mla_decode(in, counts, tq, type, out, active_slots);
      else
        feed_bsnd(in, counts, tq, out, active_slots);
      if (type == AttentionType::PagedBSND)
        out.push_back(active_slots.empty()
            ? table(in.slot_block_table->get_name(), map_.slots())
            : table(in.slot_block_table->get_name(), active_slots));
      return;
    }
    throw forch::exception("attention metadata: invalid attention type");
  }

  /// Full mask over physical pool rows: query rows follow the packing, slot
  /// rows see logical positions [0, cursor + i]; padding rows see row zero.
  forch::Tensor mask(const std::vector<int64_t> &counts, int64_t tq,
    PackType pack, forch::DType dtype) const {
    map_.check_plan(counts, tq, pack);
    return build_mask(counts, tq, pack, dtype);
  }

private:
  forch::Tensor build_mask(const std::vector<int64_t> &counts, int64_t tq,
    PackType pack, forch::DType dtype) const {
    const auto columns = map_.storage_rows();
    const auto b       = map_.slots();
    auto       build   = [&]<typename T>(T blocked) {
      std::vector<T> values(tq * columns, blocked);
      int64_t        row = 0;
      for (int64_t sid = 0; sid < b; ++sid) {
        const auto width = pack == PackType::SlotOrdered ? tq / b : counts[sid];
        for (int64_t i = 0; i < width; ++i, ++row) {
          auto *line = values.data() + row * columns;
          if (i < counts[sid])
            map_.for_each_run(sid, map_.positions()[sid] + i + 1,
                      [&](int64_t first, int64_t n) {
                std::fill_n(line + first, n, T{0});
              });
          else
            line[0] = T{0};
        }
      }
      for (; row < tq; ++row)
        values[row * columns] = T{0};
      return forch::op::load_from_vector(std::move(values), {tq, columns});
    };
    if (dtype == forch::DType::FP32)
      return build(-std::numeric_limits<float>::infinity());
    if (dtype == forch::DType::INT8)
      return build(int8_t{1});
    throw forch::exception("attention metadata: mask dtype must be FP32/INT8");
  }

  void feed_token_bsnd(const AttentionInputs &in,
    const std::vector<int64_t> &counts, int64_t tq,
    forch::TensorList &out) const {
    const auto columns = map_.table_columns();
    const auto slots   = map_.block_table(map_.slots());
    // Padding reads one finite value from page zero; its output is discarded.
    // In paged storage this page is reserved and separate from padding writes.
    std::vector<int32_t> blocks(tq * columns, 0);
    std::vector<int64_t> lengths(tq, 1);
    int64_t              row = 0;
    for (int64_t sid = 0; sid < map_.slots(); ++sid)
      for (int64_t i = 0; i < counts[sid]; ++i, ++row) {
        std::copy_n(slots.begin() + sid * columns, columns,
          blocks.begin() + row * columns);
        lengths[row] = map_.positions()[sid] + i + 1;
      }
    out.push_back(forch::op::load_from_vector(std::move(lengths), {tq})
        .set_name(in.token_kv_lengths->get_name()));
    out.push_back(forch::op::load_from_vector(std::move(blocks), {tq, columns})
        .set_name(in.token_block_table->get_name()));
  }

  int64_t dummy_chunk() const {
    return std::min<int64_t>(kDummyChunk, map_.capacity());
  }
  void require_aligned(AttentionType type) const {
    if (!map_.block_size())
      throw forch::exception("attention metadata: scheme "
        + std::to_string(int(type)) + " requires block-aligned storage");
  }

  forch::Tensor table_input(int64_t sequences) {
    const auto name = name_ + "_blocks_s" + std::to_string(sequences);
    if (!map_.paged())
      return forch::op::load_from_vector(
        map_.block_table(sequences), {sequences, map_.table_columns()})
        .set_name(name);
    return forch::op::create_input(
      {sequences, map_.table_columns()}, forch::DType::INT32)
      .set_name(name);
  }
  forch::Tensor table(const std::string &name, int64_t sequences) const {
    return forch::op::load_from_vector(
      map_.block_table(sequences), {sequences, map_.table_columns()})
      .set_name(name);
  }
  forch::Tensor table(
    const std::string &name, std::span<const int64_t> active_slots) const {
    return forch::op::load_from_vector(map_.block_table(active_slots),
      {static_cast<int64_t>(active_slots.size()), map_.table_columns()})
      .set_name(name);
  }

  void feed_tnd(const AttentionInputs &in, const std::vector<int64_t> &counts,
    int64_t tq, forch::TensorList &out) const {
    const auto           b = map_.slots(), sequences = tnd_sequences(tq);
    const auto          &positions = map_.positions();
    std::vector<int64_t> aq(sequences), ak(sequences);
    int64_t              cumulative = 0;
    for (int64_t sid = 0; sid < b; ++sid) {
      cumulative += counts[sid];
      aq[sid] = cumulative;
      ak[sid] = counts[sid] ? positions[sid] + counts[sid] : 0;
    }
    for (int64_t sid = b; sid < sequences; ++sid) {
      ak[sid] = std::min(dummy_chunk(), tq - cumulative);
      cumulative += ak[sid];
      aq[sid] = cumulative;
    }
    out.push_back(forch::op::load_from_vector(std::move(aq), {sequences})
        .set_name(in.query_lengths->get_name()));
    out.push_back(forch::op::load_from_vector(std::move(ak), {sequences})
        .set_name(in.kv_lengths->get_name()));
  }

  // Multi-query paged full attention uses RightAlignedCausal with the shared
  // [2048, 2048] device constant mask instead of a [B, 1, W, slot_stride]
  // runtime mask, eliminating O(B * W * n_context) CPU fill and H2D transfer.
  // Active slots set kv_len = pos + W (exact right-aligned causal even when
  // 1 <= count < W) and idle slots set kv_len = W (dummy block 0), requiring
  // pos + W <= (capacity - 1) + W <= slot_stride and W <= 2048.
  bool paged_causal_bsnd(int64_t tq, int64_t b) const {
    if (variant_ != AttentionVariant::Full || !map_.paged() || tq <= b
      || tq % b != 0)
      return false;
    const auto width = tq / b;
    return width <= 2048 && width <= map_.slot_stride() - map_.capacity() + 1;
  }

  // KV length bounds the whole chunk. Paged causal multi-query chunks use
  // RightAlignedCausal with the constant template (kv_len = pos + width for
  // active slots, width for idle slots); dense chunks keep the explicit mask.
  void feed_bsnd(const AttentionInputs &in, const std::vector<int64_t> &counts,
    int64_t tq, forch::TensorList &out,
    std::span<const int64_t> active_slots = {}) const {
    const auto           b         = active_slots.empty()
                        ? map_.slots()
                        : static_cast<int64_t>(active_slots.size());
    const auto           width     = tq / b;
    const bool           causal    = paged_causal_bsnd(tq, b);
    const auto          &positions = map_.positions();
    std::vector<int64_t> lengths(b, causal ? width : 1);
    for (int64_t i = 0; i < b; ++i) {
      const auto sid = active_slots.empty() ? i : active_slots[i];
      if (counts[sid])
        lengths[i] = positions[sid] + (causal ? width : counts[sid]);
    }
    if (width > 1 && !causal) {
      const auto          columns = map_.slot_stride();
      std::vector<int8_t> mask(b * width * columns, 1);
      for (int64_t i = 0; i < b; ++i) {
        const auto sid = active_slots.empty() ? i : active_slots[i];
        for (int64_t j = 0; j < width; ++j)
          std::fill_n(mask.data() + (i * width + j) * columns,
            j < counts[sid] ? positions[sid] + j + 1 : 1, int8_t{0});
      }
      out.push_back(
        forch::op::load_from_vector(std::move(mask), {b, 1, width, columns})
          .set_name(in.decode_mask->get_name()));
    }
    out.push_back(forch::op::load_from_vector(std::move(lengths), {b})
        .set_name(in.decode_kv_lengths->get_name()));
  }

  // MLA decode has one query per slot. Dense storage scans a uniform length
  // with a mask to avoid CANN's problematic split/merge path; paged storage
  // uses independent lengths and no mask.
  void feed_mla_decode(const AttentionInputs &in,
    const std::vector<int64_t> &counts, int64_t tq, AttentionType type,
    forch::TensorList &out, std::span<const int64_t> active_slots = {}) const {
    const auto b = active_slots.empty()
      ? map_.slots()
      : static_cast<int64_t>(active_slots.size());
    if (tq != b)
      throw forch::exception("attention metadata: MLA decode requires T = B");
    const auto          &positions = map_.positions();
    std::vector<int64_t> lengths(b, 1);
    for (int64_t i = 0; i < b; ++i) {
      const auto sid = active_slots.empty() ? i : active_slots[i];
      if (counts[sid])
        lengths[i] = positions[sid] + 1;
    }
    if (type == AttentionType::BSND) {
      const auto          stride = map_.slot_stride();
      std::vector<int8_t> values(b * stride, 1);
      for (int64_t i = 0; i < b; ++i)
        std::fill_n(values.data() + i * stride, lengths[i], int8_t{0});
      std::fill(lengths.begin(), lengths.end(),
        *std::max_element(lengths.begin(), lengths.end()));
      out.push_back(
        forch::op::load_from_vector(std::move(values), {b, 1, stride})
          .set_name(in.decode_mask->get_name()));
    }
    out.push_back(forch::op::load_from_vector(std::move(lengths), {b})
        .set_name(in.decode_kv_lengths->get_name()));
  }

  // Shared across instances; graphs that do not reach it never copy it.
  static forch::Tensor causal_template() {
    static const auto mask = [] {
      std::vector<int8_t> values(2048 * 2048, 0);
      for (int64_t i = 0; i < 2048; ++i)
        for (int64_t j = i + 1; j < 2048; ++j)
          values[i * 2048 + j] = 1;
      return forch::op::load_from_vector(std::move(values), {2048, 2048});
    }();
    return mask;
  }

  const SlotMap                                         &map_;
  AttentionVariant                                       variant_;
  std::string                                            name_;
  std::map<std::pair<int64_t, int64_t>, AttentionInputs> groups_;
};

} // namespace cache
