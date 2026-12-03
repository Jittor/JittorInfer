#pragma once

// GDN owns one recurrent state pool and one convolution history pool per layer.
// Decode packs one row per slot; prefill packs real tokens contiguously by
// slot and appends neutral rows to the last active sequence. Empty sequences
// may be cleared by ChunkGDR, so their persistent states are selected back.
// CacheRunner coordinates shared metadata and snapshots; GDNCache owns
// each layer's device data.
//
// Speculative verification (spec width W >= 2) runs in-place over the unified
// block pool (gdn_cache_blocks > 0) with zero scratch pools and zero commit
// graphs: GDNSnapshotManager allocates c - 1 extra blocks per active slot
// (plus 1 COW block when branching from a published snapshot); RGDR writes
// row j's state directly into block b_j and conv scatters row j's causal
// window directly into block b_j. Accepting n tokens keeps b_{n-1} as the
// slot's current block and releases all losers.

#include "pool.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include <forch/forch.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/slice.hpp>

namespace cache {

struct GDNGeometry {
  int64_t slots         = 0;
  int64_t num_v_heads   = 0; // Nv
  int64_t head_v_dim    = 0; // Dv
  int64_t head_k_dim    = 0; // Dk
  int64_t conv_channels = 0; // C
  int64_t conv_kernel   = 4; // K
  int64_t blocks        = 0; // 0: legacy slot storage; otherwise physical rows.
};

/// Per-budget graph inputs shared by all GDN layers.
struct GDNInputs {
  int64_t                      tokens = 0;
  std::optional<forch::Tensor> indices;   // INT32 [T]: state block of each row.
  forch::Tensor                lengths;   // INT32 [B]: rows per slot.
  forch::Tensor                conv_read; // INT64 [T*K]: causal window per row.
  std::optional<forch::Tensor> conv_write; // INT64 [B*K]: non-spec final win.
  forch::Tensor                valid;      // FP32 [T,1]: 1 real, 0 padding.
  PackType                     pack = PackType::SlotOrdered;
  std::optional<forch::Tensor>
    active; // Compact only: FP32 [B,1,1,1], preserve idle state.
  std::optional<forch::Tensor> state_read, state_write; // INT64 [B], block IDs.
  std::optional<forch::Tensor>
    spec_conv_write; // INT64 [T]: speculative conv destination rows.
  // True when slot-ordered recurrence updates the unified BF16 state pool
  // directly (skipping both state gather and state scatter).
  bool state_inplace = false;
  bool speculative   = false; // Slot-ordered verify over unified pool.
  std::optional<forch::Tensor> eager_slots; // Compact row -> persistent slot.
  std::optional<forch::Tensor>
    eager_state_rows; // Slot -> old or updated state.
};

struct GDNMetadataOptions {
  bool    block_state    = false;
  int64_t spec_width     = 0;
  bool    eager_prefill  = false;
  bool    inplace_decode = false;
};

class GDNMetadata {
public:
  static constexpr int64_t kMaxRowsPerSlot = 8;
  using Options                            = GDNMetadataOptions;

  GDNMetadata(int64_t slots, int64_t conv_kernel, Options opt = {})
      : slots_(slots), kernel_(conv_kernel), block_state_(opt.block_state),
        inplace_decode_(opt.inplace_decode && !opt.spec_width),
        spec_(opt.spec_width), eager_prefill_(opt.eager_prefill) {
    if (slots <= 0 || conv_kernel <= 0 || opt.spec_width < 0
      || opt.spec_width == 1 || opt.spec_width > kMaxRowsPerSlot)
      throw forch::exception("gdn metadata: invalid geometry");
    if (opt.spec_width > 0 && !opt.block_state)
      throw forch::exception(
        "gdn metadata: speculative verification requires block_state");
  }

  bool inplace_decode() const {
    return inplace_decode_;
  }
  /// Speculative verification width W >= 2, or 0 when disabled.
  int64_t spec_width() const {
    return spec_;
  }
  /// Single predicate shared by inputs() and feed() for runtime ssm indices.
  bool uses_runtime_indices(
    int64_t tq, PackType pack, int64_t batch_slots = 0) const {
    if (pack != PackType::SlotOrdered)
      return false;
    const auto b     = batch_slots > 0 ? batch_slots : slots_;
    const auto width = tq / b;
    if (spec_ > 0)
      return true;
    return inplace_decode_ && width == 1 && (block_state_ || b < slots_);
  }

  const GDNInputs &inputs(int64_t tq, PackType pack = PackType::SlotOrdered,
    int64_t batch_slots = 0) {
    const auto b =
      (pack == PackType::SlotOrdered && batch_slots > 0) ? batch_slots : slots_;
    const auto key = std::make_tuple(tq, pack, b);
    if (auto it = groups_.find(key); it != groups_.end())
      return it->second;
    check_budget(tq, pack, b);
    if (pack == PackType::Compact) {
      GDNInputs in{tq, std::nullopt,
        forch::op::create_input({slots_}, forch::DType::INT32)
          .set_name(name("lengths_compact", tq, slots_)),
        forch::op::create_input({tq * kernel_}, forch::DType::INT64)
          .set_name(name("conv_read_compact", tq, slots_)),
        forch::op::create_input({slots_ * kernel_}, forch::DType::INT64)
          .set_name(name("conv_write", tq, slots_)),
        forch::op::create_input({tq, 1}, forch::DType::FP32)
          .set_name(name("valid", tq, slots_)),
        pack,
        forch::op::create_input({slots_, 1, 1, 1}, forch::DType::FP32)
          .set_name(name("active_compact", tq, slots_))};
      add_block_inputs(in, slots_, /*with_write=*/true);
      if (eager_prefill_) {
        in.eager_slots =
          forch::op::create_input({std::min(tq, slots_)}, forch::DType::INT64)
            .set_name(name("eager_slots", tq, slots_));
        in.eager_state_rows =
          forch::op::create_input({slots_}, forch::DType::INT64)
            .set_name(name("eager_state_rows", tq, slots_));
      }
      return groups_.emplace(key, std::move(in)).first->second;
    }
    const auto width = tq / b, history = b * kernel_;
    const bool speculative = spec_ > 0;
    const bool inplace     = speculative || (inplace_decode_ && width == 1);
    std::vector<int32_t> ids(tq);
    std::vector<int64_t> read(tq * kernel_);
    for (int64_t i = 0; i < b; ++i)
      for (int64_t j = 0; j < width; ++j) {
        const auto row = i * width + j;
        ids[row]       = static_cast<int32_t>(i);
        for (int64_t tap = 0; tap < kernel_; ++tap) {
          const auto relative       = j - (kernel_ - 1) + tap;
          read[row * kernel_ + tap] = relative < 0
            ? i * kernel_ + kernel_ + relative
            : history + i * width + relative;
        }
      }
    auto                         indices = uses_runtime_indices(tq, pack, b)
                              ? forch::op::create_input({tq}, forch::DType::INT32)
          .set_name(name("indices", tq, b))
                              : forch::op::load_from_vector(std::move(ids), {tq});
    std::optional<forch::Tensor> conv_write;
    if (!speculative)
      conv_write = forch::op::create_input({b * kernel_}, forch::DType::INT64)
                     .set_name(name("conv_write", tq, b));
    GDNInputs in{tq, std::move(indices),
      forch::op::load_from_vector(
        std::vector<int32_t>(b, static_cast<int32_t>(width)), {b}),
      forch::op::load_from_vector(std::move(read), {tq * kernel_}),
      std::move(conv_write),
      forch::op::create_input({tq, 1}, forch::DType::FP32)
        .set_name(name("valid", tq, b))};
    in.speculative   = speculative;
    in.state_inplace = inplace;
    add_block_inputs(in, b, /*with_write=*/!speculative);
    if (speculative)
      in.spec_conv_write = forch::op::create_input({tq}, forch::DType::INT64)
                             .set_name(name("spec_conv_write", tq, b));
    return groups_.emplace(key, std::move(in)).first->second;
  }

  void set_state_blocks(
    const std::vector<int64_t> &read, const std::vector<int64_t> &write) {
    if (!block_state_ || read.size() != static_cast<size_t>(slots_)
      || write.size() != read.size())
      throw forch::exception("gdn metadata: invalid state block mapping");
    read_blocks_  = read;
    write_blocks_ = write;
  }

  void set_spec_blocks(const std::vector<std::vector<int64_t>> &blocks) {
    if (!block_state_ || !spec_ || blocks.size() != static_cast<size_t>(slots_))
      throw forch::exception("gdn metadata: invalid speculative block mapping");
    spec_blocks_ = blocks;
  }

  // Batch row i (slot active_slots[i], or i) owns [i*k, (i+1)*k); only its
  // first counts[sid] rows are real tokens, so padding never updates history.
  void feed(const std::vector<int64_t> &counts, int64_t tq, PackType pack,
    forch::TensorList &out, std::span<const int64_t> active_slots = {}) const {
    const auto b = (pack == PackType::SlotOrdered && !active_slots.empty())
      ? static_cast<int64_t>(active_slots.size())
      : slots_;
    check_budget(tq, pack, b);
    if (pack == PackType::Compact) {
      feed_state_blocks(slots_, /*with_write=*/true, out);
      feed_compact(counts, tq, out);
      return;
    }
    assert(pack == PackType::SlotOrdered);
    assert(counts.size() == static_cast<size_t>(slots_));
    const auto width = tq / b, history = b * kernel_;
    auto       slot_of = [&](int64_t i) -> int64_t {
      const auto sid = active_slots.empty() ? i : active_slots[i];
      assert(sid >= 0 && sid < slots_);
      return sid;
    };
    if (spec_) {
      feed_state_blocks(b, /*with_write=*/false, out, active_slots);
      assert(spec_blocks_.size() == static_cast<size_t>(slots_));
      std::vector<float>   valid(tq, 0);
      std::vector<int32_t> ids(tq, 0);
      std::vector<int64_t> conv_dst(tq, 0);
      for (int64_t i = 0; i < b; ++i) {
        const auto sid = slot_of(i);
        const auto c   = counts[static_cast<size_t>(sid)];
        assert(c >= 0 && c <= width);
        std::fill_n(valid.begin() + i * width, c, 1.0F);
        const auto &blocks = spec_blocks_[static_cast<size_t>(sid)];
        assert(static_cast<int64_t>(blocks.size()) == c);
        for (int64_t j = 0; j < width; ++j) {
          const auto row = i * width + j;
          const auto blk = j < c ? blocks[static_cast<size_t>(j)] : int64_t{0};
          ids[row]       = static_cast<int32_t>(blk);
          conv_dst[row]  = blk;
        }
      }
      out.push_back(forch::op::load_from_vector(std::move(valid), {tq, 1})
          .set_name(name("valid", tq, b)));
      if (uses_runtime_indices(tq, pack, b))
        out.push_back(forch::op::load_from_vector(std::move(ids), {tq})
            .set_name(name("indices", tq, b)));
      out.push_back(forch::op::load_from_vector(std::move(conv_dst), {tq})
          .set_name(name("spec_conv_write", tq, b)));
      return;
    }
    feed_state_blocks(b, /*with_write=*/true, out, active_slots);
    std::vector<int64_t> write(b * kernel_);
    std::vector<float>   valid(tq, 0);
    for (int64_t i = 0; i < b; ++i) {
      const auto sid   = slot_of(i);
      const auto count = counts[static_cast<size_t>(sid)];
      assert(count >= 0 && count <= width);
      std::fill_n(valid.begin() + i * width, count, 1.0F);
      for (int64_t tap = 0; tap < kernel_; ++tap) {
        const auto relative      = count - kernel_ + tap;
        write[i * kernel_ + tap] = relative < 0
          ? i * kernel_ + kernel_ + relative
          : history + i * width + relative;
      }
    }
    out.push_back(forch::op::load_from_vector(std::move(valid), {tq, 1})
        .set_name(name("valid", tq, b)));
    out.push_back(forch::op::load_from_vector(std::move(write), {b * kernel_})
        .set_name(name("conv_write", tq, b)));
    if (uses_runtime_indices(tq, pack, b)) {
      std::vector<int32_t> ids(b);
      for (int64_t i = 0; i < b; ++i) {
        const auto sid = slot_of(i);
        ids[i] = static_cast<int32_t>(block_state_ ? write_blocks_[sid] : sid);
      }
      out.push_back(forch::op::load_from_vector(std::move(ids), {tq})
          .set_name(name("indices", tq, b)));
    }
  }

private:
  void add_block_inputs(GDNInputs &in, int64_t b, bool with_write) const {
    if (!block_state_ && b == slots_)
      return;
    in.state_read = forch::op::create_input({b}, forch::DType::INT64)
                      .set_name(state_name("state_read", b));
    if (with_write)
      in.state_write = forch::op::create_input({b}, forch::DType::INT64)
                         .set_name(state_name("state_write", b));
  }

  void feed_state_blocks(int64_t b, bool with_write, forch::TensorList &out,
    std::span<const int64_t> active_slots = {}) const {
    if (!block_state_ && b == slots_)
      return;
    auto slot_of = [&](int64_t i) -> int64_t {
      return active_slots.empty() ? i : active_slots[i];
    };
    if (block_state_) {
      if (read_blocks_.size() != static_cast<size_t>(slots_))
        throw forch::exception("gdn metadata: state blocks were not reserved");
      std::vector<int64_t> read_sub(static_cast<size_t>(b));
      for (int64_t i = 0; i < b; ++i)
        read_sub[static_cast<size_t>(i)] = read_blocks_[slot_of(i)];
      out.push_back(forch::op::load_from_vector(std::move(read_sub), {b})
          .set_name(state_name("state_read", b)));
      if (with_write) {
        std::vector<int64_t> write_sub(static_cast<size_t>(b));
        for (int64_t i = 0; i < b; ++i)
          write_sub[static_cast<size_t>(i)] = write_blocks_[slot_of(i)];
        out.push_back(forch::op::load_from_vector(std::move(write_sub), {b})
            .set_name(state_name("state_write", b)));
      }
      return;
    }
    std::vector<int64_t> rows(static_cast<size_t>(b));
    for (int64_t i = 0; i < b; ++i)
      rows[static_cast<size_t>(i)] = slot_of(i);
    out.push_back(forch::op::load_from_vector(std::vector<int64_t>(rows), {b})
        .set_name(state_name("state_read", b)));
    if (with_write)
      out.push_back(forch::op::load_from_vector(std::move(rows), {b})
          .set_name(state_name("state_write", b)));
  }

  void feed_compact(const std::vector<int64_t> &counts, int64_t tq,
    forch::TensorList &out) const {
    if (counts.size() != static_cast<size_t>(slots_))
      throw forch::exception("gdn metadata: invalid slot count");
    int64_t total = 0, last = -1;
    for (int64_t sid = 0; sid < slots_; ++sid) {
      if (counts[sid] < 0 || counts[sid] > tq - total)
        throw forch::exception("gdn metadata: compact token budget exceeded");
      if (eager_prefill_ && counts[sid] > 1)
        throw forch::exception("eager GDN requires one token per slot");
      total += counts[sid];
      if (counts[sid])
        last = sid;
    }
    // CacheRunner skips empty steps. Still define a safe all-padding layout
    // for standalone graphs: select preserves every persistent slot.
    if (last < 0)
      last = slots_ - 1;
    std::vector<int32_t> lengths(counts.begin(), counts.end());
    lengths[last] += static_cast<int32_t>(tq - total);
    std::vector<float> valid(tq, 0), active(slots_, 0);
    std::fill_n(valid.begin(), total, 1.F);
    std::vector<int64_t> read(tq * kernel_, 0), write(slots_ * kernel_);
    const auto           history = slots_ * kernel_;
    int64_t              start   = 0;
    for (int64_t sid = 0; sid < slots_; ++sid) {
      const auto count = counts[sid];
      active[sid]      = count != 0;
      for (int64_t j = 0; j < count; ++j)
        for (int64_t tap = 0; tap < kernel_; ++tap) {
          const auto relative               = j - (kernel_ - 1) + tap;
          read[(start + j) * kernel_ + tap] = relative < 0
            ? sid * kernel_ + kernel_ + relative
            : history + start + relative;
        }
      // Save only real tokens. count==0 copies the old history verbatim.
      for (int64_t tap = 0; tap < kernel_; ++tap) {
        const auto relative        = count - kernel_ + tap;
        write[sid * kernel_ + tap] = relative < 0
          ? sid * kernel_ + kernel_ + relative
          : history + start + relative;
      }
      start += count;
    }
    out.push_back(forch::op::load_from_vector(std::move(lengths), {slots_})
        .set_name(name("lengths_compact", tq, slots_)));
    out.push_back(forch::op::load_from_vector(std::move(read), {tq * kernel_})
        .set_name(name("conv_read_compact", tq, slots_)));
    out.push_back(
      forch::op::load_from_vector(std::move(write), {slots_ * kernel_})
        .set_name(name("conv_write", tq, slots_)));
    out.push_back(forch::op::load_from_vector(std::move(valid), {tq, 1})
        .set_name(name("valid", tq, slots_)));
    out.push_back(
      forch::op::load_from_vector(std::move(active), {slots_, 1, 1, 1})
        .set_name(name("active_compact", tq, slots_)));
    if (eager_prefill_) {
      const auto           width = std::min(tq, slots_);
      std::vector<int64_t> sources(width, 0), states(slots_);
      int64_t              row = 0;
      for (int64_t sid = 0; sid < slots_; ++sid) {
        states[sid] = sid;
        if (counts[sid]) {
          sources[row] = sid;
          states[sid]  = slots_ + row++;
        }
      }
      out.push_back(forch::op::load_from_vector(std::move(sources), {width})
          .set_name(name("eager_slots", tq, slots_)));
      out.push_back(forch::op::load_from_vector(std::move(states), {slots_})
          .set_name(name("eager_state_rows", tq, slots_)));
    }
  }

  void check_budget(int64_t tq, PackType pack, int64_t b) const {
    if (tq <= 0 || tq > std::numeric_limits<int32_t>::max() || b <= 0
      || b > slots_
      || (pack == PackType::SlotOrdered
        && (tq % b || tq / b > kMaxRowsPerSlot || (spec_ && tq / b > spec_))))
      throw forch::exception("gdn metadata: invalid per-slot graph capacity");
  }
  std::string name(const char *kind, int64_t tq, int64_t b) const {
    return std::string("gdn_") + kind + "_t" + std::to_string(tq)
      + (b == slots_ ? std::string{} : "_b" + std::to_string(b));
  }
  static std::string state_name(const char *kind, int64_t b) {
    return std::string("gdn_") + kind + "_b" + std::to_string(b);
  }

  int64_t                           slots_, kernel_;
  bool                              block_state_;
  bool                              inplace_decode_;
  int64_t                           spec_;
  bool                              eager_prefill_;
  std::vector<int64_t>              read_blocks_, write_blocks_;
  std::vector<std::vector<int64_t>> spec_blocks_;
  std::map<std::tuple<int64_t, PackType, int64_t>, GDNInputs> groups_;
};

class GDNCache {
public:
  GDNCache(forch::Backend *backend, const GDNGeometry &geometry,
    forch::DType state_dtype, std::string name)
      : geo_(geometry), name_(std::move(name)),
        state_(backend, name_ + "_state",
          geometry.blocks ? geometry.blocks : geometry.slots,
          geometry.num_v_heads * geometry.head_v_dim * geometry.head_k_dim,
          state_dtype),
        conv_(backend, name_ + "_conv",
          geometry.blocks ? geometry.blocks : geometry.slots,
          geometry.conv_kernel * geometry.conv_channels, forch::DType::BF16) {}

  void init() {
    state_.init();
    conv_.init();
  }

  /// Recurrent state view: [BlockNum, Nv, Dv, Dk] when updated in place
  /// (directly aliasing state_), otherwise [B, Nv, Dv, Dk].
  forch::Tensor state(const GDNInputs *in = nullptr) {
    auto value = state_.input();
    if (in && in->state_inplace)
      return value
        | forch::op::reshape(
          {state_.rows(), geo_.num_v_heads, geo_.head_v_dim, geo_.head_k_dim});
    if (in && in->state_read)
      value = forch::op::index_select(0)(value, *in->state_read);
    const auto b = in ? in->lengths.shape()[0] : geo_.slots;
    return value
      | forch::op::reshape(
        {b, geo_.num_v_heads, geo_.head_v_dim, geo_.head_k_dim});
  }

  // Gather each token's causal window from old history plus this chunk. The
  // second result is the convolution history to write back: for speculative
  // steps, windows [T, K, C] already holds the exact K-tap history ending at
  // every candidate row (no second GatherV2 needed).
  std::pair<forch::Tensor, forch::Tensor> convolution_windows(
    const forch::Tensor &projected, const GDNInputs &in) {
    const auto tq   = projected.shape()[0];
    const auto b    = in.lengths.shape()[0];
    auto       pool = conv_.input();
    if (in.state_read)
      pool = forch::op::index_select(0)(pool, *in.state_read);
    pool =
      pool | forch::op::reshape({b * geo_.conv_kernel, geo_.conv_channels});
    auto source  = forch::op::cat(0)(pool, projected);
    auto windows = forch::op::index_select(0)(source, in.conv_read)
      | forch::op::reshape({tq, geo_.conv_kernel, geo_.conv_channels});
    if (in.speculative) {
      auto next = windows
        | forch::op::reshape({tq, geo_.conv_kernel * geo_.conv_channels});
      return {windows, next};
    }
    auto next = forch::op::index_select(0)(source, *in.conv_write)
      | forch::op::reshape(
        {b, in.conv_write->shape()[0] / b * geo_.conv_channels});
    return {windows, next};
  }

  /// Keep cache writes reachable through small tracker outputs rather than
  /// reserving graph output buffers for entire pools. When in->state_inplace
  /// is set, final_state aliases state_ directly (decode and speculative
  /// verify), so no state scatter is emitted; conv_ writes back via
  /// spec_conv_write (speculative) or state_write/overwrite (non-speculative).
  void update(const forch::Tensor &conv_next, const forch::Tensor &final_state,
    const GDNInputs *in = nullptr, bool nd = false) {
    if (in && in->state_inplace) {
      state_next_ = tracker(
        final_state | forch::op::reshape({state_.rows(), state_.width()}),
        "_state_wb");
      if (in->spec_conv_write)
        conv_next_ = tracker(
          conv_.scatter(*in->spec_conv_write, conv_next, nd), "_conv_wb");
      else if (in->state_write)
        conv_next_ =
          tracker(conv_.scatter(*in->state_write, conv_next, nd), "_conv_wb");
      else
        conv_next_ = tracker(conv_.overwrite(conv_next, nd), "_conv_wb");
      return;
    }
    if (in && in->state_write) {
      const auto b    = in->lengths.shape()[0];
      auto       flat = final_state | forch::op::reshape({b, state_.width()});
      state_next_ =
        tracker(state_.scatter(*in->state_write, flat, nd), "_state_wb");
      conv_next_ =
        tracker(conv_.scatter(*in->state_write, conv_next, nd), "_conv_wb");
    } else {
      state_next_ = tracker(state_.overwrite(final_state, nd), "_state_wb");
      conv_next_  = tracker(conv_.overwrite(conv_next, nd), "_conv_wb");
    }
  }
  void append_write_back(forch::TensorList &outputs) const {
    if (state_next_ && conv_next_) {
      outputs.push_back(*state_next_);
      outputs.push_back(*conv_next_);
    }
  }

  /// Copy-on-write state duplication for rare snapshot-boundary decode/verify
  /// steps when inplace GDN runs over a block pool (read_blocks !=
  /// write_blocks). conv_ is still gathered from read_blocks and written to
  /// destination blocks.
  void append_copy_updates(const forch::Tensor &src, const forch::Tensor &dst,
    forch::TensorList &outputs, bool nd = false) {
    auto copied = forch::op::index_select(0)(state_.input(), src);
    outputs.push_back(tracker(state_.scatter(dst, copied, nd), "_state_cp"));
  }

  /// Device-side zeroing of one slot; outputs are trackers like update().
  void append_reset_updates(
    const forch::Tensor &slot, forch::TensorList &outputs) {
    outputs.push_back(tracker(state_.zero_row(slot), "_state_z"));
    outputs.push_back(tracker(conv_.zero_row(slot), "_conv_z"));
  }

  void feed(forch::TensorList &inputs) const {
    inputs.push_back(state_.tensor());
    inputs.push_back(conv_.tensor());
  }

private:
  forch::Tensor tracker(const forch::Tensor &pool, const char *tag) const {
    return (pool
      | forch::op::slice(
        {forch::op::Slice::Interval{0, 1}, forch::op::Slice::Interval{0, 1}}))
      .set_name(name_ + tag);
  }

  GDNGeometry                  geo_;
  std::string                  name_;
  Pool                         state_, conv_;
  std::optional<forch::Tensor> state_next_, conv_next_;
};

} // namespace cache
