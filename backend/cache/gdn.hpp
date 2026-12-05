#pragma once

// GDN keeps BF16 recurrent state (FP32 in the eager reference) and BF16
// convolution history, one row per slot. Each step packs k <= 8 rows per
// slot (SlotOrdered). Padding has beta = g = 0 so it cannot advance the
// recurrent state. CANN910 requires BlockNum >= token capacity only at the
// operator boundary; persistent state stays one block per slot.
//
// Row maps and padding validity depend only on the step plan, so one
// GDNMetadata serves every layer; each GDNCache owns only its two pools.
// Graph outputs, admission-time reset execution and graphs belong to the
// runner.

#include "pool.hpp"
#include "types.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <forch/forch.hpp>
#include <forch/ops/cat.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/index_select.hpp>
#include <forch/ops/input.hpp>
#include <forch/ops/reshape.hpp>
#include <forch/ops/slice.hpp>

namespace cache {

struct GDNGeometry {
  int64_t slots          = 0;
  int64_t num_v_heads    = 0; // Nv
  int64_t head_v_dim     = 0; // Dv
  int64_t head_k_dim     = 0; // Dk
  int64_t conv_channels  = 0; // C
  int64_t conv_kernel    = 4; // K
  int64_t conv_state_len = 4; // K-1 for native CausalConv1d, K for eager
  int64_t num_snapshots  = 1; // M = K_spec + 1 snapshots per slot (1 = no MTP)
};

/// Per-budget graph inputs shared by all GDN layers.
struct GDNInputs {
  int64_t                      tokens   = 0;
  bool                         chunked  = false;
  bool                         verify   = false;
  int64_t                      verify_m = 1;
  forch::Tensor                lengths;     // INT32 [B]: rows per slot.
  forch::Tensor                conv_read;   // INT64 [T*K]: causal window (eager).
  forch::Tensor                conv_write;  // INT64 [B*K]: final window (eager).
  std::optional<forch::Tensor> indices;     // INT32 [T]: owning slot (SlotOrdered).
  std::optional<forch::Tensor> valid;       // FP32 [T,1]: 1 real, 0 pad (SlotOrdered).
  std::optional<forch::Tensor> slot_active; // BOOL [B,1,1,1]: counts[sid] > 0 (Compact).
  std::optional<forch::Tensor> conv_qsl;    // INT32 [B+1]: cumulative query_start_loc (Compact).
  std::optional<forch::Tensor> conv_cidx;   // INT32 [B]: slot id or -1 for idle slots.
  std::optional<forch::Tensor> conv_init;   // INT32 [B]: constant 1s (use conv_states).
  std::optional<forch::Tensor> verify_in_slots;        // INT32 [D]: conv offset*B + sid or -1
  std::optional<forch::Tensor> verify_out_sids;        // INT32 [D]: sid or 0
  std::optional<forch::Tensor> verify_state_in_slots;  // INT32 [D]: bank*B + sid or -1
  std::optional<forch::Tensor> verify_state_out_slots; // INT32 [D]: (1-bank)*B + sid or 0
  std::optional<forch::Tensor> verify_replay_counts;   // INT32 [D]: 0..M-1
};

namespace detail {
struct OwnedBoolConst final : forch::op::Const {
  mutable std::vector<uint8_t> data;
  forch::Shape                 shape_;
  OwnedBoolConst(std::vector<uint8_t> &&d, forch::Shape s)
      : data(std::move(d)), shape_(std::move(s)) {}
  forch::Shape shape(const forch::TensorList & = {}) const override {
    return shape_;
  }
  forch::DType dtype(const forch::TensorList & = {}) const override {
    return forch::DType::BOOL;
  }
  forch::Buffer buffer() const override {
    return reinterpret_cast<forch::Buffer>(data.data());
  }
};

inline forch::Tensor make_bool_tensor(
  std::vector<uint8_t> &&data, forch::Shape shape) {
  return {{},
    std::make_unique<OwnedBoolConst>(std::move(data), std::move(shape))};
}
} // namespace detail

class GDNMetadata {
public:
  static constexpr int64_t kMaxRowsPerSlot = 8;

  GDNMetadata(int64_t slots, int64_t conv_kernel)
      : slots_(slots), kernel_(conv_kernel) {
    if (slots <= 0 || conv_kernel <= 0)
      throw forch::exception("gdn metadata: invalid geometry");
  }

  const GDNInputs &inputs(
    int64_t tq, PackType pack = PackType::SlotOrdered,
    bool compact_decode = false) {
    const auto key = std::make_tuple(tq, pack, compact_decode);
    if (auto it = groups_.find(key); it != groups_.end())
      return it->second;
    if (pack == PackType::Compact && compact_decode) {
      if (tq <= 0 || tq > slots_)
        throw forch::exception("gdn metadata: invalid compact decode budget");
      GDNInputs in{
        .tokens     = tq,
        .chunked    = false,
        .lengths    = forch::op::create_input({tq}, forch::DType::INT32)
                        .set_name(name("cd_lengths", tq, pack)),
        .conv_read  = forch::op::create_input({tq * kernel_}, forch::DType::INT64)
                        .set_name(name("cd_conv_read", tq, pack)),
        .conv_write = forch::op::create_input(
                        {slots_ * kernel_}, forch::DType::INT64)
                        .set_name(name("cd_conv_write", tq, pack)),
        .indices    = forch::op::create_input({tq}, forch::DType::INT32)
                        .set_name(name("cd_indices", tq, pack)),
        .valid      = std::nullopt,
        .slot_active = std::nullopt,
        .conv_qsl    = std::nullopt,
        .conv_cidx   = forch::op::create_input({tq}, forch::DType::INT32)
                         .set_name(name("cd_conv_cidx", tq, pack)),
        .conv_init   = std::nullopt,
      };
      return groups_.emplace(key, std::move(in)).first->second;
    }
    if (pack == PackType::Compact) {
      if (tq <= 0)
        throw forch::exception("gdn metadata: compact budget must be positive");
      GDNInputs in{
        .tokens     = tq,
        .chunked    = true,
        .lengths    = forch::op::create_input({slots_}, forch::DType::INT32)
                        .set_name(name("lengths", tq, pack)),
        .conv_read  = forch::op::create_input({tq * kernel_}, forch::DType::INT64)
                        .set_name(name("conv_read", tq, pack)),
        .conv_write = forch::op::create_input(
                        {slots_ * kernel_}, forch::DType::INT64)
                        .set_name(name("conv_write", tq, pack)),
        .indices    = std::nullopt,
        .valid      = std::nullopt,
        .slot_active = forch::op::create_input({slots_, 1, 1, 1}, forch::DType::BOOL)
                         .set_name(name("slot_active", tq, pack)),
        .conv_qsl   = forch::op::create_input({slots_ + 1}, forch::DType::INT32)
                        .set_name(name("conv_qsl", tq, pack)),
        .conv_cidx  = forch::op::create_input({slots_}, forch::DType::INT32)
                        .set_name(name("conv_cidx", tq, pack)),
        .conv_init  = forch::op::load_from_vector(
                        std::vector<int32_t>(slots_, 1), {slots_}),
      };
      return groups_.emplace(key, std::move(in)).first->second;
    }
    check_budget(tq);
    const auto           width = tq / slots_, history = slots_ * kernel_;
    std::vector<int32_t> ids(tq);
    std::vector<int64_t> read(tq * kernel_);
    for (int64_t sid = 0; sid < slots_; ++sid)
      for (int64_t j = 0; j < width; ++j) {
        const auto row = sid * width + j;
        ids[row]       = static_cast<int32_t>(sid);
        for (int64_t tap = 0; tap < kernel_; ++tap) {
          const auto relative       = j - (kernel_ - 1) + tap;
          read[row * kernel_ + tap] = relative < 0
            ? sid * kernel_ + kernel_ + relative
            : history + sid * width + relative;
        }
      }
    GDNInputs in{
      .tokens     = tq,
      .chunked    = false,
      .lengths    = forch::op::load_from_vector(
        std::vector<int32_t>(slots_, static_cast<int32_t>(width)), {slots_}),
      .conv_read  = forch::op::load_from_vector(std::move(read), {tq * kernel_}),
      .conv_write = forch::op::create_input(
                      {slots_ * kernel_}, forch::DType::INT64)
                      .set_name(name("conv_write", tq, pack)),
      .indices    = forch::op::load_from_vector(std::move(ids), {tq}),
      .valid      = forch::op::create_input({tq, 1}, forch::DType::FP32)
                      .set_name(name("valid", tq, pack)),
      .slot_active = std::nullopt,
      .conv_qsl    = std::nullopt,
      .conv_cidx   = forch::op::create_input({slots_}, forch::DType::INT32)
                       .set_name(name("conv_cidx", tq, pack)),
      .conv_init   = std::nullopt,
    };
    return groups_.emplace(key, std::move(in)).first->second;
  }

  // SlotOrdered: slot sid owns [sid*k, (sid+1)*k); only its first counts[sid]
  // rows are real tokens. Compact: slots are packed contiguously at [0, sum)
  // for CausalConv1d + ChunkGatedDeltaRule prefill; trailing rows are skipped.
  void feed(const std::vector<int64_t> &counts, int64_t tq, PackType pack,
    forch::TensorList &out, bool compact_decode = false) const {
    if (counts.size() != static_cast<size_t>(slots_))
      throw forch::exception("gdn metadata: slot count mismatch");
    const auto history = slots_ * kernel_;
    if (pack == PackType::Compact && compact_decode) {
      if (tq <= 0 || tq > slots_)
        throw forch::exception("gdn metadata: invalid compact decode budget");
      std::vector<int32_t> lengths(tq, 0);
      std::vector<int32_t> indices(tq, 0);
      std::vector<int32_t> cidx(tq, -1);
      int64_t              row = 0;
      for (int64_t sid = 0; sid < slots_; ++sid) {
        if (counts[sid] == 0)
          continue;
        if (counts[sid] != 1 || row >= tq)
          throw forch::exception("gdn metadata: invalid compact decode counts");
        lengths[row] = 1;
        indices[row] = static_cast<int32_t>(sid);
        cidx[row]    = static_cast<int32_t>(sid);
        ++row;
      }
      out.push_back(forch::op::load_from_vector(std::move(lengths), {tq})
                      .set_name(name("cd_lengths", tq, pack)));
      out.push_back(forch::op::load_from_vector(std::move(indices), {tq})
                      .set_name(name("cd_indices", tq, pack)));
      out.push_back(forch::op::load_from_vector(std::move(cidx), {tq})
                      .set_name(name("cd_conv_cidx", tq, pack)));
      return;
    }
    if (pack == PackType::Compact) {
      if (tq <= 0)
        throw forch::exception("gdn metadata: compact budget must be positive");
      std::vector<int32_t> lengths(slots_, 0);
      std::vector<uint8_t> active(slots_, 0);
      std::vector<int32_t> qsl(slots_ + 1, 0);
      std::vector<int32_t> cidx(slots_, -1);
      int64_t              offset = 0;
      for (int64_t sid = 0; sid < slots_; ++sid) {
        const auto count = counts[sid];
        if (count < 0 || count > tq - offset)
          throw forch::exception("gdn metadata: invalid compact token counts");
        lengths[sid] = static_cast<int32_t>(count);
        active[sid]  = count > 0 ? uint8_t{1} : uint8_t{0};
        cidx[sid]    = count > 0 ? static_cast<int32_t>(sid) : -1;
        offset += count;
        qsl[sid + 1] = static_cast<int32_t>(offset);
      }
      out.push_back(forch::op::load_from_vector(std::move(lengths), {slots_})
                      .set_name(name("lengths", tq, pack)));
      out.push_back(
        detail::make_bool_tensor(std::move(active), {slots_, 1, 1, 1})
          .set_name(name("slot_active", tq, pack)));
      out.push_back(forch::op::load_from_vector(std::move(qsl), {slots_ + 1})
                      .set_name(name("conv_qsl", tq, pack)));
      out.push_back(forch::op::load_from_vector(std::move(cidx), {slots_})
                      .set_name(name("conv_cidx", tq, pack)));
      return;
    }
    check_budget(tq);
    const auto           width = tq / slots_;
    std::vector<int64_t> write(slots_ * kernel_);
    std::vector<int32_t> cidx(slots_, -1);
    std::vector<float>   valid(tq, 0);
    for (int64_t sid = 0; sid < slots_; ++sid) {
      const auto count = counts[sid];
      if (count < 0 || count > width)
        throw forch::exception("gdn metadata: invalid token counts");
      std::fill_n(valid.begin() + sid * width, count, 1.0F);
      cidx[sid] = count > 0 ? static_cast<int32_t>(sid) : -1;
      for (int64_t tap = 0; tap < kernel_; ++tap) {
        const auto relative        = count - kernel_ + tap;
        write[sid * kernel_ + tap] = relative < 0
          ? sid * kernel_ + kernel_ + relative
          : history + sid * width + relative;
      }
    }
    out.push_back(forch::op::load_from_vector(std::move(valid), {tq, 1})
                    .set_name(name("valid", tq, pack)));
    out.push_back(
      forch::op::load_from_vector(std::move(write), {slots_ * kernel_})
        .set_name(name("conv_write", tq, pack)));
    out.push_back(forch::op::load_from_vector(std::move(cidx), {slots_})
                    .set_name(name("conv_cidx", tq, pack)));
  }

  /// Build-time placeholders for compact MTP Verify graph: D slots x M tokens.
  const GDNInputs &verify_inputs(int64_t d, int64_t m) {
    const auto key = std::make_pair(d, m);
    if (auto it = verify_groups_.find(key); it != verify_groups_.end())
      return it->second;
    if (d <= 0 || d > slots_ || m <= 1)
      throw forch::exception("gdn metadata: invalid verify geometry");
    const std::string tag = "gdn_v_d" + std::to_string(d) + "_m"
      + std::to_string(m);
    GDNInputs in{
      .tokens          = d * m,
      .chunked         = false,
      .verify          = true,
      .verify_m        = m,
      .lengths         = forch::op::create_input({d}, forch::DType::INT32)
                           .set_name(tag + "_lengths"),
      .conv_read       = forch::op::create_input({d * m * kernel_},
                           forch::DType::INT64)
                           .set_name(tag + "_conv_read"),
      .conv_write      = forch::op::create_input({slots_ * kernel_},
                           forch::DType::INT64)
                           .set_name(tag + "_conv_write"),
      .verify_in_slots        = forch::op::create_input({d}, forch::DType::INT32)
                                  .set_name(tag + "_in_slots"),
      .verify_out_sids        = forch::op::create_input({d}, forch::DType::INT32)
                                  .set_name(tag + "_out_sids"),
      .verify_state_in_slots  = forch::op::create_input({d}, forch::DType::INT32)
                                  .set_name(tag + "_st_in_slots"),
      .verify_state_out_slots = forch::op::create_input({d}, forch::DType::INT32)
                                  .set_name(tag + "_st_out_slots"),
      .verify_replay_counts   = forch::op::create_input({d}, forch::DType::INT32)
                                  .set_name(tag + "_rep_counts"),
    };
    return verify_groups_.emplace(key, std::move(in)).first->second;
  }

  /// Runtime inputs for MTP Verify:
  /// - conv: in_slots[idx] = offsets[sid]*B + sid, out_sids[idx] = sid
  /// - lazy-commit GDN state: state_in[idx] = banks[sid]*B + sid,
  ///   state_out[idx] = (1-banks[sid])*B + sid, replay_counts[idx] = replay_lens[sid]
  void feed_verify(const std::vector<int64_t> &counts,
    const std::vector<int64_t> &offsets, const std::vector<int64_t> &banks,
    const std::vector<int64_t> &replay_lens, int64_t d, int64_t m,
    forch::TensorList &out) const {
    if (counts.size() != static_cast<size_t>(slots_)
      || offsets.size() != static_cast<size_t>(slots_)
      || banks.size() != static_cast<size_t>(slots_)
      || replay_lens.size() != static_cast<size_t>(slots_))
      throw forch::exception("gdn metadata: verify slot count mismatch");
    const std::string tag = "gdn_v_d" + std::to_string(d) + "_m"
      + std::to_string(m);
    std::vector<int32_t> in_slots(static_cast<size_t>(d), -1);
    std::vector<int32_t> out_sids(static_cast<size_t>(d), 0);
    std::vector<int32_t> st_in_slots(static_cast<size_t>(d), -1);
    std::vector<int32_t> st_out_slots(static_cast<size_t>(d), 0);
    std::vector<int32_t> rep_counts(static_cast<size_t>(d), 0);
    int64_t              idx = 0;
    for (int64_t sid = 0; sid < slots_; ++sid) {
      if (counts[sid] == 0)
        continue;
      if (counts[sid] != m || idx >= d || offsets[sid] < 0 || offsets[sid] >= m
        || banks[sid] < 0 || banks[sid] > 1 || replay_lens[sid] < 0
        || replay_lens[sid] >= m)
        throw forch::exception("gdn metadata: invalid verify slot plan");
      in_slots[idx]     = static_cast<int32_t>(offsets[sid] * slots_ + sid);
      out_sids[idx]     = static_cast<int32_t>(sid);
      st_in_slots[idx]  = static_cast<int32_t>(banks[sid] * slots_ + sid);
      st_out_slots[idx] = static_cast<int32_t>((1 - banks[sid]) * slots_ + sid);
      rep_counts[idx]   = static_cast<int32_t>(replay_lens[sid]);
      ++idx;
    }
    out.push_back(forch::op::load_from_vector(std::move(in_slots), {d})
                    .set_name(tag + "_in_slots"));
    out.push_back(forch::op::load_from_vector(std::move(out_sids), {d})
                    .set_name(tag + "_out_sids"));
    out.push_back(forch::op::load_from_vector(std::move(st_in_slots), {d})
                    .set_name(tag + "_st_in_slots"));
    out.push_back(forch::op::load_from_vector(std::move(st_out_slots), {d})
                    .set_name(tag + "_st_out_slots"));
    out.push_back(forch::op::load_from_vector(std::move(rep_counts), {d})
                    .set_name(tag + "_rep_counts"));
  }

private:
  void check_budget(int64_t tq) const {
    if (tq <= 0 || tq % slots_ || tq / slots_ > kMaxRowsPerSlot)
      throw forch::exception("gdn metadata: invalid per-slot graph capacity");
  }
  static std::string name(const char *kind, int64_t tq, PackType pack) {
    return std::string(pack == PackType::Compact ? "gdn_c_" : "gdn_") + kind
      + "_t" + std::to_string(tq);
  }

  int64_t                                                slots_, kernel_;
  std::map<std::tuple<int64_t, PackType, bool>, GDNInputs> groups_;
  std::map<std::pair<int64_t, int64_t>, GDNInputs>         verify_groups_;
};

class GDNCache {
public:
  static constexpr int64_t kReplayEntryPad = 16;

  GDNCache(forch::Backend *backend, const GDNGeometry &geometry,
    forch::DType state_dtype, std::string name)
      : geo_(geometry), name_(std::move(name)),
        state_(backend, name_ + "_state",
          geometry.slots * (geometry.num_snapshots > 1 ? 2 : 1),
          geometry.num_v_heads * geometry.head_v_dim * geometry.head_k_dim,
          state_dtype),
        conv_(backend, name_ + "_conv",
          geometry.slots * geometry.num_snapshots,
          geometry.conv_state_len * geometry.conv_channels, forch::DType::BF16) {
    if (geometry.num_snapshots > 1) {
      const int64_t entry_stride =
        geometry.head_k_dim + geometry.head_v_dim + kReplayEntryPad;
      replay_.emplace(backend, name_ + "_replay", geometry.slots,
        geometry.num_v_heads * (geometry.num_snapshots - 1) * entry_stride,
        forch::DType::BF16);
    }
  }

  void init() {
    state_.init();
    conv_.init();
    if (replay_)
      replay_->init();
  }

  int64_t slots() const {
    return geo_.slots;
  }
  int64_t num_snapshots() const {
    return geo_.num_snapshots;
  }
  int64_t state_banks() const {
    return geo_.num_snapshots > 1 ? 2 : 1;
  }

  /// Snapshot-0 recurrent state view [B, Nv, Dv, Dk] (prefill / non-MTP decode).
  forch::Tensor state() {
    auto s = state_banks() == 1
      ? state_.input()
      : (state_.input()
          | forch::op::slice({forch::op::Slice::Interval{0, geo_.slots},
            forch::op::Slice::IntervalAll{}}));
    return s
      | forch::op::reshape(
        {geo_.slots, geo_.num_v_heads, geo_.head_v_dim, geo_.head_k_dim});
  }

  /// Full 2-bank recurrent state view [2*B, Nv, Dv, Dk] (in-place lazy-commit verify).
  forch::Tensor state_all() {
    return state_.input()
      | forch::op::reshape({geo_.slots * state_banks(), geo_.num_v_heads,
        geo_.head_v_dim, geo_.head_k_dim});
  }

  /// Compact replay metadata buffer [B, Nv, M-1, Dk+Dv+16] BF16 for lazy-commit verify.
  forch::Tensor replay_buf() {
    if (!replay_)
      throw forch::exception("gdn cache: replay buffer not allocated");
    const int64_t entry_stride =
      geo_.head_k_dim + geo_.head_v_dim + kReplayEntryPad;
    return replay_->input()
      | forch::op::reshape(
        {geo_.slots, geo_.num_v_heads, geo_.num_snapshots - 1, entry_stride});
  }

  /// Conv state view [M*B, state_len, C] for native CausalConv1d and Verify.
  /// Prefill/decode pass cache_indices in [0, B) or -1, so snapshot-0 rows
  /// are mutated in-place directly on HBM without slicing.
  forch::Tensor conv_state() {
    return conv_.input()
      | forch::op::reshape({geo_.slots * geo_.num_snapshots,
        geo_.conv_state_len, geo_.conv_channels});
  }

  // Gather each token's causal window from old history plus this chunk. The
  // second result is the final window of every slot, including unchanged
  // history for slots with no tokens in this step.
  std::pair<forch::Tensor, forch::Tensor> convolution_windows(
    const forch::Tensor &projected, const GDNInputs &in) {
    const auto tq   = projected.shape()[0];
    auto       pool = conv_.input()
      | forch::op::reshape({geo_.slots * geo_.conv_kernel, geo_.conv_channels});
    auto source  = forch::op::cat(0)(pool, projected);
    auto windows = forch::op::index_select(0)(source, in.conv_read)
      | forch::op::reshape({tq, geo_.conv_kernel, geo_.conv_channels});
    auto next = forch::op::index_select(0)(source, in.conv_write)
      | forch::op::reshape({geo_.slots, geo_.conv_kernel * geo_.conv_channels});
    return {windows, next};
  }

  /// Register the in-place write-back. Scatter nodes execute only when they
  /// reach a graph output, but nobody reads their values: exposing whole
  /// pools would copy them back to host every step (~10MB for 18 layers).
  /// A one-element slice keeps the dependency and costs 4 bytes per pool.
  void update(
    const forch::Tensor &conv_next, const forch::Tensor &final_state) {
    state_next_ = tracker(state_.overwrite(final_state), "_state_wb");
    conv_next_  = tracker(conv_.overwrite(conv_next), "_conv_wb");
  }
  /// Both conv_states and state were mutated in-place on HBM (CausalConv1d +
  /// RecurrentGatedDeltaRule). Their primary outputs (.y and .out) already
  /// flow into the residual stream -> logits, so GE executes both kernels and
  /// commits their in-place HBM mutations without explicit tracker outputs.
  void update_inplace(
    const forch::Tensor & /*conv_ref*/, const forch::Tensor & /*state_ref*/) {
    state_next_ = std::nullopt;
    conv_next_  = std::nullopt;
  }
  /// conv_states mutated in-place by CausalConv1d; snapshot-0 state written via
  /// overwrite_prefix so snapshots 1..M-1 are preserved untouched.
  void update_conv_inplace(
    const forch::Tensor & /*conv_ref*/, const forch::Tensor &final_state) {
    state_next_ =
      tracker(state_.overwrite_prefix(final_state, geo_.slots), "_state_wb");
    conv_next_  = std::nullopt;
  }
  void append_write_back(forch::TensorList &outputs) const {
    if (state_next_)
      outputs.push_back(*state_next_);
    if (conv_next_)
      outputs.push_back(*conv_next_);
  }

  /// Device-side zeroing of one slot; outputs are trackers like update().
  void append_reset_updates(
    const forch::Tensor &slot, forch::TensorList &outputs) {
    outputs.push_back(tracker(state_.zero_row(slot), "_state_z"));
    outputs.push_back(tracker(conv_.zero_row(slot), "_conv_z"));
  }

  /// Fast direct device-side zeroing of one slot's snapshot-0 state & conv.
  bool reset_slot_direct(int64_t slot) const {
    return state_.zero_row_direct(slot) && conv_.zero_row_direct(slot);
  }

  void feed(forch::TensorList &inputs) const {
    inputs.push_back(state_.tensor());
    inputs.push_back(conv_.tensor());
  }

  void feed_replay(forch::TensorList &inputs) const {
    if (replay_)
      inputs.push_back(replay_->tensor());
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
  std::optional<Pool>          replay_;
  std::optional<forch::Tensor> state_next_, conv_next_;
};

} // namespace cache
