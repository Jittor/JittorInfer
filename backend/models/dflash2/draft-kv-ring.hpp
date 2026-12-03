#pragma once

/// @file draft-kv-ring.hpp
/// @brief Independent paged sliding-window ring pool for DFlash2 draft KV.
///
/// Decouples the 5-layer DFlash2 draft KV cache from the target model's full
/// context SlotMap: each slot retains at most `window_blocks` (18 for a 2048
/// sliding window with block_size=128) physical blocks in its live ring, so
/// draft KV HBM stays bounded regardless of `n_context` or
/// `kv_cache.num_pages`.
///
/// Prefix caching reuses the target SlotMap's already-computed block hashes
/// (zero redundant SHA-256 hashing or multimodal range duplication): a prefix
/// boundary at `hit = m * block_size` is reusable only when every completed
/// block in its trailing sliding window `[keep_first_block(hit), m)` is still
/// cached in `pages_`. Published blocks are immutable (all writes target
/// positions >= committed cursor), so no copy-on-write is needed.

#include "../../cache/attention-metadata.hpp"
#include "../../cache/page-manager/page-manager.hpp"
#include "../../cache/slot-map.hpp"

#include <forch/exception.hpp>
#include <forch/ops/const.hpp>
#include <forch/ops/input.hpp>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace finer::models::dflash2 {

struct DraftKVRingConfig {
  int64_t               slots           = 0;
  int64_t               window_tokens   = 2048;
  int64_t               block_size      = 128;
  int64_t               num_pages       = 0; // 0 chooses default bounded pool.
  int64_t               padding_tokens  = 0;
  cache::EvictionPolicy eviction_policy = cache::EvictionPolicy::LRU;
  bool                  prefix_caching  = false;
  std::string           name            = "draft_kv";
};

class DraftKVRing {
public:
  explicit DraftKVRing(const DraftKVRingConfig &config)
      : cfg_(normalize(config)),
        window_blocks_(
          cache::ceil_div(cfg_.window_tokens, cfg_.block_size) + 2),
        ring_stride_(window_blocks_ * cfg_.block_size),
        padding_pages_(cache::ceil_div(cfg_.padding_tokens, cfg_.block_size)),
        pages_(cache::make_page_manager(cfg_.num_pages, cfg_.eviction_policy)),
        base_block_(static_cast<size_t>(cfg_.slots), 0),
        pos_(static_cast<size_t>(cfg_.slots), 0),
        blocks_(static_cast<size_t>(cfg_.slots)) {}

  int64_t slots() const {
    return cfg_.slots;
  }
  int64_t window_tokens() const {
    return cfg_.window_tokens;
  }
  int64_t block_size() const {
    return cfg_.block_size;
  }
  int64_t window_blocks() const {
    return window_blocks_;
  }
  int64_t ring_stride() const {
    return ring_stride_;
  }
  int64_t num_pages() const {
    return cfg_.num_pages;
  }
  bool prefix_caching() const {
    return cfg_.prefix_caching;
  }
  int64_t free_blocks() const {
    return pages_->free_blocks();
  }
  int64_t used_blocks() const {
    return pages_->used_blocks();
  }
  cache::PageManager *page_manager() {
    return pages_.get();
  }
  const cache::PageManager *page_manager() const {
    return pages_.get();
  }
  bool contains(const cache::BlockHash &hash) const {
    return pages_->find(hash).has_value();
  }
  /// Trailing sliding-window block hashes ending at aligned `end_pos`, read
  /// from the slot's live ring after commit(). Empty if any block is missing.
  std::vector<cache::BlockHash> window_hashes(
    int64_t slot, int64_t end_pos) const {
    check_slot(slot);
    if (!cfg_.prefix_caching || end_pos <= 0 || end_pos % cfg_.block_size != 0)
      return {};
    const auto                    s         = static_cast<size_t>(slot);
    const int64_t                 end_blk   = end_pos / cfg_.block_size;
    const int64_t                 first_blk = keep_first_block(end_pos);
    std::vector<cache::BlockHash> hashes;
    hashes.reserve(static_cast<size_t>(end_blk - first_blk));
    for (int64_t lb = first_blk; lb < end_blk; ++lb) {
      const int64_t off = lb - base_block_[s];
      if (off < 0 || off >= static_cast<int64_t>(blocks_[s].size()))
        return {};
      const auto &h = pages_->block(blocks_[s][static_cast<size_t>(off)]).hash;
      if (!h)
        return {};
      hashes.push_back(*h);
    }
    return hashes;
  }
  int64_t storage_rows() const {
    return (cfg_.num_pages + 1 + padding_pages_) * cfg_.block_size;
  }
  int64_t padding_row(int64_t index) const {
    return (cfg_.num_pages + 1) * cfg_.block_size + index;
  }
  int64_t padding_capacity() const {
    return cfg_.padding_tokens;
  }

  /// Earliest logical block index that can still be visible to any query at
  /// position >= `pos`.
  int64_t keep_first_block(int64_t pos) const {
    const int64_t first_pos =
      std::max<int64_t>(0, pos - (cfg_.window_tokens - 1));
    return first_pos / cfg_.block_size;
  }

  int64_t position(int64_t slot) const {
    check_slot(slot);
    return pos_[static_cast<size_t>(slot)];
  }
  int64_t base_block(int64_t slot) const {
    check_slot(slot);
    return base_block_[static_cast<size_t>(slot)];
  }
  const std::deque<cache::BlockId> &slot_blocks(int64_t slot) const {
    check_slot(slot);
    return blocks_[static_cast<size_t>(slot)];
  }

  /// Physical row of `abs_pos` in `slot`, or -1 if outside the live ring.
  int64_t physical_row_or_none(int64_t slot, int64_t abs_pos) const {
    check_slot(slot);
    if (abs_pos < 0)
      return -1;
    const auto    s   = static_cast<size_t>(slot);
    const int64_t lb  = abs_pos / cfg_.block_size;
    const int64_t off = lb - base_block_[s];
    if (off < 0 || off >= static_cast<int64_t>(blocks_[s].size()))
      return -1;
    return int64_t(blocks_[s][static_cast<size_t>(off)]) * cfg_.block_size
      + abs_pos % cfg_.block_size;
  }

  /// Build-time placeholder for target graphs that scatter context K/V.
  const cache::AttentionInputs &write_inputs(
    int64_t tq, int64_t batch_slots = 0) {
    const auto b = batch_slots > 0 ? batch_slots : cfg_.slots;
    if (tq <= 0 || b <= 0 || b > cfg_.slots)
      throw forch::exception("DraftKVRing: invalid write input shape");
    const auto key = std::make_pair(tq, b);
    if (auto it = write_groups_.find(key); it != write_groups_.end())
      return it->second;
    cache::AttentionInputs in;
    in.tokens     = tq;
    in.slots      = b;
    in.block_size = cfg_.block_size;
    in.write_rows = forch::op::create_input({tq}, forch::DType::INT64)
                      .set_name(write_name(tq, b));
    return write_groups_.emplace(key, std::move(in)).first->second;
  }

  /// Build-time placeholders for a `dflash2_draft` PagedBSND graph.
  const cache::AttentionInputs &propose_inputs(
    int64_t tq, int64_t batch_slots = 0) {
    const auto b = batch_slots > 0 ? batch_slots : cfg_.slots;
    if (tq <= 0 || b <= 0 || b > cfg_.slots || tq % b != 0)
      throw forch::exception("DraftKVRing: invalid propose input shape");
    const auto width = tq / b;
    if (width > cfg_.block_size)
      throw forch::exception("DraftKVRing: draft width exceeds block_size");
    const auto key = std::make_pair(tq, b);
    if (auto it = propose_groups_.find(key); it != propose_groups_.end())
      return it->second;
    const auto             pfx = propose_prefix(tq, b);
    cache::AttentionInputs in;
    in.tokens     = tq;
    in.slots      = b;
    in.block_size = cfg_.block_size;
    in.write_rows = forch::op::create_input({tq}, forch::DType::INT64)
                      .set_name(pfx + "_write_rows");
    in.slot_block_table =
      forch::op::create_input({b, window_blocks_}, forch::DType::INT32)
        .set_name(pfx + "_blocks");
    in.decode_kv_lengths = forch::op::create_input({b}, forch::DType::INT64)
                             .set_name(pfx + "_kv_lengths");
    if (width > 1)
      in.decode_mask =
        forch::op::create_input({b, 1, width, ring_stride_}, forch::DType::INT8)
          .set_name(pfx + "_mask");
    return propose_groups_.emplace(key, std::move(in)).first->second;
  }

  /// Pure capacity probe. For prefill (`is_prefill=true`), draft KV is
  /// write-only so blocks strictly older than `keep_first_block(end_pos)` can
  /// be reclaimed before allocating new blocks in the trailing window.
  bool can_fit(const std::vector<int64_t> &counts, bool is_prefill) const {
    check_counts(counts);
    int64_t                                      needed    = 0;
    int64_t                                      reclaimed = 0;
    std::unordered_map<cache::BlockId, uint32_t> released;
    for (int64_t sid = 0; sid < cfg_.slots; ++sid) {
      const auto s = static_cast<size_t>(sid);
      const auto c = counts[s];
      if (c == 0)
        continue;
      const int64_t end_pos      = pos_[s] + c;
      const int64_t end_last_blk = (end_pos - 1) / cfg_.block_size;
      const int64_t cur_size     = static_cast<int64_t>(blocks_[s].size());
      const int64_t cur_end      = base_block_[s] + cur_size;
      if (is_prefill) {
        const int64_t keep_blk = keep_first_block(end_pos);
        const int64_t drop_end = std::min(cur_end, keep_blk);
        for (int64_t lb = base_block_[s]; lb < drop_end; ++lb) {
          const auto id = blocks_[s][static_cast<size_t>(lb - base_block_[s])];
          if (++released[id] == pages_->block(id).ref_count)
            ++reclaimed;
        }
        if (cur_size == 0 || keep_blk >= cur_end)
          needed += end_last_blk - keep_blk + 1;
        else
          needed += std::max<int64_t>(0, end_last_blk + 1 - cur_end);
      } else {
        const int64_t first_blk = keep_first_block(pos_[s]);
        if (end_last_blk - first_blk + 1 > window_blocks_)
          return false;
        if (cur_size == 0)
          needed += end_last_blk + 1;
        else
          needed += std::max<int64_t>(0, end_last_blk + 1 - cur_end);
      }
    }
    return needed <= pages_->free_blocks() + reclaimed;
  }

  /// Reserve physical pages for this step. Must follow a successful can_fit().
  void reserve(const std::vector<int64_t> &counts, bool is_prefill) {
    check_counts(counts);
    int64_t needed = 0;
    if (is_prefill) {
      if (!can_fit(counts, /*is_prefill=*/true))
        throw std::logic_error(
          "DraftKVRing: execute without a successful capacity probe");
      for (int64_t sid = 0; sid < cfg_.slots; ++sid) {
        const auto s = static_cast<size_t>(sid);
        const auto c = counts[s];
        if (c == 0)
          continue;
        const int64_t end_pos      = pos_[s] + c;
        const int64_t end_last_blk = (end_pos - 1) / cfg_.block_size;
        const int64_t keep_blk     = keep_first_block(end_pos);
        evict_old(sid, keep_blk);
        if (blocks_[s].empty()) {
          needed += end_last_blk - keep_blk + 1;
        } else {
          const int64_t cur_end =
            base_block_[s] + static_cast<int64_t>(blocks_[s].size());
          needed += std::max<int64_t>(0, end_last_blk + 1 - cur_end);
        }
      }
    } else {
      for (int64_t sid = 0; sid < cfg_.slots; ++sid) {
        const auto s = static_cast<size_t>(sid);
        const auto c = counts[s];
        if (c == 0)
          continue;
        const int64_t end_pos      = pos_[s] + c;
        const int64_t end_last_blk = (end_pos - 1) / cfg_.block_size;
        if (end_last_blk - keep_first_block(pos_[s]) + 1 > window_blocks_)
          throw std::logic_error(
            "DraftKVRing: execute without a successful capacity probe");
        if (blocks_[s].empty()) {
          needed += end_last_blk + 1;
        } else {
          const int64_t cur_end =
            base_block_[s] + static_cast<int64_t>(blocks_[s].size());
          needed += std::max<int64_t>(0, end_last_blk + 1 - cur_end);
        }
      }
      if (needed > pages_->free_blocks())
        throw std::logic_error(
          "DraftKVRing: execute without a successful capacity probe");
    }
    if (needed == 0)
      return;
    auto allocated = pages_->allocate(needed);
    if (!allocated)
      throw std::logic_error("DraftKVRing: unexpected page exhaustion");
    size_t next = 0;
    for (int64_t sid = 0; sid < cfg_.slots; ++sid) {
      const auto s = static_cast<size_t>(sid);
      const auto c = counts[s];
      if (c == 0)
        continue;
      const int64_t end_pos      = pos_[s] + c;
      const int64_t end_last_blk = (end_pos - 1) / cfg_.block_size;
      if (blocks_[s].empty())
        base_block_[s] = is_prefill ? keep_first_block(end_pos) : int64_t{0};
      while (base_block_[s] + static_cast<int64_t>(blocks_[s].size())
        <= end_last_blk)
        blocks_[s].push_back((*allocated)[next++]);
    }
  }

  /// Scatter rows for one target step (prefill / decode / verify). Tokens
  /// outside the trailing window and graph padding get distinct padding rows.
  std::vector<int64_t> write_rows(const std::vector<int64_t> &counts,
    int64_t tq, cache::PackType pack,
    std::span<const int64_t> active_slots = {}) const {
    check_counts(counts);
    const int64_t b = active_slots.empty()
      ? cfg_.slots
      : static_cast<int64_t>(active_slots.size());
    if (tq <= 0
      || (pack == cache::PackType::SlotOrdered
        && (b <= 0 || b > cfg_.slots || tq % b != 0)))
      throw std::invalid_argument("DraftKVRing: invalid write_rows budget");
    std::vector<int64_t> rows;
    rows.reserve(static_cast<size_t>(tq));
    int64_t padding = 0;
    auto    pad_row = [&]() -> int64_t {
      if (padding >= cfg_.padding_tokens)
        throw std::out_of_range("DraftKVRing: padding budget exceeded");
      return padding_row(padding++);
    };
    auto row_for = [&](int64_t sid, int64_t abs_pos) -> int64_t {
      const int64_t r = physical_row_or_none(sid, abs_pos);
      return r >= 0 ? r : pad_row();
    };
    if (pack == cache::PackType::SlotOrdered) {
      const auto width = tq / b;
      for (int64_t i = 0; i < b; ++i) {
        const auto sid = active_slots.empty() ? i : active_slots[i];
        check_slot(sid);
        for (int64_t j = 0; j < width; ++j)
          rows.push_back(j < counts[static_cast<size_t>(sid)]
              ? row_for(sid, pos_[static_cast<size_t>(sid)] + j)
              : pad_row());
      }
      return rows;
    }
    for (int64_t sid = 0; sid < cfg_.slots; ++sid)
      for (int64_t j = 0; j < counts[static_cast<size_t>(sid)]; ++j)
        rows.push_back(row_for(sid, pos_[static_cast<size_t>(sid)] + j));
    if (static_cast<int64_t>(rows.size()) > tq)
      throw std::out_of_range("DraftKVRing: compact token budget exceeded");
    while (static_cast<int64_t>(rows.size()) < tq)
      rows.push_back(pad_row());
    return rows;
  }

  /// Feed `draft_write_rows` into a target graph (prefill / decode / verify).
  void feed_write(const std::vector<int64_t> &counts, int64_t tq,
    cache::PackType pack, forch::TensorList &out,
    std::span<const int64_t> active_slots = {}) const {
    const auto  b  = active_slots.empty()
        ? cfg_.slots
        : static_cast<int64_t>(active_slots.size());
    const auto &in = write_groups_.at({tq, b});
    out.push_back(forch::op::load_from_vector(
      write_rows(counts, tq, pack, active_slots), {tq})
        .set_name(in.write_rows->get_name()));
  }

  /// Feed compact PagedBSND metadata into a `dflash2_draft` graph:
  ///   - write_rows: INT64 [b * W]
  ///   - slot_block_table: INT32 [b, window_blocks] (shifted to first_blk)
  ///   - decode_kv_lengths: INT64 [b] (<= ring_stride)
  ///   - decode_mask: INT8 [b, 1, W, ring_stride] (shifted by -base_pos)
  void feed_propose(const std::vector<int64_t> &counts, int64_t tq,
    bool is_causal, forch::TensorList &out,
    std::span<const int64_t> active_slots = {}) const {
    const auto  b     = active_slots.empty()
           ? cfg_.slots
           : static_cast<int64_t>(active_slots.size());
    const auto &in    = propose_groups_.at({tq, b});
    const auto  width = tq / b;

    out.push_back(forch::op::load_from_vector(
      write_rows(counts, tq, cache::PackType::SlotOrdered, active_slots), {tq})
        .set_name(in.write_rows->get_name()));

    std::vector<int32_t> table(static_cast<size_t>(b * window_blocks_), 0);
    std::vector<int64_t> lengths(static_cast<size_t>(b), 1);
    std::vector<int8_t>  mask;
    if (width > 1)
      mask.assign(static_cast<size_t>(b * width * ring_stride_), int8_t{1});

    for (int64_t i = 0; i < b; ++i) {
      const auto sid = active_slots.empty() ? i : active_slots[i];
      const auto s   = static_cast<size_t>(sid);
      const auto cnt = counts[s];
      if (cnt == 0) {
        if (width > 1)
          for (int64_t j = 0; j < width; ++j)
            mask[static_cast<size_t>((i * width + j) * ring_stride_)] = 0;
        continue;
      }
      if (cnt > width)
        throw std::out_of_range("DraftKVRing: slot count exceeds draft width");
      const int64_t c         = pos_[s];
      const int64_t first_blk = keep_first_block(c);
      const int64_t last_blk  = (c + cnt - 1) / cfg_.block_size;
      const int64_t base_pos  = first_blk * cfg_.block_size;
      if (first_blk < base_block_[s]
        || last_blk >= base_block_[s] + static_cast<int64_t>(blocks_[s].size())
        || last_blk - first_blk + 1 > window_blocks_)
        throw std::logic_error("DraftKVRing: live ring does not cover window");

      for (int64_t lb = first_blk; lb <= last_blk; ++lb) {
        const auto col = lb - first_blk;
        table[static_cast<size_t>(i * window_blocks_ + col)] =
          blocks_[s][static_cast<size_t>(lb - base_block_[s])];
      }
      lengths[static_cast<size_t>(i)] = (c + cnt) - base_pos;

      if (width > 1) {
        for (int64_t j = 0; j < width; ++j) {
          auto *line =
            mask.data() + static_cast<size_t>((i * width + j) * ring_stride_);
          if (j >= cnt) {
            line[0] = 0;
            continue;
          }
          const int64_t q = c + j;
          const int64_t vis_first =
            std::max<int64_t>(0, q - (cfg_.window_tokens - 1));
          int64_t vis_last        = is_causal ? (q + 1) : (c + cnt);
          vis_last                = std::min(vis_last, q + cfg_.window_tokens);
          const int64_t rel_first = vis_first - base_pos;
          const int64_t rel_last  = vis_last - base_pos;
          if (rel_first < 0 || rel_last > ring_stride_ || rel_first > rel_last)
            throw std::logic_error("DraftKVRing: shifted mask out of bounds");
          std::fill(line + rel_first, line + rel_last, int8_t{0});
        }
      }
    }

    out.push_back(
      forch::op::load_from_vector(std::move(table), {b, window_blocks_})
        .set_name(in.slot_block_table->get_name()));
    out.push_back(forch::op::load_from_vector(std::move(lengths), {b})
        .set_name(in.decode_kv_lengths->get_name()));
    if (width > 1)
      out.push_back(forch::op::load_from_vector(
        std::move(mask), {b, 1, width, ring_stride_})
          .set_name(in.decode_mask->get_name()));
  }

  /// Advance committed cursors, publish newly completed blocks that reside in
  /// the live ring by reading already-computed hashes from `slot_map`, and
  /// evict old blocks strictly before `keep_first_block(pos)`.
  void commit(const std::vector<int64_t> &counts,
    const cache::SlotMap                 *slot_map = nullptr) {
    check_counts(counts);
    if (cfg_.prefix_caching && !slot_map)
      throw std::invalid_argument(
        "DraftKVRing: prefix_caching commit requires target SlotMap");
    for (int64_t sid = 0; sid < cfg_.slots; ++sid) {
      const auto    s        = static_cast<size_t>(sid);
      const int64_t prev_pos = pos_[s];
      const int64_t new_pos  = prev_pos + counts[s];
      pos_[s]                = new_pos;
      if (cfg_.prefix_caching) {
        const int64_t first_completed = prev_pos / cfg_.block_size;
        const int64_t end_completed   = new_pos / cfg_.block_size;
        for (int64_t lb = first_completed; lb < end_completed; ++lb) {
          const int64_t off = lb - base_block_[s];
          if (off < 0 || off >= static_cast<int64_t>(blocks_[s].size()))
            continue;
          if (const auto hash = slot_map->block_hash(sid, lb))
            pages_->publish(blocks_[s][static_cast<size_t>(off)], *hash);
        }
      }
      evict_old(sid, keep_first_block(new_pos));
    }
  }

  /// Pure prefix-cache query used as `extra_filter` during target KV/GDN
  /// prefix attachment: returns true iff every block in the trailing sliding
  /// window ending at `seen_hashes.size() * block_size` exists in `pages_`.
  bool has_window(std::span<const cache::BlockHash> seen_hashes) const {
    if (!cfg_.prefix_caching || seen_hashes.empty())
      return false;
    const auto    m         = static_cast<int64_t>(seen_hashes.size());
    const int64_t first_blk = keep_first_block(m * cfg_.block_size);
    for (int64_t lb = first_blk; lb < m; ++lb)
      if (!pages_->find(seen_hashes[static_cast<size_t>(lb)]).has_value())
        return false;
    return true;
  }

  /// Attach the cached trailing sliding window for a prefix hit of
  /// `hit_blocks * block_size` tokens. Must follow a matching `has_window`.
  void attach_window(int64_t          slot,
    std::span<const cache::BlockHash> seen_hashes, int64_t hit_blocks) {
    check_free(slot);
    if (!cfg_.prefix_caching || hit_blocks <= 0
      || static_cast<size_t>(hit_blocks) > seen_hashes.size())
      throw std::invalid_argument("DraftKVRing: invalid prefix window attach");
    const int64_t              hit_pos   = hit_blocks * cfg_.block_size;
    const int64_t              first_blk = keep_first_block(hit_pos);
    std::deque<cache::BlockId> acquired;
    try {
      for (int64_t lb = first_blk; lb < hit_blocks; ++lb) {
        const auto id = pages_->acquire(seen_hashes[static_cast<size_t>(lb)]);
        if (!id)
          throw std::logic_error(
            "DraftKVRing: cached window block disappeared before attach");
        acquired.push_back(*id);
      }
    } catch (...) {
      for (auto it = acquired.rbegin(); it != acquired.rend(); ++it)
        pages_->release(*it);
      throw;
    }
    const auto s   = static_cast<size_t>(slot);
    base_block_[s] = first_blk;
    blocks_[s]     = std::move(acquired);
    pos_[s]        = hit_pos;
  }

  /// Initialize a free slot for cold computation from position 0.
  void admit_cold(int64_t slot) {
    check_free(slot);
    const auto s   = static_cast<size_t>(slot);
    base_block_[s] = 0;
    pos_[s]        = 0;
  }

  void reset_slot(int64_t slot) {
    check_slot(slot);
    const auto s = static_cast<size_t>(slot);
    for (auto it = blocks_[s].rbegin(); it != blocks_[s].rend(); ++it)
      pages_->release(*it);
    blocks_[s].clear();
    base_block_[s] = 0;
    pos_[s]        = 0;
  }

  bool can_reset_prefix_cache() const {
    return std::all_of(blocks_.begin(), blocks_.end(),
      [](const auto &blocks) { return blocks.empty(); });
  }

  void reset_prefix_cache() {
    if (!can_reset_prefix_cache() || !pages_->reset_cache())
      throw std::logic_error("DraftKVRing: reset while blocks are held");
  }

private:
  static DraftKVRingConfig normalize(DraftKVRingConfig cfg) {
    if (cfg.slots <= 0 || cfg.window_tokens <= 0 || cfg.block_size <= 0)
      throw std::invalid_argument(
        "DraftKVRing: slots, window_tokens and block_size must be positive");
    if (cfg.num_pages < 0 || cfg.padding_tokens < 0)
      throw std::invalid_argument("DraftKVRing: negative pages or padding");
    const int64_t win_blocks =
      cache::ceil_div(cfg.window_tokens, cfg.block_size) + 2;
    if (!cfg.num_pages) {
      const int64_t base = cfg.slots * win_blocks;
      cfg.num_pages      = cfg.prefix_caching
             ? base + std::min<int64_t>(cfg.slots * 8, 512)
             : base;
    }
    if (cfg.num_pages < win_blocks)
      throw std::invalid_argument(
        "DraftKVRing: num_pages must fit at least one sliding window");
    if (!cfg.padding_tokens)
      cfg.padding_tokens = cfg.slots * cfg.block_size;
    const auto limit     = std::numeric_limits<int32_t>::max();
    const auto pad_pages = cache::ceil_div(cfg.padding_tokens, cfg.block_size);
    if (cfg.num_pages >= limit || pad_pages >= limit - cfg.num_pages
      || cfg.block_size
        > std::numeric_limits<int64_t>::max() / (cfg.num_pages + 1 + pad_pages))
      throw std::invalid_argument("DraftKVRing: physical pool is too large");
    return cfg;
  }

  void check_slot(int64_t slot) const {
    if (slot < 0 || slot >= cfg_.slots)
      throw std::out_of_range("DraftKVRing: invalid slot");
  }
  void check_free(int64_t slot) const {
    check_slot(slot);
    const auto s = static_cast<size_t>(slot);
    if (!blocks_[s].empty() || pos_[s] != 0)
      throw std::logic_error("DraftKVRing: slot is not free");
  }
  void check_counts(const std::vector<int64_t> &counts) const {
    if (counts.size() != static_cast<size_t>(cfg_.slots))
      throw std::invalid_argument("DraftKVRing: slot count mismatch");
    for (auto c : counts)
      if (c < 0)
        throw std::invalid_argument("DraftKVRing: negative token count");
  }

  void evict_old(int64_t slot, int64_t keep_blk) {
    const auto s = static_cast<size_t>(slot);
    while (!blocks_[s].empty() && base_block_[s] < keep_blk) {
      pages_->release(blocks_[s].front());
      blocks_[s].pop_front();
      ++base_block_[s];
    }
    if (blocks_[s].empty())
      base_block_[s] = keep_blk;
  }

  std::string write_name(int64_t tq, int64_t b) const {
    return cfg_.name + "_w_t" + std::to_string(tq)
      + (b == cfg_.slots ? std::string{} : "_b" + std::to_string(b))
      + "_write_rows";
  }
  std::string propose_prefix(int64_t tq, int64_t b) const {
    return cfg_.name + "_p_t" + std::to_string(tq)
      + (b == cfg_.slots ? std::string{} : "_b" + std::to_string(b));
  }

  DraftKVRingConfig                       cfg_;
  int64_t                                 window_blocks_ = 0;
  int64_t                                 ring_stride_   = 0;
  int64_t                                 padding_pages_ = 0;
  std::unique_ptr<cache::PageManager>     pages_;
  std::vector<int64_t>                    base_block_;
  std::vector<int64_t>                    pos_;
  std::vector<std::deque<cache::BlockId>> blocks_;
  std::map<std::pair<int64_t, int64_t>, cache::AttentionInputs> write_groups_;
  std::map<std::pair<int64_t, int64_t>, cache::AttentionInputs> propose_groups_;
};

} // namespace finer::models::dflash2
