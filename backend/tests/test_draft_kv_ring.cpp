/// Independent sliding-window draft KV ring: paged wraparound, decode bucket
/// subsets, graph inputs, and the joint prefix-reuse contract with the target.
#include "../cache/gdn-snapshot-manager/gdn-snapshot-manager.hpp"
#include "../cache/slot-map.hpp"
#include "../models/dflash2/draft-kv-ring.hpp"

#include <forch/ops/const.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace finer;
using models::dflash2::DraftKVRing;
using models::dflash2::DraftKVRingConfig;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class T>
static std::vector<T> host_values(const forch::Tensor &t) {
  auto   *host  = dynamic_cast<const forch::op::Const *>(t.get_op());
  int64_t count = 1;
  for (auto d : t.shape())
    count *= d;
  const auto *data = reinterpret_cast<const T *>(host->buffer());
  return {data, data + count};
}

template <class T>
static std::vector<T> fed(
  const forch::TensorList &list, const std::string &name) {
  for (const auto &t : list)
    if (t.get_name() == name)
      return host_values<T>(t);
  throw std::runtime_error("draft ring input was not fed: " + name);
}

// Two-phase prefix reset across the three pools: every pool must agree before
// any of them drops its cached blocks.
static bool reset_three_pools(
  cache::GDNSnapshotManager &gdn, cache::SlotMap &kv, DraftKVRing &ring) {
  if (!gdn.can_reset_prefix_cache() || !ring.can_reset_prefix_cache())
    return false;
  gdn.reset_prefix_cache();
  ring.reset_prefix_cache();
  return kv.reset_prefix_cache();
}

// ── Independent DraftKVRing: long-context wraparound, subset & prefix contract
// ──

static void draft_kv_ring_long_context_and_prefix_contract() {
  // 1. Long-context 0 -> 5000 tokens across 4 slots with wraparound, subset
  //    compaction (b=2), partial speculative commits, and a 4096-token chunk.
  {
    DraftKVRingConfig cfg;
    cfg.slots          = 4;
    cfg.window_tokens  = 2048;
    cfg.block_size     = 128;
    cfg.padding_tokens = 4096;
    cfg.prefix_caching = false;
    DraftKVRing ring(cfg);
    require(ring.window_blocks() == 18 && ring.ring_stride() == 2304
        && ring.num_pages() == 4 * 18,
      "default non-prefix DraftKVRing must be exact B * 18 pages");

    std::vector<int64_t> pool(static_cast<size_t>(ring.storage_rows()), -1);
    const auto          &w_pf  = ring.write_inputs(4096, 4);
    const auto          &w_ver = ring.write_inputs(2 * 6, 2);
    const auto          &p_sub = ring.propose_inputs(2 * 6, 2);
    require(p_sub.slot_block_table->shape() == forch::Shape{2, 18}
        && p_sub.decode_kv_lengths->shape() == forch::Shape{2}
        && p_sub.decode_mask->shape() == forch::Shape{2, 1, 6, 2304},
      "DraftKVRing propose shapes must be bounded to 18 blocks / 2304 stride");

    ring.admit_cold(1);
    ring.admit_cold(3);

    auto check_unique = [](const std::vector<int64_t> &rows) {
      std::set<int64_t> seen(rows.begin(), rows.end());
      require(seen.size() == rows.size(),
        "DraftKVRing write_rows must never contain duplicate scatter indices");
    };

    // Single 4096-token prefill chunk on slot 1 (exceeds 2048 window!).
    std::vector<int64_t> slot1_toks(4096);
    for (int64_t p = 0; p < 4096; ++p)
      slot1_toks[static_cast<size_t>(p)] = 100000 + p;
    const std::vector<int64_t> pf_counts{0, 4096, 0, 0};
    require(ring.can_fit(pf_counts, /*is_prefill=*/true),
      "4096-token prefill chunk must fit in bounded ring");
    ring.reserve(pf_counts, /*is_prefill=*/true);
    forch::TensorList pf_feed;
    ring.feed_write(pf_counts, 4096, cache::PackType::Compact, pf_feed);
    const auto pf_rows = fed<int64_t>(pf_feed, w_pf.write_rows->get_name());
    check_unique(pf_rows);
    for (int64_t p = 0; p < 4096; ++p)
      pool.at(static_cast<size_t>(pf_rows[static_cast<size_t>(p)])) =
        slot1_toks[static_cast<size_t>(p)];
    ring.commit(pf_counts);
    require(ring.position(1) == 4096 && ring.base_block(1) == 16
        && ring.slot_blocks(1).size() == 16,
      "4096-token prefill must retain only trailing 16 window blocks [16..31]");

    // Advance slot 3 to 2600 in chunks of 500 + 100.
    for (int64_t p = 0; p < 2600; p += 500) {
      const auto           take = std::min<int64_t>(500, 2600 - p);
      std::vector<int64_t> chunk(static_cast<size_t>(take));
      for (int64_t j = 0; j < take; ++j)
        chunk[static_cast<size_t>(j)] = 300000 + p + j;
      const std::vector<int64_t> c{0, 0, 0, take};
      require(ring.can_fit(c, true), "slot 3 prefill chunk must fit");
      ring.reserve(c, true);
      forch::TensorList f;
      ring.feed_write(c, 4096, cache::PackType::Compact, f);
      const auto r = fed<int64_t>(f, w_pf.write_rows->get_name());
      check_unique(r);
      for (int64_t j = 0; j < take; ++j)
        pool.at(static_cast<size_t>(r[static_cast<size_t>(j)])) =
          chunk[static_cast<size_t>(j)];
      ring.commit(c);
      require(ring.slot_blocks(3).size() <= 18,
        "live ring blocks must never exceed 18");
    }
    require(ring.position(3) == 2600 && ring.base_block(3) == 4
        && ring.slot_blocks(3).size() == 17,
      "slot 3 at pos=2600 must have base_block=4 and 17 live blocks");

    // Speculative decode steps from 4096 -> 5000 on slot 1 and 2600 -> 3504 on
    // slot 3 using compacted subset active_slots = {1, 3} (width = 6).
    const std::vector<int64_t> active{1, 3};
    std::mt19937_64            rng(19);
    while (ring.position(1) < 5000) {
      const int64_t              c1 = ring.position(1), c3 = ring.position(3);
      const std::vector<int64_t> counts{0, 6, 0, 6};
      require(ring.can_fit(counts, false), "speculative propose must fit");
      ring.reserve(counts, false);
      require(
        ring.slot_blocks(1).size() <= 18 && ring.slot_blocks(3).size() <= 18,
        "reserved ring blocks must stay <= 18");
      forch::TensorList pfeed;
      ring.feed_propose(counts, 12, /*is_causal=*/false, pfeed, active);
      const auto prows = fed<int64_t>(pfeed, p_sub.write_rows->get_name());
      const auto tbl = fed<int32_t>(pfeed, p_sub.slot_block_table->get_name());
      const auto len = fed<int64_t>(pfeed, p_sub.decode_kv_lengths->get_name());
      const auto msk = fed<int8_t>(pfeed, p_sub.decode_mask->get_name());
      check_unique(prows);
      // Write noise sentinel tokens at [c, c+6).
      for (int64_t j = 0; j < 6; ++j) {
        pool.at(static_cast<size_t>(prows[static_cast<size_t>(j)])) =
          -100000 - (c1 + j);
        pool.at(static_cast<size_t>(prows[static_cast<size_t>(6 + j)])) =
          -300000 - (c3 + j);
      }
      // Verify shifted mask + block_table expose exact [q - 2047, c + 6)!
      auto check_slot_view = [&](int64_t row_i, int64_t cursor, int64_t base_id,
                               int64_t noise_base) {
        const int64_t first_blk = ring.keep_first_block(cursor);
        const int64_t base_pos  = first_blk * 128;
        require(len[static_cast<size_t>(row_i)] == cursor + 6 - base_pos,
          "shifted kv_length mismatch");
        require(len[static_cast<size_t>(row_i)] <= 2304,
          "shifted kv_length exceeded 2304");
        for (int64_t j = 0; j < 6; ++j) {
          const int64_t q         = cursor + j;
          const int64_t vis_first = std::max<int64_t>(0, q - 2047);
          const int64_t vis_last  = cursor + 6;
          const auto   *line =
            msk.data() + static_cast<size_t>((row_i * 6 + j) * 2304);
          for (int64_t k = 0; k < 2304; ++k) {
            const int64_t abs_p    = base_pos + k;
            const bool    expected = abs_p >= vis_first && abs_p < vis_last;
            require((line[k] == 0) == expected,
              "shifted decode_mask visibility mismatch");
            if (expected) {
              const auto blk = tbl[static_cast<size_t>(row_i * 18 + k / 128)];
              require(blk > 0, "visible key mapped to dummy block 0");
              const auto stored =
                pool.at(static_cast<size_t>(int64_t(blk) * 128 + k % 128));
              const auto want =
                abs_p < cursor ? (base_id + abs_p) : (noise_base - abs_p);
              require(stored == want,
                "DraftKVRing physical row content mismatch after wraparound");
            }
          }
        }
      };
      check_slot_view(0, c1, 100000, -100000);
      check_slot_view(1, c3, 300000, -300000);

      // Verify overwrites noise with real context tokens, accepts random 1..6.
      ring.reserve(counts, false);
      forch::TensorList vfeed;
      ring.feed_write(counts, 12, cache::PackType::SlotOrdered, vfeed, active);
      const auto vrows = fed<int64_t>(vfeed, w_ver.write_rows->get_name());
      require(vrows == prows, "verify must overwrite exact propose rows");
      for (int64_t j = 0; j < 6; ++j) {
        pool.at(static_cast<size_t>(vrows[static_cast<size_t>(j)])) =
          100000 + c1 + j;
        pool.at(static_cast<size_t>(vrows[static_cast<size_t>(6 + j)])) =
          300000 + c3 + j;
      }
      const int64_t a1 = 1 + int64_t(rng() % 6);
      const int64_t a3 = 1 + int64_t(rng() % 6);
      ring.commit({0, a1, 0, a3});
      require(ring.slot_blocks(1).size() <= 18
          && ring.slot_blocks(3).size() <= 18
          && (ring.position(1) - 1) / 128 - ring.base_block(1) + 1 <= 17
          && (ring.position(3) - 1) / 128 - ring.base_block(3) + 1 <= 17,
        "post-commit blocks must stay <= 18 (<= 17 committed)");
    }
    ring.reset_slot(1);
    ring.reset_slot(3);
    require(ring.can_reset_prefix_cache(), "long-context ring still in use");
    ring.reset_prefix_cache();
    require(ring.used_blocks() == 0 && ring.free_blocks() == ring.num_pages(),
      "long-context DraftKVRing leaked blocks");
  }

  // 2. Prefix cache HIT + eviction MISS/recompute contract with real
  //    PagedSlotMap + AlignedGDNSnapshotManager + DraftKVRing, including
  //    automatic multimodal hash inheritance from SlotMap::block_hash.
  {
    cache::SlotMapConfig kv_cfg;
    kv_cfg.slots          = 2;
    kv_cfg.capacity       = 8192;
    kv_cfg.block_size     = 128;
    kv_cfg.paged          = true;
    kv_cfg.num_pages      = 256;
    kv_cfg.padding_tokens = 4096;
    kv_cfg.prefix_caching = true;
    cache::PagedSlotMap kv(kv_cfg);
    auto                gdn =
      cache::make_gdn_snapshot_manager(kv, 16, cache::EvictionPolicy::LRU);

    DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = 2;
    ring_cfg.window_tokens  = 2048;
    ring_cfg.block_size     = 128;
    ring_cfg.num_pages      = 40; // Small enough to force eviction in step 2c.
    ring_cfg.padding_tokens = 4096;
    ring_cfg.prefix_caching = true;
    DraftKVRing ring(ring_cfg);
    ring.write_inputs(4096, 2);

    std::vector<int64_t> prompt_a(3500);
    for (size_t i = 0; i < prompt_a.size(); ++i)
      prompt_a[i] = int64_t(100 + (i * 17) % 50000);
    std::vector<int64_t> prompt_b(4000);
    for (size_t i = 0; i < prompt_b.size(); ++i)
      prompt_b[i] = int64_t(60000 + (i * 29) % 50000);
    const std::vector<cache::MultimodalContentHash> mm_a{{2000, 64, {42}}};
    const std::vector<cache::MultimodalContentHash> mm_other{{2000, 64, {99}}};

    auto admit_joint =
      [&](int64_t slot, std::span<const int64_t> prompt,
        std::span<const cache::MultimodalContentHash> ranges = {}) {
        std::vector<cache::BlockHash> seen;
        const int64_t                 hit = kv.attach_prefix(
          slot, prompt,
          [&](const cache::BlockHash &h) {
            seen.push_back(h);
            return gdn->contains(h) && ring.has_window(seen);
          },
          ranges);
        gdn->admit(slot, static_cast<int64_t>(prompt.size()), hit, true);
        if (hit > 0)
          ring.attach_window(slot, seen, hit / 128);
        else
          ring.admit_cold(slot);
        return hit;
      };
    auto reset_all = [&](int64_t slot) {
      kv.reset_slot(slot);
      gdn->reset_slot(slot);
      ring.reset_slot(slot);
    };

    // 2a. Cold admit prompt A with multimodal range (checkpoint at 3456).
    require(admit_joint(0, prompt_a, mm_a) == 0, "cold prompt A must miss");
    const auto ckpt = gdn->next_checkpoint(0);
    require(ckpt && *ckpt == 3456, "expected checkpoint at 3456");
    kv.reserve({3456, 0});
    gdn->reserve();
    require(ring.can_fit({3456, 0}, true), "3456 prefill must fit in ring");
    ring.reserve({3456, 0}, true);
    const auto a_pfx = std::span<const int64_t>(prompt_a).first(3456);
    kv.commit({a_pfx, {}});
    gdn->commit({a_pfx, {}});
    ring.commit({3456, 0}, &kv);
    const auto hash_a = *kv.prefix_hash(0);
    require(gdn->contains(hash_a), "GDN snapshot at 3456 must be published");
    require(ring.base_block(0) == 11 && ring.slot_blocks(0).size() == 16,
      "3456-token commit must keep blocks [11..26] (16 blocks)");
    reset_all(0);

    // 2b. Re-admit prompt A with SAME multimodal identity: full HIT at 3456!
    //     Re-admit with DIFFERENT multimodal identity: must MISS!
    require(admit_joint(1, prompt_a, mm_other) == 0,
      "different multimodal range must not hit DraftKVRing");
    reset_all(1);

    require(admit_joint(1, prompt_a, mm_a) == 3456,
      "second prompt A must hit target KV + GDN + DraftKVRing at 3456");
    require(ring.position(1) == 3456 && ring.base_block(1) == 11
        && ring.slot_blocks(1).size() == 16,
      "attached draft ring window must match [11..26]");
    reset_all(1);

    // 2c. Evict part of prompt A's 16-block window from the 40-page DraftKVRing
    //     by running prompt B (in two 2048/1920 chunks -> 31 published blocks),
    //     while target KV (256 pages) & GDN (16 blocks) STILL retain prompt A!
    require(admit_joint(0, prompt_b) == 0, "prompt B must miss");
    for (int64_t start : {int64_t{0}, int64_t{2048}}) {
      const int64_t len = std::min<int64_t>(2048, 3968 - start);
      kv.reserve({len, 0});
      gdn->reserve();
      ring.reserve({len, 0}, true);
      const auto span = std::span<const int64_t>(prompt_b).subspan(start, len);
      kv.commit({span, {}});
      gdn->commit({span, {}});
      ring.commit({len, 0}, &kv);
    }
    reset_all(0);
    require(gdn->contains(hash_a),
      "GDN snapshot for prompt A must still exist to test draft-only miss");

    // 2d. Re-admit prompt A: because DraftKVRing evicted blocks from [11..26],
    //     joint admission MUST return 0 (fallback / full recompute)!
    require(admit_joint(1, prompt_a, mm_a) == 0,
      "evicted draft window block must force joint miss & recompute");
    require(kv.positions()[1] == 0 && ring.position(1) == 0
        && ring.slot_blocks(1).empty(),
      "joint miss must leave target KV and DraftKVRing cleanly at position 0");
    reset_all(1);

    // 2e. Zero-leak reset across all three caches!
    require(reset_three_pools(*gdn, kv, ring) && ring.used_blocks() == 0
        && ring.free_blocks() == ring.num_pages(),
      "reset_prefix_cache must succeed with zero block leaks");
  }
}

int main() {
  try {
    draft_kv_ring_long_context_and_prefix_contract();
    std::cout << "PASS DraftKVRing: 0 -> 5000 token wraparound, 4096-token "
                 "prefill, shifted block table/mask, joint prefix hit and "
                 "eviction fallback\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
