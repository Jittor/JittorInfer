/// Joint prefix cache across the three pools that must agree before a prefix
/// is reusable: target KV, GDN snapshots and the draft sliding window.
/// Evicting in one pool discards the counterparts the others can no longer
/// use, and JointPrefixStats attributes every downgrade.
#include "../cache/gdn-snapshot-manager/gdn-snapshot-manager.hpp"
#include "../cache/joint-cache.hpp"
#include "../cache/slot-map.hpp"
#include "../models/dflash2/draft-kv-ring.hpp"

#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

using namespace finer;
using models::dflash2::DraftKVRing;
using models::dflash2::DraftKVRingConfig;

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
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

// Register newly published GDN checkpoints in JointCacheCoordinator using
// already-computed hashes from SlotMap + DraftKVRing::window_hashes (mirrors
// Drafter::on_commit).
static void register_new_checkpoints(const std::vector<int64_t> &counts,
  const cache::SlotMap &kv, const cache::GDNSnapshotManager &gdn,
  const DraftKVRing &ring, cache::JointCacheCoordinator &coord) {
  const int64_t bs = kv.block_size();
  for (int64_t sid = 0; sid < kv.slots(); ++sid) {
    const auto c = counts[static_cast<size_t>(sid)];
    if (c <= 0)
      continue;
    const int64_t new_pos  = kv.positions()[static_cast<size_t>(sid)];
    const int64_t prev_pos = new_pos - c;
    for (int64_t lb = prev_pos / bs; lb < new_pos / bs; ++lb) {
      const auto hash = kv.block_hash(sid, lb);
      if (!hash || !gdn.contains(*hash))
        continue;
      const auto wh = ring.window_hashes(sid, (lb + 1) * bs);
      if (!wh.empty())
        coord.register_checkpoint(*hash, wh);
    }
  }
}

// ── Three-pool joint eviction + JointPrefixStats ──

static void three_pool_joint_eviction_and_stats() {
  auto make_prompt = [](int64_t seed, int64_t len) {
    std::vector<int64_t> p(static_cast<size_t>(len));
    for (int64_t i = 0; i < len; ++i)
      p[static_cast<size_t>(i)] = seed * 100000 + i;
    return p;
  };

  auto seed_prompt = [](cache::PagedSlotMap &kv, cache::GDNSnapshotManager &gdn,
                       DraftKVRing &ring, cache::JointCacheCoordinator &coord,
                       int64_t slot, std::span<const int64_t> prompt,
                       int64_t chunk_len) {
    std::vector<cache::BlockHash> seen;
    int64_t                       max_kv_gdn = 0;
    const int64_t                 hit =
      kv.attach_prefix(slot, prompt, [&](const cache::BlockHash &h) {
        seen.push_back(h);
        if (gdn.contains(h))
          max_kv_gdn = static_cast<int64_t>(seen.size());
        return gdn.contains(h) && ring.has_window(seen);
      });
    gdn.admit(slot, static_cast<int64_t>(prompt.size()), hit, true);
    if (hit > 0)
      ring.attach_window(slot, seen, hit / 128);
    else
      ring.admit_cold(slot);
    coord.record_admission(
      static_cast<int64_t>(seen.size()), max_kv_gdn, hit / 128);

    std::vector<int64_t> counts(static_cast<size_t>(kv.slots()), 0);
    counts[static_cast<size_t>(slot)] = chunk_len;
    kv.reserve(counts);
    gdn.reserve();
    ring.reserve(counts, /*is_prefill=*/true);
    cache::SlotTokens tok_spans(static_cast<size_t>(kv.slots()));
    tok_spans[static_cast<size_t>(slot)] = prompt.subspan(hit, chunk_len);
    kv.commit(tok_spans);
    gdn.commit(tok_spans);
    ring.commit(counts, &kv);
    register_new_checkpoints(counts, kv, gdn, ring, coord);
  };

  // Case 1: GDN evicts a checkpoint -> its 16 orphaned draft blocks are
  // immediately moved to unused_ (joint_draft_discards == 16).
  {
    cache::SlotMapConfig kv_cfg;
    kv_cfg.slots          = 2;
    kv_cfg.capacity       = 4096;
    kv_cfg.block_size     = 128;
    kv_cfg.paged          = true;
    kv_cfg.num_pages      = 256;
    kv_cfg.padding_tokens = 2048;
    kv_cfg.prefix_caching = true;
    cache::PagedSlotMap kv(kv_cfg);
    // 4 GDN blocks for 2 slots: 2 pinned + 2 cached capacity -> 3rd prompt
    // forces LRU eviction of prompt A's GDN checkpoint.
    auto gdn = cache::make_gdn_snapshot_manager(kv, 4,
      cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, 2048);

    DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = 2;
    ring_cfg.window_tokens  = 2048;
    ring_cfg.block_size     = 128;
    ring_cfg.num_pages      = 200; // Roomy: no natural Draft KV eviction!
    ring_cfg.padding_tokens = 2048;
    ring_cfg.prefix_caching = true;
    DraftKVRing ring(ring_cfg);

    cache::JointCacheCoordinator coord(
      kv.page_manager(), gdn->page_manager(), ring.page_manager());

    const auto pA = make_prompt(1, 2050);
    seed_prompt(kv, *gdn, ring, coord, 0, pA, 2048);
    const auto hash_a = *kv.prefix_hash(0);
    const auto win_a  = ring.window_hashes(0, 2048);
    require(win_a.size() == 16 && gdn->contains(hash_a),
      "prompt A must register 16-block draft window and GDN checkpoint");
    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);

    // Seed prompts B, C, D until GDN evicts hash_a.
    for (int64_t s : {2, 3, 4}) {
      const auto p = make_prompt(s, 2050);
      seed_prompt(kv, *gdn, ring, coord, 0, p, 2048);
      kv.reset_slot(0);
      gdn->reset_slot(0);
      ring.reset_slot(0);
      if (!gdn->contains(hash_a))
        break;
    }
    const auto st = coord.stats();
    require(!gdn->contains(hash_a) && st.gdn_evictions >= 1
        && st.draft_evictions == 0 && st.kv_evictions == 0,
      "expected GDN-only eviction of prompt A");
    require(st.joint_draft_discards == 16,
      "evicting a GDN checkpoint must discard its 16 orphaned draft blocks");
    for (const auto &wh : win_a)
      require(!ring.contains(wh),
        "orphaned draft block must be moved to unused_ immediately");

    require(reset_three_pools(*gdn, kv, ring), "Case 1 reset leaked blocks");
    coord.clear_mappings();
  }

  // Case 2: Draft evicts 1 block from a 16-block window -> the GDN checkpoint
  // + remaining 15 orphaned draft blocks are immediately discarded
  // (joint_gdn_discards == 1, joint_draft_discards == 15)!
  {
    cache::SlotMapConfig kv_cfg;
    kv_cfg.slots          = 2;
    kv_cfg.capacity       = 4096;
    kv_cfg.block_size     = 128;
    kv_cfg.paged          = true;
    kv_cfg.num_pages      = 256;
    kv_cfg.padding_tokens = 2048;
    kv_cfg.prefix_caching = true;
    cache::PagedSlotMap kv(kv_cfg);
    auto                gdn = cache::make_gdn_snapshot_manager(kv, 16,
                     cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, 2048);

    // 32 draft pages: prompt A caches 16 blocks; prompt B needs 16 blocks
    // (fills remaining 16 unused pages), then 1 more block (17th) triggers
    // EXACTLY 1 Draft eviction from prompt A -> discards GDN ckpt + 15 draft!
    DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = 2;
    ring_cfg.window_tokens  = 2048;
    ring_cfg.block_size     = 128;
    ring_cfg.num_pages      = 32;
    ring_cfg.padding_tokens = 2048;
    ring_cfg.prefix_caching = true;
    DraftKVRing ring(ring_cfg);

    cache::JointCacheCoordinator coord(
      kv.page_manager(), gdn->page_manager(), ring.page_manager());

    const auto pA = make_prompt(10, 2050);
    seed_prompt(kv, *gdn, ring, coord, 0, pA, 2048);
    const auto hash_a = *kv.prefix_hash(0);
    const auto win_a  = ring.window_hashes(0, 2048);
    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);

    // Prompt B of 2050 tokens (16 blocks = 2048) consumes the remaining 16
    // unused draft pages with 0 evictions.
    const auto pB = make_prompt(20, 2200);
    seed_prompt(kv, *gdn, ring, coord, 0, pB, 2048);
    require(coord.stats().draft_evictions == 0 && gdn->contains(hash_a),
      "exact 32 pages must hold both A and B before 17th block");

    // Advance prompt B by 1 token (starts 17th block): forces 1 Draft eviction
    // from prompt A's window -> cascades to discard GDN hash_a + remaining 15!
    kv.reserve({1, 0});
    gdn->reserve();
    ring.reserve({1, 0}, /*is_prefill=*/false);
    const auto st = coord.stats();
    require(
      st.draft_evictions == 1 && st.gdn_evictions == 0 && st.kv_evictions == 0,
      "expected exactly 1 draft eviction");
    require(!gdn->contains(hash_a) && st.joint_gdn_discards == 1,
      "draft window eviction must discard GDN checkpoint "
      "(joint_gdn_discards==1)");
    require(st.joint_draft_discards == 15,
      "draft window eviction must discard remaining 15 orphaned draft blocks");
    for (const auto &wh : win_a)
      require(!ring.contains(wh),
        "all 16 blocks of broken draft window must be gone");

    const auto extra = std::span<const int64_t>(pB).subspan(2048, 1);
    kv.commit({extra, {}});
    gdn->commit({extra, {}});
    ring.commit({1, 0}, &kv);
    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);
    require(reset_three_pools(*gdn, kv, ring), "Case 2 reset leaked blocks");
    coord.clear_mappings();
  }

  // Case 3: Target KV evicts a block -> dead GDN & draft entries discarded!
  {
    cache::SlotMapConfig kv_cfg;
    kv_cfg.slots          = 2;
    kv_cfg.capacity       = 4096;
    kv_cfg.block_size     = 128;
    kv_cfg.paged          = true;
    kv_cfg.num_pages      = 32; // Holds 16 (A) + 16 (B); 17th evicts A!
    kv_cfg.padding_tokens = 2048;
    kv_cfg.prefix_caching = true;
    cache::PagedSlotMap kv(kv_cfg);
    auto                gdn = cache::make_gdn_snapshot_manager(kv, 16,
                     cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, 2048);

    DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = 2;
    ring_cfg.window_tokens  = 2048;
    ring_cfg.block_size     = 128;
    ring_cfg.num_pages      = 128;
    ring_cfg.padding_tokens = 2048;
    ring_cfg.prefix_caching = true;
    DraftKVRing ring(ring_cfg);

    cache::JointCacheCoordinator coord(
      kv.page_manager(), gdn->page_manager(), ring.page_manager());

    const auto pA = make_prompt(30, 2050);
    seed_prompt(kv, *gdn, ring, coord, 0, pA, 2048);
    const auto hash_a = *kv.prefix_hash(0);
    const auto win_a  = ring.window_hashes(0, 2048);
    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);

    // Prompt B of 2050 tokens allocates 17 Target KV pages -> evicts 1 block
    // from prompt A's Target KV prefix -> cascades to GDN + all 16 draft
    // blocks!
    const auto pB = make_prompt(40, 2200);
    seed_prompt(kv, *gdn, ring, coord, 0, pB, 2049);
    const auto st = coord.stats();
    require(
      st.kv_evictions == 1 && st.gdn_evictions == 0 && st.draft_evictions == 0,
      "expected exactly 1 Target KV eviction");
    require(!gdn->contains(hash_a) && st.joint_gdn_discards == 1
        && st.joint_draft_discards == 16,
      "Target KV eviction must discard dead GDN checkpoint and 16 draft "
      "blocks");
    for (const auto &wh : win_a)
      require(!ring.contains(wh), "KV-invalidated draft block survived");

    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);
    require(reset_three_pools(*gdn, kv, ring), "Case 3 reset leaked blocks");
    coord.clear_mappings();
  }

  // Case 4: JointPrefixStats distinguishes gdn_downgrades vs draft_downgrades!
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
    auto                gdn = cache::make_gdn_snapshot_manager(kv, 16,
                     cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, 2048);

    DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = 2;
    ring_cfg.window_tokens  = 2048;
    ring_cfg.block_size     = 128;
    ring_cfg.num_pages      = 128;
    ring_cfg.padding_tokens = 4096;
    ring_cfg.prefix_caching = true;
    DraftKVRing ring(ring_cfg);

    cache::JointCacheCoordinator coord(
      kv.page_manager(), gdn->page_manager(), ring.page_manager());

    // 4a. Cold admit 3500-token prompt: prefill 2048 (saves GDN@2048) + 1452
    //     (KV caches blocks 0..26 = 27 blocks, GDN only has block 16 = 2048).
    const auto pLong = make_prompt(50, 3500);
    seed_prompt(kv, *gdn, ring, coord, 0, pLong, 2048);
    {
      kv.reserve({1452, 0});
      gdn->reserve();
      ring.reserve({1452, 0}, true);
      const auto tail = std::span<const int64_t>(pLong).subspan(2048, 1452);
      kv.commit({tail, {}});
      gdn->commit({tail, {}});
      ring.commit({1452, 0}, &kv);
      register_new_checkpoints({1452, 0}, kv, *gdn, ring, coord);
    }
    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);
    auto s1 = coord.stats();
    require(s1.queries == 1 && s1.kv_matched_blocks == 0
        && s1.joint_hit_blocks == 0 && s1.gdn_downgrades == 0
        && s1.draft_downgrades == 0,
      "cold admission stats mismatch");

    // 4b. Re-admit 3500-token prompt: Target KV matches 27 blocks, GDN has
    //     checkpoint only at 16 -> gdn_downgrades == 1, draft_downgrades == 0!
    {
      std::vector<cache::BlockHash> seen;
      int64_t                       max_kv_gdn = 0;
      const int64_t                 hit =
        kv.attach_prefix(1, pLong, [&](const cache::BlockHash &h) {
          seen.push_back(h);
          if (gdn->contains(h))
            max_kv_gdn = static_cast<int64_t>(seen.size());
          return gdn->contains(h) && ring.has_window(seen);
        });
      gdn->admit(1, static_cast<int64_t>(pLong.size()), hit, true);
      require(hit == 2048 && seen.size() == 27 && max_kv_gdn == 16,
        "expected KV=27, GDN=16, joint=16");
      ring.attach_window(1, seen, hit / 128);
      coord.record_admission(
        static_cast<int64_t>(seen.size()), max_kv_gdn, hit / 128);
      kv.reset_slot(1);
      gdn->reset_slot(1);
      ring.reset_slot(1);
    }
    auto s2 = coord.stats();
    require(s2.queries == 2 && s2.kv_matched_blocks == 27
        && s2.joint_hit_blocks == 16 && s2.gdn_downgrades == 1
        && s2.draft_downgrades == 0,
      "GDN-capped hit must count as gdn_downgrade, not draft_downgrade");

    // 4c. Now break Draft window directly (simulating a pinned GDN snapshot
    //     whose draft window missed): kv_blocks=27, kv_gdn_blocks=16,
    //     joint_blocks=0 -> draft_downgrades == 1!
    {
      const auto p2050 = std::span<const int64_t>(pLong).first(2050);
      std::vector<cache::BlockHash> seen0;
      const int64_t                 h0 =
        kv.attach_prefix(0, p2050, [&](const cache::BlockHash &h) {
          seen0.push_back(h);
          return gdn->contains(h) && ring.has_window(seen0);
        });
      gdn->admit(0, static_cast<int64_t>(p2050.size()), h0, true);
      require(h0 == 2048, "expected hit at 2048");
      // Do NOT attach draft window on slot 0, so draft block 0 has ref_count=0.
      require(ring.page_manager()->discard_unreferenced(seen0[0]) == 1,
        "failed to discard unreferenced draft block 0");

      std::vector<cache::BlockHash> seen1;
      int64_t                       max_kv_gdn = 0;
      const int64_t                 hit =
        kv.attach_prefix(1, pLong, [&](const cache::BlockHash &h) {
          seen1.push_back(h);
          if (gdn->contains(h))
            max_kv_gdn = static_cast<int64_t>(seen1.size());
          return gdn->contains(h) && ring.has_window(seen1);
        });
      gdn->admit(1, static_cast<int64_t>(pLong.size()), hit, true);
      require(hit == 0 && seen1.size() == 27 && max_kv_gdn == 16,
        "missing draft block must force joint_blocks=0 while KV=27 & GDN=16");
      coord.record_admission(
        static_cast<int64_t>(seen1.size()), max_kv_gdn, hit / 128);
      kv.reset_slot(0);
      gdn->reset_slot(0);
      kv.reset_slot(1);
      gdn->reset_slot(1);
    }
    auto s3 = coord.stats();
    require(
      s3.queries == 3 && s3.gdn_downgrades == 1 && s3.draft_downgrades == 1,
      "draft-window miss with GDN present must count as draft_downgrade");

    require(reset_three_pools(*gdn, kv, ring), "Case 4 reset leaked blocks");
    coord.clear_mappings();
  }

  // Case 5: PromptEnd policy across all three pools:
  // A 3500-token prompt prefilled in two chunks (2048 + 1408 -> 3456 + 44)
  // registers ONLY ONE checkpoint (at 3456 = 27 blocks) with its trailing
  // 16-block draft window, so a follow-up request hits all 27 blocks with zero
  // GDN downgrade and zero intermediate GDN checkpoints!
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
    auto                gdn = cache::make_gdn_snapshot_manager(kv, 16,
                     cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::PromptEnd);

    DraftKVRingConfig ring_cfg;
    ring_cfg.slots          = 2;
    ring_cfg.window_tokens  = 2048;
    ring_cfg.block_size     = 128;
    ring_cfg.num_pages      = 128;
    ring_cfg.padding_tokens = 4096;
    ring_cfg.prefix_caching = true;
    DraftKVRing ring(ring_cfg);

    cache::JointCacheCoordinator coord(
      kv.page_manager(), gdn->page_manager(), ring.page_manager());

    const auto pLong = make_prompt(70, 3500);
    // Cold admission + chunk 1 (2048): must NOT publish GDN checkpoint.
    kv.attach_prefix(0, pLong, [](const cache::BlockHash &) { return false; });
    gdn->admit(0, static_cast<int64_t>(pLong.size()), 0, true);
    require(gdn->next_checkpoint(0) == 3456,
      "PromptEnd must target 3456 for 3500-token prompt");
    {
      kv.reserve({2048, 0});
      gdn->reserve();
      ring.reserve({2048, 0}, true);
      const auto c1 = std::span<const int64_t>(pLong).subspan(0, 2048);
      kv.commit({c1, {}});
      gdn->commit({c1, {}});
      ring.commit({2048, 0}, &kv);
      register_new_checkpoints({2048, 0}, kv, *gdn, ring, coord);
      require(!gdn->contains(*kv.prefix_hash(0))
          && coord.registered_checkpoints() == 0,
        "PromptEnd chunk 1 at 2048 must not publish or register checkpoint");
    }
    // Chunk 2 (1408 -> 3456): lands on last_prefix_position(), publishes 1 ckpt.
    {
      kv.reserve({1408, 0});
      gdn->reserve();
      ring.reserve({1408, 0}, true);
      const auto c2 = std::span<const int64_t>(pLong).subspan(2048, 1408);
      kv.commit({c2, {}});
      gdn->commit({c2, {}});
      ring.commit({1408, 0}, &kv);
      register_new_checkpoints({1408, 0}, kv, *gdn, ring, coord);
      require(gdn->contains(*kv.prefix_hash(0))
          && coord.registered_checkpoints() == 1,
        "PromptEnd chunk 2 at 3456 must publish and register exactly 1 ckpt");
    }
    // Tail (44 -> 3500).
    {
      kv.reserve({44, 0});
      gdn->reserve();
      ring.reserve({44, 0}, true);
      const auto c3 = std::span<const int64_t>(pLong).subspan(3456, 44);
      kv.commit({c3, {}});
      gdn->commit({c3, {}});
      ring.commit({44, 0}, &kv);
      register_new_checkpoints({44, 0}, kv, *gdn, ring, coord);
    }
    kv.reset_slot(0);
    gdn->reset_slot(0);
    ring.reset_slot(0);

    // Follow-up turn extending pLong hits all 27 blocks (3456 tokens) with 0
    // GDN downgrade and 0 draft downgrade!
    std::vector<int64_t> turn2 = pLong;
    turn2.resize(3700, 999);
    std::vector<cache::BlockHash> seen;
    int64_t                       max_kv_gdn = 0;
    const int64_t                 hit =
      kv.attach_prefix(1, turn2, [&](const cache::BlockHash &h) {
        seen.push_back(h);
        if (gdn->contains(h))
          max_kv_gdn = static_cast<int64_t>(seen.size());
        return gdn->contains(h) && ring.has_window(seen);
      });
    gdn->admit(1, static_cast<int64_t>(turn2.size()), hit, true);
    require(hit == 3456 && seen.size() == 27 && max_kv_gdn == 27,
      "PromptEnd follow-up must achieve full 27-block joint hit");
    ring.attach_window(1, seen, hit / 128);
    coord.record_admission(
      static_cast<int64_t>(seen.size()), max_kv_gdn, hit / 128);
    const auto st = coord.stats();
    require(st.gdn_downgrades == 0 && st.draft_downgrades == 0
        && st.joint_hit_blocks == 27,
      "PromptEnd follow-up must have zero GDN/draft downgrades");
    kv.reset_slot(1);
    gdn->reset_slot(1);
    ring.reset_slot(1);
    require(reset_three_pools(*gdn, kv, ring), "Case 5 reset leaked blocks");
    coord.clear_mappings();
  }
}

int main() {
  try {
    three_pool_joint_eviction_and_stats();
    std::cout << "PASS joint cache: three-pool eviction discards orphaned "
                 "counterparts, JointPrefixStats separates GDN and draft "
                 "downgrades\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
