#include "../cache/gdn-snapshot-manager/gdn-snapshot-manager.hpp"
#include "../cache/gdn.hpp"
#include "../cache/slot-map.hpp"

#include <forch/ops/const.hpp>

#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <class F>
static void rejects(F &&fn, const char *message) {
  bool caught = false;
  try {
    fn();
  } catch (const std::exception &) {
    caught = true;
  }
  require(caught, message);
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
  throw std::runtime_error("gdn input was not fed: " + name);
}

static uint64_t seq_hash(const std::vector<int64_t> &seq) {
  uint64_t h = 0;
  for (auto t : seq)
    h = h * 1000003 + uint64_t(t) + 1;
  return h;
}

static int64_t admit_joint(cache::SlotMap &kv, cache::GDNSnapshotManager &gdn,
  int64_t slot, std::span<const int64_t> prompt, bool reusable) {
  int64_t hit = 0;
  if (reusable)
    hit = kv.attach_prefix(
      slot, prompt, [&](const cache::BlockHash &h) { return gdn.contains(h); });
  gdn.admit(slot, static_cast<int64_t>(prompt.size()), hit, reusable);
  return hit;
}

static void reset_joint(
  cache::SlotMap &kv, cache::GDNSnapshotManager &gdn, int64_t slot) {
  kv.reset_slot(slot);
  gdn.reset_slot(slot);
}

static bool reset_cache_joint(
  cache::SlotMap &kv, cache::GDNSnapshotManager &gdn) {
  if (kv.info().usage != 0 || !gdn.can_reset_prefix_cache())
    return false;
  gdn.reset_prefix_cache();
  return kv.reset_prefix_cache();
}

// Unified block-pool GDN (gdn_cache_blocks > 0): AlignedGDNSnapshotManager
// speculative reserve/commit/cancel, block-boundary zero-copy publish, COW on
// published source, tight-pool can_reserve_speculative, refcount conservation,
// and rejection of non-block-state speculative GDNMetadata.
static void gdn_unified_block_mode() {
  constexpr int64_t slots = 2, kernel = 4, spec = 4, block_size = 4,
                    blocks = 14;
  rejects(
    [&] {
      cache::GDNMetadata bad(
        slots, kernel, {.block_state = false, .spec_width = spec});
    },
    "GDNMetadata must reject speculative mode without block_state");

  cache::SlotMapConfig kv_cfg;
  kv_cfg.slots          = slots;
  kv_cfg.capacity       = 256;
  kv_cfg.block_size     = block_size;
  kv_cfg.paged          = true;
  kv_cfg.num_pages      = 128;
  kv_cfg.padding_tokens = 32;
  kv_cfg.prefix_caching = true;
  cache::PagedSlotMap kv(kv_cfg);
  auto                mgr =
    cache::make_gdn_snapshot_manager(kv, blocks, cache::EvictionPolicy::LRU);
  cache::GDNMetadata meta(
    slots, kernel, {.block_state = true, .spec_width = spec});

  const int64_t rows = mgr->storage_rows();
  require(rows == blocks + 1, "block pool must include dummy row 0");
  std::vector<uint64_t>             state(rows, 0);
  std::vector<int64_t>              conv(rows * kernel, 0);
  std::vector<std::vector<int64_t>> committed(slots);

  auto run_verify = [&](const std::vector<std::vector<int64_t>> &step_tokens,
                      const std::vector<int64_t>                &accept_n) {
    std::vector<int64_t> counts(slots);
    for (int64_t s = 0; s < slots; ++s)
      counts[s] = static_cast<int64_t>(step_tokens[s].size());
    require(kv.can_fit(counts) && mgr->can_reserve_speculative(counts),
      "expected capacity for speculative block verify");
    kv.reserve(counts);
    mgr->reserve_speculative(counts, spec);
    const auto &read  = mgr->read_blocks();
    const auto &write = mgr->write_blocks();
    // Emulate qwen35_gdn_cow when read != write (only slots with read !=
    // write).
    if (read != write)
      for (int64_t s = 0; s < slots; ++s)
        if (read[s] != write[s])
          state.at(write[s]) = state.at(read[s]);
    meta.set_state_blocks(read, write);
    meta.set_spec_blocks(mgr->spec_blocks());
    const int64_t     tq = slots * spec;
    const auto       &in = meta.inputs(tq, cache::PackType::SlotOrdered);
    forch::TensorList fed_inputs;
    meta.feed(counts, tq, cache::PackType::SlotOrdered, fed_inputs);
    const auto sr  = fed<int64_t>(fed_inputs, in.state_read->get_name());
    const auto ids = fed<int32_t>(fed_inputs, in.indices->get_name());
    const auto cd  = fed<int64_t>(fed_inputs, in.spec_conv_write->get_name());
    const auto val = fed<float>(fed_inputs, in.valid.get_name());
    const auto cr  = host_values<int64_t>(in.conv_read);

    std::vector<int64_t> tokens(tq, -7);
    for (int64_t s = 0; s < slots; ++s)
      for (int64_t j = 0; j < counts[s]; ++j)
        tokens[s * spec + j] = step_tokens[s][j];
    std::vector<int64_t> source;
    for (int64_t s = 0; s < slots; ++s)
      for (int64_t k = 0; k < kernel; ++k)
        source.push_back(conv.at(sr[s] * kernel + k));
    source.insert(source.end(), tokens.begin(), tokens.end());
    std::vector<int64_t> windows(tq * kernel);
    for (int64_t i = 0; i < tq * kernel; ++i)
      windows[i] = source.at(cr[i]);

    for (int64_t s = 0; s < slots; ++s) {
      auto h = state.at(ids[s * spec]);
      for (int64_t j = 0; j < spec; ++j) {
        const auto row = s * spec + j;
        if (val[row] > 0.5f)
          h = h * 1000003 + uint64_t(tokens[row]) + 1;
        state.at(ids[row]) = h;
      }
    }
    for (int64_t row = 0; row < tq; ++row)
      for (int64_t k = 0; k < kernel; ++k)
        conv.at(cd[row] * kernel + k) = windows[row * kernel + k];

    cache::SlotTokens tok_spans(slots);
    for (int64_t s = 0; s < slots; ++s) {
      tok_spans[s] =
        std::span<const int64_t>(step_tokens[s]).first(accept_n[s]);
      committed[s].insert(
        committed[s].end(), tok_spans[s].begin(), tok_spans[s].end());
    }
    kv.commit(tok_spans);
    mgr->commit_speculative(tok_spans);
    for (int64_t s = 0; s < slots; ++s) {
      const auto blk = mgr->read_blocks()[s];
      require(blk > 0 && state.at(blk) == seq_hash(committed[s]),
        "block-pool winner state mismatch");
      for (int64_t tap = 0; tap < kernel; ++tap) {
        const auto back = int64_t(committed[s].size()) - kernel + tap;
        require(
          conv.at(blk * kernel + tap) == (back < 0 ? 0 : committed[s][back]),
          "block-pool winner conv mismatch");
      }
    }
  };

  // 1. Admit slot 0 cold, verify across a block_size=4 boundary to publish.
  const std::vector<int64_t> prompt{10, 11, 12, 13, 14, 15};
  require(admit_joint(kv, *mgr, 0, prompt, true) == 0, "cold admit must miss");
  // Cancel check: reserve_speculative followed by cancel leaks zero blocks.
  mgr->reserve_speculative({4, 0}, spec);
  mgr->cancel();
  // Step 1: 4 tokens on slot 0 (slot 1 idle -> dummy row 0), accept 4 -> hits
  // block_size=4 boundary and publishes winner with zero copy!
  run_verify({{10, 11, 12, 13}, {}}, {4, 0});
  const auto snap_block = mgr->read_blocks()[0];
  const auto snap_hash  = *kv.prefix_hash(0);
  require(mgr->contains(snap_hash),
    "speculative commit on block boundary must publish snapshot");

  // 2. Admit slot 1 with same prefix: must attach the published snapshot!
  require(admit_joint(kv, *mgr, 1, prompt, true) == 4
      && mgr->read_blocks()[1] == snap_block,
    "slot 1 must attach snapshot published by speculative verify");
  committed[1] = {10, 11, 12, 13};

  // 3. Both slots verify from the SAME published snapshot -> COW must fork
  // without mutating snap_block!
  const auto           snap_state_before = state.at(snap_block);
  std::vector<int64_t> snap_conv_before(conv.begin() + snap_block * kernel,
    conv.begin() + (snap_block + 1) * kernel);
  run_verify({{14, 15, 16, 17}, {24, 25, 26, 27}}, {2, 3});
  require(state.at(snap_block) == snap_state_before,
    "COW mutated published snapshot state");
  for (int64_t k = 0; k < kernel; ++k)
    require(conv.at(snap_block * kernel + k) == snap_conv_before[k],
      "COW mutated published snapshot conv");
  require(mgr->read_blocks()[0] != snap_block
      && mgr->read_blocks()[1] != snap_block
      && mgr->read_blocks()[0] != mgr->read_blocks()[1],
    "forked slots must occupy distinct private blocks");

  // 4. Stress random partial commits & idle slots to catch any block/refcount
  // leak.
  std::mt19937_64 rng(17);
  for (int step = 0; step < 60; ++step) {
    std::vector<std::vector<int64_t>> toks(slots);
    std::vector<int64_t>              acc(slots, 0);
    for (int64_t s = 0; s < slots; ++s) {
      const int64_t c = int64_t(rng() % (spec + 1));
      for (int64_t j = 0; j < c; ++j)
        toks[s].push_back(int64_t(rng() % 500) + 1);
      acc[s] = c ? 1 + int64_t(rng() % c) : 0;
    }
    run_verify(toks, acc);
  }

  // 5. Tight-pool can_reserve_speculative check: with 6 blocks for 2 slots,
  // 2 blocks are pinned by slots -> 4 free. Requesting {4, 4} needs 6 > 4!
  {
    cache::PagedSlotMap kv_tight(kv_cfg);
    auto                tight =
      cache::make_gdn_snapshot_manager(kv_tight, 6, cache::EvictionPolicy::LRU);
    require(tight->can_reserve_speculative({4, 2}),
      "3 + 1 = 4 extra blocks should fit in 4 free blocks");
    require(!tight->can_reserve_speculative({4, 3}),
      "3 + 2 = 5 extra blocks must report infeasible");
    require(
      reset_cache_joint(kv_tight, *tight), "idle tight pool reset failed");
  }

  // 6. Reset all slots and reset_prefix_cache: fails if any block leaked!
  reset_joint(kv, *mgr, 0);
  reset_joint(kv, *mgr, 1);
  require(reset_cache_joint(kv, *mgr),
    "reset_prefix_cache failed: speculative block refcount leaked");
}

// Verify exact tight GDN block bound for multi-bucket speculative verification:
// S resident read blocks (including idle slots) + b * (d + 1) simultaneous
// COW + temp blocks, with no +1 off-by-one from dummy row 0.
static void gdn_speculative_min_blocks_exact_bound() {
  constexpr int64_t S = 4, b = 2, d = 3; // bucket (2, 3) inside 4-slot pool
  const int64_t     exact =
    cache::AlignedGDNSnapshotManager::min_speculative_blocks(S, b, d);
  require(exact == S + b * (d + 1) && exact == 12,
    "min_speculative_blocks must equal max(2*S, S + b*(d+1))");

  auto probe_worst_case_cow = [&](int64_t pool_blocks) -> bool {
    cache::SlotMapConfig kv_cfg;
    kv_cfg.slots          = S;
    kv_cfg.capacity       = 512;
    kv_cfg.block_size     = 128;
    kv_cfg.paged          = true;
    kv_cfg.num_pages      = 32;
    kv_cfg.padding_tokens = 256;
    kv_cfg.prefix_caching = true;
    cache::PagedSlotMap kv(kv_cfg);
    auto                gdn = cache::make_gdn_snapshot_manager(kv, pool_blocks,
                     cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Aligned);

    // Slots 0 and 1 each publish a distinct 128-token snapshot; slots 2 and 3
    // stay idle (holding 2 private blocks in read_[2], read_[3]).
    std::vector<int64_t> p0(129, 10), p1(129, 20);
    admit_joint(kv, *gdn, 0, p0, true);
    admit_joint(kv, *gdn, 1, p1, true);
    kv.reserve({128, 128, 0, 0});
    gdn->reserve();
    kv.commit({std::span<const int64_t>(p0).first(128),
      std::span<const int64_t>(p1).first(128), {}, {}});
    gdn->commit({std::span<const int64_t>(p0).first(128),
      std::span<const int64_t>(p1).first(128), {}, {}});

    // Both active slots now sit on distinct published snapshots while 2 idle
    // slots pin 2 private blocks. Reserving b=2 slots of width d+1=4 requires
    // 2*(3+1) = 8 new blocks on top of the 4 resident read blocks = 12 total.
    const std::vector<int64_t> counts{d + 1, d + 1, 0, 0};
    const bool                 fits = gdn->can_reserve_speculative(counts);
    if (fits) {
      gdn->reserve_speculative(counts, d + 1);
      gdn->cancel();
    }
    return fits;
  };

  require(probe_worst_case_cow(exact),
    "exact min_speculative_blocks must guarantee worst-case COW fit");
  require(!probe_worst_case_cow(exact - 1),
    "exact - 1 blocks must fail worst-case simultaneous COW (proves tight "
    "bound)");
}

// Fixed-interval GDN checkpointing (2048): prefill + speculative boundary
// crossing.
static void gdn_fixed_interval_checkpointing() {
  constexpr int64_t slots = 2, kernel = 4, spec = 6, block_size = 128,
                    interval = 2048, gdn_blocks = 24;
  cache::SlotMapConfig kv_cfg;
  kv_cfg.slots          = slots;
  kv_cfg.capacity       = 8192;
  kv_cfg.block_size     = block_size;
  kv_cfg.paged          = true;
  kv_cfg.num_pages      = 256;
  kv_cfg.padding_tokens = 2048;
  kv_cfg.prefix_caching = true;

  // 1. Prefill alignment: aligns to 2048, skips non-2048 boundaries.
  {
    cache::PagedSlotMap kv(kv_cfg);
    auto gdn = cache::make_gdn_snapshot_manager(kv, gdn_blocks,
      cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, interval);

    std::vector<int64_t> prompt(3500);
    for (size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = int64_t(100 + i);

    require(
      admit_joint(kv, *gdn, 0, prompt, true) == 0, "cold prompt must miss");
    require(gdn->next_checkpoint(0) == 2048,
      "2048-interval prefill must target 2048, not 3456");

    // Step in 128-token chunks up to 1920: none should publish a GDN snapshot.
    for (int64_t pos = 0; pos < 1920; pos += 128) {
      kv.reserve({128, 0});
      gdn->reserve();
      const auto span = std::span<const int64_t>(prompt).subspan(pos, 128);
      kv.commit({span, {}});
      gdn->commit({span, {}});
      require(
        kv.prefix_hash(0).has_value() && !gdn->contains(*kv.prefix_hash(0)),
        "non-2048 boundary must not publish a GDN snapshot");
      require(gdn->next_checkpoint(0) == 2048,
        "next_checkpoint must stay at 2048 until reached");
    }

    // 1920 -> 2048 publishes GDN snapshot at 2048; no further checkpoint <=
    // 3456.
    kv.reserve({128, 0});
    gdn->reserve();
    const auto span_2048 = std::span<const int64_t>(prompt).subspan(1920, 128);
    kv.commit({span_2048, {}});
    gdn->commit({span_2048, {}});
    const auto hash_2048 = *kv.prefix_hash(0);
    require(
      gdn->contains(hash_2048), "2048 boundary must publish a GDN snapshot");
    require(!gdn->next_checkpoint(0).has_value(),
      "no further 2048 multiple exists <= 3456");

    // 2048 -> 3456 (non-2048 aligned) must NOT publish at 3456.
    kv.reserve({3456 - 2048, 0});
    gdn->reserve();
    const auto span_3456 =
      std::span<const int64_t>(prompt).subspan(2048, 3456 - 2048);
    kv.commit({span_3456, {}});
    gdn->commit({span_3456, {}});
    const auto hash_3456 = *kv.prefix_hash(0);
    require(!gdn->contains(hash_3456),
      "3456 is not a multiple of 2048 and must not publish");
    reset_joint(kv, *gdn, 0);

    // Re-admit 3500-token prompt: must hit exact 2048!
    require(admit_joint(kv, *gdn, 1, prompt, true) == 2048,
      "2048-interval prompt re-admission must hit exact 2048");
    reset_joint(kv, *gdn, 1);
    require(reset_cache_joint(kv, *gdn), "2048-interval reset leaked blocks");
  }

  // 2. Speculative decode stepping OVER 2048 (2046 -> 2050, accepting n=4):
  //    blocks[1] holds exact state@2048 and is published under hash_2048 while
  //    winner = blocks[3] stays pinned in read_[0] with state@2050!
  {
    cache::PagedSlotMap kv(kv_cfg);
    auto gdn = cache::make_gdn_snapshot_manager(kv, gdn_blocks,
      cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, interval);
    cache::GDNMetadata  meta(
      slots, kernel, {.block_state = true, .spec_width = spec});

    const int64_t         rows = gdn->storage_rows();
    std::vector<uint64_t> state(rows, 0);
    std::vector<int64_t>  conv(rows * kernel, 0);

    std::vector<int64_t> seq(2100);
    for (size_t i = 0; i < seq.size(); ++i)
      seq[i] = int64_t(1000 + i);

    std::vector<int64_t> p2046(seq.begin(), seq.begin() + 2046);
    require(
      admit_joint(kv, *gdn, 0, p2046, true) == 0, "cold 2046 prompt must miss");
    require(!gdn->next_checkpoint(0).has_value(),
      "2046-token prompt has no 2048 checkpoint");
    kv.reserve({2046, 0});
    gdn->reserve();
    {
      const auto wb = gdn->write_blocks()[0];
      state.at(wb)  = seq_hash(p2046);
      for (int64_t tap = 0; tap < kernel; ++tap)
        conv.at(wb * kernel + tap) = p2046[p2046.size() - kernel + tap];
    }
    kv.commit({p2046, {}});
    gdn->commit({p2046, {}});
    require(kv.positions()[0] == 2046
        && (!kv.last_published_block(0).has_value()
          || kv.last_published_block(0)->first == 1920),
      "2046 prefill last published block must be 1920");

    // Speculative verify step: 6 candidate tokens [2046..2051], accept n=4 ->
    // lands at 2050, stepping strictly OVER 2048!
    std::vector<int64_t>       cand(seq.begin() + 2046, seq.begin() + 2052);
    const std::vector<int64_t> counts{6, 0};
    require(kv.can_fit(counts) && gdn->can_reserve_speculative(counts),
      "speculative step over 2048 must fit");
    kv.reserve(counts);
    gdn->reserve_speculative(counts, spec);
    const auto spec_b = gdn->spec_blocks()[0];
    require(spec_b.size() == 6, "expected 6 speculative blocks");
    const auto blk_2048 = spec_b[1]; // 2046 + 1 + 1 = 2048
    const auto blk_2050 = spec_b[3]; // 2046 + 3 + 1 = 2050

    auto                 h = state.at(gdn->read_blocks()[0]);
    std::vector<int64_t> cur(p2046);
    for (int64_t j = 0; j < 6; ++j) {
      cur.push_back(cand[static_cast<size_t>(j)]);
      h = h * 1000003 + uint64_t(cand[static_cast<size_t>(j)]) + 1;
      state.at(spec_b[static_cast<size_t>(j)]) = h;
      for (int64_t tap = 0; tap < kernel; ++tap)
        conv.at(spec_b[static_cast<size_t>(j)] * kernel + tap) =
          cur[cur.size() - kernel + tap];
    }

    const auto accepted = std::span<const int64_t>(cand).first(4);
    kv.commit({accepted, {}});
    const auto last_pub = kv.last_published_block(0);
    require(last_pub.has_value() && last_pub->first == 2048,
      "kv.commit crossing 2048 must record last_published_block at 2048");
    const auto hash_2048 = last_pub->second;

    gdn->commit_speculative({accepted, {}});
    require(gdn->read_blocks()[0] == blk_2050,
      "winner blocks[3] must remain pinned in read_[0] at 2050");
    require(gdn->contains(hash_2048),
      "speculative step 2046->2050 must publish exact GDN state at 2048");

    // Admit slot 1 on 2100-token prompt sharing [0..2048): must attach blk_2048
    // with exact state@2048 and conv@2048!
    require(admit_joint(kv, *gdn, 1, seq, true) == 2048,
      "slot 1 must hit speculative-published 2048 checkpoint");
    require(gdn->read_blocks()[1] == blk_2048,
      "slot 1 must attach exact blocks[1] published at 2048");
    const std::vector<int64_t> prefix_2048(seq.begin(), seq.begin() + 2048);
    require(state.at(blk_2048) == seq_hash(prefix_2048),
      "published blocks[1] state mismatch at 2048");
    for (int64_t tap = 0; tap < kernel; ++tap)
      require(conv.at(blk_2048 * kernel + tap)
          == prefix_2048[prefix_2048.size() - kernel + tap],
        "published blocks[1] conv mismatch at 2048");

    const std::vector<int64_t> prefix_2050(seq.begin(), seq.begin() + 2050);
    require(state.at(blk_2050) == seq_hash(prefix_2050),
      "winner blocks[3] state mismatch at 2050");

    reset_joint(kv, *gdn, 0);
    reset_joint(kv, *gdn, 1);
    require(reset_cache_joint(kv, *gdn),
      "speculative cross-boundary publish leaked blocks");
  }

  // 3. Exact-landing speculative step (2044 -> 2048, j == n - 1 == 3) publishes
  // winner.
  {
    cache::PagedSlotMap  kv(kv_cfg);
    auto gdn = cache::make_gdn_snapshot_manager(kv, gdn_blocks,
      cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::Interval, interval);
    std::vector<int64_t> seq(2100);
    for (size_t i = 0; i < seq.size(); ++i)
      seq[i] = int64_t(5000 + i);
    std::vector<int64_t> p2044(seq.begin(), seq.begin() + 2044);
    require(admit_joint(kv, *gdn, 0, p2044, true) == 0, "cold 2044 miss");
    kv.reserve({2044, 0});
    gdn->reserve();
    kv.commit({p2044, {}});
    gdn->commit({p2044, {}});

    kv.reserve({6, 0});
    gdn->reserve_speculative({6, 0}, spec);
    const auto winner = gdn->spec_blocks()[0][3];
    const auto acc    = std::span<const int64_t>(seq).subspan(2044, 4);
    kv.commit({acc, {}});
    gdn->commit_speculative({acc, {}});
    const auto hash_2048 = *kv.prefix_hash(0);
    require(gdn->read_blocks()[0] == winner && gdn->contains(hash_2048),
      "exact-landing speculative step 2044->2048 must publish winner");
    require(admit_joint(kv, *gdn, 1, seq, true) == 2048
        && gdn->read_blocks()[1] == winner,
      "slot 1 must share exact-landing winner snapshot at 2048");
    reset_joint(kv, *gdn, 0);
    reset_joint(kv, *gdn, 1);
    require(reset_cache_joint(kv, *gdn), "exact-landing reset leaked blocks");
  }
}

// A prefix reset is refused, not fatal, while a cold-admitted request holds no
// KV tokens yet: the KV pool looks idle but the snapshot pool is still in use.
static void gdn_prefix_reset_is_refused_while_admitted() {
  cache::SlotMapConfig cfg;
  cfg.slots          = 2;
  cfg.capacity       = 512;
  cfg.block_size     = 128;
  cfg.paged          = true;
  cfg.num_pages      = 8;
  cfg.prefix_caching = true;
  cache::PagedSlotMap kv(cfg);
  auto                gdn =
    cache::make_gdn_snapshot_manager(kv, 8, cache::EvictionPolicy::LRU);

  require(gdn->can_reset_prefix_cache(), "an idle pool must allow a reset");
  // Cold admission: no prefix hit, so the KV pool reports zero usage.
  gdn->admit(0, /*prompt_tokens=*/300, /*hit=*/0, /*reusable=*/true);
  require(kv.info().usage == 0, "a cold admission holds no KV tokens");
  require(!gdn->can_reset_prefix_cache(),
    "an admitted request must refuse the reset instead of throwing");
  rejects([&] { gdn->reset_prefix_cache(); },
    "resetting while admitted must be a logic error, never silent");

  reset_joint(kv, *gdn, 0);
  require(reset_cache_joint(kv, *gdn), "reset after release must succeed");
}

// PromptEnd policy with speculative decoding: prefill saves ONLY at
// last_prefix_position(), and speculative steps crossing subsequent KV
// boundaries during decode must not publish additional GDN snapshots.
static void gdn_prompt_end_speculative() {
  constexpr int64_t slots = 2, spec = 6;
  const int64_t     gdn_blocks =
    cache::AlignedGDNSnapshotManager::min_speculative_blocks(
      slots, slots, spec - 1)
    + 4;

  cache::SlotMapConfig kv_cfg;
  kv_cfg.slots          = slots;
  kv_cfg.capacity       = 4096;
  kv_cfg.block_size     = 128;
  kv_cfg.paged          = true;
  kv_cfg.num_pages      = 64;
  kv_cfg.padding_tokens = 2048;
  kv_cfg.prefix_caching = true;

  cache::PagedSlotMap kv(kv_cfg);
  auto                gdn = cache::make_gdn_snapshot_manager(kv, gdn_blocks,
                   cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::PromptEnd);

  // Prompt length 2044 -> last_prefix_position() == 1920.
  std::vector<int64_t> seq(2100);
  for (size_t i = 0; i < seq.size(); ++i)
    seq[i] = int64_t(8000 + i);
  std::vector<int64_t> prompt(seq.begin(), seq.begin() + 2044);

  require(admit_joint(kv, *gdn, 0, prompt, true) == 0, "cold prompt_end miss");
  require(gdn->next_checkpoint(0) == 1920,
    "PromptEnd must target last_prefix_position=1920");

  // Chunked prefill: 0 -> 1024 (not saved) -> 1920 (saved!) -> 2044 (partial).
  for (auto [off, len, expect_saved] : std::array<std::tuple<int64_t, int64_t, bool>, 2>{
         {{0, 1024, false}, {1024, 896, true}}}) {
    kv.reserve({len, 0});
    gdn->reserve();
    const auto span = std::span<const int64_t>(prompt).subspan(off, len);
    kv.commit({span, {}});
    gdn->commit({span, {}});
    require(gdn->contains(*kv.prefix_hash(0)) == expect_saved,
      "PromptEnd chunked prefill persistence mismatch");
  }
  const auto hash_1920 = *kv.prefix_hash(0);
  require(!gdn->next_checkpoint(0), "PromptEnd must stop after 1920");

  // Finish prompt tail 1920 -> 2044.
  kv.reserve({124, 0});
  gdn->reserve();
  const auto tail = std::span<const int64_t>(prompt).subspan(1920, 124);
  kv.commit({tail, {}});
  gdn->commit({tail, {}});

  // Speculative decode step crossing 2048 (2044 -> 2050, accepting n=6):
  // KV publishes block 2048, but PromptEnd must NOT publish a GDN snapshot.
  kv.reserve({6, 0});
  gdn->reserve_speculative({6, 0}, spec);
  const auto acc = std::span<const int64_t>(seq).subspan(2044, 6);
  kv.commit({acc, {}});
  gdn->commit_speculative({acc, {}});
  const auto pub = kv.last_published_block(0);
  require(pub && pub->first == 2048 && !gdn->contains(pub->second),
    "PromptEnd must not publish speculative decode boundary 2048");
  require(gdn->contains(hash_1920), "prompt_end snapshot 1920 must remain");

  // Slot 1 re-admitting the extended sequence must reuse 1920 (not 2048).
  require(admit_joint(kv, *gdn, 1, seq, true) == 1920,
    "PromptEnd speculative follow-up must reuse 1920");
  reset_joint(kv, *gdn, 0);
  reset_joint(kv, *gdn, 1);
  require(reset_cache_joint(kv, *gdn), "PromptEnd speculative reset leaked");
}

int main() {
  try {
    gdn_unified_block_mode();
    gdn_speculative_min_blocks_exact_bound();
    gdn_fixed_interval_checkpointing();
    gdn_prefix_reset_is_refused_while_admitted();
    gdn_prompt_end_speculative();
    std::cout << "PASS GDN speculative: unified block-pool reserve/commit/COW, "
                 "min_speculative_blocks exact bound, fixed-interval 2048 "
                 "prefill & cross-boundary speculative publish, prompt_end "
                 "speculative isolation, prefix reset refused while admitted\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
