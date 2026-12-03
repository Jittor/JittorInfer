#include "../cache/gdn-snapshot-manager/gdn-snapshot-manager.hpp"

#include <iostream>
#include <set>

static void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

template <class Fn>
static void rejects(Fn fn, const char *why) {
  bool caught = false;
  try {
    fn();
  } catch (const std::logic_error &) {
    caught = true;
  }
  require(caught, why);
}

static cache::SlotMapConfig config(int64_t slots = 3) {
  cache::SlotMapConfig cfg;
  cfg.slots      = slots;
  cfg.capacity   = 1024;
  cfg.block_size = 2;
  cfg.num_pages  = 2048;
  cfg.paged = cfg.prefix_caching = true;
  return cfg;
}

// Symmetric admission matching CacheRunner::admit_with_prefix: SlotMap owns
// KV attach/reset, GDNSnapshotManager participates via contains/admit/reset.
static int64_t admit_joint(cache::SlotMap &kv,
  cache::GDNSnapshotManager &snapshots, int64_t slot,
  std::span<const int64_t> prompt, bool reusable,
  std::span<const cache::MultimodalContentHash> ranges = {}) {
  int64_t hit = 0;
  if (reusable)
    hit = kv.attach_prefix(
      slot, prompt,
      [&](const cache::BlockHash &h) { return snapshots.contains(h); }, ranges);
  snapshots.admit(slot, static_cast<int64_t>(prompt.size()), hit, reusable);
  return hit;
}

static void reset_joint(
  cache::SlotMap &kv, cache::GDNSnapshotManager &snapshots, int64_t slot) {
  kv.reset_slot(slot);
  snapshots.reset_slot(slot);
}

static bool reset_cache_joint(
  cache::SlotMap &kv, cache::GDNSnapshotManager &snapshots) {
  if (kv.info().usage > 0 || !snapshots.can_reset_prefix_cache())
    return false;
  snapshots.reset_prefix_cache();
  return kv.reset_prefix_cache();
}

// Simulates the production reservation/commit order without device tensors.
static void advance(cache::SlotMap &kv, cache::GDNSnapshotManager &snapshots,
  const std::vector<std::vector<int64_t>> &rows) {
  cache::SlotTokens    tokens;
  std::vector<int64_t> counts;
  for (const auto &row : rows) {
    tokens.push_back(row);
    counts.push_back(row.size());
  }
  require(kv.can_fit(counts), "host test exceeded KV pool");
  kv.reserve(counts);
  snapshots.reserve();
  kv.commit(tokens);
  snapshots.commit(tokens);
}

static void ownership(cache::EvictionPolicy policy) {
  auto cfg            = config();
  cfg.eviction_policy = policy;
  cache::PagedSlotMap kv(cfg);
  auto                manager = cache::make_gdn_snapshot_manager(kv, 6, policy);
  auto               &states  = *manager;
  const std::vector<int64_t> prompt{1, 2, 3, 4, 5};
  require(states.storage_rows() == 7, "dummy row missing");
  require(
    admit_joint(kv, states, 0, prompt, true) == 0, "cold admission must miss");
  rejects([&] { admit_joint(kv, states, 0, prompt, true); },
    "double admission allowed");
  require(!reset_cache_joint(kv, states),
    "admitted zero-token request must block reset");
  const auto first = states.read_blocks()[0];
  advance(kv, states, {{1, 2}, {}, {}});
  const auto h1 = *kv.prefix_hash(0);
  require(states.read_blocks()[0] == first && states.contains(h1),
    "publishing a state must not copy or move it");
  require(admit_joint(kv, states, 1, prompt, true) == 2
      && admit_joint(kv, states, 2, prompt, true) == 2,
    "requests must share the deepest joint checkpoint");
  require(states.read_blocks() == std::vector<int64_t>(3, first),
    "restoring a snapshot should not copy it");
  states.reserve();
  const auto dst = states.write_blocks();
  require(std::set<int64_t>(dst.begin(), dst.end()).size() == 3,
    "shared continuations need distinct destinations");
  for (auto id : dst)
    require(id != first, "published source cannot be overwritten");
  rejects([&] { states.reset_slot(0); }, "release during reserve allowed");
  const std::vector<int64_t> next{3, 4};
  rejects([&] { states.commit({next, {}, {}}); },
    "publication before matching KV commit allowed");
  require(states.contains(h1), "failed commit destroyed snapshot");
  states.cancel();
  require(states.read_blocks() == std::vector<int64_t>(3, first),
    "cancel changed committed source mappings");
  advance(kv, states, {{3, 4}, {5, 6}, {7, 8}});
  const auto h2 = *kv.prefix_hash(0);
  require(
    states.contains(h1) && states.contains(h2), "both boundaries must survive");
  reset_joint(kv, states, 2);
  const std::vector<int64_t> short_prompt{1, 2, 99};
  require(
    admit_joint(kv, states, 2, short_prompt, true) == 2, "old checkpoint lost");
  // All slots publish on every step with the minimum 2B state pool.
  for (int64_t step = 0; step < 200; ++step)
    advance(kv, states, {{10 + step, 0}, {10 + step, 1}, {10 + step, 2}});
  require(!states.contains(h1), "unreferenced snapshots were not evicted");
  const auto last = *kv.prefix_hash(0);
  for (int64_t sid = 0; sid < kv.slots(); ++sid)
    reset_joint(kv, states, sid);
  require(reset_cache_joint(kv, states) && !states.contains(last),
    "idle reset must drop state and KV checkpoints");
  require(admit_joint(kv, states, 1, prompt, true) == 0,
    "reset left a reusable prefix");
}

// Custom placement strategy implementing GDNCheckpointPolicy directly without
// subclassing AlignedGDNSnapshotManager. Retains only the prompt's last
// reusable boundary and does not force prefill alignment.
class TailOnlyPolicy final : public cache::GDNCheckpointPolicy {
public:
  mutable int decisions = 0;

  std::optional<int64_t> next_checkpoint(
    const cache::GDNSnapshotContext &) const override {
    return {};
  }
  bool should_save(const cache::GDNSnapshotContext &ctx) const override {
    ++decisions;
    return ctx.position == ctx.last_prefix_position();
  }
};

static void policies_and_guards() {
  cache::PagedSlotMap kv(config());
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 5, cache::EvictionPolicy::LRU);
    },
    "undersized transition reserve accepted");
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 6, cache::EvictionPolicy::LRU,
        static_cast<cache::GDNSnapshotPolicy>(99));
    },
    "unknown policy accepted");
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 6, cache::EvictionPolicy::LRU,
        std::unique_ptr<cache::GDNCheckpointPolicy>{});
    },
    "null custom checkpoint policy accepted");
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 6, cache::EvictionPolicy::LRU,
        cache::GDNSnapshotPolicy::Aligned, /*checkpoint_interval=*/4);
    },
    "aligned policy accepted nonzero checkpoint_interval");
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 6, cache::EvictionPolicy::LRU,
        cache::GDNSnapshotPolicy::PromptEnd, /*checkpoint_interval=*/4);
    },
    "prompt_end policy accepted nonzero checkpoint_interval");
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 6, cache::EvictionPolicy::LRU,
        cache::GDNSnapshotPolicy::Interval, /*checkpoint_interval=*/0);
    },
    "interval policy accepted zero checkpoint_interval");
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(kv, 6, cache::EvictionPolicy::LRU,
        cache::GDNSnapshotPolicy::Interval, /*checkpoint_interval=*/3);
    },
    "interval policy accepted unaligned checkpoint_interval");
  auto dense_cfg  = config();
  dense_cfg.paged = false;
  cache::DenseSlotMap dense(
    dense_cfg.slots, dense_cfg.capacity, dense_cfg.block_size);
  rejects(
    [&] {
      cache::make_gdn_snapshot_manager(dense, 6, cache::EvictionPolicy::LRU);
    },
    "dense storage accepted");
  auto aligned =
    cache::make_gdn_snapshot_manager(kv, 12, cache::EvictionPolicy::LRU);
  const std::vector<int64_t> prompt{1, 2, 3, 4, 5, 6, 7, 8};
  admit_joint(kv, *aligned, 0, prompt, true);
  const auto before = aligned->read_blocks();
  require(aligned->next_checkpoint(0) == 6 && aligned->next_checkpoint(0) == 6
      && aligned->read_blocks() == before && kv.positions()[0] == 0,
    "checkpoint query must retain a suffix and stay pure");
  advance(kv, *aligned, {{1, 2}, {}, {}});
  require(
    aligned->contains(*kv.prefix_hash(0)), "aligned policy skipped boundary");
  require(aligned->next_checkpoint(0) == 6,
    "short progress changed the desired tail checkpoint");
  advance(kv, *aligned, {{3, 4, 5, 6}, {}, {}});
  require(!aligned->next_checkpoint(0), "reached checkpoint returned again");
  reset_joint(kv, *aligned, 0);
  const std::vector<int64_t> short_prompt{9};
  admit_joint(kv, *aligned, 0, short_prompt, true);
  require(
    !aligned->next_checkpoint(0), "short prompt has no reusable boundary");
  reset_joint(kv, *aligned, 0);
  require(admit_joint(kv, *aligned, 1, prompt, false) == 0,
    "multimodal request reused text state");
  require(
    !aligned->next_checkpoint(1), "ineligible request was split for reuse");
  advance(kv, *aligned, {{}, {9, 10}, {}});
  require(!kv.prefix_hash(1), "ineligible request published a KV prefix");
  const auto private_block = aligned->read_blocks()[1];
  aligned->reserve();
  require(aligned->write_blocks()[1] == private_block,
    "ineligible request published a state snapshot");
  aligned->cancel();
  reset_joint(kv, *aligned, 1);
  require(
    reset_cache_joint(kv, *aligned), "reset after multimodal release failed");

  // Custom strategy injected directly into AlignedGDNSnapshotManager. It sees
  // only complete endpoints, and a missing intermediate state does not prevent
  // a deeper hit.
  cache::PagedSlotMap kv2(config());
  auto                tail_policy = std::make_unique<TailOnlyPolicy>();
  auto               *tail_probe  = tail_policy.get();
  auto                tail        = cache::make_gdn_snapshot_manager(
    kv2, 12, cache::EvictionPolicy::FIFO, std::move(tail_policy));
  admit_joint(kv2, *tail, 0, prompt, true);
  require(!tail->next_checkpoint(0), "passive policy requested a split");
  advance(kv2, *tail, {{1, 2}, {}, {}});
  const auto early = *kv2.prefix_hash(0);
  require(!tail->contains(early) && tail_probe->decisions == 1,
    "custom save policy ignored");
  advance(kv2, *tail, {{3, 4, 5}, {}, {}});
  require(tail_probe->decisions == 1, "policy was offered a partial KV boundary");
  advance(kv2, *tail, {{6}, {}, {}});
  require(
    tail->contains(*kv2.prefix_hash(0)), "custom policy did not publish tail");
  advance(kv2, *tail, {{}, {9}, {}});
  require(tail_probe->decisions == 2,
    "idle or unadmitted slot published a snapshot");
  reset_joint(kv2, *tail, 0);
  require(admit_joint(kv2, *tail, 2, prompt, true) == 6,
    "sparse checkpoint was not restored");

  class InvalidPolicy final : public cache::GDNCheckpointPolicy {
  public:
    std::optional<int64_t> next_checkpoint(
      const cache::GDNSnapshotContext &) const override {
      return position;
    }
    bool should_save(const cache::GDNSnapshotContext &) const override {
      return false;
    }
    int64_t position = 0;
  };
  cache::PagedSlotMap kv3(config());
  auto                invalid_policy = std::make_unique<InvalidPolicy>();
  auto               *invalid_probe  = invalid_policy.get();
  auto                invalid        = cache::make_gdn_snapshot_manager(
    kv3, 6, cache::EvictionPolicy::LRU, std::move(invalid_policy));
  admit_joint(kv3, *invalid, 0, prompt, true);
  for (int64_t position : {0, 3, 8}) {
    invalid_probe->position = position;
    rejects([&] { invalid->next_checkpoint(0); },
      "stale, unaligned, or out-of-prompt checkpoint accepted");
  }

  class EveryBlockPolicy final : public cache::GDNCheckpointPolicy {
  public:
    std::optional<int64_t> next_checkpoint(
      const cache::GDNSnapshotContext &ctx) const override {
      return (ctx.position / ctx.block_size + 1) * ctx.block_size;
    }
    bool should_save(const cache::GDNSnapshotContext &) const override {
      return true;
    }
  };
  cache::PagedSlotMap kv4(config());
  auto                every_block = cache::make_gdn_snapshot_manager(
    kv4, 6, cache::EvictionPolicy::LRU, std::make_unique<EveryBlockPolicy>());
  admit_joint(kv4, *every_block, 0, prompt, true);
  require(every_block->next_checkpoint(0) == 2,
    "strategy cannot choose an earlier checkpoint");
  advance(kv4, *every_block, {{1, 2}, {}, {}});
  require(every_block->next_checkpoint(0) == 4,
    "strategy did not advance its checkpoint with committed position");
}

static void prompt_end_policy() {
  auto cfg      = config(2);
  cfg.capacity  = 64;
  cfg.num_pages = 32;
  cache::PagedSlotMap kv(cfg);
  auto                states = cache::make_gdn_snapshot_manager(
    kv, 12, cache::EvictionPolicy::LRU, cache::GDNSnapshotPolicy::PromptEnd);

  // 1. Multi-chunk prefill of a 19-token prompt (block_size=2):
  //    last_prefix_position() == 18. Intermediate chunk boundaries (4, 8, 12,
  //    16) must NOT be saved; only position 18 is persisted (exactly 1 block).
  std::vector<int64_t> prompt(19);
  for (size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = int64_t(100 + i);
  require(admit_joint(kv, *states, 0, prompt, true) == 0, "cold prompt miss");
  require(states->next_checkpoint(0) == 18,
    "PromptEnd must request last_prefix_position()");

  std::vector<cache::BlockHash> intermediate;
  for (int64_t off = 0; off < 16; off += 4) {
    std::vector<int64_t> chunk(
      prompt.begin() + off, prompt.begin() + off + 4);
    advance(kv, *states, {chunk, {}});
    const auto h = *kv.prefix_hash(0);
    intermediate.push_back(h);
    require(!states->contains(h),
      "PromptEnd must not publish intermediate prefill chunk boundaries");
    require(states->next_checkpoint(0) == 18,
      "PromptEnd target must remain last_prefix_position() until reached");
  }
  // Land on 18 (last_prefix_position), then finish last prompt token (19).
  advance(kv, *states, {{prompt[16], prompt[17]}, {}});
  const auto prompt_end_hash = *kv.prefix_hash(0);
  require(states->contains(prompt_end_hash),
    "PromptEnd must publish snapshot at last_prefix_position()");
  require(!states->next_checkpoint(0),
    "PromptEnd must stop requesting checkpoints once last_prefix_position() "
    "is reached");
  advance(kv, *states, {{prompt[18]}, {}});

  // 2. Decode past prompt_tokens crossing KV block boundaries (20, 22, 24):
  //    PromptEnd must NOT publish decode-time checkpoints.
  for (int64_t step = 0; step < 5; ++step) {
    advance(kv, *states, {{900 + step}, {}});
    if (const auto h = kv.prefix_hash(0))
      require(!states->contains(*h),
        "PromptEnd must not publish decode boundaries past the prompt");
  }
  reset_joint(kv, *states, 0);

  // 3. Multi-turn follow-up extending Turn 1: hits the saved checkpoint at 18
  //    and requests Turn 2's own last_prefix_position().
  std::vector<int64_t> turn2 = prompt;
  for (int64_t extra = 0; extra < 6; ++extra)
    turn2.push_back(900 + extra); // total 25 tokens -> last_prefix_position=24
  require(admit_joint(kv, *states, 1, turn2, true) == 18,
    "Turn 2 must reuse Turn 1's prompt_end snapshot");
  require(states->next_checkpoint(1) == 24,
    "Turn 2 must target its own last_prefix_position()");
  // Advance to 20, 22 (not saved), then 24 (saved).
  advance(kv, *states, {{}, {turn2[18], turn2[19]}});
  require(!states->contains(*kv.prefix_hash(1)),
    "Turn 2 intermediate boundary 20 must not be saved");
  advance(kv, *states, {{}, {turn2[20], turn2[21]}});
  require(!states->contains(*kv.prefix_hash(1)),
    "Turn 2 intermediate boundary 22 must not be saved");
  advance(kv, *states, {{}, {turn2[22], turn2[23]}});
  const auto turn2_hash = *kv.prefix_hash(1);
  require(states->contains(turn2_hash),
    "Turn 2 must publish snapshot at its last_prefix_position()=24");
  reset_joint(kv, *states, 1);

  // 4. Exact-hit re-admission of prompt (hit == last_prefix_position == 18):
  //    no further checkpoint requested.
  require(admit_joint(kv, *states, 0, prompt, true) == 18,
    "exact prompt re-admission must hit 18");
  require(!states->next_checkpoint(0),
    "already at last_prefix_position(): no checkpoint needed");
  reset_joint(kv, *states, 0);

  // 5. Short prompt (<= block_size): last_prefix_position() == 0 -> no split,
  //    no snapshot published.
  const std::vector<int64_t> short_prompt{7, 8};
  require(admit_joint(kv, *states, 0, short_prompt, true) == 0,
    "short prompt hit");
  require(!states->next_checkpoint(0),
    "short prompt (<= block_size) has no reusable prefix boundary");
  advance(kv, *states, {{7, 8}, {}});
  require(!states->contains(*kv.prefix_hash(0)),
    "short prompt must not publish a snapshot at position == prompt_tokens");
  reset_joint(kv, *states, 0);

  // Confirm all intermediate hashes stayed absent throughout.
  for (const auto &h : intermediate)
    require(!states->contains(h), "intermediate hash unexpectedly persisted");
  require(reset_cache_joint(kv, *states), "PromptEnd cache reset leaked");
}

static void joint_lookup() {
  auto cfg      = config(2);
  cfg.capacity  = 16;
  cfg.num_pages = 8;
  cache::PagedSlotMap kv(cfg);
  auto                states =
    cache::make_gdn_snapshot_manager(kv, 8, cache::EvictionPolicy::LRU);
  const std::vector<int64_t> prompt{1, 2, 3, 4, 5, 6, 7};
  admit_joint(kv, *states, 0, prompt, true);
  advance(kv, *states, {{1, 2}, {}});
  const auto early = *kv.prefix_hash(0);
  advance(kv, *states, {{3, 4, 5, 6}, {}});
  const auto late = *kv.prefix_hash(0);
  reset_joint(kv, *states, 0);
  require(
    kv.attach_prefix(1, prompt, [&](const auto &h) { return h == early; }) == 2,
    "KV match did not fall back to available state checkpoint");
  require(kv.info().usage == 1.0 / 8, "discarded suffix references leaked");
  kv.reset_slot(1);
  require(
    kv.attach_prefix(1, prompt, [&](const auto &h) { return h == late; }) == 6,
    "missing intermediate checkpoint stopped deeper lookup");
  kv.reset_slot(1);
  require(kv.attach_prefix(1, prompt, [](const auto &) { return false; }) == 0,
    "KV-only match accepted");
  kv.reset_slot(1);
  // A retained state cannot replace an evicted early KV page.
  std::vector<int64_t> different(16, 99);
  kv.attach_prefix(0, different);
  kv.commit({different, {}});
  kv.reset_slot(0);
  require(
    states->contains(late) && admit_joint(kv, *states, 1, prompt, true) == 0,
    "state-only match accepted despite missing full-attention KV");
}

static void multimodal_prefixes() {
  const std::vector<int64_t> prompt{1, 2, 9, 9, 9, 9, 3, 4, 5};
  const std::vector<cache::MultimodalContentHash> identity{{2, 4, {1}}};
  const std::vector<cache::MultimodalContentHash> other{{2, 4, {2}}};
  cache::PagedSlotMap                             kv(config(2));
  auto                                            manager =
    cache::make_gdn_snapshot_manager(kv, 8, cache::EvictionPolicy::LRU);
  require(admit_joint(kv, *manager, 0, prompt, true, identity) == 0,
    "cold image hit");
  // Publish inside the image and continue with a partial block. Lookup must
  // reconstruct exactly the same range-aware chain as incremental commit.
  advance(kv, *manager, {{1, 2}, {}});
  advance(kv, *manager, {{9, 9}, {}});
  const auto checkpoint = manager->read_blocks()[0];
  advance(kv, *manager, {{9}, {}});
  reset_joint(kv, *manager, 0);
  require(admit_joint(kv, *manager, 1, prompt, true, identity) == 4
      && manager->read_blocks()[1] == checkpoint,
    "same image did not restore its GDN and KV checkpoint");
  require(admit_joint(kv, *manager, 0, prompt, true, other) == 2,
    "different image reused a token-identical checkpoint");
  reset_joint(kv, *manager, 0);
  require(admit_joint(kv, *manager, 0, prompt, true) == 2,
    "text-only request must reuse only the leading text checkpoint");
  reset_joint(kv, *manager, 0);
  advance(kv, *manager, {{}, {9, 9}});
  reset_joint(kv, *manager, 1);
  require(admit_joint(kv, *manager, 0, prompt, true, identity) == 6,
    "restored visual prefix lost its image ranges on continuation");
  reset_joint(kv, *manager, 0);
  // Full-attention-only clients use the same ranges without a GDN filter.
  require(kv.attach_prefix(1, prompt, {}, identity) == 6,
    "KV-only client could not restore visual pages");
  kv.reset_slot(1);
  require(reset_cache_joint(kv, *manager), "visual cache reset failed");
  require(admit_joint(kv, *manager, 0, prompt, true, identity) == 0,
    "visual prefix survived a cache reset");
}

int main() {
  try {
    for (auto policy : {cache::EvictionPolicy::LRU, cache::EvictionPolicy::LFU,
           cache::EvictionPolicy::FIFO})
      ownership(policy);
    policies_and_guards();
    prompt_end_policy();
    joint_lookup();
    multimodal_prefixes();
    std::cout << "PASS GDN snapshot lifecycle, policies, immutable forks, "
                 "eviction and joint lookup\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
