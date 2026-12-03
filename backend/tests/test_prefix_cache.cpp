// Host-only checks of prefix identity and page accounting on the runner-wide
// PagedSlotMap: block hashing, publication, sharing and reset for plain text,
// plus multimodal content identity layered on the same hashes.
#include "../cache/slot-map.hpp"
#include "../engine/config.hpp"
#include "../models/common/qwen-vision/request.hpp"
#include <iostream>
#include <stdexcept>

static void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

static cache::SlotMapConfig config(int64_t pages, bool prefix = true) {
  cache::SlotMapConfig cfg;
  cfg.slots          = 2;
  cfg.capacity       = 8;
  cfg.block_size     = 2;
  cfg.paged          = true;
  cfg.num_pages      = pages;
  cfg.prefix_caching = prefix;
  return cfg;
}

// ── Multimodal content identity on top of the same block hashing ──
namespace multimodal {
using ::require;

static finer::mm::MmFeatureSpec image(
  int64_t offset, int64_t length, uint8_t value = 0) {
  finer::mm::MmFeatureSpec f;
  f.identifier     = "untrusted-id";
  f.mm_offset      = offset;
  f.mm_length      = length;
  f.image_grid_thw = {1, 1, length};
  f.pixel_shape    = {length, 1};
  f.pixel_dtype    = forch::DType::FP32;
  f.pixel_bytes.assign(length * sizeof(float), value);
  return f;
}

static std::vector<cache::MultimodalContentHash> ranges(
  const std::vector<finer::mm::MmFeatureSpec> &images, int64_t length = 25) {
  const struct {
    struct {
      int64_t patch_size = 1, spatial_merge_size = 1, in_channels = 1,
              temporal_patch_size = 1;
    } vision_config;
    int64_t image_token_id = 9;
  } config;
  std::vector<cache::MultimodalContentHash> result;
  finer::models::qwen_vision::prepare_request(config, 16,
    std::vector<int64_t>(length, config.image_token_id), images, &result);
  return result;
}

static cache::SlotMapConfig config() {
  cache::SlotMapConfig cfg;
  cfg.slots      = 2;
  cfg.capacity   = 32;
  cfg.block_size = 4;
  cfg.num_pages  = 64;
  cfg.paged = cfg.prefix_caching = true;
  return cfg;
}

static void image_identity() {
  auto       f        = image(6, 10);
  const auto original = ranges({f});
  f.identifier        = "another-id";
  require(
    ranges({f}) == original, "identifier must not partition equal pixels");
  f.is_embed.assign(10, 1);
  require(
    ranges({f}) == original, "implicit and explicit all-true masks differ");
  f.mm_offset = 10;
  require(ranges({f})[0].content == original[0].content,
    "moving an image changed its content digest");
  f.pixel_bytes.back() = 1;
  require(ranges({f})[0].content != original[0].content,
    "whole image content must affect identity");
  f             = image(6, 10);
  f.pixel_dtype = forch::DType::BF16;
  f.pixel_bytes.resize(f.mm_length * 2);
  require(ranges({f})[0].content != original[0].content,
    "dtype and shape must affect identity");
  f                = image(6, 10);
  f.image_grid_thw = {1, 2, 5};
  require(ranges({f})[0].content != original[0].content,
    "MRoPE grid missing from identity");
  auto rejects = [](const std::vector<finer::mm::MmFeatureSpec> &images) {
    try {
      ranges(images);
    } catch (const finer::engine::RequestRejected &) {
      return true;
    }
    return false;
  };
  f.is_embed = {1};
  require(rejects({f}), "malformed embedding mask accepted");
  f.is_embed.assign(10, 1);
  f.is_embed[2] = 0;
  require(rejects({f}), "sparse embedding mask accepted");
  require(rejects({image(6, 10), image(8, 4)}), "overlapping images accepted");
  require(rejects({image(20, 10)}), "out-of-prompt image accepted");
  f          = image(6, 10);
  f.modality = 1;
  require(rejects({f}), "unsupported video accepted");
  f = image(6, 10);
  f.pixel_bytes.clear();
  require(rejects({f}), "missing pixels accepted");
  require(ranges({}).empty() && ranges({image(6, 10)}, 35) == original,
    "text suffix changed visual ranges");
}

static void block_offsets() {
  const auto                 r = ranges({image(6, 10)});
  const std::vector<int64_t> tokens(4, 9);
  const auto                 plain = cache::hash_block({}, tokens, 4);
  require(cache::hash_prefix_block({}, tokens, 4, 0, r) == plain,
    "future image changed a text-only block");
  const auto first  = cache::hash_prefix_block({}, tokens, 4, 4, r);
  const auto middle = cache::hash_prefix_block({}, tokens, 4, 8, r);
  const auto last   = cache::hash_prefix_block({}, tokens, 4, 12, r);
  require(first != plain && middle != plain && last != plain && first != middle
      && middle != last && first != last,
    "relative offsets must distinguish image slices, including negative "
    "offsets");
  require(cache::hash_prefix_block({}, tokens, 4, 16, r) == plain,
    "image ending exactly at block start still added an extra key");
  const auto changed = ranges({image(6, 10, 1)});
  require(cache::hash_prefix_block({}, tokens, 4, 4, changed) != first,
    "changed image did not affect its first intersecting block");
}

static void reuse_and_continuation() {
  cache::PagedSlotMap        kv(config());
  const std::vector<int64_t> prompt(25, 9);
  auto                       input    = ranges({image(6, 10), image(18, 2)});
  const auto                 original = input;
  require(kv.attach_prefix(0, prompt, {}, input) == 0, "cold image hit");
  input.clear(); // SlotMap must retain metadata independently of the caller.
  kv.commit({std::span(prompt).first(5), {}});
  kv.commit({std::span(prompt).subspan(5, 6), {}});
  kv.reset_slot(0);
  require(kv.attach_prefix(1, prompt, {}, original) == 8,
    "partial publication did not restore inside a spanning image");
  kv.commit({{}, std::span(prompt).subspan(8, 9)});
  kv.commit({{}, std::span(prompt).subspan(17)});
  kv.reset_slot(1);
  require(kv.attach_prefix(0, prompt, {}, original) == 24,
    "continuation after restore lost image metadata");
  kv.reset_slot(0);
  require(
    kv.attach_prefix(0, prompt, {}, ranges({image(6, 10, 1), image(18, 2)}))
      == 4,
    "changing first image must preserve only the leading complete text block");
  kv.reset_slot(0);
  require(
    kv.attach_prefix(0, prompt, {}, ranges({image(6, 10), image(18, 2, 1)}))
      == 16,
    "changing later image invalidated earlier image or reused changed content");
  kv.reset_slot(0);
  require(
    kv.attach_prefix(0, prompt) == 4, "text-only placeholders reused image KV");
  kv.reset_slot(0);
  require(
    kv.attach_prefix(0, prompt, {}, ranges({image(7, 10), image(18, 2)})) == 4,
    "moving image within a block did not invalidate its KV");
  kv.reset_slot(0);
  // A text-only cached request can seed the leading text of an image request.
  require(kv.reset_prefix_cache(), "cache reset failed");
  kv.attach_prefix(0, prompt);
  kv.commit({prompt, {}});
  kv.reset_slot(0);
  require(kv.attach_prefix(0, prompt, {}, original) == 4,
    "visual request did not reuse text-only prefix safely");
  kv.reset_slot(0);
  require(kv.reset_prefix_cache(), "range metadata leaked active pages");
}

static void multiple_images_in_block() {
  cache::PagedSlotMap        kv(config());
  const std::vector<int64_t> prompt(25, 9);
  const auto                 a = image(5, 1), b = image(7, 2);
  const auto                 original = ranges({a, b});
  require(
    original == ranges({b, a}), "input order changed logical image order");
  kv.attach_prefix(0, prompt, {}, original);
  kv.commit({prompt, {}});
  kv.reset_slot(0);
  require(kv.attach_prefix(0, prompt, {}, original) == 24, "multi-image miss");
  kv.reset_slot(0);
  auto changed           = b;
  changed.pixel_bytes[0] = 1;
  require(kv.attach_prefix(0, prompt, {}, ranges({a, changed})) == 4,
    "second image in a block was omitted from the cache key");
  kv.reset_slot(0);
  require(kv.attach_prefix(0, prompt, {}, ranges({a})) == 4,
    "removing an image in a block did not invalidate its key");
  kv.reset_slot(0);
  changed                = a;
  changed.pixel_bytes[0] = 1;
  require(kv.attach_prefix(0, prompt, {}, ranges({changed, b})) == 4,
    "first image in a block was omitted from the cache key");
  kv.reset_slot(0);
}

} // namespace multimodal

int main() {
  try {
    const std::vector<int64_t> pair{1, 2};
    const auto                 hash = cache::hash_block({}, pair, 2);
    require(hash
        == cache::BlockHash{0x441e3c5df316b017ULL, 0xff069f84b8fbe101ULL,
          0x381508d1e8fa6169ULL, 0xa38f68ae61be2fccULL},
      "SHA-256 canonical encoding");
    require(hash != cache::hash_block({1, 0, 0, 0}, pair, 2),
      "parent changes identity");

    cache::PagedSlotMap  map(config(8));
    std::vector<int64_t> prompt{1, 2, 3, 4, 5, 6};
    require(map.attach_prefix(0, prompt) == 0, "initial miss");
    // Reserving pages for a graph is not a successful KV write.
    map.reserve({2, 0});
    map.reset_slot(0);
    require(map.attach_prefix(0, prompt) == 0, "unexecuted graph cannot hit");
    map.commit(cache::SlotTokens{std::span(prompt).first(3), {}});
    map.commit(cache::SlotTokens{std::span(prompt).subspan(3), {}});
    map.reset_slot(0);
    require(map.attach_prefix(1, prompt) == 4,
      "aligned prompt keeps last full block for logits");
    require(map.positions()[1] == 4, "cursor starts at prefix boundary");
    map.commit(cache::SlotTokens{{}, std::span(prompt).subspan(4)});
    map.reset_slot(1);
    std::vector<int64_t> extended{1, 2, 3, 4, 5, 6, 7};
    require(map.attach_prefix(0, extended) == 6,
      "one last token remains when unaligned");
    map.reset_slot(0);
    auto changed = prompt;
    changed[2]   = 9;
    require(map.attach_prefix(0, changed) == 2,
      "first mismatching block ends lookup");
    map.reset_slot(0);
    changed[0] = 9;
    require(map.attach_prefix(0, changed) == 0,
      "different parent cannot reuse suffix");
    map.reset_slot(0);
    std::vector<int64_t> one{1};
    require(map.attach_prefix(0, one) == 0, "single token always executes");
    map.commit(cache::SlotTokens{one, {}});
    map.reset_slot(0);
    require(map.attach_prefix(0, prompt) == 4,
      "partial tail does not corrupt existing cache");
    require(map.block_table(3)[0] == map.block_table(3)[0]
        && map.physical_row(0, 3) % 2 == 1,
      "reused pages address the attached prefix");
    map.reset_slot(0);

    cache::DenseSlotMap dense(2, 8, 2);
    require(dense.attach_prefix(0, prompt) == 0,
      "dense storage never skips prefix computation");

    const finer::engine::EngineConfig disabled_config(nlohmann::json{
      {"kv_cache", {{"paged", true}, {"prefix_caching", false}}}});
    require(disabled_config.kv_cache.paged
        && !disabled_config.kv_cache.prefix_caching,
      "prefix toggle is independent of paging");

    auto                manager  = std::make_unique<cache::LRUPageManager>(8);
    auto               *observer = manager.get();
    cache::PagedSlotMap uncached(config(8, false), std::move(manager));
    for (int repeat = 0; repeat < 3; ++repeat) {
      require(uncached.attach_prefix(0, prompt) == 0,
        "disabled mode never reuses prefixes");
      uncached.commit(cache::SlotTokens{prompt, {}});
      require(uncached.positions()[0] == int64_t(prompt.size()),
        "disabled prefix caching still advances paged storage");
      require(observer->free_blocks() == 5, "disabled mode allocates pages");
      for (cache::BlockId id = 1; id <= 8; ++id)
        require(
          !observer->block(id).hash, "disabled mode never publishes hashes");
      uncached.reset_slot(0);
      require(observer->free_blocks() == 8, "disabled mode releases pages");
    }

    auto  shared_manager  = std::make_unique<cache::LRUPageManager>(4);
    auto *shared_observer = shared_manager.get();
    cache::PagedSlotMap shared(config(4), std::move(shared_manager));
    shared.attach_prefix(0, prompt);
    shared.commit(cache::SlotTokens{prompt, {}});
    shared.reset_slot(0);
    require(shared.attach_prefix(0, extended) == 6
        && shared.attach_prefix(1, extended) == 6,
      "live requests acquire identical completed pages");
    require(shared_observer->free_blocks() == 1,
      "shared references count physical pages once");
    require(shared.info().usage == 0.75 && shared.info().num_blocks == 4
        && shared.info().block_size == 2,
      "usage reports referenced pages");
    require(
      !shared.can_fit({1, 1}), "two private tails exceed single free page");
    require(shared.can_fit({1, 0}), "one private tail fits");
    require(!shared.reset_prefix_cache(),
      "prefix reset is refused while requests hold pages");
    shared.reset_slot(1);
    require(shared_observer->free_blocks() == 1,
      "dropping one shared owner frees no pages");
    shared.reset_slot(0);
    require(shared_observer->free_blocks() == 4,
      "last shared owner makes pages evictable");
    require(shared.reset_prefix_cache(), "idle prefix reset succeeds");
    require(shared.attach_prefix(0, extended) == 0,
      "reset prefix cache no longer hits");
    for (cache::BlockId id = 1; id <= 4; ++id)
      require(!shared_observer->block(id).hash, "reset drops every hash");
    shared.reset_slot(0);

    bool rejected = false;
    try {
      cache::PagedSlotMap tiny(config(3));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "pool smaller than one context is rejected");

    multimodal::image_identity();
    multimodal::block_offsets();
    multimodal::reuse_and_continuation();
    multimodal::multiple_images_in_block();
    std::cout << "PASS prefix cache: SHA-256, chunk completion, last token, "
                 "shared pages, usage, reset, multimodal identity\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
