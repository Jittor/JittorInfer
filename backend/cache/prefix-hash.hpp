#pragma once

#include "page-manager/base.hpp"

namespace cache {

// A non-token input affecting a contiguous span of decoder positions. The
// digest covers the entire input and its layout, not just the intersecting
// slice. Ranges are sorted, nonoverlapping and contained in the request's
// prompt.
struct MultimodalContentHash {
  int64_t   offset = 0;
  int64_t   length = 0;
  BlockHash content{};

  bool operator==(const MultimodalContentHash &) const = default;
};

// The same routine serves lookup and incremental publication. Preserve the
// existing text hash when no ranges intersect; later blocks inherit previous
// image identities through their parent hash.
inline BlockHash hash_prefix_block(const BlockHash &parent,
  std::span<const int64_t> tokens, int64_t block_size, int64_t start,
  std::span<const MultimodalContentHash> ranges) {
  const auto           base = hash_block(parent, tokens, block_size);
  const auto           end  = start + static_cast<int64_t>(tokens.size());
  std::vector<uint8_t> extra;
  auto                 word = [&](uint64_t value) {
    for (int i = 0; i < 8; ++i)
      extra.push_back(static_cast<uint8_t>(value >> (8 * i)));
  };
  for (const auto &range : ranges) {
    if (range.offset >= end)
      break;
    if (range.offset + range.length <= start)
      continue;
    for (auto value : range.content)
      word(value);
    // Negative offsets distinguish continuation blocks of the same image.
    word(static_cast<uint64_t>(range.offset - start));
  }
  if (extra.empty())
    return base;
  constexpr std::string_view domain = "finer-kv-prefix-ranges-sha256-v1";
  extra.insert(extra.begin(), domain.begin(), domain.end());
  for (auto value : base)
    word(value);
  const auto digest = finer::utils::sha256(extra);
  BlockHash  result{};
  for (size_t i = 0; i < digest.size(); ++i)
    result[i / 8] |= uint64_t(digest[i]) << ((i % 8) * 8);
  return result;
}

} // namespace cache
