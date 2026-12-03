#include "src/families/qwen/vision/image_cache.hpp"

#include <algorithm>
#include <functional>
#include <stdexcept>

#include "src/platform/crypto/sha256.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::models::qwen::vision {

std::shared_ptr<const core::Image> ImageCache::Get(
    const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
    tokenization::ChatMessage::ImageDetail detail) {
  if (!encoded)
    throw std::invalid_argument("image input has no encoded bytes");
  const std::hash<std::string_view> hash;
  const auto key =
      hash({reinterpret_cast<const char*>(encoded->data()), encoded->size()}) ^
      hash(kImagePreprocessingVersion);
  const auto matches = [&](const Entry& entry) {
    return entry.key == key && entry.detail == detail &&
           std::ranges::equal(*entry.encoded, *encoded);
  };
  {
    std::lock_guard lock(mutex_);
    const auto found = std::ranges::find_if(entries_, matches);
    if (found != entries_.end()) {
      ++stats_.hits;
      entries_.splice(entries_.begin(), entries_, found);
      return found->image;
    }
    ++stats_.misses;
  }
  // Decode outside the lock so a new upload cannot block historical hits.
  // A concurrent miss may duplicate work, but only one result is retained.
  auto image = std::make_shared<const core::Image>(
      ResizeImage(core::DecodeImage(*encoded), detail));
  const auto pixels = image->pixels.capacity();
  if (pixels > capacity_bytes_ ||
      encoded->capacity() > capacity_bytes_ - pixels)
    return image;
  const auto bytes = pixels + encoded->capacity();
  std::lock_guard lock(mutex_);
  const auto found = std::ranges::find_if(entries_, matches);
  if (found != entries_.end()) {
    entries_.splice(entries_.begin(), entries_, found);
    return found->image;
  }
  while (stats_.pixel_bytes + stats_.encoded_bytes > capacity_bytes_ - bytes) {
    stats_.pixel_bytes -= entries_.back().image->pixels.capacity();
    stats_.encoded_bytes -= entries_.back().encoded->capacity();
    entries_.pop_back();
    ++stats_.evictions;
  }
  entries_.push_front({key, detail, encoded, image});
  stats_.pixel_bytes += pixels;
  stats_.encoded_bytes += encoded->capacity();
  return image;
}

namespace {
void HashText(crypto::Sha256Hasher& hasher, std::string_view text) {
  hasher.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

void HashU32(crypto::Sha256Hasher& hasher, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value), static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24)};
  hasher.Update(bytes);
}
}  // namespace

ImageCache::SourceKey ImageCache::Key(
    const std::shared_ptr<const std::vector<std::uint8_t>>& encoded,
    tokenization::ChatMessage::ImageDetail detail) {
  if (!encoded)
    throw std::invalid_argument("image input has no encoded bytes");
  SourceKey key;
  crypto::Sha256Hasher content;
  HashText(content, "gufo-qwen-image-content-v1");
  content.Update(*encoded);
  key.content = content.Finish();
  crypto::Sha256Hasher lookup;
  HashText(lookup, "gufo-qwen-image-lookup-v1");
  HashText(lookup, kImagePreprocessingVersion);
  const auto detail_byte = static_cast<std::uint8_t>(detail);
  lookup.Update({&detail_byte, 1});
  lookup.Update(key.content);
  key.lookup = lookup.Finish();
  return key;
}

ImageCache::SourceDigest ImageCache::Identity(const SourceDigest& content,
                                              SourceInfo grid) {
  crypto::Sha256Hasher hasher;
  HashText(hasher, "gufo-qwen-image-source-v1");
  HashText(hasher, kImagePreprocessingVersion);
  HashU32(hasher, grid.width);
  HashU32(hasher, grid.height);
  hasher.Update(content);
  return hasher.Finish();
}

std::optional<ImageCache::SourceInfo> ImageCache::Known(
    const SourceDigest& digest) const {
  std::lock_guard lock(mutex_);
  const auto found = known_.find(
      std::string(reinterpret_cast<const char*>(digest.data()), digest.size()));
  if (found == known_.end())
    return std::nullopt;
  return found->second;
}

void ImageCache::NoteKnown(const SourceDigest& digest, SourceInfo info) {
  std::string key(reinterpret_cast<const char*>(digest.data()), digest.size());
  std::lock_guard lock(mutex_);
  if (!known_.emplace(key, info).second)
    return;
  known_order_.push_back(std::move(key));
  while (known_order_.size() > kMaxKnownSources) {
    known_.erase(known_order_.front());
    known_order_.pop_front();
  }
}

ImageCache::Stats ImageCache::GetStats() const {
  std::lock_guard lock(mutex_);
  auto stats = stats_;
  stats.entries = entries_.size();
  return stats;
}

}  // namespace gufo::models::qwen::vision
