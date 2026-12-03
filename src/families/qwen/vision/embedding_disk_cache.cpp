#include "src/families/qwen/vision/embedding_disk_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <system_error>

#include "src/platform/crypto/sha256.hpp"

namespace gufo::models::qwen::vision {
namespace {

constexpr char kMagic[8] = {'G', 'U', 'F', 'O', 'E', 'M', 'B', '1'};
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint64_t kMaxPayloadBytes = std::uint64_t{4} << 30;
constexpr auto kStaleTemporary = std::chrono::hours(1);

struct Header {
  char magic[8];
  std::uint32_t version;
  std::uint32_t rows;
  std::uint32_t width;
  std::uint32_t reserved;
  std::uint64_t payload_bytes;
  std::uint8_t key[32];
  std::uint8_t identity[32];
};
static_assert(sizeof(Header) == 96);
constexpr std::size_t kTrailerBytes = 32;

std::string Hex(std::span<const std::uint8_t> bytes) {
  constexpr std::string_view hex = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const auto b : bytes) {
    out.push_back(hex[b >> 4]);
    out.push_back(hex[b & 15]);
  }
  return out;
}

/// A name part that differs between processes, threads and calls, built from
/// the standard library only (no process id, which is not portable).
std::string UniqueSuffix() {
  static std::atomic<std::uint64_t> counter{0};
  std::random_device device;
  return std::to_string(device()) + "." +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         "." + std::to_string(counter.fetch_add(1));
}

std::array<std::uint8_t, 32> PayloadDigest(std::span<const float> data) {
  gufo::crypto::Sha256Hasher hasher;
  hasher.Update({reinterpret_cast<const std::uint8_t*>(data.data()),
                 data.size() * sizeof(float)});
  return hasher.Finish();
}

}  // namespace

EmbeddingDiskCache::EmbeddingDiskCache(std::filesystem::path directory,
                                       std::size_t budget_bytes,
                                       std::string_view encoder_identity,
                                       std::uint32_t width)
    : directory_(std::move(directory)),
      budget_bytes_(budget_bytes),
      width_(width) {
  gufo::crypto::Sha256Hasher hasher;
  hasher.Update({reinterpret_cast<const std::uint8_t*>(encoder_identity.data()),
                 encoder_identity.size()});
  identity_digest_ = hasher.Finish();
  std::error_code ec;
  std::filesystem::create_directories(directory_, ec);
}

std::filesystem::path EmbeddingDiskCache::PathFor(const Key& key) const {
  gufo::crypto::Sha256Hasher hasher;
  hasher.Update(identity_digest_);
  hasher.Update(key);
  hasher.Update(
      {reinterpret_cast<const std::uint8_t*>(&width_), sizeof(width_)});
  const auto name = hasher.Finish();
  return directory_ / (Hex(name) + ".emb");
}

bool EmbeddingDiskCache::Load(const Key& key, std::uint32_t& rows,
                              std::vector<float>& data) {
  const auto path = PathFor(key);
  std::lock_guard lock(mutex_);
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  if (ec) {
    ++stats_.misses;
    return false;
  }
  const auto reject = [&] {
    std::filesystem::remove(path, ec);
    ++stats_.rejected;
    return false;
  };
  std::ifstream in(path, std::ios::binary);
  Header header{};
  if (!in || !in.read(reinterpret_cast<char*>(&header), sizeof(header)))
    return reject();
  // Damaged or unknown files are removed. A well-formed file that belongs to
  // another projector, key or shape is only a miss and is left alone.
  if (std::memcmp(header.magic, kMagic, sizeof(kMagic)) != 0 ||
      header.version != kFormatVersion || header.reserved != 0 ||
      header.payload_bytes > kMaxPayloadBytes ||
      header.payload_bytes != std::uint64_t{header.rows} * header.width * 4 ||
      size != sizeof(Header) + header.payload_bytes + kTrailerBytes)
    return reject();
  if (header.width != width_ ||
      std::memcmp(header.key, key.data(), key.size()) != 0 ||
      std::memcmp(header.identity, identity_digest_.data(),
                  identity_digest_.size()) != 0) {
    ++stats_.misses;
    return false;
  }
  std::vector<float> loaded(header.payload_bytes / sizeof(float));
  std::array<std::uint8_t, 32> trailer{};
  if (!in.read(reinterpret_cast<char*>(loaded.data()),
               static_cast<std::streamsize>(header.payload_bytes)) ||
      !in.read(reinterpret_cast<char*>(trailer.data()), trailer.size()))
    return reject();
  if (PayloadDigest(loaded) != trailer)
    return reject();
  // Least-recently-used order for Prune.
  std::filesystem::last_write_time(
      path, std::filesystem::file_time_type::clock::now(), ec);
  rows = header.rows;
  data = std::move(loaded);
  ++stats_.hits;
  return true;
}

void EmbeddingDiskCache::Store(const Key& key, std::uint32_t rows,
                               std::span<const float> data) {
  const std::uint64_t payload = data.size() * sizeof(float);
  if (payload != std::uint64_t{rows} * width_ * 4 || payload > kMaxPayloadBytes)
    return;
  if (sizeof(Header) + payload + kTrailerBytes > budget_bytes_)
    return;
  const auto path = PathFor(key);
  std::lock_guard lock(mutex_);
  std::error_code ec;
  if (std::filesystem::exists(path, ec)) {
    std::filesystem::last_write_time(
        path, std::filesystem::file_time_type::clock::now(), ec);
    return;
  }
  Header header{};
  std::memcpy(header.magic, kMagic, sizeof(kMagic));
  header.version = kFormatVersion;
  header.rows = rows;
  header.width = width_;
  header.payload_bytes = payload;
  std::memcpy(header.key, key.data(), key.size());
  std::memcpy(header.identity, identity_digest_.data(),
              identity_digest_.size());
  const auto digest = PayloadDigest(data);
  auto temporary = path;
  temporary += ".tmp." + UniqueSuffix();
  bool ok = false;
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(payload));
    out.write(reinterpret_cast<const char*>(digest.data()), digest.size());
    out.flush();
    ok = static_cast<bool>(out);
  }
  if (ok)
    std::filesystem::rename(temporary, path, ec);
  if (!ok || ec) {
    std::filesystem::remove(temporary, ec);
    ++stats_.write_errors;
    std::fprintf(stderr, "vision embedding disk cache: cannot write %s\n",
                 path.string().c_str());
    return;
  }
  ++stats_.stores;
  Prune(path);
}

void EmbeddingDiskCache::Prune(const std::filesystem::path& keep) {
  struct Entry {
    std::filesystem::path path;
    std::uintmax_t size;
    std::filesystem::file_time_type time;
  };
  std::vector<Entry> entries;
  std::uintmax_t total = 0;
  std::error_code ec;
  const auto now = std::filesystem::file_time_type::clock::now();
  for (std::filesystem::directory_iterator it(directory_, ec), end;
       !ec && it != end; it.increment(ec)) {
    std::error_code item_ec;
    if (!it->is_regular_file(item_ec))
      continue;
    const auto& p = it->path();
    const auto name = p.filename().string();
    const auto size = it->file_size(item_ec);
    const auto time = it->last_write_time(item_ec);
    if (item_ec)
      continue;
    if (name.find(".emb.tmp.") != std::string::npos) {
      if (now - time > kStaleTemporary)
        std::filesystem::remove(p, item_ec);
      continue;
    }
    if (p.extension() != ".emb")
      continue;
    entries.push_back({p, size, time});
    total += size;
  }
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.time < b.time; });
  for (const auto& entry : entries) {
    if (total <= budget_bytes_)
      break;
    if (entry.path == keep)
      continue;
    std::filesystem::remove(entry.path, ec);
    total -= entry.size;
    ++stats_.evictions;
  }
}

EmbeddingDiskCache::Stats EmbeddingDiskCache::GetStats() const {
  std::lock_guard lock(mutex_);
  return stats_;
}

}  // namespace gufo::models::qwen::vision
