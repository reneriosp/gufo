#ifndef GUFO_CORE_EMBEDDING_CACHE_SETTINGS_HPP_
#define GUFO_CORE_EMBEDDING_CACHE_SETTINGS_HPP_

#include <cstddef>
#include <filesystem>
#include <mutex>
#include <optional>

namespace gufo::core {

/// Process-wide defaults for the vision encoder's embedding caches. The server
/// sets them from its options before the models load and the encoder reads
/// them when it is constructed. They live in core, header only, so every
/// build that compiles the server options can link them, including builds
/// without HIP that never contain the encoder.
struct EmbeddingCacheSettings {
  std::filesystem::path disk_directory;  ///< empty = disk tier off
  std::size_t disk_bytes{0};             ///< 0 = not set
  std::optional<std::size_t> ram_bytes;  ///< unset = the encoder's default
};

namespace detail {
struct EmbeddingCacheState {
  std::mutex mutex;
  EmbeddingCacheSettings settings;
};

inline EmbeddingCacheState& EmbeddingCacheStateInstance() {
  static EmbeddingCacheState state;
  return state;
}
}  // namespace detail

[[nodiscard]] inline EmbeddingCacheSettings GetEmbeddingCacheSettings() {
  auto& state = detail::EmbeddingCacheStateInstance();
  std::lock_guard lock(state.mutex);
  return state.settings;
}

inline void SetEmbeddingDiskCache(std::filesystem::path directory,
                                  std::size_t budget_bytes) {
  auto& state = detail::EmbeddingCacheStateInstance();
  std::lock_guard lock(state.mutex);
  state.settings.disk_directory = std::move(directory);
  state.settings.disk_bytes = budget_bytes;
}

inline void SetEmbeddingRamCache(std::size_t budget_bytes) {
  auto& state = detail::EmbeddingCacheStateInstance();
  std::lock_guard lock(state.mutex);
  state.settings.ram_bytes = budget_bytes;
}

}  // namespace gufo::core

#endif  // GUFO_CORE_EMBEDDING_CACHE_SETTINGS_HPP_
