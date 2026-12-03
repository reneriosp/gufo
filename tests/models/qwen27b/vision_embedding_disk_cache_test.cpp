// Restart-safe vision embedding tier: round trip, identity/shape isolation,
// corruption, truncation, least-recently-used eviction under a byte budget, and
// restart reuse.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>

#include "src/runtime/embedding_cache_settings.hpp"
#include "src/families/qwen/vision/embedding_disk_cache.hpp"
namespace fs = std::filesystem;
using gufo::models::qwen::vision::EmbeddingDiskCache;
static int fails = 0;
#define CHECK(c)                                       \
  do {                                                 \
    if (!(c)) {                                        \
      std::printf("FAIL line %d: %s\n", __LINE__, #c); \
      ++fails;                                         \
    }                                                  \
  } while (0)
static EmbeddingDiskCache::Key K(int n) {
  EmbeddingDiskCache::Key k{};
  k[0] = n;
  k[31] = 7;
  return k;
}
static std::vector<float> Data(unsigned rows, unsigned w, float seed) {
  std::vector<float> v(std::size_t{rows} * w);
  std::iota(v.begin(), v.end(), seed);
  return v;
}
static unsigned CountEmb(const fs::path& d) {
  unsigned n = 0;
  for (auto& e : fs::directory_iterator(d))
    if (e.path().extension() == ".emb")
      ++n;
  return n;
}
int main() {
  const fs::path dir =
      fs::temp_directory_path() / ("gufo-embedding-disk-cache-test-" +
                                   std::to_string(std::random_device{}()));
  fs::remove_all(dir);
  const unsigned W = 64, R = 100;
  const std::size_t one = 96 + R * W * 4 + 32;
  EmbeddingDiskCache c(dir, one * 3 + one / 2, "identityA", W);
  std::uint32_t rows = 0;
  std::vector<float> out;
  CHECK(!c.Load(K(1), rows, out));  // miss
  auto d1 = Data(R, W, 1);
  c.Store(K(1), R, d1);
  CHECK(c.Load(K(1), rows, out) && rows == R &&
        out == d1);  // round trip, bit exact
  EmbeddingDiskCache other(dir, one * 4, "identityB", W);  // different mmproj
  CHECK(!other.Load(K(1), rows, out));
  EmbeddingDiskCache wide(dir, one * 4, "identityA", 128);  // different width
  CHECK(!wide.Load(K(1), rows, out));
  // corruption: flip one payload byte -> rejected and removed
  {
    fs::path f;
    for (auto& e : fs::directory_iterator(dir))
      if (e.path().extension() == ".emb")
        f = e.path();
    std::fstream io(f, std::ios::in | std::ios::out | std::ios::binary);
    io.seekp(500);
    char b = 0x5a;
    io.write(&b, 1);
  }
  CHECK(!c.Load(K(1), rows, out));
  CHECK(CountEmb(dir) == 0);
  CHECK(c.GetStats().rejected == 1);
  // truncation
  c.Store(K(2), R, Data(R, W, 2));
  {
    fs::path f;
    for (auto& e : fs::directory_iterator(dir))
      if (e.path().extension() == ".emb")
        f = e.path();
    fs::resize_file(f, one - 40);
  }
  CHECK(!c.Load(K(2), rows, out));
  CHECK(CountEmb(dir) == 0);
  // LRU eviction: budget holds 3 entries. store 1,2,3, touch 1, store 4 -> 2
  // evicted
  using namespace std::chrono_literals;
  c.Store(K(1), R, Data(R, W, 1));
  std::this_thread::sleep_for(20ms);
  c.Store(K(2), R, Data(R, W, 2));
  std::this_thread::sleep_for(20ms);
  c.Store(K(3), R, Data(R, W, 3));
  std::this_thread::sleep_for(20ms);
  CHECK(CountEmb(dir) == 3);
  CHECK(c.Load(K(1), rows, out));
  std::this_thread::sleep_for(20ms);  // refresh 1
  c.Store(K(4), R, Data(R, W, 4));
  CHECK(CountEmb(dir) == 3);
  CHECK(!c.Load(K(2), rows, out));  // oldest untouched is gone
  CHECK(c.Load(K(1), rows, out) && c.Load(K(3), rows, out) &&
        c.Load(K(4), rows, out));
  // an entry bigger than the whole budget is skipped, nothing partial left
  auto big = Data(R * 10, W, 9);
  auto before = c.GetStats().stores;
  c.Store(K(9), R * 10, big);
  CHECK(c.GetStats().stores == before);
  // wrong shape is refused
  c.Store(K(10), R + 1, d1);
  CHECK(c.GetStats().stores == before);
  unsigned tmp = 0;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().string().find(".tmp.") != std::string::npos)
      ++tmp;
  CHECK(tmp == 0);
  // a "restart": new object, same directory and identity -> still hits
  EmbeddingDiskCache again(dir, one * 3 + one / 2, "identityA", W);
  CHECK(again.Load(K(3), rows, out) && out == Data(R, W, 3));
  // Defaults the server sets before the models load (header only in core, so
  // builds without HIP link them too).
  CHECK(!gufo::core::GetEmbeddingCacheSettings().ram_bytes.has_value());
  CHECK(gufo::core::GetEmbeddingCacheSettings().disk_bytes == 0);
  gufo::core::SetEmbeddingRamCache(123);
  gufo::core::SetEmbeddingDiskCache("/some/dir", 456);
  CHECK(gufo::core::GetEmbeddingCacheSettings().ram_bytes == 123);
  CHECK(gufo::core::GetEmbeddingCacheSettings().disk_bytes == 456);
  CHECK(gufo::core::GetEmbeddingCacheSettings().disk_directory == "/some/dir");
  fs::remove_all(dir);
  std::printf(fails ? "FAILED (%d)\n" : "vision embedding disk cache: passed\n",
              fails);
  return fails != 0;
}
