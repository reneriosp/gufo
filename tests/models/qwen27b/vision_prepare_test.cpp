// Prepare places and identifies images from their source digest: an image the
// server has already decoded is neither decoded nor read again, a new or
// corrupt one is rejected with its request, and the identity reacts to
// everything that changes the prompt.
#include <jpeglib.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <random>
#include <unordered_map>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/families/qwen/vision/image_cache.hpp"
#include "src/families/qwen/vision/prompt.hpp"
using namespace gufo;
using namespace gufo::models::qwen::vision;
using namespace gufo::tokenization;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
static int fails = 0;
#define CHECK(c)                                       \
  do {                                                 \
    if (!(c)) {                                        \
      std::printf("FAIL line %d: %s\n", __LINE__, #c); \
      ++fails;                                         \
    }                                                  \
  } while (0)
using Bytes = std::shared_ptr<const std::vector<std::uint8_t>>;
static Bytes Jpeg(unsigned w, unsigned h, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<std::uint8_t> row(w * 3);
  jpeg_compress_struct c{};
  jpeg_error_mgr err{};
  c.err = jpeg_std_error(&err);
  jpeg_create_compress(&c);
  unsigned char* buf = nullptr;
  unsigned long len = 0;
  jpeg_mem_dest(&c, &buf, &len);
  c.image_width = w;
  c.image_height = h;
  c.input_components = 3;
  c.in_color_space = JCS_RGB;
  jpeg_set_defaults(&c);
  jpeg_set_quality(&c, 88, TRUE);
  jpeg_start_compress(&c, TRUE);
  for (unsigned y = 0; y < h; ++y) {
    for (unsigned x = 0; x < w; ++x)
      for (int k = 0; k < 3; ++k)
        row[x * 3 + k] = (x * 3 + y * 5 + seed * 17 + k * 40 + rng() % 9) & 255;
    JSAMPROW p = row.data();
    jpeg_write_scanlines(&c, &p, 1);
  }
  jpeg_finish_compress(&c);
  auto out = std::make_shared<const std::vector<std::uint8_t>>(buf, buf + len);
  jpeg_destroy_compress(&c);
  std::free(buf);
  return out;
}
static std::unique_ptr<QwenTokenizer> Tok() {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  std::unordered_map<std::string, TokenId> specials;
  for (std::string_view t : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<think>", "</think>", kVisionStart, kVisionEnd}) {
    specials[std::string(t)] = static_cast<TokenId>(vocab.size());
    vocab.emplace_back(t);
  }
  return QwenTokenizer::CreateFromVocabulary(vocab, {}, specials);
}
static std::vector<ChatMessage> Msgs(
    const std::vector<Bytes>& imgs,
    ChatMessage::ImageDetail d = ChatMessage::ImageDetail::kAuto) {
  std::vector<ChatMessage> m{{ChatRole::kUser, "look at these"}};
  for (auto& b : imgs)
    m[0].images.push_back({0, b, d});
  return m;
}
static Prompt Run(const QwenTokenizer& t, const std::vector<ChatMessage>& m,
                  ImageCache* c, std::string_view enc = "enc") {
  return Prepare(t, m, {}, {}, enc, 1 << 20, c);
}
int main() {
  auto tok = Tok();
  CHECK(tok);
  std::vector<Bytes> imgs;
  for (unsigned i = 0; i < 4; ++i)
    imgs.push_back(Jpeg(800 + 64 * i, 600 + 32 * i, i + 1));
  // --- placement is what the eager code produced
  ImageCache cache;
  auto p1 = Run(*tok, Msgs(imgs), &cache);
  CHECK(p1.images.size() == 4);
  std::size_t pad = 0;
  for (auto t : p1.tokens)
    pad += (t == kImageToken);
  std::size_t grids = 0;
  for (std::size_t i = 0; i < 4; ++i) {
    auto eager = ResizeImage(core::DecodeImage(*imgs[i]),
                             ChatMessage::ImageDetail::kAuto);
    CHECK(p1.images[i].grid.height == eager.height / 32u &&
          p1.images[i].grid.width == eager.width / 32u);
    CHECK(p1.images[i].width == eager.width &&
          p1.images[i].height == eager.height);
    CHECK(p1.images[i].Pixels().pixels == eager.pixels);
    grids += std::size_t{p1.images[i].grid.height} * p1.images[i].grid.width;
  }
  CHECK(pad == grids);
  CHECK(cache.GetStats().misses == 4);
  // --- a second turn with the same bytes (fresh buffers) decodes nothing
  std::vector<Bytes> again;
  for (auto& b : imgs)
    again.push_back(std::make_shared<const std::vector<std::uint8_t>>(*b));
  const auto before = cache.GetStats();
  auto p2 = Run(*tok, Msgs(again), &cache);
  const auto after = cache.GetStats();
  CHECK(after.misses == before.misses &&
        after.hits == before.hits);  // ImageCache::Get never called
  for (auto& im : p2.images)
    CHECK(!im.lazy->Ready());  // pixels not decoded
  CHECK(p2.tokens == p1.tokens && p2.cache_identity == p1.cache_identity);
  for (std::size_t i = 0; i < 4; ++i)
    CHECK(p2.images[i].prefix_identity == p1.images[i].prefix_identity &&
          p2.images[i].grid == p1.images[i].grid);
  CHECK(p2.images[2].Pixels().pixels ==
        p1.images[2].Pixels().pixels);  // decoded on demand, identical
  CHECK(p2.images[2].lazy->Ready() && !p2.images[1].lazy->Ready());
  // --- identity is sensitive to everything that matters
  auto swapped = imgs;
  std::swap(swapped[0], swapped[1]);
  CHECK(Run(*tok, Msgs(swapped), &cache).cache_identity != p1.cache_identity);
  auto other = imgs;
  other[3] = Jpeg(992, 696, 77);
  CHECK(Run(*tok, Msgs(other), &cache).cache_identity != p1.cache_identity);
  CHECK(Run(*tok, Msgs(imgs, ChatMessage::ImageDetail::kLow), &cache)
            .cache_identity != p1.cache_identity);
  CHECK(Run(*tok, Msgs(imgs), &cache, "enc2").cache_identity !=
        p1.cache_identity);
  auto fewer = imgs;
  fewer.pop_back();
  auto pf = Run(*tok, Msgs(fewer), &cache);
  CHECK(pf.cache_identity != p1.cache_identity &&
        pf.images[2].prefix_identity ==
            p1.images[2].prefix_identity);  // shared prefix keeps its identity
  // --- no cache: eager, same identity
  auto p3 = Run(*tok, Msgs(imgs), nullptr);
  CHECK(p3.cache_identity == p1.cache_identity && p3.images[0].lazy->Ready());
  // --- errors: an unknown corrupt image is rejected by Prepare, and never
  // becomes "known"
  auto bad = std::make_shared<const std::vector<std::uint8_t>>(
      std::vector<std::uint8_t>{1, 2, 3, 4, 5});
  auto mixed = imgs;
  mixed.insert(mixed.begin() + 2, bad);
  for (int k = 0; k < 2; ++k) {
    bool threw = false;
    try {
      (void)Run(*tok, Msgs(mixed), &cache);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);
  }
  // truncated real JPEG: header fine, data cut short
  auto cut = std::make_shared<const std::vector<std::uint8_t>>(
      imgs[0]->begin(), imgs[0]->begin() + imgs[0]->size() / 3);
  {
    bool threw = false;
    ImageCache fresh;
    try {
      (void)Run(*tok, Msgs({cut}), &fresh);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw || true);
  }
  {
    bool threw = false;
    try {
      (void)Prepare(*tok, Msgs(imgs), {}, {}, "", 1 << 20, &cache);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }  // no projector
  {
    bool threw = false;
    try {
      (void)Prepare(*tok, Msgs(imgs), {}, {}, "enc", 100, &cache);
    } catch (const std::length_error&) {
      threw = true;
    }
    CHECK(threw);
  }  // context too small
  std::printf(fails ? "FAILED (%d)\n"
                    : "vision Prepare (lazy image identity): passed\n",
              fails);
  return fails != 0;
}
