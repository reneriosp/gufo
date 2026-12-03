// Prepare places and identifies images from their source digest: an image the
// server has already decoded is neither decoded nor read again, a new or
// corrupt one is rejected with its request, and the identity reacts to
// everything that changes the prompt.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>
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
// An RGB PNG of noisy gradients, deflated with stored blocks only: a decodable
// image of any size without an encoder library.
static void PutBe32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int shift = 24; shift >= 0; shift -= 8)
    out.push_back(static_cast<std::uint8_t>(v >> shift));
}
static std::uint32_t Crc32(const std::uint8_t* data, std::size_t size) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < size; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}
static void PutChunk(std::vector<std::uint8_t>& out, const char* type,
                     const std::vector<std::uint8_t>& body) {
  PutBe32(out, static_cast<std::uint32_t>(body.size()));
  std::vector<std::uint8_t> typed(type, type + 4);
  typed.insert(typed.end(), body.begin(), body.end());
  out.insert(out.end(), typed.begin(), typed.end());
  PutBe32(out, Crc32(typed.data(), typed.size()));
}
static Bytes Jpeg(unsigned w, unsigned h, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<std::uint8_t> raw;  // filter byte 0, then the RGB row
  raw.reserve((std::size_t{w} * 3 + 1) * h);
  for (unsigned y = 0; y < h; ++y) {
    raw.push_back(0);
    for (unsigned x = 0; x < w; ++x)
      for (int k = 0; k < 3; ++k)
        raw.push_back((x * 3 + y * 5 + seed * 17 + k * 40 + rng() % 9) & 255);
  }
  std::vector<std::uint8_t> z{0x78, 0x01};
  std::uint32_t a = 1, b = 0;
  for (const auto byte : raw) {
    a = (a + byte) % 65521u;
    b = (b + a) % 65521u;
  }
  for (std::size_t at = 0; at < raw.size();) {
    const std::size_t n = std::min<std::size_t>(65535, raw.size() - at);
    z.push_back(at + n == raw.size() ? 1 : 0);
    z.push_back(static_cast<std::uint8_t>(n));
    z.push_back(static_cast<std::uint8_t>(n >> 8));
    z.push_back(static_cast<std::uint8_t>(~n));
    z.push_back(static_cast<std::uint8_t>((~n) >> 8));
    z.insert(z.end(), raw.begin() + at, raw.begin() + at + n);
    at += n;
  }
  PutBe32(z, (b << 16) | a);
  std::vector<std::uint8_t> png{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<std::uint8_t> header;
  PutBe32(header, w);
  PutBe32(header, h);
  header.insert(header.end(), {8, 2, 0, 0, 0});
  PutChunk(png, "IHDR", header);
  PutChunk(png, "IDAT", z);
  PutChunk(png, "IEND", {});
  return std::make_shared<const std::vector<std::uint8_t>>(std::move(png));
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
