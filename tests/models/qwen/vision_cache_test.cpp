#include <webp/encode.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/vision/image_cache.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace {
using namespace gufo::models::qwen::vision;
using ImageDetail = gufo::tokenization::ChatMessage::ImageDetail;
constexpr auto kAuto = ImageDetail::kAuto;

std::shared_ptr<const std::vector<std::uint8_t>> Encoded(
    std::uint8_t value, std::uint32_t width = 256, std::uint32_t height = 256) {
  const std::vector<std::uint8_t> rgb(width * height * 3, value);
  std::uint8_t* encoded = nullptr;
  const auto size =
      WebPEncodeLosslessRGB(rgb.data(), width, height, width * 3, &encoded);
  assert(size > 0);
  std::vector<std::uint8_t> bytes(encoded, encoded + size);
  WebPFree(encoded);
  return std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
}

void TestReuseAndEviction() {
  const auto red = Encoded(17), blue = Encoded(42), green = Encoded(123);
  constexpr std::size_t bytes = 256 * 256 * 3;
  ImageCache cache(2 * (bytes + std::max({red->capacity(), blue->capacity(),
                                          green->capacity()})));
  auto first = cache.Get(red, kAuto);
  const auto second = cache.Get(blue, kAuto);
  // Fresh request buffers containing identical bytes must share the result.
  const auto copy = std::make_shared<const std::vector<std::uint8_t>>(*red);
  assert(cache.Get(copy, kAuto) == first);
  auto stats = cache.GetStats();
  assert(stats.hits == 1 && stats.misses == 2 && stats.entries == 2 &&
         stats.pixel_bytes == 2 * bytes &&
         stats.encoded_bytes == red->capacity() + blue->capacity());
  // Red was just touched, so blue is the victim. Eviction cannot invalidate
  // the request's pixels, nor retain a second copy when red hits again.
  (void)cache.Get(green, kAuto);
  assert(cache.Get(red, kAuto) == first);
  assert(second->pixels == std::vector<std::uint8_t>(bytes, 42));
  const auto replaced = cache.Get(blue, kAuto);
  assert(replaced != second && replaced->pixels == second->pixels);
  stats = cache.GetStats();
  assert(stats.evictions == 2 && stats.entries == 2 &&
         stats.pixel_bytes == 2 * bytes);
  // Oversized entries bypass retention and do not evict useful small ones.
  (void)cache.Get(Encoded(9, 768), kAuto);
  assert(cache.GetStats().pixel_bytes == 2 * bytes);
  assert(cache.GetStats().evictions == 2);
  // Encoded owners count against the same budget, not only RGB storage.
  ImageCache pixel_only_budget(bytes);
  (void)pixel_only_budget.Get(red, kAuto);
  assert(pixel_only_budget.GetStats().entries == 0);
  ImageCache lifetime(bytes + std::max(red->capacity(), blue->capacity()));
  auto encoded_owner = Encoded(17);
  const std::weak_ptr<const std::vector<std::uint8_t>> weak = encoded_owner;
  const auto retained_pixels = lifetime.Get(encoded_owner, kAuto);
  encoded_owner.reset();
  assert(!weak.expired());
  (void)lifetime.Get(blue, kAuto);
  assert(weak.expired() && retained_pixels->pixels.front() == 17);
  ImageCache disabled(0);
  const auto a = disabled.Get(red, kAuto), b = disabled.Get(red, kAuto);
  assert(a != b && a->pixels == b->pixels);
  assert(disabled.GetStats().entries == 0);
  for (int attempt = 0; attempt < 2; ++attempt) {
    bool rejected = false;
    try {
      (void)cache.Get(std::make_shared<const std::vector<std::uint8_t>>(
                          std::vector<std::uint8_t>{1, 2, 3}),
                      kAuto);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  assert(cache.GetStats().entries == 2);
}

void TestConcurrentMisses() {
  ImageCache cache;
  const auto bytes = Encoded(57);
  std::array<std::shared_ptr<const gufo::core::Image>, 8> results;
  std::barrier start(8);
  std::vector<std::thread> workers;
  for (std::size_t i = 0; i < results.size(); ++i) {
    workers.emplace_back([&, i] {
      start.arrive_and_wait();
      for (int repeat = 0; repeat < 16; ++repeat)
        results[i] = cache.Get(bytes, kAuto);
    });
  }
  for (auto& worker : workers)
    worker.join();
  for (const auto& result : results)
    assert(result == results.front());
  const auto stats = cache.GetStats();
  assert(stats.entries == 1 && stats.pixel_bytes == 256 * 256 * 3 &&
         stats.hits + stats.misses == 8 * 16);
}

void EqualPrompts(const Prompt& a, const Prompt& b) {
  assert(a.tokens == b.tokens && a.rope == b.rope &&
         a.stable_prefix_tokens == b.stable_prefix_tokens &&
         a.cache_identity == b.cache_identity &&
         a.images.size() == b.images.size());
  for (std::size_t i = 0; i < a.images.size(); ++i) {
    const auto& x = a.images[i];
    const auto& y = b.images[i];
    assert(x.grid == y.grid && x.prefix_identity == y.prefix_identity &&
           x.width == y.width && x.height == y.height &&
           x.source_digest == y.source_digest &&
           x.Pixels().width == y.Pixels().width &&
           x.Pixels().height == y.Pixels().height &&
           x.Pixels().pixels == y.Pixels().pixels);
  }
}

auto MakeTokenizer() {
  using namespace gufo::tokenization;
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  // Independent literal framing fixture, not derived from production constants.
  std::unordered_map<std::string, TokenId> specials;
  for (const auto* token : {"<|im_start|>", "<|im_end|>", "<|vision_start|>",
                            "<|vision_end|>", "<|image_pad|>"}) {
    specials.emplace(token, static_cast<TokenId>(vocab.size()));
    vocab.emplace_back(token);
  }
  auto tokenizer = QwenTokenizer::CreateFromVocabulary(vocab, {}, specials);
  assert(tokenizer);
  return tokenizer;
}

void TestPromptIdentities() {
  using namespace gufo::tokenization;
  const auto tokenizer = MakeTokenizer();
  const auto red = Encoded(17, 48, 32);
  const auto blue = Encoded(42);
  std::vector<ChatMessage> messages{{ChatRole::kUser, "beforeafter"}};
  messages.front().images = {{6, red}, {6, blue}};
  ChatTemplateOptions options;
  options.enable_thinking = false;
  ImageCache cache;
  const auto prepare = [&](ImageCache* reuse,
                           std::string_view encoder = "encoder") {
    return Prepare(*tokenizer, messages, {}, options, encoder, 8192, reuse);
  };
  const auto uncached = prepare(nullptr);
  const auto cold = prepare(&cache);
  const auto warm = prepare(&cache);
  // Checked before anything reads the pixels: the warm prompt decoded nothing.
  assert(!warm.images[0].lazy->Ready() && !warm.images[1].lazy->Ready());
  EqualPrompts(uncached, cold);
  EqualPrompts(uncached, warm);
  // Independent Python hashlib fixture for the source-identity stream:
  // SHA-256 of literal "qwen38-image-bicubic-rgb8-bf16-v1" +
  // "qwen38-image-identity-source-v1" + "encoder", then per image the LE32
  // grid (13,7,10)/(85,8,8) and the image's identity, which is the SHA-256 of
  // "gufo-qwen-image-source-v1" + version + LE32 resized width and height
  // (320x224 / 256x256) + the content digest, itself the SHA-256 of
  // "gufo-qwen-image-content-v1" + the encoded WebP bytes.
  const std::array<std::uint8_t, 32> golden{
      0xd1, 0xbd, 0x8f, 0xc1, 0x93, 0x0b, 0xc2, 0xb5, 0x14, 0x8d, 0x7a,
      0x11, 0x66, 0x6e, 0x17, 0x4e, 0xf2, 0xdd, 0x2a, 0x11, 0x40, 0xf9,
      0x57, 0xd6, 0xbb, 0xe0, 0x82, 0x70, 0x49, 0xfb, 0xc8, 0x7e};
  assert(std::ranges::equal(uncached.cache_identity, golden));
  assert(cold.images[0].source_digest == warm.images[0].source_digest);
  assert(warm.images[0].width == 320 && warm.images[0].height == 224);
  // The cold prompt decoded each new image once; the warm one knew both by
  // their source and neither decoded nor looked them up again.
  assert(cache.GetStats().hits == 0 && cache.GetStats().misses == 2);
  const auto other_encoder = prepare(&cache, "another encoder");
  assert(other_encoder.cache_identity != warm.cache_identity &&
         other_encoder.images[0].source_digest == warm.images[0].source_digest);
  std::swap(messages.front().images[0].bytes, messages.front().images[1].bytes);
  const auto reordered = prepare(&cache);
  EqualPrompts(prepare(nullptr), reordered);
  assert(reordered.cache_identity != warm.cache_identity &&
         reordered.images[0].source_digest == warm.images[1].source_digest);
  messages.front().images[0].offset = 0;
  const auto moved = prepare(&cache);
  EqualPrompts(prepare(nullptr), moved);
  assert(moved.cache_identity != reordered.cache_identity);
  messages.front().images[0].bytes = red;
  const auto changed = prepare(&cache);
  EqualPrompts(prepare(nullptr), changed);
  assert(changed.cache_identity != moved.cache_identity);
  // A text-only follow-up still refers to the same historical images.
  messages.emplace_back(ChatRole::kAssistant, "Acknowledged.");
  messages.emplace_back(ChatRole::kUser, "Continue.");
  const auto continued = prepare(&cache);
  EqualPrompts(prepare(nullptr), continued);
  assert(continued.cache_identity == changed.cache_identity &&
         continued.images[0].source_digest == changed.images[0].source_digest);
  // The encoder requirement remains enforced even when the pixels are cached.
  bool rejected = false;
  try {
    (void)prepare(&cache, "");
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}

void TestDetailKeysCache() {
  const auto large = Encoded(7, 1024, 768);
  ImageCache cache;
  const auto low = cache.Get(large, ImageDetail::kLow);
  const auto automatic = cache.Get(large, kAuto);
  assert(automatic->width == 1024 && automatic->height == 768);
  assert(low->width == 512 && low->height == 384);
  assert(cache.GetStats().entries == 2 && cache.GetStats().misses == 2);
  assert(cache.Get(large, ImageDetail::kLow) == low);
  assert(cache.Get(large, kAuto) == automatic);
  assert(cache.GetStats().entries == 2 && cache.GetStats().hits == 2);
}

void TestDetailPrompts() {
  using namespace gufo::tokenization;
  const auto tokenizer = MakeTokenizer();
  ChatTemplateOptions options;
  options.enable_thinking = false;
  ImageCache cache;
  const auto prepare =
      [&](const std::shared_ptr<const std::vector<std::uint8_t>>& image,
          ImageDetail detail, ImageCache* reuse) {
        std::vector<ChatMessage> messages{{ChatRole::kUser, "look"}};
        messages.front().images = {{4, image, detail}};
        return Prepare(*tokenizer, messages, {}, options, "encoder", 8192,
                       reuse);
      };
  const auto large = Encoded(7, 1024, 768);
  const auto low = prepare(large, ImageDetail::kLow, &cache);
  const auto automatic = prepare(large, kAuto, &cache);
  EqualPrompts(prepare(large, ImageDetail::kLow, nullptr), low);
  EqualPrompts(prepare(large, kAuto, nullptr), automatic);
  assert(low.images[0].grid != automatic.images[0].grid);
  assert(low.images[0].grid.height <= 16 && low.images[0].grid.width <= 16);
  assert(low.tokens.size() < automatic.tokens.size());
  assert(low.cache_identity != automatic.cache_identity);
  // Images below the low limit resize the same for both details, so their
  // prompts share one identity.
  const auto small = Encoded(9, 320, 240);
  const auto small_low = prepare(small, ImageDetail::kLow, &cache);
  const auto small_auto = prepare(small, kAuto, &cache);
  EqualPrompts(small_low, small_auto);
}
}  // namespace

int main(int argc, char** argv) {
  TestReuseAndEviction();
  TestConcurrentMisses();
  TestPromptIdentities();
  TestDetailKeysCache();
  TestDetailPrompts();
  if (argc == 2 && std::string_view(argv[1]) == "--capacity-probe") {
    ImageCache cache;
    for (std::uint8_t i = 0; i < 22; ++i)
      (void)cache.Get(Encoded(i, 1920, 1088), kAuto);
    const auto stats = cache.GetStats();
    assert(stats.entries == 21 && stats.pixel_bytes == 21 * 1920 * 1088 * 3 &&
           stats.evictions == 1 &&
           stats.pixel_bytes + stats.encoded_bytes <=
               ImageCache::kDefaultCapacityBytes);
    std::cout << "{\"entries\":" << stats.entries
              << ",\"pixel_bytes\":" << stats.pixel_bytes
              << ",\"encoded_bytes\":" << stats.encoded_bytes
              << ",\"misses\":" << stats.misses
              << ",\"evictions\":" << stats.evictions
              << ",\"capacity_bytes\":" << ImageCache::kDefaultCapacityBytes
              << "}\n";
  } else {
    assert(argc == 1);
  }
}
