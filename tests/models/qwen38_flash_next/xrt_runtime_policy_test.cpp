// Drives the XRT runtime loading policy with a fake runtime: every identity
// check must reject before anything is loaded, and a good runtime loads once.
#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "src/models/qwen38_flash_next/kernels/rocm/npu_xrt_runtime.hpp"

namespace {
using namespace gufo::models::qwen38_flash_next::rocm::npu_platform;

class FakeRuntime final : public detail::RuntimeOperations {
public:
  RuntimeIdentity identity{
      std::filesystem::current_path() / "xrt_coreutil.dll",
      "04a26d37c6e0c713491ad0bfae74ce74ea94c74136d2aa056333616dac6c3a44",
      {32, 0, 20102, 3931}};
  std::array<unsigned, 5> versions{2, 21, 0, 8679, 131093};
  unsigned loads = 0;
  bool unavailable = false;
  RuntimeIdentity Inspect() override {
    if (unavailable)
      throw std::runtime_error("missing DLL");
    return identity;
  }
  void Load(const std::filesystem::path&) override { ++loads; }
  std::array<unsigned, 5> Versions() override { return versions; }
};

int fails = 0;
void Expect(bool ok, const char* what) {
  if (!ok) {
    std::cout << "FAIL: " << what << '\n';
    ++fails;
  }
}

bool Rejects(FakeRuntime& fake) {
  try {
    detail::ValidateAndLoad(fake);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}
}  // namespace

int main() {
  FakeRuntime good;
  detail::ValidateAndLoad(good);
  Expect(good.loads == 1, "a pinned runtime loads exactly once");

  // The second certified runtime (WHQL-signed KMD 32.00.20102.4481).
  FakeRuntime newer;
  newer.identity.sha256 =
      "d0dce13280a0d668b497d4fcabdcb43f1a7353e466af3acabd98c6df7607ed8e";
  newer.identity.file_version = {32, 0, 20102, 4481};
  detail::ValidateAndLoad(newer);
  Expect(newer.loads == 1, "the second certified runtime loads exactly once");
  // A hash only passes with the file version of its own release.
  FakeRuntime old_hash_new_version;
  old_hash_new_version.identity.file_version = {32, 0, 20102, 4481};
  Expect(Rejects(old_hash_new_version) && old_hash_new_version.loads == 0,
         "first hash with the second file version");
  FakeRuntime new_hash_old_version;
  new_hash_old_version.identity.sha256 = newer.identity.sha256;
  Expect(Rejects(new_hash_old_version) && new_hash_old_version.loads == 0,
         "second hash with the first file version");
  FakeRuntime new_hash_next_version;
  new_hash_next_version.identity.sha256 = newer.identity.sha256;
  new_hash_next_version.identity.file_version = {32, 0, 20102, 4482};
  Expect(Rejects(new_hash_next_version) && new_hash_next_version.loads == 0,
         "second hash with an uncertified file version");

  FakeRuntime missing;
  missing.unavailable = true;
  Expect(Rejects(missing) && missing.loads == 0, "missing DLL");
  FakeRuntime relative;
  relative.identity.path = "xrt_coreutil.dll";
  Expect(Rejects(relative) && relative.loads == 0, "relative path");
  FakeRuntime name;
  name.identity.path = std::filesystem::current_path() / "other.dll";
  Expect(Rejects(name) && name.loads == 0, "wrong file name");
  FakeRuntime hash;
  hash.identity.sha256[0] = 'f';
  Expect(Rejects(hash) && hash.loads == 0, "hash mismatch");
  FakeRuntime version;
  version.identity.file_version[3] = 3930;
  Expect(Rejects(version) && version.loads == 0, "file version mismatch");
  FakeRuntime api;
  api.versions[3] = 1;
  Expect(Rejects(api) && api.loads == 1, "API version mismatch after load");
  std::cout << (fails ? "FAILED\n" : "xrt runtime policy: passed\n");
  return fails != 0;
}
