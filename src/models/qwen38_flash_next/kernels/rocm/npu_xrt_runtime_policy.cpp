// Adapted from haloforge-labs/bubo src/npu/xrt_runtime_policy.cpp (MIT,
// Copyright (c) 2026 gufo contributors).
#include <array>
#include <stdexcept>

#include "src/models/qwen38_flash_next/kernels/rocm/npu_xrt_runtime.hpp"

namespace gufo::models::qwen38_flash_next::rocm::npu_platform::detail {

namespace {

struct CertifiedRuntime {
  const char* sha256;
  std::array<unsigned, 4> file_version;
};

// The runtimes this was developed and tested against. A different runtime is
// refused rather than guessed at, and a hash must come with the file version
// of the same release. The build/code numbers are unsigned integers, not a Git
// hash. All of them report the same XRT host ABI, checked after loading.
//  - 32.0.20102.3931: Windows 11 build 26200, NPU driver 32.0.20102.3930
//    (measured on this fork).
//  - 32.0.20102.4481: the WHQL-signed KMD 32.00.20102.4481 System32 drop,
//    re-certified by jaacMusic/gufo-win (048d7c93, 2026-11-07), who report the
//    host ABI below unchanged. Not run on a Windows host from this tree.
constexpr CertifiedRuntime kCertified[] = {
    {"04a26d37c6e0c713491ad0bfae74ce74ea94c74136d2aa056333616dac6c3a44",
     {32, 0, 20102, 3931}},
    {"d0dce13280a0d668b497d4fcabdcb43f1a7353e466af3acabd98c6df7607ed8e",
     {32, 0, 20102, 4481}},
};

}  // namespace

// No device API belongs in this loading boundary.
void ValidateAndLoad(RuntimeOperations& operations) {
  const auto identity = operations.Inspect();
  if (!identity.path.is_absolute() ||
      identity.path.filename() != "xrt_coreutil.dll") {
    throw std::runtime_error("NPU XRT requires an absolute runtime DLL path");
  }
  const CertifiedRuntime* known = nullptr;
  for (const auto& runtime : kCertified) {
    if (identity.sha256 == runtime.sha256)
      known = &runtime;
  }
  if (known == nullptr) {
    throw std::runtime_error("NPU XRT DLL SHA256 mismatch");
  }
  if (identity.file_version != known->file_version) {
    throw std::runtime_error("NPU XRT DLL file version mismatch");
  }
  operations.Load(identity.path);
  if (operations.Versions() !=
      std::array<unsigned, 5>{2, 21, 0, 8679, 131093}) {
    throw std::runtime_error("NPU XRT five-function version mismatch");
  }
}

}  // namespace gufo::models::qwen38_flash_next::rocm::npu_platform::detail
