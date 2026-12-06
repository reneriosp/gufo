#include "src/families/qwen/qwen4exp_engine/rocm/expert_mailbox.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <cstring>

namespace gufo::models::qwen4exp::rocm {
namespace {

bool Fail(std::string* error_msg, const std::string& what, hipError_t err) {
  if (error_msg != nullptr)
    *error_msg = "expert helper: " + what + ": " + hipGetErrorString(err);
  return false;
}

bool Fail(std::string* error_msg, const std::string& what) {
  if (error_msg != nullptr)
    *error_msg = "expert helper: " + what;
  return false;
}

class DeviceScope {
public:
  explicit DeviceScope(int device) {
    if (hipGetDevice(&previous_) == hipSuccess && previous_ != device &&
        hipSetDevice(device) == hipSuccess)
      restore_ = true;
  }
  ~DeviceScope() {
    if (restore_)
      (void)hipSetDevice(previous_);
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

private:
  int previous_{-1};
  bool restore_{false};
};

}  // namespace

bool ExpertMailbox::Alloc(Mode mode, std::size_t bytes, char** host,
                          std::size_t* mapped, std::string* error_msg,
                          const char* what) {
  if (mode == Mode::kHipPinned) {
    void* p = nullptr;
    if (const auto err = hipHostMalloc(
            &p, bytes,
            hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
        err != hipSuccess)
      return Fail(error_msg, what, err);
    *host = static_cast<char*>(p);
    *mapped = bytes;
    return true;
  }
  const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  const std::size_t len = MailboxRoundUp(bytes, page);
  void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED)
    return Fail(error_msg, std::string(what) + ": mmap failed");
  if (const auto err = hipHostRegister(
          p, len, hipHostRegisterMapped | hipHostRegisterPortable);
      err != hipSuccess) {
    munmap(p, len);
    return Fail(error_msg, std::string(what) + " (hipHostRegister)", err);
  }
  *host = static_cast<char*>(p);
  *mapped = len;
  return true;
}

void ExpertMailbox::Free(Mode mode, char** host, std::size_t* mapped) {
  if (*host == nullptr)
    return;
  if (mode == Mode::kHipPinned) {
    (void)hipHostFree(*host);
  } else {
    (void)hipHostUnregister(*host);
    munmap(*host, *mapped);
  }
  *host = nullptr;
  *mapped = 0;
}

std::unique_ptr<ExpertMailbox> ExpertMailbox::Create(
    const ExpertMailboxLayout& layout, Mode mode, std::string* error_msg) {
  std::unique_ptr<ExpertMailbox> m(new ExpertMailbox());
  m->mode_ = mode;
  m->layout_ = layout;
  if (!Alloc(mode, layout.total_bytes, &m->host_, &m->size_, error_msg,
             "pinned exchange memory"))
    return nullptr;
  std::memset(m->host_, 0, layout.total_bytes);
  return m;
}

ExpertMailbox::~ExpertMailbox() { Release(); }

void ExpertMailbox::Release() {
  Free(mode_, &wide_host_, &wide_size_);
  Free(mode_, &host_, &size_);
}

bool ExpertMailbox::EnableWide(std::uint32_t rows, std::uint32_t hot,
                               std::string* error_msg) {
  if (rows == 0 || wide_host_ != nullptr)
    return true;
  const ExpertWideLayout wl =
      ExpertWideLayout::Compute(rows, layout_.used, layout_.hidden, hot);
  if (!Alloc(mode_, wl.total_bytes, &wide_host_, &wide_size_, error_msg,
             "wide exchange memory"))
    return false;
  wide_layout_ = wl;
  std::memset(wide_host_, 0, wl.in_bytes);
  return true;
}

void* ExpertMailbox::DevicePointer(int device, const void* host_ptr) const {
  DeviceScope scope(device);
  void* out = nullptr;
  if (hipHostGetDevicePointer(&out, const_cast<void*>(host_ptr), 0) !=
      hipSuccess)
    return nullptr;
  return out;
}

std::uint32_t ExpertMailbox::ResolveFault() const {
  for (std::uint32_t l = 0; l < layout_.layers; ++l) {
    auto* req = requests(l);
    auto* ans = answers(l);
    if (*req != *ans)
      *ans = *req;
  }
  const std::uint32_t stuck = *fault();
  *fault() = 0;
  return stuck;
}

}  // namespace gufo::models::qwen4exp::rocm
