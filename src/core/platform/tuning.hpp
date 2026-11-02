#ifndef GUFO_CORE_PLATFORM_TUNING_HPP_
#define GUFO_CORE_PLATFORM_TUNING_HPP_

// Behaviour changes validated on Windows only.
//
// Each switch is on by default on Windows and off elsewhere, so a Linux build
// runs the code it ran before the Windows port. The switches change timing
// and memory placement only: outputs must be bit-identical either way.
// GUFO_PLATFORM_TUNING overrides the defaults on any platform, which is
// how a switch is tried on Linux or the Linux path is exercised on Windows:
//
//   GUFO_PLATFORM_TUNING=+flush_before_wait,-hot_first_upload
//   GUFO_PLATFORM_TUNING=all        (every switch on)
//   GUFO_PLATFORM_TUNING=none       (every switch off)
//
// Items apply left to right; unknown names are reported once on stderr.

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace gufo::platform {

struct Tuning {
  /// Small host<->device and device<->device copies as kernels instead of
  /// hipMemcpyAsync (a copy-engine hand-off per graph node on Windows).
  bool copy_kernels;
  /// Submit queued launches (hipStreamQuery) before blocking on n-gram rows:
  /// HIP on Windows batches launches until a flush.
  bool flush_before_wait;
  /// Replay the speculative state rollback as one recorded graph per kept
  /// length instead of ~2 launches per recurrent layer.
  bool recorded_rollback;
  /// HC mixer down projection: deeper load prefetch for 2-8 tokens.
  bool hc_down_prefetch;
  /// Upload the weights read in full on every token before the routed
  /// experts, so they get the dedicated carve-out when memory runs short.
  bool hot_first_upload;
};

namespace detail {

#ifdef _WIN32
inline constexpr bool kWindowsDefault = true;
#else
inline constexpr bool kWindowsDefault = false;
#endif

struct TuningField {
  std::string_view name;
  bool Tuning::* member;
};

inline constexpr TuningField kTuningFields[] = {
    {"copy_kernels", &Tuning::copy_kernels},
    {"flush_before_wait", &Tuning::flush_before_wait},
    {"recorded_rollback", &Tuning::recorded_rollback},
    {"hc_down_prefetch", &Tuning::hc_down_prefetch},
    {"hot_first_upload", &Tuning::hot_first_upload},
};

inline Tuning ParseTuning() {
  Tuning tuning{};
  for (const auto& field : kTuningFields)
    tuning.*field.member = kWindowsDefault;
  const char* env = std::getenv("GUFO_PLATFORM_TUNING");
  std::string_view spec = env != nullptr ? env : "";
  while (!spec.empty()) {
    const auto comma = spec.find(',');
    std::string_view item = spec.substr(0, comma);
    spec = comma == std::string_view::npos ? std::string_view{}
                                           : spec.substr(comma + 1);
    while (!item.empty() && item.front() == ' ')
      item.remove_prefix(1);
    while (!item.empty() && item.back() == ' ')
      item.remove_suffix(1);
    if (item.empty())
      continue;
    if (item == "all" || item == "none") {
      for (const auto& field : kTuningFields)
        tuning.*field.member = item == "all";
      continue;
    }
    bool value = true;
    if (item.front() == '+' || item.front() == '-') {
      value = item.front() == '+';
      item.remove_prefix(1);
    }
    bool known = false;
    for (const auto& field : kTuningFields) {
      if (field.name == item) {
        tuning.*field.member = value;
        known = true;
      }
    }
    if (!known) {
      std::fprintf(stderr,
                   "gufo: GUFO_PLATFORM_TUNING: unknown switch '%.*s'\n",
                   static_cast<int>(item.size()), item.data());
    }
  }
  if (env != nullptr) {
    std::fprintf(stderr, "gufo: platform tuning:");
    for (const auto& field : kTuningFields) {
      std::fprintf(stderr, " %s%.*s", tuning.*field.member ? "+" : "-",
                   static_cast<int>(field.name.size()), field.name.data());
    }
    std::fprintf(stderr, "\n");
  }
  return tuning;
}

}  // namespace detail

/// The process-wide switches, read from the environment once.
inline const Tuning& PlatformTuning() {
  static const Tuning tuning = detail::ParseTuning();
  return tuning;
}

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_TUNING_HPP_
