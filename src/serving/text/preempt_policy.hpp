#ifndef GUFO_SERVER_PREEMPT_POLICY_HPP_
#define GUFO_SERVER_PREEMPT_POLICY_HPP_

// Pure decision rules for preempting running requests to NVMe so that waiting
// requests are not starved (docs: gufo-preemption-plan.md, sections 5 and 6).
// Nothing here touches a device, a clock or a thread: every function takes the
// numbers it needs, so the fairness rules can be tested on a fake clock.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <optional>
#include <string>
#include <utility>

namespace gufo::server::preempt {

enum class SizeClass { kSmall, kMedium, kBig };

struct Config {
  // GUFO_PAGED_KV_PREEMPT=1 (server flag --paged-kv-preempt on). Off keeps
  // the scheduler exactly as it was: nothing below runs.
  bool enabled{false};
  // A waiter must have waited this long (small class: small_after_ms) before
  // it may take memory from a running request.
  double after_ms{8000};
  double small_after_ms{2000};
  // Class boundaries in tokens to reserve (prompt plus token budget).
  std::size_t small_tokens{16384};
  std::size_t medium_tokens{98304};
  // One priority point per aging_ms of waiting, for every waiting request.
  double aging_ms{2000};
  // A waiter outranks a victim only by more than this (no ping-pong).
  double margin{30};
  // run_priority = base_class + progress_weight * progress.
  double progress_weight{150};
  // Added once to a preempted request; plus 2 points per aging_ms paused.
  double stall_flat{200};
  // Immunity.
  std::size_t max_preemptions{2};
  double max_paused_ms{90000};
  double immune_grace_ms{30000};
  double finish_soon_ms{10000};
  // Rate limits.
  std::size_t max_per_min{6};
  std::size_t max_victims_per_waiter{2};
  // Swap (out plus back in) must cost less than this share of the wait it
  // saves.
  double max_swap_cost_vs_wait{0.5};
  // Storage speed before the first real spill and restore: err toward not
  // preempting.
  double assumed_gibps{0.5};
  // Resident KV per token before one is measured (learned from real spills).
  double assumed_bytes_per_token{28.0 * 1024.0};
  // Memory-wait limit per class, replacing the single global limit.
  double wait_small_ms{120000};
  double wait_medium_ms{600000};
  double wait_big_ms{3600000};
  // Take only the memory a waiter needs from a victim, as its tail KV pages
  // written to disk, instead of suspending the whole request
  // (GUFO_PAGED_KV_PREEMPT_PARTIAL=1; off by default). Needs --cache-disk.
  bool partial{false};
  // A partial swap this close to the whole request is not worth the distinction.
  double partial_max_share{0.8};
  // Spill-area budgets; 0 disables preemption (max_spill_gib), negative
  // write cap = unlimited.
  double max_spill_gib{-1};
  double max_write_gib_per_day{-1};

  [[nodiscard]] static Config FromEnvironment();
};

namespace detail {
inline std::optional<double> Env(const char* name) {
  if (const char* value = std::getenv(name)) {
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (end != value && parsed >= 0)
      return parsed;
  }
  return std::nullopt;
}
inline void Set(const char* name, double& field) {
  if (const auto value = Env(name))
    field = *value;
}
inline void Set(const char* name, std::size_t& field) {
  if (const auto value = Env(name))
    field = static_cast<std::size_t>(*value);
}
}  // namespace detail

inline Config Config::FromEnvironment() {
  Config c;
  if (const char* on = std::getenv("GUFO_PAGED_KV_PREEMPT"))
    c.enabled = std::string(on) == "1" || std::string(on) == "on" ||
                std::string(on) == "true";
  detail::Set("GUFO_PAGED_KV_PREEMPT_AFTER_MS", c.after_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_SMALL_AFTER_MS", c.small_after_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_SMALL_TOKENS", c.small_tokens);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MEDIUM_TOKENS", c.medium_tokens);
  detail::Set("GUFO_PAGED_KV_PREEMPT_AGING_MS", c.aging_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MARGIN", c.margin);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MAX_PER_SESSION", c.max_preemptions);
  if (const auto seconds = detail::Env("GUFO_PAGED_KV_PREEMPT_MAX_PAUSED_S"))
    c.max_paused_ms = *seconds * 1000.0;
  detail::Set("GUFO_PAGED_KV_PREEMPT_IMMUNE_GRACE_MS", c.immune_grace_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_FINISH_SOON_MS", c.finish_soon_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MAX_PER_MIN", c.max_per_min);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MAX_VICTIMS", c.max_victims_per_waiter);
  detail::Set("GUFO_PAGED_KV_PREEMPT_ASSUMED_GIBPS", c.assumed_gibps);
  detail::Set("GUFO_PAGED_KV_PREEMPT_WAIT_SMALL_MS", c.wait_small_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_WAIT_MEDIUM_MS", c.wait_medium_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_WAIT_BIG_MS", c.wait_big_ms);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MAX_SPILL_GIB", c.max_spill_gib);
  detail::Set("GUFO_PAGED_KV_PREEMPT_MAX_WRITE_GIB_PER_DAY",
              c.max_write_gib_per_day);
  detail::Set("GUFO_PAGED_KV_PREEMPT_PARTIAL_MAX_SHARE", c.partial_max_share);
  if (const char* partial = std::getenv("GUFO_PAGED_KV_PREEMPT_PARTIAL"))
    c.partial = std::string(partial) == "1" || std::string(partial) == "on" ||
                std::string(partial) == "true";
  if (c.max_spill_gib == 0)
    c.enabled = false;
  return c;
}

[[nodiscard]] inline SizeClass Classify(const Config& c, std::size_t tokens) {
  if (tokens < c.small_tokens)
    return SizeClass::kSmall;
  if (tokens < c.medium_tokens)
    return SizeClass::kMedium;
  return SizeClass::kBig;
}

[[nodiscard]] inline double BasePriority(SizeClass k) {
  switch (k) {
    case SizeClass::kSmall:
      return 100;
    case SizeClass::kMedium:
      return 50;
    case SizeClass::kBig:
      return 0;
  }
  return 0;
}

[[nodiscard]] inline double WaitLimitMs(const Config& c, SizeClass k) {
  switch (k) {
    case SizeClass::kSmall:
      return c.wait_small_ms;
    case SizeClass::kMedium:
      return c.wait_medium_ms;
    case SizeClass::kBig:
      return c.wait_big_ms;
  }
  return c.wait_big_ms;
}

// Priority of a request that is not running (waiting for memory) and only
// rises while it waits: no request can be overtaken forever.
[[nodiscard]] inline double WaiterPriority(const Config& c, SizeClass k,
                                           double waited_ms) {
  return BasePriority(k) + waited_ms / c.aging_ms;
}

// A preempted request outranks new arrivals of its class and soon all of them.
[[nodiscard]] inline double PreemptedPriority(const Config& c, SizeClass k,
                                              double waited_ms,
                                              double paused_ms) {
  return WaiterPriority(c, k, waited_ms) + c.stall_flat +
         paused_ms / c.aging_ms * 2.0;
}

// A session at 90% is protected by value, not only by an explicit rule.
[[nodiscard]] inline double RunningPriority(const Config& c, SizeClass k,
                                            double progress) {
  return BasePriority(k) + c.progress_weight * std::clamp(progress, 0.0, 1.0);
}

// What the policy knows about one running request.
struct Runner {
  std::uint64_t id{};
  SizeClass size_class{SizeClass::kBig};
  double progress{0};  // fraction of prompt plus token budget done
  std::size_t preempt_count{0};
  double paused_total_ms{0};
  std::optional<double> since_restore_ms;  // unset: never restored
  double remaining_ms{1e18};               // estimated time to finish
  double freed_gib{0};                     // device memory a suspend returns
  double swap_ms{0};                       // out plus back in, estimated
  bool safe_point{false};
  bool only_running{false};
};

[[nodiscard]] inline bool Immune(const Config& c, const Runner& r) {
  return r.preempt_count >= c.max_preemptions ||
         r.paused_total_ms >= c.max_paused_ms ||
         (r.since_restore_ms && *r.since_restore_ms < c.immune_grace_ms) ||
         r.remaining_ms < c.finish_soon_ms;
}

// The waiter may take this runner's memory.
[[nodiscard]] inline bool Eligible(const Config& c, double waiter_priority,
                                   const Runner& r) {
  // A lone runner is eligible too: the waiter outranks it, and its memory is
  // what the waiter needs (never preempt merely to leave the device idle is
  // guaranteed by the waiter-priority test below).
  if (!r.safe_point || Immune(c, r))
    return false;
  return waiter_priority >
         RunningPriority(c, r.size_class, r.progress) + c.margin;
}

// Lower is cheaper. The last three terms spread preemption over sessions
// instead of hammering the largest one.
[[nodiscard]] inline double Cost(const Config& c, const Runner& r) {
  (void)c;
  const double per_gib = r.swap_ms / std::max(r.freed_gib, 1e-3);
  return per_gib + 40.0 * static_cast<double>(r.preempt_count) +
         0.5 * (r.paused_total_ms / 1000.0) + 100.0 * r.progress;
}

// Swap (out plus in) must cost less than a share of the wait it saves.
[[nodiscard]] inline bool WorthIt(const Config& c, double swap_ms,
                                  double expected_wait_ms) {
  return swap_ms < c.max_swap_cost_vs_wait * expected_wait_ms;
}

// Whether the head waiter has waited long enough to preempt anyone.
[[nodiscard]] inline bool WaitedEnough(const Config& c, SizeClass k,
                                       double waited_ms) {
  return waited_ms >= c.after_ms ||
         (k == SizeClass::kSmall && waited_ms >= c.small_after_ms);
}

// Picks the cheapest eligible victim; nullopt when none qualifies.
template <typename Range>
[[nodiscard]] std::optional<std::size_t> ChooseVictim(const Config& c,
                                                      double waiter_priority,
                                                      const Range& runners) {
  std::optional<std::size_t> best;
  double best_cost = 0;
  std::size_t index = 0;
  for (const Runner& r : runners) {
    if (Eligible(c, waiter_priority, r)) {
      const double cost = Cost(c, r);
      if (!best || cost < best_cost ||
          (cost == best_cost &&
           r.progress < std::begin(runners)[*best].progress)) {
        best = index;
        best_cost = cost;
      }
    }
    ++index;
  }
  return best;
}

// Exponentially weighted spill and restore speed (GiB/s), learned from the
// server's own spills; large and small payloads separately (small ones are
// latency-bound).
class StorageEstimate {
public:
  explicit StorageEstimate(double assumed_gibps)
      : write_{assumed_gibps, assumed_gibps},
        read_{assumed_gibps, assumed_gibps} {}
  void ObserveWrite(double bytes, double ms) { Observe(write_, bytes, ms); }
  void ObserveRead(double bytes, double ms) { Observe(read_, bytes, ms); }
  [[nodiscard]] double WriteMs(double bytes) const {
    return bytes / kGiB / Pick(write_, bytes) * 1000.0;
  }
  [[nodiscard]] double ReadMs(double bytes) const {
    return bytes / kGiB / Pick(read_, bytes) * 1000.0;
  }
  [[nodiscard]] double write_gibps_large() const { return write_.large; }
  [[nodiscard]] double read_gibps_large() const { return read_.large; }

private:
  static constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  struct Speed {
    double large;
    double small;
  };
  static const double& Pick(const Speed& s, double bytes) {
    return bytes > kGiB ? s.large : s.small;
  }
  static void Observe(Speed& s, double bytes, double ms) {
    if (bytes <= 0 || ms <= 0)
      return;
    const double gibps = bytes / kGiB / (ms / 1000.0);
    double& slot = bytes > kGiB ? s.large : s.small;
    slot = 0.7 * slot + 0.3 * gibps;
  }
  Speed write_;
  Speed read_;
};

// Learned resident bytes per token (device memory freed per token suspended).
class BytesPerToken {
public:
  explicit BytesPerToken(double assumed) : value_(assumed) {}
  void Observe(double bytes, std::size_t tokens) {
    if (bytes > 0 && tokens > 0)
      value_ = 0.7 * value_ + 0.3 * (bytes / static_cast<double>(tokens));
  }
  [[nodiscard]] double value() const { return value_; }

private:
  double value_;
};

// At most `limit` events in any sliding 60 s window.
class RateWindow {
public:
  explicit RateWindow(std::size_t limit) : limit_(limit) {}
  [[nodiscard]] bool Allow(double now_ms) {
    while (!events_.empty() && now_ms - events_.front() >= 60000.0)
      events_.pop_front();
    return events_.size() < limit_;
  }
  void Record(double now_ms) { events_.push_back(now_ms); }

private:
  std::size_t limit_;
  std::deque<double> events_;
};

// Bytes written by preemption in the last 24 hours (wear budget). A negative
// limit is unlimited.
class DailyWriteBudget {
public:
  explicit DailyWriteBudget(double limit_gib) : limit_(limit_gib) {}
  [[nodiscard]] bool Allow(double now_ms, double bytes) {
    if (limit_ < 0)
      return true;
    while (!events_.empty() && now_ms - events_.front().first >= 86400000.0) {
      total_ -= events_.front().second;
      events_.pop_front();
    }
    return (total_ + bytes) / (1024.0 * 1024.0 * 1024.0) <= limit_;
  }
  void Record(double now_ms, double bytes) {
    events_.emplace_back(now_ms, bytes);
    total_ += bytes;
  }

private:
  double limit_;
  double total_{0};
  std::deque<std::pair<double, double>> events_;
};

}  // namespace gufo::server::preempt

#endif  // GUFO_SERVER_PREEMPT_POLICY_HPP_
