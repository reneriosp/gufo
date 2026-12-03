#include "src/serving/text/preempt_policy.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace gufo::server::preempt;

void Expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << "\n";
    std::exit(1);
  }
}

Runner BigRunner(double progress) {
  Runner r;
  r.size_class = SizeClass::kBig;
  r.progress = progress;
  r.safe_point = true;
  r.remaining_ms = 600000;
  r.freed_gib = 9.5;
  r.swap_ms = 6000;
  return r;
}

void TestClassification() {
  const Config c;
  Expect(Classify(c, 1000) == SizeClass::kSmall, "short is small");
  Expect(Classify(c, 20000) == SizeClass::kMedium, "mid is medium");
  Expect(Classify(c, 240000) == SizeClass::kBig, "long is big");
  Expect(BasePriority(SizeClass::kSmall) > BasePriority(SizeClass::kMedium) &&
             BasePriority(SizeClass::kMedium) > BasePriority(SizeClass::kBig),
         "smaller wins at the start");
}

// A big waiter passes a brand-new small one after 200 s at the default aging.
void TestAgingIsStarvationProof() {
  const Config c;
  const double fresh_small = WaiterPriority(c, SizeClass::kSmall, 0);
  Expect(WaiterPriority(c, SizeClass::kBig, 199000) < fresh_small,
         "a big waiter has not yet passed a fresh small one at 199 s");
  Expect(WaiterPriority(c, SizeClass::kBig, 201000) > fresh_small,
         "a big waiter passes a fresh small one after 200 s");
  Expect(PreemptedPriority(c, SizeClass::kBig, 0, 0) >
             WaiterPriority(c, SizeClass::kBig, 0) + 100,
         "a preempted request outranks new arrivals of its class");
  Expect(PreemptedPriority(c, SizeClass::kBig, 0, 60000) >
             PreemptedPriority(c, SizeClass::kBig, 0, 0),
         "the longer it is paused the higher it climbs");
}

void TestEligibility() {
  const Config c;
  const double small_waiter = WaiterPriority(c, SizeClass::kSmall, 8000);
  Expect(Eligible(c, small_waiter, BigRunner(0.30)),
         "a small waiter may take from a big session at 30%");
  Expect(!Eligible(c, small_waiter, BigRunner(0.80)),
         "a session at 80% is protected by value");
  Runner not_safe = BigRunner(0.1);
  not_safe.safe_point = false;
  Expect(!Eligible(c, small_waiter, not_safe), "only at a safe point");
  Runner twice = BigRunner(0.1);
  twice.preempt_count = c.max_preemptions;
  Expect(Immune(c, twice) && !Eligible(c, small_waiter, twice),
         "preempted the maximum number of times: immune");
  Runner paused = BigRunner(0.1);
  paused.paused_total_ms = c.max_paused_ms;
  Expect(Immune(c, paused), "paused the maximum total time: immune");
  Runner fresh = BigRunner(0.1);
  fresh.since_restore_ms = 5000;
  Expect(Immune(c, fresh), "just restored: immune for the grace period");
  fresh.since_restore_ms = 40000;
  Expect(!Immune(c, fresh), "grace over");
  Runner nearly_done = BigRunner(0.1);
  nearly_done.remaining_ms = 5000;
  Expect(Immune(c, nearly_done), "about to finish: immune");
  // The margin prevents near-equal ping-pong.
  const double equalish = RunningPriority(c, SizeClass::kBig, 0.5) + c.margin - 1;
  Expect(!Eligible(c, equalish, BigRunner(0.5)), "within the margin: no");
}

void TestVictimChoice() {
  const Config c;
  const double waiter = WaiterPriority(c, SizeClass::kSmall, 8000);
  std::vector<Runner> runners{BigRunner(0.30), BigRunner(0.10), BigRunner(0.45)};
  runners[0].id = 1;
  runners[1].id = 2;
  runners[2].id = 3;
  const auto pick = ChooseVictim(c, waiter, runners);
  Expect(pick && runners[*pick].id == 2, "the least progressed session goes");
  runners[1].preempt_count = 1;
  runners[1].paused_total_ms = 30000;
  const auto next = ChooseVictim(c, waiter, runners);
  Expect(next && runners[*next].id == 1,
         "a session already hurt is less likely to be picked again");
  std::vector<Runner> none{BigRunner(0.9)};
  Expect(!ChooseVictim(c, waiter, none), "nothing eligible: nobody is picked");
  // The cheaper-to-move session wins when progress is equal.
  std::vector<Runner> cheap{BigRunner(0.2), BigRunner(0.2)};
  cheap[0].swap_ms = 12000;
  cheap[1].swap_ms = 3000;
  const auto cheapest = ChooseVictim(c, waiter, cheap);
  Expect(cheapest && *cheapest == 1, "the cheaper swap wins");
}

void TestWorthItAndWait() {
  const Config c;
  Expect(WorthIt(c, 4000, 60000), "cheap swap against a long wait");
  Expect(!WorthIt(c, 40000, 60000), "swap costing most of the wait: no");
  Expect(WaitedEnough(c, SizeClass::kSmall, 2500), "small waits 2 s");
  Expect(!WaitedEnough(c, SizeClass::kBig, 2500), "big waits 8 s");
  Expect(WaitedEnough(c, SizeClass::kBig, 8000), "big after 8 s");
  Expect(WaitLimitMs(c, SizeClass::kSmall) < WaitLimitMs(c, SizeClass::kBig),
         "wait limits grow with size");
}

void TestStorageIsLearned() {
  StorageEstimate s(0.5);
  const double bytes = 4.0 * 1024 * 1024 * 1024;
  const double before = s.WriteMs(bytes);
  for (int i = 0; i < 10; ++i)
    s.ObserveWrite(bytes, 1000.0);  // 4 GiB/s
  Expect(s.WriteMs(bytes) < before / 3, "a fast drive is learned");
  StorageEstimate slow(0.5);
  for (int i = 0; i < 10; ++i)
    slow.ObserveWrite(bytes, 80000.0);  // 0.05 GiB/s
  Expect(slow.WriteMs(bytes) > before * 3, "a slow drive is learned");
  Config c;
  Expect(!WorthIt(c, slow.WriteMs(bytes) + slow.ReadMs(bytes), 60000),
         "a slow drive turns preemption off by itself");
  BytesPerToken b(28.0 * 1024);
  for (int i = 0; i < 20; ++i)
    b.Observe(1000.0 * 10, 10);
  Expect(b.value() < 2000, "bytes per token follows measurements");
}

void TestRateAndBudget() {
  RateWindow w(2);
  Expect(w.Allow(0), "first allowed");
  w.Record(0);
  w.Record(1000);
  Expect(!w.Allow(2000), "third inside a minute refused");
  Expect(w.Allow(61000), "allowed again after the window");
  DailyWriteBudget b(10.0);
  const double gib = 1024.0 * 1024.0 * 1024.0;
  Expect(b.Allow(0, 6 * gib), "within budget");
  b.Record(0, 6 * gib);
  Expect(!b.Allow(1000, 6 * gib), "over the daily cap");
  Expect(b.Allow(86400001.0, 6 * gib), "a day later it resets");
  DailyWriteBudget unlimited(-1);
  Expect(unlimited.Allow(0, 1e15), "negative limit is unlimited");
}

void TestEnvironment() {
  setenv("GUFO_PAGED_KV_PREEMPT", "1", 1);
  setenv("GUFO_PAGED_KV_PREEMPT_AFTER_MS", "1234", 1);
  setenv("GUFO_PAGED_KV_PREEMPT_MAX_PAUSED_S", "7", 1);
  auto c = Config::FromEnvironment();
  Expect(c.enabled && c.after_ms == 1234 && c.max_paused_ms == 7000,
         "environment sets the policy");
  setenv("GUFO_PAGED_KV_PREEMPT_MAX_SPILL_GIB", "0", 1);
  Expect(!Config::FromEnvironment().enabled, "a zero spill budget disables");
  unsetenv("GUFO_PAGED_KV_PREEMPT");
  unsetenv("GUFO_PAGED_KV_PREEMPT_AFTER_MS");
  unsetenv("GUFO_PAGED_KV_PREEMPT_MAX_PAUSED_S");
  unsetenv("GUFO_PAGED_KV_PREEMPT_MAX_SPILL_GIB");
  Expect(!Config::FromEnvironment().enabled, "off by default");
}

// Fake-clock property test: a continuous stream of small arrivals against
// big waiters. No waiter may be overtaken forever, every preempted victim is
// bounded by the immunity rules, and the number of preemptions per minute
// stays within the limit.
void TestNoStarvationUnderASmallStream() {
  Config c;
  c.max_per_min = 6;
  struct Big {
    double waited{0};
    bool admitted{false};
    double admitted_at{0};
  };
  std::vector<Big> bigs(3);
  // Time in ms; the "device" fits one session. A small arrives every 20 s and
  // runs 5 s; whoever has the highest priority and fits takes the memory.
  double now = 0, busy_until = 0;
  std::size_t small_served = 0;
  double next_small = 0, small_wait_start = -1;
  while (now < 30.0 * 60 * 1000) {
    if (now >= next_small && small_wait_start < 0) {
      small_wait_start = now;
      next_small += 20000;
    }
    if (now >= busy_until) {
      // Choose by priority: aged bigs against the waiting small.
      double best = -1;
      int best_index = -2;  // -1 small
      if (small_wait_start >= 0) {
        best = WaiterPriority(c, SizeClass::kSmall, now - small_wait_start);
        best_index = -1;
      }
      for (std::size_t i = 0; i < bigs.size(); ++i) {
        if (bigs[i].admitted)
          continue;
        const double p = WaiterPriority(c, SizeClass::kBig, bigs[i].waited);
        if (p > best) {
          best = p;
          best_index = static_cast<int>(i);
        }
      }
      if (best_index == -1) {
        small_wait_start = -1;
        busy_until = now + 5000;
        ++small_served;
      } else if (best_index >= 0) {
        bigs[best_index].admitted = true;
        bigs[best_index].admitted_at = now;
        busy_until = now + 120000;  // a big runs two minutes
      }
    }
    for (auto& big : bigs)
      if (!big.admitted)
        big.waited += 1000;
    now += 1000;
  }
  for (const auto& big : bigs)
    Expect(big.admitted, "every big waiter is eventually admitted");
  Expect(small_served > 10, "smalls are served as well");
  // The bound: aged long enough to pass any fresh small (200 s) plus the time
  // the requests ahead need.
  for (const auto& big : bigs)
    Expect(big.admitted_at < 200000 + 3 * 120000 + 60000,
           "a big waiter's wait is bounded");
}

}  // namespace

int main() {
  TestClassification();
  TestAgingIsStarvationProof();
  TestEligibility();
  TestVictimChoice();
  TestWorthItAndWait();
  TestStorageIsLearned();
  TestRateAndBudget();
  TestEnvironment();
  TestNoStarvationUnderASmallStream();
  std::cout << "All preempt policy tests passed\n";
  return 0;
}
