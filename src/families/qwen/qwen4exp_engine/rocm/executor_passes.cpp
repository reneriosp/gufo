#include <gufo/ext/platform/tuning.hpp>
#include "src/families/qwen/qwen4exp_engine/rocm/kv_format.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/cuda_stage.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/stage_observer.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's passes: running and capturing a forward pass, rollback,
// snapshots and the MTP verification passes.

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& pass, std::string* error_msg,
                   bool synchronize) const {
  // Every pass (and so every capture) ends with its weight prefetches joined.
  const auto body = [&] {
    struct Join {
      const Executor* executor;
      ~Join() { executor->JoinPrefetch(); }
    } join{this};
    return pass();
  };
  if (helper_pass_.rows == 0 || !helper_)
    return RunImpl(session, key, graph, body, error_msg, synchronize);
  static const bool trace = std::getenv("GUFO_EXPERT_TRACE") != nullptr;
  if (trace)
    std::fprintf(
        stderr,
        "[expert-trace] run key=%llx graph=%d sync=%d rows=%u [%u,%u)\n",
        static_cast<unsigned long long>(key), graph, synchronize,
        helper_pass_.rows, helper_pass_.lo, helper_pass_.hi);
  const bool ok = RunImpl(session, key, graph, body, error_msg, synchronize);
  if (!ok) {
    // Whatever the helper was waiting for may never come: let its spins
    // time out and clear what is pending.
    (void)hipStreamSynchronize(stream_);
    std::string ignored;
    (void)helper_->Synchronize(&ignored);
    (void)helper_->CheckFault(&ignored);
    return false;
  }
  if (!synchronize)
    return true;
  const bool healthy =
      helper_->Synchronize(error_msg) && helper_->CheckFault(error_msg);
  if (healthy && !helper_pass_.wide)
    helper_->NotePass();
  return healthy;
}

bool Executor::RunImpl(Session& session, std::uint64_t key, bool graph,
                       const std::function<bool()>& body,
                       std::string* error_msg, bool synchronize) const {
  // The helper's side of this execution of the pass starts before it.
  const auto helper_go = [&]() -> bool {
    return helper_pass_.rows == 0 || !helper_ || helper_pass_.wide ||
           helper_->Launch(helper_pass_.rows, helper_pass_.lo, helper_pass_.hi,
                           error_msg);
  };
  // Graphs hold their executor's scratch addresses: a session shared by two
  // executors keeps one set per executor.
  key |= std::uint64_t{executor_id_} << 58;
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  // GUFO_NO_GRAPHS=1 runs every pass eagerly: the launch-timing shim
  // (tools/kprof) needs plain launches to time them one by one.
  static const bool no_graphs = std::getenv("GUFO_NO_GRAPHS") != nullptr;
  if (graph && !no_graphs && session.warmed_.contains(key)) {
    hipGraphExec_t exec = nullptr;
    bool enqueued = false;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      exec = it->second;
    } else {
      // A warmed target shape may need its first graph or a replacement
      // after rollback storage was released. Queue this pass first, then
      // record identical commands while the GPU executes it. Short prefix
      // and draft graphs keep their existing route. No second pass is launched.
      if (synchronize && (key & (std::uint64_t{1} << 40)) == 0) {
        auto dispatch = DispatchState();
        const auto before = SavedDispatch();
        if (!helper_go() || !body())
          return false;
        // Producer readiness and alternating scratch addresses must match
        // the executed pass when the graph records its kernel arguments.
        dispatch = before;
        enqueued = true;
      }
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      // They must not touch these streams: an operation on a stream joined
      // to the capture fails the capture as "unjoined work" and leaves both
      // streams capturing, failing every later pass.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      // Overlapped launches verify that their side stream joined this
      // capture (see Moe). An exception must end the HIP capture too, not
      // merely clear our flag, or subsequent requests inherit a live capture.
      struct CaptureScope {
        const Executor* executor;
        hipStream_t origin;
        bool active{true};
        ~CaptureScope() {
          executor->capturing_ = false;
          if (active) {
            hipGraph_t abandoned = nullptr;
            (void)hipStreamEndCapture(origin, &abandoned);
            if (abandoned != nullptr)
              (void)hipGraphDestroy(abandoned);
          }
        }
      } capture_scope{this, stream_};
      capturing_ = true;
      const bool ok = body();
      capturing_ = false;
      const auto capture_status =
          hipStreamEndCapture(capture_scope.origin, &captured);
      capture_scope.active = false;
      if (!Check(capture_status, "graph capture end", error_msg) || !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        return false;
      }
      const bool instantiated =
          Check(hipGraphInstantiate(&exec, captured, nullptr, nullptr, 0),
                "graph instantiate", error_msg);
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      session.graphs_.emplace(key, exec);
    }
    if (!enqueued && (!helper_go() || !Check(hipGraphLaunch(exec, stream_),
                                             "graph launch", error_msg))) {
      return false;
    }
  } else {
    if (!helper_go() || !body()) {
      return false;
    }
    session.warmed_.insert(key);
  }
  return !synchronize ||
         Check(hipStreamSynchronize(stream_), "forward", error_msg);
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg,
                       std::span<PrefillCheckpoint* const> checkpoints,
                       std::span<const std::int32_t> next) const {
  ScopedDevice device_scope(device());
  if (back_ == nullptr)
    return ForwardStage(session, tokens, n_logits, logits, mode, error_msg,
                        checkpoints, next);
  if (tokens.size() > options_.max_batch && checkpoints.empty() &&
      mode == ForwardMode::kPrefill && tokens.size() <= max_batch())
    return ForwardPipelined(session, tokens, n_logits, logits, error_msg, next);
  // A prompt chunk through the CUDA stage: cut it into parts so the front,
  // the stage and the back work on different parts at the same time.
  if (cuda_stage_ && stage_part_rows_ != 0 && tokens.size() > stage_part_rows_ &&
      tokens.size() >= 192 && checkpoints.empty() &&
      mode == ForwardMode::kPrefill && tokens.size() <= max_batch() &&
      session.back_ != nullptr)
    return ForwardPipelined(session, tokens, n_logits, logits, error_msg, next);
  if (!checkpoints.empty() || session.back_ == nullptr) {
    AssignError(error_msg,
                "prefill checkpoints are not available when the "
                "layers are split across two devices");
    return false;
  }
  // The front layers end by writing the residual rows to the back's pinned
  // input buffer and draining their stream; the back layers read them next.
  // GUFO_SPLIT_PROFILE=1 prints the mean time of each half of a decode-sized
  // pass (host wall time, both halves end by draining their stream).
  static const bool profile = std::getenv("GUFO_SPLIT_PROFILE") != nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  if (!ForwardStage(session, tokens, n_logits, logits, mode, error_msg,
                    checkpoints, next))
    return false;
  if (cuda_stage_ &&
      !RunCudaStage(session, static_cast<std::uint32_t>(tokens.size()), mode,
                    mode == ForwardMode::kPrefill ? res_out_prefill_
                                                  : res_out_host_,
                    error_msg))
    return false;
  const auto t1 = std::chrono::steady_clock::now();
  Executor* back = mode == ForwardMode::kPrefill ? PrefillBack() : back_;
  // Prefill passes hand rows over through buffer 0, decode through buffer 2.
  if (mode == ForwardMode::kPrefill)
    back->res_in_host_ = split_res_[0];
  const bool ok = back->Forward(*session.back_, tokens, n_logits, logits, mode,
                                error_msg, checkpoints, next);
  if (back == back_)
    back_->res_in_host_ = split_res_[2];
  if (profile && tokens.size() >= 1000) {
    const auto t2 = std::chrono::steady_clock::now();
    std::fprintf(
        stderr,
        "[split-profile] prefill %zu rows: front %.0f ms, back %.0f ms\n",
        tokens.size(),
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  if (profile && tokens.size() <= 8) {
    static double front_us = 0, back_us = 0;
    static unsigned count = 0;
    const auto t2 = std::chrono::steady_clock::now();
    front_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    back_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    if (++count % 200 == 0) {
      std::fprintf(stderr,
                   "[split-profile] %u passes: front %.0f us, back %.0f us "
                   "(rows %zu)\n",
                   count, front_us / 200, back_us / 200, tokens.size());
      front_us = back_us = 0;
    }
  }
  return ok;
}

/// A prefill of more rows than one pass holds, on a layer split: the rows run
/// as passes of at most max_batch rows. The front half of each pass runs on
/// this thread while a worker runs the back half of the previous one, so the
/// two devices work at the same time; the passes and the draft catch-up
/// between them are exactly what the engine does between chunks.
bool Executor::ForwardPipelined(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::uint32_t n_logits, float* logits,
                                std::string* error_msg,
                                std::span<const std::int32_t> next) const {
  const auto& c = config();
  Executor* const pb = PrefillBack();
  const std::size_t n = tokens.size();
  const std::size_t limit =
      cuda_stage_ && stage_part_rows_ != 0
          ? std::min<std::size_t>(options_.max_batch, stage_part_rows_)
          : options_.max_batch;
  const std::size_t ratio = std::max<std::uint32_t>(1, c.compress_ratio);
  const std::size_t parts = (n + limit - 1) / limit;
  const std::size_t base = (n / parts + ratio - 1) / ratio * ratio;
  std::vector<std::size_t> first(parts + 1, 0);
  for (std::size_t j = 0; j < parts; ++j)
    first[j + 1] = std::min(n, first[j] + base);
  if (first[parts] != n || n - first[parts - 1] < 96 ||
      session.back_ == nullptr) {
    AssignError(error_msg, "cannot split this prefill into passes");
    return false;
  }
  // The cache hooks run on this thread, once for the whole span; the passes
  // below must not call them from the worker.
  Session& back_session = *session.back_;
  ContinuationHooks* hooks = session.continuation_hooks_;
  if (hooks != nullptr) {
    const auto end = session.position_ + static_cast<std::uint32_t>(n);
    hooks->BeforeWrite(
        false, session.position_, end, session.blocks_,
        end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
    if (back_session.mtp_enabled_) {
      const auto at = back_session.mtp_.position;
      const auto to = at + static_cast<std::uint32_t>(n);
      hooks->BeforeWrite(true, at, to, back_session.mtp_.blocks,
                         to > c.indexer_top_k ? to / c.compress_ratio
                                              : back_session.mtp_.blocks);
    }
  }
  struct HooksOff {
    Session& front;
    Session& back;
    ContinuationHooks* saved;
    HooksOff(Session& f, Session& b)
        : front(f), back(b), saved(f.continuation_hooks_) {
      front.continuation_hooks_ = nullptr;
      back.continuation_hooks_ = nullptr;
    }
    ~HooksOff() {
      front.continuation_hooks_ = saved;
      back.continuation_hooks_ = saved;
    }
  } hooks_off(session, back_session);

  std::mutex mutex;
  std::condition_variable changed;
  std::size_t submitted = 0;  // parts whose front half has finished
  std::size_t staged = 0;     // parts the back half may take (stage done; = submitted without a CUDA stage)
  std::size_t finished = 0;   // parts whose back half has finished
  bool stop = false;
  std::string worker_error;
  std::string stage_error;
  const std::size_t buffers = cuda_stage_ ? 3 : 2;
  const auto start0 = session.position_;
  const auto run_back = [&](std::size_t j) {
    const auto rows = tokens.subspan(first[j], first[j + 1] - first[j]);
    const bool last = j + 1 == parts;
    std::string error;
    pb->res_in_host_ = cuda_stage_ ? PrefillBuffer(j) : split_res_[j & 1];
    const auto following =
        last ? next
             : tokens.subspan(
                   first[j + 1],
                   std::min<std::size_t>(
                       first[j + 2 > parts ? parts : j + 2] - first[j + 1],
                       options_.max_batch));
    bool ok = pb->Forward(back_session, rows, last ? n_logits : 0,
                          last ? logits : nullptr, ForwardMode::kPrefill,
                          &error, {}, following);
    // Between passes the engine feeds the draft block the token that starts
    // the next one, from the hidden row the pass kept.
    if (ok && !last && back_session.mtp_enabled_) {
      const auto kept = static_cast<std::int32_t>(
          std::min<std::size_t>(rows.size(), options_.max_speculative));
      ok = pb->MtpForward(back_session, tokens.subspan(first[j + 1], 1),
                          kept - 1, {.kv_only = true}, &error);
    }
    if (!ok)
      worker_error =
          error.empty() ? "back half of a prefill pass failed" : error;
    return ok;
  };
  std::thread worker([&] {
    for (std::size_t j = 0; j < parts; ++j) {
      {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return staged > j || stop; });
        if (stop)
          break;
      }
      bool ok = false;
      try {
        // The stage's output copy of this part may still be in flight.
      ok = worker_error.empty() &&
           (!cuda_stage_ ||
            cuda_stage_->WaitOutput(static_cast<std::uint32_t>(j % 3)));
      if (!ok && worker_error.empty())
        worker_error = "CUDA layer stage output copy failed";
      ok = ok && run_back(j);
      } catch (const std::exception& e) {
        worker_error = e.what();
      }
      {
        const std::lock_guard lock(mutex);
        if (!ok)
          stop = true;
        finished = j + 1;
      }
      changed.notify_all();
    }
  });
  // The CUDA stage runs the parts' rows in place in their hand-over buffers,
  // in order, on its own thread: while it works on part j the front computes
  // part j + 1 and the back finishes part j - 1.
  std::thread stage_worker;
  // Non-zero once the front half of a part has written its rows (read by the
  // stage between layers, to start that part's upload early).
  std::vector<std::uint32_t> written(parts + 1, 0);
  if (cuda_stage_) {
    stage_worker = std::thread([&] {
      for (std::size_t j = 0; j < parts; ++j) {
        {
          std::unique_lock lock(mutex);
          changed.wait(lock, [&] { return submitted > j || stop; });
          if (stop)
            break;
        }
        bool ok = false;
        std::string error;
        try {
          ok = cuda_stage_->ForwardOverlapped(
              &session, start0 + static_cast<std::uint32_t>(first[j]),
              static_cast<std::uint32_t>(first[j + 1] - first[j]),
              PrefillBuffer(j),
              j + 1 < parts ? PrefillBuffer(j + 1) : nullptr,
              j + 1 < parts
                  ? static_cast<std::uint32_t>(first[j + 2] - first[j + 1])
                  : 0,
              &written[j + 1],
              static_cast<std::uint32_t>(j % 3), &error);
        } catch (const std::exception& e) {
          error = e.what();
        }
        {
          const std::lock_guard lock(mutex);
          if (ok) {
            staged = j + 1;
          } else {
            stop = true;
            if (stage_error.empty())
              stage_error = error.empty() ? "CUDA layer stage failed" : error;
          }
        }
        changed.notify_all();
      }
    });
  }
  const auto join_all = [&] {
    {
      const std::lock_guard lock(mutex);
      stop = true;
    }
    changed.notify_all();
    if (stage_worker.joinable())
      stage_worker.join();
    worker.join();
  };
  bool ok = true;
  for (std::size_t j = 0; j < parts && ok; ++j) {
    {
      // The buffer of part j was last read by part j - buffers' back half.
      std::unique_lock lock(mutex);
      changed.wait(lock, [&] { return finished + buffers > j || stop; });
      if (stop) {
        ok = false;
        break;
      }
    }
    res_out_prefill_ = cuda_stage_ ? PrefillBuffer(j) : split_res_[j & 1];
    const auto rows = tokens.subspan(first[j], first[j + 1] - first[j]);
    const auto following =
        j + 1 == parts
            ? next
            : tokens.subspan(first[j + 1],
                             std::min<std::size_t>(
                                 first[std::min(j + 2, parts)] - first[j + 1],
                                 options_.max_batch));
    try {
      ok = ForwardStage(session, rows, 0, nullptr, ForwardMode::kPrefill,
                        error_msg, {}, following);
    } catch (...) {
      join_all();
      if (cuda_stage_)
        cuda_stage_->Flush();
      res_out_prefill_ = split_res_[0];
      throw;
    }
    {
      const std::lock_guard lock(mutex);
      // (Without a CUDA stage the old behaviour stays: the part is submitted
      // even when its front half failed; the loop ends and sets `stop`.)
      if (ok || !cuda_stage_) {
        __atomic_store_n(&written[j], 1U, __ATOMIC_RELEASE);
        submitted = j + 1;
        if (!cuda_stage_)
          staged = j + 1;
      }
    }
    changed.notify_all();
  }
  {
    std::unique_lock lock(mutex);
    if (!ok)
      stop = true;
    else
      changed.wait(lock, [&] { return finished == parts || stop; });
  }
  changed.notify_all();
  if (stage_worker.joinable())
    stage_worker.join();
  worker.join();
  if (cuda_stage_)
    cuda_stage_->Flush();
  res_out_prefill_ = split_res_[0];
  pb->res_in_host_ = split_res_[0];
  if (ok && (!worker_error.empty() || !stage_error.empty()))
    ok = false;
  if (!stage_error.empty())
    AssignError(error_msg, stage_error);
  else if (!worker_error.empty())
    AssignError(error_msg, worker_error);
  return ok;
}

bool Executor::ForwardStage(Session& session,
                            std::span<const std::int32_t> tokens,
                            std::uint32_t n_logits, float* logits,
                            ForwardMode mode, std::string* error_msg,
                            std::span<PrefillCheckpoint* const> checkpoints,
                            std::span<const std::int32_t> next) const {
  // Only this call's PLE layer, or its first layer hook, may start the
  // prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    bool& deferred;
    ~NextHint() {
      hint = {};
      deferred = false;
    }
  } next_hint{prefetch_next_, prefetch_deferred_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
  const bool speculative = mode == ForwardMode::kVerify;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  for (std::size_t i = 0; i < checkpoints.size(); ++i) {
    const auto* checkpoint = checkpoints[i];
    if (checkpoints.size() > kMaxPassCheckpoints || checkpoint == nullptr ||
        mode != ForwardMode::kPrefill || checkpoint->source != &session ||
        checkpoint->tokens > n ||
        (i != 0 && checkpoint->tokens <= checkpoints[i - 1]->tokens) ||
        checkpoint->state->position_ !=
            session.position_ + checkpoint->tokens) {
      AssignError(error_msg, "prefill checkpoint does not match this pass");
      return false;
    }
  }
  if (n == 0 || n > pass_rows() ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  // A wide pass runs on the wide scratch set; ReleaseWidePasses() leaves it
  // mapped until the pass is done.
  struct WidePassScope {
    const Executor* executor;
    bool wide;
    ~WidePassScope() {
      if (wide) {
        executor->UseScratch(executor->narrow_s_);
        executor->scratch_rows_ = executor->narrow_batch_;
        executor->wide_pass_running_ = false;
      }
    }
  } wide_scope{this, n > narrow_batch_};
  if (wide_scope.wide) {
    wide_pass_running_ = true;
    scratch_rows_ = options_.max_batch;
    UseScratch(wide_s_);
  }
  if (n_logits > n || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (!Shares(session) || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  if (!EnsureKv(session, session.position_ + n,
                session.mtp_enabled_ ? session.mtp_.position + n : 0,
                error_msg))
    return false;
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Failed eager/captured work can still be reading pinned inputs, and the
  // n-gram reader can still be writing pinned rows. Drain both before another
  // request reuses those buffers, and drop the pass's deferred residual, MoE
  // and Q8 state so the next pass does not consume it. Successful forwards
  // already synchronize below and need no additional wait.
  struct PinnedInputGuard {
    const Executor* executor;
    hipStream_t stream;
    NpuGemm* npu;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed) {
        if (executor->ple_pending_)
          (void)executor->WaitPle(nullptr);
        if (npu != nullptr)
          (void)npu->Wait(stream);
        (void)hipStreamSynchronize(stream);
        // The next forward must not reuse this pass's deferred scratch.
        executor->defer_residual_ = false;
        executor->res_deferred_ = false;
        executor->moe_pending_ = false;
        executor->DropReadyQ8();
      }
    }
  } pinned_inputs{this, stream_, model_->npu()};
  npu_ssm_ready_ = false;
  npu_qkv_ready_ = false;
  const bool npu_ok_at_start =
      model_->npu() != nullptr && model_->npu()->Healthy();
  if (npu_ok_at_start)
    NpuInvalidClear(stream_);
  // Start the disk rows before protecting checkpoint rows, which can commit
  // device pages: layer 0 alone cannot hide the whole read.
  if (session.continuation_hooks_) {
    const auto end =
        session.position_ + static_cast<std::uint32_t>(tokens.size());
    session.continuation_hooks_->BeforeWrite(
        false, session.position_, end, session.blocks_,
        end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
  }
  const auto ngram = session.ngram_;
  if (c.ple_layer >= 0 && OwnsPle()) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      return false;
    }
  }
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    // The forward never ran; leave the n-gram window where it was.
    (void)WaitPle(nullptr);
    session.ngram_ = ngram;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  // GUFO_CUDA_STAGE_OBSERVE: an observed pass runs eagerly (its layers hand
  // their residual rows to the shadow stage in between). A shadow that is not
  // at this pass's position first takes over the session's state (before
  // anything below consumes the pending recurrent-state rewrites).
  const bool observed =
      observer_ != nullptr &&
      observer_->Begin(session, start_pos, n, speculative, prefill_phase);
  struct ObserverGuard {
    StageObserver* observer;
    bool done{false};
    ~ObserverGuard() {
      if (observer != nullptr && !done)
        observer->Abort();
    }
  } observer_guard{observed ? observer_.get() : nullptr};
  if (observed && observer_->NeedsResync()) {
    const std::uint32_t from = observer_->ResyncFrom();
    ObserverResync(session, start_pos, session.blocks_, from,
                   c.compress_ratio > 0 ? from / c.compress_ratio : 0);
  }
  // A decode pass rebuilds a pending rollback's recurrent state itself;
  // every decode-sized pass passes the word, so captured graphs read it.
  const bool lazy_gdn = lazy_rollback_ && n <= kVecBatch;
  if ((!lazy_gdn || prefill_phase || !checkpoints.empty()) &&
      !MaterializeGdn(session, error_msg))
    return false;
  if (lazy_gdn && session.rollback_table_ == nullptr &&
      !UploadRollbackTable(session, error_msg))
    return false;
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  control_host_->gdn_keep = session.gdn_pending_.exchange(0);
  // A decode pass leaves its recurrent state as update rows for the next one
  // (GdnChainWords) and stores it only when the chain is full, or when it
  // rebuilt a wide verification's rollback.
  const bool chain = lazy_gdn && !prefill_phase && checkpoints.empty();
  if (chain && session.ring_allocation_ == nullptr &&
      !AllocateGdnRing(session, error_msg))
    return false;
  const bool flush = chain && (session.chain_rows_ + n > kGdnChainRows ||
                               control_host_->gdn_keep != 0);
  control_host_->gdn_chain = {chain ? session.gdn_conv_pending_ : 0,
                              session.chain_start_,
                              chain ? session.chain_rows_ : 0, flush};
  if (chain)
    session.gdn_conv_pending_ = 0;
  struct GdnKeepScope {
    const std::uint32_t*& word;
    const GdnChainWords*& chain;
    ~GdnKeepScope() {
      word = nullptr;
      chain = nullptr;
    }
  } gdn_keep_scope{gdn_keep_, gdn_chain_};
  gdn_keep_ = lazy_gdn ? &session.control_->gdn_keep : nullptr;
  gdn_chain_ = chain ? &session.control_->gdn_chain : nullptr;
  gdn_table_ = session.rollback_table_;
  gdn_layers_ = session.linear_.data();
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  const std::uint32_t pool_grid =
      sparse && complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = !prefill_phase && n <= kVecBatch &&
                     !(observed && observer_->ForceEager()) &&
                     pool_grid <= graph_pool_grid &&
                     session.position_ >= session.VisionLayout().PrefixLength();
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{chain} << 36) |
                            (std::uint64_t{observed} << 38);
  // Expert split: decode-sized passes only; the guard clears it on any exit.
  const bool helper_wide =
      helper_ && prefill_phase && n > kVecBatch && n <= helper_->wide_rows();
  const std::uint32_t helper_rows =
      helper_wide
          ? n
          : (helper_ && !prefill_phase && n <= IExpertHelper::kMaxRows ? n : 0);
  struct HelperPassGuard {
    HelperPass& pass;
    ~HelperPassGuard() { pass = {}; }
  } helper_pass_guard{helper_pass_};
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 && OwnsPle()
          ? static_cast<std::uint32_t>(c.ple_layer)
          : layer_begin();
  if (first_layer > layer_begin()) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                         graph_pool_grid, layer_begin(), first_layer,
                         error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    helper_pass_ = {helper_rows, layer_begin(), first_layer, helper_wide};
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      return false;
    }
  }
  const auto body = [&] {
    if (!ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                     sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                     first_layer, layer_end(), error_msg, checkpoints, graph))
      return false;
    // Front of a split: hand the finished residual rows to the back.
    float* const out = prefill_phase ? res_out_prefill_ : res_out_host_;
    return out == nullptr ||
           CopyPinned(s_.res, out,
                      static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                      hipMemcpyDeviceToHost, stream_, "split residual download",
                      error_msg);
  };
  // The prefix is already queued. Wait once before the suffix so recording
  // its graph can reuse these pinned rows while the eager pass executes.
  if (graph && ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  helper_pass_ = {helper_rows, first_layer, layer_end(), helper_wide};
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (observed) {
    observer_->End(session);
    observer_guard.done = true;
    // The shadow ran this prompt chunk with its own (decode-sized) kernels;
    // from here it continues on this executor's state.
    if (prefill_phase)
      ObserverResync(session, start_pos + n, sparse ? complete : session.blocks_,
                     start_pos, session.blocks_);
  }
  ProfReport(n);
  if (helper_wide) {
    // Whatever nested decode rounds did to helper_pass_, this prefill's
    // layers have all been waited on: report a timeout now.
    if (!(helper_->Synchronize(error_msg) && helper_->CheckFault(error_msg)))
      return false;
  }
  if (npu_ok_at_start && NpuPassFailed(error_msg)) {
    return false;
  }
  if (chain) {
    if (flush) {
      session.chain_start_ =
          (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
      session.chain_rows_ = 0;
    }
    session.chain_rows_ += n;
  }
  session.chain_spec_ = chain && speculative;
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  session.position_ += n;
  if (sparse) {
    session.blocks_ = complete;
  }
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
  }
  pinned_inputs.completed = true;
  return true;
}

std::vector<std::uint32_t> Executor::LayerHookBoundaries(
    std::size_t groups) const {
  const Config& c = config();
  // The pass reads its PLE rows at that layer; until then the table read's
  // pinned buffers belong to it.
  const std::uint32_t first =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  std::vector<std::uint32_t> after;
  for (std::size_t k = 1; k < groups; ++k) {
    const auto layer =
        static_cast<std::uint32_t>(k * c.num_layers / groups) - 1;
    if (layer >= first && layer + 1 < c.num_layers &&
        (after.empty() || after.back() != layer))
      after.push_back(layer);
  }
  return after;
}

bool Executor::RunLayerHook(Session& session, std::string* error_msg) const {
  // The host may read pinned buffers this pass still copies from (the PLE
  // rows), and `between` rewrites them: finish the queued layers first.
  if (!Check(hipStreamSynchronize(stream_), "layer hook sync", error_msg))
    return false;
  // Everything that carries one layer's output into the next: the scratch
  // views and the producer bookkeeping.
  const Scratch base = s_;
  const auto xn_half = xn_half_;
  const auto inject_parts = inject_parts_;
  const auto inject_fused = inject_fused_;
  const auto q8_slot = q8_slot_;
  const auto xn_ready = xn_q8_ready_;
  const auto mixed_ready = mixed_q8_ready_;
  const auto pending = pending_combine_;
  const auto moe_pending = moe_pending_;
  const auto defer = defer_residual_;
  const auto deferred = res_deferred_;
  const auto shexp_half = shexp_half_ready_;
  const auto selected = selected_logits_;
  const auto wide_rows = wide_rows_;
  const auto prefetch_next = prefetch_next_;
  // A decode's Forward clears both on return.
  const bool prefetch_deferred = prefetch_deferred_;
  const auto routed_max_rows = routed_max_rows_;
  const auto routed_n_tiles = routed_n_tiles_;
  const auto routed_wide_tiles = routed_wide_tiles_;
  const auto routed_tile_rows = routed_tile_rows_;
  const auto routed_tile_cols = routed_tile_cols_;
  const bool phase = prefill_phase;
  // Decode rows, MTP verification and batched chains included, stay below
  // kHookParkedRows of the shared scratch. Park those rows of the buffers
  // this pass still reads: the residual stream, the inject parts, the wide
  // combine's norm in xn_half/xn_q8t (otherwise xn), and a deferred residual
  // update in block_out/hc_defer_w.
  const Config& c = config();
  constexpr std::size_t kParked = kHookParkedRows;
  struct Parked {
    void* buffer;
    std::size_t bytes;
  };
  std::vector<Parked> parked{
      {s_.res, kParked * c.HcDim() * sizeof(float)},
      {s_.inject,
       kParked * c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float)}};
  if (xn_half) {
    parked.push_back({s_.xn_half, kParked * c.HcDim() * sizeof(__half)});
    parked.push_back({s_.xn_q8t, Q8TiledBytes(kParked, c.HcDim())});
  } else {
    parked.push_back({s_.xn, kParked * c.HcDim() * sizeof(float)});
  }
  if (deferred) {
    parked.push_back({s_.block_out, kParked * c.hidden_size * sizeof(float)});
    parked.push_back({s_.hc_defer_w, kParked * c.hc_count * sizeof(float)});
  }
  if (hook_park_ == nullptr) {
    const std::size_t most =
        kParked * (c.HcDim() * (sizeof(float) + sizeof(__half)) +
                   c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float) +
                   c.hidden_size * sizeof(float) + c.hc_count * sizeof(float)) +
        Q8TiledBytes(kParked, c.HcDim());
    if (!Check(hipMalloc(&hook_park_, most), "layer hook park", error_msg))
      return false;
  }
  auto* at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    if (!Check(hipMemcpyAsync(at, p.buffer, p.bytes, hipMemcpyDeviceToDevice,
                              stream_),
               "layer hook park", error_msg))
      return false;
    at += p.bytes;
  }
  // A pass ends with no deferred work; hand `between` that state. Moving the
  // hook out also keeps a decode inside it from yielding again.
  inject_fused_ = nullptr;
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};
  defer_residual_ = false;
  res_deferred_ = false;
  shexp_half_ready_ = false;
  auto hook = std::move(hook_);
  hook_ = {};
  {
    // Decode entry points other than Forward rely on the decode phase
    // outside any pass; prefill routes would also grow arenas a graph
    // capture forbids.
    PrefillPhase decode_phase(false);
    hook();
  }
  hook_ = std::move(hook);
  prefill_phase = phase;
  UseScratch(base);
  at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    if (!Check(hipMemcpyAsync(p.buffer, at, p.bytes, hipMemcpyDeviceToDevice,
                              stream_),
               "layer hook unpark", error_msg))
      return false;
    at += p.bytes;
  }
  xn_half_ = xn_half;
  inject_parts_ = inject_parts;
  inject_fused_ = inject_fused;
  q8_slot_ = q8_slot;
  xn_q8_ready_ = xn_ready;
  mixed_q8_ready_ = mixed_ready;
  pending_combine_ = pending;
  moe_pending_ = moe_pending;
  defer_residual_ = defer;
  res_deferred_ = deferred;
  shexp_half_ready_ = shexp_half;
  selected_logits_ = selected;
  wide_rows_ = wide_rows;
  prefetch_next_ = prefetch_next;
  routed_max_rows_ = routed_max_rows;
  routed_n_tiles_ = routed_n_tiles;
  routed_wide_tiles_ = routed_wide_tiles;
  routed_tile_rows_ = routed_tile_rows;
  routed_tile_cols_ = routed_tile_cols;
  UseYarn(session);
  prefetch_deferred_ = false;
  if (prefetch_deferred) {
    PrefetchPle(session, prefetch_next_);
    prefetch_next_ = {};
  }
  return true;
}

void Executor::CaptureDflash(
    std::uint32_t il, const float* res, std::uint32_t n, bool wide,
    std::span<PrefillCheckpoint* const> checkpoints) const {
  const auto& layers = options_.dflash2_layers;
  const auto it = std::find(layers.begin(), layers.end(), il);
  if (it == layers.end() || n == 0)
    return;
  DflashFeatures f;
  if (!wide) {
    f = LastDflashFeatures(false);
    f.ranges[0].rows = std::min(n, kWideRows);
  } else {
    // windows ending at each checkpoint and at the pass end, merged
    f.data = dflash_wide_;
    std::array<std::pair<std::uint32_t, std::uint32_t>, kMaxPassCheckpoints + 1>
        w{};
    std::size_t nw = 0;
    for (const auto* c : checkpoints)
      if (nw < kMaxPassCheckpoints && c->tokens <= n)
        w[nw++] = {c->tokens > kDflashPrefillRows
                       ? c->tokens - kDflashPrefillRows
                       : 0U,
                   c->tokens};
    w[nw++] = {n > kDflashPrefillRows ? n - kDflashPrefillRows : 0U, n};
    std::sort(w.begin(), w.begin() + nw);
    std::uint32_t row = 0;
    for (std::size_t i = 0; i < nw; ++i) {
      auto [lo, hi] = w[i];
      if (f.count &&
          lo < f.ranges[f.count - 1].first + f.ranges[f.count - 1].rows) {
        auto& last = f.ranges[f.count - 1];
        const auto end = std::max(last.first + last.rows, hi);
        row += end - (last.first + last.rows);
        last.rows = end - last.first;
        continue;
      }
      f.ranges[f.count++] = {lo, hi - lo, row};
      row += hi - lo;
    }
  }
  for (std::uint32_t i = 0; i < f.count; ++i)
    d2::HcMean(stream_, res, static_cast<int>(f.ranges[i].first),
               static_cast<int>(f.ranges[i].rows),
               (wide ? dflash_wide_ : dflash_small_) +
                   std::size_t{f.ranges[i].row} * d2::kFeat,
               d2::kFeat, static_cast<int>(it - layers.begin()));
  dflash_last_[wide ? 1 : 0] = f;
}

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool sparse,
                           std::uint32_t start_pos, std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           std::string* error_msg,
                           std::span<PrefillCheckpoint* const> checkpoints,
                           bool embeddings_ready) const {
  UseYarn(session);
  const Config& c = config();
  if (first_layer == layer_begin()) {
    if (!CopyPinned(control_host_, session.control_, sizeof(Session::Control),
                    hipMemcpyHostToDevice, stream_, "control upload",
                    error_msg) ||
        !CopyPinned(tokens_host_, s_.tokens, n * sizeof(std::int32_t),
                    hipMemcpyHostToDevice, stream_, "token upload",
                    error_msg)) {
      return false;
    }
    if (layer_begin() == 0) {
      EmbedTokens(model_->token_embd().data,
                  SmallType(model_->token_embd().type), s_.tokens, s_.res, n,
                  c.hidden_size, c.hc_count, stream_);
      // The adapter changes the token rows, not the vision embeddings.
      ProjectEmbeddings(s_.res, n);
      session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                   c.hc_count, stream_);
    } else if (!CopyPinned(
                   res_in_host_, s_.res,
                   static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                   hipMemcpyHostToDevice, stream_, "split residual upload",
                   error_msg)) {
      return false;
    }
  }
  const auto& layers = model_->layers();
  PassCheckpoints pass_rows;
  for (const auto* checkpoint : checkpoints)
    pass_rows.tokens[pass_rows.count++] = checkpoint->tokens;
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  // GUFO_DEBUG_LAYER_ERRORS=1 drains the device after each step of each layer
  // of an eager pass and reports the first step that left an error behind.
  static const bool debug_layers =
      std::getenv("GUFO_DEBUG_LAYER_ERRORS") != nullptr;
  const auto check_step = [&](const char* what, std::uint32_t layer) {
    if (!debug_layers || capturing_)
      return;
    const auto drained = hipDeviceSynchronize();
    const auto last = hipGetLastError();
    if (drained != hipSuccess || last != hipSuccess) {
      int dev = -1;
      (void)hipGetDevice(&dev);
      std::fprintf(stderr,
                   "[layer-debug] layer %u after %s on device %d: %s / %s\n",
                   layer, what, dev, hipGetErrorString(drained),
                   hipGetErrorString(last));
    }
  };
  check_step("embedding", first_layer);
  // GUFO_CUDA_STAGE_OBSERVE: this pass hands residual rows to the CUDA stage.
  const bool observing = observer_ != nullptr && observer_->Observing();
  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer* view = &layers[il];
    if (prompt_layer_hook_ && prefill_phase &&
        !PromptLayer(il, n, &view, error_msg))
      return false;
    const DeviceLayer& l = *view;
    // The layers before the stage's first and at its last end with a plain
    // combine, so the residual is settled when it is read.
    const bool cut = observing && observer_->CutAfter(il);
    if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, speculative, error_msg,
                                 embeddings_ready, checkpoints)) {
      return false;
    }
    // Both stacked SSM projections consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input directly.
    const bool half_only = WidePrefill(n) && n <= options_.max_batch &&
                           l.linear && DenseF16Route(l.ssm_in, n) &&
                           l.ssm_alpha_beta.type == GgmlType::kF16 &&
                           l.ssm_alpha_beta.cols == l.ssm_in.cols;
    // A prepared layer's mixer input was produced (and sent to the NPU) ahead.
    const bool prepared_layer =
        prepared_npu_.valid && prepared_npu_.layer == il;
    mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
    const bool mixed_ok =
        prepared_layer || HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject,
                                n, error_msg, half_only);
    mix_next_ = nullptr;
    if (!mixed_ok)
      return false;
    if (prepared_layer && !FinishPreparedNpu(l, n, error_msg))
      return false;
    // The mixer settled the residual: layer first()'s input rows, and the
    // output rows of layer end() - 1 (copies enqueued here also run when the
    // pass replays from a graph).
    if (observing && (il == observer_->first() || il == observer_->end()))
      (il == observer_->first() ? observer_->CaptureIn(s_.res, n, stream_)
                                : observer_->CaptureOut(s_.res, n, stream_));
    if (observing && observer_->SubLayer(il))
      observer_->CaptureSub(0, s_.mixed, n, c.hidden_size, stream_);
    // The mixer settled the residual (a decode pass's last combine runs in
    // it): the drafter's features of this layer's input.
    if (dflash2())
      CaptureDflash(il, s_.res, n, prefill_phase, checkpoints);
    check_step("mixer input", il);
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile.
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled_ &&
                                il + 1 == c.num_layers && n_logits == 1 &&
                                checkpoints.empty();
    if (l.linear) {
      GdnCheckpoint capture;
      for (const auto* checkpoint : checkpoints) {
        capture.state[capture.count] = checkpoint->state->linear_[il].state;
        capture.history[capture.count] =
            checkpoint->state->linear_[il].conv_state;
        capture.tokens[capture.count++] = checkpoint->tokens;
      }
      if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                           speculative, error_msg, false, true, capture)) {
        return false;
      }
    } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                          &session.control_->position,
                          &session.control_->blocks, start_pos, pool_grid,
                          session.max_context_, sparse, error_msg,
                          last_attention, false, true, pass_rows)) {
      return false;
    }

    if (observing && observer_->SubLayer(il))
      observer_->CaptureSub(1, s_.block_out, n, c.hidden_size, stream_);
    check_step(l.linear ? "linear attention" : "attention", il);
    const float* next_norm =
        il + 1 < c.num_layers
            ? (c.IsPleLayer(il + 1) ? nullptr
                                    : layers[il + 1].hc_attn.norm.f32())
            : nullptr;
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and each checkpoint's frontier row consume the final layer's residual.
    // Keep aligned tiles and at least 96 rows to retain the wide arithmetic.
    const auto needed = std::max(96U, n_logits);
    const auto skipped = prefill_phase && !session.mtp_enabled_ &&
                                 il + 1 == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      defer_residual_ =
          !Projecting() && HelperWideLayer(l, rows, false) < 0 &&
          stages_->MoeDefersEpilogue(StageCtx(&l, rows, error_msg));
      // The wide FFN reads the mix only through its F16 rows (router, routed
      // experts) and tiled Q8 rows (shared expert).
      const bool no_f32 = prefill_phase && defer_residual_ &&
                          rows <= options_.max_batch &&
                          l.router.type == GgmlType::kF16 &&
                          l.shexp_gate.type == GgmlType::kQ8_0 &&
                          l.shexp_up.type == GgmlType::kQ8_0;
      ProjectMixerOutput(il, s_.block_out, rows);
      Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
              &l.hc_ffn);
      mix_next_ = &l.router;
      const bool mixed_ok = HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject,
                                  rows, error_msg, false, no_f32);
      mix_next_ = nullptr;
      if (observing && observer_->SubLayer(il)) {
        observer_->CaptureSub(2, s_.res, rows, c.HcDim(), stream_);
        observer_->CaptureSub(3, s_.mixed, rows, c.hidden_size, stream_);
      }
      // A decode pass's MoE epilogue runs in the next layer's fused mixer
      // when the combine below joins it.
      moe_defer_ok_ = !prefill_phase && next_norm != nullptr &&
                      il + 1 < end_layer && !cut &&
                      FusedMixer(layers[il + 1].hc_attn, rows);
      const bool moe_ok =
          mixed_ok && Moe(l, s_.mixed, s_.block_out, rows, error_msg);
      moe_defer_ok_ = false;
      if (!moe_ok) {
        moe_vec_pending_ = false;
        return false;
      }
      ProjectFfnOutput(il, s_.block_out, rows);
      if (observing && observer_->SubLayer(il)) {
        observer_->CaptureSub(4, s_.block_out, rows, c.hidden_size, stream_);
        observer_->CaptureSub(5, reinterpret_cast<const float*>(s_.ids), rows,
                              c.num_experts_used, stream_);
        observer_->CaptureSub(6, s_.router, rows, c.num_experts + 1, stream_);
        observer_->CaptureSubFlat(7, s_.gate_e, std::size_t{rows} * c.num_experts_used * c.expert_ff, stream_);
        observer_->CaptureSubFlat(8, s_.down_e, std::size_t{rows} * c.num_experts_used * c.hidden_size, stream_);
        observer_->CaptureSubFlat(9, s_.shexp_out, std::size_t{rows} * c.hidden_size, stream_);
      }
      // The next layer's attention mixer follows the MoE epilogue.
      if (il + 1 < end_layer)
        Prefetch(rows, &layers[il + 1].hc_attn.down, kPrefetchMixerBytes);
      // The next layer's mixer follows in this pass (without a PLE step:
      // next_norm is null before a PLE layer).
      check_step("moe", il);
      Combine(s_.res, next_norm, rows, next_inject,
              il + 1 < end_layer && !cut ? &layers[il + 1].hc_attn : nullptr);
      check_step("combine", il);
      return true;
    };
    if (skipped != 0) {
      // Row windows to finish: one ending at each checkpoint frontier (at
      // least 96 rows from a 128-row tile start) and the requested tail.
      std::vector<std::pair<std::uint32_t, std::uint32_t>> windows;
      for (const auto* checkpoint : checkpoints) {
        const auto end = checkpoint->tokens;
        if (end > skipped)
          break;
        windows.emplace_back(end > 96 ? (end - 96) / 128 * 128 : 0U, end);
      }
      windows.emplace_back(skipped, n);
      std::vector<std::pair<std::uint32_t, std::uint32_t>> merged;
      for (const auto& window : windows) {
        if (!merged.empty() && window.first <= merged.back().second)
          merged.back().second = std::max(merged.back().second, window.second);
        else
          merged.push_back(window);
      }
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      const Scratch base = s_;
      for (const auto& [first, end] : merged) {
        if (first == 0) {
          UseScratch(base);
        } else {
          auto rows = RowScratch(base, first);
          rows.inject =
              base.inject + std::size_t{first} * c.hc_count * inject_parts_;
          UseScratch(rows);
        }
        if (!finish(end - first))
          return false;
      }
    } else if (!finish(n)) {
      return false;
    }
    normed = next_norm != nullptr;
    if (observing && observer_->PerLayer())
      observer_->CaptureLayer(il, s_.res, n, stream_);
    if (observing && il + 1 == observer_->end() && il + 1 == c.num_layers)
      observer_->CaptureOut(s_.res, n, stream_, skipped);
    // A pass whose n-gram rows were not prefetched (a prompt's first) waits
    // for the table read at the PLE layer: yield right after it as well.
    if (hook_ && prefill_phase && il + 1 < c.num_layers &&
        (std::ranges::binary_search(hook_layers_, il) ||
         (ple_cold_ && c.IsPleLayer(il))) &&
        !RunLayerHook(session, error_msg))
      return false;
  }
  if (end_layer < c.num_layers) {
    return true;
  }
  for (auto* checkpoint : checkpoints) {
    if (checkpoint->hidden_rows != 0 &&
        !Check(hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                              s_.res + std::size_t{checkpoint->tokens -
                                                   checkpoint->hidden_rows} *
                                           c.HcDim(),
                              std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                                  sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(), false,
               s_.mixed, nullptr, 1, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg) ||
        !Check(hipMemcpyAsync(checkpoint->logits.data(), s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept =
      std::min(!checkpoints.empty() && checkpoints.back()->tokens < n
                   ? n - checkpoints.back()->tokens
                   : n,
               options_.max_speculative);
  if (session.mtp_enabled_ &&
      !CopyFloats(s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                  session.mtp_.target_hidden,
                  static_cast<std::size_t>(kept) * c.HcDim(), stream_,
                  "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // Only the requested tail needs the head's normalization.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    check_step("layers", end_layer);
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg)) {
      return false;
    }
    check_step("head mixer", end_layer);
    if (!Dense(model_->output(), s_.mixed, s_.logits, n_logits, error_msg)) {
      return false;
    }
    check_step("head projection", end_layer);
    if (download_logits &&
        !CopyPinned(
            s_.logits, logits_host_,
            static_cast<std::size_t>(n_logits) * c.vocab_size * sizeof(float),
            hipMemcpyDeviceToHost, stream_, "logits download", error_msg)) {
      return false;
    }
  }
  return true;
}

void Executor::SaveCache(BankCache* b) const {
  b->moe_pending = moe_pending_;
  b->defer_residual = defer_residual_;
  b->res_deferred = res_deferred_;
  b->shexp_half_ready = shexp_half_ready_;
  b->q8t_src = q8t_src_;
  b->q8t_rows = q8t_rows_;
  b->q8t_cols = q8t_cols_;
  b->half_src = half_src_;
  b->half_rows = half_rows_;
  b->half_cols = half_cols_;
  b->half_bf16 = half_bf16_;
  b->xn_half = xn_half_;
  b->inject_parts = inject_parts_;
  b->inject_fused = inject_fused_;
  b->q8_slot = q8_slot_;
  b->xn_q8_ready = xn_q8_ready_;
  b->mixed_q8_ready = mixed_q8_ready_;
}

void Executor::LoadCache(const BankCache& b) const {
  moe_pending_ = b.moe_pending;
  defer_residual_ = b.defer_residual;
  res_deferred_ = b.res_deferred;
  shexp_half_ready_ = b.shexp_half_ready;
  q8t_src_ = b.q8t_src;
  q8t_rows_ = b.q8t_rows;
  q8t_cols_ = b.q8t_cols;
  half_src_ = b.half_src;
  half_rows_ = b.half_rows;
  half_cols_ = b.half_cols;
  half_bf16_ = b.half_bf16;
  xn_half_ = b.xn_half;
  inject_parts_ = b.inject_parts;
  inject_fused_ = b.inject_fused;
  q8_slot_ = b.q8_slot;
  xn_q8_ready_ = b.xn_q8_ready;
  mixed_q8_ready_ = b.mixed_q8_ready;
}

void Executor::SetScratchHost(const Scratch& scratch, Session::Control* control,
                              std::int32_t* tokens) {
  UseScratch(scratch);
  control_host_ = control;
  tokens_host_ = tokens;
}

bool Executor::EnsureBankBScratch(std::string* error_msg) {
  if (bank_b_allocated_)
    return true;
  const std::size_t T = options_.max_batch / 2;
  if (T == 0) {
    AssignError(error_msg, "two-bank scratch requires max_batch >= 2");
    return false;
  }
  if (!AllocateScratch(T, &bank_b_scratch_, error_msg))
    return false;
  // The pinned n-gram rows are shared: each bank consumes them in its own
  // prefix, one bank after the other, with a synchronization in between.
  bank_b_scratch_.ple_emb = s_.ple_emb;
  const Scratch& b = bank_b_scratch_;
  if (b.res == nullptr || b.mixed == nullptr || b.qkvz == nullptr ||
      b.qg == nullptr || b.x_half == nullptr || b.tokens == nullptr ||
      b.logits == nullptr) {
    std::string missing;
    const auto note = [&](const void* p, const char* name) {
      if (p == nullptr)
        missing += std::string(" ") + name;
    };
    note(b.res, "res");
    note(b.mixed, "mixed");
    note(b.qkvz, "qkvz");
    note(b.qg, "qg");
    note(b.x_half, "x_half");
    note(b.tokens, "tokens");
    note(b.logits, "logits");
    AssignError(error_msg,
                "two-bank scratch allocation failed (missing:" + missing + ")");
    return false;
  }
  void* control = nullptr;
  void* tokens = nullptr;
  if (!Check(host_allocations_.Allocate(&control, sizeof(Session::Control)),
             "pinned bank B control buffer", error_msg) ||
      !Check(host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
             "pinned bank B token buffer", error_msg))
    return false;
  bank_b_control_host_ = static_cast<Session::Control*>(control);
  bank_b_tokens_host_ = static_cast<std::int32_t*>(tokens);
  bank_b_allocated_ = true;
  return true;
}

bool Executor::FinishPreparedNpu(const DeviceLayer& l, std::uint32_t n,
                                 std::string* error_msg) const {
  NpuGemm* npu = model_->npu();
  const PreparedNpu p = prepared_npu_;
  prepared_npu_.valid = false;
  if (npu == nullptr || !p.valid || !npu->Wait(stream_, p.ticket)) {
    AssignError(error_msg, "NPU projection wait failed");
    return false;
  }
  const std::uint32_t group_tokens = npu->tokens();
  if (p.linear) {
    // The linear layer convolves straight from the streams and decodes only
    // the boundary rows and the z rows itself.
    npu_table_ = p.table;
    npu_c_ids_ = p.c_ids;
    npu_group_tokens_ = group_tokens;
    npu_ssm_ready_ = true;
    return true;
  }
  const std::uint32_t pitch = p.linear ? l.ssm_in.rows : l.attn_qkv.rows;
  float* dst = p.linear ? s_.qkvz : s_.qg;
  for (std::uint32_t g = 0; g < p.groups; ++g) {
    for (std::uint32_t i = 0; i < p.slices; ++i) {
      NpuDecodeOutput(
          npu->Staged(stream_,
                      p.c_ids[static_cast<std::size_t>(g) * kNpuSlicesMax + i]),
          dst + static_cast<std::size_t>(g) * group_tokens * pitch,
          std::min(group_tokens, n - g * group_tokens), npu->n(), pitch,
          i * npu->n(), false, stream_);
    }
  }
  (p.linear ? npu_ssm_ready_ : npu_qkv_ready_) = true;
  return true;
}
bool PairDebug() {
  static const bool on = std::getenv("GUFO_NPU_DEBUG") != nullptr;
  return on;
}
bool PairDeclined(int reason) {
  if (PairDebug())
    std::fprintf(stderr, "[two-bank] declined (reason %d)\n", reason);
  return false;
}
std::atomic<std::uint64_t> g_gpu_retries{0};

std::uint64_t Executor::GpuRetries() noexcept {
  return g_gpu_retries.load(std::memory_order_relaxed);
}

bool Executor::NpuPassFailed(std::string* error_msg) const {
  NpuGemm* npu = model_->npu();
  if (npu == nullptr)
    return false;
  if (!npu->Healthy()) {
    // The failed NPU released its waits and the GPU read garbage: discard.
    AssignError(error_msg, "the NPU failed during prefill; chunk discarded");
    return true;
  }
  unsigned bits = NpuInvalidRead();
  // Test hook: GUFO_NPU_TEST_INVALID_PASS=k reports an invalid result on the
  // k-th NPU pass of the process (counted from 0), as if a kernel had flagged
  // it.
  static const long test_pass = [] {
    const char* v = std::getenv("GUFO_NPU_TEST_INVALID_PASS");
    return v != nullptr ? std::atol(v) : -1L;
  }();
  static std::atomic<long> passes{0};
  if (test_pass >= 0 && passes.fetch_add(1) == test_pass)
    bits |= kNpuInvalidEncoderNonFinite;
  if (bits == 0)
    return false;
  std::string causes;
  const auto add = [&](unsigned bit, const char* text) {
    if ((bits & bit) != 0)
      causes += (causes.empty() ? "" : ", ") + std::string(text);
  };
  add(kNpuInvalidEncoderNonFinite, "non-finite activation");
  add(kNpuInvalidEncoderSaturated, "saturated activation");
  add(kNpuInvalidDecoderExp255, "result exponent 255");
  const std::string why = "the NPU produced an invalid result (" + causes + ")";
  npu->Invalidate(why.c_str());
  AssignError(error_msg, why + "; chunk discarded");
  return true;
}

bool Executor::NpuMayRun() const {
  const NpuGemm* npu = model_->npu();
  return npu != nullptr && npu->Healthy();
}

bool Executor::SaveRetryBackup(Session& session, std::string* error_msg) const {
  retry_.owner = nullptr;
  if (back_ != nullptr) {
    AssignError(error_msg, "no retry backup while the layers are split");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "retry backup: session belongs to another executor");
    return false;
  }
  if (retry_.unavailable) {
    AssignError(error_msg, "retry backup: the buffer could not be set up");
    return false;
  }
  const Config& c = config();
  const std::size_t conv_floats =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state_floats =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple_floats =
      session.ple_history_ != nullptr
          ? std::size_t{c.PleConvHistory()} * c.HcDim()
          : 0;
  std::size_t linear_layers = 0;
  for (const auto& l : session.linear_)
    if (l.state != nullptr)
      ++linear_layers;
  const std::size_t floats =
      linear_layers * (conv_floats + state_floats) + ple_floats;
  if (retry_.buffer == nullptr || retry_.floats != floats) {
    if (retry_.buffer != nullptr) {
      (void)hipStreamSynchronize(stream_);
      (void)hipFree(retry_.buffer);
      retry_.buffer = nullptr;
    }
    if (hipMalloc(reinterpret_cast<void**>(&retry_.buffer),
                  floats * sizeof(float)) != hipSuccess) {
      (void)hipGetLastError();
      retry_.buffer = nullptr;
      retry_.unavailable = true;
      AssignError(
          error_msg,
          "retry backup: the buffer could not be set up (retry is off)");
      return false;
    }
    retry_.floats = floats;
  }
  std::size_t at = 0;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    if (!CopyFloats(l.conv_state, retry_.buffer + at, conv_floats, stream_,
                    "retry backup conv", error_msg))
      return false;
    at += conv_floats;
    if (!CopyFloats(l.state, retry_.buffer + at, state_floats, stream_,
                    "retry backup state", error_msg))
      return false;
    at += state_floats;
  }
  if (ple_floats != 0 &&
      !CopyFloats(session.ple_history_, retry_.buffer + at, ple_floats, stream_,
                  "retry backup PLE", error_msg))
    return false;
  retry_.ngram = session.ngram_;
  retry_.owner = &session;
  return true;
}

bool Executor::RestoreRetryBackup(Session& session,
                                  std::string* error_msg) const {
  if (retry_.owner != &session || retry_.buffer == nullptr) {
    AssignError(error_msg, "retry backup: no backup of this session");
    return false;
  }
  const Config& c = config();
  const std::size_t conv_floats =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state_floats =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  std::size_t at = 0;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    if (!CopyFloats(retry_.buffer + at, l.conv_state, conv_floats, stream_,
                    "retry restore conv", error_msg))
      return false;
    at += conv_floats;
    if (!CopyFloats(retry_.buffer + at, l.state, state_floats, stream_,
                    "retry restore state", error_msg))
      return false;
    at += state_floats;
  }
  if (session.ple_history_ != nullptr &&
      !CopyFloats(retry_.buffer + at, session.ple_history_,
                  std::size_t{c.PleConvHistory()} * c.HcDim(), stream_,
                  "retry restore PLE", error_msg))
    return false;
  session.ngram_ = retry_.ngram;
  g_gpu_retries.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void Executor::ReleaseRetryBackup() const {
  if (retry_.buffer != nullptr) {
    // A restore may still be queued if its chunk never ran.
    (void)hipStreamSynchronize(stream_);
    (void)hipFree(retry_.buffer);
  }
  retry_.buffer = nullptr;
  retry_.floats = 0;
  retry_.owner = nullptr;
}

bool Executor::CanForwardPair(const Session& session, std::size_t n,
                              std::uint32_t n_logits, std::uint32_t* n_a,
                              std::uint32_t* n_b) const {
  if (!TwoBankEnv() || !npu_whole_enabled_ || !bank_b_allocated_)
    return PairDeclined(1);
  // A pass that yields between layer groups runs other sessions' decodes in
  // the layer hook. The hook does not park the prepared NPU projection
  // (prepared_npu_, npu_ssm_ready_), which a decode would consume.
  if (hook_)
    return PairDeclined(10);
  NpuGemm* npu = model_->npu();
  if (npu == nullptr || !npu->Healthy() || npu->tokens() == 0 ||
      npu->n() != 1024)
    return PairDeclined(2);
  const Config& c = config();
  // Two equal banks, each a whole number of NPU groups.
  if (n < 8192 || n % 8192 != 0 || n > options_.max_batch)
    return PairDeclined(3);
  const auto a = static_cast<std::uint32_t>(n / 2);
  const auto b = static_cast<std::uint32_t>(n) - a;
  if (a % npu->tokens() != 0 || a / npu->tokens() > npu_whole_groups_ ||
      b > options_.max_batch / 2)
    return PairDeclined(4);
  if (session.owner_ != this || session.position_ + n > session.max_context_)
    return PairDeclined(5);
  const auto prefix = session.VisionLayout().PrefixLength();
  if (prefix != 0 && session.position_ < prefix)
    return PairDeclined(6);
  if (session.mtp_enabled_ && session.mtp_.position != session.position_)
    return PairDeclined(7);
  if (n_logits > b || n_logits > options_.max_logit_rows)
    return PairDeclined(8);
  const std::uint32_t first_last =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) + 1 : 1;
  if (first_last >= c.num_layers || a <= kVecBatch)
    return PairDeclined(9);
  const auto& layers = model_->layers();
  for (std::uint32_t il = first_last; il < c.num_layers; ++il) {
    const DeviceLayer& l = layers[il];
    if (l.linear) {
      if (l.npu_ssm_all.size() != 16 || l.ssm_in.cols != npu->k() ||
          l.ssm_in.rows != 16 * npu->n() ||
          l.ssm_in.cols > model_->max_half_cols())
        return PairDeclined(10);
    } else if (l.npu_qkv_all.size() != 13 || l.attn_qkv.cols != npu->k() ||
               l.attn_qkv.rows != 13 * npu->n() ||
               l.attn_qkv.cols > model_->max_half_cols()) {
      return PairDeclined(11);
    }
  }
  if (n_a != nullptr)
    *n_a = a;
  if (n_b != nullptr)
    *n_b = b;
  return true;
}

bool Executor::ForwardPair(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t n_logits, float* logits,
                           std::string* error_msg) {
  std::uint32_t nA = 0;
  std::uint32_t nB = 0;
  if (!CanForwardPair(session, tokens.size(), n_logits, &nA, &nB)) {
    AssignError(error_msg, "two-bank prefill is not available for this chunk");
    return false;
  }
  {
    const auto rows = static_cast<std::uint32_t>(tokens.size());
    if (!EnsureKv(session, session.position_ + rows,
                  session.mtp_enabled_ ? session.mtp_.position + rows : 0,
                  error_msg))
      return false;
  }
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (PairDebug())
    std::fprintf(stderr, "[two-bank] ForwardPair %u + %u tokens\n", nA, nB);
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  if (!session.CheckCancellation(error_msg) || !EnsureBankBScratch(error_msg))
    return false;

  PrefillPhase phase(true);
  const Scratch primary_scratch = s_;
  Session::Control* const primary_control = control_host_;
  std::int32_t* const primary_tokens = tokens_host_;
  struct RestoreScratch {
    Executor* executor;
    Scratch scratch;
    Session::Control* control;
    std::int32_t* tokens;
    ~RestoreScratch() {
      executor->SetScratchHost(scratch, control, tokens);
      executor->prepared_npu_.valid = false;
      executor->npu_ssm_ready_ = false;
      executor->npu_qkv_ready_ = false;
    }
  } restore{this, primary_scratch, primary_control, primary_tokens};
  struct PinnedInputGuard {
    hipStream_t stream;
    NpuGemm* npu;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed) {
        // Let queued NPU runs finish before the buffers can be reused.
        if (npu != nullptr)
          (void)npu->Wait(stream);
        (void)hipStreamSynchronize(stream);
      }
    }
  } pinned_inputs{stream_, model_->npu()};

  npu_ssm_ready_ = false;
  npu_qkv_ready_ = false;
  selected_logits_ = nullptr;
  DropReadyQ8();
  const std::uint32_t start_pos = session.position_;
  if (c.ple_layer >= 0 && ngram_ == nullptr) {
    AssignError(error_msg, "n-gram table is not open");
    return false;
  }
  if (session.continuation_hooks_) {
    const std::uint32_t end = start_pos + n;
    session.continuation_hooks_->BeforeWrite(
        false, start_pos, end, session.blocks_,
        end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
  }
  const auto ngram_before = session.ngram_;
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    (void)WaitPle(nullptr);
    session.ngram_ = ngram_before;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = 0;

  const std::uint32_t b_start = start_pos + nA;
  const auto positions = [&](std::uint32_t start, std::uint32_t count,
                             std::uint32_t prev_blocks, bool* sparse,
                             std::uint32_t* complete, std::uint32_t* pool) {
    *sparse = c.compress_ratio > 0 && start + count > c.indexer_top_k;
    *complete = c.compress_ratio > 0 ? (start + count) / c.compress_ratio : 0;
    *pool = *sparse && *complete > prev_blocks ? *complete - prev_blocks : 0;
  };
  bool sparse[2];
  std::uint32_t complete[2];
  std::uint32_t pool[2];
  positions(start_pos, nA, session.blocks_, &sparse[0], &complete[0], &pool[0]);
  const std::uint32_t blocks_after_a =
      sparse[0] ? complete[0] : session.blocks_;
  positions(b_start, nB, blocks_after_a, &sparse[1], &complete[1], &pool[1]);
  const std::uint32_t blocks_after_b = sparse[1] ? complete[1] : blocks_after_a;

  const std::span<const std::int32_t> bank_tokens[2] = {tokens.first(nA),
                                                        tokens.subspan(nA)};
  const std::uint32_t count[2] = {nA, nB};
  const std::uint32_t start[2] = {start_pos, b_start};
  const Scratch* const scratch[2] = {&primary_scratch, &bank_b_scratch_};
  Session::Control* const control[2] = {primary_control, bank_b_control_host_};
  std::int32_t* const host_tokens[2] = {primary_tokens, bank_b_tokens_host_};
  // Pinned inputs the launched work reads: one set per bank.
  std::copy(bank_tokens[0].begin(), bank_tokens[0].end(), primary_tokens);
  std::copy(bank_tokens[1].begin(), bank_tokens[1].end(), bank_b_tokens_host_);
  primary_control->position = start_pos;
  primary_control->blocks = session.blocks_;
  bank_b_control_host_->position = b_start;
  bank_b_control_host_->blocks = blocks_after_a;
  for (Session::Control* ctl : control) {
    ctl->mtp_position = session.mtp_.position;
    ctl->mtp_blocks = session.mtp_.blocks;
    ctl->hidden_row = -1;
  }

  BankCache cache[2]{};
  PreparedNpu prepared[2]{};
  const std::uint32_t first_last =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) + 1 : 1;
  const auto& layers = model_->layers();
  NpuGemm* npu = model_->npu();
  NpuInvalidClear(stream_);

  // Runs layers [first, last) of one bank. Layer 0 uploads the control block
  // and tokens itself; later ranges re-upload the bank's control block.
  const auto bank_body = [&](int bank, std::uint32_t first, std::uint32_t last,
                             std::uint32_t out_logits, bool download) -> bool {
    SetScratchHost(*scratch[bank], control[bank], host_tokens[bank]);
    LoadCache(cache[bank]);
    if (first != 0 && !Check(hipMemcpyAsync(session.control_, control[bank],
                                            sizeof(Session::Control),
                                            hipMemcpyHostToDevice, stream_),
                             "control upload", error_msg))
      return false;
    prepared_npu_ = prepared[bank];
    const bool ok = ForwardBody(session, count[bank], out_logits, download,
                                false, sparse[bank], start[bank], pool[bank],
                                first, last, error_msg, {}, false);
    prepared_npu_.valid = false;
    prepared[bank].valid = false;
    SaveCache(&cache[bank]);
    return ok;
  };

  // Mixes the layer's input, sends the whole projection to the NPU and
  // records the ticket; the layer finishes it when it runs.
  const auto prefetch = [&](int bank, std::uint32_t il) -> bool {
    SetScratchHost(*scratch[bank], control[bank], host_tokens[bank]);
    LoadCache(cache[bank]);
    const DeviceLayer& l = layers[il];
    const std::uint32_t rows = count[bank];
    const DeviceTensor& w = l.linear ? l.ssm_in : l.attn_qkv;
    const bool half_only = WidePrefill(rows) && rows <= options_.max_batch &&
                           l.linear && DenseF16Route(l.ssm_in, rows) &&
                           l.ssm_alpha_beta.type == GgmlType::kF16 &&
                           l.ssm_alpha_beta.cols == l.ssm_in.cols;
    // The previous layer's combine left the next mixer's norm in xn.
    if (!HcMix(l.hc_attn, s_.res, !c.IsPleLayer(il), s_.mixed, s_.inject, rows,
               error_msg, half_only))
      return false;
    PrepareHalfInput(s_.mixed, rows, w.cols);
    const std::uint32_t group_tokens = npu->tokens();
    const std::uint32_t groups = rows / group_tokens;
    const std::uint32_t slices = l.linear ? 16U : 13U;
    const int* weight_ids =
        l.linear ? l.npu_ssm_all.data() : l.npu_qkv_all.data();
    const int* a_ids = npu_whole_a_[bank].data();
    const int* c_ids = npu_whole_c_[bank].data();
    for (std::uint32_t g = 0; g < groups; ++g) {
      NpuEncodeActivations(
          static_cast<const __half*>(s_.x_half) +
              static_cast<std::size_t>(g) * group_tokens * w.cols,
          w.cols, group_tokens, npu->k(), 0, npu->k(), npu->Device(a_ids[g]),
          stream_);
      if (!npu->Submit(stream_, a_ids[g], weight_ids,
                       c_ids + static_cast<std::size_t>(g) * kNpuSlicesMax,
                       static_cast<int>(slices))) {
        AssignError(error_msg, "NPU projection submit failed");
        return false;
      }
    }
    prepared[bank] = {true,
                      l.linear,
                      il,
                      groups,
                      slices,
                      c_ids,
                      npu_whole_table_[bank],
                      npu->Ticket()};
    SaveCache(&cache[bank]);
    return true;
  };

  try {
    // Prefix layers (through the PLE layer) run one bank after the other.
    for (int bank = 0; bank < 2; ++bank) {
      if (c.ple_layer >= 0 &&
          !PleFetch(session, bank_tokens[bank], false, error_msg))
        return false;
      if (!bank_body(bank, 0, first_last, 0, false))
        return false;
      // Only the prefix consumes the single-buffered PLE staging rows.
      if (!Check(hipStreamSynchronize(stream_), "two-bank prefix", error_msg))
        return false;
    }
    for (int bank = 0; bank < 2; ++bank) {
      if (!prefetch(bank, first_last))
        return false;
    }
    for (std::uint32_t il = first_last; il < c.num_layers; ++il) {
      const bool last_layer = il + 1 == c.num_layers;
      for (int bank = 0; bank < 2; ++bank) {
        const bool final_bank = bank == 1;
        if (!bank_body(bank, il, il + 1,
                       final_bank && last_layer ? n_logits : 0,
                       final_bank && last_layer && logits != nullptr))
          return false;
        if (!last_layer && !prefetch(bank, il + 1))
          return false;
      }
    }
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    throw;
  }
  if (!Check(hipStreamSynchronize(stream_), "two-bank forward", error_msg))
    return false;
  // A timed-out or failed NPU run releases its waits, so the GPU would have
  // consumed garbage without noticing: discard the chunk instead.
  if (NpuPassFailed(error_msg)) {
    return false;
  }
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }

  restore.executor->SetScratchHost(primary_scratch, primary_control,
                                   primary_tokens);
  session.position_ += n;
  if (sparse[0] || sparse[1]) {
    session.blocks_ = blocks_after_b;
  }
  if (session.mtp_enabled_ && n > 1) {
    // The drafter reads the whole chunk's trunk residual from the primary
    // scratch: append bank B's rows after bank A's.
    if (!Check(
            hipMemcpyAsync(
                primary_scratch.res + static_cast<std::size_t>(nA) * c.HcDim(),
                bank_b_scratch_.res,
                static_cast<std::size_t>(nB) * c.HcDim() * sizeof(float),
                hipMemcpyDeviceToDevice, stream_),
            "two-bank residual join", error_msg))
      return false;
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
  }
  pinned_inputs.completed = true;
  return true;
}

bool Executor::MaterializeGdn(const Session& session, std::string* error_msg,
                              bool chain) const {
  return MaterializeGdnOn(session, error_msg, chain, stream_);
}

bool Executor::MaterializeGdnBeside(const Session& session,
                                    std::string* error_msg) const {
  return MaterializeGdnOn(session, error_msg, true, beside_stream_);
}

bool Executor::MaterializeGdnOn(const Session& session, std::string* error_msg,
                                bool chain, hipStream_t stream) const {
  const Config& c = config();
  if (chain && (session.chain_rows_ != 0 || session.gdn_conv_pending_ != 0)) {
    GdnChainLayers layers;
    for (const auto& l : session.linear_) {
      if (l.state == nullptr)
        continue;
      if (layers.count == GdnChainLayers::kMax) {
        AssignError(error_msg, "too many recurrent layers to chain");
        return false;
      }
      layers.state[layers.count] = l.state;
      layers.ring[layers.count++] = l.ring;
    }
    ApplyGdnChains(layers, session.chain_start_, session.chain_rows_,
                   c.ssm_num_k_heads, c.ssm_num_v_heads, stream);
    session.chain_start_ =
        (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
    session.chain_rows_ = 0;
    if (const auto conv = std::exchange(session.gdn_conv_pending_, 0)) {
      const std::size_t conv_elems =
          static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
      for (const auto& l : session.linear_) {
        if (l.state != nullptr &&
            !Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[conv - 1],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream),
                   "conv rollback", error_msg))
          return false;
      }
    }
    if (!Check(hipGetLastError(), "recurrent chain", error_msg) ||
        !Check(hipStreamSynchronize(stream), "recurrent chain", error_msg))
      return false;
  }
  const std::uint32_t keep = session.gdn_pending_.exchange(0);
  if (keep == 0)
    return true;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  GdnRestoreLayers batch;
  bool fits = conv_elems <= UINT32_MAX;
  for (const auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    if (batch.count == GdnRestoreLayers::kMax) {
      fits = false;
      break;
    }
    batch.state[batch.count] = l.state;
    batch.rows[batch.count] = l.state_snapshots;
    batch.conv[batch.count] = l.conv_state;
    batch.conv_src[batch.count++] = l.conv_snapshots.rows[keep - 1];
  }
  const bool batched =
      fits &&
      RestoreGdnLayers(batch, keep, c.ssm_num_k_heads, c.ssm_num_v_heads,
                       static_cast<std::uint32_t>(conv_elems), stream);
  for (std::size_t il = 0; il < session.linear_.size() && !batched; ++il) {
    const auto& l = session.linear_[il];
    if (l.state == nullptr)
      continue;
    RestoreGdnState(l.state, l.state_snapshots, keep, c.ssm_num_k_heads,
                    c.ssm_num_v_heads, stream);
    if (!Check(hipGetLastError(), "state rollback", error_msg) ||
        !Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[keep - 1],
                              conv_elems * sizeof(float),
                              hipMemcpyDeviceToDevice, stream),
               "conv rollback", error_msg))
      return false;
  }
  return Check(hipGetLastError(), "state rollback", error_msg) &&
         Check(hipStreamSynchronize(stream), "state rollback", error_msg);
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits) const {
  // The CUDA stage keeps the rollback rows of its layers for the speculative
  // pass that just ran; it follows the executors in lockstep.
  if (cuda_stage_ && session.spec_tokens_ != 0 && keep != 0 &&
      keep <= session.spec_tokens_ &&
      !cuda_stage_->Rollback(&session, keep, error_msg))
    return false;
  if (back_ != nullptr) {
    // Each half restores its own layers; the back also holds the logits.
    if (session.back_ == nullptr ||
        !RollbackStage(session, keep, error_msg, nullptr))
      return false;
    return back_->Rollback(*session.back_, keep, error_msg, logits);
  }
  return RollbackStage(session, keep, error_msg, logits);
}

bool Executor::RollbackStage(Session& session, std::uint32_t keep,
                             std::string* error_msg, float* logits) const {
  ScopedDevice device_scope(device());
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  if (observer_ != nullptr)
    observer_->Rollback(session, keep);
  // A chained verification's state rows stay pending: the chain drops the
  // rejected ones below.
  if (!MaterializeGdn(session, error_msg, false))
    return false;
  const bool chained = std::exchange(session.chain_spec_, false);
  if (session.continuation_hooks_ && keep < n) {
    const auto end = session.spec_base_ + keep;
    session.continuation_hooks_->BeforeWrite(
        false, end, session.position_,
        std::min(session.blocks_, end / c.compress_ratio), session.blocks_);
  }
  session.spec_tokens_ = 0;
  if (logits != nullptr &&
      !CopyPinned(VerificationLogits() +
                      static_cast<std::size_t>(keep - 1) * c.vocab_size,
                  logits_host_, c.vocab_size * sizeof(float),
                  hipMemcpyDeviceToHost, stream_, "frontier download",
                  error_msg)) {
    return false;
  }
  if (keep == n && logits == nullptr) {
    return true;
  }
  if (keep < n) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t state_elems = GdnRollbackRowFloats(
        0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
    // A wide verification (ForwardWide) ran consecutive segments of at most
    // eight rows. Cut back within the segment holding the last kept row;
    // keeping a whole segment restores the next one's starting state.
    constexpr std::uint32_t kSegment =
        static_cast<std::uint32_t>(sizeof(RollbackRows::rows) /
                                   sizeof(float*)) +
        1;
    const std::uint32_t segment = (keep - 1) / kSegment;
    const std::uint32_t local = keep - segment * kSegment;
    const bool whole = local == std::min(kSegment, n - segment * kSegment);
    if (segment != 0 || whole) {
      if (n <= kSegment || wide_segments_.size() < (n - 1) / kSegment) {
        AssignError(error_msg, "rollback outside the wide verification");
        return false;
      }
    }
    const WideSegment* start = whole ? &wide_segments_[segment] : nullptr;
    const WideSegment* rows =
        !whole && segment != 0 ? &wide_segments_[segment - 1] : nullptr;
    const std::size_t slot = local - 1;
    // Within the first segment, the next decode pass rebuilds the state and
    // history from these rows itself (GdnPending); other readers apply the
    // rollback first (MaterializeGdn).
    bool batched = false;
    if (chained) {
      if (start != nullptr || rows != nullptr ||
          session.chain_rows_ < n - keep) {
        AssignError(error_msg, "chained rollback outside its pass");
        return false;
      }
      session.chain_rows_ -= n - keep;
      session.gdn_conv_pending_ = keep;
      batched = true;
    }
    if (!batched && start == nullptr && rows == nullptr && lazy_rollback_ &&
        session.rollback_table_ != nullptr && local < kSegment) {
      session.gdn_pending_ = local;
      batched = true;
    }
    // One launch restores every layer's state and history when it can.
    if (start == nullptr && !batched) {
      GdnRestoreLayers batch;
      bool fits = true;
      for (std::size_t il = 0; il < session.linear_.size() && fits; ++il) {
        auto& l = session.linear_[il];
        if (l.state == nullptr)
          continue;
        if (batch.count == GdnRestoreLayers::kMax) {
          fits = false;
          break;
        }
        const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
        batch.state[batch.count] = l.state;
        batch.rows[batch.count] = rows ? rows->state[il] : l.state_snapshots;
        batch.conv[batch.count] = l.conv_state;
        batch.conv_src[batch.count++] = conv_rows.rows[slot];
      }
      batched =
          fits && conv_elems <= UINT32_MAX &&
          RestoreGdnLayers(batch, local, c.ssm_num_k_heads, c.ssm_num_v_heads,
                           static_cast<std::uint32_t>(conv_elems), stream_);
      if (batched && !Check(hipGetLastError(), "state rollback", error_msg))
        return false;
    }
    for (std::size_t il = 0; il < session.linear_.size() && !batched; ++il) {
      auto& l = session.linear_[il];
      if (l.state == nullptr) {
        continue;
      }
      if (start != nullptr) {
        if (!Check(hipMemcpyAsync(l.state, start->state_start[il],
                                  state_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "state rollback", error_msg) ||
            !Check(hipMemcpyAsync(l.conv_state, start->conv_start[il],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "conv rollback", error_msg))
          return false;
        continue;
      }
      const auto& state_rows = rows ? rows->state[il] : l.state_snapshots;
      const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
      RestoreGdnState(l.state, state_rows, local, c.ssm_num_k_heads,
                      c.ssm_num_v_heads, stream_);
      if (!Check(hipGetLastError(), "state rollback", error_msg) ||
          !Check(hipMemcpyAsync(l.conv_state, conv_rows.rows[slot],
                                conv_elems * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "conv rollback", error_msg)) {
        return false;
      }
    }
    if (session.ple_history_ != nullptr) {
      const std::size_t hist =
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
      const float* source = start  ? start->ple_start
                            : rows ? rows->ple.rows[slot]
                                   : session.ple_snapshots_.rows[slot];
      if (!Check(
              hipMemcpyAsync(session.ple_history_, source, hist * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_),
              "PLE rollback", error_msg)) {
        return false;
      }
      session.ngram_ = session.ngram_snapshots_[keep - 1];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
    return false;
  }
  if (logits != nullptr) {
    std::copy_n(logits_host_, c.vocab_size, logits);
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '6'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  // Rotated K depends on the rope scaling at every position.
  float rope_factor;
  std::uint32_t rope_original_context;
  float rope_beta_fast;
  float rope_beta_slow;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);
// The four rope fields must not push payload_bytes off its 8-byte alignment.
static_assert(offsetof(SnapshotHeader, payload_bytes) == 104);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session) {
  SnapshotHeader h{};
  h.magic = kSnapshotMagic;
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  h.state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  // Disabled scaling has one disk-cache identity ("absolute-v1" from
  // RopePositionPolicy) regardless of whatever original_context/beta the
  // config happens to carry, so the header must normalize to the same
  // defaults rather than echo them raw (else two "off" configs that differ
  // only in those unused fields would collide on identity but disagree on
  // SameGeometry, and neither could restore the other's snapshot).
  const RopeScaling rope = NormalizedRopeScaling(c.rope_scaling);
  h.rope_factor = rope.factor;
  h.rope_original_context = rope.original_context;
  h.rope_beta_fast = rope.beta_fast;
  h.rope_beta_slow = rope.beta_slow;
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp &&
         h.rope_factor == mine.rope_factor &&
         h.rope_original_context == mine.rope_original_context &&
         h.rope_beta_fast == mine.rope_beta_fast &&
         h.rope_beta_slow == mine.rope_beta_slow;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  const auto region = [&](void* device, std::uint64_t bytes, const char* what,
                          std::uint64_t row_bytes = 0, bool draft = false,
                          bool pooled = false) {
    if (bytes != 0 &&
        !visit(device, offset, bytes, what, row_bytes, draft, pooled)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state") ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state")) {
        return 0;
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history")) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * KvElementBytes();
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache",
                  std::uint64_t{h.kv_row} * KvElementBytes()) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache",
                  std::uint64_t{h.kv_row} * KvElementBytes())) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys"))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail") ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap"))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys",
                  std::uint64_t{h.indexer_head_dim} * sizeof(__half), false,
                  true))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys"))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail") ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap"))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys",
            std::uint64_t{h.indexer_head_dim} * sizeof(__half), true, true))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * KvElementBytes();
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache", std::uint64_t{h.kv_row} * KvElementBytes(),
                true) ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache", std::uint64_t{h.kv_row} * KvElementBytes(),
                true) ||
        !region(
            mtp != nullptr ? mtp->h : nullptr,
            h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
            "draft residual") ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows")) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::shared_ptr<SnapshotState>* deferred,
                            std::shared_ptr<void> storage) const {
  if (back_ != nullptr) {
    AssignError(error_msg,
                "snapshots are not available when the layers are "
                "split across two devices");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  std::shared_ptr<SnapshotState> pending;
  const auto transfer = GetSnapshotAllocator()->Transfer();
  if (deferred) {
    if (!storage) {
      AssignError(error_msg, "borrowed snapshot needs owned payload storage");
      return false;
    }
    if (!session.snapshots_)
      session.snapshots_ =
          std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
    pending = std::make_shared<SnapshotState>();
    pending->registry_ = session.snapshots_;
    if (!session.snapshot_lineage_)
      session.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
    pending->lineage_ = session.snapshot_lineage_;
    pending->storage_ = std::move(storage);
    pending->payload_ = payload.data();
    std::uint64_t mutable_prefix = sizeof(SnapshotHeader);
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes != 0)
                           return false;
                         mutable_prefix = offset + bytes;
                         return true;
                       });
    std::uint64_t extra_bytes = 0;
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes == 0 && offset >= mutable_prefix)
                           extra_bytes += bytes;
                         return true;
                       });
    pending->mutable_offset_ = sizeof(SnapshotHeader);
    pending->mutable_bytes_ = mutable_prefix - sizeof(SnapshotHeader);
    try {
      pending->mutable_storage_ =
          session.snapshots_->allocator->AllocateSpare(pending->mutable_bytes_);
      pending->mutable_device_ =
          static_cast<std::uint8_t*>(pending->mutable_storage_.get());
      if (extra_bytes != 0) {
        pending->extra_storage_ =
            session.snapshots_->allocator->Allocate(extra_bytes);
        pending->extra_bytes_ = extra_bytes;
      }
    } catch (const SnapshotDeviceExhausted&) {
      // No device room to freeze this capture: copy it to its host payload.
      pending.reset();
    }
  }
  if (!pending)
    PopulateSnapshotPrefix(payload.data(), payload.size());
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  std::uint64_t extra_used = 0;
  const bool saved =
      WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, std::uint64_t row_bytes, bool draft, bool pooled) {
            if (!session.CheckCancellation(error_msg))
              return false;
            if (pending && row_bytes != 0) {
              pending->regions_.push_back({device,
                                           payload.data() + offset,
                                           bytes,
                                           bytes,
                                           bytes,
                                           row_bytes,
                                           draft,
                                           pooled,
                                           {}});
            } else {
              auto* destination = payload.data() + offset;
              auto kind = hipMemcpyDeviceToHost;
              if (pending && offset >= pending->mutable_offset_ &&
                  offset + bytes <=
                      pending->mutable_offset_ + pending->mutable_bytes_) {
                destination = pending->mutable_device_ + offset -
                              pending->mutable_offset_;
                kind = hipMemcpyDeviceToDevice;
              } else if (pending && pending->extra_storage_) {
                if (extra_used + bytes > pending->extra_bytes_)
                  throw std::logic_error("snapshot extra regions overflow");
                destination =
                    static_cast<std::uint8_t*>(pending->extra_storage_.get()) +
                    extra_used;
                kind = hipMemcpyDeviceToDevice;
                pending->extras_.push_back({offset, bytes, destination});
                extra_used += bytes;
              }
              if (pending)
                transfer->Enqueue(destination, device, bytes, kind);
              else
                transfer->Copy(destination, device, bytes);
            }
            return true;
          }) != 0;
  transfer->Finish();
  if (saved && pending) {
    std::lock_guard lock(session.snapshots_->mutex);
    std::erase_if(session.snapshots_->pending,
                  [](const auto& entry) { return entry.expired(); });
    session.snapshots_->pending.push_back(pending);
    session.snapshot_position_ =
        std::max(session.snapshot_position_, session.position_);
    session.snapshot_mtp_position_ =
        std::max(session.snapshot_mtp_position_, session.mtp_.position);
    *deferred = std::move(pending);
  }
  return saved;
}

std::uint64_t Executor::PrefillCheckpointBytes(const Session& session,
                                               std::uint32_t position) const {
  const auto& c = config();
  auto h = MakeSnapshotHeader(c, session.mtp_enabled_, session);
  h.position = position;
  h.blocks = c.compress_ratio > 0 && position > c.indexer_top_k
                 ? position / c.compress_ratio
                 : session.blocks_;
  if (session.mtp_enabled_) {
    h.mtp_position = position - 1;
    h.mtp_blocks = h.mtp_position > c.indexer_top_k
                       ? h.mtp_position / c.compress_ratio
                       : session.mtp_.blocks;
    h.hidden_rows =
        std::min(position - session.position_, options_.max_speculative);
  }
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               const SnapshotState* deferred) const {
  if (back_ != nullptr) {
    AssignError(error_msg,
                "snapshots are not available when the layers are "
                "split across two devices");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > h.position || h.position == 0 ||
      h.position > session.max_context_ || h.blocks > max_blocks ||
      h.mtp_position > h.position ||
      h.mtp_blocks > h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      h.mtp_residual_valid > 1 ||
      (h.mtp_residual_valid != 0 && h.mtp_position == 0) ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0 ||
                          h.mtp_residual_valid != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (!EnsureKv(session, h.position, h.mtp_position, error_msg))
    return false;
  // The payload overwrites these rows: never in a page a checkpoint shares.
  if (!UnshareKv(session, false, 0, h.position, 0, 0, h.blocks, 0, error_msg) ||
      !UnshareKv(session, true, 0, h.mtp_position, 0, 0, h.mtp_blocks, 0,
                 error_msg))
    return false;
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; }) !=
          payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  if (layout.images.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  const bool borrowed = deferred && deferred->registry_ == session.snapshots_;
  std::unique_lock<std::mutex> snapshot_lock;
  std::unique_lock<std::mutex> source_lock;
  if (session.snapshots_)
    snapshot_lock =
        std::unique_lock(session.snapshots_->mutex, std::defer_lock);
  if (deferred && !borrowed)
    source_lock = std::unique_lock(deferred->registry_->mutex, std::defer_lock);
  if (snapshot_lock.mutex() && source_lock.mutex())
    std::lock(snapshot_lock, source_lock);
  else if (snapshot_lock.mutex())
    snapshot_lock.lock();
  else if (source_lock.mutex())
    source_lock.lock();
  if (session.snapshots_ && session.snapshots_->failure)
    std::rethrow_exception(session.snapshots_->failure);
  if (deferred && deferred->registry_->failure)
    std::rethrow_exception(deferred->registry_->failure);
  // A same-session restore retains the still-live prefix. Only detached rows
  // are uploaded. Save other checkpoints' overwritten suffixes first.
  std::uint32_t trunk_keep = 0;
  std::uint32_t draft_keep = 0;
  std::uint32_t trunk_blocks = 0;
  std::uint32_t draft_blocks = 0;
  if (borrowed) {
    trunk_keep = h.position;
    draft_keep = h.mtp_position;
    trunk_blocks = h.blocks;
    draft_blocks = h.mtp_blocks;
    for (const auto& region : deferred->regions_) {
      const auto rows =
          static_cast<std::uint32_t>(region.live_bytes / region.row_bytes);
      if (region.pooled) {
        if (region.draft)
          draft_blocks = std::min(draft_blocks, rows);
        else
          trunk_blocks = std::min(trunk_blocks, rows);
      } else {
        if (region.draft)
          draft_keep = std::min(draft_keep, rows);
        else
          trunk_keep = std::min(trunk_keep, rows);
      }
    }
  } else if (deferred) {
    const auto common = SnapshotLineage::Common(
        session.snapshot_lineage_, deferred->lineage_,
        {std::min(session.position_, h.position),
         std::min(session.mtp_.position, h.mtp_position),
         std::min(session.blocks_, h.blocks),
         std::min(session.mtp_.blocks, h.mtp_blocks)});
    trunk_keep = common[0];
    draft_keep = common[1];
    trunk_blocks = common[2];
    draft_blocks = common[3];
  }
  trunk_blocks = h.compress_ratio
                     ? std::min(trunk_blocks, trunk_keep / h.compress_ratio)
                     : 0;
  draft_blocks = h.compress_ratio
                     ? std::min(draft_blocks, draft_keep / h.compress_ratio)
                     : 0;
  auto restored_lineage =
      deferred ? std::make_shared<SnapshotLineage>(
                     deferred->lineage_,
                     SnapshotLineage::Rows{h.position, h.mtp_position, h.blocks,
                                           h.mtp_blocks})
               : nullptr;
  if (session.snapshots_) {
    session.snapshots_->Preserve(trunk_keep, draft_keep, trunk_blocks,
                                 draft_blocks);
  }
  // If restoration fails after a partial write, no provenance may survive.
  session.snapshot_lineage_.reset();
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch.
  const auto remaining = session.max_context_ - h.position;
  session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                 remaining ? remaining - 1 : 0}));
  // A borrowed restore may reuse its source slot. Keep recorded graphs, but
  // let unrecorded shapes run eagerly once in the restored request before
  // recording them, just as they would in a fresh execution slot.
  std::erase_if(session.warmed_,
                [&](const auto key) { return !session.graphs_.contains(key); });
  std::unique_ptr<gufo::hip::SnapshotTransfer> fork_transfer;
  const auto upload = [&](void* device, const std::uint8_t* source,
                          std::uint64_t bytes, const char* what,
                          hipMemcpyKind kind = hipMemcpyHostToDevice) {
    if (!session.CheckCancellation(error_msg))
      return false;
    if (deferred) {
      if (!fork_transfer)
        fork_transfer = GetSnapshotAllocator()->Transfer();
      fork_transfer->Enqueue(device, source, bytes, kind);
      return true;
    }
    return Check(hipMemcpy(device, source, bytes, hipMemcpyHostToDevice), what,
                 error_msg);
  };

  if (WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char* what, std::uint64_t row_bytes, bool draft,
              bool pooled) {
            const auto original_offset = offset;
            const auto original_bytes = bytes;
            if (deferred && row_bytes != 0) {
              auto rows = draft ? draft_keep : trunk_keep;
              if (pooled)
                rows = draft ? draft_blocks : trunk_blocks;
              const auto skip =
                  std::min(bytes, std::uint64_t{rows} * row_bytes);
              device = static_cast<std::uint8_t*>(device) + skip;
              offset += skip;
              bytes -= skip;
            }
            if (deferred && !borrowed && row_bytes != 0) {
              // Fork directly from the source's still-live prefix.
              // Its detached tail is already present in the payload.
              // Hold both registries until the copy completes so a
              // reset or destruction cannot invalidate either side.
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset)
                  continue;
                const auto skip = offset - original_offset;
                const auto copied =
                    region.live_bytes > skip
                        ? std::min(bytes, region.live_bytes - skip)
                        : 0;
                if (copied != 0) {
                  if (!session.CheckCancellation(error_msg))
                    return false;
                  if (!fork_transfer)
                    fork_transfer = GetSnapshotAllocator()->Transfer();
                  fork_transfer->Enqueue(
                      device,
                      static_cast<const std::uint8_t*>(region.device) + skip,
                      copied, hipMemcpyDeviceToDevice);
                }
                device = static_cast<std::uint8_t*>(device) + copied;
                offset += copied;
                bytes -= copied;
                break;
              }
            }
            if (bytes == 0)
              return true;
            if (deferred && row_bytes != 0) {
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset ||
                    region.saved.empty())
                  continue;
                const auto skip = offset - original_offset;
                for (const auto& saved : region.saved) {
                  const auto begin = std::max(skip, saved.offset);
                  const auto end =
                      std::min(original_bytes, saved.offset + saved.bytes);
                  if (begin < end) {
                    if (!session.CheckCancellation(error_msg))
                      return false;
                    if (!fork_transfer)
                      fork_transfer = GetSnapshotAllocator()->Transfer();
                    fork_transfer->Enqueue(
                        static_cast<std::uint8_t*>(device) + begin - skip,
                        saved.chunk->device + begin - saved.offset, end - begin,
                        hipMemcpyDeviceToDevice);
                  }
                }
                return true;
              }
            }
            const auto* source = payload.data() + offset;
            auto kind = hipMemcpyHostToDevice;
            if (deferred && deferred->mutable_storage_ &&
                offset >= deferred->mutable_offset_ &&
                offset + bytes <=
                    deferred->mutable_offset_ + deferred->mutable_bytes_) {
              source = deferred->mutable_device_ + offset -
                       deferred->mutable_offset_;
              kind = hipMemcpyDeviceToDevice;
            } else if (deferred && deferred->extra_storage_ && row_bytes == 0) {
              // The destination may split a ring region differently from the
              // source, so copy every overlapping frozen piece.
              auto* target = static_cast<std::uint8_t*>(device);
              for (const auto& extra : deferred->extras_) {
                const auto begin = std::max(offset, extra.offset);
                const auto end =
                    std::min(offset + bytes, extra.offset + extra.bytes);
                if (begin < end &&
                    !upload(target + (begin - offset),
                            extra.device + (begin - extra.offset), end - begin,
                            what, hipMemcpyDeviceToDevice))
                  return false;
              }
              return true;
            }
            return upload(device, source, bytes, what, kind);
          }) == 0) {
    if (fork_transfer)
      fork_transfer->Finish();
    if (snapshot_lock.owns_lock())
      snapshot_lock.unlock();
    session.Reset();
    return false;
  }
  if (fork_transfer)
    fork_transfer->Finish();
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.blocks = h.mtp_blocks;
  session.mtp_.residual_valid = h.mtp_residual_valid != 0;
  session.snapshot_lineage_ = std::move(restored_lineage);
  if (borrowed)
    for (auto& region : deferred->regions_)
      region.live_bytes = region.bytes;
  session.snapshot_position_ = borrowed ? h.position : trunk_keep;
  session.snapshot_mtp_position_ = borrowed ? h.mtp_position : draft_keep;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

bool Executor::ReadVerificationRows(std::uint32_t row, std::span<float> logits,
                                    std::string* error_msg) const {
  if (back_ != nullptr)
    return back_->ReadVerificationRows(row, logits, error_msg);
  ScopedDevice device_scope(device());
  const auto vocab = config().vocab_size;
  const auto rows = std::max(options_.max_speculative, wide_rows_);
  if (row >= rows || logits.empty() || logits.size() % vocab != 0 ||
      logits.size() / vocab > rows - row) {
    AssignError(error_msg, "invalid verification row");
    return false;
  }
  return Check(hipMemcpyAsync(logits.data(), VerificationLogits() + row * vocab,
                              logits.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "constrained verification row download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "constrained verification",
               error_msg);
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg) const {
  if (back_ != nullptr)
    return back_->GreedyMtpPredictions(predictions, sampler, drafts, error_msg);
  ScopedDevice device_scope(device());
  const auto rows = predictions.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      selected_logits_ = logits + first * config().vocab_size;
      ok = GreedyMtpPredictions(predictions.subspan(first, count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = first; ok && i < first + count; ++i)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > options_.max_logit_rows || rows > 7 ||
      drafts.size() != rows || s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // Drafts may violate the target grammar. Only their conditional penalty
    // history is needed here; FinishDecode checks each winner's grammar.
    auto tentative = sampler.WithoutConstraint();
    GreedyPenaltyRows batch{};
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    batch.penalties = verification_penalties_;
    if (!penalties.empty() &&
        !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                              penalties.size() * sizeof(penalties.front()),
                              hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& config = sampler.config();
    PenalizedArgmax(
        VerificationLogits(), batch, config.repeat_penalty,
        config.frequency_penalty, config.presence_penalty,
        reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
        s_.mtp_argmax, rows, vocab, stream_);
  } else {
    gufo::hip::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, vocab,
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_);
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids, s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
  }
  const bool copied = Check(
      hipMemcpyAsync(predictions.data(), s_.mtp_argmax,
                     predictions.size_bytes(), hipMemcpyDeviceToHost, stream_),
      "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Check(hipStreamSynchronize(stream_),
                               "greedy MTP verification", error_msg);
  return copied && completed;
}

bool Executor::CanCompactWideVerification(const sampling::SamplerState& sampler,
                                          std::size_t rows) {
  return CanCompactMtpVerification(sampler) &&
         sampler.penalties().size() + rows + 8 <= kCompactPenaltyLimit;
}

bool Executor::CanCompactMtpVerification(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  return config.uses_random_sampling() && config.top_k > 0 &&
         std::size_t(config.top_k) <= kMtpCandidates &&
         config.min_keep <= kMtpCandidates &&
         sampler.penalties().size() + 8 <= kCompactPenaltyLimit &&
         !sampler.ForcedToken() && !sampler.HasLogitTransform();
}

bool Executor::SampledMtpCandidates(
    std::span<std::span<const sampling::LogitCandidate>> output,
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    std::string* error_msg) const {
  if (back_ != nullptr)
    return back_->SampledMtpCandidates(output, sampler, drafts, error_msg);
  ScopedDevice device_scope(device());
  const auto rows = output.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr &&
      CanCompactWideVerification(sampler, rows)) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it, kept beyond the next
    // piece's download.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    wide_candidates_.resize(std::max(wide_candidates_.size(), rows));
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      std::array<std::span<const sampling::LogitCandidate>, 7> piece{};
      selected_logits_ = logits + first * config().vocab_size;
      ok = SampledMtpCandidates(std::span(piece).first(count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = 0; ok && i < count; ++i) {
        auto& kept = wide_candidates_[first + i];
        kept.assign(piece[i].begin(), piece[i].end());
        output[first + i] = kept;
        tentative.Accept(static_cast<sampling::TokenId>(drafts[first + i]));
      }
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > 7 || rows >= options_.max_speculative ||
      rows != drafts.size() || verification_ids_ == nullptr ||
      !CanCompactMtpVerification(sampler)) {
    AssignError(error_msg, "invalid compact MTP verification request");
    return false;
  }
  auto& penalties = verification_penalty_host_;
  penalties.clear();
  GreedyPenaltyRows batch{};
  std::uint32_t mask_stride = 0;
  std::uint32_t mask_active = 0;
  if (sampler.HasConstraint() && verification_allowed_masks_ != nullptr &&
      verification_allowed_masks_host_ != nullptr) {
    mask_stride = (config().vocab_size + 31U) / 32U;
    auto tentative = sampler;
    bool constraint_alive = true;
    std::uint32_t active_rows = 0;
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
      if (constraint_alive && !tentative.ForcedToken()) {
        if (const auto bm = tentative.CachedConstraintBitmask();
            bm && bm->restricts) {
          auto* dst = verification_allowed_masks_host_ + row * mask_stride;
          const auto copy_words =
              std::min<std::size_t>(bm->words.size(), mask_stride);
          std::memcpy(dst, bm->words.data(),
                      copy_words * sizeof(std::uint32_t));
          if (copy_words < mask_stride) {
            std::memset(dst + copy_words, 0,
                        (mask_stride - copy_words) * sizeof(std::uint32_t));
          }
          mask_active |= (std::uint32_t{1} << row);
          active_rows = static_cast<std::uint32_t>(row + 1);
        }
      }
      if (row + 1 < rows) {
        const auto draft = static_cast<sampling::TokenId>(drafts[row]);
        if (constraint_alive) {
          if (tentative.AllowsToken(draft)) {
            tentative.Accept(draft);
          } else {
            constraint_alive = false;
            tentative = tentative.WithoutConstraint();
            tentative.Accept(draft);
          }
        } else {
          tentative.Accept(draft);
        }
      }
    }
    if (mask_active != 0 &&
        !Check(
            hipMemcpyAsync(
                verification_allowed_masks_, verification_allowed_masks_host_,
                std::size_t{active_rows} * mask_stride * sizeof(std::uint32_t),
                hipMemcpyHostToDevice, stream_),
            "verification constraint bitmask", error_msg))
      return false;
  } else {
    auto tentative = sampler.WithoutConstraint();
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
  }
  batch.penalties = verification_penalties_;
  if (!penalties.empty() &&
      !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                            penalties.size() * sizeof(penalties[0]),
                            hipMemcpyHostToDevice, stream_),
             "compact verification penalties", error_msg))
    return false;
  VerificationCandidates(VerificationLogits(), batch, verification_ids_,
                         verification_scratch_ids_, verification_candidates_,
                         rows, config().vocab_size, stream_,
                         mask_active ? verification_allowed_masks_ : nullptr,
                         mask_stride, mask_active);
  const auto count = rows * kMtpCandidates + penalties.size();
  const bool copied = Check(
      hipMemcpyAsync(verification_candidates_host_, verification_candidates_,
                     count * sizeof(sampling::LogitCandidate),
                     hipMemcpyDeviceToHost, stream_),
      "compact verification candidates", error_msg);
  const bool completed =
      Check(hipStreamSynchronize(stream_), "compact verification", error_msg);
  if (!copied || !completed)
    return false;
  for (std::size_t row = 0; row < rows; ++row)
    output[row] = {
        verification_candidates_host_ + row * kMtpCandidates +
            batch.offsets[row],
        kMtpCandidates + batch.offsets[row + 1] - batch.offsets[row]};
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  if (back_ != nullptr && hidden_source == nullptr) {
    static const bool profile = std::getenv("GUFO_SPLIT_PROFILE") != nullptr;
    const auto start = std::chrono::steady_clock::now();
    const bool ok = session.back_ != nullptr &&
                    back_->MtpForward(*session.back_, tokens, hidden_row,
                                      output, error_msg, hidden_source);
    if (profile && tokens.size() <= 8) {
      static double total_us = 0;
      static unsigned count = 0;
      total_us += std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - start)
                      .count();
      if (++count % 500 == 0) {
        std::fprintf(stderr, "[split-profile] %u draft steps: %.0f us each\n",
                     count, total_us / 500);
        total_us = 0;
      }
    }
    return ok;
  }
  ScopedDevice device_scope(device());
  DropReadyQ8();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (!Shares(session) ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > scratch_rows_ || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source
                ? scratch_rows_
                : std::max(options_.max_speculative, max_copy_rows())))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if ((hidden_row < 0 && !session.mtp_.residual_valid) ||
      (output.kv_only &&
       (hidden_row < 0 || output.token != nullptr ||
        output.candidates != nullptr || output.trace != nullptr))) {
    AssignError(error_msg, "MTP residual requires a full known-hidden forward");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  if (!EnsureKv(session, session.position_, pos + n, error_msg))
    return false;
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(
        true, pos, pos + n, session.mtp_.blocks,
        pos + n > config().indexer_top_k ? (pos + n) / config().compress_ratio
                                         : session.mtp_.blocks);
  session.PreserveSnapshots(session.position_, session.mtp_.position);
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->gdn_keep = 0;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  const bool sparse = pos + n > c.indexer_top_k;
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = sparse ? complete - session.mtp_.blocks : 0;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = output.trace == nullptr && hidden_source == nullptr &&
                     n <= kVecBatch && pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  // Captured graphs bake in the head; key on the one this draft reads.
  const bool subset = UseDraftSubset(session, output.draft_subset) &&
                      (output.token != nullptr || output.candidates != nullptr);
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (std::uint64_t{subset} << 46);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, subset);
  };
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (output.token != nullptr) {
    *output.token = mtp_token_host_[0];
    if (output.confidence != nullptr)
      *output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = pos + n;
  session.mtp_.residual_valid = !output.kv_only;
  if (sparse)
    session.mtp_.blocks = complete;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset) const {
  UseYarn(session);
  const Config& c = config();
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!CopyPinned(control_host_, session.control_, sizeof(Session::Control),
                  hipMemcpyHostToDevice, stream_, "control upload",
                  error_msg) ||
      !CopyPinned(tokens_host_, s_.tokens, n * sizeof(std::int32_t),
                  hipMemcpyHostToDevice, stream_, "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  const float* hidden = s_.mtp_h;
  if (hidden_source && control_host_->hidden_row >= 0) {
    // Eager catch-up can normalize the trunk rows directly. Graphs use the
    // device-selected source below because their hidden-row index can change
    // on replay. Neither path modifies the trunk residual.
    hidden = hidden_source +
             static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
  } else {
    MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
              session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
              hc_dim, stream_);
  }
  // Unlike the HC mixers, this normalization spans the complete HC * H row.
  RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
              stream_);
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  // These projections determine persistent draft KV. Use the same row-wise
  // activation quantization and reduction for prompt chunks and decode;
  // changing between F16 GEMM and Q8 GEMV changes sampled replay after reuse.
  if (!DenseBatch(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n,
                  error_msg) ||
      !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
                  error_msg)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const auto skipped =
      control_host_->hidden_row >= 0 && n > 2 && n <= kVecBatch
          ? n - 2
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (!HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                  cache_only ? nullptr : s_.inject, n, error_msg)) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    auto kv = l.attn_qkv;
    const TensorRef layout{.type = kv.type, .cols = kv.cols};
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * c.AttentionQDim() * layout.RowBytes();
    kv.rows = 2 * c.AttentionKvDim();
    if (!DenseBatch(kv, s_.mixed, s_.qg, n, error_msg) ||
        !PrepareAttention(s_.qg, kv.rows, nullptr, l.attn_k_norm.f32(), nullptr,
                          nullptr, attn.k_cache, attn.v_cache, n, 0,
                          c.num_kv_heads, c.head_dim, c.rotary_dim,
                          &session.control_->mtp_position, c.rope_theta,
                          c.rms_eps, stream_, attn.rope, false, yarn_)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    if (!DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error_msg))
      return false;
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    if (pos + n > c.indexer_top_k) {
      PoolIndexerBlocks(
          attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
          &session.control_->mtp_blocks, &session.control_->mtp_position, n,
          pool_grid, c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
          c.rope_theta, c.rms_eps, capacity, stream_, attn.rope, yarn_);
    }
    return true;
  }
  if (!l.attn_qkv.empty()) {
    if (!DenseBatch(l.attn_qkv, s_.mixed, s_.qg, n, error_msg))
      return false;
  } else if (!DenseBatch(l.attn_q, s_.mixed, s_.qg, n, error_msg) ||
             !DenseBatch(l.attn_k, s_.mixed, s_.k, n, error_msg) ||
             !DenseBatch(l.attn_v, s_.mixed, s_.v, n, error_msg)) {
    return false;
  }
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 pos + n > c.indexer_top_k, error_msg, last_only, true,
                 skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  inject_parts_;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  // A trace reads the residual before the mixer.
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr,
          trace == nullptr ? &l.hc_ffn : nullptr);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  if (skipped != 0 && tail_rows == 2 &&
      !CopyFloats(s_.mixed + c.hidden_size, s_.mixed, c.hidden_size, stream_,
                  "MTP tail padding", error_msg)) {
    return false;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  if (!Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only)) {
    return false;
  }
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!CopyFloats(last, session.mtp_.h, hc_dim, stream_, "MTP hidden carry",
                  error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(l.nextn_head, last, token, candidates,
                 draft_subset ? &session : nullptr, error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
