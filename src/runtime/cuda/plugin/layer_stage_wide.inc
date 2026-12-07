// Wide (prefill) route of the CUDA layer stage. Included at the end of layer_stage.cu (one translation unit).
//
// Mirrors the ROCm prefill path of executor_layers.cpp / executor_passes.cpp for layers [a,b) with the same launchers
// (wide F16 / W8A8 projections, fused F16 HC mixer, GDN prefill, WMMA causal attention with the pooled-block selection,
// routed F16 MoE with expert counts and a host-built tile map). What is not mirrored: the deferred residual update and the
// MoE epilogue fused into the combine (the plain combine computes the same values), the shared-expert side stream, the
// NPU. State at the end of a chunk is what the 8-row decode route expects (see forward_wide in the ABI header).
//
// Scratch is carved like Executor::CarveRowScratch for T = wide_rows: the per-layer intermediates of the linear block, the
// attention block and the routed experts share one buffer (`stage`) because they live one after the other.
#include <chrono>

namespace {
constexpr uint32_t kWideMin = 96;  // the fused mixers and the wide tiles need at least this many rows
const char* const kWideCatName[] = {"copy", "mixer", "gdn-proj", "gdn", "block-out", "attn-proj", "indexer", "attn", "attn-out",
                                    "router", "shared", "routed", "combine"};
}  // namespace

// The wide scratch layout; run in counting mode first (Build), then for real out of the arena by BuildWide.
static __global__ void PublishWords(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t n) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

cudaError_t gufo_cuda_stage::WideLayout(const Config* c) {
  using namespace gufo::cuda::plugin_internal::stage;
  const uint32_t T = c->max_wide_rows;
  cudaError_t e;
  const size_t slots = size_t{T} * used;
  const size_t linear_projection = channels + value_dim;
  const size_t key_dim = size_t{k_heads} * d;
  const size_t linear_floats = size_t{T} * (linear_projection + 2 * v_heads + 2 * key_dim + 2 * value_dim) +
                               size_t{T + conv_kernel} * channels;
  const size_t attention_floats =
      size_t{T} * (5 * q_dim + 4 * kv_dim + idx_heads * idx_dim + idx_dim + mask_words);
  const size_t expert_floats = slots * (2 * ff + hidden);  // F16 rows use half of it
  const size_t stage_floats = std::max({linear_floats, attention_floats, expert_floats, size_t{T} * (linear_projection + hc_dim)});
#define WIDE_ALLOC(ptr, bytes_wanted)                                                              \
  do {                                                                                             \
    if ((e = Alloc(&(ptr), (bytes_wanted))) != cudaSuccess) return e; \
  } while (0)
  const uint32_t parts = std::max(rk::HcInjectParts(hidden), rk::HcInjectPartsVec4(hidden));
  WIDE_ALLOC(w.res, size_t{T} * hc_dim * 4);
  WIDE_ALLOC(w.res_next, size_t{T} * hc_dim * 4);
  WIDE_ALLOC(w.res_out, size_t{T} * hc_dim * 4);
  WIDE_ALLOC(w.xn, size_t{T} * hc_dim * 4);
  WIDE_ALLOC(w.xn_half, size_t{T} * hc_dim * 2);
  WIDE_ALLOC(w.xn_q8t, rk::Q8TiledBytes(T, hc_dim));
  WIDE_ALLOC(w.lo, size_t{T} * rank * 4);
  WIDE_ALLOC(w.mixed, size_t{T} * hidden * 4);
  WIDE_ALLOC(w.inject, size_t{T} * hc * parts * 4);
  WIDE_ALLOC(w.block_out, size_t{T} * hidden * 4);
  WIDE_ALLOC(w.x_half, size_t{T} * hidden * 2);
  WIDE_ALLOC(w.x_q8t, rk::Q8TiledBytes(T, std::max({hc_dim, q_dim, value_dim, hidden})));
  WIDE_ALLOC(w.stage, stage_floats * 4);
  WIDE_ALLOC(w.router, size_t{T} * (experts + 1) * 4);
  WIDE_ALLOC(w.ids, slots * 4);
  WIDE_ALLOC(w.weights, slots * 4);
  WIDE_ALLOC(w.counts, size_t{experts} * 4);
  WIDE_ALLOC(w.bounds, size_t{experts + 1} * 4);
  WIDE_ALLOC(w.cursors, size_t{experts} * 4);
  const size_t compact = rk::RoutedCompactRows(slots, experts);
  WIDE_ALLOC(w.rows_token, compact * 4);
  WIDE_ALLOC(w.rows_slot, compact * 4);
  w.tiles_capacity = (slots + size_t{experts} * 15) / 16 + experts + 1;
  WIDE_ALLOC(w.tiles, w.tiles_capacity * 4);
  WIDE_ALLOC(w.shexp_a, size_t{T} * sff * 4);
  WIDE_ALLOC(w.shexp_b, size_t{T} * sff * 4);
  WIDE_ALLOC(w.shexp_out, size_t{T} * hidden * 4);
  WIDE_ALLOC(w.shexp_half, size_t{T} * sff * 2);
  const size_t stride = size_t{mask_words} * 32;
  w.scores_floats = std::max(size_t{kMaxRows} * stride, std::min(size_t{5} * 1024 * 1024, size_t{512} * stride));
  WIDE_ALLOC(w.scores, w.scores_floats * 4);
#undef WIDE_ALLOC
  // Carve the union.
  float* cursor = w.stage;
  const auto take = [&](size_t count) {
    float* r = cursor;
    cursor += count;
    return r;
  };
  w.hc_gate = w.stage + size_t{T} * linear_projection;
  w.qkvz = take(size_t{T} * linear_projection);
  w.alpha_beta = take(size_t{T} * 2 * v_heads);
  w.conv_scratch = take(size_t{T + conv_kernel} * channels);
  w.qn = take(size_t{T} * key_dim);
  w.kn = take(size_t{T} * key_dim);
  w.raw = take(size_t{T} * value_dim);
  w.gdn_out = take(size_t{T} * value_dim);
  cursor = w.stage;
  w.qg = take(size_t{T} * (2 * q_dim + 2 * kv_dim));
  w.q = take(size_t{T} * q_dim);
  w.attn_gate = take(size_t{T} * q_dim);
  take(size_t{T} * kv_dim * 2);  // k, v of the unpacked fallback (unused)
  w.iq = take(size_t{T} * idx_heads * idx_dim);
  w.ik = take(size_t{T} * idx_dim);
  w.mask = reinterpret_cast<uint32_t*>(take(size_t{T} * mask_words));
  w.ctx = take(size_t{T} * q_dim);
  cursor = w.stage;
  w.up_e = reinterpret_cast<__half*>(take((slots * ff * 2 + 3) / 4));
  w.down_e = reinterpret_cast<__half*>(take((slots * hidden * 2 + 3) / 4));
  return cudaSuccess;
}

gufo_cuda_status gufo_cuda_stage::BuildWide(const Config* c) {
  using namespace gufo::cuda::plugin_internal::stage;
  const uint32_t T = c->max_wide_rows;
  if (T < kWideMin || T > 16384 || T % 4 != 0)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "layer stage: max_wide_rows must be 96..16384 and a multiple of 4");
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  const uint64_t before = scratch_bytes;
  cudaError_t e = WideLayout(c);
  if (e != cudaSuccess) return FailCuda(e, "wide scratch");
  // Pinned bookkeeping and events.
  if ((e = cudaHostAlloc(reinterpret_cast<void**>(&w.counts_host), size_t{experts} * 4, cudaHostAllocPortable)) != cudaSuccess ||
      (e = cudaHostAlloc(reinterpret_cast<void**>(&w.tiles_host), w.tiles_capacity * 4, cudaHostAllocPortable)) != cudaSuccess ||
      (e = cudaEventCreateWithFlags(&w.counts_ready, cudaEventDisableTiming)) != cudaSuccess)
    return FailCuda(e, "wide pinned buffers");
  if ((e = cudaStreamCreateWithFlags(&up_stream, cudaStreamNonBlocking)) != cudaSuccess ||
      (e = cudaStreamCreateWithFlags(&down_stream, cudaStreamNonBlocking)) != cudaSuccess)
    return FailCuda(e, "wide copy streams");
  for (cudaEvent_t* ev : {&up_done, &snap_done, &down_done[0], &down_done[1], &down_done[2]})
    if ((e = cudaEventCreateWithFlags(ev, cudaEventDisableTiming)) != cudaSuccess) return FailCuda(e, "wide copy events");
  const char* prof = std::getenv("GUFO_CUDA_STAGE_WIDE_PROFILE");
  if (prof != nullptr && prof[0] != '\0' && prof[0] != '0') {
    prof_on = true;
    prof_ev.resize(8192);
    prof_cat.resize(8192);
    for (auto& ev : prof_ev)
      if ((e = cudaEventCreate(&ev)) != cudaSuccess) {
        prof_on = false;
        break;
      }
  }
  wide_rows = T;
  wide_scratch = scratch_bytes - before;
  stats.wide_scratch_bytes = wide_scratch;
  if (std::getenv("GUFO_CUDA_STAGE_QUIET") == nullptr)
    std::fprintf(stderr, "[cuda-stage] wide scratch: %u rows, %.1f MiB (%.0f KiB per row)\n", T,
                 static_cast<double>(wide_scratch) / (1 << 20), static_cast<double>(wide_scratch) / T / 1024.0);
  return GUFO_CUDA_OK;
}

gufo_cuda_status gufo_cuda_stage::RegisterHost(void* ptr, uint64_t bytes) {
  if (ptr == nullptr || bytes == 0) return Fail(GUFO_CUDA_INVALID_ARGUMENT, "register_host_buffer: null or empty range");
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  for (const HostRange& r : registered)
    if (r.p == ptr) return GUFO_CUDA_OK;
  const cudaError_t e = cudaHostRegister(ptr, bytes, cudaHostRegisterPortable);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return Fail(GUFO_CUDA_INTERNAL, std::string("register_host_buffer: ") + cudaGetErrorString(e));
  }
  registered.push_back({static_cast<char*>(ptr), bytes});
  return GUFO_CUDA_OK;
}

void gufo_cuda_stage::UnregisterHost(void* ptr) {
  DeviceScope scope(device);
  for (size_t i = 0; i < registered.size(); ++i)
    if (registered[i].p == ptr) {
      (void)cudaStreamSynchronize(stream);
      (void)cudaHostUnregister(registered[i].p);
      registered.erase(registered.begin() + static_cast<std::ptrdiff_t>(i));
      return;
    }
}

void gufo_cuda_stage::ProfSettle() {
  if (!prof_on || prof_used < 2) {
    prof_used = 0;
    return;
  }
  for (size_t i = 1; i < prof_used; ++i) {
    float ms = 0.0F;
    if (cudaEventElapsedTime(&ms, prof_ev[i - 1], prof_ev[i]) == cudaSuccess) prof_us[prof_cat[i]] += static_cast<double>(ms) * 1000.0;
  }
  prof_used = 0;
}

void gufo_cuda_stage::ProfSummary() {
  if (!prof_on || prof_chunks == 0) return;
  double total = 0;
  for (double v : prof_us) total += v;
  std::string line;
  char buf[96];
  for (int i = 0; i < kCatCount; ++i) {
    std::snprintf(buf, sizeof buf, " %s %.1f ms (%.1f%%);", kWideCatName[i], prof_us[i] / 1000.0, total > 0 ? 100.0 * prof_us[i] / total : 0.0);
    line += buf;
  }
  std::fprintf(stderr,
               "[cuda-stage] wide profile (%llu chunks, %llu rows, GPU %.1f ms total = %.2f ms per 1000 rows):%s\n",
               static_cast<unsigned long long>(prof_chunks), static_cast<unsigned long long>(prof_rows), total / 1000.0,
               prof_rows != 0 ? total / 1000.0 / (static_cast<double>(prof_rows) / 1000.0) : 0.0, line.c_str());
}

// Called from the consumer's thread while the stage may be computing: touches only the slot's event.
gufo_cuda_status gufo_cuda_stage::WideWait(uint32_t slot) {
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return GUFO_CUDA_INTERNAL;
  return cudaEventSynchronize(down_done[slot]) == cudaSuccess ? GUFO_CUDA_OK : GUFO_CUDA_INTERNAL;
}

void gufo_cuda_stage::WideFlush() {
  DeviceScope scope(device);
  if (up_stream != nullptr) (void)cudaStreamSynchronize(up_stream);
  if (down_stream != nullptr) (void)cudaStreamSynchronize(down_stream);
  pre_in = nullptr;
}

// ---- helpers --------------------------------------------------------------------------------------------------------

// F16 (or BF16) copy of `x` rows in w.x_half. Only the mixer's output is cached (the mixer invalidates the caches).
bool gufo_cuda_stage::WPrepHalf(const float* x, uint32_t n, uint32_t cols, bool bf16) {
  const bool cacheable = x == w.mixed;
  if (cacheable && wst.half_src == x && wst.half_cols == cols && wst.half_bf16 == bf16) return true;
  rk::NarrowActivations(x, w.x_half, bf16, size_t{n} * cols, stream);
  wst.half_src = cacheable ? x : nullptr;
  wst.half_cols = cols;
  wst.half_bf16 = bf16;
  return true;
}

bool gufo_cuda_stage::WPrepQ8t(const float* x, uint32_t n, uint32_t cols) {
  const bool cacheable = x == w.mixed;
  if (cacheable && wst.q8t_src == x && wst.q8t_cols == cols) return true;
  rk::QuantizeQ8Tiled(x, w.x_q8t, n, cols, stream);
  wst.q8t_src = cacheable ? x : nullptr;
  wst.q8t_cols = cols;
  return true;
}

// Executor::Dense for wide batches: out[t][m] = W x[t].
bool gufo_cuda_stage::WDense(const Dev& wt, const float* x, float* out, uint32_t n, const char* what) {
  switch (wt.type) {
    case st::kQ8_0:
      if (wt.rows >= 2048 && wt.cols <= 2560 && wt.cols <= hidden) {  // the F16 route (kDenseF16MinRows / MaxCols)
        WPrepHalf(x, n, wt.cols, false);
        return Check(rk::DenseF16Gemm(wt.p, w.x_half, out, n, wt.rows, wt.cols, stream), what);
      }
      WPrepQ8t(x, n, wt.cols);
      return Check(rk::W8A8Gemm(wt.p, w.x_q8t, out, n, wt.rows, wt.cols, stream), what);
    case st::kF16:
      WPrepHalf(x, n, wt.cols, false);
      return Check(rk::UnquantizedF16Gemm(wt.p, w.x_half, out, n, wt.rows, wt.cols, stream), what);
    case st::kBF16:
      WPrepHalf(x, n, wt.cols, true);
      return Check(rk::DenseBf16Gemm(wt.p, w.x_half, out, n, wt.rows, wt.cols, stream), what);
    case st::kF32:
      rk::SmallGemm(wt.p, rk::WeightType::kF32, x, out, n, wt.rows, wt.cols, stream);
      return true;
    default:
      return Check(false, what);
  }
}

// ---- hyper-connection mixer / combine -------------------------------------------------------------------------------

// Executor::HcMix, wide route. After a combine that produced an F16 norm (wst.norm == kF16) the projections are the fused F16
// kernels; otherwise (the first mixer of a chunk) the F32 route. Leaves mixed (F32 and F16, and the tiled Q8 rows when
// `want_q8`) and inject (HcInjectPartsVec4 partial sums per stream) for the block that follows.
bool gufo_cuda_stage::WMix(const MixerDev& m, uint32_t n, bool want_q8) {
  wst.half_src = nullptr;
  wst.q8t_src = nullptr;
  if (wst.norm == WideState::kF16) {
    if (!Check(rk::HcDownF16Gemm(m.down.p, w.xn_q8t, reinterpret_cast<__half*>(w.hc_gate), n, rank, hc_dim, stream),
               "HC down projection (F16)") ||
        !Check(rk::HcMixF16Gemm(m.up.p, reinterpret_cast<const __half*>(w.hc_gate), w.xn_half, m.inject.f32(), w.mixed, w.x_half,
                                want_q8 ? w.x_q8t : nullptr, w.inject, n, hidden, rank, stream),
               "HC up projection and mixer (F16)"))
      return false;
    wst.half_src = w.mixed;
    wst.half_cols = hidden;
    wst.half_bf16 = false;
    if (want_q8) {
      wst.q8t_src = w.mixed;
      wst.q8t_cols = hidden;
    }
  } else {
    if (wst.norm == WideState::kNone) rk::RmsNormRows(w.res, m.norm.f32(), w.xn, n, hc_dim, hc, eps, stream);
    rk::QuantizeQ8Tiled(w.xn, w.x_q8t, n, hc_dim, stream);
    if (!Check(rk::W8A8Gemm(m.down.p, w.x_q8t, w.lo, n, rank, hc_dim, stream), "HC down projection")) return false;
    rk::SiluScale(w.lo, 1.0F / static_cast<float>(hc), size_t{n} * rank, stream);
    rk::NarrowActivations(w.lo, w.x_half, false, size_t{n} * rank, stream);
    if (!Check(rk::DenseF16Gemm(m.up.p, w.x_half, w.hc_gate, n, hc_dim, rank, stream), "HC up projection")) return false;
    rk::HcMixEpilogueVec4(w.xn, w.hc_gate, m.inject.f32(), w.mixed, w.inject, n, hidden, hc, stream);
  }
  wst.inject_parts = rk::HcInjectPartsVec4(hidden);
  wst.norm = WideState::kNone;
  return true;
}

// res += block_out * 2 sigmoid(inject / streams); with `gamma` also the next mixer's grouped norm (F16 + tiled Q8 rows when the
// fused kernel takes the geometry, else F32).
void gufo_cuda_stage::WCombine(const float* gamma, uint32_t n) {
  wst.norm = WideState::kNone;
  if (gamma != nullptr) {
    // The return value means "residual update deferred" (only with defer_w): not used here; the update is applied and the
    // next mixer's norm written as F16 + tiled Q8 rows either way.
    (void)rk::HcCombineF16(w.res, w.block_out, w.inject, wst.inject_parts, gamma, w.xn_half, w.xn_q8t, n, hidden, hc, eps, stream);
    wst.norm = WideState::kF16;
    return;
  }
  rk::HcCombine(w.res, w.block_out, w.inject, wst.inject_parts, nullptr, w.xn, n, hidden, hc, eps, stream);
}

// ---- Gated DeltaNet block -------------------------------------------------------------------------------------------

bool gufo_cuda_stage::WLinear(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n) {
  auto& ls = s->lin[il - a];
  const uint32_t stride = l.ssm_in.rows;
  WPrepHalf(w.mixed, n, hidden, false);
  // The projection with the four-tap convolution in its LDS tile; `convolved` rows land in conv_scratch.
  bool convolved = rk::DenseF16SsmGemm(l.ssm_in.p, w.x_half, l.ssm_conv1d.f32(), ls.conv, w.qkvz, w.conv_scratch, n, stride, hidden,
                                       channels, conv_kernel, stream);
  if (!convolved && !Check(rk::DenseF16Gemm(l.ssm_in.p, w.x_half, w.qkvz, n, stride, hidden, stream), "SSM input projection"))
    return false;
  Mark(kCatGdnProj);
  if (!Check(rk::UnquantizedF16Gemm(l.ssm_alpha_beta.p, w.x_half, w.alpha_beta, n, l.ssm_alpha_beta.rows, l.ssm_alpha_beta.cols,
                                    stream),
             "GDN alpha/beta projection"))
    return false;
  const uint32_t half_stride = n >= 1024 ? value_dim + 32 : 0;
  auto* out_half = reinterpret_cast<__half*>(w.gdn_out);
  if (!Check(rk::GatedDeltaNet(w.qkvz, stride, w.qkvz + channels, stride, w.alpha_beta, l.ssm_conv1d.f32(), l.ssm_a.f32(),
                               l.ssm_dt.f32(), l.ssm_norm.f32(), ls.conv, w.conv_scratch, w.qn, w.kn, w.raw, ls.state, w.gdn_out,
                               nullptr, rk::RollbackRows{}, rk::RollbackRows{}, n, k_heads, v_heads, d, conv_kernel,
                               /*row_split*/ true, convolved, eps, stream, out_half, rk::GdnCheckpoint{}, half_stride, nullptr,
                               nullptr, nullptr, rk::GdnAlphaBeta{}, rk::GdnPending{}),
             "DeltaNet launch"))
    return false;
  Mark(kCatGdn);
  return Check(rk::DenseF16Gemm(l.ssm_out.p, out_half, w.block_out, n, hidden, value_dim, stream, half_stride),
               "SSM output projection");
}

// ---- full attention with the sparse indexer ----------------------------------------------------------------------------

bool gufo_cuda_stage::WAttention(const LayerDev& l, gufo_cuda_stage_session* s, uint32_t il, uint32_t n, uint32_t start, bool sparse,
                                 uint32_t pool_grid) {
  auto& at = s->att[il - a];
  const uint32_t* pos = &ctl->position;
  const uint32_t* first_block = &ctl->blocks;
  WPrepHalf(w.mixed, n, hidden, false);
  bool prepared = rk::AttentionF16Gemm(l.attn_qkv.p, w.x_half, l.attn_q_norm.f32(), l.attn_k_norm.f32(), w.q, w.attn_gate, at.k,
                                       at.v, n, pos, theta, eps, heads, hidden, stream, nullptr, yarn);
  if (!prepared) {
    if (!WDense(l.attn_qkv, w.mixed, w.qg, n, "attention QKV projection")) return false;
    prepared = rk::PrepareAttention(w.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(), w.q, w.attn_gate, at.k, at.v, n,
                                    heads, kv_heads, head_dim, rotary, pos, theta, eps, stream, nullptr, true, yarn);
    if (!Check(prepared, "attention preparation")) return false;
  }
  Mark(kCatAttnProj);
  // Raw indexer keys to the ring; pooling and selection once a query can see more than the budget.
  if (!WDense(l.indexer_k, w.mixed, w.ik, n, "indexer key projection")) return false;
  rk::StoreRows(w.ik, at.index_k, n, idx_dim, pos, s->capacity, stream);
  const uint32_t* mask = nullptr;
  if (sparse) {
    if (!WDense(l.indexer_q, w.mixed, w.iq, n, "indexer query projection")) return false;
    rk::RmsNormRows(w.iq, l.indexer_q_norm.f32(), w.iq, n * idx_heads, idx_dim, 1, eps, stream);
    rk::Rope(w.iq, n, idx_heads, idx_dim, rotary, pos, theta, stream, nullptr, yarn);
    rk::PoolIndexerBlocks(at.index_k, l.indexer_k_norm.f32(), at.block_k, first_block, pos, n, pool_grid, ratio, idx_dim, rotary,
                          theta, eps, s->capacity, stream, nullptr, yarn);
    const uint32_t blocks = (start + n + ratio - 1) / ratio;
    const uint32_t max_blocks = (blocks + 31) / 32 * 32;
    const uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(512, w.scores_floats / max_blocks));
    if (chunk == 0) return Check(false, "select scores scratch");
    for (uint32_t t0 = 0; t0 < n; t0 += chunk) {
      const uint32_t m = std::min(chunk, n - t0);
      rk::SelectBlocks(w.iq + size_t{t0} * idx_heads * idx_dim, at.block_k, w.mask + size_t{t0} * mask_words, w.scores, m, pos, t0,
                       idx_heads, idx_dim, ratio, top_k / ratio, mask_words, max_blocks, stream, (start + t0 + m) / ratio);
    }
    mask = w.mask;
  }
  Mark(kCatIndexer);
  // Queries before the token budget always take the dense tiles (so a position's arithmetic does not depend on the chunking).
  const auto at_row = [&](uint32_t row) { return size_t{row} * q_dim; };
  const uint32_t dense_rows = mask != nullptr && start < top_k ? std::min(n, top_k - start) : 0;
  bool attended = (dense_rows == n || rk::WmmaCausalAttention(w.q + at_row(dense_rows), w.attn_gate + at_row(dense_rows), at.k, at.v,
                                                              mask ? mask + size_t{dense_rows} * mask_words : nullptr, mask_words,
                                                              w.ctx + at_row(dense_rows), n - dense_rows, start + dense_rows, heads,
                                                              kv_heads, head_dim, ratio, stream, false)) &&
                  (dense_rows == 0 || rk::WmmaCausalAttention(w.q, w.attn_gate, at.k, at.v, nullptr, mask_words, w.ctx, dense_rows,
                                                              start, heads, kv_heads, head_dim, ratio, stream, false));
  if (!attended) {
    // Per-token attention (the context exceeds the WMMA kernel's limit).
    rk::Attention(w.q, at.k, at.v, mask, mask_words, w.ctx, nullptr, kAttnSplits, n, pos, heads, kv_heads, head_dim, ratio, stream,
                  nullptr, nullptr, 0, top_k);
    rk::SigmoidMul(w.ctx, w.attn_gate, size_t{n} * q_dim, stream);
  }
  Mark(kCatAttn);
  return WDense(l.attn_out, w.ctx, w.block_out, n, "attention output projection");
}

// ---- MoE ---------------------------------------------------------------------------------------------------------------

bool gufo_cuda_stage::WMoe(const LayerDev& l, uint32_t n) {
  const size_t slots = size_t{n} * used;
  if (!WDense(l.router, w.mixed, w.router, n, "router")) return false;
  rk::RouterTopK(w.router, experts + 1, w.ids, w.weights, n, experts, used, stream);
  rk::ExpertCounts(w.ids, w.counts, n, experts, used, stream);
  cudaError_t e;
  // A kernel store into the pinned host words, not a memcpy: the residual download of the previous chunk is using the
  // copy engine in this direction.
  PublishWords<<<(experts + 255) / 256, 256, 0, stream>>>(w.counts, w.counts_host, experts);
  if ((e = cudaEventRecord(w.counts_ready, stream)) != cudaSuccess) {
    FailCuda(e, "expert counts download");
    return false;
  }
  rk::RoutedCompact(w.ids, w.counts, w.bounds, w.cursors, w.rows_token, w.rows_slot, n, used, experts, stream);
  Mark(kCatRouter);
  // Shared expert (queued before the host waits for the counts, so the GPU has work while the tile map is built).
  if (!WDense(l.shexp_gate, w.mixed, w.shexp_a, n, "shared expert gate") ||
      !WDense(l.shexp_up, w.mixed, w.shexp_b, n, "shared expert up"))
    return false;
  rk::SwigluHalf(w.shexp_a, w.shexp_b, w.shexp_half, size_t{n} * sff, stream);
  if (!Check(rk::DenseF16Gemm(l.shexp_down.p, w.shexp_half, w.shexp_out, n, hidden, sff, stream), "shared expert down projection"))
    return false;
  Mark(kCatShared);
  // Tile map from the counts: 128-row tiles serve the paired gate/up and the down projections.
  const auto t0 = std::chrono::steady_clock::now();
  if ((e = cudaEventSynchronize(w.counts_ready)) != cudaSuccess) {
    FailCuda(e, "expert counts");
    return false;
  }
  wait_us_chunk += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  uint64_t routed = 0;
  size_t n_tiles = 0;
  for (uint32_t x = 0; x < experts; ++x) {
    routed += w.counts_host[x];
    for (uint32_t j = 0; j < (w.counts_host[x] + 127) / 128; ++j) {
      if (n_tiles >= w.tiles_capacity) return Check(false, "routed tile map capacity");
      w.tiles_host[n_tiles++] = static_cast<int32_t>(x | (j << 16));
    }
  }
  if (routed != slots || n_tiles == 0) {
    Fail(GUFO_CUDA_INTERNAL, "router selected no expert for " + std::to_string(slots - routed) + " of " + std::to_string(slots) +
                                 " token slots: non-finite router logits");
    return false;
  }
  if ((e = cudaMemcpyAsync(w.tiles, w.tiles_host, n_tiles * 4, cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
    FailCuda(e, "routed tile map upload");
    return false;
  }
  WPrepHalf(w.mixed, n, hidden, false);  // the routed GEMMs read the mixer's F16 rows
  const auto gate_type = static_cast<rk::WeightType>(l.gate_exps.type);
  const auto down_type = static_cast<rk::WeightType>(l.down_exps.type);
  if (!Check(rk::RoutedGatedF16Gemm(l.gate_exps.p, l.up_exps.p, gate_type, w.x_half, w.tiles, static_cast<uint32_t>(n_tiles), w.bounds,
                                    w.rows_token, w.rows_slot, w.up_e, ff, hidden, stream),
             "routed gate/up GEMM") ||
      !Check(rk::RoutedF16Gemm(l.down_exps.p, down_type, w.up_e, w.tiles, static_cast<uint32_t>(n_tiles), 128, w.bounds, w.rows_slot,
                               w.rows_slot, nullptr, nullptr, w.down_e, hidden, ff, stream),
             "routed down GEMM"))
    return false;
  Mark(kCatRouted);
  rk::MoeEpilogueVec4F16(w.down_e, w.weights, w.shexp_out, w.router + experts, experts + 1, w.block_out, n, used, hidden, stream);
  return true;
}

// ---- the pass ----------------------------------------------------------------------------------------------------------

gufo_cuda_status gufo_cuda_stage::ForwardWide(gufo_cuda_stage_session* s, uint32_t n, const uint32_t* positions, const float* in,
                                              float* out, uint32_t flags, const float* next_in, uint32_t next_rows,
                                              const uint32_t* next_ready, int slot) {
  if (poisoned) return Fail(GUFO_CUDA_DEVICE_LOST, "stage poisoned by an earlier CUDA failure: " + error);
  if (s == nullptr || s != session || in == nullptr || out == nullptr || positions == nullptr)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "forward_wide: null or unknown argument");
  if (wide_rows == 0) return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "forward_wide: the stage was created without a wide route");
  if (n == 0 || n > wide_rows)
    return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "forward_wide: " + std::to_string(n) + " rows (1.." + std::to_string(wide_rows) + ")");
  if ((flags & GUFO_CUDA_STAGE_FORWARD_SPECULATIVE) != 0)
    return Fail(GUFO_CUDA_INVALID_ARGUMENT, "forward_wide keeps no rollback rows");
  const uint32_t start = s->position;
  for (uint32_t i = 0; i < n; ++i)
    if (positions[i] != start + i)
      return Fail(GUFO_CUDA_INVALID_ARGUMENT, "forward_wide: positions must continue the session (expected " +
                                                  std::to_string(start + i) + ", got " + std::to_string(positions[i]) + ")");
  if (start + n > s->max_context) return Fail(GUFO_CUDA_UNSUPPORTED_SHAPE, "forward_wide: session context is full");
  if (n < kWideMin) {  // a tail: the 8-row route in slices
    for (uint32_t off = 0; off < n; off += kMaxRows) {
      const uint32_t m = std::min(kMaxRows, n - off);
      const gufo_cuda_status r =
          Forward(s, m, positions + off, in + size_t{off} * hc_dim, out + size_t{off} * hc_dim, 0);
      if (r != GUFO_CUDA_OK) return r;
    }
    return GUFO_CUDA_OK;
  }
  const auto wall0 = std::chrono::steady_clock::now();
  const bool sparse = ratio > 0 && start + n > top_k;
  const uint32_t complete = ratio > 0 ? (start + n) / ratio : 0;
  const uint32_t pool_grid = sparse && complete > s->blocks ? complete - s->blocks : 0;
  DeviceScope scope(device);
  if (scope.status != cudaSuccess) return FailCuda(scope.status, "cudaSetDevice");
  const size_t bytes = size_t{n} * hc_dim * 4;
  cudaError_t e;
  const float* src = in;
  if (!IsRegistered(in, bytes)) {
    if (wpin_in == nullptr && (e = cudaHostAlloc(reinterpret_cast<void**>(&wpin_in), size_t{wide_rows} * hc_dim * 4,
                                                  cudaHostAllocPortable)) != cudaSuccess)
      return FailCuda(e, "wide staging buffer");
    std::memcpy(wpin_in, in, bytes);
    src = wpin_in;
  }
  float* dst = out;
  const bool out_registered = IsRegistered(out, bytes);
  if (!out_registered) {
    if (wpin_out == nullptr && (e = cudaHostAlloc(reinterpret_cast<void**>(&wpin_out), size_t{wide_rows} * hc_dim * 4,
                                                   cudaHostAllocPortable)) != cudaSuccess)
      return FailCuda(e, "wide staging buffer");
    dst = wpin_out;
  }
  ctl_host->position = start;
  ctl_host->blocks = s->blocks;
  wait_us_chunk = 0;
  prof_used = 0;
  if ((e = cudaMemcpyAsync(ctl, ctl_host, sizeof(Control), cudaMemcpyHostToDevice, stream)) != cudaSuccess ||
      (e = cudaEventRecord(ev0, stream)) != cudaSuccess)
    return FailCuda(e, "wide control upload");
  Mark(kCatCopy);
  if (pre_in == in && pre_rows == n) {  // uploaded while the previous call computed
    std::swap(w.res, w.res_next);
    e = cudaStreamWaitEvent(stream, up_done, 0);
  } else {
    if (pre_in != nullptr) (void)cudaStreamSynchronize(up_stream);
    e = cudaMemcpyAsync(w.res, src, bytes, cudaMemcpyHostToDevice, stream);
  }
  pre_in = nullptr;
  if (e != cudaSuccess) return FailCuda(e, "wide input copy");
  const size_t next_bytes = size_t{next_rows} * hc_dim * 4;
  bool want_next = next_in != nullptr && next_ready != nullptr && next_rows >= kWideMin && next_rows <= wide_rows &&
                   IsRegistered(next_in, next_bytes);
  // Starts the upload of the following call's rows once the producer says they are written.
  const auto prefetch = [&]() -> cudaError_t {
    if (!want_next || __atomic_load_n(next_ready, __ATOMIC_ACQUIRE) == 0) return cudaSuccess;
    want_next = false;
    cudaError_t pe = cudaMemcpyAsync(w.res_next, next_in, next_bytes, cudaMemcpyHostToDevice, up_stream);
    if (pe == cudaSuccess) pe = cudaEventRecord(up_done, up_stream);
    if (pe != cudaSuccess) return pe;
    pre_in = next_in;
    pre_rows = next_rows;
    return cudaSuccess;
  };
  Mark(kCatCopy);
  wst = WideState{};
  for (uint32_t il = a; il < b; ++il) {
    const LayerDev& l = layers[il - a];
    const uint32_t dn = std::min(n, kMaxRows);  // debug: the first rows
    if ((e = prefetch()) != cudaSuccess) return FailCuda(e, "wide input prefetch");
    bool ok = WMix(l.hc_attn, n, false);
    Mark(kCatMixer);
    DebugSub(il, 0, w.mixed, dn, hidden);
    ok = ok && (l.linear ? WLinear(l, s, il, n) : WAttention(l, s, il, n, start, sparse, pool_grid));
    Mark(kCatGdnOut);
    DebugSub(il, 1, w.block_out, dn, hidden);
    if (!ok) {
      (void)cudaStreamSynchronize(stream);
      return error.empty() ? Fail(GUFO_CUDA_INTERNAL, "wide layer failed") : GUFO_CUDA_INTERNAL;
    }
    WCombine(l.hc_ffn.norm.f32(), n);
    Mark(kCatCombine);
    DebugSub(il, 2, w.res, dn, hc_dim);
    if (!WMix(l.hc_ffn, n, true)) {
      (void)cudaStreamSynchronize(stream);
      return error.empty() ? Fail(GUFO_CUDA_INTERNAL, "wide mixer failed") : GUFO_CUDA_INTERNAL;
    }
    Mark(kCatMixer);
    if (!WMoe(l, n)) {
      (void)cudaStreamSynchronize(stream);
      return error.empty() ? Fail(GUFO_CUDA_INTERNAL, "wide MoE failed") : GUFO_CUDA_INTERNAL;
    }
    Mark(kCatCombine);  // the epilogue
    DebugSub(il, 3, w.mixed, dn, hidden);
    DebugSub(il, 4, w.block_out, dn, hidden);
    DebugSub(il, 5, reinterpret_cast<const float*>(w.ids), dn, used);
    DebugSub(il, 6, w.router, dn, experts + 1);
    WCombine(il + 1 < b ? layers[il + 1 - a].hc_attn.norm.f32() : nullptr, n);
    Mark(kCatCombine);
  }
  if ((e = cudaGetLastError()) != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    return FailCuda(e, "wide forward launch");
  }
  if ((e = cudaEventRecord(ev1, stream)) != cudaSuccess) return FailCuda(e, "wide forward end");
  if (slot >= 0 && out_registered) {
    // Snapshot on the card (after any earlier download of the snapshot buffer), download on its own stream.
    for (cudaEvent_t ev : down_done)
      if ((e = cudaStreamWaitEvent(stream, ev, 0)) != cudaSuccess) return FailCuda(e, "wide output order");
    if ((e = cudaMemcpyAsync(w.res_out, w.res, bytes, cudaMemcpyDeviceToDevice, stream)) != cudaSuccess ||
        (e = cudaEventRecord(snap_done, stream)) != cudaSuccess ||
        (e = cudaStreamWaitEvent(down_stream, snap_done, 0)) != cudaSuccess)
      return FailCuda(e, "wide output copy");
    if ((e = cudaMemcpyAsync(dst, w.res_out, bytes, cudaMemcpyDeviceToHost, down_stream)) != cudaSuccess ||
        (e = cudaEventRecord(down_done[slot], down_stream)) != cudaSuccess)
      return FailCuda(e, "wide output copy");
  } else if ((e = cudaMemcpyAsync(dst, w.res, bytes, cudaMemcpyDeviceToHost, stream)) != cudaSuccess) {
    return FailCuda(e, "wide output copy");
  }
  Mark(kCatCopy);
  if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return FailCuda(e, "wide forward");
  if (!out_registered) std::memcpy(out, wpin_out, bytes);
  if (sub_pin != nullptr && sub_host != nullptr) std::memcpy(sub_host, sub_pin, size_t{7} * kMaxRows * hc_dim * 4);
  float ms = 0.0F;
  if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess) stats.wide_gpu_us_total += static_cast<double>(ms) * 1000.0;
  stats.wide_wall_us_total += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - wall0).count();
  stats.wide_wait_us_total += wait_us_chunk;
  stats.wide_forwards += 1;
  stats.wide_rows += n;
  stats.forwards += 1;
  stats.rows += n;
  if (prof_on) {
    ProfSettle();
    ++prof_chunks;
    prof_rows += n;
  }
  s->position = start + n;
  if (sparse) s->blocks = complete;
  s->spec_base = start;
  s->spec_n = 0;
  return GUFO_CUDA_OK;
}
