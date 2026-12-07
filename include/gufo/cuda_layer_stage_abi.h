/* ABI of the CUDA layer stage (Track L): a contiguous range [a,b) of the trunk layers of a qwen4exp model (Qwen4-35B-A3B)
 * run on an RTX 50 series card with the same device kernels as the ROCm engine.
 *
 * Obtained through gufo_cuda_plugin_v1::create_layer_stage(config, out_stage): `config` points to a
 * gufo_cuda_stage_config, `out_stage` receives the opaque gufo_cuda_stage*, and the plugin stores the table of
 * operations in *config->out_ops (valid until destroy()). Same conventions as cuda_plugin_abi.h: plain C, versioned
 * `size` fields (a consumer never reads a field beyond the size it was given), status codes of cuda_plugin_abi.h, nothing
 * throws across the boundary, a sticky CUDA error poisons the stage (GUFO_CUDA_DEVICE_LOST from then on).
 *
 * Weights: the host hands over every tensor in the form the ROCm DeviceModel keeps it on the device (the stage then
 * consumes the very same bytes as the ROCm engine):
 *   - norms, conv taps, dt/a/norm vectors: F32; hyper-connection `inject`: F32 rows [hc_count][hc_dim] (already expanded);
 *   - hc down/up, SSM output, attention output, shared expert: Q8_0; stacked SSM input [qkv ; gate] and stacked attention
 *     input [q|gate ; k ; v]: one Q8_0 tensor each (`ssm_in`, `attn_qkv`);
 *   - GDN alpha/beta stacked [alpha ; beta]: F16; router stacked [experts ; shared gate]: F16;
 *   - indexer q/k: F32, F16 or BF16;
 *   - routed experts: Q4_K or Q5_K gate/up, Q5_K, Q5_1 or Q8_0 down (a Q6_K tensor is re-encoded to Q8_0 by the host,
 *     as the ROCm upload does). Any other format is rejected at create with GUFO_CUDA_UNSUPPORTED_SHAPE.
 * `rows` x `cols` follows the GGUF convention (cols contiguous, `experts` stacked matrices). Tensors are read only
 * during create(); the pointers need not stay valid afterwards.
 *
 * State: one session per stage in v1 (config.sessions = 1). The stage tracks, per session, the position, the number of
 * pooled indexer blocks, the GDN states and the K/V of its attention layers. forward() appends rows at the session
 * position (positions[] must be position, position+1, ...); a verification forward (FLAG_SPECULATIVE, 2..8 rows) keeps the
 * rollback rows needed by rollback(). */
#ifndef GUFO_CUDA_LAYER_STAGE_ABI_H
#define GUFO_CUDA_LAYER_STAGE_ABI_H

#include <stddef.h>
#include <stdint.h>

#include "gufo/cuda_plugin_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GUFO_CUDA_LAYER_STAGE_ABI_VERSION 1u

typedef struct gufo_cuda_stage gufo_cuda_stage;                  /* opaque, owned by the plugin */
typedef struct gufo_cuda_stage_session gufo_cuda_stage_session;  /* opaque, owned by the plugin */

typedef struct gufo_cuda_stage_tensor {
  const void* data;     /* host memory, NULL = tensor absent */
  uint32_t type;        /* ggml type code: F32=0 F16=1 Q5_1=7 Q8_0=8 Q4_K=12 Q5_K=13 BF16=30 */
  uint32_t cols, rows, experts;  /* experts = 1 for a plain matrix */
  uint64_t bytes;       /* readable bytes at `data`; must equal the encoded size of the shape */
} gufo_cuda_stage_tensor;

typedef struct gufo_cuda_stage_mixer {
  gufo_cuda_stage_tensor norm;    /* F32 [hc_dim] */
  gufo_cuda_stage_tensor down;    /* Q8_0 [hc_low_rank rows][hc_dim cols] */
  gufo_cuda_stage_tensor up;      /* Q8_0 [hc_dim rows][hc_low_rank cols] */
  gufo_cuda_stage_tensor inject;  /* F32 [hc_count rows][hc_dim cols] */
} gufo_cuda_stage_mixer;

typedef struct gufo_cuda_stage_layer {
  uint32_t linear;                /* 1 = Gated DeltaNet layer, 0 = full attention layer */
  gufo_cuda_stage_mixer hc_attn, hc_ffn;
  /* Gated DeltaNet */
  gufo_cuda_stage_tensor ssm_in;          /* Q8_0 [channels + value_dim rows][hidden cols] */
  gufo_cuda_stage_tensor ssm_conv1d;      /* F32 [channels][kernel] */
  gufo_cuda_stage_tensor ssm_alpha_beta;  /* F16 [2 * v_heads rows][hidden cols] */
  gufo_cuda_stage_tensor ssm_dt, ssm_a, ssm_norm;  /* F32 */
  gufo_cuda_stage_tensor ssm_out;         /* Q8_0 [hidden rows][value_dim cols] */
  /* Full attention + sparse indexer */
  gufo_cuda_stage_tensor attn_qkv;        /* Q8_0 [(2 * heads + 2 * kv_heads) * head_dim rows][hidden cols] */
  gufo_cuda_stage_tensor attn_out;        /* Q8_0 [hidden rows][heads * head_dim cols] */
  gufo_cuda_stage_tensor attn_q_norm, attn_k_norm;  /* F32 [head_dim] */
  gufo_cuda_stage_tensor indexer_q, indexer_k;       /* F32/F16/BF16 [heads * dim rows | dim rows][hidden cols] */
  gufo_cuda_stage_tensor indexer_q_norm, indexer_k_norm;  /* F32 [indexer dim] */
  /* Mixture of experts (every layer) */
  gufo_cuda_stage_tensor router;          /* F16 [experts + 1 rows][hidden cols] */
  gufo_cuda_stage_tensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  gufo_cuda_stage_tensor shexp_gate, shexp_up, shexp_down;  /* Q8_0 */
} gufo_cuda_stage_layer;

typedef struct gufo_cuda_stage_ops gufo_cuda_stage_ops;

#define GUFO_CUDA_STAGE_STATE_GDN_CONV 1u
#define GUFO_CUDA_STAGE_STATE_GDN_STATE 2u
#define GUFO_CUDA_STAGE_STATE_KV_K 3u
#define GUFO_CUDA_STAGE_STATE_KV_V 4u
#define GUFO_CUDA_STAGE_STATE_INDEX_KEYS 5u
#define GUFO_CUDA_STAGE_STATE_BLOCK_KEYS 6u

typedef struct gufo_cuda_stage_config {
  uint32_t size;                  /* sizeof(gufo_cuda_stage_config) of the host */
  int32_t device_index;           /* CUDA ordinal (select_device_by_uuid_or_pci) */
  uint32_t first_layer, end_layer;  /* the range [a,b); a >= 2 (the stage never needs PLE / the n-gram table) */
  /* Model geometry (qwen4exp::Config) */
  uint32_t num_layers, hidden, hc_count, hc_low_rank, full_attention_interval;
  uint32_t num_heads, num_kv_heads, head_dim, rotary_dim;
  float rope_theta, rms_eps;
  uint32_t indexer_heads, indexer_head_dim, indexer_top_k, compress_ratio;
  uint32_t ssm_conv_kernel, ssm_head_dim, ssm_num_k_heads, ssm_num_v_heads;
  uint32_t num_experts, num_experts_used, expert_ff, shared_expert_ff;
  int32_t ple_layer;              /* -1 = none; must lie below first_layer */
  uint32_t max_rows;              /* 8 (decode-sized passes; larger inputs are fed in slices by the host) */
  uint32_t max_context;           /* default session capacity in tokens */
  uint32_t sessions;              /* 1 */
  const gufo_cuda_stage_layer* layer;  /* [end_layer - first_layer] */
  uint64_t weight_budget_bytes;   /* 0 = no limit; GUFO_CUDA_OUT_OF_MEMORY if the layers need more */
  const gufo_cuda_stage_ops** out_ops;  /* receives the operations table */
  /* Added later (read only when `size` covers them): the widest prefill chunk forward_wide() accepts. 0 = no wide route
   * (forward_wide then returns GUFO_CUDA_UNSUPPORTED_SHAPE); otherwise 96..16384, the plugin allocates its scratch for it
   * at create (about 0.27 MiB per row, plugin log line "wide scratch"). */
  uint32_t max_wide_rows;
  uint32_t reserved_u32;
  /* Added later (read only when `size` covers it): the number of device bytes the host's plan says create + create_session
   * will take (everything except the CUDA context). The plugin compares it with what it measured and logs
   * "[cuda-plugin] memory plan: planned X MiB, used Y MiB (free Z MiB)", with a WARNING and a breakdown on a difference
   * over 8 MiB. 0 = no plan to compare with. */
  uint64_t planned_bytes;
} gufo_cuda_stage_config;

/* Exact device-memory needs of a stage that do not depend on which layers it holds (plugin_v1.plan_layer_stage fills it
 * from the same code that allocates; nothing is allocated). Weights are the host's to add up: per tensor
 * align(bytes + tail, weight_align). Every device region is one cudaMalloc that the driver rounds up to alloc_granularity. */
typedef struct gufo_cuda_stage_memory_plan {
  uint32_t size;
  uint32_t reserved_u32;
  uint64_t scratch_bytes;          /* decode scratch (8 rows) */
  uint64_t wide_scratch_bytes;     /* wide (prefill) scratch for config->max_wide_rows, 0 without */
  uint64_t mmq_pool_bytes;         /* the quantized GEMM tier's scratch arena (one block) */
  uint64_t session_linear_bytes;   /* per linear layer: conv + recurrent state + rollback rows */
  uint64_t session_attention_bytes;/* per attention layer for config->max_context: K, V, indexer ring, pooled blocks */
  uint64_t weight_align;           /* every weight starts on this boundary */
  uint64_t weight_tail;            /* zero bytes after every weight */
  uint64_t alloc_granularity;      /* cudaMalloc rounds regions up to this */
} gufo_cuda_stage_memory_plan;

#define GUFO_CUDA_STAGE_FORWARD_SPECULATIVE 1u  /* verification pass: keep the rows rollback() needs */

typedef struct gufo_cuda_stage_stats {
  uint32_t size;
  uint64_t forwards;              /* forward() calls */
  uint64_t rows;                  /* rows processed */
  /* GPU time between the first and the last kernel of forward() (cudaEvent), by row count */
  uint64_t timed_forwards[9];     /* [n] n = 1..8 */
  double gpu_us_total[9];         /* [n] summed microseconds */
  uint64_t resident_bytes;        /* weights + scratch */
  uint64_t session_bytes;         /* state of one session at its capacity */
  /* Added later (the plugin copies min(size, its own sizeof) bytes): the wide route. */
  uint64_t wide_forwards;         /* forward_wide() calls that ran the wide kernels */
  uint64_t wide_rows;             /* rows they processed */
  double wide_gpu_us_total;       /* GPU time between the first and the last kernel (cudaEvent) */
  double wide_wall_us_total;      /* host wall time of the calls (input copy .. output copy) */
  double wide_wait_us_total;      /* host time spent waiting for the expert counts of a layer (a GPU bubble) */
  uint64_t wide_scratch_bytes;    /* scratch of the wide route */
} gufo_cuda_stage_stats;

struct gufo_cuda_stage_ops {
  uint32_t size;
  void (*destroy)(gufo_cuda_stage* s);
  gufo_cuda_status (*create_session)(gufo_cuda_stage* s, uint32_t max_context, gufo_cuda_stage_session** out);
  void (*destroy_session)(gufo_cuda_stage* s, gufo_cuda_stage_session* session);
  /* Position 0, GDN states and indexer pooling cleared (K/V need no clearing). */
  gufo_cuda_status (*reset_session)(gufo_cuda_stage* s, gufo_cuda_stage_session* session);
  /* Runs layers [first,end) over `n_rows` (1..max_rows) residual rows of hc_count * hidden F32 each. `positions[i]`
   * must equal the session position + i. Synchronous: returns when `out_residual` holds the rows leaving layer end-1.
   * `in_residual` and `out_residual` are ordinary host memory (the plugin stages them through its own pinned buffers). */
  gufo_cuda_status (*forward)(gufo_cuda_stage* s, gufo_cuda_stage_session* session, uint32_t n_rows,
                              const uint32_t* positions, const float* in_residual, float* out_residual, uint32_t flags);
  /* After a FLAG_SPECULATIVE forward of n rows, keeps the first `keep_rows` (1..n): GDN state and conv history are
   * restored to that prefix, position = start + keep_rows, pooled blocks above it are dropped. keep_rows == n is a no-op. */
  gufo_cuda_status (*rollback)(gufo_cuda_stage* s, gufo_cuda_stage_session* session, uint32_t keep_rows);
  gufo_cuda_status (*session_position)(const gufo_cuda_stage* s, const gufo_cuda_stage_session* session, uint32_t* position);
  const char* (*last_error)(const gufo_cuda_stage* s);   /* never NULL */
  uint64_t (*resident_bytes)(const gufo_cuda_stage* s);
  gufo_cuda_status (*get_stats)(const gufo_cuda_stage* s, gufo_cuda_stage_stats* out);
  /* Debugging: with a non-NULL `dst` (end-first layers x max_rows x hc_dim floats, ordinary host memory) every forward
   * also writes the residual rows leaving each layer there: layer i of the range at dst + i * max_rows * hc_dim. NULL
   * switches it off. */
  gufo_cuda_status (*set_debug_layers)(gufo_cuda_stage* s, float* dst);
  /* Debugging: with a non-NULL `dst` (7 x max_rows x hc_dim floats) every forward writes, for layer `layer` of the range,
   * slot 0 the mixer output before the attention/GDN block (hidden floats per row), 1 the block output, 2 the residual
   * after the block's combine (hc_dim floats), 3 the FFN mixer output, 4 the MoE block output, 5 the selected expert ids (n x used int32), 6 the router logits (n x (experts + 1)); slot i at
   * dst + i * max_rows * hc_dim. NULL switches it off. */
  gufo_cuda_status (*set_debug_sublayer)(gufo_cuda_stage* s, uint32_t layer, float* dst);
  /* State import (resynchronising a shadow session with the engine that owns the real one, or restoring a cache):
   * copies `rows` rows starting at row/position/block `first_row` from host memory into layer `layer`'s state.
   * kinds (GUFO_CUDA_STAGE_STATE_*): GDN_CONV / GDN_STATE take the whole tensor (rows = 1), KV_K / KV_V rows of
   * kv_heads * head_dim F16 per position, INDEX_KEYS rows of indexer_head_dim F32 per position (stored in the indexer's
   * raw key ring), BLOCK_KEYS rows of indexer_head_dim F16 per pooled block. */
  gufo_cuda_status (*import_state)(gufo_cuda_stage* s, gufo_cuda_stage_session* session, uint32_t layer, uint32_t kind,
                                   uint32_t first_row, uint32_t rows, const void* host);
  /* Sets the session's position and the number of pooled indexer blocks (after importing state up to there). */
  gufo_cuda_status (*set_position)(gufo_cuda_stage* s, gufo_cuda_stage_session* session, uint32_t position, uint32_t blocks);
  /* Debugging (teacher forcing): with a non-NULL `src` ((end-first) x max_rows x hc_dim floats, host memory, read during
   * forward) the stage replaces its residual before every layer but the first by src's rows of the layer before it, so
   * every layer is judged on the same input as the reference ran it. NULL switches it off. */
  gufo_cuda_status (*set_teacher_layers)(gufo_cuda_stage* s, const float* src);
  void* reserved[3];
  /* ---- added later; check ops->size >= offsetof(gufo_cuda_stage_ops, max_wide_rows) + sizeof(...) before use ---- */
  /* Wide (prefill) route: runs layers [first,end) over `n_rows` (1..max_wide_rows) residual rows, the same contract as
   * forward() (positions[i] == session position + i, state ends exactly where decode / forward() expect it: GDN state and
   * conv history at the chunk end, K/V and pooled indexer blocks appended, position advanced) but with the engine's wide
   * kernels (the ROCm prefill route). No rollback rows are kept (not speculative). Rows below 96 run through forward()'s
   * route in slices of 8. SYNCHRONOUS: returns when `out_residual_host` holds the rows leaving layer end-1; call it from
   * the host's stage thread. The two buffers may be the same pointer (in place). A buffer inside a range given to
   * register_host_buffer is copied directly by DMA, any other pointer is staged through plugin-owned pinned memory
   * (one extra memcpy per direction). At most one forward/forward_wide/rollback call at a time per stage. */
  gufo_cuda_status (*forward_wide)(gufo_cuda_stage* s, gufo_cuda_stage_session* session, uint32_t n_rows, const uint32_t* positions,
                                   const float* in_residual_host, float* out_residual_host, uint32_t flags);
  /* Pins [ptr, ptr+bytes) for the CUDA DMA engine (cudaHostRegister, portable); the range may already be pinned by the
   * ROCm runtime (hipHostMalloc): that is supported. unregister_host_buffer must precede freeing the memory; destroy()
   * unregisters whatever is left. */
  gufo_cuda_status (*register_host_buffer)(gufo_cuda_stage* s, void* ptr, uint64_t bytes);
  void (*unregister_host_buffer)(gufo_cuda_stage* s, void* ptr);
  uint32_t (*max_wide_rows)(const gufo_cuda_stage* s);  /* 0 = no wide route */
  /* Added later: forward_wide with the PCIe copies overlapped with the compute. It returns when the kernels are done;
   * `out` (registered) is complete only after wide_wait(slot), slot 0..2. `next_in` (registered, may be NULL), the rows of
   * the following call, is uploaded while this one computes, as soon as *next_ready (read with acquire order, between
   * layers) is non-zero; from then on they must not change until that call or wide_flush().
   * wide_wait may be called from another thread while the stage runs. wide_flush waits for every copy and drops a
   * prefetched input: call it when a sequence of calls ends. */
  gufo_cuda_status (*forward_wide_overlap)(gufo_cuda_stage* s, gufo_cuda_stage_session* session, uint32_t n_rows,
                                           const uint32_t* positions, const float* in, float* out, const float* next_in,
                                           uint32_t next_rows, const uint32_t* next_ready, uint32_t slot);
  gufo_cuda_status (*wide_wait)(gufo_cuda_stage* s, uint32_t slot);
  void (*wide_flush)(gufo_cuda_stage* s);
};

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GUFO_CUDA_LAYER_STAGE_ABI_H */
