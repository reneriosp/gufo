/* Stable C ABI between the Gufo server and the CUDA plugin (libgufo_cuda.so).
 *
 * The plugin is loaded at runtime (dlopen, RTLD_LOCAL) only when a CUDA mode is requested. Everything that crosses
 * the boundary is plain C: fixed-width integers, NUL-terminated char arrays, function pointers. No std:: types, no
 * exceptions (the plugin catches everything and returns a gufo_cuda_status), no shared global state by symbol: the
 * plugin gets what it needs from the host through gufo_cuda_host_services.
 *
 * Compatibility rule: every struct starts with (or contains) a size field. A producer fills it with sizeof of the
 * struct it was built with; a consumer must not read a field that lies beyond the size it was given.
 * Adding fields at the end is compatible; anything else needs a new GUFO_CUDA_PLUGIN_ABI_VERSION and a new entry
 * symbol (gufo_cuda_plugin_entry_v2).
 */
#ifndef GUFO_CUDA_PLUGIN_ABI_H
#define GUFO_CUDA_PLUGIN_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GUFO_CUDA_PLUGIN_ABI_VERSION 1u
#define GUFO_CUDA_PLUGIN_ENTRY_SYMBOL "gufo_cuda_plugin_entry_v1"
#define GUFO_CUDA_PLUGIN_FILE_NAME "libgufo_cuda.so"

#if defined(__GNUC__)
#define GUFO_CUDA_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define GUFO_CUDA_PLUGIN_EXPORT
#endif

typedef enum gufo_cuda_status {
  GUFO_CUDA_OK = 0,
  GUFO_CUDA_NO_DRIVER = 1,        /* libcuda.so.1 cannot be loaded (not installed, not mounted into the container) */
  GUFO_CUDA_DRIVER_MISMATCH = 2,  /* driver present but older than the runtime, or kernel module / user library mismatch */
  GUFO_CUDA_NO_DEVICE = 3,        /* driver fine, no (matching) CUDA device */
  GUFO_CUDA_OUT_OF_MEMORY = 4,
  GUFO_CUDA_DEVICE_LOST = 5,      /* ECC/Xid/unrecoverable error: the process must stop using CUDA */
  GUFO_CUDA_UNSUPPORTED_SHAPE = 6,/* request outside what the kernels support */
  GUFO_CUDA_TIMEOUT = 7,          /* a handover or wait exceeded its deadline */
  GUFO_CUDA_INVALID_ARGUMENT = 8,
  GUFO_CUDA_INTERNAL = 9          /* anything else, including a caught C++ exception */
} gufo_cuda_status;

/* Log levels for gufo_cuda_host_services.log. */
enum { GUFO_CUDA_LOG_ERROR = 0, GUFO_CUDA_LOG_WARN = 1, GUFO_CUDA_LOG_INFO = 2, GUFO_CUDA_LOG_DEBUG = 3 };

/* Services the host offers the plugin. Passed to init(); the pointer is only valid during that call, so the plugin
 * copies the function pointers it keeps. Any function pointer may be NULL (the plugin then does without). */
typedef struct gufo_cuda_host_services {
  uint32_t size;                                    /* sizeof(gufo_cuda_host_services) of the host */
  uint32_t abi_version;                             /* GUFO_CUDA_PLUGIN_ABI_VERSION of the host */
  void (*log)(int level, const char* message);      /* may be called from any plugin thread */
  /* Reserved for later (tensor read from the GGUF, configuration lookup, error callback); always NULL in v1. */
  void* reserved[14];
} gufo_cuda_host_services;

typedef struct gufo_cuda_device_info {
  uint32_t size;                  /* sizeof(gufo_cuda_device_info) of the producer */
  int32_t index;                  /* CUDA ordinal in the plugin's process (CUDA_DEVICE_ORDER decides the order) */
  char name[128];
  char uuid[48];                  /* "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx", as nvidia-smi prints it */
  char pci_bus_id[32];            /* "0000:03:00.0" (domain:bus:device.function, lower case) */
  int32_t sm_major;
  int32_t sm_minor;
  uint64_t total_bytes;
  uint64_t free_bytes;            /* measured at the call; creating the primary context on that device if needed */
  uint64_t max_dynamic_smem;      /* largest opt-in dynamic shared memory per block */
} gufo_cuda_device_info;


/* ---- Expert helper (decode route only in v1) ------------------------------------------------------------------ */

typedef struct gufo_cuda_expert_helper gufo_cuda_expert_helper; /* opaque, owned by the plugin */

/* One layer's routed expert tensors, as the host holds them (read-only, valid until destroy()). Tensor layout is the
 * GGUF one: expert-major, `*_expert_bytes` bytes per expert; a layer without routed experts has layer_has_experts = 0.
 * Type codes are the ggml_type values of qwen4exp_mmq (Q4_K=12, Q5_K=13, Q8_0=8, Q5_1=7, as in ggml.h). */
typedef struct gufo_cuda_expert_layer_desc {
  uint32_t has_experts;
  uint32_t gate_type, up_type, down_type;
  const void* gate;               /* [experts][ff rows][hidden cols] blocks */
  const void* up;
  const void* down;               /* [experts][hidden rows][ff cols] blocks */
  uint64_t gate_expert_bytes, up_expert_bytes, down_expert_bytes;
} gufo_cuda_expert_layer_desc;

typedef struct gufo_cuda_expert_helper_config {
  uint32_t size;                  /* sizeof(gufo_cuda_expert_helper_config) of the host */
  int32_t device_index;           /* CUDA ordinal (from select_device_by_uuid_or_pci) */
  uint32_t layers, experts, used, hidden, expert_ff;
  uint32_t max_rows;              /* decode route row limit (IExpertHelperExchange::kMaxRows = 64) */
  uint32_t hot_per_layer;
  const gufo_cuda_expert_layer_desc* layer;   /* [layers] */
  const int32_t* hot_ids;         /* [layers][hot_per_layer] global expert ids (descending priority; -1 = unused slot) */
  void* mailbox;                  /* decode mailbox pages (ExpertMailbox kShared), page aligned, zero initialised */
  uint64_t mailbox_bytes;
  uint64_t timeout_ns;            /* helper-side wait for a request before it faults (4e9) */
  uint64_t weight_budget_bytes;   /* 0 = no limit; the plugin fails with OUT_OF_MEMORY if the hot experts need more */
  /* Added later (read only when `size` covers it): the device bytes the host's plan says the helper takes (everything
   * except the CUDA context). The plugin logs "[cuda-plugin] memory plan (expert helper): planned X MiB, used Y MiB" and
   * warns on a difference over 8 MiB. 0 = no plan to compare with. */
  uint64_t planned_bytes;
} gufo_cuda_expert_helper_config;

/* The IExpertHelperDevice role. All calls are host-side, from the engine thread unless noted; none throws. */
typedef struct gufo_cuda_expert_helper_ops {
  uint32_t size;
  /* Teardown: waits for the stream, cudaHostUnregister of the mailbox (before the host unregisters it from HIP),
   * frees device memory. The host may free/unmap the mailbox only after this returned. */
  void (*destroy)(gufo_cuda_expert_helper* h);
  uint32_t (*hot_per_layer)(const gufo_cuda_expert_helper* h);
  uint64_t (*resident_bytes)(const gufo_cuda_expert_helper* h);
  uint64_t (*launches)(const gufo_cuda_expert_helper* h);
  /* Queues the helper's side of layers [lo,hi) for an n-row decode pass (waits for each layer's Post with the timeout). */
  gufo_cuda_status (*launch)(gufo_cuda_expert_helper* h, uint32_t n, uint32_t lo, uint32_t hi);
  /* Drains the helper's stream. */
  gufo_cuda_status (*synchronize)(gufo_cuda_expert_helper* h);
  /* Statistics only. */
  void (*note_pass)(gufo_cuda_expert_helper* h);
  /* Wide (prefill) route. enable_wide allocates scratch for passes of up to `rows` rows and registers the wide mailbox
   * (layout ExpertWideLayout::Compute(rows, used, hidden, hot_per_layer)); launch_wide queues one layer once the main
   * device's PostWide of it has completed. Rebalance is not supported. */
  gufo_cuda_status (*enable_wide)(gufo_cuda_expert_helper* h, uint32_t rows, void* wide_mailbox, uint64_t wide_bytes);
  gufo_cuda_status (*launch_wide)(gufo_cuda_expert_helper* h, uint32_t layer, uint32_t n);
  /* Text of the last failure of this helper (never NULL). */
  const char* (*last_error)(const gufo_cuda_expert_helper* h);
  void* reserved[8];
} gufo_cuda_expert_helper_ops;

typedef struct gufo_cuda_plugin_v1 {
  uint32_t abi_version;           /* must equal GUFO_CUDA_PLUGIN_ABI_VERSION */
  uint32_t size;                  /* sizeof(gufo_cuda_plugin_v1) of the plugin */

  /* Initialise the CUDA runtime (first context, driver check). Idempotent. On failure get_last_error() says why. */
  gufo_cuda_status (*init)(const gufo_cuda_host_services* host);
  /* Release plugin state. Never unloads the library. Safe to call without a successful init. */
  void (*shutdown)(void);
  gufo_cuda_status (*device_count)(int32_t* out_count);
  gufo_cuda_status (*get_device_info)(int32_t index, gufo_cuda_device_info* out);
  /* `spec` is a UUID (with or without "GPU-") or a PCI address ("0000:03:00.0", "00000000:03:00.0", "03:00.0"). */
  gufo_cuda_status (*select_device_by_uuid_or_pci)(const char* spec, int32_t* out_index);
  /* Optional (may be NULL): free and total bytes of a device, for the layer budget calculator. */
  gufo_cuda_status (*query_memory)(int32_t index, uint64_t* out_free, uint64_t* out_total);
  /* Human-readable text of the last failure on the calling thread; never NULL. Valid until the next call. */
  const char* (*get_last_error)(void);

  /* Expert helper (Track E, docs/internal/expert-mailbox-protocol.md). Creates the helper-device role of the expert
   * split on the CUDA device `config->device_index`: uploads the hot experts, registers the mailbox pages with CUDA
   * (cudaHostRegister Mapped|Portable) and creates its stream. `*out_ops` points to a table owned by the plugin that
   * stays valid until destroy(). NULL in a plugin built without it. */
  gufo_cuda_status (*create_expert_helper)(const gufo_cuda_expert_helper_config* config,
                                           gufo_cuda_expert_helper** out_helper,
                                           const gufo_cuda_expert_helper_ops** out_ops);
  /* Reserved (Track L), NULL. */
  gufo_cuda_status (*create_layer_stage)(const void* config, void** out_stage);

  /* Diagnostics for the symbol-isolation test: returns the value of a function inside the plugin whose mangled name
   * the test also defines in the host. Returns 0 when not built for the test. */
  int32_t (*isolation_probe)(void);

  /* Fills a gufo_cuda_stage_memory_plan (include/gufo/cuda_layer_stage_abi.h) for a gufo_cuda_stage_config, from the code
   * that allocates, without touching the device. `out_plan->size` must be set. NULL in a plugin built without the stage. */
  gufo_cuda_status (*plan_layer_stage)(const void* config, void* out_plan);

  void* reserved[7];
} gufo_cuda_plugin_v1;

/* The only exported symbol of libgufo_cuda.so. Never throws, never returns NULL for a compatible build. */
GUFO_CUDA_PLUGIN_EXPORT const gufo_cuda_plugin_v1* gufo_cuda_plugin_entry_v1(void);
typedef const gufo_cuda_plugin_v1* (*gufo_cuda_plugin_entry_v1_fn)(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GUFO_CUDA_PLUGIN_ABI_H */
