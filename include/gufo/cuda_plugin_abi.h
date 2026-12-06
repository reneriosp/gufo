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

  /* Reserved: not implemented yet, NULL. Signatures are placeholders and may change before first use. */
  gufo_cuda_status (*create_expert_helper)(const void* config, void** out_helper);
  gufo_cuda_status (*create_layer_stage)(const void* config, void** out_stage);

  /* Diagnostics for the symbol-isolation test: returns the value of a function inside the plugin whose mangled name
   * the test also defines in the host. Returns 0 when not built for the test. */
  int32_t (*isolation_probe)(void);

  void* reserved[8];
} gufo_cuda_plugin_v1;

/* The only exported symbol of libgufo_cuda.so. Never throws, never returns NULL for a compatible build. */
GUFO_CUDA_PLUGIN_EXPORT const gufo_cuda_plugin_v1* gufo_cuda_plugin_entry_v1(void);
typedef const gufo_cuda_plugin_v1* (*gufo_cuda_plugin_entry_v1_fn)(void);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GUFO_CUDA_PLUGIN_ABI_H */
