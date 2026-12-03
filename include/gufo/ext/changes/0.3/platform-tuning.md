# Platform tuning

Additive: `gufo/ext/platform/tuning.hpp` (new) forwards
`src/platform/os/tuning.hpp`: `platform::PlatformTuning()` returns the
per-platform defaults a model reads for its launch and transfer paths
(`copy_kernels`, `flush_before_wait`, `hc_down_prefetch`, `hot_first_upload`),
each overridable through `GUFO_PLATFORM_TUNING`.
