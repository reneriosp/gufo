# kprof: kernel timing without a profiler

`rocprofv3` does not work in the build image here (its ring buffer fails to map memory on this kernel), so this
`LD_PRELOAD` shim times what the engine launches.

    g++-16 -O2 -shared -fPIC -D__HIP_PLATFORM_AMD__ -I/usr/include kprof.cpp -o libkprof.so -lamdhip64 -ldl   # in the build image
    LD_PRELOAD=/k/libkprof.so GUFO_NO_GRAPHS=1 gufo bench -m MODEL -p 16 -n 300      # per-kernel table every KPROF_SECONDS

- Per kernel and grid: GPU time from a pair of events around every `hipLaunchKernel`; graphs must be off
  (`GUFO_NO_GRAPHS=1`), and eager launches add about 25-30 us to every small kernel, so read the large kernels only.
- With graphs on it times each `hipGraphLaunch` (the event pair slows graph replay: do not trust totals).
- `KPROF_NOEVENTS=1 KPROF_TIMELINE=1`: no events, only a host timeline of launches, syncs and copies (does not disturb timing).
- `KPROF_ALLOC=1`: logs every allocation of 256 KiB or more by kind (`hipMalloc`, `hipHostMalloc`, `hipMallocManaged`, `hipHostRegister`).
- Scripts: `gufo-merge-040/kprof.sh`, `golden.py` (greedy outputs for A/B), `serve.sh`.
