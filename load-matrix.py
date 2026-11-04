#!/usr/bin/env python3
"""Tries server configurations (load only) and reports whether they fit in memory."""
import subprocess, sys, time
D = "/home/user/gufo-port"; W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
def sh(*a): return subprocess.run(a, capture_output=True, text=True)
def logs():
    r = sh("podman", "logs", "gufo-lm"); return r.stdout + r.stderr
CONFIGS = [  # label, context, sessions, env
    ("control: no NPU",               "400000", "2", []),
    ("NPU z+shexp, no two-bank",      "400000", "2", ["GUFO_NPU_DIR=/npu"]),
    ("NPU two-bank, 1 session",       "400000", "1", ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1"]),
    ("NPU two-bank, 262144, 2 sess.", "262144", "2", ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1"]),
    ("NPU two-bank, 400k, 2 sess.",   "400000", "2", ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1"]),
    ("two-bank, 8192 chunks",         "400000", "2", ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1", "GUFO_PREFILL_CHUNK=8192"]),
]
FILTER = sys.argv[1:]
CONFIGS = [c for c in CONFIGS if not FILTER or any(f in c[0] for f in FILTER)]
for label, ctx, sessions, env in CONFIGS:
    sh("podman", "rm", "-f", "gufo-lm")
    args = ["podman", "run", "-d", "--name", "gufo-lm", "--device", "/dev/kfd", "--device", "/dev/dri",
            "--device", "/dev/accel/accel0", "--group-add", "keep-groups", "--ulimit", "memlock=-1"]
    for e in env: args += ["-e", e]
    args += ["-v", f"{D}/build/npu:/g:ro,Z", "-v", f"{D}/tools/npu:/npu:ro,Z", "-v", f"{W}:/models:ro", "gufo-fork-build",
             "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
             "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", ctx, "--sessions", sessions, "--cache-ram-bytes", "2147483648", "--served-model-name", "fn"]
    if int(ctx) > 262144: args.append("--enable-yarn")
    sh(*args)
    result = "timeout"
    for _ in range(150):
        out = logs()
        if "event=listening" in out:
            ll = [l for l in out.splitlines() if "load_completed" in l]
            import re
            m = re.search(r"host_available_mib=(\d+) gpu_device_used_mib=(\d+) gpu_device_total_mib=(\d+)", ll[0]) if ll else None
            result = ("LOADS  gpu used %.1f GiB of %.1f, host free %.1f GiB" % (int(m[2])/1024, int(m[3])/1024, int(m[1])/1024)) if m else "LOADS"
            if "two-bank prefill disabled" in out: result += "  [two-bank DISABLED at startup]"
            break
        if "load_failed" in out or "Error loading" in out:
            result = "FAILS  " + [l for l in out.splitlines() if "Error loading" in l][0].split("': ")[-1][:90]
            break
        time.sleep(2)
    print(f"{label:<34} ctx {ctx:<7} sessions {sessions}: {result}", flush=True)
    sh("podman", "rm", "-f", "gufo-lm")
