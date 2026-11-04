#!/usr/bin/env python3
"""Two simultaneous FRESH long prefills (no prefix-cache hits), then a restart and solo runs of the same
prompts; the greedy outputs must match. Usage: concurrent-test.py [context] [chunk]"""
import glob, json, os, subprocess, sys, threading, time, urllib.request
D = "/home/user/gufo-port"; W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
CTX = sys.argv[1] if len(sys.argv) > 1 else "400000"; CHUNK = sys.argv[2] if len(sys.argv) > 2 else "8192"
PORT = 8094
P = [open(p).read() for p in sorted(glob.glob(f"{D}/kl-prompts/*.txt"))]
def sh(*a): return subprocess.run(a, capture_output=True, text=True)
def logs(): r = sh("podman", "logs", "gufo-cc"); return r.stdout + r.stderr
def start():
    sh("podman", "rm", "-f", "gufo-cc")
    args = ["podman", "run", "-d", "--name", "gufo-cc", "--device", "/dev/kfd", "--device", "/dev/dri", "--device", "/dev/accel/accel0",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080"]
    envs = [f"GUFO_PREFILL_CHUNK={CHUNK}"] if os.environ.get("SC_MODE") == "gpu" else \
        ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1", "GUFO_NPU_DEBUG=1", f"GUFO_PREFILL_CHUNK={CHUNK}"]
    for e in envs:
        args += ["-e", e]
    args += ["-v", f"{D}/build/npu:/g:ro,Z", "-v", f"{D}/tools/npu:/npu:ro,Z", "-v", f"{W}:/models:ro", "gufo-fork-build",
             "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
             "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", CTX, "--sessions", "2", "--cache-ram-bytes", "2147483648", "--served-model-name", "fn"]
    if int(CTX) > 262144: args.append("--enable-yarn")
    if os.environ.get("SC_SLICE"): args += ["--prefill-chunk", os.environ["SC_SLICE"]]
    sh(*args)
    for _ in range(200):
        if "event=listening" in logs(): return
        time.sleep(2)
    sys.exit("server not ready:\n" + logs()[-800:])
def chat(text):
    b = {"model": "fn", "messages": [{"role": "user", "content": text}], "max_tokens": 60, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False}}
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=900))
        return d["choices"][0]["message"]["content"], d["usage"]["prompt_tokens"]
    except Exception as e:
        return "ERROR " + repr(e)[:150], 0
texts = ["Concurrent X.\n" + P[2], "Concurrent Y.\n" + P[6]]
start(); res = {}
def w(i): res[i] = chat(texts[i])
t0 = time.time(); th = [threading.Thread(target=w, args=(i,)) for i in (0, 1)]
[t.start() for t in th]; [t.join() for t in th]
print(f"concurrent fresh prefills: {time.time()-t0:.0f}s, tokens {res[0][1]} + {res[1][1]}, two-bank passes: {logs().count('ForwardPair')}", flush=True)
open("/tmp/conc_passes", "w").write(str(logs().count("ForwardPair")))
errs = [l for l in logs().splitlines() if "[ERROR]" in l or "npu failed" in l.lower() or "fault" in l.lower()]
print("log errors:", errs[:2], flush=True)
start()   # restart: empty caches
solo = [chat(t) for t in texts]
solo_passes = logs().count("ForwardPair")
ok = all(res[i][0] == solo[i][0] and not res[i][0].startswith("ERROR") for i in (0, 1))
conc_passes = int(open("/tmp/conc_passes").read()) if os.path.exists("/tmp/conc_passes") else -1
print("[PASS]" if ok else "[FAIL]", "concurrent==solo | two-bank passes concurrent/solo:", conc_passes, "/", solo_passes)
if not ok:
    for i in (0, 1): print("  conc:", res[i][0][:90].replace("\n", " "), "\n  solo:", solo[i][0][:90].replace("\n", " "))
sh("podman", "rm", "-f", "gufo-cc")
