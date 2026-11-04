#!/usr/bin/env python3
"""Locates where a concurrent-vs-solo difference enters (prefill state or decode): per-position top-20
log-probabilities of 40 greedy tokens for two fresh long prompts. Usage: concurrent-lp-test.py [runs]"""
import glob, json, math, os, subprocess, sys, threading, time, urllib.request
D = "/home/user/gufo-port"; W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"; PORT = 8095
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
P = [open(p).read() for p in sorted(glob.glob(f"{D}/kl-prompts/*.txt"))]
texts = ["Concurrent X.\n" + P[2], "Concurrent Y.\n" + P[6]]
def sh(*a): return subprocess.run(a, capture_output=True, text=True)
def logs(): r = sh("podman", "logs", "gufo-lp"); return r.stdout + r.stderr
def start():
    sh("podman", "rm", "-f", "gufo-lp")
    args = ["podman", "run", "-d", "--name", "gufo-lp", "--device", "/dev/kfd", "--device", "/dev/dri", "--device", "/dev/accel/accel0",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080"]
    envs = ["GUFO_PREFILL_CHUNK=8192"] if os.environ.get("SC_MODE") == "gpu" else \
        ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1", "GUFO_NPU_DEBUG=1", "GUFO_PREFILL_CHUNK=8192"]
    for e in envs:
        args += ["-e", e]
    args += ["-v", f"{D}/build/npu:/g:ro,Z", "-v", f"{D}/tools/npu:/npu:ro,Z", "-v", f"{W}:/models:ro", "gufo-fork-build",
             "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
             "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", "400000", "--sessions", "2", "--enable-yarn", "--cache-ram-bytes", "2147483648", "--served-model-name", "fn"]
    if os.environ.get("SC_SLICE"): args += ["--prefill-chunk", os.environ["SC_SLICE"]]
    sh(*args)
    for _ in range(200):
        if "event=listening" in logs(): return
        time.sleep(2)
    sys.exit("server not ready")
def chat(text):
    b = {"model": "fn", "messages": [{"role": "user", "content": text}], "max_tokens": 40, "temperature": 0,
         "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=900))
    return [[(t["token"], t["logprob"]) for t in c["top_logprobs"]] for c in d["choices"][0]["logprobs"]["content"]]
def kl0(a, b):
    p = {t: math.exp(l) for t, l in a[0]}; q = {t: math.exp(l) for t, l in b[0]}
    floor = 0.5 * min(q.values()); ps = sum(p.values()); qs = sum(q.get(t, floor) for t in p)
    return sum((v / ps) * math.log((v / ps) / (q.get(t, floor) / qs)) for t, v in p.items())
def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))
def concurrent():
    res = {}
    def w(i): res[i] = chat(texts[i])
    th = [threading.Thread(target=w, args=(i,)) for i in (0, 1)]
    [t.start() for t in th]; [t.join() for t in th]
    return [res[0], res[1]]
start(); ref = [chat(t) for t in texts]
print("reference (solo) collected; positions:", [len(r) for r in ref], flush=True)
start(); ref2 = [chat(t) for t in texts]
print("solo reproducible across restarts:", ref == ref2, flush=True)
fails = 0
for run in range(RUNS):
    start(); out = concurrent(); passes = logs().count("ForwardPair")
    desc = []
    for name, o, r in zip("XY", out, ref):
        k = first_diff(o, r)
        desc.append(f"{name}: identical" if k is None else f"{name}: first diff at position {k}, KL(pos0)={kl0(o, r):.5f}, top-1 same: {o[0][0][0] == r[0][0][0]}")
    bad = any("first diff" in d for d in desc); fails += bad
    print(f"run {run+1}: two-bank passes {passes} | " + " | ".join(desc), flush=True)
print(f"\n{fails}/{RUNS} concurrent runs differed from the solo reference")
sh("podman", "rm", "-f", "gufo-lp")
