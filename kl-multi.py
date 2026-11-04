#!/usr/bin/env python3
"""Multi-position quality probe. `kl-multi.py run LABEL...` generates 40 greedy tokens (top-20 log-probs at every
position) for the 12 long prompts per configuration; `kl-multi.py compare LABEL...` compares each with GPU-only (G)
over the positions whose context is still identical (up to and including the first differing token)."""
import glob, json, math, os, subprocess, sys, time, urllib.request
D = "/home/user/gufo-port"; W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"; PORT = 8096
NPU = {"GUFO_NPU_DIR": "/npu"}
CONF = {"G": {}, "Z": {**NPU, "GUFO_NPU_SHEXP": "0"}, "P": {**NPU, "GUFO_NPU_SHEXP": "0", "GUFO_NPU_WHOLE": "1", "GUFO_TWO_BANK": "1"},
        "PS": {**NPU, "GUFO_NPU_WHOLE": "1", "GUFO_TWO_BANK": "1"}}
def sh(*a): return subprocess.run(a, capture_output=True, text=True)
def logs(): r = sh("podman", "logs", "gufo-km"); return r.stdout + r.stderr
def run(label):
    sh("podman", "rm", "-f", "gufo-km")
    args = ["podman", "run", "-d", "--name", "gufo-km", "--device", "/dev/kfd", "--device", "/dev/dri", "--device", "/dev/accel/accel0",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080"]
    for k, v in CONF[label].items(): args += ["-e", f"{k}={v}"]
    args += ["-v", f"{D}/build/npu:/g:ro,Z", "-v", f"{D}/tools/npu:/npu:ro,Z", "-v", f"{W}:/models:ro", "gufo-fork-build",
             "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
             "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", "49152", "--sessions", "1", "--cache-ram-bytes", "2147483648", "--served-model-name", "fn"]
    sh(*args)
    for _ in range(200):
        if "event=listening" in logs(): break
        time.sleep(2)
    out = []
    for path in sorted(glob.glob(f"{D}/kl-prompts/*.txt")):
        body = {"model": "fn", "messages": [{"role": "user", "content": open(path).read()}], "max_tokens": 40, "temperature": 0,
                "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
        d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
        out.append({"prompt": os.path.basename(path), "pos": [[[t["token"], t["logprob"]] for t in c["top_logprobs"]] for c in d["choices"][0]["logprobs"]["content"]]})
        print(label, os.path.basename(path), len(out[-1]["pos"]), "positions", flush=True)
    os.makedirs(f"{D}/kl-results", exist_ok=True)
    json.dump(out, open(f"{D}/kl-results/multi-{label}.json", "w"))
    sh("podman", "rm", "-f", "gufo-km")
def kl(a, b):
    p = {t: math.exp(l) for t, l in a}; q = {t: math.exp(l) for t, l in b}
    floor = 0.5 * min(q.values()); ps = sum(p.values()); qs = sum(q.get(t, floor) for t in p)
    return sum((v / ps) * math.log((v / ps) / (q.get(t, floor) / qs)) for t, v in p.items())
def compare(labels):
    ref = {r["prompt"]: r["pos"] for r in json.load(open(f"{D}/kl-results/multi-G.json"))}
    print(f"{'config':<8}{'identical 40 tokens':>21}{'first mismatch (median)':>25}{'positions compared':>20}{'mean KL':>10}{'max KL':>9}")
    for label in labels:
        x = {r["prompt"]: r["pos"] for r in json.load(open(f"{D}/kl-results/multi-{label}.json"))}
        ident = 0; firsts = []; kls = []
        for k, r in ref.items():
            o = x[k]; n = min(len(r), len(o)); first = None
            for i in range(n):
                kls.append(kl(r[i], o[i]))          # same context up to and including position `first`
                if r[i][0][0] != o[i][0][0]:
                    first = i; break
            if first is None: ident += 1
            else: firsts.append(first)
        firsts.sort(); med = firsts[len(firsts) // 2] if firsts else "-"
        print(f"{label:<8}{ident:>14}/{len(ref):<6}{str(med):>25}{len(kls):>20}{sum(kls)/len(kls):>10.5f}{max(kls):>9.5f}")
if sys.argv[1] == "run":
    for l in sys.argv[2:]: run(l)
else:
    compare(sys.argv[2:])
