#!/usr/bin/env python3
"""Scenario tests for the NPU port server: 400k context + 2 sessions, concurrent long requests,
cancellation mid-prefill, image input (alone and with a long prompt), and a soak run.
Standard library only. Usage: scenario-test.py [context] [soak_requests]"""
import base64, glob, http.client, json, os, struct, subprocess, sys, threading, time, urllib.request, zlib

D = "/home/user/gufo-port"
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
CTX = sys.argv[1] if len(sys.argv) > 1 else "400000"
SOAK = int(sys.argv[2]) if len(sys.argv) > 2 else 20
PORT = 8093
PROMPTS = [open(p).read() for p in sorted(glob.glob(f"{D}/kl-prompts/*.txt"))]

def sh(*a):
    return subprocess.run(a, capture_output=True, text=True)

def logs():
    r = sh("podman", "logs", "gufo-sc")
    return r.stdout + r.stderr

def start():
    sh("podman", "rm", "-f", "gufo-sc")
    env = ["GUFO_NPU_DIR=/npu", "GUFO_NPU_WHOLE=1", "GUFO_TWO_BANK=1", "GUFO_NPU_DEBUG=1"]
    if os.environ.get("SC_CHUNK"):
        env.append("GUFO_PREFILL_CHUNK=" + os.environ["SC_CHUNK"])
    args = ["podman", "run", "-d", "--name", "gufo-sc", "--device", "/dev/kfd", "--device", "/dev/dri",
            "--device", "/dev/accel/accel0", "--group-add", "keep-groups", "--ulimit", "memlock=-1",
            "-p", f"127.0.0.1:{PORT}:8080"]
    for e in env:
        args += ["-e", e]
    args += ["-v", f"{D}/build/npu:/g:ro,Z", "-v", f"{D}/tools/npu:/npu:ro,Z", "-v", f"{W}:/models:ro",
             "gufo-fork-build", "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
             "--speculative", "mtp", "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", CTX, "--sessions", "2", "--cache-ram-bytes", "2147483648",
             "--served-model-name", "fn"] + (["--enable-yarn"] if int(CTX) > 262144 else [])
    r = sh(*args)
    if r.returncode != 0:
        sys.exit("start failed: " + r.stderr[:300])
    for _ in range(200):
        if "event=listening" in logs():
            return
        if sh("podman", "ps", "-q", "--filter", "name=gufo-sc").stdout.strip() == "":
            sys.exit("server exited during load:\n" + logs()[-1500:])
        time.sleep(2)
    sys.exit("server did not become ready")

def chat(content, n=60, timeout=900):
    body = {"model": "fn", "messages": [{"role": "user", "content": content}], "max_tokens": n,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=timeout))
        return True, d["choices"][0]["message"]["content"], d["usage"]["prompt_tokens"]
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}", 0
    except Exception as e:
        return False, repr(e)[:200], 0

def png(w, h):
    raw = b"".join(b"\x00" + b"".join(bytes([(x * 255 // w), (y * 255 // h), 128]) for x in range(w)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

def report(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    return ok

def errors_in_log(since=0):
    out = []
    for line in logs().splitlines()[since:]:
        low = line.lower()
        if ("[error]" in low or "fault" in low or "npu failed" in low or "device_lost" in low) and "cancel" not in low:
            out.append(line[:200])
    return out

def mem():
    r = sh("podman", "stats", "--no-stream", "--format", "{{.MemUsage}}", "gufo-sc")
    return r.stdout.strip()

results = []
start()
load = [l for l in logs().splitlines() if "load_completed" in l]
print("load:", (load[0][:260] if load else "?"), flush=True)
print("two-bank disabled?", "two-bank prefill disabled" in logs(), flush=True)
print("memory after load:", mem(), flush=True)

# ---- S1: solo vs concurrent long requests (2 sessions)
a_ok, a_txt, a_tok = chat("Session A.\n" + PROMPTS[0])
b_ok, b_txt, b_tok = chat("Session B.\n" + PROMPTS[5])
results.append(report("solo long requests", a_ok and b_ok, f"({a_tok}, {b_tok} tokens)"))
res = {}
def worker(k, text):
    res[k] = chat(text)
ta = threading.Thread(target=worker, args=("a", "Session A.\n" + PROMPTS[0]))
tb = threading.Thread(target=worker, args=("b", "Session B.\n" + PROMPTS[5]))
t0 = time.time(); ta.start(); tb.start(); ta.join(); tb.join()
ca, cb = res["a"], res["b"]
results.append(report("concurrent long requests complete", ca[0] and cb[0], f"({time.time()-t0:.0f}s)"))
same = ca[1] == a_txt and cb[1] == b_txt
results.append(report("concurrent output equals solo output (greedy)", same,
                      "" if same else f"A solo/conc: {a_txt[:50]!r} / {ca[1][:50]!r}"))

# ---- S2: cancellation mid-prefill
mark = len(logs().splitlines())
body = json.dumps({"model": "fn", "messages": [{"role": "user", "content": "Session C.\n" + PROMPTS[3]}],
                   "max_tokens": 60, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30)
conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
time.sleep(5)           # prefill of ~20k tokens takes ~15 s: cancel in the middle
conn.close()
time.sleep(3)
ok1, txt1, _ = chat("Session D.\n" + PROMPTS[7])
results.append(report("request after a cancelled prefill works", ok1, txt1[:60].replace("\n", " ")))
alive = sh("podman", "ps", "-q", "--filter", "name=gufo-sc").stdout.strip() != ""
results.append(report("server alive after cancellation", alive, f"errors: {errors_in_log(mark)[:2]}"))

# ---- S3: image input
img = "data:image/png;base64," + base64.b64encode(png(256, 256)).decode()
def vision(extra=""):
    body = {"model": "fn", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": img}},
        {"type": "text", "text": extra + "Describe the main colors of this image in one sentence."}]}],
        "max_tokens": 50, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=900))
        return True, d["choices"][0]["message"]["content"], d["usage"]["prompt_tokens"]
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}", 0
    except Exception as e:
        return False, repr(e)[:200], 0
ok_i, txt_i, tok_i = vision()
results.append(report("image request", ok_i, f"({tok_i} tokens) {txt_i[:70]!r}"))
ok_il, txt_il, tok_il = vision(extra=PROMPTS[1][:70000] + "\n\n")
results.append(report("image + long text prompt", ok_il, f"({tok_il} tokens) {txt_il[:70]!r}"))

# ---- S4: soak
mark = len(logs().splitlines())
m0 = mem()
fails = 0; t0 = time.time()
for i in range(SOAK):
    ok, txt, tok = chat(f"Soak {i}.\n" + PROMPTS[i % len(PROMPTS)], n=20)
    fails += 0 if ok else 1
    if not ok:
        print("   soak failure:", txt[:150], flush=True)
m1 = mem()
errs = errors_in_log(mark)
results.append(report(f"soak: {SOAK} long requests", fails == 0 and not errs,
                      f"({time.time()-t0:.0f}s) failures={fails} log errors={len(errs)}"))
print("memory before/after soak:", m0, "->", m1, flush=True)
pairs = logs().count("ForwardPair")
print("two-bank passes run:", pairs, flush=True)
healthy_after = "NPU failed" not in logs()
results.append(report("NPU stayed healthy", healthy_after))
sh("podman", "rm", "-f", "gufo-sc")
print(f"\n{sum(results)}/{len(results)} checks passed")
