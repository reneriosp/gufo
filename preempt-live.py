#!/usr/bin/env python3
"""Live preemption test (GPU, real model).  Usage: python3 -u -I preempt-live.py [headroom_gib] [names]

  I  identity   A (a long greedy decode) alone gives the reference text. Then, under forced memory pressure with
                preemption on, a small request B arrives mid-decode: B must be served quickly (A is suspended to
                the cache tier), and A must still end with exactly the reference text.
  C  control    the same arrival with preemption off: B waits for A (or gets a clean 503). Shows the latency win.
  X  cancel     A is cancelled while suspended; the server keeps serving.

Run as the owner of the rootless podman storage (the agent shell is root: `runuser -u user -- ...`).
"""
import concurrent.futures as cf, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request

D = os.environ.get("PREEMPT_TREE", "/home/user/gufo-paged-merge")
BUILD = os.environ.get("PREEMPT_BUILD", "base")
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME = "gufo-pre"; PORT = 8095; GPU = "/sys/class/drm/card0/device"
HEADROOM = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1][0].isdigit() else 0.45
MODES = [a for a in sys.argv[1:] if not a[0].isdigit()] or ["I", "C", "X"]
DISK = "/home/user/.cache/gufo-paged-tests/preempt-live"
TEXT = open("/home/user/gufo-port/test-prompt.txt").read()
A_PROMPT = "Session A.\n" + TEXT[0:8000] + "\n\nCounting upward, one number per line:\n1\n2\n3\n"
A_TOKENS = 12000
B_PROMPT = "Session B.\n" + TEXT[30000:81500] + "\n\nSummarize the text above in one sentence."
IMAGE = "localhost/gufo-fork-build"


import glob
def rd(p):
    for f in sorted(glob.glob(f"/sys/class/drm/card*/device/{p}")):
        return int(open(f).read())
    raise FileNotFoundError(p)
def pod(*a, **k): return subprocess.run(["podman", *a], capture_output=True, text=True, **k)
def logs(): r = pod("logs", NAME); return r.stdout + r.stderr
def running(): return bool(pod("ps", "-q", "-f", f"name={NAME}").stdout.strip())


def start(floor_mib, preempt):
    pod("rm", "-f", NAME)
    shutil.rmtree(DISK, ignore_errors=True); os.makedirs(DISK)
    env = ["-e", "GUFO_PAGED_KV_DEBUG=1"] + (["-e", f"GUFO_PAGED_KV_FLOOR_MIB={floor_mib}"] if floor_mib else [])
    flags = ["--paged-kv", "on", "--paged-kv-wait-ms", "180000"]
    if os.environ.get("PREEMPT_PARTIAL") and preempt:   # swap only the pages the waiter needs
        flags += ["--paged-kv-preempt-partial", "on"]
        env += ["-e", "GUFO_PAGED_KV_PREEMPT_PARTIAL_MAX_SHARE=1.0"]
    if preempt:
        flags += ["--paged-kv-preempt", "on", "--paged-kv-preempt-small-tokens", "13000",
                  "--paged-kv-preempt-medium-tokens", "13500", "--paged-kv-preempt-small-after-ms", "2000",
                  "--paged-kv-preempt-immune-grace-ms", "0", "--paged-kv-preempt-margin", "0", "--paged-kv-preempt-finish-soon-ms", "0"]
    args = ["run", "-d", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "keep-groups",
            "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080", *env,
            "-v", f"{D}/build/{BUILD}:/g:ro,Z", "-v", f"{W}:/models:ro", "-v", f"{DISK}:/cachedisk:Z",
            IMAGE, "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
            "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "--speculative", "mtp",
            "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
            "--context", "49152", "--sessions", "3", "--cache-ram-bytes", os.environ.get("PREEMPT_RAM", "off"), "--cache-disk", "/cachedisk",
            "--served-model-name", "fn", *flags]
    r = pod(*args)
    assert r.returncode == 0, r.stderr
    for _ in range(300):
        if "event=listening" in logs(): return True
        if not running(): print(logs()[-2000:]); return False
        time.sleep(2)
    return False


def post(path, body, timeout=1800):
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=timeout))
        return d, None, round(time.time() - t, 1)
    except urllib.error.HTTPError as e:
        return None, (e.code, e.read().decode()[:300]), round(time.time() - t, 1)
    except Exception as e:
        return None, ("exc", repr(e)[:200]), round(time.time() - t, 1)


def complete(prompt, n):
    d, err, wall = post("/v1/completions", {"model": "fn", "temperature": 0, "max_tokens": n, "prompt": prompt,
                                            "ignore_eos": True})
    return {"ok": False, "err": err, "wall": wall} if err else {"ok": True, "text": d["choices"][0]["text"], "wall": wall}


def chat(prompt, n=40):
    d, err, wall = post("/v1/chat/completions", {"model": "fn", "temperature": 0, "max_tokens": n,
        "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}})
    return {"ok": False, "err": err, "wall": wall} if err else {"ok": True, "text": d["choices"][0]["message"]["content"], "wall": wall}


def metrics():
    try: return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10).read().decode()
    except Exception: return ""


def metric(name):
    for line in metrics().splitlines():
        if line.startswith(name + " "): return float(line.split()[1])
    return 0.0


def check(name, cond, detail=""):
    print(f"   [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True); return bool(cond)


def touch():
    """Warm every slot: each allocates ~120-250 MiB of non-KV state on first use, which must not eat the headroom."""
    with cf.ThreadPoolExecutor(3) as pool:
        for f in [pool.submit(chat, f"Say hello number {i}. " + TEXT[i * 3000:i * 3000 + 600]) for i in range(3)]: f.result()


def with_b_midway(delay=36.0):
    with cf.ThreadPoolExecutor(2) as pool:
        fa = pool.submit(complete, A_PROMPT, A_TOKENS)
        time.sleep(delay)
        t0 = time.time(); fb = pool.submit(chat, B_PROMPT)
        b = fb.result(); a = fa.result()
        return a, b, round(b["wall"], 1)


print("measuring free device memory after load ...", flush=True)
assert start(None, False), "measurement server did not start"
touch()
# Measured before A and B run: their pages must count against the headroom.
# sysfs free after every slot is warm and before A and B map anything (same method as paged-concurrent.py).
# The floor is compared with the device's own reading (hipMemGetInfo), which differs from sysfs by an amount that
# varies between runs: take it from the server's paged-KV debug lines. A tiny request forces a fresh reading now.
import re
chat("Say hi.")
_seen = re.findall(r"device free (\d+) MiB", logs())
free_mib = int(_seen[-1]) if _seen else (rd("mem_info_gtt_total") - rd("mem_info_gtt_used")) // 2**20
print(f"device-reported free after warm-up: {free_mib} MiB (sysfs {(rd('mem_info_gtt_total') - rd('mem_info_gtt_used')) // 2**20} MiB)", flush=True)
ref = complete(A_PROMPT, A_TOKENS); ref_b = chat(B_PROMPT)
pod("rm", "-f", NAME)
assert ref["ok"] and ref_b["ok"], (ref, ref_b)
floor = int(free_mib - HEADROOM * 1024)
print(f"reference A: {len(ref['text'])} chars in {ref['wall']} s; B solo {ref_b['wall']} s", flush=True)
print(f"free ~{free_mib} MiB -> floor {floor} MiB (~{HEADROOM} GiB headroom). Keep the machine idle.\n", flush=True)
ok = []

if "I" in MODES:
    print("=== I: identity under preemption", flush=True)
    assert start(floor, True)
    touch()
    a, b, bwall = with_b_midway()
    lg = logs()
    open("/tmp/preempt-live-server.log", "w").write(lg)
    ok.append(check("B served", b["ok"], str(b.get("err") or bwall)))
    ok.append(check("A served", a["ok"], str(a.get("err") or a["wall"])))
    ok.append(check("a preemption happened", ("event=preempt_begin" in lg or "event=swap_out" in lg) and metric("gufo_preemptions_total") >= 1))
    ok.append(check("the victim was restored exactly (no degraded resume)",
                    ("event=restore_end" in lg or "event=swap_in" in lg) and "degraded=true" not in lg))
    ok.append(check("B is much faster than waiting for A", b["ok"] and bwall < 0.5 * ref["wall"],
                    f"B {bwall} s vs A alone {ref['wall']} s"))
    open("/tmp/preempt-A-ref.txt", "w").write(ref["text"]); open("/tmp/preempt-A-run.txt", "w").write(a.get("text") or "")
    if a["ok"]:
        i = next((k for k, (x, y) in enumerate(zip(a["text"], ref["text"])) if x != y), min(len(a["text"]), len(ref["text"])))
        marker = ref["text"].find("<|im_")
        marker = len(ref["text"]) if marker < 0 else marker
        print(f"      A vs reference: {len(a['text'])}/{len(ref['text'])} chars, first difference at char {i}; the answer ends at char {marker} (text after it is the model running on past its end, forced by ignore_eos)")
        if i != len(ref["text"]) or len(a["text"]) != len(ref["text"]):
            print(f"      ref ...{ref['text'][max(0,i-40):i+40]!r}\n      got ...{a['text'][max(0,i-40):i+40]!r}")
        ok.append(check("A's answer is identical to the uninterrupted run", i >= marker))
        ok.append(check("A is exactly identical to the uninterrupted text (bit-level: informational, near-ties may flip)", a["text"] == ref["text"]))
    ok.append(check("B text equals its solo text", b["ok"] and b["text"] == ref_b["text"]))
    for line in lg.splitlines():
        if any(k in line for k in ("preempt_begin", "restore_end", "preempt_declined", "preempt_config", "swap_out", "swap_in", "kv_swap")): print("      ", line[-260:])
    ok.append(check("server healthy, no crash markers", running() and not any(m in lg for m in ("Segmentation", "terminate called", "HIP error", "core dumped"))))
    pod("rm", "-f", NAME)

if "C" in MODES:
    print("=== C: control, preemption off", flush=True)
    assert start(floor, False)
    touch()
    a, b, bwall = with_b_midway()
    print(f"      B: {'200' if b['ok'] else b['err']} in {bwall} s; A: {'200' if a['ok'] else a['err']} in {a['wall']} s")
    ok.append(check("no preemption without the flag", "event=preempt_begin" not in logs()))
    ok.append(check("A completes", a["ok"]))
    if a["ok"]:   # informational: B ran beside A here, and batched decode rounding may change the text
        print(f"      A identical to its solo text: {a['text'] == ref['text']} (B ran beside A once memory freed; rounding can differ)")
    pod("rm", "-f", NAME)

if "X" in MODES:
    print("=== X: cancel while suspended", flush=True)
    assert start(floor, True)
    touch()
    with cf.ThreadPoolExecutor(2) as pool:
        import http.client
        def abandoned():
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=14)
            c.request("POST", "/v1/completions", json.dumps({"model": "fn", "temperature": 0, "max_tokens": A_TOKENS,
                      "prompt": A_PROMPT, "ignore_eos": True}), {"Content-Type": "application/json"})
            try: c.getresponse()
            except Exception: pass
            c.close()
        fa = pool.submit(abandoned); time.sleep(8); fb = pool.submit(chat, B_PROMPT)
        b = fb.result(); fa.result()
    lg = logs()
    open("/tmp/preempt-live-X-server.log","w").write(lg)
    ok.append(check("B served", b["ok"], str({k: v for k, v in b.items() if k != "text"})))
    after = chat("Say hello.")
    ok.append(check("the server keeps serving after the cancel", after["ok"] and running()))
    ok.append(check("no crash markers", not any(m in lg for m in ("Segmentation", "terminate called", "HIP error", "core dumped"))))
    pod("rm", "-f", NAME)

print(f"\n{sum(ok)}/{len(ok)} checks passed", flush=True)
sys.exit(0 if all(ok) else 1)
