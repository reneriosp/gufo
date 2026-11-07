#!/usr/bin/env python3
"""240k latency scenario. Usage: python3 -u -I preempt-240k.py [on|off] [bigs=4] [small_after_s=60]

BIGS requests of ~233k tokens (distinct from each other: no shared prefix) run at once on paged KV with the disk
tier; SMALL_AFTER seconds in, a ~5k-token request arrives. Reports its latency, whether every big finished, and the
preemption events (bytes, suspend and restore times) from the server log.
"""
import concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request

MODE = sys.argv[1] if len(sys.argv) > 1 else "on"
BIGS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SMALL_AFTER = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
D = "/home/user/gufo-paged-merge"; W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME = "gufo-p240"; PORT = 8096; DISK = "/home/user/.cache/gufo-paged-tests/preempt-240k"
TEXT = open("/home/user/gufo-port/test-prompt.txt").read()
IMAGE = "localhost/gufo-fork-build"


def pod(*a): return subprocess.run(["podman", *a], capture_output=True, text=True)
def logs(): r = pod("logs", NAME); return r.stdout + r.stderr
def running(): return bool(pod("ps", "-q", "-f", f"name={NAME}").stdout.strip())


def big_prompt(k):
    # ~233k tokens: ten passes over the text, each led by a marker unique to the session and pass, so no two
    # sessions share a prefix beyond the first characters.
    return "".join(f"[session {k} pass {i}]\n{TEXT}\n" for i in range(10)) + "\nSummarize the text above in one sentence."


SMALL = "Short question.\n" + TEXT[10000:30000] + "\n\nSummarize the text above in one sentence."


def start():
    pod("rm", "-f", NAME); shutil.rmtree(DISK, ignore_errors=True); os.makedirs(DISK)
    flags = ["--paged-kv", "on", "--paged-kv-wait-ms", "3600000"]
    if MODE == "on": flags += ["--paged-kv-preempt", "on"] + (["--paged-kv-preempt-partial", "on"] if os.environ.get("PREEMPT_PARTIAL") else [])
    r = pod("run", "-d", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "keep-groups",
            "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080", "-e", "GUFO_PAGED_KV_DEBUG=0",
            "-v", f"{D}/build/base:/g:ro,Z", "-v", f"{W}:/models:ro", "-v", f"{DISK}:/cachedisk:Z", IMAGE, "/g/gufo",
            "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
            "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "--speculative", "mtp",
            "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "--context", "262144",
            "--sessions", "6", "--cache-ram-bytes", "off", "--cache-disk", "/cachedisk",
            "--served-model-name", "fn", *flags)
    assert r.returncode == 0, r.stderr
    for _ in range(300):
        if "event=listening" in logs(): return True
        if not running(): print(logs()[-2000:]); return False
        time.sleep(2)
    return False


def chat(prompt, n=40, timeout=5400):
    t = time.time()
    body = {"model": "fn", "temperature": 0, "max_tokens": n, "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=timeout))
        return {"ok": True, "text": d["choices"][0]["message"]["content"], "wall": round(time.time() - t, 1)}
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": (e.code, e.read().decode()[:200]), "wall": round(time.time() - t, 1)}
    except Exception as e:
        return {"ok": False, "err": ("exc", repr(e)[:160]), "wall": round(time.time() - t, 1)}


print(f"mode={MODE} bigs={BIGS} small arrives after {SMALL_AFTER}s", flush=True)
assert start(), "server did not start"
t0 = time.time()
with cf.ThreadPoolExecutor(BIGS + 1) as pool:
    bigs = [pool.submit(chat, big_prompt(k), 40) for k in range(BIGS)]
    time.sleep(SMALL_AFTER)
    ts = time.time(); small = pool.submit(chat, SMALL).result(); s_wall = round(time.time() - ts, 1)
    print(f"small request: {'200' if small['ok'] else small['err']} in {s_wall} s (arrived {round(ts - t0)} s in)", flush=True)
    results = [b.result() for b in bigs]
total = round(time.time() - t0, 1)
lg = logs()
for k, r in enumerate(results):
    print(f"big {k}: {'200' if r['ok'] else r['err']} in {r['wall']} s", flush=True)
print(f"all done in {total} s", flush=True)
for line in lg.splitlines():
    if any(x in line for x in ("preempt_begin", "restore_end", "preempt_declined", "memory_wait_refused", "slot_spill_timing", "preempt_config")):
        print("   ", line[-300:], flush=True)
open(f"/tmp/preempt-240k-{MODE}.log", "w").write(lg)
alive = running()
print(f"server alive: {alive}; crash markers: {[m for m in ('Segmentation','terminate called','HIP error','core dumped') if m in lg]}", flush=True)
pod("rm", "-f", NAME)
# A request that read only part of its prompt answers with nothing or one token: demand a real answer.
real = [r["ok"] and len(r["text"].strip()) >= 20 for r in results]
print(f"bigs with a real answer: {sum(real)}/{len(results)}", flush=True)
ok = small["ok"] and all(r["ok"] for r in results) and all(real)
print("RESULT:", "PASS" if ok else "FAIL", flush=True)
sys.exit(0 if ok else 1)
