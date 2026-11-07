#!/usr/bin/env python3
"""Reclaim and spill tests for paged KV (GUFO_PAGED_KV), forced with the free-memory floor.

Usage: python3 -u -I paged-reclaim.py [headroom_gib]

Every variant runs `--sessions 2 --context 49152` with a floor that leaves about HEADROOM GiB of KV
mappable above what the idle server uses. Two conversations A and B (~9.5k tokens each) fit one at a
time but not together, so the second one only succeeds if the first idle slot is given up.

 R1 reclaim on          A1 B1 A2 B2   all 200; A2==A1, B2==B1 (greedy); >=2 slot_reclaimed in the log;
                                      A2/B2 report cached tokens (their checkpoints were restored)
 R0 reclaim off (ctrl)  A1 B1         B1 must be refused with 503 memory_exhausted
 S1 spill on, --cache-disk
                        A (prompt + ~5k generated tokens, so the live frontier is far past its checkpoint),
                        B (forces reclaim of A), then A again with prompt + generated text:
                        log must show slot_spill captured; A's resume must reuse far more than the prompt
 S0 spill off (ctrl)    same, GUFO_PAGED_KV_SPILL=0: resume reuses only about the prompt
"""
import json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request

D = os.environ.get("PAGED_TREE", "/home/user/gufo-paged"); P = "/home/user/gufo-port"
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME = "gufo-pc"; PORT = 8093; GPU = next(__import__("glob").iglob("/sys/class/drm/card*/device/mem_info_gtt_total")).rsplit("/",1)[0]
HEADROOM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
DISK = "/home/user/.cache/gufo-paged-tests/reclaim"

TEXT = open(f"{P}/test-prompt.txt").read()
A_PROMPT = "Session A.\n" + TEXT[0:36000] + "\n\nSummarize the text above in one sentence."
B_PROMPT = "Session B.\n" + TEXT[40000:76000] + "\n\nSummarize the text above in one sentence."
B_LONG = "Session B.\n" + TEXT[24000:84000] + "\n\nSummarize the text above in one sentence."
A_COUNT = "Session A.\n" + TEXT[0:36000] + "\n\nCounting upward, one number per line:\n1\n2\n3\n"


def rd(p): return int(open(f"{GPU}/{p}").read())
def logs():
    r = subprocess.run(["podman", "logs", NAME], capture_output=True, text=True); return r.stdout + r.stderr


def start(floor_mib, env=(), disk=False, ram=2147483648):
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    args = ["podman", "run", "-d", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080",
            "-e", "GUFO_PAGED_KV=1", "-e", "GUFO_PAGED_KV_DEBUG=1"]
    if floor_mib is not None: args += ["-e", f"GUFO_PAGED_KV_FLOOR_MIB={floor_mib}"]
    for e in env: args += ["-e", e]
    args += ["-v", f"{D}/build/{os.environ.get("PAGED_BUILD", "paged")}:/g:ro,Z", "-v", f"{W}:/models:ro"]
    if disk: args += ["-v", f"{DISK}:/cachedisk:Z"]
    args += ["gufo-fork-build", "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "--speculative", "mtp",
             "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", "49152", "--sessions", "2", "--cache-ram-bytes", str(ram),
             "--served-model-name", "fn"]
    if disk: args += ["--cache-disk", "/cachedisk"]
    subprocess.run(args, capture_output=True, check=True)
    for _ in range(300):
        if "event=listening" in logs(): return True
        if not subprocess.run(["podman", "ps", "-q", "-f", f"name={NAME}"], capture_output=True, text=True).stdout.strip():
            return False
        time.sleep(2)
    return False


def post(path, body, timeout=3000):
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=timeout))
        return d, None, round(time.time() - t, 1)
    except urllib.error.HTTPError as e:
        return None, (e.code, e.read().decode()[:700]), round(time.time() - t, 1)
    except Exception as e:
        return None, ("exc", repr(e)[:200]), round(time.time() - t, 1)


def chat(prompt, max_tokens=40):
    d, err, wall = post("/v1/chat/completions", {"model": "fn", "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}})
    if err: return {"ok": False, "err": err, "wall": wall}
    u = d["usage"]
    return {"ok": True, "text": d["choices"][0]["message"]["content"], "prompt_tokens": u["prompt_tokens"],
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens")), "wall": wall}


def complete(prompt, max_tokens):
    d, err, wall = post("/v1/completions", {"model": "fn", "temperature": 0, "max_tokens": max_tokens,
                                            "prompt": prompt, "ignore_eos": True})
    if err: return {"ok": False, "err": err, "wall": wall}
    u = d["usage"]
    return {"ok": True, "text": d["choices"][0]["text"], "prompt_tokens": u["prompt_tokens"],
            "completion_tokens": u["completion_tokens"],
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens")),
            "wall": wall, "finish": d["choices"][0].get("finish_reason")}


def events():
    keys = ("[pagedkv]", "event=slot_reclaimed", "event=slot_reclaim_refused", "event=slot_spill", "memory_exhausted",
            "event=prompt_reservation_failed", "event=decode_stopped_no_memory", "event=capture_refused", "event=capture_failed", "event=acquire", "event=published", "event=retention", "event=snapshot_skipped", "event=persistence")
    return [(l if l.startswith("[pagedkv]") else l.split("] ", 1)[-1])[:700] for l in logs().splitlines() if any(k in l for k in keys)]


def show(tag, r):
    r2 = {k: v for k, v in r.items() if k != "text"}
    print(f"   {tag}: {r2}", flush=True)


def check(name, cond, detail=""):
    print(f"   [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    return bool(cond)


results = []
ONLY = set(sys.argv[2:])
def want(name): return not ONLY or name in ONLY

# ---- measure free memory once
print("measuring free device memory after load ...", flush=True)
assert start(None), "measurement server did not start"
free_mib = (rd("mem_info_gtt_total") - rd("mem_info_gtt_used")) // 2**20
subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
floor = int(free_mib - HEADROOM * 1024)
print(f"free ~{free_mib} MiB -> floor {floor} MiB (~{HEADROOM} GiB headroom, ~{HEADROOM - 0.15:.2f} GiB effective)\n", flush=True)

# ---- R1
if want("R1"):
    print("R1: reclaim on", flush=True)
    assert start(floor)
    a1 = chat(A_PROMPT); show("A1", a1)
    b1 = chat(B_PROMPT); show("B1", b1)
    a2 = chat(A_PROMPT); show("A2", a2)
    b2 = chat(B_PROMPT); show("B2", b2)
    ev = events(); [print("   log:", e) for e in ev]
    results += [check("R1 all four requests succeeded", all(x["ok"] for x in (a1, b1, a2, b2))),
                check("R1 A2 text == A1 text", a1.get("text") and a1.get("text") == a2.get("text")),
                check("R1 B2 text == B1 text", b1.get("text") and b1.get("text") == b2.get("text")),
                check("R1 slots were reclaimed (>=2)", sum("slot_reclaimed" in e for e in ev) >= 2),
                check("R1 resumed requests reused their checkpoints", (a2.get("cached") or 0) > 1000 and (b2.get("cached") or 0) > 1000,
                      f"cached A2={a2.get('cached')} B2={b2.get('cached')}")]
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)


# ---- R0
if want("R0"):
    print("\nR0: reclaim off (control)", flush=True)
    assert start(floor, env=["GUFO_PAGED_KV_RECLAIM=0", "GUFO_PAGED_KV_WAIT_MS=0"])
    a1 = chat(A_PROMPT); show("A1", a1)
    b1 = chat(B_PROMPT); show("B1", b1)
    ev = events(); [print("   log:", e) for e in ev]
    results += [check("R0 A1 succeeded", a1["ok"]),
                check("R0 B1 refused with 503", (not b1["ok"]) and b1["err"][0] == 503 and "free memory" in b1["err"][1])]
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)



def spill_variant(label, env, expect_spill, ram=2147483648, expect_tier=None):
    print(f"\n{label}: spill {'on' if expect_spill else 'off'}, --cache-disk", flush=True)
    shutil.rmtree(DISK, ignore_errors=True); os.makedirs(DISK)
    assert start(floor - 140, env=env, disk=True, ram=ram)   # A grows to ~14.7k tokens (~440 MiB) and fits; B_LONG (~440 MiB) then does not, so A must go; A fits again once B is reclaimed
    a = complete(A_COUNT, 5200); show("A (prompt + generated tail)", a)
    b = chat(B_LONG); show("B", b)
    resume = complete(A_COUNT + a["text"], 4) if a["ok"] else {"ok": False}
    show("A resumed (prompt + generated text)", resume)
    ev = events(); [print("   log:", e) for e in ev]
    spilled = any("slot_spill result=captured" in e for e in ev)
    out = [check(f"{label} A and B and the resume succeeded", a["ok"] and b["ok"] and resume["ok"]),
           check(f"{label} slot_spill captured", spilled == expect_spill, f"(spilled={spilled})")]
    acquires = [e for e in ev if "event=acquire" in e]
    last = acquires[-1] if acquires else ""
    m = re.search(r"reuse=(\w+) selected_tokens=(\d+)", last)
    tier, reused = (m.group(1), int(m.group(2))) if m else ("?", 0)
    out.append(check(f"{label} resume reused the generated tail" if expect_spill else f"{label} resume lost the generated tail",
                     (reused >= 14000) == expect_spill, f"(last acquire: reuse={tier} selected_tokens={reused}, resume {resume.get('wall')} s)"))
    if expect_tier:
        out.append(check(f"{label} resume came from {expect_tier}", tier == expect_tier, f"(tier={tier})"))
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    return out


if want("S1"):
    results += spill_variant("S1", [], True)
if want("S2"):
    results += spill_variant("S2", [], True, ram="off", expect_tier="disk")
if want("S0"):
    results += spill_variant("S0", ["GUFO_PAGED_KV_SPILL=0"], False)

print(f"\nSUMMARY: {sum(results)}/{len(results)} checks passed", flush=True)
sys.exit(0 if all(results) else 1)
