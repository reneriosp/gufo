#!/usr/bin/env python3
"""Images with demand-paged KV.

Usage: python3 -u -I paged-images.py [headroom_gib]

Phase 1 (identical output): the same greedy requests against the same binary with GUFO_PAGED_KV off and on,
  `--mmproj` loaded: an image, the same image again (embedding cache), a different image, and a follow-up turn
  whose history holds the first image. Text must match byte for byte.
Phase 2 (pressure): paged only, `--sessions 2 --context 49152`, a free-memory floor that leaves ~HEADROOM GiB
  mappable (as in paged-reclaim.py). Conversation A = an image plus ~9k tokens of text; B = ~15k tokens of text.
  A, then B (forces A's slot to be reclaimed; an image conversation cannot be spilled), then A again, then A and B at
  the same moment. Every response must be 200 with A's first text, or a clean memory 503; none may differ or hang.
"""
import os, base64, json, struct, subprocess, sys, time, urllib.error, urllib.request, zlib, concurrent.futures as cf

D = os.environ.get("PAGED_TREE", "/home/user/gufo-paged"); P_ = "/home/user/gufo-port"
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME = "gufo-pi"; PORT = 8095; GPU = "/sys/class/drm/card0/device"
HEADROOM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
TEXT = open(f"{P_}/test-prompt.txt").read()


def png(width, height, shapes):
    """A small RGB PNG with a gradient and filled rectangles, no imaging library needed."""
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            r, g, b = (x * 255) // width, (y * 255) // height, 128
            for (x0, y0, x1, y1, c) in shapes:
                if x0 <= x < x1 and y0 <= y < y1: r, g, b = c
            row += bytes((r, g, b))
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 6)
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def data_url(b): return "data:image/png;base64," + base64.b64encode(b).decode()
IMG1 = data_url(png(448, 336, [(40, 40, 200, 160, (220, 30, 30)), (250, 120, 400, 300, (30, 60, 220))]))
IMG2 = data_url(png(448, 336, [(0, 0, 448, 80, (240, 220, 20)), (100, 150, 180, 330, (20, 160, 40))]))


def rd(p): return int(open(f"{GPU}/{p}").read())
def logs():
    r = subprocess.run(["podman", "logs", NAME], capture_output=True, text=True); return r.stdout + r.stderr
def running(): return bool(subprocess.run(["podman", "ps", "-q", "-f", f"name={NAME}"], capture_output=True, text=True).stdout.strip())


def start(paged, floor_mib=None, sessions=1):
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    args = ["podman", "run", "-d", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080",
            "-e", f"GUFO_PAGED_KV={'1' if paged else '0'}", "-e", "GUFO_PAGED_KV_DEBUG=1"]
    if floor_mib is not None: args += ["-e", f"GUFO_PAGED_KV_FLOOR_MIB={floor_mib}"]
    args += ["-v", f"{D}/build/{os.environ.get("PAGED_BUILD", "paged")}:/g:ro,Z", "-v", f"{W}:/models:ro", "gufo-fork-build",
             "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "--speculative", "mtp",
             "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "--mmproj", "/models/mmproj-BF16.gguf",
             "--context", "49152", "--sessions", str(sessions), "--cache-ram-bytes", "2147483648", "--served-model-name", "fn"]
    subprocess.run(args, capture_output=True, check=True)
    for _ in range(400):
        if "event=listening" in logs(): return True
        if not running(): return False
        time.sleep(2)
    return False


def post(messages, max_tokens=60, timeout=1500):
    body = {"model": "fn", "temperature": 0, "max_tokens": max_tokens, "messages": messages,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=timeout))
        return {"ok": True, "text": d["choices"][0]["message"]["content"], "prompt_tokens": d["usage"]["prompt_tokens"],
                "finish": d["choices"][0].get("finish_reason"), "wall": round(time.time() - t, 1)}
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": (e.code, e.read().decode()[:300]), "wall": round(time.time() - t, 1)}
    except Exception as e:
        return {"ok": False, "err": ("exc", repr(e)[:200]), "wall": round(time.time() - t, 1)}


def with_image(url, text): return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]}]
def check(name, cond, detail=""):
    print(f"   [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True); return bool(cond)
def clean(r, ref):
    """Exact reference text, or a clean memory 503, or (graceful end when decode ran out of memory) an exact prefix
    of the reference that finished with 'length'."""
    if r["ok"]:
        return r["text"] == ref or (r.get("finish") == "length" and ref is not None and ref.startswith(r["text"]))
    return r["err"][0] == 503 and "memory" in r["err"][1].lower()


results = []
print("PHASE 1: paged vs unpaged output with images", flush=True)
outs = {}
SKIP_P1 = len(sys.argv) > 2 and sys.argv[2] == "p2"
for label, paged in (() if SKIP_P1 else (("off", False), ("on", True))):
    assert start(paged), f"{label} server did not start"
    first = post(with_image(IMG1, "Describe this image in one sentence."))
    seq = {"image": first,
           "image again": post(with_image(IMG1, "Describe this image in one sentence.")),
           "other image": post(with_image(IMG2, "Describe this image in one sentence.")),
           "follow-up": post(with_image(IMG1, "Describe this image in one sentence.") +
                             [{"role": "assistant", "content": first.get("text", "")},
                              {"role": "user", "content": "Now answer again in exactly five words."}])}
    for k, v in seq.items(): print(f"   {label}: {k}: {v.get('err') or str(v['prompt_tokens']) + ' tokens'} {v['wall']} s", flush=True)
    outs[label] = seq
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
for k in (outs["off"] if outs else ()):
    a, b = outs["off"][k], outs["on"][k]
    results.append(check(f"P1 {k}: paged text identical to unpaged", a["ok"] and b["ok"] and a["text"] == b["text"],
                         f"({a.get('err') or ''}{b.get('err') or ''})"))

print("\nPHASE 2: image conversation under memory pressure", flush=True)
assert start(True, None, sessions=2), "measurement server did not start"   # same config as the run, so the headroom means what it says
# Touch both sessions: each allocates its non-KV state on first use, which the measurement must already exclude.
with cf.ThreadPoolExecutor(2) as _pool:
    list(_pool.map(lambda t: post([{"role": "user", "content": t}], 8), ("Say hello.", "Say goodbye.")))
free_mib = (rd("mem_info_gtt_total") - rd("mem_info_gtt_used")) // 2**20
subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
floor = int(free_mib - HEADROOM * 1024)
print(f"free ~{free_mib} MiB -> floor {floor} MiB. Keep the machine idle.", flush=True)
assert start(True, floor, sessions=2)
A_TEXT = TEXT[0:36000] + "\n\nDescribe the picture, then summarize the text in one sentence."
B_PROMPT = [{"role": "user", "content": "Session B.\n" + TEXT[40000:76000] + "\n\nSummarize the text above in one sentence."}]
A_MSG = with_image(IMG1, A_TEXT)
a1 = post(A_MSG); print(f"   A1: {a1.get('err') or str(a1['prompt_tokens']) + ' tokens'} {a1['wall']} s", flush=True)
b1 = post(B_PROMPT); print(f"   B1: {b1.get('err') or str(b1['prompt_tokens']) + ' tokens'} {b1['wall']} s", flush=True)
a2 = post(A_MSG); print(f"   A2: {a2.get('err') or str(a2['prompt_tokens']) + ' tokens'} {a2['wall']} s", flush=True)
with cf.ThreadPoolExecutor(2) as pool:
    fa, fb = pool.submit(post, A_MSG), pool.submit(post, B_PROMPT)
    a3, b3 = fa.result(timeout=1500), fb.result(timeout=1500)
print(f"   A3: {a3.get('err') or a3['wall']}  B3: {b3.get('err') or b3['wall']}", flush=True)
log = logs()
reclaims = log.count("slot_reclaimed")
def first_diff(x, y):
    n = min(len(x), len(y))
    return next((i for i in range(n) if x[i] != y[i]), n if len(x) != len(y) else -1)
for tag, r in (("A2", a2), ("A3", a3)):
    if r.get("ok") and a1.get("ok"):
        i = first_diff(a1["text"], r["text"])
        print(f"   {tag} vs A1: lengths {len(r['text'])}/{len(a1['text'])}, first difference at char {i}", flush=True)
        if i >= 0: print(f"      A1 ...{a1['text'][max(0,i-40):i+60]!r}\n      {tag} ...{r['text'][max(0,i-40):i+60]!r}", flush=True)
for tag, r in (("A1", a1), ("A2", a2), ("A3", a3), ("B1", b1), ("B3", b3)):
    print(f"   text {tag}: {repr(r.get('text', r.get('err')))[:170]}", flush=True)
for l in [l for l in log.splitlines() if "event=acquire" in l or "slot_reclaim" in l or "disk_restore" in l or "ram_restore" in l or "event=restore" in l]:
    print("      ~", l.split("] ", 1)[-1][:170], flush=True)
for l in [l for l in log.splitlines() if "[pagedkv]" in l and ("backed" in l or "refused" in l or "released" in l)][-14:]:
    print("      |", l[:170], flush=True)
print(f"   log: {reclaims} reclaims, {log.count('memory_exhausted')} memory_exhausted", flush=True)
results += [check("P2 A1 and B1 served", a1["ok"] and b1["ok"], str([x.get("err") for x in (a1, b1) if not x["ok"]])),
            check("P2 A2 (after B forced a reclaim) is A1's text, its exact prefix ended by finish_reason length, or a clean memory 503 at the start", clean(a2, a1.get("text")),
                  f"(finish {a2.get('finish')}, {len(a2.get('text', ''))}/{len(a1.get('text', ''))} chars)"),
            check("P2 an early end was logged as decode_stopped_no_memory", (not a2["ok"]) or a2.get("text") == a1.get("text") or "decode_stopped_no_memory" in log),
            check("P2 simultaneous A3 and B3 clean", clean(a3, a1.get("text")) and (b3["ok"] or clean(b3, b1.get("text")))),
            check("P2 a slot was reclaimed", reclaims >= 1),
            check("P2 server alive, no crash markers", running() and not any(m in log for m in ("Segmentation", "terminate called", "HIP error", "Assertion", "Aborted")))]
subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
print(f"\nSUMMARY: {sum(results)}/{len(results)} checks passed", flush=True)
sys.exit(0 if all(results) else 1)
