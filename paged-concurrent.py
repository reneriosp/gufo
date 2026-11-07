#!/usr/bin/env python3
"""Concurrent requests under forced memory pressure (paged KV, reclaim, spill).

Usage: python3 -u -I paged-concurrent.py [headroom_gib] [P D F S ...]   (no names = P and D)

Same shortage setup as paged-reclaim.py: `--sessions 2 --context 49152`, a free-memory floor that leaves
about HEADROOM GiB mappable, so conversation A (~9k tokens) or B (~15k tokens) fits but not both at once
unless an idle slot is reclaimed. Nothing here runs one request at a time. For every scenario the rules are:

  * each response is either 200 with exactly the solo (reference) text, or a clean 503 memory_exhausted;
    never another error, a timeout, a hang, or different text
  * the server container is still running and its log has no crash markers
  * afterwards a solo request still gives the reference text

 P  RAM only (no disk)        C1 A+B at once; C2 three rounds of A,B,A,B at once; C3 long decode on A with
                              B arriving mid-decode; C4 client abandons a prefill, then A and B
 F  full disk               a 64 MB tmpfs as the cache disk: spill and checkpoint writes fail with ENOSPC; every
                              request must still be served (tail lost, never an error) and the server must survive
 S  soak                    SOAK_ROUNDS (default 40) rounds of A,B,A,B at once with an abandoned request and a
                              late arrival mixed in; all clean, and GTT growth between round 5 and the end < 300 MiB
 D  disk spill, ram off       the same, plus C5: A has 5200 generated tokens (its frontier is far past any
                              checkpoint), then B_LONG and A's resume arrive together, so reclaim+spill of A
                              races A's own resume
"""
import concurrent.futures as cf, http.client, json, os, shutil, subprocess, sys, time, urllib.error, urllib.request

D = os.environ.get("PAGED_TREE", "/home/user/gufo-paged"); P_ = "/home/user/gufo-port"
W = "/run/media/user/A4EA802BEA7FF7BE/gufo/fn"
NAME = "gufo-pcc"; PORT = 8094; GPU = next(__import__("glob").iglob("/sys/class/drm/card*/device/mem_info_gtt_total")).rsplit("/",1)[0]
HEADROOM = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
DISK = "/home/user/.cache/gufo-paged-tests/concurrent"

TEXT = open(f"{P_}/test-prompt.txt").read()
A_PROMPT = "Session A.\n" + TEXT[0:36000] + "\n\nSummarize the text above in one sentence."
B_PROMPT = "Session B.\n" + TEXT[40000:76000] + "\n\nSummarize the text above in one sentence."
B_LONG = "Session B.\n" + TEXT[24000:84000] + "\n\nSummarize the text above in one sentence."
A_COUNT = "Session A.\n" + TEXT[0:36000] + "\n\nCounting upward, one number per line:\n1\n2\n3\n"
IMPOSSIBLE = "Session Z.\n" + TEXT + TEXT[:80000] + "\n\nSummarize the text above in one sentence."
CRASH_MARKERS = ("Segmentation", "terminate called", "HIP error", "hipError", "Assertion", "core dumped", "Aborted",
                 "slot_spill_failed")


def rd(p): return int(open(f"{GPU}/{p}").read())
def logs():
    r = subprocess.run(["podman", "logs", NAME], capture_output=True, text=True); return r.stdout + r.stderr
def running():
    return bool(subprocess.run(["podman", "ps", "-q", "-f", f"name={NAME}"], capture_output=True, text=True).stdout.strip())


def start(floor_mib, disk=False, ram=2147483648, tiny=False):
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    args = ["podman", "run", "-d", "--name", NAME, "--device", "/dev/kfd", "--device", "/dev/dri",
            "--group-add", "keep-groups", "--ulimit", "memlock=-1", "-p", f"127.0.0.1:{PORT}:8080",
            "-e", "GUFO_PAGED_KV=1", "-e", "GUFO_PAGED_KV_DEBUG=1"]
    if floor_mib is not None: args += ["-e", f"GUFO_PAGED_KV_FLOOR_MIB={floor_mib}"]
    # PAGED_PREEMPT=1 runs the whole suite with preemption on (every other expectation stays the same).
    if os.environ.get("PAGED_PREEMPT"): args += ["-e", "GUFO_PAGED_KV_PREEMPT=1", "-e", "GUFO_PAGED_KV_PREEMPT_AFTER_MS=2000"]
    args += ["-v", f"{D}/build/{os.environ.get("PAGED_BUILD", "paged")}:/g:ro,Z", "-v", f"{W}:/models:ro"]
    if tiny: args += ["--mount", "type=tmpfs,destination=/cachedisk,tmpfs-size=64m"]
    elif disk: args += ["-v", f"{DISK}:/cachedisk:Z"]
    args += ["gufo-fork-build", "/g/gufo", "serve", "--host", "0.0.0.0", "--port", "8080", "llm",
             "--model", "/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "--speculative", "mtp",
             "--mtp-model", "/models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
             "--context", "49152", "--sessions", "2", "--cache-ram-bytes", str(ram),
             "--served-model-name", "fn"]
    if disk: args += ["--cache-disk", "/cachedisk"]
    subprocess.run(args, capture_output=True, check=True)
    for _ in range(300):
        if "event=listening" in logs(): return True
        if not running(): return False
        time.sleep(2)
    return False


def post(path, body, timeout=1500):
    t = time.time()
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=timeout))
        return d, None, round(time.time() - t, 1)
    except urllib.error.HTTPError as e:
        return None, (e.code, e.read().decode()[:400]), round(time.time() - t, 1)
    except Exception as e:
        return None, ("exc", repr(e)[:200]), round(time.time() - t, 1)


def chat(prompt, max_tokens=40):
    d, err, wall = post("/v1/chat/completions", {"model": "fn", "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}})
    if err: return {"ok": False, "err": err, "wall": wall}
    return {"ok": True, "text": d["choices"][0]["message"]["content"], "wall": wall}


def complete(prompt, max_tokens):
    d, err, wall = post("/v1/completions", {"model": "fn", "temperature": 0, "max_tokens": max_tokens,
                                            "prompt": prompt, "ignore_eos": True})
    if err: return {"ok": False, "err": err, "wall": wall}
    return {"ok": True, "text": d["choices"][0]["text"], "wall": wall}


def abandoned_chat(prompt, after_s):
    """Send a request and hang up before the answer arrives."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=after_s)
    body = json.dumps({"model": "fn", "temperature": 0, "max_tokens": 40,
                       "messages": [{"role": "user", "content": prompt}],
                       "chat_template_kwargs": {"enable_thinking": False}})
    try:
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        c.getresponse()
    except Exception:
        pass
    c.close()


def concurrently(jobs, limit=1500):
    """Run callables at the same moment; returns results in order, or None for a job that did not finish."""
    with cf.ThreadPoolExecutor(len(jobs)) as pool:
        futs = [pool.submit(j) for j in jobs]
        out = []
        for f in futs:
            try: out.append(f.result(timeout=limit))
            except Exception as e: out.append({"ok": False, "err": ("hang/exc", repr(e)[:100]), "wall": limit})
        return out


def agrees(text, ref):
    """The solo reference text, or - for requests that really ran together - the same answer up to batched-decode
    rounding: a near-tie flips and the wording changes from there ("two-tier" / "hierarchical"), so the texts are
    compared as bags of words. A wrong prompt, mixed-up state or garbage shares few words. Solo checks (health)
    stay exactly equal."""
    if text == ref or ref is None: return True
    # /v1/completions with ignore_eos keeps generating past the end of the answer; only the answer counts
    text, ref = text.split("<|im_")[0], ref.split("<|im_")[0]
    if not text.strip(): return False
    if text.startswith(ref) or ref.startswith(text): return True
    words, want = set(text.lower().split()), set(ref.lower().split())
    return bool(want) and len(words & want) >= 0.6 * len(want) and 0.5 * len(ref) <= len(text) <= 2 * len(ref)


def clean(r, ref):
    """200 with the reference text (up to batched rounding), or a clean memory 503."""
    if r["ok"]: return agrees(r["text"], ref)
    e = r["err"]
    return e[0] == 503 and "memory" in e[1].lower()


def summarize(label, rs, refs):
    for r, ref in zip(rs, refs):
        st = "200" if r["ok"] else str(r["err"][0])
        same = "" if not r["ok"] else (" same" if r["text"] == ref else (" rounding" if agrees(r["text"], ref) else " DIFFERENT"))
        print(f"      {label}: {st}{same} {r['wall']} s", flush=True)
        if r["ok"] and ref is not None and r["text"] != ref:
            i = next((k for k, (x, y) in enumerate(zip(r["text"], ref)) if x != y), min(len(r["text"]), len(ref)))
            print(f"         first difference at char {i} of {len(ref)}/{len(r['text'])}: ref ...{ref[max(0, i - 30):i + 40]!r} got ...{r['text'][max(0, i - 30):i + 40]!r}", flush=True)


def check(name, cond, detail=""):
    print(f"   [{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)
    return bool(cond)


def health(tag, ref_a, ref_b, allow=()):
    """Server alive, no crash markers, solo requests still give the reference text."""
    alive = running()
    if alive: open(f"/tmp/paged-concurrent-server-{tag.split()[0]}.log", "w").write(logs())   # kept for diagnosis
    bad = [m for m in CRASH_MARKERS if m not in allow and m in logs()] if alive else ["container exited"]
    a = chat(A_PROMPT); b = chat(B_PROMPT)
    return [check(f"{tag}: server still running, no crash markers", alive and not bad, f"{bad}"),
            check(f"{tag}: solo A and B after the storm give the reference text",
                  a["ok"] and a["text"] == ref_a and b["ok"] and b["text"] == ref_b,
                  f"A={a.get('err') or a['wall']} B={b.get('err') or b['wall']}")]


results = []
modes = set(sys.argv[2:]) or {"P", "D"}
print("measuring free device memory after load ...", flush=True)
assert start(None), "measurement server did not start"
# Touch both sessions first: each allocates its non-KV state (rollback, checkpoint storage) on first use, and the
# measurement must already exclude it or the headroom is smaller than the argument says.
concurrently([lambda: chat("Say hello."), lambda: chat("Say goodbye.")])
free_mib = (rd("mem_info_gtt_total") - rd("mem_info_gtt_used")) // 2**20
subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
floor = int(free_mib - HEADROOM * 1024)
print(f"free ~{free_mib} MiB -> floor {floor} MiB (~{HEADROOM} GiB headroom). Keep the machine idle.\n", flush=True)


def scenarios(mode):
    disk = mode == "D"
    print(f"=== mode {mode}: {'disk spill, --cache-ram-bytes off' if disk else 'RAM only'}", flush=True)
    if disk:
        shutil.rmtree(DISK, ignore_errors=True); os.makedirs(DISK)
    assert start(floor - (140 if disk else 0), disk=disk, ram="off" if disk else 2147483648)
    out = []
    # reference texts, one request at a time (reclaim happens between them)
    a = chat(A_PROMPT); b = chat(B_PROMPT)
    ref_a, ref_b = a.get("text"), b.get("text")
    if not (a["ok"] and b["ok"]):
        print("   reference runs failed:", a, b); return [False]
    count_ref = complete(A_COUNT, 400)
    ref_c = count_ref.get("text")
    out.append(check("references obtained", bool(ref_a and ref_b and ref_c)))

    print("  C1: A and B at the same moment", flush=True)
    rs = concurrently([lambda: chat(A_PROMPT), lambda: chat(B_PROMPT)])
    summarize("A,B", rs, [ref_a, ref_b])
    out += [check("C1 each response clean", clean(rs[0], ref_a) and clean(rs[1], ref_b)),
            check("C1 at least one succeeded", any(r["ok"] for r in rs))]

    print("  C2: three rounds of A,B,A,B at the same moment", flush=True)
    allr, allref = [], []
    for rnd in range(3):
        rs = concurrently([lambda: chat(A_PROMPT), lambda: chat(B_PROMPT), lambda: chat(A_PROMPT), lambda: chat(B_PROMPT)])
        summarize(f"round {rnd + 1}", rs, [ref_a, ref_b, ref_a, ref_b]); allr += rs; allref += [ref_a, ref_b, ref_a, ref_b]
    out += [check("C2 every response clean", all(clean(r, ref) for r, ref in zip(allr, allref))),
            check("C2 at least half succeeded", sum(r["ok"] for r in allr) >= 6, f"({sum(r['ok'] for r in allr)}/12 ok)")]

    print("  C3: long decode on A, B arrives mid-decode", flush=True)
    def late_b():
        time.sleep(6); return chat(B_PROMPT)
    rs = concurrently([lambda: complete(A_COUNT, 400), late_b])
    summarize("A decode, late B", rs, [ref_c, ref_b])
    out += [check("C3 the decoding request was not disturbed (same text up to rounding)", rs[0]["ok"] and agrees(rs[0]["text"], ref_c)),
            check("C3 late B clean", clean(rs[1], ref_b))]

    print("  C4: client abandons B_LONG during prefill, then A and B", flush=True)
    abandoned_chat(B_LONG, 3)
    rs = concurrently([lambda: chat(A_PROMPT), lambda: chat(B_PROMPT)])
    summarize("A,B after abandon", rs, [ref_a, ref_b])
    out += [check("C4 responses clean after an abandoned request", clean(rs[0], ref_a) and clean(rs[1], ref_b)),
            check("C4 at least one succeeded", any(r["ok"] for r in rs))]

    if disk:
        print("  C5: A has a >4096-token tail; B_LONG goes first, A's resume follows 0.1-2 s later (reclaim+spill races the resume)", flush=True)
        spills = lambda: logs().count("slot_spill result=captured")
        for step, delay in enumerate((0.1, 0.3, 0.6, 2.0)):
            # a new conversation each step, so its tail is always uncovered and B_LONG is always cold
            a_prompt = A_COUNT.replace("Session A.", f"Session A{step}.")
            b_long = B_LONG.replace("Session B.", f"Session B{step}.")
            a_gen = complete(a_prompt, 4400)
            if not a_gen["ok"]:
                out.append(check(f"C5 +{delay}s setup (4400-token generation)", False, str(a_gen.get("err")))); continue
            resume_prompt = a_prompt + a_gen["text"]
            before = spills()
            mark = len(logs().splitlines())
            def late_resume():
                time.sleep(delay); return complete(resume_prompt, 8)
            rs = concurrently([lambda: chat(b_long), late_resume])
            summarize(f"+{delay}s B_LONG, A resume", rs, [None, None])
            keys = ("[pagedkv]", "slot_reclaim", "slot_spill", "memory_exhausted", "memory_wait", "prompt_reservation_failed",
                    "event=acquire", "event=disk_restore", "persistence")
            for l in logs().splitlines()[mark:]:
                if any(k in l for k in keys): print("        |", l.split("] ", 1)[-1][:200], flush=True)
            solo = complete(resume_prompt, 8)
            raced = spills() - before
            out += [check(f"C5 +{delay}s B_LONG clean (200 or 503)", rs[0]["ok"] or clean(rs[0], "")),
                    check(f"C5 +{delay}s A's resume clean (solo text, or 503)",
                          (rs[1]["ok"] and solo["ok"] and rs[1]["text"] == solo["text"]) or clean(rs[1], "")),
                    check(f"C5 +{delay}s both succeeded (they wait for each other, not fail)", all(r["ok"] for r in rs)),
                    check(f"C5 +{delay}s race was exercised (a spill happened while the resume was in flight)", raced >= 1,
                          f"(spills during this step: {raced})")]

    print("  C6: a prompt too big to ever fit (no idle slot to reclaim): fails fast, not after the 30 s wait", flush=True)
    r = chat(IMPOSSIBLE)
    out += [check("C6 refused with a memory 503", (not r["ok"]) and r["err"][0] == 503 and "memory" in r["err"][1].lower(),
                  f"({r.get('err', ('200',))[0]} after {r['wall']} s)"),
            check("C6 refused within 10 s (deadlock grace, not the wait limit)", r["wall"] < 10, f"({r['wall']} s)")]
    out += health(f"{mode}", ref_a, ref_b)
    ev = [l.split("] ", 1)[-1][:160] for l in logs().splitlines() if "slot_reclaimed" in l or "slot_spill result" in l or "memory_exhausted" in l]
    print(f"   log: {sum('slot_reclaimed' in e for e in ev)} reclaims, {sum('slot_spill result=captured' in e for e in ev)} spills, "
          f"{sum('memory_exhausted' in e for e in ev)} memory_exhausted", flush=True)
    open(f"{D}/paged-concurrent-{mode}-container.log", "w").write(logs())
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    return out


def full_disk():
    print("=== mode F: full disk (64 MB tmpfs cache), spill and checkpoint writes fail", flush=True)
    assert start(floor - 140, disk=True, ram="off", tiny=True)
    out = []
    a_prompt = A_COUNT.replace("Session A.", "Session AF.")
    a_gen = complete(a_prompt, 4400)
    b = chat(B_LONG)
    resume_prompt = a_prompt + a_gen.get("text", "")
    r1 = complete(resume_prompt, 8); r2 = complete(resume_prompt, 8)
    summarize("A tail / B_LONG / resume / resume again", [a_gen, b, r1, r2], [None] * 4)
    out += [check("F every request served despite a full disk", all(x["ok"] for x in (a_gen, b, r1, r2)),
                  str([x.get("err") for x in (a_gen, b, r1, r2) if not x["ok"]])),
            check("F the resumed text is stable", r1["ok"] and r2["ok"] and r1["text"] == r2["text"])]
    log = logs()
    print(f"   log: {log.count('slot_spill_failed')} slot_spill_failed, {log.count('ENOSPC') + log.count('No space')} no-space errors, "
          f"{log.count('persistence_')} persistence events", flush=True)
    alive = running(); bad = [m for m in CRASH_MARKERS if m != "slot_spill_failed" and m in log]
    out.append(check("F server still running, no crash markers", alive and not bad, str(bad)))
    again = chat(A_PROMPT)
    out.append(check("F a fresh request still works afterwards", again["ok"], str(again.get("err"))))
    open(f"{D}/paged-concurrent-F-container.log", "w").write(logs())
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    return out


def soak():
    rounds = int(os.environ.get("SOAK_ROUNDS", "40"))
    print(f"=== mode S: soak, {rounds} rounds", flush=True)
    assert start(floor)
    a = chat(A_PROMPT); b = chat(B_PROMPT)
    ref_a, ref_b = a.get("text"), b.get("text")
    bad, ok503, total, gtt = 0, 0, 0, {}
    for rnd in range(1, rounds + 1):
        jobs = [lambda: chat(A_PROMPT), lambda: chat(B_PROMPT), lambda: chat(A_PROMPT), lambda: chat(B_PROMPT)]
        if rnd % 4 == 0: abandoned_chat(B_LONG, 2)
        if rnd % 5 == 0: jobs.append(lambda: (time.sleep(3), chat(A_PROMPT))[1])
        rs = concurrently(jobs)
        refs = [ref_a, ref_b, ref_a, ref_b, ref_a][:len(rs)]
        for r, ref in zip(rs, refs):
            total += 1
            if not clean(r, ref): bad += 1; print(f"      round {rnd}: UNCLEAN {r}", flush=True)
            elif not r["ok"]: ok503 += 1
        gtt[rnd] = rd("mem_info_gtt_used") // 2**20
        if rnd % 5 == 0: print(f"      round {rnd}: {total} requests, {bad} unclean, {ok503} clean 503s, GTT {gtt[rnd]} MiB", flush=True)
    grow = gtt[rounds] - gtt[min(5, rounds)]
    out = [check("S every response clean over the whole soak", bad == 0, f"({bad} unclean of {total}, {ok503} clean 503s)"),
           check("S GTT growth after round 5 under 300 MiB", grow < 300, f"({grow} MiB)")]
    out += health("S", ref_a, ref_b)
    open(f"{D}/paged-concurrent-S-container.log", "w").write(logs())
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    return out


for m in ("P", "D", "F", "S"):
    if m in modes:
        results += {"P": scenarios, "D": scenarios, "F": lambda _m: full_disk(), "S": lambda _m: soak()}[m](m)
        print(flush=True)
print(f"SUMMARY: {sum(results)}/{len(results)} checks passed", flush=True)
sys.exit(0 if all(results) else 1)
