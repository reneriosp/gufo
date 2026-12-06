#!/usr/bin/env python3
"""Parses `-Xcuda-ptxas -v` logs (out/<tu>.log) into a TSV: tu, kernel, regs, spill st/ld, stack, smem, barriers."""
import re, subprocess, sys, glob, os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
rows = []
for log in sorted(glob.glob(os.path.join(out, "*.log"))):
    tu = os.path.basename(log)[:-4]
    cur = None
    for line in open(log, errors="replace"):
        m = re.match(r"ptxas info\s*: Compiling entry function '(\S+)' for", line)
        if m:
            cur = {"tu": tu, "sym": m.group(1)}
            rows.append(cur)
            continue
        if cur is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            cur["stack"], cur["spst"], cur["spld"] = map(int, m.groups())
        m = re.search(r"Used (\d+) registers, used (\d+) barriers(?:, (\d+) bytes cumulative stack size)?(?:, (\d+) bytes smem)?", line)
        if m:
            cur["regs"] = int(m.group(1)); cur["bar"] = int(m.group(2)); cur["smem"] = int(m.group(4) or 0)
syms = [r["sym"] for r in rows]
dem = subprocess.run(["c++filt"], input="\n".join(syms), capture_output=True, text=True).stdout.split("\n") if syms else []
print("tu\tregs\tspill_st\tspill_ld\tstack\tsmem\tbarriers\tkernel")
for r, d in zip(rows, dem):
    d = d.replace("gufo::models::qwen4exp::rocm::(anonymous namespace)::", "").replace("gufo::models::qwen4exp::rocm::", "")
    d = re.sub(r"\(.*\)$", "", d)
    print("\t".join(str(x) for x in (r["tu"], r.get("regs", ""), r.get("spst", ""), r.get("spld", ""), r.get("stack", ""), r.get("smem", ""), r.get("bar", ""), d)))
