#!/usr/bin/env python3
"""Summarizes upstream functional-run directories (comparison.json + report.json).
usage: summarize.py <result-dir>...   (names relative to functional-results/ are accepted)"""
import json, os, sys
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "functional-results") + os.sep
def summ(name):
    d = name if os.path.isdir(name) else B + name
    try:
        r = json.load(open(d + "/report.json")); c = json.load(open(d + "/comparison.json"))
    except Exception as e:
        return f"{os.path.basename(d.rstrip('/')):<14} (no result: {type(e).__name__})"
    m = c["measurements"]; fl = [x for x in m if x["status"] != "passed"]
    worst = max((x["change_percent"] or 0 for x in fl), default=0)
    return (f'{os.path.basename(d.rstrip("/")):<14} functional {r.get("functional_status")}  '
            f'correctness changes {len(c["quality_or_coverage_changes"])}  flagged {len(fl)}/{len(m)}  '
            f'worst +{worst:.0f}%  startup {r.get("startup_ms", 0) / 1000:.0f}s')
for n in sys.argv[1:]:
    print(summ(n))
