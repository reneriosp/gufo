#!/usr/bin/env python3
# Per-kernel SASS instruction counts from `cuobjdump -sass`: sass_stats.py FILE.sass [name-substring]
import re, sys, collections
path, pat = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
cur, cnt = None, collections.defaultdict(collections.Counter)
for line in open(path, errors="replace"):
    m = re.match(r"\s+Function : (\S+)", line)
    if m:
        cur = m.group(1); continue
    m = re.match(r"\s+/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", line)
    if m and cur: cnt[cur][m.group(1)] += 1
for fn, c in cnt.items():
    if pat in fn:
        tot = sum(c.values())
        print(f"{fn[:150]}\n   total {tot} " + " ".join(f"{k}={c[k]}" for k in ("HMMA","IMMA","LDSM","LDS","STS","SHFL","LDL","STL","LDG","BAR","BSSY") if c[k]))
