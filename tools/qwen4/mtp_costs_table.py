#!/usr/bin/env python3
"""Turn `gpu_probe --cost-audit 0` logs into the Qwen4 kMtpCycleMilliseconds table (C++ source) and compare
its shape with the Flash-Next table in mtp_costs.hpp.

    python3 tools/qwen4/mtp_costs_table.py src/models/qwen38_flash_next/mtp_costs.hpp audit1.log audit2.log ...

Each cell is the median over every reading of every log; a row is then made non-decreasing in width (a cycle of
more rows is never cheaper than one of fewer), which removes the dips contention leaves in single runs.
"""
import re
import sys
from collections import defaultdict
from statistics import median

header, logs = sys.argv[1], sys.argv[2:]
readings = defaultdict(list)  # (depth, C, width) -> [total_ms]
for path in logs:
    for line in open(path):
        m = re.match(r"MTP_COST depth=(\d+) C=(\d+) width=(\d+) .*total_ms=([\d.]+)", line)
        if m:
            readings[(int(m[1]), int(m[2]), int(m[3]))].append(float(m[4]))

text = open(header).read()
block = text[text.index("kMtpCycleMilliseconds[3][5][8]"):]
block = block[: block.index("};\n\n") + 3]
nums = [float(x) for x in re.findall(r"(\d+\.\d+)F", block)]
depths, concs = (0, 4096, 32768), (1, 2, 4, 6, 8)
old = {(d, c): nums[(i * 5 + j) * 8:(i * 5 + j + 1) * 8] for i, d in enumerate(depths) for j, c in enumerate(concs)}

out = ["inline constexpr float kMtpCycleMillisecondsQwen4[3][5][8] = {"]
for d in depths:
    out.append("    {")
    out.append(f"        // Context {d}")
    for c in concs:
        row = [median(readings[(d, c, w)]) for w in range(1, 9)]
        for i in range(1, 8):
            row[i] = max(row[i], row[i - 1])
        out.append("        {" + ", ".join(f"{v:.1f}F" for v in row) + f"}},  // C{c}")
        shape_new = [v / row[0] for v in row]
        old_row = old[(d, c)]
        shape_old = [o / old_row[0] for o in old_row]
        print(f"depth {d:5d} C{c}: cost(1) qwen4 {row[0]:5.1f} ms (flash {old_row[0]:5.1f})  "
              f"w/1  qwen4 {' '.join(f'{s:.2f}' for s in shape_new)}  |  flash {' '.join(f'{s:.2f}' for s in shape_old)}",
              file=sys.stderr)
    out.append("    },")
out.append("};")
print("\n".join(out))
