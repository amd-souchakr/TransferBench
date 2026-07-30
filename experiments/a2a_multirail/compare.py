#!/usr/bin/env python3
"""Compare D2D-only vs multi-rail: completion time and effective a2a bandwidth."""
import os, re, sys
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
row = re.compile(r"Transfer\s+\d+\s*[│|]\s*([\d.]+)\s*GB/s\s*[│|]\s*([\d.]+)\s*ms\s*[│|]\s*(\d+)\s*bytes.*?([GPCF]\d)\s*->\s*D\d+.*?->\s*([GPCF]\d)")
cpu = re.compile(r"Aggregate \(CPU\)\s*[│|]\s*([\d.]+)\s*GB/s\s*[│|]\s*([\d.]+)\s*ms")


def load(name):
    lanes = []          # (bw, ms, bytes, kind)
    cpu_ms = None
    for ln in open(os.path.join(OUT, name)):
        m = row.search(ln)
        if m:
            s, d = m.group(4)[0], m.group(5)[0]
            kind = "D2D" if s == "G" and d == "G" else ("D2H" if s == "G" else "H2D")
            lanes.append((float(m.group(1)), float(m.group(2)), int(m.group(3)), kind))
        c = cpu.search(ln)
        if c:
            cpu_ms = float(c.group(2))
    return lanes, cpu_ms


def report(tag, name):
    lanes, cpu_ms = load(name)
    # a2a payload actually delivered to peers = xGMI D2D bytes + relay-delivered (H2D) bytes
    d2d_bytes = sum(b for (_, _, b, k) in lanes if k == "D2D")
    relay_bytes = sum(b for (_, _, b, k) in lanes if k == "H2D")
    useful = d2d_bytes + relay_bytes
    completion = max(ms for (_, ms, _, _) in lanes)          # slowest lane = when a2a is done
    eff = useful / (completion / 1e3) / 1e9                  # GB/s effective a2a throughput
    kinds = {}
    for _, ms, _, k in lanes:
        kinds.setdefault(k, []).append(ms)
    detail = "  ".join(f"{k}:{min(v):.2f}-{max(v):.2f}ms" for k, v in kinds.items())
    print(f"{tag:<12} completion={completion:6.2f} ms   useful={useful/1e9:6.2f} GB   "
          f"eff_a2a={eff:7.1f} GB/s   [{detail}]")
    return completion, eff


d2d_file = sys.argv[1] if len(sys.argv) > 1 else "cmp_d2d.txt"
multi_file = sys.argv[2] if len(sys.argv) > 2 else "cmp_multi.txt"
label = sys.argv[3] if len(sys.argv) > 3 else ""
print(f"Comparison {label}: D2D-only a2a  vs  multi-rail (same total payload)")
print("-" * 104)
c0, e0 = report("D2D-only", d2d_file)
c1, e1 = report("multi-rail", multi_file)
print("-" * 104)
print(f"speedup (completion): {c0 / c1:.2f}x     effective-BW gain: {e1 / e0:.2f}x\n")
