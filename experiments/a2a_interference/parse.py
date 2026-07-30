#!/usr/bin/env python3
"""Parse TransferBench per-transfer output into D2D / D2H / H2D aggregates."""
import glob, os, re

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

# Transfer 5 | 60.081 GB/s | 1.117 ms | 67108864 bytes | G0 -> D0:1 -> G1
row = re.compile(r"Transfer\s+\d+\s*[│|]\s*([\d.]+)\s*GB/s.*?[│|]\s*([GPCF]\d)\s*->\s*D\d+.*?->\s*([GPCF]\d)")
agg_cpu = re.compile(r"Aggregate \(CPU\)\s*[│|]\s*([\d.]+)\s*GB/s")


def classify(src, dst):
    s, d = src[0], dst[0]
    if s == "G" and d == "G":
        return "D2D"
    if s == "G" and d in "PCF":
        return "D2H"
    if s in "PCF" and d == "G":
        return "H2D"
    return "other"


def parse(path):
    cats = {"D2D": [], "D2H": [], "H2D": [], "other": []}
    cpu = None
    for ln in open(path):
        m = row.search(ln)
        if m:
            bw = float(m.group(1))
            cats[classify(m.group(2), m.group(3))].append(bw)
            continue
        c = agg_cpu.search(ln)
        if c:
            cpu = float(c.group(1))
    return cats, cpu


print(f"{'config':<34}{'D2D agg':>10}{'#':>4}{'D2H agg':>9}{'#':>4}{'H2D agg':>9}{'#':>4}{'TOTAL':>9}{'CPUagg':>9}")
print("-" * 100)
base_d2d = None
order = ["a2a_d2d", "a2a_d2d_plus_d2h", "a2a_d2d_plus_relay",
         "a2a_d2d_plus_relay_d2hfav", "a2a_d2d_plus_d2d"]
for name in order:
    path = os.path.join(OUT, name + ".txt")
    if not os.path.exists(path):
        continue
    cats, cpu = parse(path)
    d2d = sum(cats["D2D"]); d2h = sum(cats["D2H"]); h2d = sum(cats["H2D"])
    total = d2d + d2h + h2d
    if base_d2d is None:
        base_d2d = d2d
    kept = d2d / base_d2d
    print(f"{name:<34}{d2d:>10.0f}{len(cats['D2D']):>4}{d2h:>9.0f}{len(cats['D2H']):>4}"
          f"{h2d:>9.0f}{len(cats['H2D']):>4}{total:>9.0f}{(cpu or 0):>9.0f}   xGMI_kept={kept:.3f}")

print()
print("Per-lane average GB/s (min/avg/max):")
for name in order:
    path = os.path.join(OUT, name + ".txt")
    if not os.path.exists(path):
        continue
    cats, _ = parse(path)
    parts = []
    for k in ("D2D", "D2H", "H2D"):
        v = cats[k]
        if v:
            parts.append(f"{k} n={len(v)} min={min(v):.1f} avg={sum(v)/len(v):.1f} max={max(v):.1f}")
    print(f"  {name}: " + " | ".join(parts))
