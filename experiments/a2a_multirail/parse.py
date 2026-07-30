#!/usr/bin/env python3
import os, re
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

row = re.compile(r"Transfer\s+\d+\s*[│|]\s*([\d.]+)\s*GB/s\s*[│|]\s*([\d.]+)\s*ms.*?[│|]\s*([GPCF]\d)\s*->\s*[DC]\d+.*?->\s*([GPCF]\d)")
cpuagg = re.compile(r"Aggregate \(CPU\)\s*[│|]\s*([\d.]+)\s*GB/s\s*[│|]\s*([\d.]+)\s*ms")


def cls(s, d):
    a, b = s[0], d[0]
    if a == "G" and b == "G": return "D2D"
    if a == "G" and b in "PCF": return "D2H"
    if a in "PCF" and b == "G": return "H2D"
    if a in "PCF" and b in "PCF": return "H2H"
    return "?"


def parse(name):
    path = os.path.join(OUT, name + ".txt")
    cats = {"D2D": [], "D2H": [], "H2D": [], "H2H": []}
    cpu = (0, 0)
    for ln in open(path):
        m = row.search(ln)
        if m:
            cats[cls(m.group(3), m.group(4))].append((float(m.group(1)), float(m.group(2))))
        c = cpuagg.search(ln)
        if c: cpu = (float(c.group(1)), float(c.group(2)))
    return cats, cpu


def agg(v): return sum(x[0] for x in v)


print("=== GPU multi-rail scaling (GPU-timed per-lane aggregate, GB/s) ===")
print(f"{'group':<8}{'nGPU':>5}{'D2D':>8}{'D2D/ln':>8}{'D2H':>7}{'H2D':>7}{'relayTot':>9}{'gain%':>7}{'xGMIkept':>9}")
scaling = [("same2",2),("diff2",2),("same4",4),("diff4",4),("all8",8)]
for g, n in scaling:
    dcats, _ = parse(f"d2d_{g}")
    rcats, _ = parse(f"relay_{g}")
    d_base = agg(dcats["D2D"])
    d_r = agg(rcats["D2D"]); d2h = agg(rcats["D2H"]); h2d = agg(rcats["H2D"])
    nlanes = len(dcats["D2D"]) or 1
    gain = 100.0*(d_r+d2h+h2d - d_base)/d_base
    print(f"{g:<8}{n:>5}{d_base:>8.0f}{d_base/nlanes:>8.1f}{d2h:>7.0f}{h2d:>7.0f}{d2h+h2d:>9.0f}{gain:>7.1f}{d_r/d_base:>9.3f}")

print()
print("=== Per-lane D2H/H2D avg (GB/s) under relay, same vs diff socket ===")
for g, n in scaling:
    rcats, _ = parse(f"relay_{g}")
    def stat(v): return f"{sum(x[0] for x in v)/len(v):.1f}" if v else "-"
    print(f"  {g:<7} nGPU={n}: D2H/lane={stat(rcats['D2H'])}  H2D/lane={stat(rcats['H2D'])}  D2D/lane={stat(rcats['D2D'])}")

print()
print("=== H2H host DRAM ceiling (CPU-executed, GB/s aggregate copy throughput) ===")
print(f"{'K copies':>9}{'intra agg':>11}{'cross agg':>11}   (each copy moves 1x read + 1x write of DRAM)")
for K in (1,2,4,8):
    ic,_ = parse(f"h2h_intra_k{K}"); cc,_ = parse(f"h2h_cross_k{K}")
    print(f"{K:>9}{agg(ic['H2H']):>11.1f}{agg(cc['H2H']):>11.1f}")
