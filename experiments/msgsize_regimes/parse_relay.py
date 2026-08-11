#!/usr/bin/env python3
"""Parse the relay size-sweep into an additivity-vs-message-size table + CSV.

For each size we report, using per-lane GPU-timed BW (immune to the barrier
artifact that deflates the whole-test CPU-timed aggregate):
  - D2D aggregate (baseline vs with-relay) and xGMI_kept = D2D_relay / D2D_base
  - relay egress added (D2H + H2D aggregate)
  - additivity = (D2D_relay + relay) / D2D_base  (>1 means net egress gained)
  - per-GPU relay send rate (D2H aggregate / 8)
"""
import glob, os, re, csv

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
row = re.compile(r"Transfer\s+\d+\s*[│|]\s*([\d.]+)\s*GB/s.*?[│|]\s*([GPCF]\d)\s*->\s*D\d+.*?->\s*([GPCF]\d)")


def classify(s, d):
    s, d = s[0], d[0]
    if s == "G" and d == "G":
        return "D2D"
    if s == "G":
        return "D2H"
    if d == "G":
        return "H2D"
    return "other"


def parse(path):
    cats = {"D2D": [], "D2H": [], "H2D": [], "other": []}
    for ln in open(path):
        m = row.search(ln)
        if m:
            cats[classify(m.group(2), m.group(3))].append(float(m.group(1)))
    return cats


def sizes():
    s = set()
    for p in glob.glob(os.path.join(OUT, "a2a_d2d_*.txt")):
        m = re.search(r"_(\d+)\.txt$", p)
        if m:
            s.add(int(m.group(1)))
    return sorted(s)


def agg(cfg, B, cat):
    p = os.path.join(OUT, f"{cfg}_{B}.txt")
    if not os.path.exists(p):
        return None
    return sum(parse(p)[cat])


rows = []
hdr = f"{'bytes':>10} {'D2D_base':>9} {'D2D_1:1':>9} {'kept':>6} {'D2H':>7} {'H2D':>7} {'relay+':>7} {'addtv':>6} {'send/GPU':>9}"
print(hdr)
print("-" * len(hdr))
for B in sizes():
    base = agg("a2a_d2d", B, "D2D")
    d2d = agg("a2a_d2d_plus_relay", B, "D2D")
    d2h = agg("a2a_d2d_plus_relay", B, "D2H")
    h2d = agg("a2a_d2d_plus_relay", B, "H2D")
    if None in (base, d2d, d2h, h2d) or base == 0:
        continue
    kept = d2d / base
    relay = d2h + h2d
    addtv = (d2d + relay) / base
    send = d2h / 8.0
    print(f"{B:>10} {base:>9.0f} {d2d:>9.0f} {kept:>6.3f} {d2h:>7.0f} {h2d:>7.0f} {relay:>7.0f} {addtv:>6.3f} {send:>9.1f}")
    rows.append(dict(bytes=B, d2d_base=base, d2d_relay=d2d, xgmi_kept=kept,
                     d2h=d2h, h2d=h2d, relay_added=relay, additivity=addtv,
                     send_per_gpu=send))

# also the 2:1 d2h-favoured variant
print("\nD2H-favoured (2:1) variant:")
print(f"{'bytes':>10} {'D2D':>9} {'kept':>6} {'D2H':>7} {'H2D':>7} {'send/GPU':>9}")
for B in sizes():
    base = agg("a2a_d2d", B, "D2D")
    d2d = agg("a2a_d2d_relay_d2hfav", B, "D2D")
    d2h = agg("a2a_d2d_relay_d2hfav", B, "D2H")
    h2d = agg("a2a_d2d_relay_d2hfav", B, "H2D")
    if None in (base, d2d, d2h, h2d) or base == 0:
        continue
    print(f"{B:>10} {d2d:>9.0f} {d2d/base:>6.3f} {d2h:>7.0f} {h2d:>7.0f} {d2h/8.0:>9.1f}")

with open(os.path.join(OUT, "relay_vs_size.csv"), "w", newline="") as f:
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
print(f"\nwrote {os.path.join(OUT, 'relay_vs_size.csv')}")
