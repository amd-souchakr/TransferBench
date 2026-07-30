#!/usr/bin/env python3
"""Balanced multi-rail config: size each lane's bytes so the xGMI D2D rail and the
host-staged relay rail finish at the same wall-time.

For a source GPU, its 7 xGMI lanes each run at BW_d2d and its relay (D2H send) lane
runs at BW_relay. If every D2D lane carries B bytes and each relay lane carries
r*B bytes with r = BW_relay / BW_d2d, all lanes finish simultaneously.
Measured (all8, equal-size relay run): BW_d2d/lane=58.0, D2H/lane=37.5 -> r~0.647.
"""
import os
OUT = os.path.dirname(os.path.abspath(__file__))
GPUS = list(range(8))
B = 268435456                       # 256 MiB on the xGMI lanes
BW_D2D, BW_RELAY = 58.0, 37.5
r = BW_RELAY / BW_D2D
Br = int(round(r * B) // 4 * 4)     # multiple of 4 bytes
print(f"ratio r={r:.3f}  D2D bytes={B}  relay bytes={Br}")

t = []
for i in GPUS:
    for j in GPUS:
        if i != j:
            t.append((f"G{i}", f"D{i}", f"G{j}", 1, B))     # xGMI rail
for i in GPUS:
    t.append((f"G{i}", f"D{i}", f"P{i}", 1, Br))            # relay send (D2H)
    t.append((f"P{i}", f"D{i}", f"G{i}", 1, Br))            # relay recv (H2D)

trips = " ".join(f"({s}->{e}->{d} {se} {b})" for (s, e, d, se, b) in t)
with open(os.path.join(OUT, "balanced_all8.cfg"), "w") as f:
    f.write("# Balanced multi-rail a2a: D2D lanes 256M, relay lanes sized to finish together\n")
    f.write("## Balanced multi-rail a2a (BW-ratio sized lanes)\n")
    f.write(f"-{len(t)} {trips}\n")
print(f"wrote balanced_all8.cfg: {len(t)} transfers")
