#!/usr/bin/env python3
"""Fixed-payload multi-rail a2a for a chosen GPU group (env GROUP, default all8).

Each GPU sends the SAME total bytes as the D2D-only baseline, but a fraction f is
offloaded to the host-staged PCIe relay (1 stream/direction) so the exchange finishes
sooner. f balances the two rails' time:  f = BW_relay / (BW_relay + nlinks*BW_d2d).

IMPORTANT (see findings.md "Investigation"): BW_relay is the *wall-clock* offloadable
send rate, NOT the optimistic per-lane event-timed number. Using event-timed BW
over-commits the relay and REGRESSES completion (the f=0.08 cliff at 8 GPUs). 1 stream
per direction is optimal; more streams oversubscribe the SDMA queues and hurt wall-clock.
"""
import os
OUT = os.path.dirname(os.path.abspath(__file__))
BASE = int(os.environ.get("BASE", 268435456))       # 256 MiB per xGMI lane (baseline)
GROUP = os.environ.get("GROUP", "all8")

GROUPS = {"same2": [0, 1], "diff2": [0, 4], "same4": [0, 1, 2, 3],
          "diff4": [0, 1, 4, 5], "all8": list(range(8))}
# (BW_d2d/lane, wall-clock BW_relay-send/GPU) GB/s, tuned to the completion-time optimum
# per investigate3.py. all8 relay ~26 -> f~0.06 sweet spot (relay hidden under D2D tail).
BW = {"same2": (58.5, 48.5), "diff2": (58.5, 48.5), "same4": (58.5, 44.0),
      "diff4": (58.5, 44.0), "all8": (58.0, 26.0)}

gpus = GROUPS[GROUP]
bw_d2d, bw_relay = BW[GROUP]
nlinks = len(gpus) - 1
f = bw_relay / (bw_relay + nlinks * bw_d2d)
xgmi = int((1 - f) * BASE) // 4 * 4
relay = int(f * nlinks * BASE) // 4 * 4
ceiling = (nlinks * bw_d2d + bw_relay) / (nlinks * bw_d2d)
print(f"[{GROUP}] nlinks={nlinks}  f={f:.4f}  xGMI lane={xgmi}B  relay lane={relay}B  "
      f"predicted-ceiling={ceiling:.2f}x (compare.py reports the actual measured speedup)")

t = [(f"G{i}", f"D{i}", f"G{j}", 1, xgmi) for i in gpus for j in gpus if i != j]
t += [(f"G{i}", f"D{i}", f"P{i}", 1, relay) for i in gpus]     # relay send (D2H)
t += [(f"P{i}", f"D{i}", f"G{i}", 1, relay) for i in gpus]     # relay recv (H2D)
trips = " ".join(f"({s}->{e}->{d} {se} {b})" for (s, e, d, se, b) in t)
with open(os.path.join(OUT, f"offload_{GROUP}.cfg"), "w") as fh:
    fh.write(f"# Fixed-payload multi-rail a2a, group={GROUP}, offload f={f:.4f}\n")
    fh.write(f"## Multi-rail a2a group={GROUP}: xGMI (1-f) + relay f, same payload as D2D-only\n")
    fh.write(f"-{len(t)} {trips}\n")
print(f"wrote offload_{GROUP}.cfg: {len(t)} transfers")
