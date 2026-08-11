#!/usr/bin/env python3
"""Unified message-size regime map for host-mediated GPU collectives on 8x MI355X.

Two panels sharing a log message-size x-axis:
  (left)  Small/medium LATENCY regime: 8-rank AllReduce completion latency,
          CPU-BAR-bracketed host collective vs persistent GPU LL kernel.
          -> CPU-BAR wins/ties <=512 B; GPU kernel dominates above ~1 KB.
  (right) Large BANDWIDTH regime: DMA host-relay additivity vs message size
          under a saturated 8x8 xGMI all-to-all (per-lane GPU-timed).
          -> relay is an additive egress lane across the bulk range, peaking
             ~1.25x around 1-4 MB, settling ~1.17x at 256 MB; xGMI preserved.
"""
import csv, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def load_coll(path):
    """Parse '  bytes  avg_us ...' tables from kcb / mpi_mediated_coll output."""
    xs, ys = [], []
    for ln in open(path):
        m = re.match(r"\s*(\d+)\s+([\d.]+)", ln)
        if m and not ln.lstrip().startswith("#"):
            xs.append(int(m.group(1)))
            ys.append(float(m.group(2)))
    return xs, ys


def load_relay():
    rows = list(csv.DictReader(open(os.path.join(OUT, "relay_vs_size.csv"))))
    b = [int(r["bytes"]) for r in rows]
    return (b,
            [float(r["additivity"]) for r in rows],
            [float(r["xgmi_kept"]) for r in rows],
            [float(r["send_per_gpu"]) for r in rows])


fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5.2))

# ---- Left: latency regime ----
cx, cy = load_coll(os.path.join(OUT, "cpubar_ar.txt"))
gx, gy = load_coll(os.path.join(OUT, "gpull_ar.txt"))
axL.loglog(cx, cy, "o-", color="#d1495b", label="CPU-BAR host relay (D2H\u2192MPI shmem\u2192H2D)")
axL.loglog(gx, gy, "s-", color="#2e6f95", label="Persistent GPU LL kernel (xGMI)")
axL.axvspan(48, 640, color="#d1495b", alpha=0.10)
axL.text(90, axL.get_ylim()[1] * 0.4 if False else 900, "CPU-BAR\nwins/ties",
         color="#d1495b", fontsize=9, ha="center", va="top")
axL.set_xlabel("message size (bytes)")
axL.set_ylabel("8-rank AllReduce latency (\u00b5s)")
axL.set_title("Small/medium regime: latency\n(CPU-BAR ties GPU kernel \u2264512 B, GPU-SE-free)")
axL.grid(True, which="both", ls=":", alpha=0.4)
axL.legend(fontsize=8, loc="upper left")

# ---- Right: bandwidth regime ----
rb, add, kept, send = load_relay()
axR.semilogx(rb, add, "o-", color="#2a9d8f", label="additivity (D2D+relay)/D2D")
axR.semilogx(rb, kept, "s--", color="#8d99ae", label="xGMI kept (D2D_relay/D2D_base)")
axR.axhline(1.0, color="k", lw=0.8, ls=":")
axR.set_xlabel("relay lane size (bytes), under saturated 8\u00d78 xGMI a2a")
axR.set_ylabel("ratio vs D2D-only baseline")
axR.set_ylim(0.9, 1.35)
axR.set_title("Large regime: bandwidth\n(DMA host relay is an additive egress lane)")
axR.grid(True, which="both", ls=":", alpha=0.4)
axR.legend(fontsize=8, loc="upper left")
ax2 = axR.twinx()
ax2.semilogx(rb, send, "^:", color="#e76f51", label="relay send/GPU (GB/s)")
ax2.set_ylabel("relay send per GPU (GB/s)", color="#e76f51")
ax2.tick_params(axis="y", labelcolor="#e76f51")
ax2.legend(fontsize=8, loc="lower right")

fig.suptitle("Host-mediated GPU collectives on 8\u00d7 MI355X (gfx950): message-size regime map",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(HERE, "regime_map.png")
fig.savefig(out, dpi=130)
print("wrote", out)
