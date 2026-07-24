# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Ablation: effect of the LL/LL64 producer post-store __syncthreads() on injection rate.

The windowed-ring producer has TWO block barriers per message:
  (A) a post-backpressure __syncthreads() -- MANDATORY (rendezvouses the block each message,
      bounds thread skew to one iteration, and thus serializes ring-slot writes), and
  (B) a post-store __syncthreads() -- redundant for LL/LL64 (each line self-publishes via its
      embedded flag; the consumer polls per-line; the final-message timestamp has its own
      barrier).  This script measures how much (B) actually costs.

The preset now exposes barrier (B) via env SYNC_AFTER_STORE (1=on default, 0=off).  We run
the same CU sweep (tiny 8 B messages, large fixed window == unlimited credit) with the
barrier ON and OFF and plot:
  * left  : aggregate injection rate (Mmsg/s) vs CU, both settings, both protocols
  * right : delta = (off - on) / on * 100%  vs CU  (how much removing (B) buys)

Run:
    uv run experiments/cu_msgrate/syncthreads_ablation.py
    uv run experiments/cu_msgrate/syncthreads_ablation.py --replot
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TB = REPO_ROOT / "TransferBench"

SRC_GPU = 0
DST_GPU = 1

PROTOCOLS = ["LL", "LL64"]
MSG_SIZE = "8"
WINDOW = 1024                                   # single large window (credit unlimited)
CU_COUNTS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]

BLOCKSIZE = 256
NUM_MESSAGES = 80000
NUM_WARMUPS = 8000
NUM_ITERATIONS = 7

SYNC_SETTINGS = [1, 0]                          # barrier (B) ON, then OFF

COLORS = {"LL": "#d62728", "LL64": "#2ca02c"}
MARKERS = {"LL": "s", "LL64": "^"}
SYNC_LS = {1: "-", 0: "--"}
SYNC_LABEL = {1: "sync ON", 0: "sync OFF"}


def run_one(sync: int) -> list[dict]:
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        PROTOCOL=",".join(PROTOCOLS), SIZES=MSG_SIZE, WINDOWS=str(WINDOW),
        NUM_SUB_EXECS=",".join(str(c) for c in CU_COUNTS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
        SYNC_AFTER_STORE=str(sync),
    )
    print(f"Running streamwindow ablation (SYNC_AFTER_STORE={sync}) ...", flush=True)
    proc = subprocess.run([str(TB), "streamwindow"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streamwindow failed")
    rows = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9 or parts[0] not in PROTOCOLS:
            continue
        rows.append(dict(proto=parts[0], se=int(parts[3]), sync=sync,
                         inject=float(parts[5]), deliver=float(parts[6]),
                         valid=parts[8]))
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = []
    for sync in SYNC_SETTINGS:
        rows.extend(run_one(sync))

    csv_path = HERE / "syncthreads_ablation.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "se", "sync", "inject", "deliver", "valid"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")

    report(rows)
    make_plot(rows)
    return 0


def replot() -> int:
    csv_path = HERE / "syncthreads_ablation.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(proto=row["proto"], se=int(row["se"]), sync=int(row["sync"]),
                             inject=float(row["inject"]), deliver=float(row["deliver"]),
                             valid=row["valid"]))
    report(rows)
    make_plot(rows)
    return 0


def series(rows, proto, sync):
    return sorted((r["se"], r["inject"]) for r in rows
                  if r["proto"] == proto and r["sync"] == sync)


def report(rows):
    print("\nAggregate injection rate (Mmsg/s): sync ON vs OFF, and delta")
    for proto in PROTOCOLS:
        on = dict(series(rows, proto, 1))
        off = dict(series(rows, proto, 0))
        print(f"\n  {proto}")
        print(f"    {'CU':>4} {'ON':>10} {'OFF':>10} {'delta%':>8}")
        for cu in CU_COUNTS:
            if cu in on and cu in off:
                d = (off[cu] - on[cu]) / on[cu] * 100.0
                print(f"    {cu:>4} {on[cu]:>10.3f} {off[cu]:>10.3f} {d:>+8.2f}")
        # Mean delta over the linear (low-CU) region.
        lin = [cu for cu in CU_COUNTS if cu <= 32 and cu in on and cu in off]
        if lin:
            md = float(np.mean([(off[c] - on[c]) / on[c] * 100.0 for c in lin]))
            print(f"    mean delta (CU<=32): {md:+.2f}%")


def make_plot(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))

    # Panel 1: raw aggregate injection rate, both settings.
    for proto in PROTOCOLS:
        for sync in SYNC_SETTINGS:
            pts = series(rows, proto, sync)
            if not pts:
                continue
            ax1.plot([c for c, _ in pts], [v for _, v in pts],
                     marker=MARKERS[proto], markersize=5, lw=1.8, color=COLORS[proto],
                     ls=SYNC_LS[sync], label=f"{proto} ({SYNC_LABEL[sync]})")
    ax1.set_xlabel("producer/consumer CU count (independent rings)")
    ax1.set_ylabel("aggregate injection rate  (Mmsg/s)")
    ax1.set_title("Raw injection rate: post-store __syncthreads ON vs OFF")
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.set_xlim(0, max(CU_COUNTS) * 1.02)
    ax1.set_ylim(bottom=0)
    ax1.legend(fontsize=8.5, loc="upper left", framealpha=0.9)

    # Panel 2: delta% = (OFF - ON) / ON * 100.
    for proto in PROTOCOLS:
        on = dict(series(rows, proto, 1))
        off = dict(series(rows, proto, 0))
        cus = [c for c in CU_COUNTS if c in on and c in off]
        deltas = [(off[c] - on[c]) / on[c] * 100.0 for c in cus]
        ax2.plot(cus, deltas, marker=MARKERS[proto], markersize=5, lw=1.8,
                 color=COLORS[proto], label=f"{proto}")
    ax2.axhline(0, color="0.4", lw=1.0)
    ax2.set_xlabel("producer/consumer CU count (independent rings)")
    ax2.set_ylabel("delta = (OFF - ON) / ON   (%)")
    ax2.set_title("Speedup from removing the redundant barrier\n(positive = OFF is faster)")
    ax2.grid(True, which="both", ls=":", alpha=0.4)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(CU_COUNTS)
    ax2.set_xticklabels([str(c) for c in CU_COUNTS])
    ax2.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    ax2.legend(fontsize=9, loc="best", framealpha=0.9)

    fig.suptitle("LL/LL64 post-store __syncthreads() ablation -- tiny 8B messages, "
                 f"WINDOW={WINDOW} (unlimited credit), one-way G{SRC_GPU}->G{DST_GPU} XGMI (gfx950)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = HERE / "syncthreads_ablation.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
