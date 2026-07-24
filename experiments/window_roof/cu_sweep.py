# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Window injection-rate roofline vs CU concurrency: injection rate vs WINDOW, one line
per producer/consumer CU count, at a fixed message size.

Companion to window_sweep.py.  Each threadblock owns an independent WINDOW-slot ring
(one producer<->consumer pair), so the aggregate in-flight credit on the single XGMI
link is CU * WINDOW.  This chart shows how adding CUs (more independent rings) raises
the injection-rate plateau and how the latency (WINDOW=1) point moves with CU count.

Metric = aggregate producer injection rate (Mmsg/s across all CU rings), single-GPU
producer wall_clock64.

Run:
    uv run experiments/window_roof/cu_sweep.py
    uv run experiments/window_roof/cu_sweep.py --replot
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

PROTOCOL = "LL64"                              # protocol to sweep (RAW | LL | LL64)
MSG_SIZE = "4K"                                # fixed message size
WINDOW_EXPONENTS = list(range(0, 13))          # WINDOW = 2^0 .. 2^12 (1 .. 4096)
CU_COUNTS = [1, 2, 4, 8, 16, 32, 64]           # one line per CU count

BLOCKSIZE = 256
NUM_MESSAGES = 12000
NUM_WARMUPS = 1500
NUM_ITERATIONS = 5

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def run_sweep() -> list[dict]:
    windows = [1 << e for e in WINDOW_EXPONENTS]
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        PROTOCOL=PROTOCOL, SIZES=MSG_SIZE,
        WINDOWS=",".join(str(w) for w in windows),
        NUM_SUB_EXECS=",".join(str(c) for c in CU_COUNTS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    print(f"Running streamwindow CU sweep ({PROTOCOL}, {MSG_SIZE}, "
          f"{len(CU_COUNTS)} CU counts x {len(windows)} windows) ...", flush=True)
    proc = subprocess.run([str(TB), "streamwindow"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streamwindow failed")
    return parse_csv(proc.stdout)


def parse_csv(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9 or parts[0] != PROTOCOL:
            continue
        rows.append(dict(
            proto=parts[0], bytes=int(parts[1]), window=int(parts[2]), se=int(parts[3]),
            inject=float(parts[5]), deliver=float(parts[6]), gbps=float(parts[7]),
            valid=parts[8],
        ))
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    csv_path = HERE / "cu_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "bytes", "window", "se", "inject",
                                          "deliver", "gbps", "valid"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")

    print("\nPlateau injection rate (Mmsg/s, median over largest windows) by CU count:")
    for cu in CU_COUNTS:
        ys = sorted([(r["window"], r["inject"]) for r in rows if r["se"] == cu])
        if ys:
            plateau = float(np.median([v for _, v in ys[-3:]]))
            print(f"  {cu:3d} CU : {plateau:8.3f}")

    make_plot(rows)
    return 0


def replot() -> int:
    csv_path = HERE / "cu_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(proto=row["proto"], bytes=int(row["bytes"]),
                             window=int(row["window"]), se=int(row["se"]),
                             inject=float(row["inject"]), deliver=float(row["deliver"]),
                             gbps=float(row["gbps"]), valid=row["valid"]))
    make_plot(rows)
    return 0


def make_plot(rows: list[dict]):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    cus = sorted({r["se"] for r in rows})

    for idx, cu in enumerate(cus):
        pts = sorted([(r["window"], r["inject"]) for r in rows if r["se"] == cu])
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MARKERS[idx % len(MARKERS)],
                markersize=5, lw=1.9, color=COLORS[idx % len(COLORS)], label=f"{cu} CU")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    windows = sorted({r["window"] for r in rows})
    ax.set_xticks(windows)
    ax.set_xticklabels([str(w) for w in windows])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    ax.set_xlabel("WINDOW (ring credit per block; aggregate in-flight = CU * WINDOW)")
    ax.set_ylabel("aggregate producer injection rate  (Mmsg/s)")
    ax.set_title("Injection-rate roofline vs window and CU concurrency\n"
                 f"{PROTOCOL} ring, {MSG_SIZE} messages, one-way G{SRC_GPU}->G{DST_GPU} "
                 f"over XGMI (gfx950, producer-clock timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="best", framealpha=0.9, title="producer/consumer CUs")

    fig.tight_layout()
    out = HERE / "cu_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
