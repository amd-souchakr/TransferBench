# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Window injection-rate roofline: message injection/delivery rate vs WINDOW size.

This is the headline chart for the `streamwindow` preset.  A finite WINDOW-slot
GPU->GPU FIFO ring with credit-based backpressure is driven by concurrent persistent
producer/consumer kernels; we sweep the ring WINDOW (credit) from 1 up to >> BDP for
a set of message sizes and plot the sustained producer injection rate (Mmsg/s).

Interpretation (per the design):
  - WINDOW=1  -> the producer must wait a full round-trip per message: this point is
                 the completion LATENCY (1 / injection_rate = per-message RTT).
  - WINDOW>>BDP -> the producer never stalls on credit: the curve PLATEAUS at the
                 sustainable message-injection roof.

All timing is single-GPU (producer wall_clock64); injection = K / (publish time of the
last message), delivery = K / (time the producer observes the final consumer ack).

Run:
    uv run experiments/window_roof/window_sweep.py
    uv run experiments/window_roof/window_sweep.py --replot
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

PROTOCOL = "RAW"                               # single protocol for this chart (RAW|LL|LL64)
MSG_SIZES = ["256", "1K", "4K", "16K", "64K"]  # one line per message size
WINDOW_EXPONENTS = list(range(0, 13))          # WINDOW = 2^0 .. 2^12 (1 .. 4096)

NUM_SUB_EXECS = 8
BLOCKSIZE = 256
NUM_MESSAGES = 20000
NUM_WARMUPS = 2000
NUM_ITERATIONS = 5

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def parse_bytes(tok: str) -> int:
    tok = tok.strip()
    mult = 1
    if tok[-1] in "KkMmGg":
        mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}[tok[-1].upper()]
        tok = tok[:-1]
    return int(tok) * mult


def run_sweep() -> list[dict]:
    windows = [1 << e for e in WINDOW_EXPONENTS]
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        PROTOCOL=PROTOCOL, SIZES=",".join(MSG_SIZES),
        WINDOWS=",".join(str(w) for w in windows),
        NUM_SUB_EXECS=str(NUM_SUB_EXECS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    print(f"Running streamwindow window sweep ({PROTOCOL}, {len(MSG_SIZES)} sizes x "
          f"{len(windows)} windows, {NUM_SUB_EXECS} CU) ...", flush=True)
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
            proto=parts[0], bytes=int(parts[1]), window=int(parts[2]),
            se=int(parts[3]), bs=int(parts[4]),
            inject=float(parts[5]), deliver=float(parts[6]),
            gbps=float(parts[7]), valid=parts[8],
        ))
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    csv_path = HERE / "window_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "bytes", "window", "se", "bs",
                                          "inject", "deliver", "gbps", "valid"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")

    print("\nInjection rate (Mmsg/s) vs window:")
    sizes = sorted({r["bytes"] for r in rows})
    windows = sorted({r["window"] for r in rows})
    print("  " + "window".rjust(8) + " " + " ".join(f"{human_bytes(s):>8}" for s in sizes))
    for wdw in windows:
        cells = []
        for s in sizes:
            m = [r for r in rows if r["bytes"] == s and r["window"] == wdw]
            cells.append(f"{m[0]['inject']:8.3f}" if m else f"{'--':>8}")
        print(f"  {wdw:8d} " + " ".join(cells))

    make_plot(rows)
    return 0


def replot() -> int:
    csv_path = HERE / "window_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(proto=row["proto"], bytes=int(row["bytes"]),
                             window=int(row["window"]), se=int(row["se"]), bs=int(row["bs"]),
                             inject=float(row["inject"]), deliver=float(row["deliver"]),
                             gbps=float(row["gbps"]), valid=row["valid"]))
    make_plot(rows)
    return 0


def make_plot(rows: list[dict]):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    sizes = sorted({r["bytes"] for r in rows})

    for idx, s in enumerate(sizes):
        pts = sorted([(r["window"], r["inject"]) for r in rows if r["bytes"] == s])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        c = COLORS[idx % len(COLORS)]
        mk = MARKERS[idx % len(MARKERS)]
        ax.plot(xs, ys, marker=mk, markersize=5, lw=1.9, color=c, label=human_bytes(s))
        # Mark the plateau (median of the largest few windows) as a thin guide line.
        plateau = float(np.median(ys[-3:]))
        ax.axhline(plateau, color=c, ls=":", lw=0.8, alpha=0.5)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")

    windows = sorted({r["window"] for r in rows})
    ax.set_xticks(windows)
    ax.set_xticklabels([str(w) for w in windows])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    # Annotate the two regimes.
    ax.text(windows[0], ax.get_ylim()[0], "  WINDOW=1\n  = completion latency",
            fontsize=8, va="bottom", ha="left", color="0.3")

    ax.set_xlabel("WINDOW (ring credit = in-flight messages per block)")
    ax.set_ylabel("producer injection rate  (Mmsg/s)")
    ax.set_title("Message injection-rate roofline vs window size\n"
                 f"{PROTOCOL} ring, one-way G{SRC_GPU}->G{DST_GPU} over XGMI "
                 f"(gfx950, {NUM_SUB_EXECS} CU, producer-clock timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="best", framealpha=0.9, title="message size")

    fig.tight_layout()
    out = HERE / "window_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
