# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Per-CU message injection-rate sweep for LL/LL64 with tiny messages and unlimited credit.

This experiment measures the *true per-CU small-message issue rate* R_msg (Mmsg/s) and
its CU-scaling / saturation behaviour, correcting two confounds in the earlier
`window_roof/cu_sweep.py` numbers:

  1. cu_sweep used 4 KB messages -- near/past the payload knee, so at high CU counts it is
     partly *bandwidth*-bound (the single XGMI link saturating), not purely message-rate
     bound.  Here we use the SMALLEST message (SIZES=8) so every message is one line and
     the per-message cost is pure flag publish/poll handshake == R_msg.
  2. The msgsize_sweep per-CU figure was the 16-CU aggregate / 16 -- assuming linear CU
     scaling (never verified) and folding in any link saturation already present at 16 CU.
     Here we sweep CU count and FIT THE SLOPE of the linear (message-rate-bound) region,
     turning an assumption into a measurement.

Key knobs (only the driver config changes; preset/timing/validation are unchanged):
  - PROTOCOL = LL, LL64                    (handshake-dominated protocols)
  - SIZES    = 8                           (one line/message -> pure R_msg)
  - WINDOWS  = 512, 1024                   (large, fixed; credit = CU*WINDOW, so unlimited
                                            even at 1 CU; two windows to confirm the result
                                            is window-independent == truly on the plateau)
  - NUM_SUB_EXECS = 1,2,3,4,6,8,12,16,24,32,48,64  (dense at the low end)

How to read it (two panels):
  * aggregate injection rate (Mmsg/s) vs CU: rises LINEARLY at low CU (each ring adds a
    fixed per-CU R_msg); the slope of a through-origin fit over that region IS R_msg (and
    the intercept ~0 is a sanity check).  Bends over once a shared resource (XGMI
    transaction/injection rate, or the XCC injection ports) saturates.
  * per-CU rate (aggregate / CU) vs CU: a flat shelf at low CU whose value IS R_msg, then
    falls as saturation sets in.

Run:
    uv run experiments/cu_msgrate/cu_msgrate_sweep.py
    uv run experiments/cu_msgrate/cu_msgrate_sweep.py --replot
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

PROTOCOLS = ["LL", "LL64"]                      # handshake-dominated only
MSG_SIZE = "8"                                  # smallest message: one line -> pure R_msg
WINDOWS = [512, 1024]                           # large fixed window(s); two = plateau check
CU_COUNTS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]  # dense at low end

BLOCKSIZE = 256
NUM_MESSAGES = 80000                            # tiny msgs are fast; want a long steady state
NUM_WARMUPS = 8000
NUM_ITERATIONS = 7                              # best-of, robust to XGMI power-state noise

# CU count up to which we consider the aggregate still message-rate-bound (linear region)
# for the through-origin per-CU R_msg fit.  Chosen conservatively; the fit residual and
# the per-CU shelf plot let you verify/adjust it.
LINEAR_FIT_MAX_CU = 8

COLORS = {"LL": "#d62728", "LL64": "#2ca02c"}
MARKERS = {"LL": "s", "LL64": "^"}
WINDOW_LS = {512: "--", 1024: "-"}


def run_sweep() -> list[dict]:
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        PROTOCOL=",".join(PROTOCOLS), SIZES=MSG_SIZE,
        WINDOWS=",".join(str(w) for w in WINDOWS),
        NUM_SUB_EXECS=",".join(str(c) for c in CU_COUNTS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    print(f"Running streamwindow CU/msg-rate sweep ({'/'.join(PROTOCOLS)}, {MSG_SIZE}B, "
          f"windows {WINDOWS}, {len(CU_COUNTS)} CU counts) ...", flush=True)
    proc = subprocess.run([str(TB), "streamwindow"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streamwindow failed")
    return parse_csv(proc.stdout)


def parse_csv(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9 or parts[0] not in PROTOCOLS:
            continue
        rows.append(dict(
            proto=parts[0], bytes=int(parts[1]), window=int(parts[2]), se=int(parts[3]),
            inject=float(parts[5]), deliver=float(parts[6]), gbps=float(parts[7]),
            valid=parts[8],
        ))
    return rows


def fit_per_cu(pts: list[tuple[int, float]]) -> tuple[float, float]:
    """Through-origin least-squares slope over the linear (low-CU) region.
    Returns (slope Mmsg/s per CU, R^2 vs the through-origin model)."""
    lin = [(c, y) for c, y in pts if c <= LINEAR_FIT_MAX_CU]
    if len(lin) < 2:
        return float("nan"), float("nan")
    x = np.array([c for c, _ in lin], dtype=float)
    y = np.array([v for _, v in lin], dtype=float)
    slope = float(np.sum(x * y) / np.sum(x * x))          # through-origin LSQ
    ss_res = float(np.sum((y - slope * x) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return slope, r2


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    csv_path = HERE / "cu_msgrate_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "bytes", "window", "se", "inject",
                                          "deliver", "gbps", "valid"])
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
    csv_path = HERE / "cu_msgrate_sweep.csv"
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
    report(rows)
    make_plot(rows)
    return 0


def report(rows: list[dict]):
    print("\nAggregate injection rate (Mmsg/s) vs CU:")
    for proto in PROTOCOLS:
        for win in WINDOWS:
            pts = sorted((r["se"], r["inject"]) for r in rows
                         if r["proto"] == proto and r["window"] == win)
            if not pts:
                continue
            slope, r2 = fit_per_cu(pts)
            print(f"\n  {proto} WINDOW={win}: per-CU R_msg (fit <= {LINEAR_FIT_MAX_CU} CU) "
                  f"= {slope:.4f} Mmsg/s/CU  (through-origin R^2={r2:.4f})")
            print(f"    {'CU':>4} {'aggregate':>12} {'per-CU':>10}")
            for cu, agg in pts:
                print(f"    {cu:>4} {agg:>12.3f} {agg / cu:>10.4f}")


def make_plot(rows: list[dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2))

    max_cu = max(CU_COUNTS)
    fit_txt = []

    for proto in PROTOCOLS:
        for win in WINDOWS:
            pts = sorted((r["se"], r["inject"]) for r in rows
                         if r["proto"] == proto and r["window"] == win)
            if not pts:
                continue
            xs = [c for c, _ in pts]
            ys = [v for _, v in pts]
            label = f"{proto} (WINDOW={win})"
            ax1.plot(xs, ys, marker=MARKERS[proto], markersize=5, lw=1.8,
                     color=COLORS[proto], ls=WINDOW_LS.get(win, "-"), label=label)
            ax2.plot(xs, [v / c for c, v in pts], marker=MARKERS[proto], markersize=5,
                     lw=1.8, color=COLORS[proto], ls=WINDOW_LS.get(win, "-"), label=label)

            # Through-origin per-CU fit drawn on the larger window only (cleaner figure).
            if win == max(WINDOWS):
                slope, r2 = fit_per_cu(pts)
                if slope == slope:  # not NaN
                    ax1.plot([0, max_cu], [0, slope * max_cu], color=COLORS[proto],
                             ls=":", lw=1.1, alpha=0.7)
                    ax2.axhline(slope, color=COLORS[proto], ls=":", lw=1.0, alpha=0.6)
                    fit_txt.append((proto, slope, r2))

    # Fit summary as a tidy corner box (avoids overlapping annotations mid-plot).
    if fit_txt:
        lines = [f"through-origin fit (CU$\\leq${LINEAR_FIT_MAX_CU}), WINDOW={max(WINDOWS)}:"]
        for proto, slope, r2 in fit_txt:
            lines.append(f"  {proto}: {slope:.3f} Mmsg/s/CU  ($R^2$={r2:.4f})")
        ax1.text(0.03, 0.97, "\n".join(lines), transform=ax1.transAxes,
                 fontsize=8.5, va="top", ha="left",
                 bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

    # Panel 1: aggregate injection rate vs CU
    ax1.set_xlabel("producer/consumer CU count (independent rings)")
    ax1.set_ylabel("aggregate injection rate  (Mmsg/s)")
    ax1.set_title("Aggregate small-message injection rate vs CU\n"
                  "(linear region slope = per-CU R_msg; bend = shared-resource saturation)")
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.set_xlim(0, max_cu * 1.02)
    ax1.set_ylim(bottom=0)
    ax1.legend(fontsize=8.5, loc="lower right", framealpha=0.9)

    # Panel 2: per-CU rate (aggregate / CU) vs CU
    ax2.set_xlabel("producer/consumer CU count (independent rings)")
    ax2.set_ylabel("per-CU injection rate = aggregate / CU  (Mmsg/s per CU)")
    ax2.set_title("Per-CU injection rate vs CU\n"
                  "(flat shelf value = true per-CU R_msg; falls as saturation sets in)")
    ax2.grid(True, which="both", ls=":", alpha=0.4)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(CU_COUNTS)
    ax2.set_xticklabels([str(c) for c in CU_COUNTS])
    ax2.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: ""))
    ax2.set_ylim(bottom=0)
    ax2.legend(fontsize=8.5, loc="best", framealpha=0.9)

    fig.suptitle(f"Per-CU LL/LL64 message-issue rate, tiny {MSG_SIZE}B messages, unlimited "
                 f"credit -- one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, producer-clock)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = HERE / "cu_msgrate_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
