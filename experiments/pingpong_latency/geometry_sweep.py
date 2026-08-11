# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Best LL64 ping-pong geometry (CTAs x blockSize) per message size.

rtt_sweep.py runs the `streampingpong` preset at a single FIXED geometry
(NUM_SUB_EXECS=64, BLOCKSIZE=256).  But the optimal launch geometry is
size-dependent:

  - small messages (latency-bound) have only a handful of LL64 lines, so most
    threads sit idle and the grid-barrier / idle-block overhead (which GROWS
    with CTA count) dominates -> FEW CTAs minimize the fixed cost `alpha`;
  - large messages (bandwidth-bound) need many concurrent in-flight 64B lines to
    fill the fabric's bandwidth-delay product -> MANY CTAs to reach B_LL128.

This driver sweeps NUM_SUB_EXECS x BLOCKSIZE for each message size and finds the
geometry that minimizes the round-trip time, quantifying:

  1. how much the size-adaptive best beats the fixed 64/256 baseline, and
  2. the "optimal CU count vs message size" elbow (rises with n, then plateaus
     once the fabric BDP is saturated).

Isolation: every (size, CU, blockSize) point is run in its OWN TransferBench
process, one at a time (never concurrently), so no residual device state, clock
ramp, or co-resident kernel from one config can contaminate another.

Run:
    uv run experiments/pingpong_latency/geometry_sweep.py
    uv run experiments/pingpong_latency/geometry_sweep.py --replot
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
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

# Message sizes (powers of two): 2^6 (64B, ~1 LL64 line) .. 2^26 (64MB).
SIZE_EXPONENTS = list(range(6, 27, 2))          # 64B, 256B, 1K, ... 64MB (11 sizes)
CU_COUNTS = [1, 2, 4, 8, 16, 32, 64]            # threadblocks (CTAs) per kernel
BLOCKSIZES = [128, 256, 512]                    # threads per block (multiples of 64)

# Timing per point.  Kept modest because we run each point as its own process and
# there are len(sizes)*len(cus)*len(blocks) of them; the best (min) RTT is robust.
NUM_MESSAGES = 100                              # timed round trips per launch
NUM_WARMUPS = 30                                # warmup round trips (excluded)
NUM_ITERATIONS = 2                              # timed relaunches per config

# The fixed geometry rtt_sweep.py uses -- the baseline the adaptive best is compared to.
BASELINE_CU = 64
BASELINE_BS = 256

CSV_PATH = HERE / "geometry_sweep.csv"
PNG_PATH = HERE / "geometry_sweep.png"
KNEE_PATH = HERE / "bw_knee.png"

# Reference roofs for context (measured on this gfx950 box; see experiments/proto_roof).
LL64_ROOF = 50.0            # LL64 one-way streaming roof (GB/s), 57 * 7/8
RAW_ROOF = 57.0             # raw one-way XGMI injection roof (GB/s)


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def size_arg(e: int) -> str:
    n = 1 << e
    if n >= (1 << 20):
        return f"{n >> 20}M"
    if n >= (1 << 10):
        return f"{n >> 10}K"
    return f"{n}"


def run_one(size_e: int, cu: int, bs: int) -> tuple[int, float, float, str]:
    """Run a SINGLE (size, CU, blockSize) config in its own process.
    Returns (bytes, rtt_us, gbps, valid)."""
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        SIZES=size_arg(size_e),
        NUM_SUB_EXECS=str(cu), BLOCKSIZES=str(bs),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    proc = subprocess.run([str(TB), "streampingpong"], env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"streampingpong failed (size 2^{size_e}, cu {cu}, bs {bs})")

    # Single data row: Bytes, #SE, BlkSz, RTT_best, RTT_mean, T=RTT/2, GB/s, Valid.
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 8 and parts[0].isdigit():
            return int(parts[0]), float(parts[3]), float(parts[6]), parts[7]
    sys.stderr.write(proc.stdout + "\n")
    raise RuntimeError(f"no data row parsed (size 2^{size_e}, cu {cu}, bs {bs})")


def run_sweep() -> list[dict]:
    total = len(SIZE_EXPONENTS) * len(CU_COUNTS) * len(BLOCKSIZES)
    print(f"Sequential geometry sweep: {len(SIZE_EXPONENTS)} sizes x "
          f"{len(CU_COUNTS)} CU x {len(BLOCKSIZES)} blockSizes = {total} isolated "
          f"runs\n", flush=True)

    rows: list[dict] = []
    i = 0
    t_start = time.time()
    for e in SIZE_EXPONENTS:
        for cu in CU_COUNTS:
            for bs in BLOCKSIZES:
                i += 1
                nbytes, rtt_us, gbps, valid = run_one(e, cu, bs)
                rows.append(dict(bytes=nbytes, cu=cu, bs=bs, rtt_us=rtt_us,
                                 gbps=gbps, valid=valid))
                flag = "" if valid == "PASS" else "  [FAIL]"
                print(f"  [{i:3d}/{total}] {human_bytes(nbytes):>7}  "
                      f"CU={cu:<3d} bs={bs:<4d}  RTT={rtt_us:9.3f} us  "
                      f"{gbps:7.2f} GB/s{flag}", flush=True)
    print(f"\nDone in {time.time() - t_start:.1f}s", flush=True)
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bytes", "cu", "bs", "rtt_us", "gbps", "valid"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(bytes=r["bytes"], cu=r["cu"], bs=r["bs"],
                            rtt_us=round(r["rtt_us"], 4), gbps=round(r["gbps"], 4),
                            valid=r["valid"]))
    print(f"Wrote {CSV_PATH}")

    report(rows)
    make_plot(rows)
    make_knee_plot(rows)
    return 0


def replot() -> int:
    if not CSV_PATH.exists():
        sys.stderr.write(f"{CSV_PATH} not found; run without --replot first\n")
        return 1
    rows = []
    with CSV_PATH.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(bytes=int(row["bytes"]), cu=int(row["cu"]),
                             bs=int(row["bs"]), rtt_us=float(row["rtt_us"]),
                             gbps=float(row["gbps"]), valid=row["valid"]))
    report(rows)
    make_plot(rows)
    make_knee_plot(rows)
    return 0


# ----------------------------------------------------------------------------
# Reporting / plotting helpers
# ----------------------------------------------------------------------------
def _by_size(rows: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for r in rows:
        out.setdefault(r["bytes"], []).append(r)
    return out


def report(rows: list[dict]):
    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")

    by_size = _by_size(rows)
    print("\n  size     best_geom     best_RTT(us)   baseline(64/256)   speedup")
    for b in sorted(by_size):
        cand = [r for r in by_size[b] if r["valid"] == "PASS"] or by_size[b]
        best = min(cand, key=lambda r: r["rtt_us"])
        base = next((r for r in by_size[b]
                     if r["cu"] == BASELINE_CU and r["bs"] == BASELINE_BS), None)
        base_us = base["rtt_us"] if base else float("nan")
        speed = (base_us / best["rtt_us"]) if best["rtt_us"] > 0 else float("nan")
        geom = f"CU={best['cu']},bs={best['bs']}"
        print(f"  {human_bytes(b):>6}   {geom:>12}   {best['rtt_us']:10.3f}   "
              f"{base_us:14.3f}   {speed:6.2f}x")


def make_plot(rows: list[dict]):
    by_size = _by_size(rows)
    sizes = sorted(by_size)

    # results[cu][bytes] = min RTT over blockSize at that CU (best-blockSize envelope)
    results: dict[int, dict[int, float]] = {c: {} for c in CU_COUNTS}
    for b in sizes:
        for cu in CU_COUNTS:
            cand = [r["rtt_us"] for r in by_size[b]
                    if r["cu"] == cu and r["valid"] == "PASS"]
            if cand:
                results[cu][b] = min(cand)

    # Best-over-all-geometry envelope + the argmin CU per size.
    best_rtt, best_cu = [], []
    for b in sizes:
        cand = [r for r in by_size[b] if r["valid"] == "PASS"] or by_size[b]
        bestr = min(cand, key=lambda r: r["rtt_us"])
        best_rtt.append(bestr["rtt_us"])
        best_cu.append(bestr["cu"])

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # ---- Left: RTT vs size, one line per CU count (best blockSize) --------------
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(CU_COUNTS)))
    for cu, color in zip(CU_COUNTS, colors):
        xs = sorted(results[cu])
        ys = [results[cu][b] for b in xs]
        axL.plot(xs, ys, marker="o", ms=3.5, lw=1.5, color=color, label=f"{cu} CU")
    axL.plot(sizes, best_rtt, marker="*", ms=9, lw=2.2, color="#d62728",
             label="best geometry (adaptive)", zorder=5)

    axL.set_xscale("log", base=2)
    axL.set_yscale("log")
    axL.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    axL.set_xlabel("message size n")
    axL.set_ylabel("round-trip time  RTT(n)  (us)")
    axL.set_title("Ping-pong RTT vs size, per CU count (best blockSize)")
    _byte_ticks(axL)
    axL.grid(True, which="both", ls=":", alpha=0.4)
    axL.legend(fontsize=8, loc="upper left", framealpha=0.9, ncol=2,
               title="CTAs (SubExecutors)")

    # ---- Right: optimal CU count vs size (the elbow) ----------------------------
    axR.plot(sizes, best_cu, marker="o", ms=6, lw=2.0, color="#1f77b4",
             drawstyle="steps-mid", label="argmin-RTT CU count")
    axR.axhline(BASELINE_CU, color="0.5", ls="--", lw=1.1)
    axR.text(sizes[0] * 1.2, BASELINE_CU * 0.9, f"fixed baseline = {BASELINE_CU} CU",
             color="0.35", fontsize=9, va="top")
    axR.set_xscale("log", base=2)
    axR.set_yscale("log", base=2)
    axR.set_yticks(CU_COUNTS)
    axR.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{int(y)}"))
    axR.set_ylim(0.8, CU_COUNTS[-1] * 1.3)
    axR.set_xlabel("message size n")
    axR.set_ylabel("optimal CTA count (min RTT)")
    axR.set_title("Optimal geometry rises with size, then saturates")
    _byte_ticks(axR)
    axR.grid(True, which="both", ls=":", alpha=0.4)
    axR.legend(fontsize=9, loc="upper left", framealpha=0.9)

    fig.suptitle(f"LL64 ping-pong geometry sweep (gfx950, G{SRC_GPU}<->G{DST_GPU}, "
                 f"CU x blockSize per size, one message in flight)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG_PATH, dpi=150)
    print(f"Wrote {PNG_PATH}")


def make_knee_plot(rows: list[dict]):
    """Achieved one-way BW = n / (RTT/2) vs message size, one line per CU count.

    Each CU line uses that CU count's BEST blockSize per size (its achievable
    envelope), so the curves show the classic 'knee': a per-message latency floor
    on the left rising to a CU-dependent bandwidth plateau on the right.  Higher CU
    counts push the knee left (fabric fills sooner) and lift the plateau toward the
    LL64 wire roof.
    """
    by_size = _by_size(rows)
    sizes = sorted(by_size)

    # bw[cu][bytes] = max achieved GB/s over blockSize at that CU (best envelope)
    bw: dict[int, dict[int, float]] = {c: {} for c in CU_COUNTS}
    for b in sizes:
        for cu in CU_COUNTS:
            cand = [r["gbps"] for r in by_size[b]
                    if r["cu"] == cu and r["valid"] == "PASS"]
            if cand:
                bw[cu][b] = max(cand)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(CU_COUNTS)))
    for cu, color in zip(CU_COUNTS, colors):
        xs = sorted(bw[cu])
        ys = [bw[cu][b] for b in xs]
        ax.plot(xs, ys, marker="o", ms=4, lw=1.8, color=color, label=f"{cu} CU")

    ax.axhline(LL64_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(sizes[-1], LL64_ROOF - 1.2,
            f"LL64 stream roof  ~{LL64_ROOF:g} GB/s (57 x 7/8)", color="0.3",
            fontsize=9, va="top", ha="right")
    ax.axhline(RAW_ROOF, color="0.6", ls=":", lw=1.0)
    ax.text(sizes[-1], RAW_ROOF + 0.4, f"raw XGMI roof ~{RAW_ROOF:g}", color="0.5",
            fontsize=9, va="bottom", ha="right")

    ax.set_xscale("log", base=2)
    ax.set_ylim(0, RAW_ROOF + 5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_xlabel("message size n")
    ax.set_ylabel("achieved one-way bandwidth  n / (RTT/2)  (GB/s)")
    ax.set_title(f"LL64 ping-pong BW knee vs message size, CU sweep\n"
                 f"one message in flight, G{SRC_GPU}<->G{DST_GPU} over XGMI (gfx950, "
                 f"best blockSize per CU)")
    _byte_ticks(ax)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9, ncol=2,
              title="CTAs (SubExecutors)")

    fig.tight_layout()
    fig.savefig(KNEE_PATH, dpi=150)
    print(f"Wrote {KNEE_PATH}")


def _byte_ticks(ax):
    ticks = [1 << e for e in SIZE_EXPONENTS if e % 4 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])


if __name__ == "__main__":
    raise SystemExit(main())
