# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
ILP-vs-TLP "BW knee": achieved one-way LL64 ping-pong bandwidth vs message size for a few
SELECTED (CU, UNROLL) pairs, so the instruction-level-parallelism trend is legible.

This is the ILP companion to `bw_knee.png` (which drew one line per CU count at UNROLL=1).
Here each CU count is drawn TWICE -- solid = UNROLL=1 (TLP only), dashed = UNROLL=8 (each
thread keeps 8 remote stores / consumer lines in flight) -- plus a high-CU line as the
roof reference.  Reading it:

  - low CU (1,2,4): in the issue-limited mid-range the dashed (UNROLL=8) curve sits ABOVE
    the solid (UNROLL=1) one -- ILP recovers bandwidth lost to too-few-threads;
  - all curves converge on the ~50 GB/s wire roof at the plateau (ILP cannot beat the
    fabric) and on the shared latency floor at small n (line-count-limited: one thread per
    line already, so the unroll never fires);
  - the high-CU reference shows the best-geometry envelope the low-CU+ILP curves are
    trying to claw back toward.

Isolated: every (size, CU, UNROLL) point runs in its own TransferBench process.

Run:
    uv run experiments/pingpong_latency/ilp_knee.py
    uv run experiments/pingpong_latency/ilp_knee.py --replot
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

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TB = REPO_ROOT / "TransferBench"

SRC_GPU = 0
DST_GPU = 1

BLOCKSIZE = 512
SIZES = ["1K", "4K", "16K", "64K", "256K", "1M", "4M", "16M"]

# Selected (CU, UNROLL) pairs.  Each CU count appears as UNROLL 1 vs 8 so the ILP lift is a
# solid-vs-dashed gap; spanning 1..16 CU shows the diminishing return as TLP alone fills
# the fabric (the gap shrinks and the 16-CU pair sits on the roof).
COMBOS = [
    (1, 1), (1, 8),
    (2, 1), (2, 8),
    (4, 1), (4, 8),
    (8, 1), (8, 8),
    (16, 1), (16, 8),
]

NUM_MESSAGES = 200
NUM_WARMUPS = 50
NUM_ITERATIONS = 3

CSV_PATH = HERE / "ilp_knee.csv"
PNG_PATH = HERE / "ilp_knee.png"

LL64_ROOF = 50.0
RAW_ROOF = 57.0


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def run_one(size: str, cu: int, unroll: int):
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU), SIZES=size,
        NUM_SUB_EXECS=str(cu), BLOCKSIZES=str(BLOCKSIZE), UNROLL=str(unroll),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    proc = subprocess.run([str(TB), "streampingpong"], env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"streampingpong failed (size {size}, cu {cu}, u {unroll})")
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 8 and parts[0].isdigit():
            return int(parts[0]), float(parts[3]), float(parts[6]), parts[7]
    sys.stderr.write(proc.stdout + "\n")
    raise RuntimeError(f"no data row (size {size}, cu {cu}, u {unroll})")


def run_sweep() -> list[dict]:
    total = len(SIZES) * len(COMBOS)
    print(f"ILP knee sweep: {len(SIZES)} sizes x {len(COMBOS)} (CU,UNROLL) pairs = "
          f"{total} isolated runs (bs={BLOCKSIZE})\n", flush=True)
    rows: list[dict] = []
    i = 0
    t0 = time.time()
    for s in SIZES:
        for cu, u in COMBOS:
            i += 1
            nbytes, rtt_us, gbps, valid = run_one(s, cu, u)
            rows.append(dict(bytes=nbytes, cu=cu, unroll=u, rtt_us=rtt_us,
                             gbps=gbps, valid=valid))
            flag = "" if valid == "PASS" else "  [FAIL]"
            print(f"  [{i:3d}/{total}] {s:>5}  CU={cu:<3d} U={u}  "
                  f"RTT={rtt_us:9.3f} us  {gbps:7.2f} GB/s{flag}", flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s", flush=True)
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1
    rows = run_sweep()
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bytes", "cu", "unroll", "rtt_us", "gbps", "valid"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(bytes=r["bytes"], cu=r["cu"], unroll=r["unroll"],
                            rtt_us=round(r["rtt_us"], 4), gbps=round(r["gbps"], 4),
                            valid=r["valid"]))
    print(f"Wrote {CSV_PATH}")
    make_plot(rows)
    return 0


def replot() -> int:
    if not CSV_PATH.exists():
        sys.stderr.write(f"{CSV_PATH} not found; run without --replot first\n")
        return 1
    rows = []
    with CSV_PATH.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(bytes=int(row["bytes"]), cu=int(row["cu"]),
                             unroll=int(row["unroll"]), rtt_us=float(row["rtt_us"]),
                             gbps=float(row["gbps"]), valid=row["valid"]))
    make_plot(rows)
    return 0


def make_plot(rows):
    # index rows by (cu, unroll) -> {bytes: gbps}
    idx: dict[tuple[int, int], dict[int, float]] = {}
    for r in rows:
        if r["valid"] == "PASS":
            idx.setdefault((r["cu"], r["unroll"]), {})[r["bytes"]] = r["gbps"]

    cu_list = sorted({cu for cu, _ in COMBOS})
    cu_color = {cu: c for cu, c in
                zip(cu_list, plt.cm.viridis(np.linspace(0.0, 0.85, len(cu_list))))}
    style = {1: dict(ls="-", marker="o"), 8: dict(ls="--", marker="s")}

    fig, ax = plt.subplots(figsize=(10.0, 6.4))
    for cu, u in COMBOS:
        series = idx.get((cu, u))
        if not series:
            continue
        xs = sorted(series)
        ys = [series[b] for b in xs]
        st = style.get(u, dict(ls=":", marker="^"))
        label = f"{cu} CU, UNROLL={u}"
        ax.plot(xs, ys, color=cu_color[cu], ms=5, lw=1.9,
                markerfacecolor="white" if u != 1 else cu_color[cu],
                label=label, **st)

    ax.axhline(LL64_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(max(idx[(16, 1)]), LL64_ROOF - 1.4,
            f"LL64 stream roof  ~{LL64_ROOF:g} GB/s (57 x 7/8)",
            color="0.3", fontsize=9, va="top", ha="right")
    ax.axhline(RAW_ROOF, color="0.6", ls=":", lw=1.0)
    ax.text(max(idx[(16, 1)]), RAW_ROOF + 0.4, f"raw XGMI roof ~{RAW_ROOF:g}",
            color="0.5", fontsize=9, va="bottom", ha="right")

    ax.set_xscale("log", base=2)
    ax.set_ylim(0, RAW_ROOF + 5)
    # Payload bytes are numLines*7*8 (not exact powers of two); label ticks with the
    # nominal requested sizes, which map 1:1 to the sorted actual byte counts.
    xs_all = sorted({b for s in idx.values() for b in s})
    ax.set_xticks(xs_all)
    ax.set_xticklabels(SIZES[:len(xs_all)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_xlabel("message size n")
    ax.set_ylabel("achieved one-way bandwidth  n / (RTT/2)  (GB/s)")
    ax.set_title("ILP vs TLP knee: LL64 ping-pong BW vs size\n"
                 f"solid = UNROLL 1 (TLP only), dashed = UNROLL 8 (ILP); "
                 f"G{SRC_GPU}<->G{DST_GPU} (gfx950, bs={BLOCKSIZE})")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9, ncol=2)

    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)
    print(f"Wrote {PNG_PATH}")


if __name__ == "__main__":
    raise SystemExit(main())
