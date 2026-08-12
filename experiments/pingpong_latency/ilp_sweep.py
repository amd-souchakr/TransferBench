# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
ILP (instruction-level parallelism) vs TLP (thread-level parallelism) for the LL64
ping-pong.

GEOMETRY_SWEEP.md characterized the round trip as a function of the *launch geometry*
(CTAs x blockSize), i.e. thread-level parallelism only.  Each producing thread issues
exactly ONE 16B remote store per grid-stride iteration, so bytes-in-flight on the fabric
= (resident threads / 4) x 1.  The `UNROLL` knob (added to the streampingpong preset)
makes each thread compute+issue UNROLL independent 16B stores back-to-back (and keep
UNROLL consumer lines "open" at once), so bytes-in-flight = (threads / 4) x UNROLL.

Hypothesis: raising ILP raises bytes-in-flight at a FIXED thread count, so the LL64 wire
roof (~50 GB/s one-way) is reached at FEWER CUs -- the ILP<->TLP tradeoff.  This driver
sweeps CU x UNROLL at a fixed blockSize for a set of (issue-limited) message sizes, in
isolated processes (one config per process, never concurrent), and plots achieved one-way
BW vs CU, one line per UNROLL, per size -- so the "roof reached at fewer CUs" shows up as
the UNROLL curves saturating further to the left.

Run:
    uv run experiments/pingpong_latency/ilp_sweep.py
    uv run experiments/pingpong_latency/ilp_sweep.py --replot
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

# Issue-limited sizes: big enough that a single message has many LL64 lines, so a modest
# CU count is below the roof and per-thread ILP can help.  (Small messages are line-count
# limited -- one thread per line already -- so UNROLL never fires there.)
SIZES = ["16K", "64K", "256K", "1M", "4M"]
CU_COUNTS = [1, 2, 4, 8, 16, 32, 64]
UNROLLS = [1, 2, 4, 8]
BLOCKSIZE = 512                                 # the geometry-sweep best-everywhere block

NUM_MESSAGES = 200
NUM_WARMUPS = 50
NUM_ITERATIONS = 3

CSV_PATH = HERE / "ilp_sweep.csv"
PNG_PATH = HERE / "ilp_sweep.png"

LL64_ROOF = 50.0
RAW_ROOF = 57.0


def size_bytes(s: str) -> int:
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}.get(s[-1], 1)
    return int(s[:-1]) * mult if mult > 1 else int(s)


def run_one(size: str, cu: int, bs: int, unroll: int):
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU), SIZES=size,
        NUM_SUB_EXECS=str(cu), BLOCKSIZES=str(bs), UNROLL=str(unroll),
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
    total = len(SIZES) * len(CU_COUNTS) * len(UNROLLS)
    print(f"ILP sweep: {len(SIZES)} sizes x {len(CU_COUNTS)} CU x "
          f"{len(UNROLLS)} UNROLL = {total} isolated runs (bs={BLOCKSIZE})\n", flush=True)
    rows: list[dict] = []
    i = 0
    t0 = time.time()
    for s in SIZES:
        for cu in CU_COUNTS:
            for u in UNROLLS:
                i += 1
                nbytes, rtt_us, gbps, valid = run_one(s, cu, BLOCKSIZE, u)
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
    report(rows)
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
    report(rows)
    make_plot(rows)
    return 0


def _by_size(rows):
    out = {}
    for r in rows:
        out.setdefault(r["bytes"], []).append(r)
    return out


def report(rows):
    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")
    by_size = _by_size(rows)
    print("\n  For each size: best (min-RTT) geometry per UNROLL, and the smallest CU")
    print("  that reaches >=95% of that size's overall best BW.\n")
    for b in sorted(by_size):
        print(f"  == {b} B ==")
        best_bw = max(r["gbps"] for r in by_size[b] if r["valid"] == "PASS")
        for u in UNROLLS:
            cand = [r for r in by_size[b] if r["unroll"] == u and r["valid"] == "PASS"]
            if not cand:
                continue
            best = min(cand, key=lambda r: r["rtt_us"])
            sat = min((r["cu"] for r in sorted(cand, key=lambda r: r["cu"])
                       if r["gbps"] >= 0.95 * best_bw), default=None)
            print(f"     U={u}: best RTT {best['rtt_us']:8.3f} us @ CU={best['cu']:<3d} "
                  f"({best['gbps']:6.2f} GB/s)   95%-roof CU={sat}")
        print()


def make_plot(rows):
    by_size = _by_size(rows)
    sizes = sorted(by_size)
    n = len(sizes)
    ncol = min(3, n)
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.0 * ncol, 4.2 * nrow), squeeze=False)
    colors = plt.cm.plasma(np.linspace(0, 0.85, len(UNROLLS)))

    for idx, b in enumerate(sizes):
        ax = axes[idx // ncol][idx % ncol]
        for u, color in zip(UNROLLS, colors):
            pts = sorted([r for r in by_size[b]
                          if r["unroll"] == u and r["valid"] == "PASS"],
                         key=lambda r: r["cu"])
            if not pts:
                continue
            xs = [r["cu"] for r in pts]
            ys = [r["gbps"] for r in pts]
            ax.plot(xs, ys, marker="o", ms=4, lw=1.7, color=color, label=f"UNROLL={u}")
        ax.axhline(LL64_ROOF, color="0.35", ls="--", lw=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(CU_COUNTS)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
        ax.set_xlabel("CTAs (NUM_SUB_EXECS)")
        ax.set_ylabel("one-way BW  n/(RTT/2)  (GB/s)")
        ax.set_ylim(0, RAW_ROOF + 3)
        ax.set_title(f"{b} B")
        ax.grid(True, which="both", ls=":", alpha=0.4)
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9)

    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    fig.suptitle(f"ILP vs TLP: LL64 ping-pong BW vs CU count, per UNROLL "
                 f"(gfx950, G{SRC_GPU}<->G{DST_GPU}, bs={BLOCKSIZE})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PNG_PATH, dpi=150)
    print(f"Wrote {PNG_PATH}")


if __name__ == "__main__":
    raise SystemExit(main())
