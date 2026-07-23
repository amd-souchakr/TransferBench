# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Protocol streaming roofline vs CU concurrency (producer injection, in-kernel timed).

Direct analog of experiments/stream_roof/cu_sweep.png (same axes/style): producer
injection BW vs message size, one line per CU count (SubExecutors = in-flight
concurrency). Where that chart sweeps CUs for the raw copy kernel, this one does it
for the RCCL-style staging protocol -- by default LL64 (RCCL's LL128 analog), the
flagship of this experiment -- so the two can be compared side by side to see how the
wire-format handshake changes the concurrency scaling and fabric plateau.

Metric = producer injection BW from wall_clock64 (KLL excluded), delivery-accurate
(trailing __threadfence_system). Power-of-two size sweep, log-log, human-readable
byte ticks. Set PROTO below to SIMPLE or LL to regenerate for the other protocols.

Run:
    uv run experiments/proto_roof/proto_cu_sweep.py
    uv run experiments/proto_roof/proto_cu_sweep.py --replot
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

PROTO = "LL64"                                 # protocol to sweep (SIMPLE | LL | LL64)
SIZE_EXPONENTS = list(range(10, 29))           # 2^10 (1K) .. 2^28 (256M)
CU_COUNTS = [1, 2, 4, 8, 16, 32, 64]           # one line per CU count (cf. cu_sweep.png)

BLOCKSIZE = 256
NUM_ITERATIONS = 30
NUM_WARMUPS = 10
CHUNK_ELEMS = 64

RAW_STREAM_ROOF = 57.0
THEO_ROOF = 59.0


def est_r_msg(size_bw_pairs) -> float:
    """Small-message slope R_msg (Mmsg/s) = median of BW/size over the smallest sizes.
    Identical definition to proto_roof.est_r_msg for cross-plot comparability."""
    small = sorted(size_bw_pairs)[:4]
    return float(np.median([bw * 1e3 / s for s, bw in small]))


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def size_suffix(e: int) -> str:
    n = 1 << e
    return f"{n >> 20}M" if n >= (1 << 20) else f"{n >> 10}K"


def run_sweep() -> dict[int, dict[int, float]]:
    sizes = [size_suffix(e) for e in SIZE_EXPONENTS]
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        PROTOCOL=PROTO, SIZES=",".join(sizes),
        NUM_SUB_EXECS=",".join(str(c) for c in CU_COUNTS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_ITERATIONS=str(NUM_ITERATIONS), NUM_WARMUPS=str(NUM_WARMUPS),
        CHUNK_ELEMS=str(CHUNK_ELEMS), VALIDATE="1",
    )
    print(f"Running streamproto CU sweep (proto {PROTO}, {len(SIZE_EXPONENTS)} sizes x "
          f"{len(CU_COUNTS)} CU counts) ...", flush=True)
    proc = subprocess.run([str(TB), "streamproto"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streamproto failed")

    bws, valids = [], []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or parts[0] != PROTO:
            continue
        bws.append(float(parts[4]))
        valids.append(parts[5])
    # Preset loop order: size (outer) -> CU (inner). Reconstruct results[cu][bytes].
    expected = len(SIZE_EXPONENTS) * len(CU_COUNTS)
    if len(bws) != expected:
        raise RuntimeError(f"parsed {len(bws)} rows, expected {expected}")
    if any(v != "PASS" for v in valids):
        print(f"[WARN] {sum(v != 'PASS' for v in valids)} configs FAILED validation")

    results: dict[int, dict[int, float]] = {c: {} for c in CU_COUNTS}
    i = 0
    for e in SIZE_EXPONENTS:
        for cu in CU_COUNTS:
            results[cu][1 << e] = bws[i]
            i += 1
    return results


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    results = run_sweep()
    csv_path = HERE / "proto_cu_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "cus", "bytes", "prod_bw"])
        w.writeheader()
        for cu in CU_COUNTS:
            for b in sorted(results[cu]):
                w.writerow(dict(proto=PROTO, cus=cu, bytes=b, prod_bw=round(results[cu][b], 4)))
    print(f"Wrote {csv_path}")

    print(f"\nPlateau BW (>=64MB) for {PROTO} by CU count:")
    for cu in CU_COUNTS:
        big = [results[cu][b] for b in results[cu] if b >= (64 << 20)]
        print(f"  CU={cu:>3}: {np.median(big):6.2f} GB/s")

    make_plot(results)
    return 0


def replot() -> int:
    csv_path = HERE / "proto_cu_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    results: dict[int, dict[int, float]] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            results.setdefault(int(row["cus"]), {})[int(row["bytes"])] = float(row["prod_bw"])
    make_plot(results)
    return 0


def make_plot(results: dict[int, dict[int, float]]):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    cus_sorted = sorted(results)
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(cus_sorted)))

    all_bw = []
    for cu, color in zip(cus_sorted, colors):
        xs = sorted(results[cu])
        ys = [results[cu][b] for b in xs]
        all_bw.extend(ys)
        ax.plot(xs, ys, marker="o", markersize=4, lw=1.8, color=color, label=f"{cu} CU")

    xs_all = sorted(next(iter(results.values())))

    ax.axhline(RAW_STREAM_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(xs_all[0] * 1.2, RAW_STREAM_ROOF * 1.05,
            f"raw one-way XGMI roof  ~{RAW_STREAM_ROOF:g} GB/s", color="0.3",
            fontsize=9, va="bottom")
    ax.axhline(THEO_ROOF, color="0.6", ls=":", lw=1.0)

    # Small-message reference slope B = s * R_msg (fixed per-launch overhead regime).
    # This floor is CU-dependent -- the trailing __threadfence_system drain costs more
    # with more blocks, so small-message BW DROPS at high CU (see the fan on the left).
    # Anchor the guide to the HIGHEST-CU line (matches proto_roof's fixed CU) with the
    # same robust median definition, so the two plots report a comparable R_msg rather
    # than max-over-CU (which would pick the cheap-fence low-CU line and read ~2x high).
    ref_cu = cus_sorted[-1]
    r_msg = est_r_msg(sorted(results[ref_cu].items()))
    s_cross = RAW_STREAM_ROOF * 1e3 / r_msg
    ref_xs = np.array([x for x in xs_all if x <= 1.5 * s_cross], dtype=float)
    if len(ref_xs) >= 2:
        ax.plot(ref_xs, ref_xs * r_msg / 1e3, color="0.55", ls="-.", lw=1.0,
                label=f"per-launch floor (R_msg~{r_msg:.2f} Mmsg/s, {PROTO}@{ref_cu}CU)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")

    ymin = 10 ** np.floor(np.log10(min(all_bw)))
    ymax = max(THEO_ROOF, max(all_bw)) * 1.6
    ax.set_ylim(ymin, ymax)
    yticks = [t for t in (0.1, 0.3, 1, 3, 10, 30, RAW_STREAM_ROOF) if ymin <= t <= ymax]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g} GB/s"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    ticks = [1 << e for e in SIZE_EXPONENTS if e % 2 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])

    ax.set_xlabel("message size s")
    ax.set_ylabel("per-direction streaming bandwidth  B_stream(s)")
    ax.set_title(f"{PROTO} streaming BW vs message size, CU concurrency sweep\n"
                 f"one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, producer injection, "
                 f"GPU-only timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9, ncol=2, title="SubExecutors")

    fig.tight_layout()
    out = HERE / "proto_cu_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
