# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Streaming bandwidth roof B_stream(s) vs message size, swept over CU count.

Same methodology as stream_roof.py (one-way G0->G1 over XGMI, optimized
GpuCopyKernel, GPU-only in-kernel wall_clock64 timing, N=1 single pass so each
address is touched exactly once = NO buffer/slot reuse -> no cache inflation).

The only thing that varies BETWEEN lines here is the number of CUs (SubExecutors
= in-flight concurrency): 1, 2, 4, 8, 16, 32, 64. This shows whether/where
concurrency changes the achievable bandwidth and the fabric plateau.

Run:
    uv run experiments/stream_roof/cu_sweep.py
"""

from __future__ import annotations

import csv
import os
import re
import statistics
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

SIZES = [1 << k for k in range(6, 29)]     # 64 B .. 256 MB (23 points)
CU_COUNTS = [1, 2, 4, 8, 16, 32, 64]       # one line per CU count
PASSES = 11                                 # median reported (odd)
NUM_WARMUPS = 3

THEO_ROOF = 59.0                            # XGMI theoretical roof (GB/s)

# ----------------------------------------------------------------------------
# Driver helpers
# ----------------------------------------------------------------------------
TRANSFER_RE = re.compile(
    r"Transfer\s+0\s+([0-9.]+)\s*GB/s\s+([0-9.]+)\s*ms\s+(\d+)\s*bytes"
)
ERROR_RE = re.compile(r"ERROR|MISMATCH|FAIL", re.IGNORECASE)


def build_config(cus: int) -> str:
    """One process = PASSES concatenated size sweeps (single sustained session)."""
    lines = []
    for _ in range(PASSES):
        for s in SIZES:
            lines.append(f"-1 (G{SRC_GPU}->G{SRC_GPU}->G{DST_GPU} {cus} {s})")
    return "\n".join(lines) + "\n"


def run_cu(cus: int):
    """Run one TransferBench process for a CU count; return ({bytes: median BW}, verify)."""
    cfg_path = HERE / f"_cusweep_{cus}.cfg"
    cfg_path.write_text(build_config(cus))

    env = dict(os.environ)
    env.update(
        HIDE_ENV="1",
        SHOW_BORDERS="0",
        OUTPUT_TO_CSV="0",
        USE_HIP_EVENTS="1",          # Transfer row -> in-kernel wall_clock64 (launch excluded)
        NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS="1",
        NUM_SUBITERATIONS="1",       # single pass: no slot reuse, no cache inflation
        GFX_KERNEL="1",              # optimized GpuCopyKernel
        GPU_MAX_HW_QUEUES="8",
    )

    print(f"  running CU={cus:>2} ({len(SIZES)} sizes x {PASSES} passes) ...", flush=True)
    proc = subprocess.run([str(TB), str(cfg_path)], env=env,
                          capture_output=True, text=True)
    cfg_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"TransferBench failed for CU={cus}")

    verify = "FAIL" if ERROR_RE.search(proc.stdout) else "PASS"
    bw = [float(m.group(1)) for m in TRANSFER_RE.finditer(proc.stdout)]
    expected = len(SIZES) * PASSES
    if len(bw) != expected:
        raise RuntimeError(f"CU={cus}: parsed {len(bw)} rows, expected {expected}")

    by_size = {s: [] for s in SIZES}
    idx = 0
    for _ in range(PASSES):
        for s in SIZES:
            by_size[s].append(bw[idx])
            idx += 1
    return {s: statistics.median(v) for s, v in by_size.items()}, verify


def metrics_for(size_bytes: int, bw_gbps: float, chunks: int) -> dict:
    per_chunk_ms = (size_bytes / 1.0e6) / bw_gbps           # BW=(bytes/1e6)/time_ms
    elapsed_us = per_chunk_ms * chunks * 1000.0
    msg_mps = (chunks / (elapsed_us * 1e-6)) / 1e6
    return dict(elapsed_us=elapsed_us, msg_Mps=msg_mps, BW_GBps=bw_gbps)


def humanize_bytes(n: int) -> str:
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def replot_from_csv() -> int:
    csv_path = HERE / "cu_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    results: dict[int, dict[int, float]] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            results.setdefault(int(row["cus"]), {})[int(row["bytes"])] = float(row["BW_GBps"])
    r_msg = max(1.0 / ((SIZES[0] / 1e6) / results[cus][SIZES[0]]) / 1e3
                for cus in CU_COUNTS)
    make_plot(results, r_msg)
    return 0


def main() -> int:
    if "--replot" in sys.argv:
        return replot_from_csv()

    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    print(f"TransferBench: {TB}")
    print(f"CU sweep {CU_COUNTS}, sizes {humanize_bytes(SIZES[0])}..{humanize_bytes(SIZES[-1])}, "
          f"{PASSES} passes, one-way G{SRC_GPU}->G{DST_GPU}, N=1 (no reuse)\n")

    results: dict[int, dict[int, float]] = {}    # cus -> {bytes: median BW}
    verdicts: dict[int, str] = {}
    csv_rows: list[dict] = []

    for cus in CU_COUNTS:
        med, verify = run_cu(cus)
        results[cus] = med
        verdicts[cus] = verify
        for s in SIZES:
            m = metrics_for(s, med[s], 1)
            csv_rows.append(dict(
                cus=cus, bytes=s, chunks=1,
                elapsed_us=round(m["elapsed_us"], 4),
                msg_Mps=round(m["msg_Mps"], 6),
                BW_GBps=round(m["BW_GBps"], 4),
                verify=verify,
            ))

    csv_path = HERE / "cu_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cus", "bytes", "chunks", "elapsed_us",
                                          "msg_Mps", "BW_GBps", "verify"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nWrote {csv_path}")

    # Per-CU plateau (median over >=64MB) for the summary
    print("\nPlateau BW (GB/s) by CU count:")
    for cus in CU_COUNTS:
        big = [results[cus][s] for s in SIZES if s >= (64 << 20)]
        print(f"  CU={cus:>2}: {statistics.median(big):6.2f}   verify={verdicts[cus]}")

    # message-rate roof from the smallest size (max over CU lines)
    r_msg = max(1.0 / ((SIZES[0] / 1e6) / results[cus][SIZES[0]]) / 1e3
                for cus in CU_COUNTS)  # Mmsg/s

    make_plot(results, r_msg)
    return 0


def make_plot(results, r_msg):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(CU_COUNTS)))

    all_bw = []
    for cus, color in zip(CU_COUNTS, colors):
        med = results[cus]
        xs = sorted(med)
        ys = [med[s] for s in xs]
        all_bw.extend(ys)
        ax.plot(xs, ys, marker="o", markersize=4, lw=1.8, color=color,
                label=f"{cus} CU")

    # XGMI theoretical roof
    ax.axhline(THEO_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(SIZES[0] * 1.2, THEO_ROOF * 1.04,
            f"XGMI theoretical roof  ~{THEO_ROOF:g} GB/s",
            color="0.3", fontsize=9, va="bottom")

    # message-rate limit reference slope: B = s * R_msg (linear rise on log-log)
    s_cross = THEO_ROOF * 1e3 / r_msg
    small_xs = np.array([s for s in SIZES if s <= 1.3 * s_cross], dtype=float)
    if len(small_xs) >= 2:
        ref = small_xs * r_msg / 1e3
        ax.plot(small_xs, ref, color="0.55", ls="-.", lw=1.0,
                label=f"message-rate limit (R_msg~{r_msg:.2f} Mmsg/s)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")

    # y-axis: log scale, human-readable BW numbers.
    # (A true ymin=0 is impossible on a log axis, so anchor just below the data.)
    ymin = 10 ** np.floor(np.log10(min(all_bw)))
    ymax = max(THEO_ROOF, max(all_bw)) * 1.6
    ax.set_ylim(ymin, ymax)
    yticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, THEO_ROOF]
    yticks = [t for t in yticks if ymin <= t <= ymax]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g} GB/s"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    ticks = [1 << k for k in range(6, 29, 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([humanize_bytes(t) for t in ticks])

    ax.set_xlabel("message size s")
    ax.set_ylabel("per-direction streaming bandwidth  B_stream(s)")
    ax.set_title(f"Streaming BW vs message size, CU concurrency sweep\n"
                 f"one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, gfx_copy, "
                 f"N=1 no reuse, GPU-only timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9, ncol=2, title="SubExecutors")

    fig.tight_layout()
    out = HERE / "cu_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
