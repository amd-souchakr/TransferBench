# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Streaming bandwidth roof B_stream(s) for a one-way GPU0 -> GPU1 copy.

Goal
----
Measure how sustained per-direction bandwidth rises with message size s and
plateaus at the XGMI fabric injection roof, using TransferBench as-is (no new
features / no new kernels).

How this maps onto TransferBench
--------------------------------
- Message size s          = per-transfer num_bytes (advanced-mode line
                            `-1 (G0->G0->G1 <CUs> <s>)`, one-direction remote
                            write over XGMI = "direct write").
- GPU-only timing         = keep USE_HIP_EVENTS=1 and read the *Transfer* row.
                            That number is the in-kernel wall_clock64 span
                            (startCycle stamped at kernel entry, stopCycle after
                            the copy), so kernel-launch and all CPU overhead are
                            EXCLUDED from the timed region. See
                            src/header/TransferBench.hpp lines ~4920 / ~5068 /
                            ~5506-5508 and docs/conceptual/transferbench-timing.rst.
- Reported Transfer BW    = numBytes / in-kernel-time = exactly B_stream(s).

Why N=1 (single pass) and not NUM_SUBITERATIONS=N-large
-------------------------------------------------------
The plan first proposed NUM_SUBITERATIONS=N to stream N chunks back-to-back.
But TransferBench sub-iterations reuse the SAME buffer, which (a) violates the
goal's "no slot reuse on the hot path" and (b) makes small/mid messages
cache-resident, inflating BW 3-4x (measured: 4MB reads 197-339 GB/s from cache
vs the true ~57 GB/s XGMI roof). Because we time in-kernel (launch already
excluded), large N is NOT needed for a clean number. A single pass (N=1) touches
each address exactly once -> honors "no slot reuse" -> every byte crosses the
fabric -> clean monotonic rise -> knee -> fabric plateau.

We still print a capped "reuse" line (NUM_SUBITERATIONS>1) so the cache-streaming
roof is visible next to the fabric roof for contrast.

Deliverables (written next to this script)
------------------------------------------
- results.csv : kernel, bytes, chunks, elapsed_us, msg_Mps, BW_GBps, verify
- stream_roof.png : log-log B_stream(s) vs s, one line per kernel/protocol.

Run
---
    uv run experiments/stream_roof/stream_roof.py
"""

from __future__ import annotations

import csv
import os
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------
# Configuration (edit here)
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TB = REPO_ROOT / "TransferBench"

SRC_GPU = 0
DST_GPU = 1

# Message sizes: powers of two, 64 B ... 256 MB (all multiples of 4).
# The upper end must exceed the on-chip cache footprint so the true fabric
# plateau is reached (the drop to ~57 GB/s happens above ~4-8 MB on gfx950).
SIZES = [1 << k for k in range(6, 29)]  # 64 B .. 256 MB (23 points)

CUS = 8            # fixed in-flight concurrency (SubExecutors) for the sweep
SANITY_CUS = 32    # one extra sweep to confirm the plateau/knee are stable
PASSES = 11        # measured passes per size; median is reported (odd -> clean median)
NUM_WARMUPS = 3    # untimed warmups per test line (also keeps XGMI clocked up)

# Cap the illustrative cache-reuse line so runtime stays small; the cache effect
# only lives below the cache footprint anyway.
REUSE_SUBITERS = 64
REUSE_MAX_BYTES = 16 << 20  # 16 MB


@dataclass
class Series:
    name: str            # legend label
    gfx_kernel: int      # GFX_KERNEL: 0=GpuReduceKernel, 1=GpuCopyKernel
    subiters: int        # NUM_SUBITERATIONS (1 = single pass, no slot reuse)
    cus: int             # SubExecutors
    exe: str = "G"       # executor char at the middle of the triplet (G=GFX)
    exe_dev: int = SRC_GPU
    sizes: list[int] = field(default_factory=lambda: list(SIZES))
    style: dict = field(default_factory=dict)


SERIES = [
    Series("gfx_copy (N=1, no reuse)", gfx_kernel=1, subiters=1, cus=CUS,
           style=dict(color="tab:blue", marker="o", lw=2.0, zorder=5)),
    Series("gfx_reduce (N=1, no reuse)", gfx_kernel=0, subiters=1, cus=CUS,
           style=dict(color="tab:green", marker="s", lw=2.0, zorder=4)),
    Series(f"gfx_copy CU={SANITY_CUS} (sanity)", gfx_kernel=1, subiters=1, cus=SANITY_CUS,
           style=dict(color="tab:blue", marker="^", lw=1.3, ls="--", alpha=0.8, zorder=3)),
    Series(f"gfx_copy reuse (N={REUSE_SUBITERS}, cache)", gfx_kernel=1, subiters=REUSE_SUBITERS,
           cus=CUS, sizes=[s for s in SIZES if s <= REUSE_MAX_BYTES],
           style=dict(color="tab:red", marker="x", lw=1.3, ls=":", alpha=0.8, zorder=2)),
]

# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
# Matches e.g. "     Transfer 0       38.733 GB/s     0.007 ms   262144 bytes ..."
TRANSFER_RE = re.compile(
    r"Transfer\s+0\s+([0-9.]+)\s*GB/s\s+([0-9.]+)\s*ms\s+(\d+)\s*bytes"
)
ERROR_RE = re.compile(r"ERROR|MISMATCH|FAIL", re.IGNORECASE)


def build_config(series: Series) -> str:
    """One process = PASSES concatenated size sweeps (single sustained session)."""
    lines = []
    for _ in range(PASSES):
        for s in series.sizes:
            lines.append(
                f"-1 (G{SRC_GPU}->{series.exe}{series.exe_dev}->G{DST_GPU} {series.cus} {s})"
            )
    return "\n".join(lines) + "\n"


def run_series(series: Series) -> dict[int, list[float]]:
    """Run one TransferBench process, return {bytes: [BW_GBps per pass]}."""
    cfg_path = HERE / f"_cfg_{series.gfx_kernel}_{series.subiters}_{series.cus}.cfg"
    cfg_path.write_text(build_config(series))

    env = dict(os.environ)
    env.update(
        HIDE_ENV="1",
        SHOW_BORDERS="0",
        OUTPUT_TO_CSV="0",
        USE_HIP_EVENTS="1",      # -> Transfer row uses in-kernel wall_clock64 (launch excluded)
        NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS="1",
        NUM_SUBITERATIONS=str(series.subiters),
        GFX_KERNEL=str(series.gfx_kernel),
        GPU_MAX_HW_QUEUES="8",
    )

    print(f"  running {series.name!r} ({len(series.sizes)} sizes x {PASSES} passes) ...",
          flush=True)
    proc = subprocess.run(
        [str(TB), str(cfg_path)],
        env=env, capture_output=True, text=True,
    )
    cfg_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"TransferBench failed for series {series.name!r}")

    series.verify = "FAIL" if ERROR_RE.search(proc.stdout) else "PASS"

    # Rows appear in generation order: pass-major, then size within pass.
    bw = [float(m.group(1)) for m in TRANSFER_RE.finditer(proc.stdout)]
    expected = len(series.sizes) * PASSES
    if len(bw) != expected:
        raise RuntimeError(
            f"parsed {len(bw)} Transfer rows, expected {expected} for {series.name!r}"
        )

    by_size: dict[int, list[float]] = {s: [] for s in series.sizes}
    idx = 0
    for _ in range(PASSES):
        for s in series.sizes:
            by_size[s].append(bw[idx])
            idx += 1
    return by_size


def metrics_for(size_bytes: int, bw_gbps: float, chunks: int) -> dict:
    """Derive timing from BW+bytes (printed time rounds to 0.000 ms at small s)."""
    # Per-chunk in-kernel time (ms): BW = (bytes/1e6)/time_ms  ->  time_ms = bytes/1e6/BW
    per_chunk_ms = (size_bytes / 1.0e6) / bw_gbps
    elapsed_us = per_chunk_ms * chunks * 1000.0          # total for the chunk stream
    # R_msg = chunks / elapsed(s); in Mmsg/s:
    msg_mps = (chunks / (elapsed_us * 1e-6)) / 1e6
    return dict(elapsed_us=elapsed_us, msg_Mps=msg_mps, BW_GBps=bw_gbps)


def humanize(n: int) -> str:
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            v = n / div
            return f"{v:g}{unit}"
    return f"{n}B"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> int:
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    print(f"TransferBench: {TB}")
    print(f"Sweep: {humanize(SIZES[0])} .. {humanize(SIZES[-1])}, "
          f"{PASSES} passes, CU={CUS} (sanity {SANITY_CUS}), one-way G{SRC_GPU}->G{DST_GPU}\n")

    results: dict[str, dict[int, float]] = {}   # name -> {bytes: median BW}
    csv_rows: list[dict] = []

    for series in SERIES:
        by_size = run_series(series)
        med = {s: statistics.median(v) for s, v in by_size.items()}
        results[series.name] = med
        for s in series.sizes:
            m = metrics_for(s, med[s], series.subiters)
            csv_rows.append(dict(
                kernel=series.name,
                bytes=s,
                chunks=series.subiters,
                elapsed_us=round(m["elapsed_us"], 4),
                msg_Mps=round(m["msg_Mps"], 6),
                BW_GBps=round(m["BW_GBps"], 4),
                verify=getattr(series, "verify", "PASS"),
            ))

    # --- write CSV ---------------------------------------------------------
    csv_path = HERE / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["kernel", "bytes", "chunks", "elapsed_us",
                           "msg_Mps", "BW_GBps", "verify"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nWrote {csv_path}")

    # --- roof / knee / R_msg on the primary line ---------------------------
    primary = SERIES[0].name
    pmed = results[primary]
    psizes = sorted(pmed)
    plateau_sizes = [s for s in psizes if s >= (64 << 20)] or psizes[-3:]
    plateau = statistics.median(pmed[s] for s in plateau_sizes)
    knee = next((s for s in psizes if pmed[s] >= 0.95 * plateau), psizes[-1])
    small = psizes[0]
    r_msg_small = (SERIES[0].subiters / ((SERIES[0].subiters *
                   ((small / 1e6) / pmed[small])) * 1e-3)) / 1e6  # Mmsg/s at smallest s

    print("\nSummary (primary line: %s)" % primary)
    print(f"  fabric plateau   ~ {plateau:8.2f} GB/s (median over "
          f"{humanize(plateau_sizes[0])}+)")
    print(f"  knee (>=95%%)     @ {humanize(knee)} ({pmed[knee]:.2f} GB/s)")
    print(f"  R_msg roof       ~ {r_msg_small:8.3f} Mmsg/s at {humanize(small)}")
    verdicts = {s.name: getattr(s, "verify", "PASS") for s in SERIES}
    print(f"  validation       : {verdicts}")

    # --- plot --------------------------------------------------------------
    make_plot(results, plateau, knee, r_msg_small)
    return 0


def make_plot(results, plateau, knee, r_msg_small):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    for series in SERIES:
        med = results[series.name]
        xs = sorted(med)
        ys = [med[s] for s in xs]
        ax.plot(xs, ys, label=series.name, markersize=5, **series.style)

    # Fabric plateau
    ax.axhline(plateau, color="0.4", ls="--", lw=1.0)
    ax.text(SIZES[0] * 1.2, plateau * 1.03,
            f"XGMI fabric roof  ~{plateau:.0f} GB/s", color="0.3",
            fontsize=9, va="bottom")

    # Knee marker
    ax.axvline(knee, color="0.6", ls=":", lw=1.0)
    ax.text(knee * 1.1, plateau * 0.18, f"knee\n{humanize(knee)}",
            color="0.4", fontsize=8, ha="left")

    # Message-rate-limited reference slope: B = s * R_msg (linear rise on log-log).
    # Only meaningful in the small-s regime, so stop once it reaches the plateau.
    s_cross = plateau * 1e3 / r_msg_small  # size where s*R_msg == plateau
    small_xs = np.array([s for s in SIZES if s <= 1.3 * s_cross], dtype=float)
    if len(small_xs) >= 2:
        ref = small_xs * r_msg_small / 1e3  # GB/s from bytes * Mmsg/s
        ax.plot(small_xs, ref, color="0.55", ls="-.", lw=1.0,
                label=f"message-rate limit (R_msg~{r_msg_small:.2f} Mmsg/s)")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("message size s")
    ax.set_ylabel("per-direction streaming bandwidth  B_stream(s)  (GB/s)")
    ax.set_title(f"Streaming BW roof: one-way G{SRC_GPU}->G{DST_GPU} over XGMI "
                 f"(gfx950, GPU-only in-kernel timing)")

    ticks = [1 << k for k in range(6, 29, 2)]  # every other power of two
    ax.set_xticks(ticks)
    ax.set_xticklabels([humanize(t) for t in ticks])
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    out = HERE / "stream_roof.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
