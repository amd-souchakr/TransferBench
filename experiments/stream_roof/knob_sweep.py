# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Knob sweep for the one-way GPU0 -> GPU1 streaming roof.

Same faithful methodology as stream_roof.py / cu_sweep.py
------------------------------------------------------------
- One-way remote write  `-1 (G0->G0->G1 <CUs> <s>)`   (or the path variant below)
- GPU-only in-kernel timing: USE_HIP_EVENTS=1, read the *Transfer 0* row
  (wall_clock64 span; kernel launch / CPU / sync are OUTSIDE the timed region).
- N=1 single pass (NUM_SUBITERATIONS=1): every address touched exactly once ->
  no slot reuse -> no cache inflation -> the number is the real fabric roof.
- One TransferBench process per series = the size sweep repeated PASSES times in
  one sustained session (keeps XGMI clocked up); median BW per size.

What varies between series (all runnable out-of-the-box, NO code changes)
-------------------------------------------------------------------------
Two families, each compared against the SAME baseline (gfx_copy, G->G->G,
unroll=4, word4, temporal=0, CU=8):

  "kernel" knobs  (env vars, path fixed = G0->G0->G1):
    - GFX_TEMPORAL : 1 (NT loads), 2 (NT stores), 3 (NT both)   <- cache-bypass
    - GFX_UNROLL   : 2, 8                                        <- reads-in-flight vs regs
    - GFX_WORD_SIZE: 2 (float2)                                  <- packed access width

  "path" knobs    (triplet letters, kernel fixed = defaults):
    - dst memory type: F1 (fine-grained), U1 (uncached), M1 (managed)
    - direction:       remote read  G0->G1->G1  (DST GPU is the executor)

Outputs (next to this script)
-----------------------------
- knob_sweep.csv           : group, variant, bytes, elapsed_us, msg_Mps, BW_GBps, verify
- knob_sweep_kernel.png    : baseline + kernel-knob variants
- knob_sweep_path.png      : baseline + path/mem-type variants

Run:
    uv run experiments/stream_roof/knob_sweep.py
    uv run experiments/stream_roof/knob_sweep.py --replot   # re-render PNGs from CSV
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
# Configuration
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
TB = REPO_ROOT / "TransferBench"

SRC_GPU = 0
DST_GPU = 1

SIZES = [1 << k for k in range(6, 29)]   # 64 B .. 256 MB (23 points)
CUS = 8                                   # fixed concurrency (matches stream_roof.py)
PASSES = 9                                # median reported (odd)
NUM_WARMUPS = 3
PLATEAU_MIN = 64 << 20                     # sizes >= this define the plateau median


@dataclass
class Series:
    group: str                 # "kernel" or "path"
    name: str                  # legend label
    triplet: str               # e.g. "G0->G0->G1"  (src->exe->dst)
    env: dict = field(default_factory=dict)   # extra env overrides for this series
    style: dict = field(default_factory=dict)
    is_baseline: bool = False


BASE_TRIPLET = f"G{SRC_GPU}->G{SRC_GPU}->G{DST_GPU}"   # remote write, GPU0 executes

SERIES = [
    # --- baseline (appears in both plots) ---------------------------------
    Series("both", "baseline (copy, unroll4, word4, temporal0)", BASE_TRIPLET,
           is_baseline=True,
           style=dict(color="black", marker="o", lw=2.4, zorder=10)),

    # --- kernel knobs (path fixed = G->G->G) ------------------------------
    Series("kernel", "NT loads (GFX_TEMPORAL=1)", BASE_TRIPLET,
           env=dict(GFX_TEMPORAL="1"),
           style=dict(color="tab:cyan", marker="v", lw=1.8)),
    Series("kernel", "NT stores (GFX_TEMPORAL=2)", BASE_TRIPLET,
           env=dict(GFX_TEMPORAL="2"),
           style=dict(color="tab:blue", marker="^", lw=1.8)),
    Series("kernel", "NT both (GFX_TEMPORAL=3)", BASE_TRIPLET,
           env=dict(GFX_TEMPORAL="3"),
           style=dict(color="tab:purple", marker="D", lw=1.8)),
    Series("kernel", "unroll=2", BASE_TRIPLET,
           env=dict(GFX_UNROLL="2"),
           style=dict(color="tab:orange", marker="s", lw=1.8)),
    Series("kernel", "unroll=8", BASE_TRIPLET,
           env=dict(GFX_UNROLL="8"),
           style=dict(color="tab:red", marker="P", lw=1.8)),
    Series("kernel", "word=2 (float2)", BASE_TRIPLET,
           env=dict(GFX_WORD_SIZE="2"),
           style=dict(color="tab:green", marker="X", lw=1.8)),

    # --- path / mem-type knobs (kernel fixed = defaults) ------------------
    Series("path", "dst fine-grained (F1)", f"G{SRC_GPU}->G{SRC_GPU}->F{DST_GPU}",
           style=dict(color="tab:blue", marker="^", lw=1.8)),
    Series("path", "dst uncached (U1)", f"G{SRC_GPU}->G{SRC_GPU}->U{DST_GPU}",
           style=dict(color="tab:red", marker="s", lw=1.8)),
    Series("path", "dst managed (M1)", f"G{SRC_GPU}->G{SRC_GPU}->M{DST_GPU}",
           style=dict(color="tab:orange", marker="D", lw=1.8)),
    Series("path", "remote read (G0->G1->G1)", f"G{SRC_GPU}->G{DST_GPU}->G{DST_GPU}",
           style=dict(color="tab:green", marker="X", lw=1.8)),
]

# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
TRANSFER_RE = re.compile(
    r"Transfer\s+0\s+([0-9.]+)\s*GB/s\s+([0-9.]+)\s*ms\s+(\d+)\s*bytes"
)
ERROR_RE = re.compile(r"ERROR|MISMATCH|FAIL", re.IGNORECASE)


def build_config(series: Series) -> str:
    lines = []
    for _ in range(PASSES):
        for s in SIZES:
            lines.append(f"-1 ({series.triplet} {CUS} {s})")
    return "\n".join(lines) + "\n"


def run_series(series: Series):
    cfg_path = HERE / f"_knob_{abs(hash(series.name)) & 0xffffff}.cfg"
    cfg_path.write_text(build_config(series))

    env = dict(os.environ)
    env.update(
        HIDE_ENV="1",
        SHOW_BORDERS="0",
        OUTPUT_TO_CSV="0",
        USE_HIP_EVENTS="1",       # Transfer row -> in-kernel wall_clock64
        NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS="1",
        NUM_SUBITERATIONS="1",    # single pass, no slot reuse
        GFX_KERNEL="1",           # optimized GpuCopyKernel
        GPU_MAX_HW_QUEUES="8",
    )
    env.update(series.env)        # per-series overrides last

    print(f"  running {series.name!r} ...", flush=True)
    proc = subprocess.run([str(TB), str(cfg_path)], env=env,
                          capture_output=True, text=True)
    cfg_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"TransferBench failed for {series.name!r}")

    verify = "FAIL" if ERROR_RE.search(proc.stdout) else "PASS"
    bw = [float(m.group(1)) for m in TRANSFER_RE.finditer(proc.stdout)]
    expected = len(SIZES) * PASSES
    if len(bw) != expected:
        raise RuntimeError(
            f"{series.name!r}: parsed {len(bw)} Transfer rows, expected {expected}")

    by_size = {s: [] for s in SIZES}
    idx = 0
    for _ in range(PASSES):
        for s in SIZES:
            by_size[s].append(bw[idx])
            idx += 1
    return {s: statistics.median(v) for s, v in by_size.items()}, verify


def summarize(med: dict) -> tuple[float, int, float]:
    xs = sorted(med)
    big = [med[s] for s in xs if s >= PLATEAU_MIN] or [med[xs[-1]]]
    plateau = statistics.median(big)
    knee = next((s for s in xs if med[s] >= 0.95 * plateau), xs[-1])
    small = xs[0]
    r_msg = (1.0 / ((small / 1e6) / med[small])) / 1e3   # Mmsg/s at smallest size
    return plateau, knee, r_msg


def humanize(n: int) -> str:
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> int:
    if "--replot" in sys.argv:
        return replot_from_csv()

    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    print(f"TransferBench: {TB}")
    print(f"Knob sweep, {humanize(SIZES[0])}..{humanize(SIZES[-1])}, {PASSES} passes, "
          f"CU={CUS}, one-way G{SRC_GPU}->G{DST_GPU}, N=1 (no reuse)\n")

    results: dict[str, dict[int, float]] = {}
    verdicts: dict[str, str] = {}
    csv_rows: list[dict] = []

    for series in SERIES:
        med, verify = run_series(series)
        results[series.name] = med
        verdicts[series.name] = verify
        for s in SIZES:
            per_chunk_ms = (s / 1.0e6) / med[s]
            elapsed_us = per_chunk_ms * 1000.0
            msg_mps = (1 / (elapsed_us * 1e-6)) / 1e6
            csv_rows.append(dict(
                group=series.group, variant=series.name, bytes=s,
                elapsed_us=round(elapsed_us, 4), msg_Mps=round(msg_mps, 6),
                BW_GBps=round(med[s], 4), verify=verify))

    csv_path = HERE / "knob_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "variant", "bytes",
                                          "elapsed_us", "msg_Mps", "BW_GBps", "verify"])
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nWrote {csv_path}")

    base = next(s for s in SERIES if s.is_baseline)
    base_plateau, _, _ = summarize(results[base.name])
    print(f"\n{'variant':<42} {'plateau':>9} {'vs base':>8} {'knee':>7} "
          f"{'R_msg':>7}  verify")
    print("-" * 84)
    for series in SERIES:
        plateau, knee, r_msg = summarize(results[series.name])
        delta = (plateau / base_plateau - 1.0) * 100.0
        print(f"{series.name:<42} {plateau:>7.2f}   {delta:>+6.1f}% "
              f"{humanize(knee):>7} {r_msg:>6.2f}   {verdicts[series.name]}")

    make_plots(results)
    return 0


def replot_from_csv() -> int:
    csv_path = HERE / "knob_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    results: dict[str, dict[int, float]] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            results.setdefault(row["variant"], {})[int(row["bytes"])] = float(row["BW_GBps"])
    make_plots(results)
    return 0


def _plot_group(results, members, title, out_name):
    # Left: full log-log rise->plateau. Right: linear-y zoom on the plateau band
    # (>=256 KB), where the knob differences actually live.
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 6.0),
                                   gridspec_kw=dict(width_ratios=[1.15, 1.0]))
    base = next(s for s in SERIES if s.is_baseline)
    base_plateau, _, _ = summarize(results[base.name])

    for series in members:
        med = results[series.name]
        xs = sorted(med)
        ys = [med[s] for s in xs]
        axL.plot(xs, ys, label=series.name, markersize=5, **series.style)
        zx = [s for s in xs if s >= (256 << 10)]
        axR.plot(zx, [med[s] for s in zx], markersize=5, **series.style)

    axL.axhline(base_plateau, color="0.5", ls="--", lw=1.0)
    axL.text(SIZES[0] * 1.2, base_plateau * 1.04,
             f"baseline plateau ~{base_plateau:.0f} GB/s", color="0.35",
             fontsize=9, va="bottom")
    axR.axhline(base_plateau, color="0.5", ls="--", lw=1.0)

    axL.set_xscale("log", base=2)
    axL.set_yscale("log")
    axL.set_ylabel("per-direction streaming bandwidth  B_stream(s)  (GB/s)")
    ticks = [1 << k for k in range(6, 29, 2)]
    axL.set_xticks(ticks)
    axL.set_xticklabels([humanize(t) for t in ticks])
    axL.set_title("full rise -> plateau (log-log)")

    axR.set_xscale("log", base=2)
    zticks = [1 << k for k in range(18, 29, 2)]
    axR.set_xticks(zticks)
    axR.set_xticklabels([humanize(t) for t in zticks])
    axR.set_title("plateau band, linear-y (>=256 KB)")

    for ax in (axL, axR):
        ax.set_xlabel("message size s")
        ax.grid(True, which="both", ls=":", alpha=0.4)
    axL.legend(fontsize=8, loc="upper left", framealpha=0.9)
    fig.suptitle(title, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = HERE / out_name
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


def make_plots(results):
    base = [s for s in SERIES if s.is_baseline]
    kernel = base + [s for s in SERIES if s.group == "kernel"]
    path = base + [s for s in SERIES if s.group == "path"]
    _plot_group(results, kernel,
                f"Streaming roof: kernel knobs (G{SRC_GPU}->G{DST_GPU}, gfx950, N=1)",
                "knob_sweep_kernel.png")
    _plot_group(results, path,
                f"Streaming roof: mem-type / direction (G{SRC_GPU}->G{DST_GPU}, gfx950, N=1)",
                "knob_sweep_path.png")


if __name__ == "__main__":
    raise SystemExit(main())
