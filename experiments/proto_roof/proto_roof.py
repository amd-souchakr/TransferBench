# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Protocol streaming roofline: producer injection BW vs message size, per protocol.

Companion to experiments/stream_roof/stream_roof.png (same axes/style for easy
side-by-side comparison). The stream_roof chart measures the *raw* one-way injection
roof with a plain copy kernel; this chart measures the same one-way G0->G1 injection
but through an RCCL-style staging wire format (SIMPLE / LL / LL64) with sequence-flag
handshakes, so each line is that protocol's application-usable roof.

Metric = producer injection BW, from the GPU's own wall_clock64 (kernel-launch
latency excluded). The producer alone streams the whole message into the FIFO and
ends with a trailing __threadfence_system before stamping stop, so the window is
delivery-accurate (writes landed on GPU B) and never reads above the fabric roof.
Power-of-two size sweep, log-log, human-readable byte ticks.

Run:
    uv run experiments/proto_roof/proto_roof.py
    uv run experiments/proto_roof/proto_roof.py --replot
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

PROTOCOLS = ["SIMPLE", "LL", "LL64"]
SIZE_EXPONENTS = list(range(6, 29))           # 2^6 (64B) .. 2^28 (256M)

# Raw one-way stream roof (plain copy kernel) from the companion experiment, overlaid
# on the combined plot to show the protocol roofs sit below it.
STREAM_CSV = REPO_ROOT / "experiments" / "stream_roof" / "results.csv"
STREAM_KERNEL_PREFIX = "gfx_copy (N=1"       # the raw one-way roof line in results.csv

NUM_SUB_EXECS = 64
BLOCKSIZE = 256
NUM_ITERATIONS = 30
NUM_WARMUPS = 10
CHUNK_ELEMS = 64

RAW_STREAM_ROOF = 57.0      # measured raw one-way injection roof (GB/s)
THEO_ROOF = 59.0            # XGMI theoretical roof (GB/s)

COLORS = {"SIMPLE": "#1f77b4", "LL": "#d62728", "LL64": "#2ca02c"}
MARKERS = {"SIMPLE": "o", "LL": "s", "LL64": "^"}


def est_r_msg(size_bw_pairs) -> float:
    """Small-message slope R_msg (Mmsg/s) = median of BW/size over the smallest sizes,
    where BW rises linearly (fixed per-launch overhead regime). Robust to single-point
    noise; identical definition is used by proto_cu_sweep for comparability."""
    small = sorted(size_bw_pairs)[:4]
    return float(np.median([bw * 1e3 / s for s, bw in small]))


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def size_arg(e: int) -> str:
    """streamproto SIZES token: K/M suffix, or plain bytes below 1 KiB."""
    n = 1 << e
    if n >= (1 << 20):
        return f"{n >> 20}M"
    if n >= (1 << 10):
        return f"{n >> 10}K"
    return f"{n}"


def load_stream_roof() -> list[tuple[int, float]]:
    """Raw one-way stream roof (gfx_copy N=1) from stream_roof/results.csv, as (bytes, BW)."""
    if not STREAM_CSV.exists():
        print(f"[WARN] {STREAM_CSV} not found; combined plot will omit the stream roof")
        return []
    pts = []
    with STREAM_CSV.open() as f:
        for row in csv.DictReader(f):
            if row["kernel"].startswith(STREAM_KERNEL_PREFIX):
                pts.append((int(row["bytes"]), float(row["BW_GBps"])))
    return sorted(pts)


def run_sweep() -> list[dict]:
    sizes = [size_arg(e) for e in SIZE_EXPONENTS]
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        PROTOCOL=",".join(PROTOCOLS), SIZES=",".join(sizes),
        NUM_SUB_EXECS=str(NUM_SUB_EXECS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_ITERATIONS=str(NUM_ITERATIONS), NUM_WARMUPS=str(NUM_WARMUPS),
        CHUNK_ELEMS=str(CHUNK_ELEMS), VALIDATE="1",
    )
    print(f"Running streamproto size sweep ({len(PROTOCOLS)} protos x {len(sizes)} sizes, "
          f"{NUM_SUB_EXECS} CU) ...", flush=True)
    proc = subprocess.run([str(TB), "streamproto"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streamproto failed")
    rows = parse_csv(proc.stdout)
    # Payload(MB) is printed to 2 decimals (sub-256KB -> 0.00), so key the x-axis off the
    # exact requested byte size, assigned by position (rows are emitted in SIZES order).
    req = [1 << e for e in SIZE_EXPONENTS]
    counts = {p: 0 for p in PROTOCOLS}
    for r in rows:
        r["bytes"] = req[counts[r["proto"]]]
        counts[r["proto"]] += 1
    return rows


def parse_csv(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6 or parts[0] not in PROTOCOLS:
            continue
        rows.append(dict(proto=parts[0], prod_bw=float(parts[4]), valid=parts[5]))
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    csv_path = HERE / "proto_roof.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "bytes", "prod_bw", "valid"])
        w.writeheader()
        w.writerows([{k: r[k] for k in ("proto", "bytes", "prod_bw", "valid")} for r in rows])
    print(f"Wrote {csv_path}")

    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")

    print("\nProducer injection BW (GB/s):")
    print(f"  {'size':>8} " + " ".join(f"{p:>8}" for p in PROTOCOLS))
    by_size = {}
    for r in rows:
        by_size.setdefault(r["bytes"], {})[r["proto"]] = r["prod_bw"]
    for b in sorted(by_size):
        cells = " ".join(f"{by_size[b].get(p, float('nan')):8.1f}" for p in PROTOCOLS)
        print(f"  {human_bytes(b):>8} {cells}")

    make_plot(rows)
    make_combined_plot(rows, load_stream_roof())
    return 0


def replot() -> int:
    csv_path = HERE / "proto_roof.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(proto=row["proto"], bytes=int(row["bytes"]),
                             prod_bw=float(row["prod_bw"]), valid=row["valid"]))
    make_plot(rows)
    make_combined_plot(rows, load_stream_roof())
    return 0


def make_plot(rows: list[dict]):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    series = {}
    all_bw = []
    for proto in PROTOCOLS:
        pts = sorted([(r["bytes"], r["prod_bw"]) for r in rows if r["proto"] == proto])
        if not pts:
            continue
        series[proto] = pts
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        all_bw.extend(ys)
        ax.plot(xs, ys, marker=MARKERS[proto], markersize=5, lw=1.9,
                color=COLORS[proto], label=proto)

    xs_all = sorted({p[0] for pts in series.values() for p in pts})

    # XGMI roofs
    ax.axhline(RAW_STREAM_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(xs_all[0] * 1.2, RAW_STREAM_ROOF * 1.05,
            f"raw one-way XGMI roof  ~{RAW_STREAM_ROOF:g} GB/s", color="0.3",
            fontsize=9, va="bottom")
    ax.axhline(THEO_ROOF, color="0.6", ls=":", lw=1.0)

    # Small-message reference slope B = s * R_msg.  In this regime BW is set by the FIXED
    # per-launch overhead (trailing __threadfence_system drain + kernel ramp), so
    # R_msg = 1/overhead.  That overhead grows with CU count and differs per protocol, so
    # the slope is NOT universal: anchor it to a single reference curve (LL64 at this CU
    # count) estimated robustly over the smallest sizes, and use the IDENTICAL definition
    # in proto_cu_sweep so the two plots are directly comparable.
    r_msg = est_r_msg(series.get("LL64") or next(iter(series.values())))
    s_cross = RAW_STREAM_ROOF * 1e3 / r_msg
    ref_xs = np.array([x for x in xs_all if x <= 1.5 * s_cross], dtype=float)
    if len(ref_xs) >= 2:
        ax.plot(ref_xs, ref_xs * r_msg / 1e3, color="0.55", ls="-.", lw=1.0,
                label=f"per-launch floor (R_msg~{r_msg:.2f} Mmsg/s, LL64@{NUM_SUB_EXECS}CU)")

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
    ax.set_title("Protocol streaming BW roof vs message size\n"
                 f"one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, {NUM_SUB_EXECS} CU, "
                 f"producer injection, GPU-only timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9, title="protocol")

    fig.tight_layout()
    out = HERE / "proto_roof.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


def make_combined_plot(rows: list[dict], stream: list[tuple[int, float]]):
    """Protocol producer roofs + the raw one-way stream roof on one axis, to show the
    protocol roofs sit below the plain-copy stream roof (both plateau and slope)."""
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    all_bw = []
    for proto in PROTOCOLS:
        pts = sorted([(r["bytes"], r["prod_bw"]) for r in rows if r["proto"] == proto])
        if not pts:
            continue
        all_bw.extend(p[1] for p in pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MARKERS[proto],
                markersize=5, lw=1.9, color=COLORS[proto], label=f"{proto} (protocol roof)")

    if stream:
        all_bw.extend(p[1] for p in stream)
        ax.plot([p[0] for p in stream], [p[1] for p in stream], marker="x", markersize=5,
                lw=2.0, color="black", label="raw stream roof (gfx_copy, no protocol)")

    xs_all = sorted({r["bytes"] for r in rows} | {p[0] for p in stream})

    ax.axhline(RAW_STREAM_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(xs_all[0] * 1.2, RAW_STREAM_ROOF * 1.05,
            f"raw one-way XGMI roof  ~{RAW_STREAM_ROOF:g} GB/s", color="0.3",
            fontsize=9, va="bottom")
    ax.axhline(THEO_ROOF, color="0.6", ls=":", lw=1.0)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ymin = 10 ** np.floor(np.log10(min(all_bw)))
    ymax = max(THEO_ROOF, max(all_bw)) * 1.6
    ax.set_ylim(ymin, ymax)
    yticks = [t for t in (0.03, 0.1, 0.3, 1, 3, 10, 30, RAW_STREAM_ROOF) if ymin <= t <= ymax]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g} GB/s"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    ticks = [1 << e for e in SIZE_EXPONENTS if e % 2 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])

    ax.set_xlabel("message size s")
    ax.set_ylabel("per-direction streaming bandwidth  B_stream(s)")
    ax.set_title("Protocol roofs vs raw stream roof\n"
                 f"one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, {NUM_SUB_EXECS} CU, "
                 f"producer injection, GPU-only timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    out = HERE / "proto_vs_stream.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
