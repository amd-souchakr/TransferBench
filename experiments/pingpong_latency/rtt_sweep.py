# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Single-message LL64 (LL128-class) ping-pong round-trip latency vs message size.

Uses the TransferBench `streampingpong` preset (src/client/Presets/StreamPingPong.hpp):
GPU A sends ONE LL64 message of size n to GPU B (payload + inline seq flag packed into a
staging FIFO in B's memory, published remotely, internal lines pipelined normally); B
polls the LL64 flags, fully unpacks the message, and ONLY THEN replies with its own
same-size LL64 message back to A; A unpacks it and stamps t1.  There is exactly ONE
logical message in flight at any time, but its LL64 chunks stay pipelined -- so the
protocol bandwidth roofline is preserved without any inter-message concurrency.

The round-trip time is measured from A's own GPU wall_clock64 only:

    T_RTT(n) = t1 - t0                 (A observes the return message itself)

and by directional symmetry the one-way time is

    T(n) = T_RTT(n) / 2.

Fitting the large-message (steady-state) tail to

    T(n) = alpha + beta * n

gives the effective one-way LL128 protocol fill/drain latency `alpha` and the asymptotic
per-byte time `beta = 1 / B_LL128` (so B_LL128 = 1/beta is the LL128 streaming roof).

Run:
    uv run experiments/pingpong_latency/rtt_sweep.py
    uv run experiments/pingpong_latency/rtt_sweep.py --replot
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

# 2^6 (64B, ~1 LL64 line) .. 2^26 (64MB).  Small sizes expose alpha (the flat latency
# floor); large sizes expose beta (the 1/B_LL128 slope).
SIZE_EXPONENTS = list(range(6, 27))

NUM_SUB_EXECS = 64          # enough in-flight LL64 lines to reach the fabric roof
BLOCKSIZE     = 256
NUM_MESSAGES  = 200         # timed round trips per launch (best RTT reported)
NUM_WARMUPS   = 50
NUM_ITERATIONS = 3          # relaunches per size (best RTT across launches)

# Fit T(n)=alpha+beta*n over the steady-state tail only (payload dominates the RTT here).
FIT_MIN_BYTES = 1 << 20     # >= 1 MB

# Reference roofs for context (measured on this gfx950 box; see experiments/proto_roof).
LL64_ROOF = 50.0            # LL64 one-way streaming roof (GB/s), 57 * 7/8
RAW_ROOF  = 57.0            # raw one-way XGMI injection roof (GB/s)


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


def run_sweep() -> list[dict]:
    sizes = [size_arg(e) for e in SIZE_EXPONENTS]
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        SIZES=",".join(sizes),
        NUM_SUB_EXECS=str(NUM_SUB_EXECS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    print(f"Running streampingpong size sweep ({len(sizes)} sizes, "
          f"{NUM_SUB_EXECS} CU) ...", flush=True)
    proc = subprocess.run([str(TB), "streampingpong"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streampingpong failed")
    return parse_csv(proc.stdout)


def parse_csv(text: str) -> list[dict]:
    """CSV columns: Bytes, #SE, BlkSz, RTT_best(us), RTT_mean(us), T=RTT/2(us), GB/s, Valid."""
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8 or not parts[0].isdigit():
            continue
        rows.append(dict(
            bytes=int(parts[0]),
            rtt_us=float(parts[3]),
            t_us=float(parts[5]),
            gbps=float(parts[6]),
            valid=parts[7],
        ))
    return rows


def fit_tail(rows: list[dict]) -> tuple[float, float, float]:
    """Least-squares fit T(n)=alpha+beta*n over n>=FIT_MIN_BYTES.
    Returns (alpha_us, beta_us_per_byte, B_LL128_GBps)."""
    tail = [(r["bytes"], r["t_us"]) for r in rows if r["bytes"] >= FIT_MIN_BYTES]
    if len(tail) < 2:
        raise RuntimeError("not enough points above FIT_MIN_BYTES to fit")
    n = np.array([t[0] for t in tail], dtype=float)
    T = np.array([t[1] for t in tail], dtype=float)          # microseconds
    beta, alpha = np.polyfit(n, T, 1)                          # T = beta*n + alpha
    # beta is us/byte -> seconds/byte = beta*1e-6; B = 1/(beta*1e-6) bytes/s -> /1e9 GB/s
    b_ll128 = 1.0 / (beta * 1e-6) / 1e9
    return alpha, beta, b_ll128


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    csv_path = HERE / "rtt_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bytes", "rtt_us", "t_us", "gbps", "valid"])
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
    csv_path = HERE / "rtt_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(bytes=int(row["bytes"]), rtt_us=float(row["rtt_us"]),
                             t_us=float(row["t_us"]), gbps=float(row["gbps"]),
                             valid=row["valid"]))
    report(rows)
    make_plot(rows)
    return 0


def report(rows: list[dict]):
    alpha, beta, b_ll128 = fit_tail(rows)
    print("\n  size        RTT(us)   T=RTT/2(us)   oneway GB/s")
    for r in sorted(rows, key=lambda x: x["bytes"]):
        print(f"  {human_bytes(r['bytes']):>8}   {r['rtt_us']:9.3f}   {r['t_us']:10.3f}   {r['gbps']:8.2f}")
    print(f"\n  Fit T(n)=alpha+beta*n over n>={human_bytes(FIT_MIN_BYTES)}:")
    print(f"    alpha (one-way LL128 fill/drain latency) = {alpha:.3f} us")
    print(f"    beta  (per-byte time)                    = {beta*1e3:.5f} ns/KB "
          f"({beta:.6e} us/byte)")
    print(f"    B_LL128 = 1/beta                         = {b_ll128:.2f} GB/s")


def make_plot(rows: list[dict]):
    rows = sorted(rows, key=lambda x: x["bytes"])
    n  = np.array([r["bytes"] for r in rows], dtype=float)
    T  = np.array([r["t_us"] for r in rows], dtype=float)
    bw = np.array([r["gbps"] for r in rows], dtype=float)
    alpha, beta, b_ll128 = fit_tail(rows)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # ---- Left: one-way latency T(n) with the alpha + beta*n fit -----------------
    axL.plot(n, T, marker="o", ms=5, lw=1.9, color="#1f77b4", label="T(n) = RTT(n)/2 (measured)")
    # Render the true alpha+beta*n curve on a dense grid (flat floor -> linear rise).
    nf = np.logspace(np.log10(n[0]), np.log10(n[-1]), 300)
    axL.plot(nf, alpha + beta * nf, ls="--", lw=1.6, color="#d62728",
             label=f"fit  T = {alpha:.2f} us + n/{b_ll128:.1f}GBps")
    axL.axhline(alpha, color="0.5", ls=":", lw=1.1)
    axL.text(n[0] * 1.3, alpha * 1.05, f"alpha ~ {alpha:.2f} us", color="0.35",
             fontsize=9, va="bottom")
    axL.axvline(FIT_MIN_BYTES, color="0.7", ls=":", lw=1.0)
    axL.text(FIT_MIN_BYTES * 1.1, T.min() * 1.4, "fit region -->", color="0.5",
             fontsize=8, va="bottom")
    axL.set_xscale("log", base=2)
    axL.set_yscale("log")
    axL.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    axL.set_xlabel("message size n")
    axL.set_ylabel("one-way time  T(n)  (us)")
    axL.set_title("Single-message LL64 ping-pong latency")
    _byte_ticks(axL)
    axL.grid(True, which="both", ls=":", alpha=0.4)
    axL.legend(fontsize=9, loc="upper left", framealpha=0.9)

    # ---- Right: effective one-way BW n/T(n) -> B_LL128 --------------------------
    axR.plot(n, bw, marker="s", ms=5, lw=1.9, color="#2ca02c",
             label="one-way BW = n / T(n)")
    axR.axhline(b_ll128, color="#d62728", ls="--", lw=1.4,
                label=f"B_LL128 = 1/beta ~ {b_ll128:.1f} GB/s")
    axR.axhline(LL64_ROOF, color="0.45", ls=":", lw=1.1)
    axR.text(n[-1], LL64_ROOF * 0.87, f"LL64 stream roof ~{LL64_ROOF:g}", color="0.35",
             fontsize=9, va="top", ha="right")
    axR.axhline(RAW_ROOF, color="0.65", ls=":", lw=1.0)
    axR.text(n[-1], RAW_ROOF * 1.03, f"raw XGMI roof ~{RAW_ROOF:g}", color="0.5",
             fontsize=9, va="bottom", ha="right")
    axR.set_xscale("log", base=2)
    axR.set_yscale("log")
    axR.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    axR.set_xlabel("message size n")
    axR.set_ylabel("effective one-way bandwidth  n/T(n)  (GB/s)")
    axR.set_title("Approach to the LL128 bandwidth roof")
    _byte_ticks(axR)
    axR.grid(True, which="both", ls=":", alpha=0.4)
    axR.legend(fontsize=9, loc="lower right", framealpha=0.9)

    fig.suptitle(f"LL64/LL128 ping-pong on XGMI (gfx950, G{SRC_GPU}<->G{DST_GPU}, "
                 f"{NUM_SUB_EXECS} CU, one message in flight, A-clock RTT)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = HERE / "rtt_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


def _byte_ticks(ax):
    ticks = [1 << e for e in SIZE_EXPONENTS if e % 3 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])


if __name__ == "__main__":
    raise SystemExit(main())
