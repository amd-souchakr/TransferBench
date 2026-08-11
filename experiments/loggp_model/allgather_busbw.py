# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Analytical BusBW model for a SINGLE-SHOT ALLGATHER on 8 MI355X GPUs
(fully-connected single-hop XGMI mesh; every GPU sends its chunk to all peers in
one round of fully overlapped point-to-point transfers).

Two cost models, both with the SAME latency alpha = L + o ~= 2 us:

  Hockney (alpha + beta):     t_lane(S) = alpha + G * S
  measured LogGP:             t_lane(S) = alpha + max(g, G * S)
      (adds the measured per-message injection gap g; identical to Hockney once
       G*S > g, i.e. above the message-rate knee.)

with per-lane byte cost G = 1 / B_lane.

BusBW convention (nccl-tests allgather):
    algBW  = (n * S) / T          (total gathered bytes / time)
    busBW  = algBW * (n-1)/n = (n-1) * S / T = egress_bytes_per_GPU / T
so BusBW is exactly per-GPU egress divided by completion time.

Two egress-scaling assumptions for the fully-overlapped round (n-1 = 7 peers):

  (1) LINEAR  -- egress rate grows with peer fanout: the 7 sends run on 7
      independent XGMI lanes in parallel, each at B_lane.  A GPU pushes S bytes
      per lane concurrently, so
          T = t_lane(S)                    ->  BusBW -> (n-1)*B_lane = 413 GB/s
  (2) CONSTANT -- egress rate does NOT grow from 1 to 7 peers: all 7 sends share
      one egress pipe of B_lane; the (n-1)*S egress bytes serialize, latency paid
      once (pipelined issue), so
          T = alpha + (n-1)*max(g, G*S)    ->  BusBW -> B_lane = 59 GB/s

Parameters (measured; see ../*/EXPERIMENT_LOG.md and ./loggp_model.py):
  * B_lane  = 59 GB/s   peak per-XGMI-lane fabric BW  (given)
  * alpha   = 2.0 us    L + o completion latency       (window_roof WINDOW=1)
  * g       = 0.14 us   per-lane message-rate gap = 1/R, R~7.1 Mmsg/s for a lane
                        driven by ~8 CUs (cu_msgrate).  Sensitivity: an all-CU
                        lane saturates the link at ~79 Mmsg/s (g~13 ns -> LogGP
                        collapses onto Hockney); a 1-CU lane gives ~0.89 Mmsg/s
                        (g~1.12 us -> a strong small-message message-rate floor).

Run:
    uv run experiments/loggp_model/allgather_busbw.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Parameters (time in us, size in bytes, BW in GB/s;  1 GB/s = 1000 B/us)
# ---------------------------------------------------------------------------
N_GPU = 8
FANOUT = N_GPU - 1                       # 7 peers
B_LANE = 59.0                           # GB/s per XGMI lane (given)
EGRESS_PEAK = FANOUT * B_LANE           # 413 GB/s per GPU (linear-egress roof)
ALPHA_US = 2.0                          # L + o (given)
G_US_PER_BYTE = 1.0 / (B_LANE * 1000.0)  # per-byte cost at the lane roof

# measured per-lane message-rate gap g = 1/R (us).  Default: ~8 CUs/lane.
G_GAP_US = 1.0 / 7.14                   # ~0.140 us  (cu_msgrate, 8 CU aggregate)
# brackets for the sensitivity band:
G_GAP_SAT = 1.0 / 79.1                  # ~0.0127 us (link-saturated, all CUs)
G_GAP_1CU = 1.0 / 0.89                  # ~1.124 us  (single CU per lane)


def to_gbps(bytes_moved: float, t_us: float) -> float:
    return bytes_moved / (t_us * 1000.0)


def t_lane_hockney(S):
    return ALPHA_US + G_US_PER_BYTE * S


def t_lane_loggp(S, g_us):
    return ALPHA_US + np.maximum(g_us, G_US_PER_BYTE * S)


def busbw_linear(S, model, g_us=G_GAP_US):
    """Assumption 1: 7 parallel lanes.  T = per-lane transfer time; egress scales."""
    T = t_lane_hockney(S) if model == "hockney" else t_lane_loggp(S, g_us)
    return to_gbps(FANOUT * S, T)


def busbw_const(S, model, g_us=G_GAP_US):
    """Assumption 2: shared single egress pipe.  Egress bytes serialize."""
    if model == "hockney":
        T = ALPHA_US + FANOUT * G_US_PER_BYTE * S
    else:
        T = ALPHA_US + FANOUT * np.maximum(g_us, G_US_PER_BYTE * S)
    return to_gbps(FANOUT * S, T)


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def main() -> int:
    S = np.logspace(np.log2(128), np.log2(1 << 26), 500, base=2)  # 128 B .. 64 MB / GPU

    fig, ax = plt.subplots(figsize=(11.5, 7.0))

    # Roofs
    ax.axhline(EGRESS_PEAK, color="#1f77b4", ls=":", lw=1.3)
    ax.text(150, EGRESS_PEAK * 1.03,
            f"(1) linear-egress roof  (n-1)\u00d7B_lane = {EGRESS_PEAK:g} GB/s",
            color="#1f77b4", fontsize=9, va="bottom")
    ax.axhline(B_LANE, color="#d62728", ls=":", lw=1.3)
    ax.text(150, B_LANE * 1.03,
            f"(2) constant-egress roof  B_lane = {B_LANE:g} GB/s",
            color="#d62728", fontsize=9, va="bottom")

    # Assumption 1: linear egress
    ax.plot(S, busbw_linear(S, "hockney"), color="#1f77b4", lw=2.4, ls="-",
            label="(1) linear egress \u2014 Hockney (\u03b1+\u03b2)")
    ax.plot(S, busbw_linear(S, "loggp"), color="#1f77b4", lw=2.4, ls="--",
            label=f"(1) linear egress \u2014 measured LogGP (g={G_GAP_US*1000:.0f} ns)")
    # sensitivity band for assumption 1 (link-saturated .. 1 CU/lane)
    ax.fill_between(S, busbw_linear(S, "loggp", G_GAP_SAT),
                    busbw_linear(S, "loggp", G_GAP_1CU),
                    color="#1f77b4", alpha=0.10, lw=0)

    # Assumption 2: constant egress
    ax.plot(S, busbw_const(S, "hockney"), color="#d62728", lw=2.4, ls="-",
            label="(2) constant egress \u2014 Hockney (\u03b1+\u03b2)")
    ax.plot(S, busbw_const(S, "loggp"), color="#d62728", lw=2.4, ls="--",
            label=f"(2) constant egress \u2014 measured LogGP (g={G_GAP_US*1000:.0f} ns)")
    ax.fill_between(S, busbw_const(S, "loggp", G_GAP_SAT),
                    busbw_const(S, "loggp", G_GAP_1CU),
                    color="#d62728", alpha=0.10, lw=0)

    # half-roof annotations (Hockney): BusBW = roof/2 when alpha == byte-term
    s_half_lin = ALPHA_US * B_LANE * 1000.0                # alpha = G*S
    s_half_con = ALPHA_US * B_LANE * 1000.0 / FANOUT       # alpha = (n-1)*G*S
    for s_half, roof, c in [(s_half_lin, EGRESS_PEAK, "#1f77b4"),
                            (s_half_con, B_LANE, "#d62728")]:
        ax.plot([s_half], [roof / 2], "o", color=c, ms=7, zorder=5)
        ax.annotate(f"half-roof\n@ {human_bytes(s_half)}", (s_half, roof / 2),
                    textcoords="offset points", xytext=(6, -22), fontsize=8, color=c)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(0.3, EGRESS_PEAK * 1.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))
    ticks = [1 << e for e in range(8, 27, 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])
    ax.set_xlabel("per-GPU chunk size S (bytes contributed by each rank)")
    ax.set_ylabel("BusBW (GB/s)  =  (n-1)\u00b7S / T")
    ax.set_title(f"Single-shot AllGather BusBW model \u2014 {N_GPU} GPUs, FC XGMI mesh\n"
                 f"\u03b1=L+o={ALPHA_US:g} \u00b5s, B_lane={B_LANE:g} GB/s; shaded = LogGP g "
                 f"from link-saturated ({G_GAP_SAT*1000:.0f} ns) to 1 CU/lane ({G_GAP_1CU:.2f} \u00b5s)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="center right", framealpha=0.93)

    fig.tight_layout()
    out = HERE / "allgather_busbw.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")

    # Console summary
    print(f"\nSingle-shot AllGather, n={N_GPU}, fanout={FANOUT}, alpha={ALPHA_US} us, "
          f"B_lane={B_LANE} GB/s, egress peak={EGRESS_PEAK:g} GB/s")
    print(f"  half-roof size (linear egress):   {human_bytes(s_half_lin)}")
    print(f"  half-roof size (constant egress): {human_bytes(s_half_con)}")
    print(f"\n  {'S':>8} | {'(1) Hockney':>12} {'(1) LogGP':>10} | "
          f"{'(2) Hockney':>12} {'(2) LogGP':>10}   (BusBW GB/s)")
    for s in [256, 1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24]:
        print(f"  {human_bytes(s):>8} | {busbw_linear(s,'hockney'):>12.1f} "
              f"{busbw_linear(s,'loggp'):>10.1f} | {busbw_const(s,'hockney'):>12.1f} "
              f"{busbw_const(s,'loggp'):>10.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
