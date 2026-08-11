# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Hockney (alpha+beta) and LogGP analytical bandwidth models for the MI355X / XGMI
point-to-point injection path, parameterised entirely from the streaming-roof
experiment family in ../.

Two model forms, both giving an "effective payload BW vs message size" S-curve:

  Hockney (single, isolated message):
      T_1(m) = alpha + beta * m
      BW(m)  = m / T_1(m)                         # rounded knee at m_half = alpha/beta
    where alpha = L (startup/completion latency) and beta = G = 1/B_inf.

  LogGP (steady-state stream / pipelined back-to-back messages):
      per-message time  = max(g, G * m)           # strict roofline
      BW(m)             = m / max(g, G * m)
    where g = 1/R_agg is the message-rate gap (the reciprocal of the sustained
    injection rate).  The fixed fill/drain term L is amortised (k >> 1) and drops
    out of the asymptotic BW.  Sweeping g is exactly sweeping the message-rate
    roof: small g (fast issue / many CUs) pushes the knee left and lifts the
    small-message BW; large g (slow issue / few CUs / single message) pushes it
    right.  Every curve shares the same bandwidth roof B_inf.

We also validate the model against the measured windowed-ring payload curves
(../window_roof/msgsize_sweep.csv) by least-squares fitting (g, G) per protocol.

Parameters (all measured; see ../*/EXPERIMENT_LOG.md):
  * B_inf  = 57 GB/s     raw one-way XGMI copy roof              (stream_roof)
  * L      = 0.50 us     WINDOW=1 completion latency, small msg  (window_roof/window_sweep.csv)
  * R_msg  = 0.89 Mmsg/s per-CU issue rate (through-origin fit)  (cu_msgrate)
  * R_agg(CU)           aggregate injection rate vs CU           (cu_msgrate/cu_msgrate_sweep.csv)

Run:
    uv run experiments/loggp_model/loggp_model.py
    uv run experiments/loggp_model/loggp_model.py --replot   # (same thing; no bench is run)
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MSGSIZE_CSV = REPO / "experiments" / "window_roof" / "msgsize_sweep.csv"

# ---------------------------------------------------------------------------
# Measured parameters (see module docstring for provenance)
# ---------------------------------------------------------------------------
B_INF = 57.0          # GB/s  raw one-way XGMI copy roof (stream_roof)
L_US = 0.50           # us    WINDOW=1 completion latency, small message (window_roof)

# Aggregate message-rate roof R_agg (Mmsg/s) vs CU count, LL, WINDOW=1024
# (cu_msgrate/cu_msgrate_sweep.csv).  g = 1/R_agg microseconds.
R_AGG = {1: 0.93, 8: 7.14, 16: 14.1, 32: 27.8, 64: 53.2, 128: 79.1}

# ---------------------------------------------------------------------------
# Unit helpers.  time in microseconds, size in bytes, BW in GB/s.
#   1 GB/s = 1000 bytes/us  ->  BW_GBps = bytes / (time_us * 1000)
# ---------------------------------------------------------------------------
G_US_PER_BYTE = 1.0 / (B_INF * 1000.0)          # us per byte at the fabric roof


def bw_hockney(m, alpha_us, g_us_per_byte=G_US_PER_BYTE):
    """Single-message Hockney: BW = m / (alpha + beta*m)  (rounded knee)."""
    t = alpha_us + g_us_per_byte * m
    return m / (t * 1000.0)


def bw_loggp(m, g_us, g_us_per_byte=G_US_PER_BYTE):
    """Steady-state LogGP roofline: BW = m / max(g, G*m)  (sharp knee)."""
    t = np.maximum(g_us, g_us_per_byte * m)
    return m / (t * 1000.0)


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def load_measured() -> dict[str, list[tuple[int, float, float]]]:
    """Measured windowed-ring curve per protocol: list of (bytes, gbps, inject Mmsg/s)."""
    out: dict[str, list[tuple[int, float, float]]] = {}
    if not MSGSIZE_CSV.exists():
        print(f"[WARN] {MSGSIZE_CSV} not found; validation panel will be empty")
        return out
    with MSGSIZE_CSV.open() as f:
        for row in csv.DictReader(f):
            out.setdefault(row["proto"], []).append(
                (int(row["bytes"]), float(row["gbps"]), float(row["inject"]))
            )
    for p in out:
        out[p].sort()
    return out


def params_from_measured(pts: list[tuple[int, float, float]]) -> tuple[float, float]:
    """Physical parameters (matching the experiment definitions), not a blind LS fit:
       g     = 1 / (injection rate at the smallest message)  -> message-rate roof
       Bpeak = max payload GB/s over the sweep                -> bandwidth roof
    Returns (g_us, Bpeak_GBps)."""
    g_us = 1.0 / pts[0][2]                        # smallest message = pure msg-rate regime
    bpeak = max(p[1] for p in pts)
    return g_us, bpeak


PROTO_LABEL = {"RAW": "SIMPLE", "LL": "LL", "LL64": "LL64"}
PROTO_COLOR = {"RAW": "#1f77b4", "LL": "#d62728", "LL64": "#2ca02c"}
PROTO_MARK = {"RAW": "o", "LL": "s", "LL64": "^"}


def main() -> int:
    m = np.logspace(np.log2(128), np.log2(1 << 24), 400, base=2)  # 128 B .. 16 MB

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.5, 6.4))

    # ---------------------------------------------------------------- LEFT panel
    # LogGP streaming S-curves for a family of message-rate gaps g, plus the
    # single-message Hockney baseline, all sharing the B_inf roof.
    axL.axhline(B_INF, color="0.35", ls="--", lw=1.2)
    axL.text(150, B_INF * 1.03, f"bandwidth roof  B\u221e = {B_INF:g} GB/s",
             color="0.3", fontsize=9, va="bottom")

    # Measured aggregate rates -> g curves (solid).
    cmap = plt.cm.viridis(np.linspace(0.05, 0.85, len(R_AGG)))
    for (cu, r), c in zip(R_AGG.items(), cmap):
        g_us = 1.0 / r
        axL.plot(m, bw_loggp(m, g_us), color=c, lw=2.0,
                 label=f"measured {cu:>3d} CU  (R={r:g} Mmsg/s, g={g_us*1000:.0f} ns)")

    # Hypothetical faster / slower message rates (dashed).
    for r, style in [(200.0, ":"), (0.30, ":")]:
        g_us = 1.0 / r
        axL.plot(m, bw_loggp(m, g_us), color="0.25", lw=1.6, ls=style,
                 label=f"hypothetical    (R={r:g} Mmsg/s, g={g_us*1000:.0f} ns)")

    # Single-message Hockney baseline (no pipelining): alpha = L.
    axL.plot(m, bw_hockney(m, L_US), color="crimson", lw=2.2, ls="-.",
             label=f"Hockney single msg (\u03b1=L={L_US:g} \u00b5s, rounded knee)")

    _style_axes(axL, "LogGP streaming BW vs message size, swept message-rate g\n"
                     "(each curve BW = m / max(g, m/B\u221e); Hockney single-msg overlaid)")
    axL.legend(fontsize=7.7, loc="upper left", framealpha=0.92)

    # --------------------------------------------------------------- RIGHT panel
    # Validation: fit (g, Bpeak) per protocol to the measured windowed-ring curve.
    axR.axhline(B_INF, color="0.35", ls="--", lw=1.2)
    axR.text(150, B_INF * 1.03, f"raw XGMI roof  {B_INF:g} GB/s",
             color="0.3", fontsize=9, va="bottom")

    measured = load_measured()
    print("\nPer-protocol LogGP roofline from measured windowed-ring curve "
          "(g = 1/inject@min size, Bpeak = max GB/s):")
    print(f"  {'proto':>7} {'g (ns)':>8} {'R=1/g (Mmsg/s)':>15} {'Bpeak (GB/s)':>13} "
          f"{'m_half (B)':>11}")
    for proto, pts in measured.items():
        if len(pts) < 3:
            continue
        g_us, bpeak = params_from_measured(pts)
        g_pb = 1.0 / (bpeak * 1000.0)
        m_half = g_us / g_pb                       # size where g == G*m (roofline knee)
        color = PROTO_COLOR.get(proto, "0.4")
        # measured points
        axR.plot([p[0] for p in pts], [p[1] for p in pts], PROTO_MARK.get(proto, "o"),
                 ms=6, color=color, label=f"{PROTO_LABEL.get(proto, proto)} measured")
        # LogGP roofline model with the two measured parameters
        axR.plot(m, bw_loggp(m, g_us, g_pb), color=color, lw=1.8, alpha=0.9,
                 label=f"{PROTO_LABEL.get(proto, proto)} model  "
                       f"(g={g_us*1000:.0f} ns, B={bpeak:.0f} GB/s)")
        print(f"  {PROTO_LABEL.get(proto, proto):>7} {g_us*1000:>8.1f} {1/g_us:>15.2f} "
              f"{bpeak:>13.1f} {m_half:>11.0f}")

    _style_axes(axR, "Model validation vs measured windowed ring\n"
                     "(WINDOW=256 >> BDP, 16 CU; points measured, lines fitted)")
    axR.legend(fontsize=8, loc="upper left", framealpha=0.92)

    fig.tight_layout()
    out = HERE / "loggp_model.png"
    fig.savefig(out, dpi=150)
    print(f"\nWrote {out}")
    return 0


def _style_axes(ax, title: str):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(0.05, B_INF * 1.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))
    ticks = [1 << e for e in range(8, 25, 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])
    ax.set_xlabel("message size")
    ax.set_ylabel("effective payload bandwidth (GB/s)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, which="both", ls=":", alpha=0.4)


if __name__ == "__main__":
    raise SystemExit(main())
