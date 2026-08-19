# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
#   "scipy>=1.10",
# ]
# ///
"""
Hockney + BDP-fill model of the D2D-copy vs LL64-ping-pong bandwidth gap.

Reads d2d_compare.csv (produced by d2d_compare.py) and fits a per-methodology
completion-time model that EXPLAINS the measured gap while PRESERVING the two
physical constants each curve is built from:

    alpha  = the irreducible latency floor  (fence / flag / timestamp / one fabric
             fill)  -- fixed from the tiny-n measured floor, NOT free-fit.
    beta   = 1 / B_inf                        -- fixed from the measured plateau
             roof (57 GB/s copy, 50 GB/s LL64 payload), i.e. wire efficiency.

Why plain Hockney is not enough
-------------------------------
The Hockney (a.k.a. postal / LogP-lite) model

    T(n) = alpha + beta * n            =>  BW(n) = B_inf / (1 + n_half/n),
                                            n_half = alpha/beta = alpha * B_inf

is a *two-parameter* curve.  Its half-power point n_half is FORCED to equal the
bandwidth-delay product implied by alpha alone, and the ratio of two such curves
(the gap) is necessarily MONOTONIC -- it can only slide from alpha_pp/alpha_copy
at n->0 to beta_pp/beta_copy (the wire tax) at n->inf.  But the MEASURED gap is
non-monotonic: ~1.15x at <=4 KB, a bump to ~1.5x in the 8-64 KB knee, then back
to the 1.14x wire tax.  So a third, size-dependent effect is missing.

The BDP adjustment
------------------
To reach B_inf a transfer must keep the fabric bandwidth-delay product (BDP) full
of concurrent in-flight transactions.  A one-way copy fills a small BDP with a
single fence.  The ping-pong, to fill the SAME BDP, must spin up many concurrent
LL64 lines across many CUs (GEOMETRY_SWEEP.md: optimal CU rises with n, then
saturates), and the grid barriers gating each logical message cost MORE as the CU
count grows.  So the ping-pong's effective turnaround latency RAMPS UP across the
knee as it fills the BDP, then flattens once the BDP is saturated (~16-32 CU) and
beta*n takes over.  We model this ramp as an extra latency term:

    T(n) = alpha + beta * n  +  delta * (1 - exp(-n / kappa))
           [ preserved Hockney ]   [   BDP concurrency-fill  ]

    delta  [us]    = amplitude of the fill latency (barrier spin-up to fill BDP).
                     ~0 for the copy (one fence); ~0.7 us for the ping-pong.
    kappa  [bytes] = the fill scale ~ the fabric BDP (bytes that must be in flight
                     to saturate); the ramp is complete for n >> kappa.

delta and kappa are the ONLY free parameters (alpha, beta are pinned to the
measurements).  Because delta*(1-exp) is a *bounded* term that switches on across
the knee and saturates, it is distinguishable from alpha (which is on at n=0) and
from beta*n (which never saturates) -- so it adds the non-monotonic bump to the
gap without perturbing the preserved alpha (tiny-n floor) or beta (plateau).

Run:
    uv run experiments/pingpong_latency/hockney_bdp.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "d2d_compare.csv"
PNG_PATH = HERE / "hockney_bdp.png"

PLATEAU_MIN = 256 << 20          # sizes >= this define B_inf (the preserved beta)
FLOOR_MAX = 4 << 10              # sizes <= this define alpha (the preserved floor)
LL64_WIRE = 56.0 / 64.0


def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def load() -> list[dict]:
    if not CSV_PATH.exists():
        sys.stderr.write(f"{CSV_PATH} not found; run d2d_compare.py first\n")
        raise SystemExit(1)
    rows = []
    with CSV_PATH.open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(
                nominal=int(r["nominal_bytes"]),
                d2d=float(r["d2d_gbps"]),
                pp_bytes=int(r["pp_bytes"]),
                pp=float(r["pp_gbps"]),
            ))
    return sorted(rows, key=lambda x: x["nominal"])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def t_model(n, alpha, beta, delta, kappa):
    """One-way completion time (us).  alpha [us], beta [us/byte]."""
    return alpha + beta * n + delta * (1.0 - np.exp(-n / kappa))


def preserve_alpha_beta(n, bw, bytes_):
    """Pin beta from the plateau roof and alpha from the tiny-n floor (both from
    the data, not fit).  Returns (alpha_us, beta_us_per_byte, B_inf_GBps)."""
    t_us = bytes_ / (bw * 1e3)                       # us
    b_inf = np.mean(bw[n >= PLATEAU_MIN])            # GB/s
    beta = 1.0 / (b_inf * 1e3)                       # us/byte
    floor = t_us[n <= FLOOR_MAX] - beta * bytes_[n <= FLOOR_MAX]
    alpha = float(np.median(floor))                  # us
    return alpha, beta, b_inf


def _rms(n, bw, bytes_, alpha, beta, delta, kappa):
    """RMS of the log-BW residual (%) for a given parameter set."""
    t = t_model(n, alpha, beta, delta, kappa)
    resid = (n / (t * 1e3)) / bw - 1.0
    return float(np.sqrt(np.mean(resid**2)) * 100.0)


def fit_bdp(n, bw, bytes_, alpha, beta):
    """Fit (delta, kappa) with alpha, beta FIXED, minimizing log-BW residual."""
    t_meas = bytes_ / (bw * 1e3)

    def logbw(nn, delta, kappa):
        t = t_model(nn, alpha, beta, delta, kappa)
        return np.log(nn / (t * 1e3))               # log GB/s

    y = np.log(bw)
    p0 = (0.5, 8_000.0)
    bounds = ([0.0, 256.0], [10.0, 5e7])
    (delta, kappa), _ = curve_fit(logbw, n, y, p0=p0, bounds=bounds, maxfev=20000)
    # RMS of the log-BW residual, in %.
    resid = np.exp(logbw(n, delta, kappa) - y) - 1.0
    rms_pct = float(np.sqrt(np.mean(resid**2)) * 100.0)
    return delta, kappa, rms_pct


def main() -> int:
    rows = load()
    n = np.array([r["nominal"] for r in rows], dtype=float)
    d2d = np.array([r["d2d"] for r in rows], dtype=float)
    pp = np.array([r["pp"] for r in rows], dtype=float)
    ppn = np.array([r["pp_bytes"] for r in rows], dtype=float)

    a_c, b_c, Binf_c = preserve_alpha_beta(n, d2d, n)
    a_p, b_p, Binf_p = preserve_alpha_beta(n, pp, ppn)
    # The copy is a fire-and-forget one-way write: a single end-of-kernel fence
    # fills its (small) BDP, so it is PURE Hockney (delta_copy = 0).  Its only
    # deviation is a mid-band cache-eviction DIP (a dip-and-recover, not a ramp;
    # see stream_roof/EXPERIMENT_LOG.md 4.3), which we report as a residual rather
    # than absorb into the ramp term.  The ping-pong must spin up many concurrent
    # CUs to fill the SAME BDP, so it gets the fitted (delta, kappa) ramp.
    d_c, k_c, rms_c = 0.0, 1.0, _rms(n, d2d, n, a_c, b_c, 0.0, 1.0)
    d_p, k_p, rms_p = fit_bdp(n, pp, ppn, a_p, b_p)

    print("Preserved constants (pinned from data, NOT fit):")
    print(f"  D2D copy : alpha={a_c:.3f} us  beta={b_c:.3e} us/B  "
          f"B_inf={Binf_c:.2f} GB/s   n_half=alpha/beta={a_c/b_c/1024:.1f} KB")
    print(f"  ping-pong: alpha={a_p:.3f} us  beta={b_p:.3e} us/B  "
          f"B_inf={Binf_p:.2f} GB/s   n_half=alpha/beta={a_p/b_p/1024:.1f} KB")
    print("\nBDP concurrency-fill term:")
    print(f"  D2D copy : delta={d_c:.3f} us (pinned 0, pure Hockney)  "
          f"(Hockney RMS {rms_c:.1f}%)")
    print(f"  ping-pong: delta={d_p:.3f} us  kappa={human_bytes(k_p)}  "
          f"(fit RMS {rms_p:.1f}%)")
    print(f"\n  wire tax beta_pp/beta_copy = {b_p/b_c:.3f}x  (64/56 = {64/56:.3f})")

    # Copy mid-band cache-eviction dip: measured vs its own pure-Hockney model.
    mid = (n >= (1 << 20)) & (n <= (16 << 20))
    hock_c = n[mid] / ((a_c + b_c * n[mid]) * 1e3)
    dip = np.mean(d2d[mid] / hock_c - 1.0) * 100.0
    print(f"  copy mid-band (1-16MB) cache dip vs pure Hockney: {dip:+.1f}% "
          f"(a copy artifact; the pp uncached FIFO avoids it)")

    # -- model predictions on a dense grid --------------------------------------
    ng = np.logspace(np.log10(n[0]), np.log10(n[-1]), 400)
    bw_c = ng / (t_model(ng, a_c, b_c, d_c, k_c) * 1e3)
    bw_p = ng / (t_model(ng, a_p, b_p, d_p, k_p) * 1e3)
    gap_model = t_model(ng, a_p, b_p, d_p, k_p) / t_model(ng, a_c, b_c, d_c, k_c)
    # Plain Hockney (delta=0) gap, to show what the BDP term adds.
    gap_hock = ((a_p + b_p * ng) / (a_c + b_c * ng))

    gap_meas = d2d / pp
    gap_meas_adj = gap_meas * LL64_WIRE

    _plot(n, d2d, pp, ng, bw_c, bw_p, gap_meas, gap_meas_adj,
          gap_model, gap_hock, (a_c, b_c, d_c, k_c), (a_p, b_p, d_p, k_p),
          Binf_c, Binf_p)
    return 0


def _plot(n, d2d, pp, ng, bw_c, bw_p, gap_meas, gap_meas_adj,
          gap_model, gap_hock, cparm, pparm, Binf_c, Binf_p):
    a_c, b_c, d_c, k_c = cparm
    a_p, b_p, d_p, k_p = pparm
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.8, 5.7))

    # ---- Left: BW data + model + plain-Hockney (delta=0) ----------------------
    axL.plot(n, d2d, "o", ms=5, color="#1f77b4", label="D2D copy (measured)")
    axL.plot(ng, bw_c, "-", lw=1.8, color="#1f77b4",
             label=f"copy model  a={a_c:.2f}us (pure Hockney, d=0)")
    axL.plot(n, pp, "s", ms=5, color="#2ca02c", label="ping-pong (measured)")
    axL.plot(ng, bw_p, "-", lw=1.8, color="#2ca02c",
             label=f"pp model  a={a_p:.2f}us d={d_p:.2f}us k={human_bytes(k_p)}")
    # plain Hockney (no BDP term) for the ping-pong, dashed, to show the deficit.
    bw_p_hock = ng / ((a_p + b_p * ng) * 1e3)
    axL.plot(ng, bw_p_hock, "--", lw=1.3, color="#888800",
             label="pp plain Hockney (delta=0)")
    axL.axhline(Binf_c, color="0.6", ls=":", lw=1.0)
    axL.axhline(Binf_p, color="0.6", ls=":", lw=1.0)
    axL.set_xscale("log", base=2)
    axL.set_yscale("log")
    axL.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    axL.set_xlabel("message size n")
    axL.set_ylabel("one-way bandwidth (GB/s)")
    axL.set_title("Hockney + BDP-fill model vs measured BW")
    _byte_ticks(axL, n)
    axL.grid(True, which="both", ls=":", alpha=0.4)
    axL.legend(fontsize=8, loc="upper left", framealpha=0.9)

    # ---- Right: the gap, measured vs model vs plain Hockney --------------------
    axR.plot(n, gap_meas, "D", ms=5, color="#d62728", label="raw gap (measured)")
    axR.plot(ng, gap_model, "-", lw=2.0, color="#d62728",
             label="raw gap: Hockney + BDP model")
    axR.plot(ng, gap_hock, "--", lw=1.5, color="#ff9896",
             label="raw gap: plain Hockney (no BDP)")
    axR.plot(n, gap_meas_adj, "v", ms=5, color="#9467bd",
             label="wire-adjusted gap (measured)")
    axR.plot(ng, gap_model * LL64_WIRE, "-", lw=1.6, color="#9467bd",
             label="wire-adjusted gap: model")
    axR.axhline(1.0, color="0.5", ls=":", lw=1.0)
    axR.axhline(1.0 / LL64_WIRE, color="0.6", ls="--", lw=1.0)
    axR.text(n[-1], 1.0 / LL64_WIRE + 0.006, f"wire tax {64/56:.3f}x",
             color="0.4", fontsize=9, va="bottom", ha="right")
    axR.set_xscale("log", base=2)
    axR.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}x"))
    axR.set_xlabel("message size n")
    axR.set_ylabel("bandwidth gap  (D2D / ping-pong)")
    axR.set_title("Gap: plain Hockney is monotonic; BDP term adds the knee bump")
    _byte_ticks(axR, n)
    axR.grid(True, which="both", ls=":", alpha=0.4)
    axR.legend(fontsize=8, loc="upper right", framealpha=0.9)

    fig.suptitle("Hockney + BDP-fill model of the copy vs LL64 ping-pong gap "
                 "(alpha, beta preserved; delta, kappa fit)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG_PATH, dpi=150)
    print(f"\nWrote {PNG_PATH}")


def _byte_ticks(ax, n):
    exps = range(int(np.log2(n[0])), int(np.log2(n[-1])) + 1)
    ticks = [1 << e for e in exps if e % 3 == 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])


if __name__ == "__main__":
    raise SystemExit(main())
