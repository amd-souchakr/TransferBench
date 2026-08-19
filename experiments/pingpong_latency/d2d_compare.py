# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Best LL64 ping-pong BW S-curve vs TransferBench's own D2D remote-write+fence BW.

Two one-way GPU->GPU bandwidth curves over the SAME single XGMI link (G0->G1),
measured on the same box in one sitting, from 1 KB to 1 GB:

  1. D2D remote write + fence  (TransferBench's OWN reported number)
     -----------------------------------------------------------------
     The stock GFX copy kernel `-1 (G0->G0->G1 <CU> <n>)`: GPU 0 reads local
     HBM and writes into GPU 1's HBM over XGMI (a "remote write"), and the
     in-kernel timed region ends with `__threadfence_system()` (the "fence")
     that drains those remote stores to the coherence point.  Timing is the
     Transfer-row in-kernel `wall_clock64` span (USE_HIP_EVENTS=1, N=1 single
     pass, no buffer reuse) => BW = numBytes / in-kernel-time.  This is exactly
     the `stream_roof` methodology; here we take the BEST over a small CU set so
     it is a fair best-vs-best comparison.

  2. Best LL64 ping-pong BW  (the streampingpong preset)
     ---------------------------------------------------
     One logical LL64 (LL128-class) message in flight, ping-ponged A->B->A, with
     the internal 64 B lines pipelined.  Effective one-way BW = n / (RTT/2) where
     n is the application PAYLOAD (56 B / 64 B line) and RTT is A's own
     wall_clock64.  For each size we sweep launch geometry (CU x blockSize) and
     keep the best (min-RTT / max-BW) point -- the achievable "best measured"
     envelope from GEOMETRY_SWEEP.md.

What the gap means
------------------
Both are one-way, single-link, GPU-clock, launch-excluded numbers, so the gap is
apples-to-apples EXCEPT for what each methodology inherently pays:

  - The D2D copy is a raw byte mover: no wire-format overhead, no turnaround, no
    round trip -- one kernel, one direction, one fence at the end.
  - The ping-pong pays (a) LL64 wire efficiency (56/64 = 87.5%, since BW is on
    PAYLOAD bytes), (b) a per-message turnaround `alpha` (fill/drain + grid
    barriers + flag round trip), amortized only at large n, and (c) a hard
    one-message-in-flight boundary.

So the plateau gap should approach the wire-efficiency ratio (~50 vs ~57 GB/s),
and the small/mid-size gap should be larger (turnaround `alpha` dominates the
ping-pong RTT there, while the copy pays only a single ~1.5 us fence).

Run:
    uv run experiments/pingpong_latency/d2d_compare.py
    uv run experiments/pingpong_latency/d2d_compare.py --replot
"""

from __future__ import annotations

import csv
import os
import re
import statistics
import subprocess
import sys
import time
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

# Message sizes: powers of two, 1 KB (2^10) .. 1 GB (2^30).
SIZE_EXPONENTS = list(range(10, 31))          # 21 sizes

# --- D2D remote-write copy (stock GFX copy kernel) ---------------------------
D2D_CUS = [8, 16, 32]        # take the BEST plateau over this small CU set
D2D_PASSES = 7               # repeated size sweeps per process; median per size

# --- Ping-pong best-geometry envelope ----------------------------------------
# Geometry set narrows with size: large messages saturate at high CU + wide
# block (GEOMETRY_SWEEP.md), small messages sit on the flat alpha floor where a
# few CTAs win, so a fine geometry grid there is cheap and worthwhile.
def pp_geometries(n: int) -> list[tuple[int, int]]:
    if n >= (1 << 20):                                   # >= 1 MB (bandwidth-bound)
        return [(cu, 512) for cu in (16, 32, 64)]
    if n >= (16 << 10):                                  # 16 KB .. 1 MB (the knee)
        return [(cu, bs) for cu in (8, 16, 32, 64) for bs in (256, 512)]
    return [(cu, bs) for cu in (1, 2, 4, 8, 16)         # < 16 KB (latency floor)
            for bs in (128, 256, 512)]


# Timed rounds per ping-pong launch shrink as the message (and thus RTT) grows,
# so total wall time per point stays bounded; best (min) RTT is robust anyway.
def pp_timing(n: int) -> tuple[int, int, int]:          # (messages, warmups, iters)
    if n <= (64 << 10):
        return 100, 30, 3
    if n <= (1 << 20):
        return 100, 20, 2
    if n <= (16 << 20):
        return 40, 10, 2
    if n <= (128 << 20):
        return 16, 4, 2
    return 8, 3, 2


CSV_PATH = HERE / "d2d_compare.csv"
PNG_PATH = HERE / "d2d_compare.png"

# Reference roofs (measured on this gfx950 box; see experiments/stream_roof + proto_roof).
LL64_ROOF = 50.0            # LL64 one-way streaming roof (GB/s), 57 * 7/8
RAW_ROOF = 57.0             # raw one-way XGMI remote-write injection roof (GB/s)

# LL64 wire tax: each 64 B line carries 56 B payload + an 8 B inline seq flag, so
# 64/56 of the payload actually crosses the fabric.  The ping-pong BW is computed
# on PAYLOAD, but the stock D2D copy moves RAW bytes with no flag overhead; to
# compare like-for-like we also show the D2D copy DERATED by this same wire tax
# (d2d_payload = d2d_raw * 56/64), i.e. the payload BW the copy would deliver if
# it too had to inline an 8 B flag per 56 B.  The remaining gap after this
# derating is the pure protocol/turnaround cost, wire efficiency removed.
LL64_WIRE = 56.0 / 64.0     # = 0.875, payload / wire bytes


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def human_bytes(n: float) -> str:
    n = int(n)
    for unit, div in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= div:
            return f"{n / div:g}{unit}"
    return f"{n}B"


def size_arg(n: int) -> str:
    if n >= (1 << 30):
        return f"{n >> 30}G"
    if n >= (1 << 20):
        return f"{n >> 20}M"
    if n >= (1 << 10):
        return f"{n >> 10}K"
    return f"{n}"


# ----------------------------------------------------------------------------
# D2D remote-write copy sweep (stock GFX copy, in-kernel timed, N=1)
# ----------------------------------------------------------------------------
TRANSFER_RE = re.compile(
    r"Transfer\s+0\s+([0-9.]+)\s*GB/s\s+([0-9.]+)\s*ms\s+(\d+)\s*bytes"
)
ERROR_RE = re.compile(r"ERROR|MISMATCH|FAIL", re.IGNORECASE)


def run_d2d_cu(cu: int, sizes: list[int]) -> dict[int, float]:
    """One TransferBench process = D2D_PASSES repeats of the size sweep at `cu`.
    Returns {bytes: median BW}."""
    cfg = HERE / f"_d2d_cfg_{cu}.cfg"
    lines = []
    for _ in range(D2D_PASSES):
        for n in sizes:
            lines.append(f"-1 (G{SRC_GPU}->G{SRC_GPU}->G{DST_GPU} {cu} {n})")
    cfg.write_text("\n".join(lines) + "\n")

    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="0",
        USE_HIP_EVENTS="1",          # Transfer row -> in-kernel wall_clock64 (launch excluded)
        NUM_WARMUPS="3", NUM_ITERATIONS="1", NUM_SUBITERATIONS="1",
        GFX_KERNEL="1", GPU_MAX_HW_QUEUES="8",
    )
    proc = subprocess.run([str(TB), str(cfg)], env=env, capture_output=True, text=True)
    cfg.unlink(missing_ok=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"D2D copy failed (CU {cu})")

    bw = [float(m.group(1)) for m in TRANSFER_RE.finditer(proc.stdout)]
    expected = len(sizes) * D2D_PASSES
    if len(bw) != expected:
        raise RuntimeError(f"D2D parsed {len(bw)} rows, expected {expected} (CU {cu})")

    by_size: dict[int, list[float]] = {n: [] for n in sizes}
    idx = 0
    for _ in range(D2D_PASSES):
        for n in sizes:
            by_size[n].append(bw[idx])
            idx += 1
    return {n: statistics.median(v) for n, v in by_size.items()}


def run_d2d(sizes: list[int]) -> dict[int, tuple[float, int]]:
    """Best D2D BW per size over D2D_CUS. Returns {bytes: (best_gbps, best_cu)}."""
    print(f"D2D remote-write copy: {len(sizes)} sizes x {len(D2D_CUS)} CU x "
          f"{D2D_PASSES} passes ...", flush=True)
    per_cu: dict[int, dict[int, float]] = {}
    for cu in D2D_CUS:
        per_cu[cu] = run_d2d_cu(cu, sizes)
        print(f"  CU={cu:<3d} done", flush=True)
    best: dict[int, tuple[float, int]] = {}
    for n in sizes:
        cu = max(D2D_CUS, key=lambda c: per_cu[c][n])
        best[n] = (per_cu[cu][n], cu)
    return best


# ----------------------------------------------------------------------------
# Ping-pong best-geometry sweep (streampingpong, one message in flight)
# ----------------------------------------------------------------------------
def run_pp_one(n: int, cu: int, bs: int) -> tuple[int, float, str]:
    """One isolated streampingpong process. Returns (payload_bytes, gbps, valid)."""
    msgs, warm, iters = pp_timing(n)
    env = dict(os.environ)
    env.update(
        HIDE_ENV="1", SHOW_BORDERS="0", OUTPUT_TO_CSV="1",
        SRC_GPU=str(SRC_GPU), DST_GPU=str(DST_GPU),
        SIZES=size_arg(n), NUM_SUB_EXECS=str(cu), BLOCKSIZES=str(bs),
        NUM_MESSAGES=str(msgs), NUM_WARMUPS=str(warm),
        NUM_ITERATIONS=str(iters), VALIDATE="1",
    )
    proc = subprocess.run([str(TB), "streampingpong"], env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"streampingpong failed (n={n}, cu={cu}, bs={bs})")
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 8 and parts[0].isdigit():
            return int(parts[0]), float(parts[6]), parts[7]
    sys.stderr.write(proc.stdout + "\n")
    raise RuntimeError(f"no data row (n={n}, cu={cu}, bs={bs})")


def run_pp(sizes: list[int]) -> dict[int, tuple[int, float, str]]:
    """Best ping-pong BW per size over its geometry set.
    Returns {nominal_bytes: (payload_bytes, best_gbps, best_geom)}."""
    total = sum(len(pp_geometries(n)) for n in sizes)
    print(f"\nPing-pong best-geometry sweep: {len(sizes)} sizes, {total} isolated "
          f"runs ...", flush=True)
    out: dict[int, tuple[int, float, str]] = {}
    i = 0
    t0 = time.time()
    for n in sizes:
        best_gbps, best_payload, best_geom = -1.0, n, ""
        for cu, bs in pp_geometries(n):
            i += 1
            payload, gbps, valid = run_pp_one(n, cu, bs)
            if valid == "PASS" and gbps > best_gbps:
                best_gbps, best_payload, best_geom = gbps, payload, f"CU={cu},bs={bs}"
        out[n] = (best_payload, best_gbps, best_geom)
        print(f"  [{i:3d}/{total}] {human_bytes(n):>6}  best {best_gbps:7.2f} GB/s  "
              f"({best_geom})", flush=True)
    print(f"Ping-pong sweep done in {time.time() - t0:.1f}s", flush=True)
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    sizes = [1 << e for e in SIZE_EXPONENTS]
    d2d = run_d2d(sizes)
    pp = run_pp(sizes)

    rows = []
    for n in sizes:
        d2d_gbps, d2d_cu = d2d[n]
        pp_payload, pp_gbps, pp_geom = pp[n]
        d2d_adj = d2d_gbps * LL64_WIRE
        gap_ratio = d2d_gbps / pp_gbps if pp_gbps > 0 else float("nan")
        gap_adj = d2d_adj / pp_gbps if pp_gbps > 0 else float("nan")
        rows.append(dict(
            nominal_bytes=n,
            d2d_gbps=round(d2d_gbps, 3), d2d_cu=d2d_cu,
            d2d_adj_gbps=round(d2d_adj, 3),
            pp_bytes=pp_payload, pp_gbps=round(pp_gbps, 3), pp_geom=pp_geom,
            gap_ratio=round(gap_ratio, 4),
            gap_pct=round((gap_ratio - 1.0) * 100.0, 2),
            gap_adj_ratio=round(gap_adj, 4),
            gap_adj_pct=round((gap_adj - 1.0) * 100.0, 2),
        ))

    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["nominal_bytes", "d2d_gbps", "d2d_cu",
                                          "d2d_adj_gbps", "pp_bytes", "pp_gbps",
                                          "pp_geom", "gap_ratio", "gap_pct",
                                          "gap_adj_ratio", "gap_adj_pct"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {CSV_PATH}")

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
            d2d_gbps = float(row["d2d_gbps"])
            pp_gbps = float(row["pp_gbps"])
            # Derive the wire-adjusted columns if an older CSV lacks them.
            d2d_adj = float(row.get("d2d_adj_gbps") or d2d_gbps * LL64_WIRE)
            gap_adj = float(row.get("gap_adj_ratio")
                            or (d2d_adj / pp_gbps if pp_gbps > 0 else float("nan")))
            rows.append(dict(
                nominal_bytes=int(row["nominal_bytes"]),
                d2d_gbps=d2d_gbps, d2d_cu=int(row["d2d_cu"]),
                d2d_adj_gbps=d2d_adj,
                pp_bytes=int(row["pp_bytes"]), pp_gbps=pp_gbps,
                pp_geom=row["pp_geom"], gap_ratio=float(row["gap_ratio"]),
                gap_pct=float(row["gap_pct"]),
                gap_adj_ratio=gap_adj,
                gap_adj_pct=round((gap_adj - 1.0) * 100.0, 2),
            ))
    # Rewrite the CSV so the wire-adjusted columns are present even when replotting
    # from an older run (values are exact-derived, no benchmark re-run needed).
    with CSV_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["nominal_bytes", "d2d_gbps", "d2d_cu",
                                          "d2d_adj_gbps", "pp_bytes", "pp_gbps",
                                          "pp_geom", "gap_ratio", "gap_pct",
                                          "gap_adj_ratio", "gap_adj_pct"])
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["nominal_bytes"]):
            w.writerow(dict(
                nominal_bytes=r["nominal_bytes"], d2d_gbps=round(r["d2d_gbps"], 3),
                d2d_cu=r["d2d_cu"], d2d_adj_gbps=round(r["d2d_adj_gbps"], 3),
                pp_bytes=r["pp_bytes"], pp_gbps=round(r["pp_gbps"], 3),
                pp_geom=r["pp_geom"], gap_ratio=round(r["gap_ratio"], 4),
                gap_pct=round(r["gap_pct"], 2),
                gap_adj_ratio=round(r["gap_adj_ratio"], 4),
                gap_adj_pct=round(r["gap_adj_pct"], 2)))
    report(rows)
    make_plot(rows)
    return 0


def report(rows: list[dict]):
    print("\n  size     D2D raw   D2Dx56/64   pingpong (geom)       raw/PP  adj/PP")
    for r in sorted(rows, key=lambda x: x["nominal_bytes"]):
        print(f"  {human_bytes(r['nominal_bytes']):>6}   "
              f"{r['d2d_gbps']:7.2f}  {r['d2d_adj_gbps']:7.2f}   "
              f"{r['pp_gbps']:7.2f} ({r['pp_geom']:>11})   "
              f"{r['gap_ratio']:5.2f}x  {r['gap_adj_ratio']:5.2f}x")

    tail = [r for r in rows if r["nominal_bytes"] >= (64 << 20)]
    if tail:
        pd = statistics.mean(r["d2d_gbps"] for r in tail)
        pa = statistics.mean(r["d2d_adj_gbps"] for r in tail)
        pp = statistics.mean(r["pp_gbps"] for r in tail)
        print(f"\n  Plateau (>=64MB):")
        print(f"    D2D raw          ~{pd:.1f} GB/s  -> raw/PP {pd/pp:.2f}x "
              f"({(pd/pp - 1)*100:+.1f}%)")
        print(f"    D2D x56/64 (adj) ~{pa:.1f} GB/s  -> adj/PP {pa/pp:.2f}x "
              f"({(pa/pp - 1)*100:+.1f}%)")
        print(f"    ping-pong        ~{pp:.1f} GB/s")


def make_plot(rows: list[dict]):
    rows = sorted(rows, key=lambda x: x["nominal_bytes"])
    n = np.array([r["nominal_bytes"] for r in rows], dtype=float)
    d2d = np.array([r["d2d_gbps"] for r in rows], dtype=float)
    d2d_adj = np.array([r["d2d_adj_gbps"] for r in rows], dtype=float)
    pp = np.array([r["pp_gbps"] for r in rows], dtype=float)
    ratio = np.array([r["gap_ratio"] for r in rows], dtype=float)
    ratio_adj = np.array([r["gap_adj_ratio"] for r in rows], dtype=float)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.8, 5.7))

    # ---- Left: the one-way BW S-curves ------------------------------------------
    axL.plot(n, d2d, marker="o", ms=5, lw=2.0, color="#1f77b4",
             label="D2D remote write + fence (raw bytes)")
    axL.plot(n, d2d_adj, marker="^", ms=5, lw=1.8, color="#9467bd", ls="--",
             label="D2D write + fence x 56/64 (LL64 wire tax)")
    axL.plot(n, pp, marker="s", ms=5, lw=2.0, color="#2ca02c",
             label="best LL64 ping-pong  n/(RTT/2)")
    axL.axhline(RAW_ROOF, color="0.5", ls=":", lw=1.1)
    axL.text(n[0], RAW_ROOF * 1.02, f"raw XGMI write roof ~{RAW_ROOF:g}",
             color="0.4", fontsize=9, va="bottom")
    axL.axhline(LL64_ROOF, color="0.5", ls="--", lw=1.0)
    axL.text(n[0], LL64_ROOF * 0.86, f"LL64 wire roof ~{LL64_ROOF:g} (57x7/8)",
             color="0.4", fontsize=9, va="top")
    axL.set_xscale("log", base=2)
    axL.set_yscale("log")
    axL.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    axL.set_xlabel("message size n")
    axL.set_ylabel("one-way bandwidth (GB/s)")
    axL.set_title("D2D copy vs best LL64 ping-pong")
    _byte_ticks(axL)
    axL.grid(True, which="both", ls=":", alpha=0.4)
    axL.legend(fontsize=9, loc="upper left", framealpha=0.9)

    # ---- Right: the gap, raw and wire-adjusted ----------------------------------
    axR.plot(n, ratio, marker="D", ms=5, lw=2.0, color="#d62728",
             label="raw D2D / ping-pong")
    axR.plot(n, ratio_adj, marker="v", ms=5, lw=2.0, color="#9467bd",
             label="wire-adjusted (D2Dx56/64) / ping-pong")
    axR.axhline(1.0, color="0.5", ls=":", lw=1.1)
    axR.text(n[0], 1.0 + 0.005, "parity (wire tax removed)", color="0.4",
             fontsize=9, va="bottom")
    axR.axhline(1.0 / LL64_WIRE, color="0.55", ls="--", lw=1.1)
    axR.text(n[-1], 1.0 / LL64_WIRE + 0.005,
             f"wire-tax floor {1.0/LL64_WIRE:.3f}x (64/56)", color="0.4",
             fontsize=9, va="bottom", ha="right")
    axR.set_xscale("log", base=2)
    axR.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}x"))
    axR.set_xlabel("message size n")
    axR.set_ylabel("bandwidth gap  (D2D / ping-pong)")
    axR.set_title("Methodology gap: before vs after LL64 wire tax")
    _byte_ticks(axR)
    axR.grid(True, which="both", ls=":", alpha=0.4)
    axR.legend(fontsize=9, loc="upper right", framealpha=0.9)

    fig.suptitle(f"One-way XGMI bandwidth: stock D2D copy vs best LL64 ping-pong "
                 f"(gfx950, G{SRC_GPU}->G{DST_GPU}, GPU-clock, launch-excluded)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PNG_PATH, dpi=150)
    print(f"Wrote {PNG_PATH}")


def _byte_ticks(ax):
    ticks = [1 << e for e in SIZE_EXPONENTS if e % 3 == 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])


if __name__ == "__main__":
    raise SystemExit(main())
