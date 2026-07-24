# /// script
# requires-python = ">=3.9"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""
Window roofline vs message size, at a fixed large WINDOW (>> BDP), one line per protocol.

Companion to window_sweep.py.  Where that chart fixes the message size and sweeps the
ring WINDOW to expose the latency->plateau transition, this chart fixes WINDOW large
enough that the producer never stalls on credit, and sweeps the message size to show
the application-usable payload bandwidth roof of each protocol (RAW / LL / LL64) as a
function of message size.  The raw one-way `stream_roof` copy roof (no windowing, no
handshake) is overlaid for reference -- the windowed protocol roofs sit below it, the
gap being the cost of the ring handshake + wire format.

Metric = payload GB/s (delivery-elapsed) and injection Mmsg/s, single-GPU producer
wall_clock64.

Run:
    uv run experiments/window_roof/msgsize_sweep.py
    uv run experiments/window_roof/msgsize_sweep.py --replot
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

PROTOCOLS = ["RAW", "LL", "LL64"]
SIZE_EXPONENTS = list(range(8, 21))            # 2^8 (256B) .. 2^20 (1MB)
WINDOW = 256                                   # fixed, >> BDP so credit never limits

NUM_SUB_EXECS = 16
BLOCKSIZE = 256
NUM_MESSAGES = 8000
NUM_WARMUPS = 1000
NUM_ITERATIONS = 5

# Raw one-way stream roof (plain copy kernel) from the companion experiment, GB/s.
STREAM_CSV = REPO_ROOT / "experiments" / "stream_roof" / "results.csv"
STREAM_KERNEL_PREFIX = "gfx_copy (N=1"
RAW_STREAM_ROOF = 57.0

COLORS = {"RAW": "#1f77b4", "LL": "#d62728", "LL64": "#2ca02c"}
MARKERS = {"RAW": "o", "LL": "s", "LL64": "^"}
# Display labels (the preset protocol is RAW; presented as SIMPLE in plots).
PROTO_LABEL = {"RAW": "SIMPLE", "LL": "LL", "LL64": "LL64"}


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


def load_stream_roof() -> list[tuple[int, float]]:
    if not STREAM_CSV.exists():
        print(f"[WARN] {STREAM_CSV} not found; plot will omit the raw stream roof")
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
        WINDOWS=str(WINDOW),
        NUM_SUB_EXECS=str(NUM_SUB_EXECS), BLOCKSIZES=str(BLOCKSIZE),
        NUM_MESSAGES=str(NUM_MESSAGES), NUM_WARMUPS=str(NUM_WARMUPS),
        NUM_ITERATIONS=str(NUM_ITERATIONS), VALIDATE="1",
    )
    print(f"Running streamwindow msg-size sweep ({len(PROTOCOLS)} protos x "
          f"{len(sizes)} sizes, WINDOW={WINDOW}, {NUM_SUB_EXECS} CU) ...", flush=True)
    proc = subprocess.run([str(TB), "streamwindow"], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError("TransferBench streamwindow failed")
    return parse_csv(proc.stdout)


def parse_csv(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9 or parts[0] not in PROTOCOLS:
            continue
        rows.append(dict(
            proto=parts[0], bytes=int(parts[1]), window=int(parts[2]),
            inject=float(parts[5]), deliver=float(parts[6]),
            gbps=float(parts[7]), valid=parts[8],
        ))
    return rows


def main() -> int:
    if "--replot" in sys.argv:
        return replot()
    if not TB.exists():
        sys.stderr.write(f"TransferBench binary not found at {TB}\n")
        return 1

    rows = run_sweep()
    csv_path = HERE / "msgsize_sweep.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["proto", "bytes", "window", "inject",
                                          "deliver", "gbps", "valid"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {csv_path}")

    bad = [r for r in rows if r["valid"] != "PASS"]
    if bad:
        print(f"[WARN] {len(bad)} configs FAILED validation")

    print("\nPayload BW (GB/s) vs message size:")
    print(f"  {'size':>8} " + " ".join(f"{p:>8}" for p in PROTOCOLS))
    by_size = {}
    for r in rows:
        by_size.setdefault(r["bytes"], {})[r["proto"]] = r["gbps"]
    for b in sorted(by_size):
        cells = " ".join(f"{by_size[b].get(p, float('nan')):8.2f}" for p in PROTOCOLS)
        print(f"  {human_bytes(b):>8} {cells}")

    make_plot(rows, load_stream_roof())
    make_plot_noroof(rows)
    return 0


def replot() -> int:
    csv_path = HERE / "msgsize_sweep.csv"
    if not csv_path.exists():
        sys.stderr.write(f"{csv_path} not found; run without --replot first\n")
        return 1
    rows = []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            rows.append(dict(proto=row["proto"], bytes=int(row["bytes"]),
                             window=int(row["window"]), inject=float(row["inject"]),
                             deliver=float(row["deliver"]), gbps=float(row["gbps"]),
                             valid=row["valid"]))
    make_plot(rows, load_stream_roof())
    make_plot_noroof(rows)
    return 0


def make_plot_noroof(rows: list[dict]):
    """Same roofline but without the raw stream-roof overlay; protocols labelled plainly
    (RAW shown as SIMPLE)."""
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    all_bw = []

    for proto in PROTOCOLS:
        pts = sorted([(r["bytes"], r["gbps"]) for r in rows if r["proto"] == proto])
        if not pts:
            continue
        all_bw.extend(p[1] for p in pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MARKERS[proto],
                markersize=5, lw=1.9, color=COLORS[proto], label=PROTO_LABEL.get(proto, proto))

    xs_all = sorted({r["bytes"] for r in rows})
    ax.axhline(RAW_STREAM_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(xs_all[0] * 1.2, RAW_STREAM_ROOF * 1.05,
            f"raw one-way XGMI roof  ~{RAW_STREAM_ROOF:g} GB/s", color="0.3",
            fontsize=9, va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ymin = 10 ** np.floor(np.log10(max(1e-2, min(all_bw))))
    ymax = max(RAW_STREAM_ROOF, max(all_bw)) * 1.6
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g} GB/s"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    ticks = [1 << e for e in SIZE_EXPONENTS if e % 2 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])

    ax.set_xlabel("message size")
    ax.set_ylabel("application-usable payload bandwidth")
    ax.set_title("Windowed ring payload roof vs message size\n"
                 f"one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, WINDOW={WINDOW} >> BDP, "
                 f"{NUM_SUB_EXECS} CU, producer-clock timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    out = HERE / "msgsize_sweep_noroof.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


def make_plot(rows: list[dict], stream: list[tuple[int, float]]):
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    all_bw = []

    for proto in PROTOCOLS:
        pts = sorted([(r["bytes"], r["gbps"]) for r in rows if r["proto"] == proto])
        if not pts:
            continue
        all_bw.extend(p[1] for p in pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MARKERS[proto],
                markersize=5, lw=1.9, color=COLORS[proto],
                label=f"{proto} (windowed ring)")

    if stream:
        all_bw.extend(p[1] for p in stream)
        ax.plot([p[0] for p in stream], [p[1] for p in stream], marker="x", markersize=5,
                lw=2.0, color="black", label="raw stream roof (gfx_copy, no window)")

    xs_all = sorted({r["bytes"] for r in rows} | {p[0] for p in stream})
    ax.axhline(RAW_STREAM_ROOF, color="0.35", ls="--", lw=1.2)
    ax.text(xs_all[0] * 1.2, RAW_STREAM_ROOF * 1.05,
            f"raw one-way XGMI roof  ~{RAW_STREAM_ROOF:g} GB/s", color="0.3",
            fontsize=9, va="bottom")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ymin = 10 ** np.floor(np.log10(max(1e-2, min(all_bw))))
    ymax = max(RAW_STREAM_ROOF, max(all_bw)) * 1.6
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g} GB/s"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: ""))

    ticks = [1 << e for e in SIZE_EXPONENTS if e % 2 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([human_bytes(t) for t in ticks])

    ax.set_xlabel("message size")
    ax.set_ylabel("application-usable payload bandwidth")
    ax.set_title("Windowed ring payload roof vs message size\n"
                 f"one-way G{SRC_GPU}->G{DST_GPU} over XGMI (gfx950, WINDOW={WINDOW} >> BDP, "
                 f"{NUM_SUB_EXECS} CU, producer-clock timing)")
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    out = HERE / "msgsize_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")


if __name__ == "__main__":
    raise SystemExit(main())
