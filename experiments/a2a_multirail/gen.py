#!/usr/bin/env python3
"""Generate TransferBench configs for the multi-rail alltoall study on 8x MI355X.

Three families:
  1. d2d_<grp>.cfg     - full all-to-all D2D (xGMI) over a GPU subset, DMA executor.
  2. relay_<grp>.cfg   - same D2D + per-GPU host-staged relay (1 D2H + 1 H2D), DMA.
  3. h2h_<mode>_kN.cfg - CPU-executed host<->host copies (host DRAM ceiling baseline).

GPU subsets probe scaling and NUMA (0-3 -> socket0, 4-7 -> socket1):
  same2=[0,1] diff2=[0,4] same4=[0,1,2,3] diff4=[0,1,4,5] all8=[0..7]
"""
import os
OUT = os.path.dirname(os.path.abspath(__file__))

GROUPS = {
    "same2": [0, 1],
    "diff2": [0, 4],
    "same4": [0, 1, 2, 3],
    "diff4": [0, 1, 4, 5],
    "all8":  [0, 1, 2, 3, 4, 5, 6, 7],
}


def fmt(transfers, se=1):
    trips = " ".join(f"({src}->{exe}->{dst})" for (src, exe, dst) in transfers)
    return f"{len(transfers)} {se} {trips}"


def d2d(gpus):
    return [(f"G{i}", f"D{i}", f"G{j}") for i in gpus for j in gpus if i != j]


def relay(gpus, d2h_per=1, h2d_per=1):
    t = d2d(gpus)
    t += [(f"G{i}", f"D{i}", f"P{i}") for i in gpus for _ in range(d2h_per)]
    t += [(f"P{i}", f"D{i}", f"G{i}") for i in gpus for _ in range(h2d_per)]
    return t


def write(name, header, transfers, se=1):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(f"# {header}\n## {header}\n{fmt(transfers, se)}\n")
    print(f"wrote {name}: {len(transfers)} transfers (SE={se})")


for g, gpus in GROUPS.items():
    write(f"d2d_{g}.cfg", f"a2a D2D xGMI, GPUs {gpus}", d2d(gpus))
    write(f"relay_{g}.cfg", f"a2a D2D + relay (1 D2H + 1 H2D/GPU), GPUs {gpus}", relay(gpus))

# H2H host DRAM ceiling: K concurrent CPU copies, 16 threads each.
# intra = both buffers on NUMA0; cross = NUMA0<->NUMA1 (models inter-socket staging).
for K in (1, 2, 4, 8):
    intra = [(f"C0", f"C0", f"C0") for _ in range(K)]
    write(f"h2h_intra_k{K}.cfg", f"H2H intra-socket NUMA0, {K} concurrent CPU copies (16 SE)",
          [(s, "C0", d) for (s, _, d) in intra], se=16)
    # cross: alternate directions to model bidirectional inter-socket host traffic
    cross = []
    for n in range(K):
        if n % 2 == 0:
            cross.append((f"C0", f"C0", f"C1"))
        else:
            cross.append((f"C1", f"C1", f"C0"))
    write(f"h2h_cross_k{K}.cfg", f"H2H cross-socket NUMA0<->NUMA1, {K} concurrent CPU copies (16 SE)",
          cross, se=16)
