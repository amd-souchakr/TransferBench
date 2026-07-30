#!/usr/bin/env python3
"""Generate TransferBench config files for the alltoall-D2D +/- D2H/H2D/D2D
interference study on 8x MI355X (gfx950, full 1-hop xGMI mesh).

Every config is a single test line (all transfers run in parallel). We use the
DMA (SDMA copy-engine) executor for every transfer so that:
  - D2D lanes ride xGMI (GPU<->GPU fabric),
  - D2H/H2D lanes ride PCIe Gen5 x16 (GPU<->host),
  - each transfer gets its own HIP stream (own SDMA queue).

Host staging uses 'P' (pinned host closest to the executor GPU) so D2H/H2D stay
NUMA-local (GPUs 0-3 -> NUMA0, GPUs 4-7 -> NUMA1).
"""
import os

NGPU = 8
OUT = os.path.dirname(os.path.abspath(__file__))


def d2d_pairs():
    """All ordered GPU pairs i->j (i!=j): the full all-to-all fan-out."""
    return [(i, j) for i in range(NGPU) for j in range(NGPU) if i != j]


def line(transfers):
    """Basic-mode line: '<N> 1 (triplet) (triplet) ...' (1 SE each)."""
    body = " ".join(f"(G{s}->D{e}->{d})".replace("Gx", "") for (s, e, d) in transfers)
    # transfers are given as (srcExpr, exeGpu, dstExpr) already-formatted
    return None


def fmt(transfers):
    trips = " ".join(f"({src}->D{exe}->{dst})" for (src, exe, dst) in transfers)
    return f"{len(transfers)} 1 {trips}"


def d2d_transfers():
    # src=G i, executor = i (local read), dst = G j
    return [(f"G{i}", i, f"G{j}") for (i, j) in d2d_pairs()]


def d2h_transfers(per_gpu=1):
    # G i -> pinned host closest to GPU i, executor = i
    return [(f"G{i}", i, f"P{i}") for i in range(NGPU) for _ in range(per_gpu)]


def h2d_transfers(per_gpu=1):
    return [(f"P{i}", i, f"G{i}") for i in range(NGPU) for _ in range(per_gpu)]


def d2d_interf_transfers():
    # Extra xGMI traffic: each GPU adds one more remote write to neighbour (i+1)%N
    return [(f"G{i}", i, f"G{(i + 1) % NGPU}") for i in range(NGPU)]


def write(name, header, transfers):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        f.write(f"# {header}\n")
        f.write(f"## {header}\n")
        f.write(fmt(transfers) + "\n")
    print(f"wrote {path}: {len(transfers)} transfers")


configs = {
    "a2a_d2d.cfg":
        ("Baseline: full all-to-all D2D via DMA/xGMI (56 transfers)",
         d2d_transfers()),
    "a2a_d2d_plus_d2h.cfg":
        ("All-to-all D2D + 1 D2H/GPU (PCIe egress interference)",
         d2d_transfers() + d2h_transfers(1)),
    "a2a_d2d_plus_relay.cfg":
        ("All-to-all D2D + full CPU-mediated relay: 1 D2H + 1 H2D per GPU (equal streams)",
         d2d_transfers() + d2h_transfers(1) + h2d_transfers(1)),
    "a2a_d2d_plus_relay_d2hfav.cfg":
        ("All-to-all D2D + relay, D2H-favoured 2:1 (over-provision send/D2H streams)",
         d2d_transfers() + d2h_transfers(2) + h2d_transfers(1)),
    "a2a_d2d_plus_d2d.cfg":
        ("All-to-all D2D + extra D2D/xGMI interference (1 extra remote write per GPU)",
         d2d_transfers() + d2d_interf_transfers()),
}

for name, (hdr, tf) in configs.items():
    write(name, hdr, tf)
