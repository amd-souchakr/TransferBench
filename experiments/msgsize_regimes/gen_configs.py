#!/usr/bin/env python3
"""Configs for the large-message regime of the message-size regime map.

Reproduces the a2a_interference D2D matrix and adds a host-staged PCIe relay
(D2H + H2D per GPU) so we can sweep the *relay lane size* while the xGMI
all-to-all D2D mesh is saturated, and ask: at what message size does the DMA
host relay become an *additive* egress lane (xGMI preserved, extra BW gained)?

Three configs, all single test lines (all transfers concurrent), all DMA/SDMA:
  - a2a_d2d           : baseline full 8x8 all-to-all D2D over xGMI (56 lanes)
  - a2a_d2d_plus_relay: + 1 D2H + 1 H2D per GPU (equal streams)
  - a2a_d2d_relay_d2hfav: + 2 D2H + 1 H2D per GPU (over-provision send/D2H)

Relay staging uses 'P' (pinned host closest to executor GPU) => NUMA-local
(GPUs 0-3 -> NUMA0, GPUs 4-7 -> NUMA1).
"""
import os

NGPU = 8
OUT = os.path.dirname(os.path.abspath(__file__))


def d2d():
    return [(f"G{i}", i, f"G{j}") for i in range(NGPU) for j in range(NGPU) if i != j]


def d2h(per_gpu=1):
    return [(f"G{i}", i, f"P{i}") for i in range(NGPU) for _ in range(per_gpu)]


def h2d(per_gpu=1):
    return [(f"P{i}", i, f"G{i}") for i in range(NGPU) for _ in range(per_gpu)]


def fmt(transfers):
    trips = " ".join(f"({s}->D{e}->{d})" for (s, e, d) in transfers)
    return f"{len(transfers)} 1 {trips}"


def write(name, hdr, transfers):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(f"# {hdr}\n## {hdr}\n{fmt(transfers)}\n")
    print(f"wrote {name}: {len(transfers)} transfers")


write("a2a_d2d.cfg", "Baseline all-to-all D2D via DMA/xGMI (56 lanes)", d2d())
write("a2a_d2d_plus_relay.cfg",
      "a2a D2D + relay 1 D2H + 1 H2D per GPU (equal streams)",
      d2d() + d2h(1) + h2d(1))
write("a2a_d2d_relay_d2hfav.cfg",
      "a2a D2D + relay 2 D2H + 1 H2D per GPU (over-provision send/D2H)",
      d2d() + d2h(2) + h2d(1))
