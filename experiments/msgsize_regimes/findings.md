# Message-size regime map for host-mediated GPU collectives — 8× MI355X (gfx950)

Date: 2026-07-30. System: 8× MI355X `gfx950`, full 1-hop xGMI mesh (56 links,
`XGMI-1`), dual-socket EPYC 9575F (GPUs 0–3 → NUMA0, 4–7 → NUMA1), PCIe Gen5 x16
to host, 16 SDMA engines/GPU.

Consolidates the two host-mediated egress paths studied in `../cpu_mediated/`,
`../a2a_interference/`, and `../a2a_multirail/` into **one message-size axis** and
answers the question directly: **does a host path help a GPU-resident collective,
and at which message sizes?** The answer is a regime map with a "dead zone" in the
middle — a host path helps at *both* ends of the size range but for *different*
reasons (latency at small, extra bandwidth at large).

## TL;DR

- **Small (≤512 B–1 KB): the CPU-BAR path helps (latency).** An 8-rank AllReduce
  built as *CPU BAR-read D2H → OMPI/UCX host shared-memory collective → CPU BAR-write
  H2D* **ties the hand-tuned persistent GPU LL kernel (~2.1–2.4 µs)** while using
  **zero GPU SEs**. It collapses above ~1 KB (single-core write-combining BAR read
  ~0.9 GB/s): 26 µs @16 KB, 1875 µs @1 MB. Not implemented in TransferBench (KCB
  prototype `mpi_mediated_coll`).
- **Medium (~1 KB – ~64 KB): no host path helps.** The persistent GPU LL kernel over
  xGMI owns both latency and bandwidth; the CPU-BAR path is already bandwidth-dead and
  the DMA relay's two-hop host route buys nothing in absolute terms yet.
- **Large (bulk, ≥ ~256 KB–1 MB): the DMA relay helps (bandwidth).** A host-staged
  PCIe relay on the SDMA copy engines is an **additive egress lane** on top of a
  saturated 8×8 xGMI all-to-all: additivity **peaks ~1.25× at 1–4 MB** and settles
  **~1.17× at 256 MB**, with xGMI preserved (kept ≥ 0.97). Fully reproducible in
  stock TransferBench (no source changes).
- **The two wins are on the anti-diagonal of a `mechanism × regime` matrix** (CPU-core
  loads vs DMA engines) × (latency vs bandwidth). Same "D2H" label, opposite verdict.

## New data collected here (2026-07-30)

### 1. Small/medium regime — AllReduce latency vs size (8 ranks)

`mpi_mediated_coll --mode cpu` (CPU-BAR path) vs `kcb -c ar_ll` (persistent GPU LL):

| bytes | CPU-BAR (µs) | GPU LL (µs) | winner |
|---|---|---|---|
| 64   | **2.23** | 2.44 | CPU-BAR |
| 128  | **2.31** | 2.57 | CPU-BAR |
| 256  | 2.35 | **2.33** | tie |
| 512  | 2.45 | **2.42** | tie |
| 1024 | 4.02 | **3.54** | GPU |
| 2048 | 5.48 | **3.56** | GPU |
| 4096 | 8.35 | **3.55** | GPU |
| 8192 | 14.9 | **3.57** | GPU |
| 16384 | 26.4 | **3.64** | GPU |
| 65536 | 103 | **7.62** | GPU |
| 262144 | 464 | **31.0** | GPU |
| 1048576 | 1875 | **122** | GPU |

Crossover at ~512 B–1 KB. Below it the CPU-BAR path ties the GPU kernel while freeing
all GPU SEs; above it the GPU kernel dominates and the CPU-BAR path scales linearly
with size at the ~0.9 GB/s BAR-read ceiling.

### 2. Large regime — DMA relay additivity vs message size (per-lane GPU-timed)

Full 8×8 xGMI all-to-all D2D (56 lanes) + 1 D2H + 1 H2D relay lane per GPU, sweeping
the relay lane size. Per-lane GPU-timed BW (immune to TransferBench's per-iteration
barrier artifact). `addtv = (D2D_relay + relay)/D2D_base`, `kept = D2D_relay/D2D_base`:

| bytes | D2D base | D2D +relay | xGMI kept | relay added | additivity | send/GPU |
|---|---|---|---|---|---|---|
| 16 KiB | 109 | 109 | 1.005 | 17 | 1.16 | 1.1 |
| 64 KiB | 419 | 420 | 1.003 | 63 | 1.16 | 4.0 |
| 256 KiB | 1308 | 1312 | 1.003 | 208 | 1.16 | 13.0 |
| 1 MiB | 2273 | 2305 | 1.014 | 481 | **1.23** | 29.9 |
| 4 MiB | 2681 | 2680 | 1.000 | 717 | **1.27** | 44.4 |
| 16 MiB | 3112 | 3081 | 0.990 | 766 | 1.24 | 46.6 |
| 64 MiB | 3232 | 3132 | 0.969 | 625 | 1.16 | 40.0 |
| 256 MiB | 3275 | 3248 | 0.992 | 581 | 1.17 | 37.3 |

The 2:1 D2H-favoured variant pushes per-GPU send to **~84 GB/s at 4 MiB** (vs 44 for
1:1), confirming the "over-provision the send/D2H direction" tuning. Additivity is
*highest at 1–4 MiB* because there the xGMI per-lane BW has not yet saturated the
plateau, so the relay's fixed ~45 GB/s/GPU is proportionally largest — the same
"relay helps most when xGMI is underutilized" mechanism as the small-group scaling law.

### 3. Scaling law (from `../a2a_multirail`)

Relative relay value ≈ `1 + BW_relay_send / ((N−1)·BW_d2d_lane)` because each GPU has
(N−1) xGMI links but only 1 PCIe root. Measured completion speedup: **2 GPU 1.82× ·
4 GPU 1.13× · 8 GPU ~1.05×**; instantaneous additive-throughput ratio 1.83/1.28/1.09×.
See `scaling_law.png` — measured points track the structural model band.

## Figures

- `regime_map.png` — the headline two-panel figure (latency regime + bandwidth regime).
- `scaling_law.png` — relay value vs GPU count against the (N−1)-links model.

## Reproduce

```
# Large regime (TransferBench, no source changes):
bash sweep_relay.sh && python3 parse_relay.py && python3 plot_regime_map.py

# Small/medium regime (KCB prototype in ../../../kernel-collective-bench):
# CPU-BAR path needs the custom OMPI v5 + ROCm-aware UCX:
export OMPI=/home/souchakr/dev/openmpi/install
env PATH=$OMPI/bin:/opt/rocm/bin:$PATH \
    LD_LIBRARY_PATH=$OMPI/lib:/home/souchakr/dev/ucx/install/lib:/opt/rocm/lib \
    mpirun -np 8 scripts/mpi_mediated_coll -c ar --mode cpu -i 2000 -w 400 -min 64 -max 1048576
# Persistent GPU LL baseline needs the SYSTEM OMPI 4.1.2 (kcb links libmpi_cxx):
env -u LD_LIBRARY_PATH PATH=/opt/rocm/bin:/usr/bin:/bin LD_LIBRARY_PATH=/opt/rocm/lib \
    build/kcb -c ar_ll -r 8 -i 5000 -w 1000 -min 64 -max 1048576
python3 plot_scaling_law.py
```

## Notes / caveats

- The two regimes use *different metrics* (collective latency vs a2a aggregate BW);
  the regime map is a **map of which transport wins per size**, not a single curve.
- Large-regime numbers use **per-lane GPU-timed** BW; the whole-test CPU-timed
  aggregate understates additivity for mixed fast/slow lanes (barrier artifact).
- Instantaneous additive-BW ≠ completion speedup: alltoall completion is gated by the
  **send (D2H) leg** wall-clock rate (~30 GB/s/GPU at 8-way). Size the offload fraction
  `f` from the wall-clock send rate, not event-timed BW (see `../a2a_multirail`).
- The persistent-GPU AllGather baseline under multi-process launch aborts on the
  system OMPI 4.1.2 here; AG persistent-kernel numbers (~1.1–2.3 µs @64 B–4 KB) are
  from `../cpu_mediated/cpu_mediated_collectives_findings.md`.
