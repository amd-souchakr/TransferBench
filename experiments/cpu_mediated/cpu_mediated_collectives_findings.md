# CPU-mediated vs. persistent-kernel vs. per-call collectives — 8× MI355X (gfx950)

Prototype investigation (quick discovery, not production). Compares three ways to
run small-message (64B–4KB) AllReduce / AllGather on 8× MI355X over the FC xGMI
mesh, and measures the CPU↔VRAM primitives that decide what is even possible.

- **System:** 8× MI355X `gfx950`, all-to-all xGMI (1 hop, weight 15), single node.
  Dual-socket EPYC 9575F: GPUs 0–3 → NUMA0, GPUs 4–7 → NUMA1.
- **Date:** 2026-07-29. **Data pattern / verify:** identical to KCB (`rank*17+i`),
  all runs verified `OK` bitwise-vs-expected.
- **Code:** `src/cpu_mediated_bench.cpp` (standalone, no MPI); micro-probes in
  `scripts/probe_cpu_vram*.cpp`, `scripts/probe_launch.cpp`.

## TL;DR

1. **The persistent GPU LL kernel (KCB) wins end-to-end**, every size:
   **AR ~2.3–3.5 µs, AG ~1.1–2.3 µs**. Nothing CPU-mediated beats it when the
   data legitimately starts and ends in VRAM.
2. **Per-call kernel relaunch (the NCCL/RCCL model) is the dominant cost**, not the
   algorithm: a *trivial* one-shot kernel launched per call costs **~10 µs floor**
   (single GPU) and **~24–27 µs** for an 8-GPU host-coordinated collective — i.e.
   **~7–12× slower than the identical work done in a persistent kernel.** The single
   most important lever for small-message latency is *not relaunching per call.*
3. **CPU↔VRAM is wildly asymmetric on this box** (measured):
   - CPU→VRAM streaming store (`MOVNTDQ`): **~250 ns, flat** across 64B–4KB. Cheap.
   - CPU←VRAM read (scalar *or* `MOVNTDQA`): **~1 µs per cache line and worse.** Lethal.
   - CPU←pinned-host DRAM: **~40 GB/s.** Cheap.
   So the `cpu_mediated_d2d_copy.md` "register relay" **H2D leg (writes) is excellent
   but its D2H leg (CPU reading VRAM) is not viable here** — a key correction for this
   hardware. Any CPU-mediated collective must keep the CPU off the VRAM-read path.
4. **The CPU write path is genuinely fast**: if inputs are already host-visible, a CPU
   that reduces in DRAM and streams results to all 8 GPUs (`cpu-hostinput`) hits
   **1.6 µs @64B AR — faster than the GPU kernel.** The entire penalty of realistic
   CPU mediation is *getting data off the GPUs*, which needs a GPU push + a fabric
   round-trip.

## Measured comparison

### AllReduce (8 ranks, fp32 sum, avg µs)

| bytes | KCB `staged-split` (persistent GPU) | `cpu-hostinput` (CPU floor) | `cpu-mediated` (realistic) | `relaunch` (NCCL-like) |
|---|---|---|---|---|
| 64   | **2.31** | 1.60 | 6.15 | 27.20 |
| 128  | **2.39** | 1.61 | 6.40 | 27.13 |
| 256  | **2.52** | 1.62 | 6.70 | 27.11 |
| 512  | **2.46** | 1.61 | 7.22 | 27.09 |
| 1024 | **3.51** | 1.70 | 8.78 | 26.96 |
| 2048 | **3.51** | 2.17 | 12.76 | 27.06 |
| 4096 | **3.54** | 3.00 | 21.59 | 26.99 |

### AllGather (8 ranks, avg µs)

| bytes | KCB `noack` (persistent GPU) | `cpu-hostinput` (CPU floor) | `cpu-mediated` (realistic) | `relaunch` (NCCL-like) |
|---|---|---|---|---|
| 64   | **1.11** | 1.67 | 6.12 | 24.41 |
| 128  | **1.13** | 1.70 | 6.20 | 24.28 |
| 256  | **1.14** | 1.84 | 6.29 | 24.21 |
| 512  | **1.18** | 2.14 | 6.92 | 24.30 |
| 1024 | **1.25** | 2.86 | 8.96 | 24.58 |
| 2048 | **1.45** | 4.20 | 12.19 | 25.45 |
| 4096 | **2.27** | 7.53 | 20.09 | 24.44 |

## Micro-primitives (the "why")

CPU↔VRAM, single op (`scripts/probe_cpu_vram2`):

| op | 64B | 256B | 1KB | 4KB |
|---|---|---|---|---|
| CPU→VRAM `MOVNTDQ` store | **224 ns** | 222 ns | 240 ns | 297 ns |
| CPU←VRAM `MOVNTDQA` load | 1154 ns | 10465 ns | 28487 ns | 4721 ns |
| CPU←VRAM scalar volatile | 8797 ns | 35180 ns | 140584 ns | 564292 ns |
| CPU←pinned-host DRAM | 1.6 ns | 6.3 ns | 25 ns | 103 ns |

Launch / round-trip floors (`scripts/probe_launch`):

| quantity | value |
|---|---|
| empty kernel launch + `hipStreamSynchronize` (1 GPU) | **10.4 µs** |
| tiny add kernel (4KB) launch + sync (1 GPU) | 11.7 µs |
| 8-GPU relaunch, single host thread (submit8+sync8) | 104 µs |
| GPU sets host flag → CPU observes (incl. launch) | 6.9 µs |

## The three prototypes (what was actually built)

All end-to-end: inputs start in each GPU's VRAM, results land in each GPU's VRAM,
verified by D2H readback. Data pattern matches KCB.

- **`cpu-mediated`** — persistent per-GPU "publish agent" kernel copies `d_send`→a
  pinned host mirror + `__threadfence_system` + release-flag; spins on a done-flag.
  One CPU reducer thread waits all 8 mirrors, reduces/gathers in host DRAM, then
  `MOVNTDQ`-streams the result **straight into every GPU's VRAM output**, then releases
  the 8 done-flags. Two serialized fabric crossings per iteration (GPU→host publish,
  CPU→VRAM writeback + completion) → the ~6 µs floor at 64B, growing with size.
- **`cpu-hostinput`** — identical CPU reduce+writeback, but inputs already sit in the
  pinned host mirrors (no GPU publish). Isolates the pure CPU cost; this is the
  best case for CPU mediation and the relevant number if a producer is already on CPU.
- **`relaunch`** — NCCL/RCCL model: a fresh one-shot GPU collective kernel (direct P2P
  reduce/gather via peer access) is launched **every iteration**, with one host thread
  per GPU and a barrier so all ranks complete a call before the next — "kcb-like with
  iteration count of 1." Dominated by launch+sync, flat vs. size.

## Analysis

- **Latency is set by how you *dispatch*, not by the algorithm.** The KCB persistent
  kernel and the `relaunch` kernel do essentially the same data movement; the 10×+ gap
  is per-call launch+sync (~10 µs) that the persistent loop amortizes to zero. This
  reproduces why NCCL/RCCL invest in CUDA/HIP-graph capture and persistent kernels.
- **CPU mediation is bottlenecked on egress, not on the CPU.** The CPU reduce+stream
  path (`cpu-hostinput`) is excellent — 1.6 µs @64B, beating the GPU AR kernel — because
  CPU→VRAM writes are posted WC stores (~250 ns) and host-DRAM reduction runs at
  ~40 GB/s. The realistic `cpu-mediated` path pays ~4.5 µs extra purely to move data
  *off* the GPUs (GPU push + flag visibility), then more as size grows.
- **The `cpu_mediated_d2d_copy.md` design is half-right for this box.** Its H2D
  (write) leg via `MOVNTDQ` is exactly the fast primitive we exploit. Its D2H leg
  (CPU reading VRAM via `MOVNTDQA`) is **not** viable here: reads are ~1 µs/line and
  scale terribly, so a CPU that *pulls* from VRAM is a non-starter for latency. The
  mapping behaves uncached-read / write-combined-write, not WC-readable.
- **NUMA:** the single reducer streams to GPUs on both sockets; ~half the writebacks
  cross the socket. A 2-reducer design (one thread pinned per NUMA node, each owning
  its 4 GPUs) is the obvious next optimization but won't change the qualitative result.

## Recommendations

1. **For pure small-message AR/AG on 8× MI355X, keep the persistent GPU LL kernels**
   (`--ar-ll-mode staged-split`, `--ag-ll-mode noack`). They are the latency winners and
   nothing CPU-mediated beats them end-to-end.
2. **Never relaunch a kernel per collective call on the latency path.** Use persistent
   kernels or graph capture; it is worth ~8–25 µs/call here.
3. **Use CPU mediation only when it changes the problem**, e.g.:
   - the reduced result must be **CPU-resident anyway** (then skip the writeback), or
   - inputs are **already host-visible** (`cpu-hostinput` regime, ~1.6–7.5 µs), or
   - you want to **offload the collective off the GPU SEs** so GPU compute overlaps —
     the CPU→VRAM writeback (~250 ns/GPU) makes the CPU a cheap "result injector."
4. **Exploit the write asymmetry, not the read.** Any CPU-in-the-loop design should
   *only push* to VRAM and *only read* host DRAM. Treat CPU←VRAM as unavailable.
5. **Next steps if pursued:** (a) 2 NUMA-pinned reducer threads; (b) LL-style packed
   publish (payload+flag in one 16B write) to cut the GPU→host visibility round-trip;
   (c) overlap publish with the GPU's producing kernel so egress is hidden.

## Update — "D2H + MPI host collective + H2D" as the critical path (OMPI/UCX)

Motivated by the observation that OMPI/UCX host-buffer collectives are excellent
on this box (`osu_allreduce` 8-rank: **0.79 µs @4B → 3.51 µs @16KB**; `osu_allgather`
0.63 → 5.18 µs) and `osu_latency -d rocm D D` (2 ranks) hits **1.3 µs ≤256B but jumps
to 7–10 µs at ≥512B**. Built `scripts/mpi_mediated_coll.cpp` and ran it on the
OMPI/UCX install to test whether bracketing the fast host collective with D2H/H2D is
a viable low-latency GPU collective. Three bracketings measured:

| mode | D2H / H2D leg |
|---|---|
| `cpu` | CPU `MOVNTDQA` read VRAM→host, `MOVNTDQ` write host→VRAM (mapped BAR alias) |
| `memcpy` | `hipMemcpy` D2H / H2D (copy engine) |
| `gpuaware` | `MPI_Allreduce`/`Allgather` directly on **device** pointers (ROCm-aware UCX) |

### AllReduce (8 ranks, avg µs) — full comparison

| bytes | KCB persistent (GPU) | **MPI-mediated `cpu`** | MPI-mediated `memcpy` | MPI `gpuaware` | prior `cpu-mediated` (GPU-push) |
|---|---|---|---|---|---|
| 64   | 2.31 | **2.13** | 29.5 | 43.6 | 6.15 |
| 128  | 2.39 | **2.22** | 29.7 | 47.6 | 6.40 |
| 256  | 2.52 | **2.27** | 29.8 | 66.2 | 6.70 |
| 512  | 2.46 | **2.30** | 29.7 | 93.3 | 7.22 |
| 1024 | **3.51** | 4.07 | 30.1 | 145.9 | 8.78 |
| 2048 | **3.51** | 5.56 | 29.9 | 244.8 | 12.76 |
| 4096 | **3.54** | 8.32 | 39.8 | 385.0 | 21.59 |

AllGather `cpu` mode: 1.99 / 2.06 / 2.12 / 2.51 / 4.17 / 6.61 / 11.60 µs (64B→4KB);
`memcpy` ~29.5 µs flat.

### The answer

**Yes — but only with the CPU BAR path, and only for small messages.** The
`cpu`-bracketed design **matches the best persistent GPU kernel at ≤512B (~2.1–2.3 µs)**
while fully offloading to the CPU, and it is ~3× better than the earlier GPU-push
`cpu-mediated` design. Critical-path decomposition at 64B AR (measured legs sum to
the observed 2.13 µs):

| leg | time | share |
|---|---|---|
| D2H — CPU `MOVNTDQA` read of VRAM | ~1.15 µs | ~54% |
| MPI_Allreduce (8 ranks, host shared-mem) | ~0.80 µs | ~38% |
| H2D — CPU `MOVNTDQ` write to VRAM | ~0.25 µs | ~12% |

Key implications:
- **`hipMemcpy` bracketing (~30 µs) and GPU-aware MPI (44–480 µs) are non-starters**
  for small messages — never put a per-call `hipMemcpy` or device-buffer MPI collective
  on the latency path here.
- **Direct CPU VRAM read beats a GPU-kernel push for D2H.** The earlier `cpu-mediated`
  prototype paid two flag round-trips (GPU→host publish + host→GPU completion, ~6 µs);
  letting the CPU read VRAM itself (no GPU kernel, no flags) plus MPI's cheap shared-mem
  barrier collapses that to ~2.1 µs. This is exactly UCX's small-message eager strategy.
- **The D2H (CPU-read) leg is the whole game** — ~54% of the path and the reason it
  explodes past ~512B (CPU VRAM reads go from ~1 µs @64B to ~10 µs @256B; the crossover
  is the same 512B knee UCX shows in `osu_latency D D`). Above ~512B the persistent GPU
  LL kernel wins decisively.

### Revised recommendation

- **≤512B:** a CPU-mediated collective built as *CPU-BAR-read D2H → host MPI collective →
  CPU-BAR-write H2D* is a legitimately competitive, GPU-SE-free alternative (~2.1 µs AR /
  ~2.0 µs AG), riding OMPI/UCX's fast shared-memory host collective. Attractive when you
  want the GPUs free for compute or the result is wanted on the host anyway.
- **>512B:** keep the persistent GPU LL kernels (`staged-split` / `noack`).
- Regardless of size, avoid per-call `hipMemcpy` and device-buffer MPI on the latency path.
- To push the `cpu` path further, attack the D2H read: NUMA-pin the reader, try
  prefetch/wider `MOVNTDQA` unrolling, or a GDR-style read; the reduce and H2D legs are
  already cheap.

## Optimizing the CPU-mediated path toward 4KB (NUMA, the D2H discontinuity, parallel reads)

Follow-up investigation into three levers: (1) correct NUMA binding of the MPI ranks,
(2) the `MOVNTDQA` D2H discontinuity, (3) hiding read latency with parallelism.
New probes: `scripts/probe_d2h_opt.cpp` (NUMA-local vs remote, MLP, prefetch, multithread),
`scripts/probe_d2h_pf.cpp` (prefetch distance/hint), `scripts/probe_d2h_small.cpp`
(over-fetch / plain-AVX). New benchmark mode `--mode cpu2` (prefetch-ahead D2H).

### 1. NUMA binding — the critical (and counter-intuitive) result

**Pack all 8 ranks on ONE socket. Do *not* affinitize each rank to its GPU's NUMA node.**
The MPI collective here is an OMPI **host shared-memory reduction**; keeping all ranks on
one socket keeps that reduction intra-socket. Splitting ranks 4/4 to match GPU affinity
(`--map-by numa`) forces the shared-memory reduction across the inter-socket Infinity
Fabric, and that penalty (~+2 µs) dwarfs the small (~1.0–1.23×) cross-socket BAR-read
penalty that ranks 4–7 then pay on their D2H leg.

AllReduce / AllGather `cpu` mode, avg µs (8 ranks):

| bytes | AR packed (1 socket) | AR split (`map-by numa`) | AG packed | AG split |
|---|---|---|---|---|
| 64   | **2.06** | 4.03 | **2.04** | 4.91 |
| 512  | **2.31** | 4.80 | **2.48** | 5.87 |
| 1024 | **3.70** | 7.04 | **4.28** | 7.69 |
| 4096 | **8.11** | 11.25 | **11.85** | 13.93 |

> **Gotcha:** Open MPI v5's *default* mapping already packs all 8 ranks onto package[0]
> (verified with `--report-bindings`), which is why the earlier numbers were good. The
> naive "fix" of adding `--map-by numa --bind-to numa` *regresses* latency ~2×. Bind with
> `--bind-to core` (default) and let all ranks sit on one socket; only spill to the second
> socket if you actually need >1 rank per physical core.

### 2. The `MOVNTDQA` D2H discontinuity — cause and cure

In a tight back-to-back read loop the CPU→VRAM `MOVNTDQA` cost is **non-monotonic**: a
"hump" at 256B–1KB, then it *drops again* at ≥2KB (single-thread, NUMA-local, ns/op):

| bytes | plain stream | +prefetchnta (d4) | over-fetch 2KB run | plain AVX (non-stream) |
|---|---|---|---|---|
| 64   | 1130  | 1035  | 2210 | 2060 |
| 256  | 10300 | 10300 | **2210** | 8290 |
| 512  | 17000 | **1730**  | **2210** | 16500 |
| 1024 | 25000 | **1850**  | **2210** | 33000 |
| 2048 | 2400  | 2540  | 2210 | 66000 |
| 4096 | 4800  | 4680  | n/a  | 132000 |

Root cause: this BAR mapping is write-combining. A read only rides the fast WC
streaming/line-fill path once a **long enough contiguous run** engages it. 64B (1 line)
is a single latency (~1 µs); ≥2KB (≥32 lines) engages streaming (~0.9 GB/s); the
256B–1KB window (4–16 lines) is stuck in between — too big for one latency, too small to
trigger streaming — so every 16B sub-read pays uncached latency. Two cures:
- **`prefetchnta` ahead** engages the fill path and fixes 512B/1KB (18→1.7 µs, 25→1.9 µs)
  but *not* 256B (only 4 lines — prefetch-ahead has nowhere to reach).
- **Over-fetching a contiguous ≥2KB run** is flat **~2.2 µs for every size** and fixes
  256B too (just discard the extra bytes). Plain non-streaming AVX loads are the *worst*
  (up to 132 µs @4KB) — streaming loads are mandatory.

**But it does not matter in the real pipeline.** End-to-end, the interleaved
`D2H → MPI → H2D` loop shows **no hump** — the plain `cpu` mode is 2.27/2.31/3.70 µs at
256B/512B/1KB. The MPI work between reads resets the WC state so each D2H starts fresh on
the streaming path. Adding prefetch (`cpu2`) is ~noise ≤1KB and *hurts* ≥2KB (11.4 vs
8.1 µs @4KB) by disturbing the streaming path. **So: no D2H code change is needed for the
MPI-mediated collective; the mitigations only matter if you ever issue back-to-back D2H
reads with no intervening work.**

### 3. Parallel reads — the right kind is instruction-level, not threads

- **ILP already hides the latency.** Independent `MOVNTDQA` (each result stored to a
  distinct host slot, no accumulator dependency — what the benchmark already does) plus
  `prefetchnta` gives the CPU enough in-flight loads; extra accumulators (`mlp4`) add
  nothing on top.
- **Thread-level parallelism is counter-productive here.** A spin-pool splitting one D2H
  across 2/4 local cores is *slower* at every relevant size — the ~2–3 µs worker-wakeup
  and shared BAR-bandwidth contention swamp the tiny transfer (64B: 1.2→3.9 µs with 2
  threads; 2KB: 2.4→25 µs). D2H (indep), NUMA-local, ns/op:

| bytes | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| 64   | 1177  | 3871  | 2036 |
| 512  | 18818 | 6345  | 10490 |
| 2048 | 2404  | 25692 | 19514 |

- **NUMA locality of the read is minor** (~1.0–1.23×): the read is BAR/xGMI-latency-bound,
  not memory-controller-bound, so a cross-socket core reads VRAM almost as fast — which is
  exactly why packing all ranks on one socket (§1) is affordable.

### 4. Bottom line for scaling to 4KB

The CPU-mediated `cpu` path is **latency-bound (~1 µs) ≤512B and throughput-bound above**:
single-core BAR read tops out at **~0.9 GB/s**, so D2H alone is ~4.8 µs at 4KB and the
full collective is 8–12 µs — while the persistent GPU LL kernel does 4KB AR in **3.5 µs**.
There is no single-core software trick that beats the BAR read bandwidth, and multi-core
reads lose to their own wakeup cost at these sizes. **Recommendation is unchanged and now
quantified:** CPU-mediated (packed on one socket, plain streaming D2H) is competitive and
GPU-SE-free **≤512B–1KB (~2.1–3.7 µs)**; **>1KB, use the persistent GPU kernel.** The one
NUMA action item is real and free: keep all MPI ranks on a single socket.

> **Deeper dive — see `d2h_cpu_read_findings.md`.** A dedicated study
> (`scripts/probe_d2h_bw.cpp`) asked whether CPU-only VRAM reads could be an *additional
> bandwidth path* alongside xGMI D2D. Key results: (1) a pointer-chase concurrency sweep
> proves the number of **outstanding CPU reads is literally 1** for scattered/dependent
> access — the "~16" seen before is only write-combining streaming depth on ≥2 KB
> contiguous runs; (2) **no allocation flag** (`Finegrained`/`Uncached`) yields a
> cacheable VRAM view on this PCIe-attached box; (3) **512-bit streaming loads are
> ~2.5–2.9× the 128-bit path** (single-core up to ~2.4 GB/s) and full-line reads defuse
> the hump; (4) aggregate CPU D2H plateaus at **~16 GB/s/socket**, below a single
> **~25.7 GB/s** xGMI D2D stream. **Verdict: discard CPU-read D2H as a bandwidth path;
> keep it only for the ≤512 B latency regime above.**

## Reproduce

```
hipcc -O3 -std=c++17 -msse4.1 -mavx --offload-arch=gfx950 -Isrc \
  src/cpu_mediated_bench.cpp -o scripts/cpu_mediated_bench
# collectives: -c ar|ag   modes: --mode cpu-mediated|cpu-hostinput|relaunch
scripts/cpu_mediated_bench -c ar --mode cpu-mediated -r 8 -i 20000 -w 2000 -min 64 -max 4096
# KCB persistent baselines:
build/kcb -c ar_ll -r 8 -i 20000 -w 2000 -min 64 -max 4096 --ar-ll-mode staged-split
mpirun -np 8 build/kcb -c ag_ll -r 8 -i 15000 -w 1500 -min 64 -max 4096 --ag-ll-mode noack
# primitives:
scripts/probe_cpu_vram2 ; scripts/probe_launch ; scripts/probe_memcpy
# MPI-mediated (needs the OMPI/UCX env):
export OMPI=/home/souchakr/dev/openmpi/install
export PATH=$OMPI/bin:/opt/rocm/bin:$PATH
export LD_LIBRARY_PATH=$OMPI/lib:/home/souchakr/dev/ucx/install/lib:/opt/rocm/lib:$LD_LIBRARY_PATH
hipcc -O3 -std=c++17 -msse4.1 -mavx --offload-arch=gfx950 -I$OMPI/include -L$OMPI/lib \
  scripts/mpi_mediated_coll.cpp -o scripts/mpi_mediated_coll -lmpi
mpirun -np 8 scripts/mpi_mediated_coll -c ar --mode cpu -i 15000 -w 1500 -min 64 -max 4096
# D2H optimization probes (NUMA-local vs remote, MLP, prefetch, multithread):
hipcc -O3 -std=c++17 -msse4.1 -mavx -mavx2 --offload-arch=gfx950 scripts/probe_d2h_opt.cpp   -o scripts/probe_d2h_opt   -lnuma -lpthread
hipcc -O3 -std=c++17 -msse4.1 -mavx -mavx2 --offload-arch=gfx950 scripts/probe_d2h_pf.cpp    -o scripts/probe_d2h_pf    -lpthread
hipcc -O3 -std=c++17 -msse4.1 -mavx -mavx2 --offload-arch=gfx950 scripts/probe_d2h_small.cpp -o scripts/probe_d2h_small -lpthread
scripts/probe_d2h_opt 0   # arg = GPU id (0-3 -> node0, 4-7 -> node1)
scripts/probe_d2h_small 0
# NUMA binding comparison (packed default vs split): add "--map-by numa --bind-to numa" to split
mpirun -np 8 --report-bindings true            # inspect default rank->core placement
```
