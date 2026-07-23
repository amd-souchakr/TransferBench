# Streaming Bandwidth Roof — Experiment Log & Reference

One-way GPU→GPU streaming bandwidth vs message size on an 8× AMD MI355X (gfx950)
system, measured with TransferBench. This document captures the goals, design,
methodology decisions, key results, analysis, and gotchas so the experiments can
be reproduced, trusted, and extended.

- **Hardware:** 8× MI355X (gfx950), 256 CUs / 8 XCCs / 16 SDMA engines per GPU,
  fully-connected single-hop XGMI-1 mesh, 2 CPU NUMA nodes (GPUs 0-3 → NUMA0,
  GPUs 4-7 → NUMA1).
- **Tool:** TransferBench v1.69 (`develop`), header backend `src/header/TransferBench.hpp`.
- **Scope:** 2-GPU point-to-point, GPU-executed (GFX/CU) transfers, one direction.
- **Artifacts in this directory:**
  - `stream_roof.py` — kernel/protocol comparison sweep (gfx_copy vs gfx_reduce, + sanity + cache-contrast lines).
  - `cu_sweep.py` — CU-concurrency sweep (1..64 CUs), the cleaner roofline chart.
  - `knob_sweep.py` — mem-type / kernel-knob / direction sweep (NT stores/loads, unroll, word size, fine-grained/uncached/managed dst, remote read).
  - `results.csv`, `stream_roof.png` — outputs of `stream_roof.py`.
  - `cu_sweep.csv`, `cu_sweep.png` — outputs of `cu_sweep.py`.
  - `knob_sweep.csv`, `knob_sweep_kernel.png`, `knob_sweep_path.png` — outputs of `knob_sweep.py`.

---

## 1. Goal

Measure the **steady-state streaming throughput roof** `B_stream(s)` for a one-way
GPU0→GPU1 copy: how sustained per-direction bandwidth **rises with message size
`s` and plateaus** at the XGMI fabric limit. Report:

- the **plateau** (fabric injection roof),
- the small-`s` **message-rate roof** `R_msg`,
- the shape (linear rise → knee → flat plateau) on a log-log plot,
- the effect (if any) of **concurrency** (CU count) on that curve.

Expected model: `B_stream(s) ≈ min(s · R_msg, B_fabric)`.

---

## 2. Background: what TransferBench actually implements (important context)

Before designing the experiment we explored the codebase to understand the
available "protocols" and executors. Key findings:

- **No NCCL/RCCL-style protocols exist.** There is no LL / LL64 / LL128
  low-latency protocol, and no flag-per-word packetized transport. Grep for
  `LL128|LowLatency|ping|pong|rtt|window` in `src/` returns nothing.
- **GFX transfers are plain vectorized load→store copy kernels** with a final
  `__threadfence_system()`. The "protocol"-like knobs are compile/runtime
  variants selected via env vars:
  - `GFX_KERNEL`: `0`=`GpuReduceKernel` (general MIMO), `1`=`GpuCopyKernel`
    (optimized copy-only), `-1`=auto (picks copy when eligible).
  - `GFX_TEMPORAL`: `0` none / `1` non-temporal loads / `2` NT stores / `3` both
    (via `__builtin_nontemporal_*`) — the cache-bypass / "streaming stores" knob.
  - `GFX_WORD_SIZE` (1/2/4 DWORDs → float/float2/float4), `GFX_UNROLL`,
    `GFX_WAVE_ORDER`, `GFX_BLOCK_SIZE`, `GFX_BLOCK_ORDER`, `GFX_SE_TYPE`,
    `GFX_SINGLE_TEAM`.
- **"Direct write" = remote write** = source GPU is the executor, reads local
  HBM, writes into the peer's HBM over XGMI (`G0->G0->G1`). "Remote read" =
  destination GPU is executor (`G0->G1->G1`).
- **No ping-pong / RTT / dependent-transfer mode.** Transfers within a Test run
  in parallel; you cannot serialize A→B then B→A. Only one-way latency /
  bandwidth is measurable.
- **No GFX "window size."** Window/chunk concepts (`NIC_CHUNK_BYTES`) exist only
  for the NIC/RDMA executor.

### Point-to-point link characterization (measured, for reference)

Single XGMI link between any GPU pair (256 MB copy):

| Path | Executor | GB/s |
|---|---|---|
| `G0->G0->G1` remote write, coarse | GFX 32 CU | ~57 |
| `G0->G1->G1` remote read, coarse  | GFX 32 CU | ~60 |
| `G0->D0->G1` DMA (local)          | SDMA      | ~61 |
| `G0->G0->G0` local HBM (reference) | GFX      | ~2184 |
| `GPU0<->GPU1` bidirectional (p2p preset) | GFX | ~103 (≈51.6 each way) |

**Per-direction single-link roof ≈ 57-61 GB/s; theoretical ~59 GB/s.** This is a
single point-to-point link — aggregate egress to all 7 peers is much higher.

---

## 3. Design & methodology

### 3.1 Mapping the experiment onto TransferBench

- **Message size `s`** = per-transfer `num_bytes`, one advanced-mode line
  `-1 (G0->G0->G1 <CUs> <s>)`.
- **GPU-only timing (no launch / CPU overhead)** = keep `USE_HIP_EVENTS=1` and
  read the **Transfer** row. That value is the in-kernel `wall_clock64` span
  (`startCycle` stamped at kernel entry, `stopCycle` after the copy+fence), so
  kernel launch, queue submit, and stream sync are all outside the timed region.
  Confirmed in `src/header/TransferBench.hpp` (`~:4920`, `~:5068`, `~:5506-5508`)
  and `docs/conceptual/transferbench-timing.rst` (Transfer + GFX + HIP events →
  `wall_clock64`).
- **Reported Transfer BW = `numBytes / in-kernel-time`**, so it already equals
  `B_stream(s)`; no manual normalization needed (`~:6183`).

### 3.2 The critical decision: N=1 single-pass, NOT NUM_SUBITERATIONS

The original plan proposed streaming `N` chunks back-to-back via
`NUM_SUBITERATIONS=N` (large) to amortize sync. **We rejected that after
measurement**, for two reasons:

1. **Buffer reuse → cache inflation.** Sub-iterations re-copy the *same* buffer
   `N` times. For `s` below the cache footprint the source stays in cache and
   the destination writes are absorbed/coalesced, inflating BW **3-6×** above the
   fabric roof. Measured `gfx_copy` at 4 MB: **~197-339 GB/s** with reuse vs the
   true **~57 GB/s** — the number only collapses to fabric once `s ≥ 16 MB`
   (working set exceeds cache). This directly contradicts the goal ("plateau at
   the fabric roof") and the spec's own "**no slot reuse on the hot path**"
   requirement.
2. **Large N isn't needed for clean timing.** Because we time *in-kernel*
   (`wall_clock64`), launch/sync are already excluded even at N=1. The plan's
   premise that large N is required to amortize the O(1) sync only applies to
   CPU/event timing, which we don't use.

**Conclusion: use `NUM_SUBITERATIONS=1` (single pass).** Each address is touched
exactly once → honors "no slot reuse" → every byte crosses XGMI → clean monotonic
rise → plateau at the real fabric roof.

Evidence (single-pass vs reuse), `gfx_copy`, 8 CU:

| size | N=1 (no reuse) | N=8 (reuse) |
|---|---|---|
| 256 KB | 38.7 | 154 |
| 1 MB   | 46.4 | 188 |
| 4 MB   | 48.8 | 198 |
| 16 MB  | 53.0 | 57.1 |

We keep a **capped reuse line** in `stream_roof.py` purely to visualize this
cache artifact next to the fabric roof — it is intentionally *not* the primary
measurement.

### 3.3 Driver mechanics

- One TransferBench **process per series** (per kernel, or per CU count). Each
  process runs a config file = the size sweep **repeated `PASSES` times**
  (default 11) → a single sustained session so XGMI stays clocked up, and
  `PASSES` samples per size for a **median** (robust to noise).
- Env pinned: `HIDE_ENV=1 SHOW_BORDERS=0 USE_HIP_EVENTS=1 NUM_WARMUPS=3
  NUM_ITERATIONS=1 NUM_SUBITERATIONS=1 GFX_KERNEL=1 GPU_MAX_HW_QUEUES=8`.
- Parse the human-readable `Transfer 0` rows (`SHOW_BORDERS=0` → space-separated),
  in generation order, map to `(pass, size)`, take median BW per size.
- **Derive timing from BW + bytes, not the printed time.** The printed `ms`
  rounds to 3 decimals and reads `0.000` at small sizes. Since
  `BW = (bytes/1e6)/time_ms`, we recover `time_ms = (bytes/1e6)/BW` exactly, then
  `elapsed_us = time_ms·N·1000`, `msg_Mps = N/elapsed`.
- **`--replot`** (in `cu_sweep.py`) regenerates the PNG from the CSV without
  re-running the ~85 s benchmark — use it for cosmetic plot tweaks.

### 3.4 Fixed knobs

- Sizes: powers of two **64 B … 256 MB** (23 points; all multiples of 4). Upper
  end must exceed cache (~4-8 MB here) so the true plateau appears.
- `GPU_MEM_TYPE` = default (coarse-grained global). `GFX_SINGLE_TEAM=0` (default;
  disjoint subarrays). `GFX_UNROLL=4`, `GFX_WORD_SIZE=4` (float4), `BLOCK_BYTES=256`,
  `GFX_BLOCK_SIZE=256` (= 4 wavefronts/block) — all defaults.
- `cu_sweep.py`: CU ∈ {1, 2, 4, 8, 16, 32, 64}, theoretical roof drawn at 59 GB/s.

---

## 4. Key results

### 4.1 `stream_roof.py` — kernel comparison (8 CU, N=1)

- **Fabric plateau ≈ 56 GB/s** (median over ≥64 MB), approaching the ~59 roof.
- `gfx_copy` (optimized `GpuCopyKernel`) tracks **slightly above** `gfx_reduce`
  (general kernel) across the whole curve.
- The CU=32 **sanity** line overlaps the CU=8 plateau → plateau is fabric-bound,
  not concurrency-bound.
- The reuse line peaks ~322 GB/s (cache) then collapses to ~57 at 16 MB.
- All series **PASS** validation.

### 4.2 `cu_sweep.py` — concurrency sweep (N=1, gfx_copy)

Plateau BW (median over ≥64 MB) by CU count:

| CUs | plateau GB/s |
|---:|---:|
| 1  | 26.5 |
| 2  | 52.8 |
| 4  | 56.1 |
| 8  | 56.5 |
| 16 | 57.1 |
| 32 | 57.3 |
| 64 | 55.9 |

- **Concurrency matters only at the low end.** 1 CU tops out ~26 GB/s (cannot
  saturate the link); 2 CUs already reach ~53; **from 4 CUs on it is fabric-bound
  at ~56-57 GB/s**. 16-32 CU are marginally best; 64 CU is slightly *lower*
  (mild oversubscription / scheduling overhead).
- **Small-`s` behavior is identical across all CU counts** — the curves overlap
  along the message-rate line up to ~64 KB.
- `R_msg ≈ 0.66 Mmsg/s`; per-transfer floor ≈ **1.5 µs** (flat from 64 B to a few KB).
- All series **PASS** validation.

![cu_sweep](cu_sweep.png)

### 4.3 `knob_sweep.py` — mem-type / kernel-knob / direction (8 CU, N=1)

Every "relevant option" that can be changed **without touching the code** was swept
against a common baseline (gfx_copy, `G0->G0->G1`, `GFX_UNROLL=4`, `GFX_WORD_SIZE=4`,
`GFX_TEMPORAL=0`). Memory type is selected by the **triplet letter** (`G`/`F`/`U`/`M`),
not an env var, in config mode; the kernel knobs are env vars. All series **PASS**.

| variant | plateau GB/s | vs base | knee (≥95%) | R_msg (Mmsg/s) |
|---|---:|---:|---:|---:|
| **baseline** (copy, unroll4, word4, temporal0) | 56.5 | — | 32 MB | 0.64 |
| NT loads (`GFX_TEMPORAL=1`) | 54.1 | −4.2% | 64 MB | 0.64 |
| NT stores (`GFX_TEMPORAL=2`) | 56.3 | −0.4% | 16 MB | 0.62 |
| NT both (`GFX_TEMPORAL=3`) | 55.9 | −1.1% | **4 MB** | 0.64 |
| unroll=2 | 55.1 | −2.5% | 32 MB | 0.67 |
| unroll=8 | 57.0 | **+1.0%** | 32 MB | 0.66 |
| word=2 (float2) | 54.4 | −3.6% | 32 MB | 0.67 |
| dst fine-grained (`F1`) | 56.5 | −0.0% | 32 MB | 0.67 |
| dst uncached (`U1`) | 56.4 | −0.2% | **4 MB** | 0.67 |
| dst managed (`M1`) | 54.3 | −3.8% | 16 MB | 0.72 |
| **remote read** (`G0->G1->G1`) | **60.2** | **+6.6%** | **4 MB** | 0.59 |

**The asymptotic plateau is fabric-bound and almost knob-independent (~54–57 GB/s);
the real, high-ROI differences live in the 1–16 MB "working-set" band**, where the
default coarse-grained path pays a destination-side cache-eviction penalty. Three
options remove most of it. Mid-band BW at **4 MB** (baseline = 48.9 GB/s):

| variant | 4 MB GB/s | vs base |
|---|---:|---:|
| remote read (`G0->G1->G1`) | 58.0 | **+18.5%** |
| dst uncached (`U1`) | 55.5 | **+13.4%** |
| NT both (`GFX_TEMPORAL=3`) | 53.8 | **+10.0%** |
| unroll=8 | 49.8 | +1.7% |
| baseline | 48.9 | — |
| dst fine-grained (`F1`) | 48.7 | −0.5% |
| unroll=2 | 46.1 | −5.9% |
| word=2 (float2) | 45.4 | −7.2% |

Takeaways:

- **Remote read wins outright** (+6.6% plateau, +18.5% at 4 MB). Making the *DST* GPU
  the executor turns the remote write + `__threadfence_system` into a remote *read* +
  local write; the ordering fence is cheaper and the write side hits local HBM/cache,
  so the fabric fills sooner. This matches §2's earlier point observation (~60 vs ~57).
- **Cache-bypass on the destination helps mid-band, not the plateau.** `GFX_TEMPORAL=3`
  (NT both) and uncached dst memory (`U1`) both pull the knee from 32 MB down to 4 MB —
  they stop the coarse-grained destination from polluting/evicting cache, so the 1–16 MB
  region runs at near-plateau. `GFX_TEMPORAL=1` (NT loads only) is a net *loss* (the
  source read is not the bottleneck; marking it NT just costs cache locality).
- **`float2` and `unroll=2` are strictly worse** here (fewer bytes/instruction, fewer
  reads in flight). `unroll=8` is marginally best at the plateau. **Don't lower word
  size or unroll for streaming.**
- **Managed memory (`M1`) is ~4% slower** (page-fault / migration overhead) and
  fine-grained (`F1`) is a wash vs default for this one-way copy.

![knob_sweep_path](knob_sweep_path.png)
![knob_sweep_kernel](knob_sweep_kernel.png)

### 4.4 Is the remote-read advantage a measurement artifact? (No.)

Reported BW = `numBytes / (maxStopCycle − minStartCycle)`, and that in-kernel window
includes `__threadfence_system`, which is *cheaper for read* (orders local writes) than
*for write* (drains remote stores over XGMI). So one might suspect read looks faster only
because the write case is charged an extra fixed fence-drain latency. A fixed additive
`t_fence` makes two falsifiable predictions: (1) the write−read **time gap is ~constant**
across sizes, and (2) the **% advantage decays to 0** as `s→∞`. Both are false:

| size | write GB/s | read GB/s | write−read time gap | read adv |
|---:|---:|---:|---:|---:|
| 1 MB | 46.3 | 54.1 | 3.3 µs | +16.8% |
| 4 MB | 48.9 | 58.0 | 13.4 µs | +18.5% |
| 64 MB | 55.8 | 60.2 | 88.5 µs | +7.9% |
| 256 MB | 56.7 | 60.3 | **279 µs** | **+6.3%** |

The time gap **grows ~linearly with bytes** (3→279 µs) — the signature of a per-byte
*rate* difference, not a latency tail (a real µs-scale fence is <0.03% of the 4.7 ms it
takes to move 256 MB). And the advantage **converges to ~6.3%**, not 0. So:

- **Plateau gap (~6%) is a genuine XGMI+HBM read/write injection asymmetry**, not timing.
- **Mid-band excess (up to ~20% at 1–8 MB) is a real destination cache-eviction effect** —
  independently reproduced by `GFX_TEMPORAL=3` and uncached dst (§4.3), which close most
  of it *without* changing direction.
- **Discounting application-level sync doesn't rescue the artifact claim:** TransferBench
  omits producer/consumer readiness signaling (RTS/CTS, ready/consumed flags) *symmetrically*
  for both directions, so it can't bias read vs write. The only in-window sync
  (`__threadfence_system`) is included for both and negligible at scale.
- **Only honest caveats:** (a) at ≤ few-KB messages the fence dominates, so "BW" there is
  really completion latency (cheaper for read) — but that's the message-rate floor, not the
  plateau; (b) *representativeness* — this is the raw one-way roof; under bidirectional /
  mesh load, executor-side read-queue occupancy may shrink or invert the read advantage.

---

## 5. Analysis & interpretation

### 5.1 Per-transfer model

```
t(s) ≈ t_fixed + s / B_fabric
B_stream(s) = s / t(s) ≈ min(s / t_fixed,  B_fabric)
```

- Small `s`: `t ≈ t_fixed` (constant) → `B_stream ≈ s / t_fixed` → **linear rise**,
  slope = `R_msg = 1/t_fixed ≈ 0.66 Mmsg/s`.
- Large `s`: `s/B_fabric` dominates → **flat plateau** at `B_fabric ≈ 57 GB/s`.

### 5.2 Origin of the message-rate limit (why the small-`s` floor exists)

Traced to the exact kernel orchestration:

1. Each sweep point = a Test with one Transfer, run for `NUM_WARMUPS` + timed
   iterations; each timed iteration is **one kernel launch** with a single
   in-kernel pass (`N=1`).
2. **Sub-executor clamping at small `s`.** Work is partitioned into disjoint
   subarrays in multiples of `BLOCK_BYTES=256`; the number of *active* CUs is
   `maxSubExecToUse = ceil(N_floats / (BLOCK_BYTES/4))`
   (`src/header/TransferBench.hpp:4040`). So 64 B uses **1 CU**, 512 B → 2 CU,
   1 KB → 4 CU… Extra requested threadblocks launch with `p.N=0` and do nothing.
   → **This is why all CU curves overlap at small `s`: the tool won't hand a small
   message to more than one CU.**
3. **In-kernel sequence (the timed region):** first thread stamps `startCycle`
   → threads issue plain loads from G0 and plain global **stores to G1 over XGMI**
   → `__syncthreads()` → **one thread runs `__threadfence_system()`** → stamp
   `stopCycle`.
4. **The fence is the floor.** `__threadfence_system()` after a *remote write*
   must drain the block's stores across XGMI to the system coherence point and
   order them before `stopCycle`. That is a fixed, serial, payload-independent
   latency (~1.5 µs round trip) that **does not shrink with `s` and does not
   parallelize across CUs** (one fence; and only 1 CU is active at small `s`
   anyway).

So the small-`s` roof is **not** a bandwidth limit — it is the fixed per-transfer
**fence-drain + barrier + timestamp latency** of a single remote-write kernel
invocation. Hence `R_msg` is flat and CU-independent, exactly as the overlapping
left side of the chart shows.

### 5.3 Why the plateau is ~57 and not higher

The single point-to-point XGMI link is the bottleneck. Local HBM copy is
~2184 GB/s, so compute/memory on the source is not limiting. Adding CUs beyond
~4 does not raise the plateau because injection into one XGMI link is saturated.

---

## 6. Gotchas & things to remember

- **Read the Transfer row, not Executor/Aggregate.** Only the Transfer row is
  pure in-kernel `wall_clock64`. Executor/Aggregate rows include launch + CPU +
  barrier overhead. `USE_HIP_EVENTS=1` (default) is required for the in-kernel path.
- **`NUM_SUBITERATIONS>1` reuses one buffer → cache inflation.** Great for
  amortizing launch on CPU-timed runs, but it measures a cache/local-copy roof,
  not the fabric roof, for any `s` below the cache footprint. Docs even warn it
  "over-emphasizes cache reuse." Use N=1 for fabric-roof work.
- **Printed `ms` rounds to 0.000 at small sizes.** Derive time from BW+bytes.
- **Sub-executor clamping (`BLOCK_BYTES=256`).** Small transfers silently use
  fewer CUs than requested (a `[WARN] ... will only use K of N subexecutors`
  line is printed). Expected; it's why concurrency can't help small `s`. Lower
  `BLOCK_BYTES` to engage more CUs sooner (changes granularity).
- **XGMI power management.** Isolated single-size runs read low/noisy because the
  link downclocks between bursts. Mitigation: run the whole sweep in one
  sustained process with warmups (the drivers do this).
- **Validation is on by default** (`ALWAYS_VALIDATE=0` = validate once after all
  iterations; `<0` disables). All runs here PASS. We surface a run-level
  PASS/FAIL by scanning stdout for error markers.
- **`64 CU` can be slightly slower than `16-32 CU`** — mild oversubscription;
  don't assume "more CUs = faster."
- **Single-node only for these presets;** `schmoo`/`p2p` are handy cross-checks.
- **`hipExtLaunchKernelGGL`** records the HIP events around the launch, but the
  Transfer-level number we use comes from the in-kernel cycle counters, not the
  events.

---

## 7. How to run

```bash
# Kernel comparison (gfx_copy vs gfx_reduce, + sanity + cache-contrast lines)
uv run experiments/stream_roof/stream_roof.py

# CU concurrency sweep (1..64 CUs) -> cu_sweep.csv + cu_sweep.png
uv run experiments/stream_roof/cu_sweep.py

# Mem-type / kernel-knob / direction sweep -> knob_sweep.csv + knob_sweep_*.png
uv run experiments/stream_roof/knob_sweep.py

# Re-render PNGs from existing CSV (no benchmark run)
uv run experiments/stream_roof/cu_sweep.py --replot
uv run experiments/stream_roof/knob_sweep.py --replot
```

Both scripts are self-contained (`uv` PEP-723 inline deps: matplotlib, numpy) and
have all knobs (sizes, passes, CU counts, series) at the top. Each full sweep is a
few seconds to ~1.5 min depending on series count.

CSV schema:

- `results.csv`: `kernel, bytes, chunks, elapsed_us, msg_Mps, BW_GBps, verify`
- `cu_sweep.csv`: `cus, bytes, chunks, elapsed_us, msg_Mps, BW_GBps, verify`

(`chunks` = `NUM_SUBITERATIONS`, always 1 for the faithful lines.)

---

## 8. Ideas for further exploration

**Done** (see §4.3, `knob_sweep.py`): remote read vs remote write, non-temporal
loads/stores/both, `GFX_UNROLL`, `GFX_WORD_SIZE`, and fine-grained/uncached/managed
destination memory. Headline: **remote read + cache-bypass on the destination are the
only knobs that move the number**, and mostly in the 1–16 MB band, not the plateau.

### High-ROI next experiments (2-GPU, out-of-the-box, no code changes)

Ranked by expected insight per minute of runtime. Each is a small edit to the config
generator in one of the existing scripts (add a series / change the triplet or env).

1. **Bidirectional / full-duplex roof** *(cheap, high value)* — run
   `-2 (G0->G0->G1 8 <s>) (G1->G1->G0 8 <s>)` across the sweep and compare the
   **aggregate** to 2× the one-way plateau. Prior point measurement (~103 GB/s ≈ 51.6
   each way) suggests the link is ~full-duplex; a full sweep shows whether contention
   appears at any size. Reuse `knob_sweep.py`'s driver with a two-transfer triplet.
2. **Remote-read × CU sweep** *(cheap)* — remote read won by +6.6%; re-run `cu_sweep.py`
   with `G0->G1->G1` to find its saturation CU count (does it also plateau by 4 CUs, or
   does the local-write side want more?). Best single follow-up to the CU result.
3. **`BLOCK_BYTES` sweep** *(cheap)* — lower `BLOCK_BYTES` (256 → 128 → 64) with a fixed
   large CU count and watch where the small-`s` CU-clamp knee moves (§5.2). Directly
   probes the message-rate floor mechanism; pairs with `cu_sweep.py`.
4. **NT-both / uncached × CU** — the mid-band winners were measured only at 8 CU. Sweep
   CU count for `GFX_TEMPORAL=3` and `U1` to see if cache-bypass lets *fewer* CUs reach
   the plateau (relevant when CUs are scarce).
5. **SDMA path** — sweep `G0->D0->G1` (DMA executor). Note SDMA timing includes
   queue/submit overhead (no in-kernel `wall_clock64`), so annotate it as not strictly
   launch-free; still useful as a GFX-vs-SDMA injection comparison.
6. **`XCC_PREF_TABLE` placement** — pin the executing XCC(s) for `G0->G0->G1` and study
   whether specific XCCs inject into the XGMI link faster (8 XCCs, 1 link).
7. **`GFX_WAVE_ORDER` / `GFX_SE_TYPE`** — the remaining untried kernel knobs; wave stride
   order (0–5) and warp-vs-threadblock SubExecutors. Low expected effect on the plateau
   (fabric-bound) but may shift the rise; add as extra series to `knob_sweep.py`.
8. **Multi-pair contention** — run several disjoint pairs concurrently (`G0->G0->G1`,
   `G2->G2->G3`, …) to see per-link bandwidth under mesh load vs the isolated ~57 GB/s.
9. **Latency isolation** — a 4-byte transfer with `USE_HIP_EVENTS=0` gives the
   launch-inclusive number (~14 µs) to contrast with the ~1.5 µs in-kernel fence floor.
10. **Non-power-of-two / unaligned sizes** — probe `BLOCK_BYTES` tail handling
    (loop2/loop3 in the kernel) with sizes that aren't clean multiples of 256.
