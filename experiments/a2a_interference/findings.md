# All-to-all D2D bandwidth with/without D2H, H2D, and D2D interference — 8× MI355X (gfx950)

Date: 2026-07-29

Goal: reproduce, **inside TransferBench**, the DMA-copy-engine result from
`experiments/cpu_mediated/d2h_cpu_read_findings.md` (Part 2): while xGMI all-to-all
D2D is saturated, is a concurrent **PCIe D2H / H2D relay** an *additive* egress lane
(no xGMI cost), and how does that compare to piling on extra **D2D (xGMI)** traffic?

- **System:** 8× MI355X `gfx950`, full 1-hop xGMI mesh (all pairs `XGMI-1`), 16 SDMA
  engines/GPU, dual-socket EPYC (GPUs 0–3 → NUMA0, 4–7 → NUMA1). PCIe Gen5 x16 to host.
- **Tool:** prebuilt `./TransferBench` v1.69.00. No source changes were required.
- **Method:** every lane is a **DMA (SDMA copy-engine)** transfer, so each lane gets its
  own HIP stream. D2D lanes ride xGMI; D2H (`G→P`) and H2D (`P→G`) ride PCIe, staged in
  NUMA-local pinned host memory (`P` = pinned-host-closest-to-GPU). 256 MiB/transfer,
  `GPU_MAX_HW_QUEUES=16`. Reproduce: `./run.sh`, `python3 parse.py`.

## Can TransferBench do this without new code? — Yes (config file), with one caveat

The full experiment is expressible as **one config-file test line** (all transfers run
concurrently). The `a2a` *preset* cannot add interference lanes, but a hand-written
config replicates the preset's D2D matrix exactly and adds the relay lanes:

- Baseline custom config D2D aggregate = **3276 GB/s** ↔ built-in `USE_DMA_EXEC=1 a2a`
  aggregate = **3274.95 GB/s** (avg 58.48 GB/s/lane). Identical → config is faithful.
- Building blocks all already exist: DMA executor (`D`), device/host memory (`G`/`P`/`C`),
  arbitrarily many heterogeneous lanes per test line, per-lane bytes/SEs, and
  per-transfer GPU-timed bandwidth in the output.

Caveat (a real limitation for this specific measurement) is in *§Limitation* below.

## Results (GPU-timed, per-lane aggregated; 256 MiB/transfer)

| scenario | D2D agg (GB/s) | D2H agg | H2D agg | **TOTAL** | xGMI kept |
|---|---|---|---|---|---|
| a2a D2D only (baseline, 56 lanes) | **3276** | – | – | 3276 | 1.000 |
| a2a D2D + D2H (1/GPU, 8 lanes) | 3236 | **393** | – | **3629** (+10.8%) | 0.988 |
| a2a D2D + relay D2H+H2D (1:1/GPU) | 3248 | 295 | 283 | **3826** (+16.8%) | 0.992 |
| a2a D2D + relay D2H-favoured (2:1/GPU) | 3239 | **457** | 268 | **3964** (+21.0%) | 0.989 |
| a2a D2D + extra D2D (xGMI, 8 lanes) | 3533* | – | – | 3533 | see below |

Per-lane min/avg/max (GB/s):

| scenario | D2D | D2H | H2D |
|---|---|---|---|
| baseline | 58.1 / 58.5 / 58.9 | – | – |
| +D2H | 57.1 / 57.8 / 58.6 | 46.7 / 49.2 / 51.8 | – |
| +relay 1:1 | 57.3 / 58.0 / 58.7 | 26.8 / 36.8 / 48.0 | 25.7 / 35.3 / 45.9 |
| +relay 2:1 | 57.1 / 57.8 / 58.7 | 16.8 / 28.6 / 46.5 | 24.3 / 33.5 / 44.0 |
| +extra D2D | **30.0** / 55.2 / 58.7 | – | – |

\* the extra-D2D row has 64 lanes; per-lane **min collapses to 30 GB/s** (two lanes now
share one xGMI link), so the "aggregate" grows only marginally while existing lanes are
degraded — the opposite of the additive PCIe lane.

## Analysis

1. **PCIe D2H is an additive egress lane, confirming the microbenchmark.** Adding one
   D2H per GPU leaves the 56 xGMI D2D lanes essentially untouched (**xGMI kept 98.8%**,
   per-lane 58.5→57.8) and adds **+393 GB/s (+10.8%)** of egress for free — ~49 GB/s per
   GPU, matching the standalone probe's "~53 GB/s additive, xGMI preserved."
2. **The full D2H+H2D relay also stacks, but PCIe is not free full-duplex.** With equal
   D2H:H2D streams the two PCIe directions contend: each drops to ~36/35 GB/s (vs ~49
   D2H-alone), yet D2D is still preserved (99.2%) and the node gains **+550 GB/s (+16.8%)**.
   **Over-provisioning the send/D2H direction 2:1** rebalances toward D2H (457 vs 268)
   and is the best total, **+21.0%** — exactly the "favour D2H streams" tuning the probe
   found (its 8:2 split).
3. **Extra D2D (xGMI) interference contends; PCIe interference does not.** Piling 8 more
   remote-write D2D lanes onto the already-saturated mesh forces link sharing: per-lane
   **min drops 58→30 GB/s** and the node total (3533) barely exceeds baseline. Contrast:
   8 D2H lanes added +353 GB/s **with no D2D degradation**. This is the core result — the
   win comes from using a *physically separate* link (PCIe), not from more copy engines.
4. **Consistent with the mechanism, not the label.** These are the same conclusions as
   `d2h_cpu_read_findings.md` Part 2 (DMA D2H additive) — and the opposite of Part 1
   (CPU-core D2H reads, latency-bound, non-additive). TransferBench exercises the DMA
   mechanism, so it lands on the additive side.

## Limitation of using TransferBench for this (and why the numbers above are per-lane)

TransferBench runs a **fixed byte count per lane with a per-iteration barrier** across
all lanes in a test line. When lanes have very different durations (fast ~58 GB/s xGMI
vs slower duplex-contended ~30 GB/s PCIe), the fast lanes finish and idle at the barrier,
so the **whole-test "Aggregate (CPU Timed)" understates steady-state additivity**
(baseline 2265 → relay 1500 GB/s) even though every D2D lane keeps its bandwidth. This
is the *exact* artifact `d2h_cpu_read_findings.md` warned about ("syncing all streams
once per iteration made the fast xGMI path sit idle waiting on the slow D2H barrier").
The trustworthy metric here is the **per-lane GPU-timed bandwidth** (the same number the
`a2a` preset headlines as "Aggregate GPU Timed"), which is immune to the barrier.

## Recommendations

1. **No new code is strictly needed** to answer the question: the config files in this
   folder (`a2a_d2d*.cfg`) plus per-lane GPU-timed parsing already produce the additive
   vs. contended comparison, and match the built-in `a2a` DMA baseline exactly.
2. **Report per-lane GPU-timed aggregate, not CPU-timed**, for mixed fast/slow lanes;
   treat the CPU-timed aggregate only as a serialization sanity check.
3. **Suggested TransferBench enhancements** (nice-to-have, would make this first-class):
   - An `a2a` preset knob to add **D2H/H2D relay lanes** per GPU (e.g. `A2A_RELAY=d2h:h2d`
     stream counts) and report D2D / D2H / H2D aggregates in separate rows/columns.
   - A **time-windowed / independent-stream** run mode (no cross-lane barrier, each lane
     loops for a fixed wall-time) so sustained-saturation additivity is measured directly,
     mirroring the standalone probe's per-stream-thread design.
   - Alternatively, **auto-scale per-lane bytes** so heterogeneous lanes finish together,
     making the existing CPU-timed aggregate meaningful.
4. **For real use on this box:** a D2D collective can reclaim ~11–21% extra egress by
   routing some traffic host-staged over PCIe SDMA concurrently with xGMI, at zero xGMI
   cost — but **over-provision the D2H (send) direction** or it starves, and it only pays
   off for **bandwidth/egress-bound bulk** transfers (the two-hop host route adds latency).

## Files

- `gen_configs.py` – generates the 5 config files.
- `a2a_d2d.cfg`, `a2a_d2d_plus_d2h.cfg`, `a2a_d2d_plus_relay.cfg`,
  `a2a_d2d_plus_relay_d2hfav.cfg`, `a2a_d2d_plus_d2d.cfg`.
- `run.sh` – runs all configs at 256 MiB, `GPU_MAX_HW_QUEUES=16`, saves `out/*.txt`.
- `parse.py` – aggregates per-lane GPU-timed bandwidth into D2D/D2H/H2D totals.
