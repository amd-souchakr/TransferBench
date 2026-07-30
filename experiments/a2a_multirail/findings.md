# Multi-rail alltoall: xGMI D2D + host-staged PCIe relay — scaling & work allocation

Date: 2026-07-29. System: 8× MI355X `gfx950`, full 1-hop xGMI mesh, dual-socket EPYC
(GPUs 0–3 → NUMA0, 4–7 → NUMA1), PCIe Gen5 x16 to host. Tool: `./TransferBench` v1.69.00,
no source changes. Follows `../a2a_interference/findings.md` (D2H/H2D over SDMA is an
additive egress lane). Reproduce: `./run.sh && python3 parse.py`; `gen_balanced.py`.

## Question

Can an NCCL/RCCL-style alltoall of **GPU buffers** be accelerated by running the xGMI
**D2D** rail and the CPU-mediated **D2H+H2D (PCIe)** rail *concurrently*, splitting each
rank's payload so both rails finish together? How does the benefit scale with rank count
and socket placement, and what is the pure host-only (H2H) ceiling?

## Can TransferBench build a host-only (H2H) baseline? — Yes

The CPU executor (`C`) with host src/dst does host↔host copies. Measured aggregate
CPU-driven copy throughput (each copy = 1× DRAM read + 1× DRAM write):

| K concurrent CPU copies (16 threads each) | intra-socket (NUMA0) | cross-socket (NUMA0↔1) |
|---|---|---|
| 1 | 141 GB/s | 111 GB/s |
| 2 | 161 | 193 |
| 4 | 186 | 193 |
| 8 | **194** | **196** |

- CPU-memcpy host copy saturates at **~194 GB/s aggregate** (≈388 GB/s of DRAM traffic).
- A single **cross-socket** copy is slower (111 vs 141) — the inter-socket fabric hop —
  but aggregate throughput converges (~195) once several copies run.
- **This is the CPU-memcpy ceiling, not the DMA-relay ceiling.** The SDMA relay below
  pushes ~587 GB/s of DRAM traffic without using any CPU core, so the host DRAM subsystem
  is *not* the binding limit for the DMA relay — PCIe is. The H2H baseline only bounds
  designs where the **CPU itself** must touch the data (e.g. an in-DRAM reduction).

## Scaling: 2 / 4 / 8 GPUs, same vs different socket (GPU-timed, GB/s)

| group | nGPU | D2D (xGMI) | D2D/lane | D2H | H2D | relay added | **alltoall speedup** | xGMI kept |
|---|---|---|---|---|---|---|---|---|
| same2 [0,1] | 2 | 117 | 58.5 | 97 | 113 | +210 | **1.83×** | 1.000 |
| diff2 [0,4] | 2 | 117 | 58.5 | 97 | 113 | +210 | **1.83×** | 1.000 |
| same4 [0-3] | 4 | 702 | 58.5 | 194 | 181 | +375 | **1.28×** | 0.998 |
| diff4 [0,1,4,5] | 4 | 702 | 58.5 | 196 | 214 | +410 | **1.28×** | 0.996 |
| all8 | 8 | 3274 | 58.5 | 300 | 287 | +587 | **1.09×** | 0.992 |

"alltoall speedup" = `1 + BW_relay_send / BW_d2d_pergpu` (send-side bound; see below).

Key scaling result — **the relay's relative value shrinks as the mesh fills up:**
- **2 GPUs:** each GPU uses only 1 of its 7 xGMI links (58.5 GB/s), so the PCIe relay
  (~48 GB/s D2H + ~56 H2D) is *nearly as big as xGMI itself* → **~1.8× speedup**.
- **4 GPUs:** 3 xGMI links/GPU (175 GB/s) vs ~48 relay → **~1.28×**.
- **8 GPUs (full mesh):** 7 links/GPU (409 GB/s) vs ~37 relay (duplex-contended) → **~1.09×**.

Because xGMI aggregate grows as N·(N−1) links while the PCIe relay grows as N links
(one PCIe root per GPU), the relay matters most for **small groups or sparse/hot-spot
patterns where xGMI is underutilized**, and is a steady ~10–20% top-up at full 8-way a2a.

**Same vs different socket:** D2D is socket-agnostic (identical 117 / 702 — every pair is
1-hop xGMI). The relay is *slightly better spread across sockets* (diff4 410 vs same4 375)
because two sockets provide two PCIe roots and two memory controllers. Net: **prefer
spreading a small relay group across sockets; D2D placement is irrelevant on this mesh.**

## Work allocation by BW ratio (make both rails finish together)

Per source GPU, the xGMI rail (7 lanes) sustains `BW_d2d` and the relay send lane
sustains `BW_relay`. Give each xGMI lane `B` bytes and the relay lane `r·B` bytes with

```
r = BW_relay / BW_d2d          # per-lane byte ratio
f = BW_relay / (BW_d2d_pergpu + BW_relay)   # fraction of a rank's payload via relay
speedup = 1 + BW_relay / BW_d2d_pergpu
```

Measured optima:

| nGPU | BW_d2d/GPU | BW_relay(send)/GPU | **offload fraction f** | speedup |
|---|---|---|---|---|
| 2 | 58.5 | 48.5 | **45%** | 1.83× |
| 4 | 175.5 | 48.5 | **22%** | 1.28× |
| 8 | 409 | 37.5 | **8.4%** | 1.09× |

**Verification (`balanced_all8.cfg`, advanced mode):** with `r = 37.5/58.0 = 0.647`
(D2D lanes 256 MiB, relay lanes 173 MB), the rails finish nearly together:

| rail | lanes | ms (min/avg/max) | GB/s/lane |
|---|---|---|---|
| D2D (xGMI) | 56 | 4.57 / **4.62** / 4.69 | 58.1 |
| D2H (relay send) | 8 | 3.80 / **5.05** / 6.35 | 36.3 |
| H2D (relay recv) | 8 | 3.86 / **5.18** / 6.51 | 35.5 |

Both rails complete within ~10% (4.6 vs 5.0 ms) instead of the ~54% mismatch of naive
equal-size sizing (relay would need 256M/36 ≈ 7.1 ms vs 4.6 ms). Residual spread is PCIe
full-duplex arbitration jitter (D2H↔H2D contention), so exact simultaneity is not
achievable — size to the *average* ratio and accept ~10% tail.

## How to accelerate an NCCL/RCCL alltoall with this (design)

The measured behavior maps to a concrete "multi-rail alltoall" for GPU-resident buffers:

1. **Split each (i→j) chunk** into an xGMI portion (fraction `1−f`) and a host-relay
   portion (fraction `f`, from the table). Route the xGMI portion `Gi→Gj` directly; route
   the relay portion `Gi →(D2H)→ Hi →(H2D)→ Gj` through a NUMA-local pinned host buffer,
   pipelined so D2H and H2D overlap across sub-chunks.
2. **Use SDMA copy engines for all three legs** (`hipMemcpyPeerAsync` for xGMI,
   `hipMemcpyAsync` D2H/H2D) on **separate streams** — no CUs, no CPU cores, so it stacks
   on top of a compute kernel too. This is exactly what the additive result guarantees:
   the relay costs xGMI essentially nothing (xGMI kept ≥ 99%).
3. **Over-provision the send (D2H) direction** relative to H2D (the a2a_interference study
   showed equal streams let H2D starve D2H); a 2:1 D2H:H2D stream ratio recovers the send
   leg and pushed the 8-GPU top-up from +17% to +21%.
4. **Pick `f` from the live rank count / pattern**, not a constant: `f≈0.45` at 2 ranks,
   `0.22` at 4, `0.084` at 8. For pairwise or hot-spot phases of an algorithm (few active
   links) the relay is worth up to ~1.8×; for the dense 8-way exchange it is a ~1.1×
   top-up. Auto-tune `f` from a one-time D2D-vs-relay BW probe (this benchmark).
5. **Where it wins:** bandwidth/egress-bound **bulk** alltoall, and small groups /
   imbalanced patterns. **Where it does not:** latency-bound small messages (the two-hop
   host route adds latency — see `../cpu_mediated/` Part-1 for the small-message CPU-BAR
   path, which is the complementary regime).

## Limitations / suggested TransferBench enhancements

- Same barrier caveat as `../a2a_interference`: report **per-lane GPU-timed** numbers;
  the whole-test CPU-timed aggregate understates additivity for mixed fast/slow rails.
- The relay lanes here model **per-GPU PCIe load** (`Gi→Pi`, `Pi→Gi`), which has the same
  per-link traffic as true `Gi→Hi→Gj` routing but does not chain the two hops. A
  first-class **staged/pipelined transfer** primitive (SRC→host→DST as one timed op) and
  an `a2a` preset `A2A_RELAY`/`A2A_SPLIT=f` knob would let TransferBench measure the real
  multi-rail alltoall (and its completion time) directly, including auto-sizing `f`.

## Investigation: why the 8-GPU relay only gives ~5%, not ≥10%

Fixed-payload completion-time comparison (`compare.sh`, `investigate2/3.py`):
**2 GPU 1.82× · 4 GPU 1.13× · 8 GPU ~1.03–1.05×.** The 8-GPU result disappointed the
≥10% projection; the investigation found three things (the first is decisive):

1. **It is a physical egress-ratio ceiling, not a tuning bug.** Each GPU has 7 xGMI links
   (~409 GB/s egress) but only **one PCIe Gen5 x16** that must carry the relay's send
   (D2H) *and* receive (H2D) at once. The true **wall-clock** offloadable send rate is
   **~30 GB/s/GPU** (measured: relay lane moves `f·7·256MiB` in the observed tail time),
   i.e. **~7% of xGMI**. So ≥10% completion speedup at 8 GPUs is at/above the per-GPU PCIe
   ceiling. The benefit scales as `(N−1)` xGMI links vs 1 PCIe link — huge at 2 GPUs
   (~1/2 → 1.8×), ~1/14 at 8 GPUs (→ ~1.05×).

2. **The earlier "+17–21%" was instantaneous, event-timed *additive throughput* counting
   BOTH directions — it is real but is NOT completion speedup.** Alltoall completion is
   gated by the *send* leg's wall-clock rate (~30 GB/s), not by D2H+H2D summed. Per-lane
   GPU-event BW over-counts (non-overlapping lanes summed), so it must not be used to size `f`.

3. **Stream provisioning: the D2H:H2D *ratio* is not the lever; symmetric multi-stream
   raises *instantaneous* duplex BW but *hurts* completion.** Sweep of `min(D2H,H2D)/GPU`
   under concurrent xGMI: 1:1→35.8, 2:2→52.1, 4:4→71.1 GB/s (event-timed). But in
   **wall-clock completion** more relay streams are strictly worse (S=1→0.90×, S=2→0.62×,
   S=4→0.52× at matched `f`) — 7 D2D + 2·S relay streams oversubscribe the 16 SDMA queues,
   PCIe, and the IO fabric, and the slowest lane sets completion. Asymmetric ratios
   (2:1, 3:1) only inflate one direction while the `min` (the relay's binding rate) stays
   ~35, so they do nothing for a symmetric relay. **Use 1 stream/direction.**

4. **Submission/sync overhead is secondary but real.** TransferBench spawns one
   `std::async` thread **per transfer per iteration** and does a per-stream
   `hipStreamSynchronize` (source: `RunDmaExecutor`/`ExecuteDmaTransfer`); with 15+ streams
   per GPU this adds launch stagger and scheduling cost that compounds hypothesis 3. Larger
   transfers / `NUM_SUBITERATIONS` barely move the per-lane rate, so overhead is not the
   dominant term.

**Corrected optimum (8 GPU): 1 stream/direction, `f≈0.06` → ~1.05× (relay fully hidden
under the D2D tail).** Past `f≈0.06` the relay tail exceeds the D2D tail and completion
regresses (`f=0.08`→0.87×). Multi-rail is a real win only for small/sparse groups
(≤4 GPUs); at the dense 8-way a2a it is a ~5% top-up at best on this PCIe-attached box.
A cache-coherent or higher-BW host link (or a second PCIe path per GPU) would change this.

## Files
`gen.py` (subset D2D/relay + H2H), `gen_balanced.py`, `gen_offload.py` (fixed-payload
offload), `run.sh`, `parse.py`, `compare.sh`/`compare.py` (D2D-only vs multi-rail),
`investigate.py` (ratio + overhead sweep), `investigate2.py` (stream-count completion),
`investigate3.py` (fine `f` sweep), `out/*.txt`, `*.cfg`.
