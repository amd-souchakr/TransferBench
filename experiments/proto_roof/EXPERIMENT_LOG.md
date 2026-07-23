# Protocol Streaming Roofline — Experiment Log & Reference

Application-usable GPU→GPU streaming bandwidth for RCCL-style staging protocols
(SIMPLE, LL, LL64) on an 8× AMD MI355X (gfx950) system, measured with a new
TransferBench preset (`streamproto`) with a **producer kernel on GPU A** that stages
an RCCL-style wire format into a FIFO in GPU B memory (with sequence-number handshake
flags) and a **consumer kernel on GPU B** that drains it back to the application
buffer. This is the companion to `experiments/stream_roof/`, which
measured the *raw one-way injection roof* (~57 GB/s) with plain copy kernels that
carry no producer/consumer synchronization.

- **Hardware:** 8× MI355X (gfx950), 256 CUs / 8 XCCs per GPU, single-hop XGMI mesh.
- **Tool:** TransferBench v1.69, preset `streamproto`
  (`src/client/Presets/StreamProto.hpp`), ROCm 7.2.
- **Scope:** 2-GPU point-to-point, GPU-executed paired kernels, one direction.
- **Artifacts in this directory:**
  - `proto_roof.py` — producer-injection BW vs message size, one line per protocol (power-of-two sweep 64 B..256 MB, fixed CU); single-panel log-log matching `stream_roof.png`. Outputs `proto_roof.csv`, `proto_roof.png`, and `proto_vs_stream.png` (the three protocol roofs overlaid with the raw `stream_roof` copy roof).
  - `proto_cu_sweep.py` — producer-injection BW vs message size, one line per CU count (default protocol LL64); matches `stream_roof/cu_sweep.png`. Outputs `proto_cu_sweep.csv`, `proto_cu_sweep.png`.

---

## 1. Goal

The raw stream roof (`experiments/stream_roof/`) measured **injection** bandwidth:
a copy kernel writes a peer's HBM as fast as the fabric allows, with no
handshake. Real collective transports (RCCL/NCCL) never run that unconstrained —
they stage data through a FIFO with **sequence-number flags** so the receiver
never reads stale data, and the receiver must **stage the data back out** of the
FIFO into the application buffer. Those costs (wire-format overhead, flag
publish/poll, fences, and the stage-out copy) are exactly what turns the ~57 GB/s
injection roof into a much lower *application-usable* roof.

This experiment measures that **application-usable streaming roofline** as the
**producer injection** rate: payload bytes that land on GPU B over XGMI through the
protocol wire format, divided by the producer kernel's own **in-kernel `wall_clock64`
window** (launch latency excluded). That is the fabric-bound roof and the one that
limits a real coupled transfer — the consumer's local FIFO→app drain always runs many
times faster, so it is used only to validate and is not plotted (see §2.5). Excluding
kernel-launch latency matters most for the small/medium, message-rate-bound sizes.

---

## 2. Design

### 2.1 Why a preset (not the core transfer path)

The core TransferBench transfer path (`src/header/TransferBench.hpp`) has no
cross-transfer synchronization and no way to alias one transfer's destination as
another transfer's source, so it cannot couple a producer to a consumer. Presets,
by contrast, are self-contained (allocate their own buffers, create their own
streams, launch their own kernels, time them in-kernel). `streamproto` follows the
`HbmBandwidth` preset pattern.

### 2.2 Data flow

```
 GPU A (producer)                         GPU B (consumer)
 ┌───────────┐   nontemporal writes over  ┌──────────────────────────┐
 │  srcApp   │──► XGMI (data + flag) ────►│ staging FIFO + flags      │
 └───────────┘                            │        │                  │
                                          │        ▼ (local drain)    │
                                          │      dstApp (output)      │
                                          └──────────────────────────┘
```

- The **staging FIFO and flags live in GPU B memory** (uncached for LL/LL64,
  fine-grained for SIMPLE), so the producer does remote writes and the consumer
  reads locally — mirroring NCCL, where the sender writes the peer's receive FIFO.
- Peer access A↔B is enabled once at setup.
- **Unlimited credit:** the FIFO is sized to hold the *entire* message, so the
  producer never wraps and never waits on the consumer to free space. This removes
  backpressure/queueing effects and isolates the wire-format + handshake +
  stage-out costs, which is the roofline we want.

### 2.3 Protocol wire formats (ported from `experiments/stream_roof/rccl_code/`)

| Protocol | Line | Payload/line | Wire eff. | Sync |
|----------|------|--------------|-----------|------|
| SIMPLE | bulk chunk | 100% | 100% | per-block tail counter + `__threadfence_system` per publish step |
| LL     | 16 B | 8 B  | 50%    | dual 4B seq flag embedded per line, **no atomics, no fence** |
| LL64   | 64 B | 56 B | 87.5%  | inline 8B seq flag per line, **no atomics, no fence** |

> **Correctness note (2026-07 revision).** The first cut of this preset used a
> system-scope **release/acquire atomic per line** for LL/LL64 and an `s_sleep` in
> the consumer spin. That is *not* what RCCL does and it collapsed LL/LL64 to a
> message-rate wall (~9 GB/s, no CU scaling). Production RCCL on gfx950
> (`src/device/prims_ll.h::storeLL`, `tools/p2p-latency-test/ll_latency_test.cpp`)
> writes the LL line with **plain nontemporal stores to uncached memory — no
> atomics, no fence** — and relies on the embedded sequence flag for ordering. The
> implementations below now follow that recipe and the numbers rose 3–5×.

- **SIMPLE** (`prims_simple.h`): producer writes a payload chunk into the FIFO,
  issues `__threadfence_system()` so the writes are globally visible, then a
  designated thread publishes a monotonically increasing **tail step counter** with
  a release system-scope store. The consumer spins on the tail with an acquire
  system-scope load, then copies FIFO→dstApp. The chunk (publish) granularity is
  the `CHUNK_ELEMS` knob (u64 elements per thread per step). Unchanged from the
  first revision — SIMPLE was already correct and already hit the roof.
- **LL** (`prims_ll.h`): each 16 B line is `{data_lo, flag1, data_hi, flag2}`
  written as **two plain nontemporal 64-bit stores** (a full 128-bit line), the
  flag duplicated so a torn line is detectable. The consumer reloads the line with
  two nontemporal loads and **spins (no sleep) until BOTH flags == seq**, then
  unpacks the 8 B payload. No atomics, no fence — the dual-flag retry is the entire
  synchronization mechanism, exactly RCCL's gfx950 `storeLL`/`readLL`.
- **LL64** (LL128-class, adapted to gfx950): each 64 B line is 7 payload u64 + 1
  **inline** flag u64 (word 7), published as **four coalesced 16 B (`dwordx4`)
  stores**. The four 16 B units of a line are `u = 4·line + 0..3` and are written by
  **four consecutive lanes in one warp instruction**, so the memory system
  write-combines them into a single atomic 64 B fabric transaction — data and flag
  land together. That is what makes the inline flag safe with **no separate flag
  pass and no fence**, the same guarantee LL128's `flagThread` scheme relies on. The
  consumer spins (no sleep) on word 7 until it equals seq, then drains the 7 payload
  words. Verified across thousands of coupled transfers (validation always PASS).

### 2.4 gfx950 memory primitives (verified on this box)

The exact RCCL builtins `__builtin_amdgcn_global_store_b128 / _load_b128` are
**not present in ROCm 7.2's clang** (probed directly). We do not need them: on this
box we use exactly the fallback path RCCL itself compiles for gfx950 ≥ ROCm 7.0.2.

- Staging FIFO + flags in **uncached** GPU memory (`MEM_GPU_UNCACHED`, i.e.
  `hipDeviceMallocUncached`) for LL/LL64 — this is what RCCL allocates on gfx942/
  gfx950. Uncached (cache-bypassing) memory makes a plain store immediately
  fabric-visible, so no cache flush / system fence is needed on the LL hot path.
  (SIMPLE keeps its FIFO in `MEM_GPU_FINE`; its bulk copy is guarded by an explicit
  per-step fence + release tail, which is the natural fit for a 100%-payload wire.)
- LL/LL64 payload + flags use **`__builtin_nontemporal_store` / `_load`** (plain,
  cache-bypassing) — **no per-line system-scope atomics, no fence, no `s_sleep`**.
  A `volatile` fallback is provided for NVCC so the preset still compiles under CUDA.

### 2.5 Timing and the reported metric

The reported metric is the **producer injection bandwidth** = `payloadBytes /
producerWindow`, measured from the GPU's own **`wall_clock64`** over the timed region
only (the kernel's leader stamps min-start / max-stop, as in `HbmBandwidth`).
Kernel-launch latency (KLL), stream submit, and host sync are therefore **entirely
excluded** — essential for the small/medium messages that are latency / message-rate
bound, where a ~10–15 µs host launch cost would otherwise swamp the transfer and
skew the reported BW. (An earlier revision timed the coupled pair with host
`std::chrono`; that folded KLL into every point and made the sub-few-MB region
meaningless.)

The producer alone streams the whole message into the FIFO (unlimited credit, no
consumer contention) → the **fabric-injection roof**. It ends with a single trailing
`__threadfence_system()` *before* stamping stop, so the window reflects when the
remote writes have actually **landed** on GPU B (not merely issued). Without it the
fence-free LL/LL64 hot paths report *above-roof* BW at small sizes (stores still in
flight); the barrier is one per kernel — the per-line hot path stays fence-free — and
is negligible at the plateau, exactly as `stream_roof`'s copy kernel does. Bandwidth
uses **payload bytes** (not wire bytes) so protocols compare at the application level.

**Why the consumer side is not plotted.** The consumer's FIFO→app stage-out is a
*local* GPU-B HBM copy, so it always runs many times faster than the fabric roof
(measured 300 GB/s – 3 TB/s, scaling with CU): it never limits a coupled transfer and
only clutters the roofline. It is therefore run **once (untimed) purely to validate**
`dstApp`, and its rate is dropped from the output. (An earlier revision reported it as
a second "consumer roof"; correctly measuring a *coupled* consumer window would also
need a start-barrier so the window doesn't begin before the producer injects — not
worth it for a number that is never the bottleneck.)

### 2.6 Validation

`VALIDATE=1` (default) runs the consumer once (untimed) to drain the last injected
message, copies GPU B's `dstApp` back to the host, and compares it against the
deterministic pseudo-random source reference.
Sequence numbers start at 1 and increment every launch (`seq`), and the SIMPLE
tail counter is monotonic across launches (`tailBase += numSteps`), so no hot-path
re-zeroing of the FIFO is needed and stale flags are never mistaken for fresh data.
The atomic-free LL/LL64 paths were validated across the full size × CU sweep plus
dedicated stress runs (thousands of coupled transfers) — always PASS.

---

## 3. Environment knobs

| Env | Default | Meaning |
|-----|---------|---------|
| `PROTOCOL` | `SIMPLE,LL,LL64` | protocols to test (comma list) |
| `SRC_GPU` / `DST_GPU` | `0` / `1` | producer / consumer GPU |
| `NUM_SUB_EXECS` | `8` | threadblocks per kernel (CU sweep, comma list) |
| `BLOCKSIZES` | `256` | threadblock size (multiples of 64) |
| `SIZES` | `1M,16M,64M` | message sizes (ignored if a bytes arg is given) |
| `CHUNK_ELEMS` | `64` | **SIMPLE only** publish granularity (u64 elems/thread/step); ignored by LL/LL64 |
| `NUM_ITERATIONS` | `20` | timed producer iterations (peak / min-time BW reported) |
| `NUM_WARMUPS` | `5` | untimed paired warmups (spin XGMI up to clock) |
| `VALIDATE` | `1` | run consumer once (untimed) and validate output vs source |

---

## 4. Results (MI355X, G0→G1, blockSize 256, CHUNK_ELEMS 64)

Reported metric = **producer injection BW**, in-kernel `wall_clock64` (KLL-free),
delivery-accurate (trailing `__threadfence_system`). Power-of-two size sweep, log-log
(`proto_roof.png`, same axes/style as `stream_roof.png` for side-by-side comparison).
All configs PASS validation.

### 4.1 Producer injection BW vs message size (64 CU), GB/s

| size | SIMPLE | LL | LL64 |
|------|-------:|---:|-----:|
| 4 KB   |  0.4 |  1.3 |  1.3 |
| 32 KB  |  3.3 |  8.6 |  8.8 |
| 128 KB | 11.5 | 19.6 | 29.9 |
| 512 KB | 28.4 | 25.7 | 41.7 |
| 1 MB   | 37.1 | 27.4 | 45.7 |
| 4 MB   | 49.1 | 28.4 | 49.2 |
| 16 MB  | 52.4 | 28.7 | 50.0 |
| 64 MB  | 54.0 | 28.2 | 49.0 |
| 256 MB | 55.1 | 27.9 | 49.9 |

### 4.2 LL64 producer injection BW vs CU concurrency (`proto_cu_sweep.png`)

Plateau (≥64 MB) producer BW for LL64, one line per CU count — the direct analog of
the raw-copy `stream_roof/cu_sweep.png`:

| CU | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|----|--:|--:|--:|--:|---:|---:|---:|
| GB/s | 5.2 | 10.2 | 20.0 | 38.0 | 39.8 | 47.6 | 49.7 |

LL64 needs ~32–64 CUs to fill the fabric (each 64 B line is one transaction; more
in-flight lines = more concurrency), vs the raw copy which saturates by ~8–16 CUs.
SIMPLE behaves like the raw copy (saturates early at ~55); LL saturates at its ~28
half-roof. Set `PROTO` in the script to regenerate for SIMPLE or LL.

### 4.3 Protocol roofs vs the raw stream roof (`proto_vs_stream.png`)

Overlay of the three protocol producer roofs (64 B..256 MB, 64 CU) with the raw
one-way `gfx_copy` stream roof from `experiments/stream_roof/results.csv`. The raw
copy line sits **strictly above** every protocol curve across the whole sweep — both
in plateau (raw ~57 vs SIMPLE ~55, LL64 ~50, LL ~28) and in the small-`s` slope (the
copy kernel has the lowest per-message fixed cost, so it rises fastest). This is the
"cost of the wire format + handshake": each protocol trades a fixed fraction of the
raw injection roof for staged, flag-synchronized delivery.

### 4.4 Producer injection: before vs after the protocol-implementation fix (64 MB, 64 CU)

| Protocol | Old (atomic/sleep/scalar) | New (RCCL-faithful) | Speedup |
|----------|--------------------------:|--------------------:|--------:|
| SIMPLE | 53.6 | 54.0 | ~1.0× (unchanged) |
| LL     |  9.2 | 28.2 | **3.1×** |
| LL64   | 10.9 | 49.0 | **4.5×** |

---

## 5. Analysis

### 5.1 Producer injection roof (the fabric-bound story)

- **SIMPLE recovers the raw injection roof (~55 GB/s).** Coarse per-step publishing
  amortizes the `__threadfence_system`, leaving one fabric-limited copy. Confirms the
  harness is sound.
- **LL is wire-efficiency bound at ~28 GB/s and scales.** The atomic-free nontemporal
  128-bit line + dual-flag retry saturates by ~16 CUs at exactly the ~57 GB/s roof ÷
  its 2× wire overhead (8 B payload in a 16 B line). This is the *true* LL ceiling —
  not the ~9 GB/s "message-rate wall" the first over-synchronized version reported
  (that wall was the per-line release/acquire atomic + `s_sleep`, not the protocol).
- **LL64 approaches its 7/8 roof (~50 GB/s) and no longer regresses.** The coalesced
  `dwordx4` inline-flag line (4 consecutive lanes → one atomic 64 B transaction, no
  fence, no separate flag pass) scales monotonically and plateaus near 57 × 7/8 ≈ 50.
  It even **edges above SIMPLE in the 128 KB–1 MB mid-band**, where SIMPLE's coarse
  fence still costs relatively more — LL64's finer, fence-free publishing fills the
  fabric sooner. The earlier "peaks at 8 CU, regresses to 9 GB/s at 256 CU" artifact
  (per-line system-scope release-store contention) is gone.
- **Small-`s` shape.** With KLL removed, the left side of the log-log plot is a clean
  linear rise (`B ≈ s·R_msg`) up to a per-protocol knee, then the plateau — the same
  shape as the raw `stream_roof` chart, now resolved per protocol down to 64 B. LL/LL64
  share a steeper small-`s` slope than SIMPLE (higher message rate: their fine 16 B/64 B
  lines inject sooner than SIMPLE's coarse fenced steps), which is why they lead below
  ~256 KB before settling to their wire-efficiency plateaus.

- **Concurrency (`proto_cu_sweep.png`).** LL64's plateau scales with CU count — ~5
  GB/s at 1 CU up to ~50 GB/s at 64 CU — because each 64 B line is a single fabric
  transaction, so filling the fabric needs enough in-flight lines. This is the same
  size×CU family as the raw-copy `cu_sweep.png`, shifted down by the 7/8 wire cost.

### 5.2 Takeaway

- **The application-usable streaming roofline is set by wire efficiency**, not by
  handshake overhead, once the protocols are implemented the way RCCL does on gfx950:
  SIMPLE ~55 (100%), LL64 ~50 (87.5%), LL ~28 (50%) —
  each a clean fraction of the ~57 GB/s injection roof.

---

## 6. Gotchas / notes for extension

- **Uncached FIFO + plain nontemporal stores is the fast, correct path on gfx950.**
  Do *not* use per-line system-scope release/acquire atomics or `s_sleep` in the
  spin — they serialize the fabric and collapse LL/LL64 by 3–5×. Ordering comes from
  the embedded sequence flag (LL: dual flag detects tears; LL64: 4-lane coalesced
  64 B write is atomic). If you port to a ROCm that exposes the `b128` system-scope
  builtins, use them for the line store/load but keep the atomic-free structure.
- **LL64 correctness hinges on 4-lane write-combining.** The inline flag is safe
  because the four 16 B stores of a line come from consecutive lanes in one warp
  instruction and coalesce into a single 64 B transaction. If you change the layout
  so a line's data and flag are written by non-adjacent lanes or across instructions,
  restore an explicit ordering step (fence + separate flag pass) — but note that a
  separate strided flag pass caps LL64 at ~23 GB/s (measured), so the coalesced
  inline form is strongly preferred.
- **`CHUNK_ELEMS` shapes SIMPLE only.** Very fine chunks (a fence every few KB)
  collapse SIMPLE toward the fence-bound regime; the default (64) publishes ~128 KB
  per step per block and amortizes the fence. LL/LL64 ignore it.
- **The small-`s` "R_msg" slope is a per-launch overhead floor, not a fabric message
  rate — and it is CU-dependent.** In the linear regime BW ≈ `s / T_fixed`, where
  `T_fixed` is the fixed per-kernel cost (dominated by the trailing
  `__threadfence_system` drain + kernel ramp), so the guide slope `R_msg = 1/T_fixed`.
  `T_fixed` **grows with CU count** (a system fence over 64 blocks drains far more than
  over 2): e.g. LL64 @ 1 KB reads ~0.74 GB/s at 2 CU (`T_fixed`~1.4 µs) but ~0.32 GB/s
  at 64 CU (~3.2 µs). Consequences:
    - `proto_roof` (fixed 64 CU) and `proto_cu_sweep` (many CU) will show different
      `R_msg` if each just takes `max` over its set — the CU sweep's max lands on the
      cheap-fence low-CU line (~0.72) while the roof is pinned to 64 CU (~0.32). Both
      scripts therefore now anchor the guide to the **same reference curve (LL64 @ top
      CU)** with a robust median-of-smallest-sizes estimate, giving a consistent
      `R_msg ≈ 0.31–0.32 Mmsg/s` on both plots.
    - It still differs from `stream_roof`'s ~0.66: that floor is measured at 64 B (not
      1 KB) with the raw copy kernel, so it reflects a different fixed cost.
- **The two plots peak at different BW only because they show different protocols.**
  For the *same* config the curves match (LL64 @ 64 CU is ~50 GB/s in both). `proto_roof`
  reaches ~55 because its top line is SIMPLE (100% wire); `proto_cu_sweep` plots LL64
  only (87.5% wire → ~50). Not a discrepancy — just different content.
- **The roof is producer injection, in-kernel `wall_clock64` (KLL-free).** The producer
  is timed alone with a trailing `__threadfence_system` so the window captures *landed*
  writes — without it the fence-free LL/LL64 paths read above-roof at small sizes. The
  consumer's local FIFO→app drain is not reported (it is always many times the fabric
  roof, so it never limits a coupled transfer); it runs once untimed only to validate.
- **`payload_mb` in the table is rounded to 2 decimals**, which collapses sub-256 KB
  sizes to `0.00`; the sweep scripts therefore key the x-axis off the exact requested
  byte size (assigned by position in the emitted per-protocol row order), not the
  printed MB column.
- Producer/consumer must use identical launch geometry (same `NUM_SUB_EXECS` /
  `BLOCKSIZES`) so the FIFO line/region partitioning matches; the driver enforces
  this by launching both sides with the same config.
