# Single-Message LL64 Ping-Pong Latency — Experiment Log & Reference

Round-trip **latency roofline** `T_RTT(n)` of a single LL64 (LL128-class) message
ping-ponged between two GPUs, measured on an 8× AMD MI355X (gfx950) system with a new
TransferBench preset (`streampingpong`). This is the latency-focused member of the
streaming-roof family:

- `experiments/stream_roof/` — raw one-way **injection bandwidth** of a plain copy
  kernel (no handshake): the ~57 GB/s fabric roof.
- `experiments/proto_roof/` — application-usable **injection bandwidth** of RCCL-style
  staging protocols with unlimited credit (SIMPLE/LL/LL64): the wire-format roof.
- `experiments/window_roof/` — sustained **message injection/delivery RATE** of a
  finite-window ring (many messages pipelined).
- `experiments/pingpong_latency/` (**this**) — coupled **round-trip latency** with
  exactly **one logical message in flight**, turned around A→B→A, fit to
  `T(n) = alpha + beta*n` to separate the protocol fill/drain latency `alpha` from the
  asymptotic per-byte time `beta = 1/B_LL128`.

- **Hardware:** 8× MI355X (gfx950), 256 CUs / 8 XCCs per GPU, single-hop XGMI mesh.
- **Tool:** TransferBench v1.69, preset `streampingpong`
  (`src/client/Presets/StreamPingPong.hpp`), ROCm 7.2.
- **Scope:** 2-GPU point-to-point, GPU-executed paired persistent kernels, symmetric
  directions.
- **Artifacts in this directory:**
  - `rtt_sweep.py` — headline chart: one-way time `T(n)=RTT/2` and effective one-way
    bandwidth `n/T(n)` vs message size, with the `alpha+beta*n` tail fit. Outputs
    `rtt_sweep.csv` / `rtt_sweep.png`.
- **Companion studies:**
  - `GEOMETRY_SWEEP.md` — best launch *geometry* (`CU × blockSize`, i.e. thread-level
    parallelism) per message size.
  - `ILP_TLP.md` — does per-thread *instruction-level* parallelism (`#pragma unroll`, the
    `UNROLL` knob) beat the best geometry? (Short answer: only under a hard low-CU budget.)
  - `D2D_COMPARE.md` — best LL64 ping-pong BW vs TransferBench's own D2D remote-write+fence
    copy BW (1 KB–1 GB): after the LL64 wire tax (`64/56`) the plateau gap vanishes
    (adj gap ~1.00×); a residual latency-only bump remains in the 8–256 KB knee.

---

## 1. Goal

Isolate the **coupled protocol latency** of the LL64/LL128 wire format. `proto_roof`
and `window_roof` both drive the fabric with *many* concurrent/pipelined messages to
expose the bandwidth roof; neither reports the time to push **one** message across and
get a reply. This experiment keeps exactly **one logical message in flight**, ping-pongs
it, and measures

    T_RTT(n) = t1 - t0      (A's own GPU clock only)
    T(n)     = T_RTT(n) / 2  (directional symmetry)

Fitting the steady-state tail to `T(n) = alpha + beta*n` gives:

- `alpha` — the effective **one-way LL128 fill/drain + turnaround latency** (the fixed
  cost paid per message regardless of size),
- `beta = 1/B_LL128` — the **asymptotic time per application byte**, i.e. the inverse of
  the LL128 streaming bandwidth roof.

Crucially, the message's internal LL64 lines remain **pipelined normally** (all CUs
inject concurrently), so `beta` recovers the true protocol bandwidth roof — the single
in-flight constraint applies only at the *logical-message* boundary, never inside it.

---

## 2. Design

### 2.1 Why a new preset

`streamproto` runs producer-then-consumer sequentially (no coupled round trip);
`streamwindow` pipelines *many* messages through a finite ring (measures rate, not the
latency of a lone message). A ping-pong with a single message in flight needs **both
GPUs running persistent kernels at once**, each acting as producer in one phase and
consumer in the other, with a hard logical-message boundary between rounds.

### 2.2 The machine (per round `m`)

Two persistent kernels, launched concurrently (responder B first, then initiator A):

```
   GPU A (initiator, PpKernelA)              GPU B (responder, PpKernelB)
   ┌──────────┐  A->B remote LL64 writes     ┌──────────────────────────┐
   │  srcA    │──────────────────────────────►  fifoAB (GPU B) ─► recvB  │
   │  recvA   │◄─────────────────────────────  fifoBA (GPU A) ◄─ srcB    │
   └──────────┘  B->A remote LL64 writes      └──────────────────────────┘

   producer(A):                          responder(B):
     t0 = clock()                          consume fifoAB  (poll flag==seq)
     produce fifoAB (LL64, seq)            grid-barrier  (ENTIRE msg received)
     consume fifoBA (poll flag==seq)       produce fifoBA (LL64, seq)
     grid-barrier (all A received)
     t1 = clock(); RTT = t1 - t0
```

- **Two staging FIFOs, each in the *reader's* local memory** (uncached, cache-bypassing,
  immediately fabric-visible): `fifoAB` lives in GPU B memory (A remote-writes, B
  local-reads); `fifoBA` lives in GPU A memory (B remote-writes, A local-reads). Every
  poller reads local memory, each side's slow work is the remote write — same NCCL-style
  head/tail placement as the other presets.
- **Each FIFO holds the whole message** (no windowing): one logical message in flight.
- The per-round **sequence flag** is `seq = m+1` (monotonic, never re-zeroed), so a
  reader waits for the exact fresh value and stale lines from round `m-1` (holding `m`)
  are never mistaken for fresh data.

### 2.3 LL64 wire format (identical to proto_roof / window_roof)

Each 64 B line = 7 payload u64 + 1 **inline** seq-flag u64 (word 7), published as **four
coalesced 16 B (`dwordx4`) stores from four consecutive lanes** so the memory system
write-combines them into **one atomic 64 B fabric transaction** — data and flag land
together, so a reader that observes the flag is guaranteed the whole line (no separate
flag pass, no fence). The reader spins on word 7 with a **volatile** load (uncached →
freshest fabric value; volatile prevents the `-O3` hoist that would otherwise spin on a
stale value under concurrency) and unpacks the 7 payload words. Wire efficiency 56/64 =
87.5%, so the bandwidth roof is `~57 × 7/8 ≈ 50 GB/s`.

### 2.4 One-message-in-flight boundary (grid barriers)

The single-in-flight constraint is enforced at the *logical-message* boundary by two
hand-rolled grid-wide barriers (generation counter, device-scope fence; every arriving
block fences its writes before announcing arrival, the last arriver resets the count and
bumps the generation to release the rest):

- **B mid-barrier** — B replies only after *every* B block has consumed the whole A→B
  message (spec: "only after the entire message is receiver-visible/consumed").
- **A end-barrier** — the round completes (and A stamps `t1`) only after *every* A block
  has the whole return message; it also re-aligns all A blocks for the next round's `t0`.

Inside a message the LL64 lines are distributed across the whole grid by grid-stride, so
they inject/drain **concurrently** — the barriers gate messages, not chunks. All
`NUM_SUB_EXECS` blocks of each kernel must be **co-resident** (persistent-kernel
requirement); every spin (flag poll and barrier) has an iteration budget that raises an
error flag so an over-subscribed or hung config **fails fast instead of deadlocking**.

### 2.5 Timing (single-GPU by construction)

Both `t0` and `t1` come from **A's `wall_clock64`** — A observes the return message
itself (it polls `fifoBA` in its own memory), so no clock is ever compared across GPUs.
A's block-0 leader stamps `t0` at the top of each round and `t1` after the end-barrier;
`T_RTT = t1 - t0`. Kernels are persistent (one launch runs all warmup + timed rounds),
so kernel-launch latency is entirely outside the timed region. The **best (min) RTT**
over the timed rounds is reported (least clock/PM noise); the mean is also emitted.

### 2.6 Validation (`VALIDATE=1`, default)

A and B send **distinct** deterministic patterns (`srcA = SpHash64(i)`,
`srcB = SpHash64(i) ^ 0xA5A5…`), so each direction is checked independently: after the
run, `recvB` must equal `srcA` (A→B path) and `recvA` must equal `srcB` (B→A path). Any
torn/stale/dropped line breaks the match; a barrier/poll timeout sets the error flag.
All swept configs PASS.

---

## 3. Environment knobs

| Env | Default | Meaning |
|-----|---------|---------|
| `SRC_GPU` / `DST_GPU` | `0` / `1` | initiator A / responder B |
| `NUM_SUB_EXECS` | `8` | threadblocks (CUs) per kernel; must be co-resident (comma list) |
| `BLOCKSIZES` | `256` | threadblock size (multiples of 64) |
| `SIZES` | `1K,16K,256K,1M` | message sizes (ignored if a bytes arg is given) |
| `NUM_MESSAGES` | `1000` | timed round trips per launch (best RTT reported) |
| `NUM_WARMUPS` | `200` | warmup round trips (excluded from timing) |
| `NUM_ITERATIONS` | `3` | timed relaunches per config (best RTT reported) |
| `VALIDATE` | `1` | validate both received buffers |

---

## 4. Results (MI355X, G0↔G1, 64 CU, blockSize 256)

One-way time `T(n)=RTT/2` and effective one-way BW `n/T(n)`; all configs PASS.

| size | RTT(us) | T=RTT/2(us) | one-way GB/s |
|-----:|--------:|------------:|-------------:|
| 56B    |   4.68 |   2.34 |  0.02 |
| 1008B  |   4.96 |   2.48 |  0.41 |
| 16KB   |   7.92 |   3.96 |  4.13 |
| 256KB  |  17.32 |   8.66 | 30.27 |
| 1MB    |  46.76 |  23.38 | 44.85 |
| 4MB    | 172.52 |  86.26 | 48.62 |
| 16MB   | 694.20 | 347.10 | 48.34 |
| 64MB   |2751.84 |1375.92 | 48.77 |

**Fit `T(n)=alpha+beta*n` over `n ≥ 1MB`:**

- `alpha ≈ 1.96 us` — effective one-way LL128 fill/drain + turnaround latency.
- `beta  ≈ 2.05e-5 us/byte` → `B_LL128 = 1/beta ≈ 48.8 GB/s`.

`B_LL128 ≈ 48.8` sits right on the LL64 wire-efficiency roof (`57 × 7/8 ≈ 50`) and below
the raw one-way XGMI roof (~57), exactly matching the `proto_roof`/`window_roof` LL64
plateaus — confirming that a single in-flight message still reaches the full protocol
bandwidth roof because its internal lines pipeline. The small-`n` region is the flat
`alpha` floor (a lone message's round-trip is latency-bound); the two regimes cross near
~256 KB where the payload term `beta*n` overtakes `alpha`.

![rtt_sweep](rtt_sweep.png)

---

## 5. Analysis & gotchas

- **`alpha` is the tail-fit intercept, not the smallest measured latency.** The measured
  small-`n` floor (~2.3 us at 56 B, rising toward ~4 us by ~32 KB) is slightly above the
  extrapolated `alpha ≈ 1.96 us`: the fixed per-round cost (grid barriers, flag
  round-trip, kernel spin) is not perfectly size-independent. `alpha` captures the
  asymptotically-relevant constant; the true completion-latency floor is read directly
  off the `WINDOW=1`-like left end of the curve.
- **`beta` needs enough CUs.** LL64 is one 64 B transaction per line, so filling the
  fabric needs many in-flight lines: at 8 CU the tail tops out ~30 GB/s, at 64 CU it
  reaches ~48.8 (the roof). Use `NUM_SUB_EXECS=64` for a `beta` that reflects the true
  `B_LL128`; lower CU counts measure a CU-limited slope.
- **Co-residency is mandatory.** The grid barriers deadlock if the `NUM_SUB_EXECS`
  blocks are not all simultaneously resident. The spin-timeout guard turns that into a
  fast FAIL rather than a hang — if a config FAILs with a huge/zero RTT, reduce
  `NUM_SUB_EXECS`.
- **Volatile poll is essential.** As in `streamwindow`, the concurrent reader must poll
  the LL64 flag with a `volatile` load; a plain nontemporal load is hoisted out of the
  spin under `-O3` and hangs. RAW-style acquire atomics are not used on the hot path.
- **One message in flight ≠ one line in flight.** The single-in-flight rule is a
  *logical-message* boundary (enforced by the barriers + monotonic seq); the LL64 lines
  within a message stream concurrently, which is why `beta` still hits the bandwidth
  roof rather than a message-rate wall.

---

## 6. How to run

```bash
# Headline: T(n) and n/T(n) vs size, with the alpha+beta*n tail fit (64 CU)
uv run experiments/pingpong_latency/rtt_sweep.py

# Re-render the PNG from the CSV without re-running the benchmark
uv run experiments/pingpong_latency/rtt_sweep.py --replot

# Direct preset invocation (human-readable table)
HIDE_ENV=1 SRC_GPU=0 DST_GPU=1 NUM_SUB_EXECS=64 SIZES=64,16K,1M,16M \
  NUM_MESSAGES=200 NUM_WARMUPS=50 ./TransferBench streampingpong
```

CSV schema (`rtt_sweep.csv`): `bytes, rtt_us, t_us, gbps, valid`
(`rtt_us` = best round trip, `t_us` = rtt/2, `gbps` = one-way `n/t`).

---

## 7. Ideas for further exploration

1. **CU sweep of `beta`** — sweep `NUM_SUB_EXECS` to show the tail slope rising from the
   CU-limited regime up to the `B_LL128` roof (the latency analog of `proto_cu_sweep`).
2. **Protocol comparison** — add SIMPLE/LL variants to compare `alpha` (turnaround) and
   `beta` (wire efficiency) across wire formats.
3. **Completion-latency floor** — a dedicated small-`n`, 1-CU run to resolve the true
   `WINDOW=1`-style round-trip floor separate from the tail-fit `alpha`.
4. **Barrier-cost ablation** — replace the hand-rolled grid barrier with cooperative-
   groups `grid.sync()` and quantify its contribution to `alpha`.
5. **ILP vs TLP** — *(done, see `ILP_TLP.md`)* sweep the per-thread `UNROLL` factor
   against CU count: ILP recovers +25–42 % only at a starved 1–2 CU budget and never beats
   the TLP-saturated best geometry, since the plateau is fabric-roof-limited.
