# Window Injection-Rate Roofline — Experiment Log & Reference

Message **injection / delivery-rate** roofline of a finite-`WINDOW` GPU→GPU FIFO ring
with credit-based backpressure, measured on an 8× AMD MI355X (gfx950) system with a new
TransferBench preset (`streamwindow`). This is the third member of the streaming-roof
family:

- `experiments/stream_roof/` — raw one-way **injection bandwidth** of a plain copy
  kernel (no handshake, no window): the ~57 GB/s fabric roof.
- `experiments/proto_roof/` — application-usable **injection bandwidth** of RCCL-style
  staging protocols with **unlimited credit** (FIFO holds the whole message, producer
  never wraps): the wire-format roof (~55/28/50 GB/s for SIMPLE/LL/LL64).
- `experiments/window_roof/` (**this**) — **message injection/delivery RATE** of a
  **finite-window ring with backpressure**: how the sustained rate rises with the ring
  credit `WINDOW` from 1 (completion latency) to a plateau (sustainable roof), swept
  over message size, window, CU count, protocol, and memory type.

- **Hardware:** 8× MI355X (gfx950), 256 CUs / 8 XCCs per GPU, single-hop XGMI mesh.
- **Tool:** TransferBench v1.69, preset `streamwindow`
  (`src/client/Presets/StreamWindow.hpp`), ROCm 7.2.
- **Scope:** 2-GPU point-to-point, GPU-executed paired persistent kernels, one direction.
- **Artifacts in this directory:**
  - `window_sweep.py` — headline chart: producer injection rate (Mmsg/s) vs `WINDOW`,
    one line per message size (fixed protocol/CU). Outputs `window_sweep.csv/.png`.
  - `msgsize_sweep.py` — payload BW (GB/s) vs message size at a fixed large `WINDOW`,
    one line per protocol, with the raw `stream_roof` copy roof overlaid. Outputs
    `msgsize_sweep.csv/.png`.
  - `cu_sweep.py` — injection rate vs `WINDOW`, one line per producer/consumer CU count
    (fixed message size). Outputs `cu_sweep.csv/.png`.

---

## 1. Goal

Measure the **message injection-rate roofline** `R(WINDOW)` of a coupled producer→consumer
ring. Unlike `proto_roof` (which gives the producer *unlimited credit* and reports a single
injection BW), this experiment models a **real finite queue**: the producer may only have
`WINDOW` messages in flight before it must wait for the consumer to free a slot. Report:

- `WINDOW=1` — the **completion latency** point (`1/R` = per-message round-trip time),
- the **plateau** reached as `WINDOW` grows past the bandwidth-delay product (BDP) — the
  **sustainable message-injection/delivery roof**,
- the shape of the transition, and its dependence on message size, CU count, and protocol.

Two rates are reported, both from the **producer's own clock** (see §3.4):
`injection_Mmsg/s = K / (publish time of message K)` and
`delivery_Mmsg/s  = K / (time the producer observes the consumer ack for message K)`.

---

## 2. Design

### 2.1 Why a new preset (not `streamproto`, not config lines)

The core TransferBench transfer path has no cross-transfer synchronization and cannot
couple a producer to a consumer, so ordinary config lines cannot express a windowed ring.
The existing `streamproto` preset *does* couple a producer/consumer, but it is the wrong
tool here for three structural reasons:

1. **Unlimited credit.** Its FIFO holds the entire message, so the producer never wraps
   and never waits on the consumer — there is no window and no backpressure.
2. **Sequential, not concurrent.** It launches the producer, `hipStreamSynchronize`s,
   then launches the consumer. A window/latency experiment *requires* both kernels
   running at once so the consumer can free slots while the producer fills them.
3. **Single BW number.** It reports one injection BW, not a rate-vs-window curve.

`streamwindow` is therefore a standalone preset that reuses `StreamProto.hpp`'s device
primitives (`SpStoreNT64`/`SpLoadNT64`/`SpStoreRelease64`/`SpLoadAcquire64`, `SpHash64`)
but implements a genuinely different machine.

### 2.2 The ring (per block-pair)

Work is partitioned into `N = NUM_SUB_EXECS` **independent producer/consumer block-pairs**,
each owning its own ring (the same disjoint-subexecutor style as `stream_roof`). Per pair:

- **payload FIFO** — `WINDOW * MSG_SIZE` bytes in **destination-GPU** memory (producer
  remote-writes, consumer local-reads).
- **`ready_seq[WINDOW]`** — in **destination-GPU** memory (consumer polls locally,
  producer remote-writes on publish). Used by RAW only; LL/LL64 embed the flag in the line.
- **`consumed_seq[WINDOW]`** — in **source-GPU** memory (producer polls locally for
  backpressure and delivery timing, consumer remote-writes on ack).

This placement mirrors NCCL head/tail pointers: **every poller reads local memory**, and
each side does its slow work (remote writes) rather than remote polling.

Slot for the `m`-th message is `i = m % WINDOW`; the published sequence value is `m+1`
(monotonic, no hot-path re-zeroing). A slot is "fresh for message m" iff its flag `== m+1`,
and "free to overwrite" iff `consumed_seq[i]` has reached the value from `WINDOW` messages
ago (`>= m+1 - WINDOW`).

### 2.3 Concurrent persistent kernels

- The **consumer** is launched first (async, dst GPU). Each consumer block increments a
  system-scope readiness counter in source-GPU memory, then enters its drain loop.
- The **producer** is launched second (async, src GPU). Its leader spins until the
  readiness counter reaches `gridDim.x` (all consumer blocks resident) before doing
  anything timed — so no producer block ever stalls on a not-yet-scheduled consumer.
- **Neither stream is synchronized until both kernels have been launched** (the host
  issues both launches, then `hipStreamSynchronize`s both only at the end). Both kernels
  loop internally over all `K` messages (persistent), so kernel-launch latency is entirely
  outside the timed region.

### 2.4 Producer / consumer loops

```
producer(m):                              consumer(m):
  i = m % WINDOW                            i = m % WINDOW
  wait consumed_seq[i] >= m+1-WINDOW        acquire-poll flag(i) == m+1
  copy MSG_SIZE payload into slot i         consume + XOR-validate payload
  ensure payload visibility (protocol)      release-publish consumed_seq[i] = m+1
  release-publish flag(i) = m+1
  advance m
```

### 2.5 Protocols (env `PROTOCOL`)

| Protocol | Payload store | Ordering / ready signal | FIFO memory | Wire eff. |
|----------|---------------|-------------------------|-------------|-----------|
| **RAW** | plain vectorized copy (u64) | `__threadfence_system()` then release `ready_seq` | fine-grained | 100% |
| **RAW_NOFENCE** | plain copy | release `ready_seq` **without** the explicit fence (diagnostic) | fine-grained | 100% |
| **LL** | dual-flag 16 B line (2× NT stores) | embedded flag, **no fence** | uncached | 50% |
| **LL64** | 4-lane coalesced 64 B line | inline flag (word 7), **no fence** | uncached | 87.5% |

**On the "raw copy without signaling" question.** A per-slot ready signal is *mandatory*
in a finite ring — it is the definition of message delivery, not protocol overhead.
What is optional is (a) the pack/unpack of the LL wire format, and (b) the
`__threadfence_system()` needed to order the payload *before* a *separate-address* flag.
RAW keeps the fence and a separate flag (the minimal correct "plain copy" ring); LL/LL64
drop the fence by embedding the flag in the payload line so data and flag land in one
atomic transaction. There is **no correct** "no pack, no fence, separate flag" option;
`RAW_NOFENCE` exists only as a diagnostic (see §5.3).

### 2.6 Timing and metrics (single-GPU by construction)

All reported rates use the **producer's `wall_clock64`** only — the delivery ack is
observed *by the producer* (it polls `consumed_seq`), so no clock is ever compared across
GPUs. The producer's leader stamps, and blocks aggregate via `atomicMin`/`atomicMax`:

- `t0` after warmup, before the first timed message,
- `t_inject` when the last timed message `K` is *published*,
- `t_deliver` when the producer *observes* the consumer ack for message `K`.

With `K` = aggregate timed messages across the `N` block-pairs:
`injection_Mmsg/s = K / (t_inject-t0)`, `delivery_Mmsg/s = K / (t_deliver-t0)`,
`payload_GB/s = K * MSG_SIZE / (t_deliver-t0)`.

### 2.7 Validation (`VALIDATE=1`, default)

The consumer XORs every consumed payload word into a per-block accumulator (order-independent,
and cheap enough that the consumer never becomes the bottleneck). Block `b` reads a
block-shifted source slice (`slot = (m+b) % srcSlots`) so the `N` rings do not all move
identical data. The host computes the reference XOR from the deterministic `SpHash64`
source pattern (per-slot XOR weighted by read-count parity). Any torn/stale/dropped word
breaks the match. Sequence continuity is enforced implicitly (each slot is polled for the
*exact* expected sequence), and every spin loop has an iteration budget that raises a
timeout error flag so a stalled config **fails fast instead of hanging the sweep**.

---

## 3. Environment knobs

| Env | Default | Meaning |
|-----|---------|---------|
| `PROTOCOL` | `RAW,LL64` | protocols to test (RAW, RAW_NOFENCE, LL, LL64) |
| `SRC_GPU` / `DST_GPU` | `0` / `1` | producer / consumer GPU |
| `NUM_SUB_EXECS` | `8` | independent ring block-pairs per kernel (CU sweep, comma list) |
| `BLOCKSIZES` | `256` | threadblock size (multiples of 64) |
| `WINDOWS` | `1,2,4,...,1024` | ring window sizes (credit) to sweep |
| `SIZES` | `4K` | message sizes (ignored if a bytes arg is given) |
| `NUM_MESSAGES` | `20000` | timed messages per block (`K`, should be `>> WINDOW`) |
| `NUM_WARMUPS` | `2000` | warmup messages per block (excluded from timing) |
| `NUM_ITERATIONS` | `5` | timed relaunches per config (best rate reported) |
| `WORKING_SET_MB` | `64` | source working-set target (avoid cache replay) |
| `SRC_CAP_MB` | `512` | cap on the source buffer size |
| `VALIDATE` | `1` | XOR-validate consumed payload + check error flags |

---

## 4. Results (MI355X, G0→G1, blockSize 256)

All configs below PASS validation.

### 4.1 Injection rate vs window (`window_sweep.png`, RAW, 8 CU)

Producer injection rate (Mmsg/s):

| WINDOW | 256B | 1KB | 4KB | 16KB | 64KB |
|-------:|-----:|----:|----:|-----:|-----:|
| 1      | 2.00 | 2.04 | 1.84 | 1.02 | 0.33 |
| 2      | 2.95 | 3.03 | 2.79 | 1.64 | 0.49 |
| 8      | 2.93 | 3.01 | 2.81 | 1.64 | 0.50 |
| 64     | 2.94 | 3.02 | 2.80 | 1.63 | 0.50 |
| 1024   | 2.93 | 3.04 | 2.83 | 1.65 | 0.50 |
| 4096   | 3.02 | 3.07 | 2.96 | 1.69 | 0.50 |

- **`WINDOW=1` is the latency floor.** With one credit the producer serializes on the
  full producer→consumer→ack round-trip: ~2 Mmsg/s (~0.5 µs/msg) for small messages,
  falling to 0.33 Mmsg/s (~3 µs/msg) at 64 KB as the payload copy dominates the RTT.
- **The plateau is reached almost immediately** — by `WINDOW=2` at 8 CU. A single extra
  credit is enough to hide the round trip because the **aggregate** in-flight credit is
  `CU * WINDOW`; with 8 CUs the link's small BDP is already covered at `WINDOW=2`.
  Increasing `WINDOW` to 4096 barely moves the plateau (< 5%). This is the meaningful
  **sustainable message-injection roof**.

![window_sweep](window_sweep.png)

### 4.2 Payload roof vs message size (`msgsize_sweep.png`, WINDOW=256, 16 CU)

Application-usable payload BW (GB/s) at a fixed window `>> BDP`:

| size | RAW | LL | LL64 |
|-----:|----:|---:|-----:|
| 512B | 2.4 | 7.5 | 3.4 |
| 4KB  | 18.6| 26.8| 28.6 |
| 16KB | 39.0| 28.0| 45.0 |
| 64KB | 44.4| 28.2| 44.0 |
| 256KB| 46.9| 28.3| 41.4 |
| 1MB  | 48.7| 28.1| 39.2 |

- **The protocol plateaus match `proto_roof`:** RAW approaches the raw ~57 GB/s roof
  (~49 at 1 MB), LL is wire-efficiency-bound at ~28 (8 B payload in a 16 B line = 50%),
  LL64 reaches ~45 (56/64 = 87.5%). The windowed ring pays the same wire cost as the
  unlimited-credit `proto_roof`, confirming the harness.
- **At small messages the windowed roofs sit ABOVE the raw `stream_roof` line.** This is
  not an error: `stream_roof` measures one *single-pass* copy per size (each paying a full
  per-transfer fence + launch-clamp), whereas the windowed ring **pipelines** thousands of
  small messages back-to-back, so its per-message rate is higher. The curves converge to
  the fabric roof once the payload dominates. LL/LL64 lead RAW below ~4 KB (finer,
  fence-free publishing injects sooner) exactly as in `proto_roof`.

![msgsize_sweep](msgsize_sweep.png)

### 4.3 Injection rate vs window and CU count (`cu_sweep.png`, LL64, 4KB)

Plateau injection rate (Mmsg/s, median over the largest windows) by CU count:

| CU | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|----|--:|--:|--:|--:|---:|---:|---:|
| Mmsg/s | 0.47 | 0.94 | 1.86 | 3.71 | 7.13 | 10.70 | 11.13 |

- **The plateau scales ~linearly with CU count up to ~16, then saturates** (~11 Mmsg/s at
  32–64 CU) as the single XGMI link fills. Each block-pair is an independent ring, so more
  CUs = more independent in-flight messages = higher aggregate injection rate.
- **The latency→plateau knee stays at `WINDOW=2` for every CU count** — again because the
  aggregate credit `CU * WINDOW` covers the link BDP with a single extra slot once several
  rings run in parallel. At 1 CU the `WINDOW=1` latency deficit is largest (0.32 vs 0.47).

![cu_sweep](cu_sweep.png)

---

## 5. Analysis & gotchas

### 5.1 What the window sweep actually measures

`R(WINDOW) ≈ min(WINDOW / RTT_msg, R_plateau)` **per block**, aggregated over `N` blocks.
The `WINDOW=1` value is `1/RTT_msg` (completion latency); the plateau `R_plateau` is set by
the protocol's per-message injection cost (fence/wire-format) and, ultimately, the fabric.
Because credit is aggregated across CUs, the *interesting* knob for the knee is `CU*WINDOW`,
not `WINDOW` alone — which is why the plateau is reached at `WINDOW=2` for all CU counts ≥ 2.

### 5.2 The volatile-poll bug (essential correctness note)

The first cut polled the LL/LL64 embedded flag with `__builtin_nontemporal_load`, which is
a **cache hint, not a volatility guarantee**. Under `-O3` the compiler hoisted the load out
of the spin loop, so the *concurrent* consumer spun forever on the stale initial value and
every LL/LL64 config hung/timed out. This never surfaced in `proto_roof`/`streamproto`
because there the consumer runs *after* the producer (sequential), so the first load already
saw fresh data. The fix (`SwPoll64`) forces a re-read every iteration via a `volatile`
load — which, on the **uncached** FIFO, reads the freshest fabric value, exactly RCCL's
`volatile` `readLL` pointer. **Any concurrent spin-poll of plain (non-atomic) memory must
use a volatile/atomic load.** RAW was immune because it polls via a system-scope acquire
atomic (`SpLoadAcquire64`), which is never hoisted.

### 5.3 RAW vs RAW_NOFENCE

`SpStoreRelease64` is itself a system-scope *release* atomic, which already orders the prior
payload stores before the flag becomes visible. So `RAW_NOFENCE` (which only drops the
*explicit* `__threadfence_system`) is, on gfx950, still correctly ordered and passes
validation — it is a hair faster and useful to show that the release store carries the
ordering. A truly unordered separate-flag copy (no release, no fence) would be required to
demonstrate torn reads; we deliberately do **not** ship that, since it has no legitimate use.

### 5.4 Even-`N` XOR cancellation (validation gotcha)

With all block-pairs moving identical data, a global XOR cancels to 0 for even `N` and would
"pass" degenerately. The fix is the per-block source shift (`slot=(m+b)%srcSlots`) plus a
host reference that tallies per-slot read-count parity across all `N` blocks. Keep these in
sync if you change the source-indexing scheme.

### 5.5 Other notes

- **`WINDOW` is per-block credit; aggregate in-flight is `CU * WINDOW`.** The plots label
  this explicitly. To probe a *single* ring's BDP, run `NUM_SUB_EXECS=1`.
- **`NUM_MESSAGES` must be `>> WINDOW`** so the timed region is steady-state, not fill/drain.
  The default `K=20000` dwarfs even the largest swept window (4096).
- **Source working set > cache.** `WORKING_SET_MB` (default 64) sizes the source buffer so
  the producer reads fresh data each message and we never measure cache replay; block `b`
  additionally reads a shifted slice.
- **`RAW`/`RAW_NOFENCE` use a fine-grained FIFO; `LL`/`LL64` use uncached** (cache-bypassing,
  immediately fabric-visible) FIFO — matching the ordering mechanism each relies on.
- **Best-of-`NUM_ITERATIONS`.** Each config is relaunched `NUM_ITERATIONS` times (state
  reset each time; seq restarts at 1) and the best (max-rate) sample is reported, robust to
  XGMI power-management noise.

---

## 6. How to run

```bash
# Headline: injection rate vs WINDOW, one line per message size (RAW, 8 CU)
uv run experiments/window_roof/window_sweep.py

# Payload roof vs message size at fixed large WINDOW, one line per protocol
uv run experiments/window_roof/msgsize_sweep.py

# Injection rate vs WINDOW, one line per CU count (LL64, 4 KB)
uv run experiments/window_roof/cu_sweep.py

# Re-render any PNG from its CSV without re-running the benchmark
uv run experiments/window_roof/window_sweep.py  --replot
uv run experiments/window_roof/msgsize_sweep.py --replot
uv run experiments/window_roof/cu_sweep.py      --replot

# Direct preset invocation (human-readable table)
HIDE_ENV=1 PROTOCOL=RAW,LL,LL64 SIZES=4K WINDOWS=1,2,4,8,64,1024 \
  NUM_SUB_EXECS=8 NUM_MESSAGES=20000 NUM_WARMUPS=2000 ./TransferBench streamwindow
```

Each script is self-contained (`uv` PEP-723 inline deps: matplotlib, numpy) with all
knobs at the top. CSV schemas:

- `window_sweep.csv`: `proto, bytes, window, se, bs, inject, deliver, gbps, valid`
- `msgsize_sweep.csv`: `proto, bytes, window, inject, deliver, gbps, valid`
- `cu_sweep.csv`: `proto, bytes, window, se, inject, deliver, gbps, valid`

(`inject`/`deliver` are Mmsg/s; `gbps` is injection-elapsed payload GB/s.)

---

## 7. Ideas for further exploration

1. **Single-ring BDP** — `NUM_SUB_EXECS=1` and a fine `WINDOWS` sweep to resolve one ring's
   latency→plateau knee (which sits above `WINDOW=2` without CU-level credit aggregation).
2. **Larger messages / smaller CU** — push the payload-bound regime where `WINDOW` matters
   more (bigger per-message RTT → larger BDP → later knee).
3. **Uncached vs fine-grained RAW ring** — swap the RAW FIFO memory type to quantify the
   destination cache-eviction effect seen in `stream_roof`'s knob sweep.
4. **Bidirectional rings** — run G0→G1 and G1→G0 rings concurrently and compare the
   aggregate injection rate to 2× the one-way roof.
5. **Delivery vs injection gap** — at small `WINDOW` and large messages the `deliver` column
   should trail `inject` by roughly the drain of the last window; plot the gap explicitly.
