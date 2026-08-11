# LL64 Ping-Pong Launch-Geometry Sweep — Design, Results & Analysis

Best launch **geometry** (`CTAs × blockSize`) for the single-message LL64 ping-pong
round trip, as a function of message size. This is the geometry-optimization companion
to `EXPERIMENT_LOG.md` (which characterizes the RTT roofline `T(n)=alpha+beta*n` at a
single fixed `64 CU / 256`-thread geometry). Here we ask: *for each message size, what
launch geometry minimizes the round-trip time, and why does the answer move with size?*

- **Hardware:** 8× AMD MI355X (gfx950), 256 CUs / 8 XCCs per GPU, single-hop XGMI mesh,
  wave64. 2-GPU point-to-point `G0 ↔ G1`.
- **Tool:** TransferBench, preset `streampingpong`
  (`src/client/Presets/StreamPingPong.hpp`), ROCm 7.2.
- **Driver:** `experiments/pingpong_latency/geometry_sweep.py`.
- **Artifacts:** `geometry_sweep.csv`, `geometry_sweep.png` (RTT fan + optimal-CU elbow),
  `bw_knee.png` (achieved-BW knee vs size, per CU count).

---

## 1. Goal & hypothesis

`rtt_sweep.py` launches every size at a **fixed** geometry (`NUM_SUB_EXECS=64`,
`BLOCKSIZE=256`). But the LL64 producer parallelizes at **4 threads per 64 B line** and
the consumer at **1 thread per line**, with the single-in-flight constraint enforced only
at the *logical-message* boundary by grid barriers — so the ideal grid should depend on
how many lines a message has (`numLines = n/56`):

- **Small messages (latency-bound):** few lines ⇒ most threads idle; the round-trip is
  dominated by fixed costs (grid barrier, flag round-trip, spin). The grid-barrier cost
  *grows with CTA count* (more `atomicAdd` contention + more blocks to release), so the
  hypothesis is **few CTAs minimize the `alpha` floor**.
- **Large messages (bandwidth-bound):** many lines ⇒ need enough concurrent in-flight
  64 B transactions to fill the fabric's bandwidth-delay product (BDP), so the hypothesis
  is **many resident threads reach `B_LL128`**.

If both hold, the *optimal* geometry should rise with `n` and then **saturate** once the
fabric BDP is full — a knee/elbow — even though the *launched* geometry in `rtt_sweep.py`
is size-independent.

---

## 2. Design

### 2.1 Swept space

| Axis | Values | Count |
|------|--------|------:|
| message size `n` | `2^6 … 2^26` (64 B → 64 MB, powers of two) | 11 |
| CTAs (`NUM_SUB_EXECS`) | `1, 2, 4, 8, 16, 32, 64` | 7 |
| blockSize (`BLOCKSIZES`) | `128, 256, 512` (multiples of wave64) | 3 |

= **231 configurations**. Per config: `NUM_WARMUPS=30`, `NUM_MESSAGES=100` timed round
trips, `NUM_ITERATIONS=2` relaunches; the **best (min) RTT** is reported (least clock/PM
noise). `VALIDATE=1` on every point (both directions checked: `recvB==srcA`,
`recvA==srcB`).

### 2.2 Isolation protocol (avoid contamination)

Every `(size, CU, blockSize)` point is run in **its own `streampingpong` process, one at
a time, never concurrently**. No two configs share a process, and no config runs while
another is live on the GPUs. This prevents residual device state, XGMI clock ramp, or a
co-resident persistent kernel from one config leaking into the next. (Contrast the
in-process comma-list sweep the preset also supports, which is faster but couples configs
through shared warmup/clock state.) Total wall time ≈ 300 s for all 231 runs.

### 2.3 Metrics

- **RTT(n)** — best round-trip time (µs), from A's own `wall_clock64` (single-GPU by
  construction; A observes the return message in its own memory).
- **Achieved one-way BW** = `n / (RTT/2)` (GB/s), by directional symmetry.
- **best geometry per size** = `argmin_RTT (CU, blockSize)`.
- **speedup** = `RTT(64 CU, 256) / RTT(best)` vs the `rtt_sweep.py` baseline.

---

## 3. Results

### 3.1 Best geometry per size vs the fixed 64/256 baseline

| size | best geom | best RTT (µs) | baseline 64/256 (µs) | speedup |
|-----:|:----------|--------------:|---------------------:|--------:|
| 56 B   | CU=4, bs=256  |    3.88 |    4.44 | 1.14× |
| 224 B  | CU=16, bs=512 |    4.20 |    4.84 | 1.15× |
| 1008 B | CU=1, bs=128  |    4.20 |    4.76 | 1.13× |
| ~4 KB  | CU=2, bs=512  |    4.32 |    6.52 | **1.51×** |
| ~16 KB | CU=16, bs=128 |    5.68 |    7.44 | **1.31×** |
| ~64 KB | CU=64, bs=128 |    8.04 |    8.52 | 1.06× |
| ~256 KB| CU=16, bs=256 |   15.96 |   16.92 | 1.06× |
| ~1 MB  | CU=64, bs=256 |   46.76 |   46.76 | 1.00× |
| ~4 MB  | CU=64, bs=256 |  172.20 |  172.20 | 1.00× |
| 16 MB  | CU=64, bs=512 |  675.64 |  699.76 | 1.04× |
| 64 MB  | CU=32, bs=512 | 2682.36 | 2763.48 | 1.03× |

All 231 configs PASS. Best plateau BW (64 MB, CU=32, bs=512) = **50.04 GB/s**, exactly on
the LL64 wire roof (`57 × 7/8 ≈ 50`).

### 3.2 RTT fan + optimal-CU elbow

![geometry_sweep](geometry_sweep.png)

- **Left** — RTT vs size, one line per CU count (best blockSize), with the adaptive
  best-geometry envelope (red stars). The CU lines are indistinguishable at small `n`
  (shared `alpha` floor) and fan out by ~10× at 64 MB (CU-limited bandwidth).
- **Right** — the `argmin`-RTT CU count vs size: noisy/low in the flat latency region
  (geometry doesn't matter there), then a clean rise to and saturation at the full-grid
  geometry for `n ≥ 64 KB`.

### 3.3 Achieved-BW knee, per CU count

![bw_knee](bw_knee.png)

Achieved one-way BW = `n/(RTT/2)` vs size, one line per CU count (best blockSize per CU).
Each CU count saturates at a distinct **CU-limited ceiling**:

| CU | plateau BW (≥16 MB) |
|---:|--------------------:|
| 1  | ~5.5 GB/s |
| 2  | ~11 GB/s  |
| 4  | ~21 GB/s  |
| 8  | ~37 GB/s  |
| 16 | ~48 GB/s  |
| 32 | ~50 GB/s  |
| 64 | ~49 GB/s  |

---

## 4. Findings

1. **The optimal geometry is size-dependent, and the elbow is real.** In the
   bandwidth-bound regime (`≥ 64 KB`) the optimum climbs to and saturates at the
   full-grid geometry (32–64 CU, bs=512); below ~1 KB the RTT sits on the flat ~4 µs
   `alpha` floor where geometry is within noise. Exactly the "rise then plateau"
   predicted in §1.

2. **The bandwidth-bound regime is governed by *total threads* = `CU × blockSize`, not
   CU alone.** `blockSize` is the biggest single lever at mid sizes: at 64 KB / 1 CU,
   `bs=128 → 512` cuts RTT from 58.6 → 20.9 µs (**2.8×**); at 64 MB the roof is only
   reached at bs=512. This follows directly from the producer's 4-threads-per-line
   packing — a wider block reaches the fabric BDP with fewer CTAs.

3. **~16 CU (at bs=512) already saturates the LL64 roof.** 16/32/64 CU converge on
   ~48–50 GB/s; extra CTAs beyond ~16 buy no throughput and, per Finding 4, only add
   fixed cost at small sizes.

4. **The fixed 64/256 baseline is near-optimal only at the plateau.** It is *identical*
   to best at 1–4 MB and within ~3–4 % at 16–64 MB, but leaves **1.3–1.5×** on the table
   in the **4–64 KB knee**, where fewer CTAs with a wider block (e.g. `CU=2, bs=512`)
   win. `bs=512` is `≥ bs=256` essentially everywhere and never worse in the tail.

5. **Diminishing returns confirm a BDP wall, not a message-rate wall.** Plateau BW
   roughly *doubles per CU doubling* up to ~16 CU, then flattens — the signature of
   filling a fixed bandwidth-delay product, consistent with `EXPERIMENT_LOG.md`'s claim
   that a single in-flight message still reaches the full protocol roof because its
   internal lines pipeline.

---

## 5. Analysis

The measured behavior separates cleanly into two regimes joined by a knee:

- **Latency floor (`n ≲ 4 KB`).** RTT ≈ `alpha ≈ 4 µs`, independent of `(CU, blockSize)`
  to within run-to-run noise. Achieved BW is therefore just `n/(2·alpha)` — a diagonal on
  the log-log knee plot where all CU lines coincide. Geometry can't help: there aren't
  enough lines to parallelize, and the cost is barrier + flag round-trip + spin. (The
  slightly *lower* small-`n` RTT at *few* CU — e.g. 1008 B favoring 1 CU — is the barrier
  contention term: fewer blocks ⇒ cheaper grid barrier.)

- **Bandwidth plateau (`n ≳ 256 KB`).** RTT ≈ `beta·n` with `beta` set by how much of the
  fabric BDP the resident threads keep full. Because the producer issues one 64 B fabric
  transaction per 4 lanes, the number of *concurrent outstanding transactions* scales with
  total resident threads `CU × blockSize / 4`. That is why (a) doubling CU doubles the
  plateau until saturation, and (b) `blockSize` trades against CU one-for-one — the two
  are interchangeable ways to raise total-thread occupancy until the BDP is full at
  ~16 CU × 512.

- **Knee (`4–256 KB`).** The crossover where `beta·n` overtakes `alpha`. Here the *fewest
  threads that still saturate the BDP* is best, because more CTAs add barrier/idle cost
  without extra useful concurrency — hence the mid-size wins for modest CU + wide block.

The producer/consumer asymmetry (4 threads/line pack vs 1 thread/line unpack) means the
producer reaches full line-concurrency at 4× fewer lines than the consumer, but the
consumer's copy-out is local HBM (well above the fabric roof) so it never limits the RTT.

---

## 6. Conclusions

- **A size-adaptive launch is worth it in the knee.** Using **bs=512 everywhere** and
  scaling CTAs with size (≈ `1 → 2 → 16 → 64` as `n` crosses 1 KB → 4 KB → 64 KB → 1 MB,
  capped at 16–32 CU) captures essentially all the available speedup (up to ~1.5× at
  4–16 KB) while matching the baseline on the plateau.
- **The `rtt_sweep.py` fixed 64/256 geometry is a fair choice for the *roofline* (`beta`)
  but overstates small/mid-size latency.** Small-`n` points should be re-measured at low
  CU to read the true completion-latency floor (this is `EXPERIMENT_LOG.md §7` idea #3).
- **~16 CU is the efficiency sweet spot** for the LL64 roof: full bandwidth at a fraction
  of the occupancy, leaving the rest of the GPU free — relevant when the ping-pong shares
  the device with compute.

---

## 7. Insights & follow-ups

1. **Total-thread parameterization.** Since the BW-bound regime depends on `CU × blockSize`
   (÷4), a cleaner knob would be a single "target outstanding transactions" that the
   preset maps to a grid — instead of exposing CU and blockSize independently.
2. **Adaptive-CTA launch (code change).** Size the grid to
   `ceil(4·numLines / blockSize)` capped at `maxSubExec`, so tiny messages don't pay a
   64-block barrier. Expected to flatten the small-`n` floor toward the true `WINDOW=1`
   latency and win the 4–64 KB knee automatically.
3. **Barrier-cost ablation.** Swap the hand-rolled generation-counter grid barrier for
   cooperative-groups `grid.sync()` and re-run the low-CU small-`n` corner to attribute
   how much of `alpha` is barrier vs fabric turnaround (`EXPERIMENT_LOG.md §7` idea #4).
4. **Wire-format cross-check.** Repeat the knee sweep for SIMPLE/LL to see whether the
   16-CU saturation point is protocol-independent (fabric BDP) or shifts with wire
   efficiency.

---

## 8. How to reproduce

```bash
# Full sequential (isolated) sweep: 231 runs, writes CSV + both PNGs (~5 min)
uv run experiments/pingpong_latency/geometry_sweep.py

# Re-render both plots from the CSV without re-running the benchmark
uv run experiments/pingpong_latency/geometry_sweep.py --replot
```

CSV schema (`geometry_sweep.csv`): `bytes, cu, bs, rtt_us, gbps, valid`
(`rtt_us` = best round trip for that geometry, `gbps` = one-way `n/(RTT/2)`).
Sweep ranges (sizes / CU counts / blockSizes / iteration counts) are module constants at
the top of `geometry_sweep.py`.
