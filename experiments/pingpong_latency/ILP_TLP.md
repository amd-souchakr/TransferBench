# LL64 Ping-Pong: Instruction-Level vs Thread-Level Parallelism

Does adding **instruction-level parallelism (ILP)** — each thread keeping several remote
64 B transactions in flight via `#pragma unroll` — buy anything **beyond** the best launch
*geometry* found by `GEOMETRY_SWEEP.md` (which tuned **thread-level parallelism**,
`CU × blockSize`, only)? This is the ILP companion to that geometry study, on the same
single-message LL64 ping-pong (`streampingpong`, `EXPERIMENT_LOG.md`).

- **Hardware / tool:** 8× AMD MI355X (gfx950), single-hop XGMI, ROCm 7.2, TransferBench
  preset `streampingpong` (`src/client/Presets/StreamPingPong.hpp`), 2-GPU `G0 ↔ G1`.
- **Drivers:** `ilp_knee.py` (BW-vs-size for selected `(CU, UNROLL)` pairs),
  `ilp_sweep.py` (`CU × UNROLL` grid at fixed size).
- **Artifacts:** `ilp_knee.csv` / `ilp_knee.png`, `ilp_sweep.csv` / `ilp_sweep.png`.

---

## 1. Goal & hypothesis

Bytes-in-flight on the fabric factor as

    bytes_in_flight = (resident_threads / 4) × (outstanding_stores_per_thread) × 16 B

The producer packs one 64 B line from 4 consecutive lanes, hence the `/4`. The geometry
sweep only moved the **first** factor (TLP). The hot loops issue **one** 16 B store per
grid-stride iteration, so the second factor is ~1. The **ILP** lever raises the second
factor independently of thread count.

**Hypothesis:** if the mid-range knee is *issue*-limited, more per-thread ILP should reach
the LL64 wire roof (~50 GB/s) at **fewer CUs** — trading TLP for ILP — and possibly lift
the issue-limited mid-range, beating the geometry-only best.

---

## 2. Code change — the `UNROLL` knob

Added a compile-time template parameter `UNROLL ∈ {1,2,4,8}` (env `UNROLL`, default `1` =
byte-identical to the original) to both LL64 hot paths in `StreamPingPong.hpp`:

- **Producer** (`PpLL64Produce<UNROLL>`): each thread computes `UNROLL` independent 16 B
  units and issues their remote stores back-to-back → `UNROLL` stores in flight per thread
  (memory-level parallelism) instead of 1.
- **Consumer** (`PpLL64Consume<UNROLL>`): each thread keeps `UNROLL` lines "open," polling
  all their inline flags every spin and copying each as it lands (per-thread
  arrival-latency hiding).

`UNROLL=1` reproduces the single-store grid-stride loop exactly, so the geometry-sweep
baseline is preserved.

---

## 3. Method

- **Isolation (same protocol as the geometry sweep):** every `(size, CU, UNROLL)` point runs
  in its **own** `streampingpong` process, one at a time, never concurrently — no residual
  device state, clock ramp, or co-resident kernel leaks between configs.
- **Timing:** `NUM_MESSAGES=200`, `NUM_WARMUPS=50`, `NUM_ITERATIONS=3`; **best (min) RTT**
  reported. `VALIDATE=1` on every point (both directions). `bs=512` (the geometry-sweep
  best-everywhere block).
- **Sweeps:** `ilp_knee.py` — 1 K…16 M × `{(1,1),(1,8),(2,1),(2,8),(4,1),(4,8),(8,1),(8,8),
  (16,1),(16,8)}` (80 runs). `ilp_sweep.py` — 16 K…4 M × `CU∈{1..64} × UNROLL∈{1,2,4,8}`
  (140 runs). **All 220 configs PASS.**

---

## 4. Results

### 4.1 ILP lift vs CU (one-way GB/s, `UNROLL=1 → 8`, `bs=512`)

| CU | 256 KB | 1 MB | 16 MB |
|---:|:--|:--|:--|
| 1  | 8.9 → 11.2 (**+26 %**) | 9.5 → 13.5 (**+42 %**) | 9.8 → 11.2 (**+14 %**) |
| 2  | 16.0 → 20.0 (**+25 %**) | 18.3 → 23.6 (**+29 %**) | 19.1 → 21.8 (**+14 %**) |
| 4  | 24.3 → 25.3 (+4 %) | 33.2 → 33.4 (+1 %) | 36.6 → 37.5 (+3 %) |
| 8  | 30.1 → 25.4 (−16 %) | 42.5 → 41.0 (−4 %) | 48.8 → 47.3 (−3 %) |
| 16 | 31.1 → 28.7 (−8 %) | 45.1 → 42.9 (−5 %) | 50.1 → 49.2 (−2 %) |

### 4.2 The ILP-vs-TLP knee

![ilp_knee](ilp_knee.png)

Solid = `UNROLL=1` (TLP only), dashed = `UNROLL=8` (ILP), color = CU count. The dashed
curve rides **above** its solid twin only at low CU (1–2) in the mid/large range; the gap
shrinks to zero by ~4 CU and goes slightly negative by 8–16 CU, where all pairs sit on the
~50 GB/s roof. At small `n` (≤16 KB) every curve collapses together.

### 4.3 `CU × UNROLL` grid

![ilp_sweep](ilp_sweep.png)

Every `UNROLL` curve saturates at the **same** ~48–50 GB/s roof and at the **same** ~8–16
CU knee; ILP lifts the low-CU points but does not move the saturating-CU knee left.

---

## 5. Findings

1. **ILP is a vertical lift at starved TLP, not a leftward shift of the knee.** At 1–2 CU
   it recovers **+25–42 %** of the bandwidth lost to too-few threads (mid/large messages);
   by 4 CU the gain is ~single-digit and by 8–16 CU it is slightly **negative**.
2. **It never beats the geometry-only best.** No `(CU, UNROLL)` combination exceeds the LL64
   wire roof (~50 GB/s, reached by 16 CU / `UNROLL=1`). The plateau is fabric-limited, so
   ILP cannot raise it.
3. **Small messages see nothing.** For `n ≤ 16 KB` there are fewer lines than threads (one
   thread per line already), so the unroll never fires; `UNROLL=8` is even marginally slower
   from loop-remainder overhead.
4. **Only `UNROLL=8` is worth using; small factors hurt.** `UNROLL=2/4` are erratic and
   often *below* `UNROLL=1` at low CU (e.g. 1 MB / 1 CU: `U1=9.5`, `U2=7.2`, `U4=9.2`,
   `U8=13.5`) — too few independent stores to hide latency while still paying register /
   consumer-poll overhead.

---

## 6. Analysis

The result is a clean corollary of the geometry sweep's two regimes:

- **Plateau (`≥256 KB`, ≥8 CU):** fabric-roof-limited. Bytes-in-flight already fill the
  BDP via TLP alone, so extra per-thread stores add nothing and the extra state costs a few
  percent.
- **Knee / floor (`≤64 KB`):** *line-count*-limited at the winning geometries
  (`numLines·4 ≤ CU·blockSize`), so each unit already has its own thread — ILP has no
  spare lines to overlap.
- **Issue-limited corner (low CU, large `n`):** the *only* place a thread owns many units.
  Here ILP genuinely helps, converting per-thread store latency into concurrency — but this
  corner is off the best-geometry Pareto front (you would simply add CUs).

So the TLP↔ILP tradeoff is real but **asymmetric**: TLP fills the fabric on its own, and
ILP is only a fallback for when TLP is capped.

---

## 7. Conclusions & insights

- **For raw ping-pong latency/BW, ILP is not worth it** — the geometry-only best already
  sits on the fabric roof; `UNROLL=1` remains the default.
- **ILP is a genuine lever only under a hard CU budget.** If the ping-pong must share the
  GPU with compute and is pinned to 1–2 CU, `UNROLL=8` buys **+25–42 %** for free — the one
  actionable win from this study.
- **ILP does not reduce the ~8–16 CU needed to saturate XGMI.** The "saturating CU" knee is
  set by the fabric BDP, not by per-thread issue rate.
- **Follow-up:** the same `UNROLL` knob could be added to the injection-only presets
  (`streamproto`, `streamwindow`) to check whether the low-CU ILP lift also appears without
  the ping-pong's grid-barrier / turnaround costs.

---

## 8. How to reproduce

```bash
# BW-vs-size knee for the selected (CU, UNROLL) pairs (80 isolated runs)
uv run experiments/pingpong_latency/ilp_knee.py
uv run experiments/pingpong_latency/ilp_knee.py --replot        # re-render from CSV

# Full CU x UNROLL grid at fixed sizes (140 isolated runs)
uv run experiments/pingpong_latency/ilp_sweep.py

# Direct: one config
HIDE_ENV=1 SRC_GPU=0 DST_GPU=1 NUM_SUB_EXECS=2 BLOCKSIZES=512 UNROLL=8 \
  SIZES=1M NUM_MESSAGES=200 NUM_WARMUPS=50 ./TransferBench streampingpong
```

CSV schema (`ilp_knee.csv`, `ilp_sweep.csv`): `bytes, cu, unroll, rtt_us, gbps, valid`
(`rtt_us` = best round trip, `gbps` = one-way `n/(RTT/2)`).
