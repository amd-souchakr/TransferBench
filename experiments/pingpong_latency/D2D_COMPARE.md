# Best LL64 Ping-Pong BW vs TransferBench's D2D Remote-Write+Fence BW

How does the **best measured LL64 ping-pong** one-way bandwidth S-curve compare to
TransferBench's **own reported D2D copy** bandwidth (the stock GFX "remote write +
fence" kernel), over the same single XGMI link, from **1 KB to 1 GB**? This is the
methodology-comparison companion to `EXPERIMENT_LOG.md` (RTT roofline) and
`GEOMETRY_SWEEP.md` (best geometry). It quantifies the gap between the two, and
shows that after correcting for the **LL64 wire tax** the gap essentially vanishes
at scale.

- **Hardware:** 8× AMD MI355X (gfx950), single-hop XGMI mesh. 2-GPU `G0 → G1`.
- **Tool:** TransferBench v1.69, ROCm 7.2. `develop`.
- **Drivers:** `experiments/pingpong_latency/d2d_compare.py` (measurement),
  `hockney_bdp.py` (the Hockney + BDP-fill model of the gap, §5).
- **Artifacts:** `d2d_compare.csv`, `d2d_compare.png`, `hockney_bdp.png`.

---

## 1. The two methodologies (both one-way, GPU-clock, launch-excluded)

Both curves measure a **one-way** GPU→GPU bandwidth over the **same** single XGMI
link, timed on the GPU's own `wall_clock64` with kernel-launch/CPU overhead
excluded — so they are directly comparable except for what each *inherently* pays.

| | **D2D remote write + fence** | **Best LL64 ping-pong** |
|---|---|---|
| Preset / path | stock GFX copy `-1 (G0->G0->G1 <CU> <n>)` | `streampingpong`, best geometry per size |
| What crosses XGMI | source GPU reads local HBM, **writes** peer HBM | one LL64 message A→B, then B→A |
| Timed region | in-kernel span ending in `__threadfence_system()` | A's RTT `t1−t0`, one message in flight |
| Reported BW | `numBytes / in-kernel-time` | `n / (RTT/2)` (directional symmetry) |
| Bytes counted | **raw** transfer bytes | application **payload** (56 B / 64 B line) |
| Overhead paid | one fence drain at the end | wire tax + per-message turnaround `alpha` + barriers |
| "best over" | best of `CU ∈ {8,16,32}`, N=1, median of 7 passes | best of a `CU × blockSize` geometry set |

**Timing faithfulness** (from `stream_roof/EXPERIMENT_LOG.md` and
`docs/conceptual/transferbench-timing.rst`): the D2D Transfer-row number is the
in-kernel `wall_clock64` window (`USE_HIP_EVENTS=1`), single pass (`N=1`, no buffer
reuse → no cache inflation). The ping-pong RTT is A's own clock (single-GPU by
construction). Neither includes launch latency.

### 1.1 The LL64 wire tax (the fairness correction)

LL64 packs each 64 B fabric line as **56 B payload + an 8 B inline sequence flag**
(the flag rides *with* the data so a reader that sees the flag has the whole line —
no separate flag pass, no fence). So for every 56 B of application payload,
**64 B actually cross the wire** — a fixed `64/56 = 1.143×` volume inflation.

The ping-pong BW is computed on **payload**, but the stock D2D copy moves **raw**
bytes with **no** flag overhead. To compare like-for-like we add a third line: the
D2D copy **derated by the same wire tax**,

    D2D_payload(n) = D2D_raw(n) × 56/64,

i.e. the payload bandwidth the raw copy *would* deliver if it too had to inline an
8 B flag per 56 B. The residual gap after this derating is the **pure
protocol/turnaround cost**, with wire efficiency removed.

---

## 2. Results

One-way GB/s, `G0 → G1`, best over geometry/CU per size. Full data in
`d2d_compare.csv`.

| size | D2D raw | D2D ×56/64 | ping-pong (geom) | raw/PP | **adj/PP** |
|-----:|--------:|-----------:|-----------------:|-------:|-----------:|
| 1 KB   |  0.56 |  0.49 |  0.48 (CU=2,bs=128)  | 1.16× | 1.02× |
| 2 KB   |  1.04 |  0.91 |  0.93 (CU=1,bs=512)  | 1.12× | 0.98× |
| 4 KB   |  2.09 |  1.83 |  1.81 (CU=2,bs=512)  | 1.15× | 1.01× |
| 8 KB   |  4.08 |  3.57 |  2.96 (CU=8,bs=128)  | 1.38× | 1.20× |
| 16 KB  |  7.55 |  6.61 |  5.88 (CU=8,bs=256)  | 1.28× | 1.12× |
| 32 KB  | 14.56 | 12.74 |  9.47 (CU=32,bs=256) | 1.54× | 1.35× |
| 64 KB  | 22.44 | 19.64 | 16.38 (CU=32,bs=256) | 1.37× | 1.20× |
| 128 KB | 32.12 | 28.11 | 24.91 (CU=64,bs=256) | 1.29× | 1.13× |
| 256 KB | 40.77 | 35.67 | 33.01 (CU=64,bs=512) | 1.24× | 1.08× |
| 512 KB | 47.36 | 41.44 | 40.14 (CU=16,bs=512) | 1.18× | 1.03× |
| 1 MB   | 50.85 | 44.50 | 44.73 (CU=16,bs=512) | 1.14× | 0.99× |
| 2 MB   | 52.38 | 45.83 | 47.53 (CU=64,bs=512) | 1.10× | 0.96× |
| 4 MB   | 53.52 | 46.83 | 48.90 (CU=32,bs=512) | 1.09× | 0.96× |
| 8 MB   | 54.40 | 47.60 | 49.76 (CU=32,bs=512) | 1.09× | 0.96× |
| 16 MB  | 55.84 | 48.86 | 50.18 (CU=32,bs=512) | 1.11× | 0.97× |
| 32 MB  | 56.32 | 49.28 | 50.43 (CU=32,bs=512) | 1.12× | 0.98× |
| 64 MB  | 56.89 | 49.78 | 50.56 (CU=32,bs=512) | 1.13× | 0.98× |
| 128 MB | 57.27 | 50.11 | 50.56 (CU=64,bs=512) | 1.13× | 0.99× |
| 256 MB | 57.51 | 50.32 | 50.51 (CU=16,bs=512) | 1.14× | 1.00× |
| 512 MB | 57.54 | 50.35 | 50.26 (CU=16,bs=512) | 1.14× | 1.00× |
| 1 GB   | 57.65 | 50.44 | 49.77 (CU=16,bs=512) | 1.16× | 1.01× |

**Plateau (≥ 64 MB):** D2D raw **~57.4**, D2D ×56/64 **~50.2**, ping-pong **~50.3**
GB/s → raw gap **1.14×**, wire-adjusted gap **1.00× (−0.3 %)**.

![d2d_compare](d2d_compare.png)

---

## 3. Findings

1. **At the plateau, the entire gap is the wire tax — nothing else.** Raw D2D
   (~57.4) beats ping-pong (~50.3) by **1.14×**, which is *exactly* `64/56 = 1.143×`.
   Derating the copy by the same tax lands it at ~50.2, on top of the ping-pong
   (**1.00×**). So a single LL64 message in flight, ping-ponged, reaches the **full
   XGMI injection roof** for the bytes it puts on the wire — it pays **zero**
   residual protocol/turnaround penalty at scale (the internal lines pipeline; the
   one-in-flight boundary only gates the *logical* message). This is the strongest
   confirmation yet of `EXPERIMENT_LOG.md`'s "single in-flight still hits the roof"
   claim: measured against TransferBench's own copy, the only difference is the 8 B
   flag per line.

2. **The mid-size knee (8 KB – 256 KB) is where the two methodologies genuinely
   diverge.** Even after removing the wire tax, the adjusted gap peaks at
   **~1.2–1.35×** around 8–64 KB. This is the ping-pong's per-message turnaround
   `alpha` (fill/drain + two grid barriers + flag round trip, ~4 µs floor) vs the
   copy's single ~1.5 µs end-of-kernel fence. In this band the message is not yet
   big enough for `beta·n` to bury `alpha`, so the copy's leaner fixed cost wins.
   The gap is a **latency**, not a bandwidth, difference — and it is the honest
   price of a *coupled round trip* over a *fire-and-forget* one-way copy.

3. **In the 1–16 MB working-set band the ping-pong slightly *beats* the
   wire-adjusted copy (adj/PP ≈ 0.96–0.99×).** Here the stock coarse-grained copy
   pays a destination-side cache-eviction penalty (documented in
   `stream_roof/EXPERIMENT_LOG.md §4.3`: the default D2D knee sits at ~32 MB), while
   the ping-pong's uncached LL64 FIFO bypasses cache and reaches its roof by ~4 MB.
   So for equal wire bytes the pipelined LL64 handshake fills the fabric *sooner*
   than the naive copy in exactly the band where the copy is cache-bound.

4. **The small end (≤ 4 KB) is within noise of parity (adj/PP ≈ 0.98–1.02×).**
   Both are latency-bound single transactions there; the ~1 LL64-line message and
   the ~1-CU copy pay comparable fixed costs, so once the wire tax is removed
   neither has a structural edge — the residual is run-to-run PM/clock noise.

---

## 4. Interpretation

The raw 1.14× plateau gap is **not** a deficiency of the ping-pong protocol; it is
the definitional cost of an embedded-flag wire format that guarantees torn-line-free
delivery with no fence and no separate flag pass. Once that 8 B/line is accounted
for, the LL64 handshake is **bandwidth-indistinguishable from a bare XGMI copy** at
large sizes, and actually *faster* in the cache-sensitive mid band.

The only regime where the ping-pong is fundamentally slower is the **8–256 KB
knee**, and there the deficit is a **fixed turnaround latency** (`alpha`), not a
throughput loss — precisely the quantity `EXPERIMENT_LOG.md` isolates as the
`alpha` intercept and `GEOMETRY_SWEEP.md` shows is minimized by fewer CTAs. A
real collective that keeps multiple messages in flight (windowing, see
`window_roof/`) hides that `alpha` entirely and would close the knee gap too.

**Bottom line:** the "gap between the two methodologies" decomposes cleanly into
(a) a constant **1.143× wire tax** (fully recoverable in the comparison, and the
deliberate cost of the LL64 format), plus (b) a **mid-size turnaround-latency
bump** unique to the coupled round trip, which is a latency artifact, not a
bandwidth ceiling.

---

## 5. A model for the gap: Hockney + BDP fill (α, β preserved)

Can we *explain* the whole gap curve — including the non-monotonic knee bump —
from first principles, without letting the two physical constants (`alpha`, `beta`)
float? Yes. Driver: `hockney_bdp.py` (reads `d2d_compare.csv`), plot:
`hockney_bdp.png`.

### 5.1 Why plain Hockney is not enough

The Hockney / postal model `T(n) = alpha + beta*n` gives
`BW(n) = B_inf / (1 + n_half/n)` with `n_half = alpha/beta = alpha*B_inf`. It is a
*two-parameter* curve, so its half-power point is **forced** to equal the BDP that
`alpha` alone implies, and the **ratio of two Hockney curves is necessarily
monotonic**: it can only slide from `alpha_pp/alpha_copy` at `n→0` to
`beta_pp/beta_copy` (the wire tax) at `n→∞`. But the measured gap is
**non-monotonic** — ~1.15× at ≤4 KB, a bump to ~1.5× at 8–64 KB, then back to
1.14×. A third, size-dependent term is missing (dashed line, right panel below).

### 5.2 The BDP adjustment

To reach `B_inf` a transfer must keep the fabric **bandwidth-delay product** full
of concurrent in-flight transactions. The one-way copy fills its (small) BDP with
a single end-of-kernel fence. The **ping-pong must spin up many concurrent LL64
lines across many CUs to fill the *same* BDP** (`GEOMETRY_SWEEP.md`: optimal CU
rises with `n`, then saturates), and the grid barriers gating each logical message
cost *more* as the CU count grows — so the ping-pong's effective turnaround
latency **ramps up across the knee**, then flattens once the BDP is saturated and
`beta*n` takes over. Model that ramp as one extra, *bounded* latency term:

    T(n) = alpha + beta*n  +  delta * (1 - exp(-n / kappa))
           [   preserved Hockney   ]   [   BDP concurrency-fill  ]

- `alpha` — **preserved**, pinned to the measured tiny-`n` floor (`T - beta*n` at
  ≤4 KB): copy **1.89 µs**, ping-pong **2.13 µs**.
- `beta = 1/B_inf` — **preserved**, pinned to the measured plateau roof (≥256 MB):
  copy **57.6 GB/s**, ping-pong **50.2 GB/s** (ratio **1.147× = 64/56**, the wire
  tax).
- `delta`, `kappa` — the **only** free parameters (the BDP adjustment). Because
  `delta*(1-exp)` is *bounded* — off at `n=0`, switched on across the knee,
  saturated for `n≫kappa` — it is orthogonal to `alpha` (on at `n=0`) and `beta*n`
  (never saturates), so it injects the knee bump **without perturbing** the
  preserved `alpha` or `beta`.

### 5.3 Fitted result

| curve | alpha (pinned) | B_inf (pinned) | delta (fit) | kappa (fit) | fit RMS |
|---|---:|---:|---:|---:|---:|
| D2D copy | 1.89 µs | 57.6 GB/s | **0** (pure Hockney) | — | 3.0 % |
| ping-pong | 2.13 µs | 50.2 GB/s | **0.60 µs** | **12.5 KB** | 2.5 % |

The copy is **pure Hockney** (`delta_copy = 0`): its single fence fills its BDP
with no size-dependent spin-up. The ping-pong needs a **0.60 µs** concurrency-fill
latency that turns on across a **~12.5 KB** BDP scale — i.e. it takes ~12 KB of
in-flight LL64 lines (≈ the fabric BDP) before the pipe is full, and the barrier
spin-up to get there costs ~0.6 µs on top of the 2.1 µs floor. That 0.6 µs is a
large fraction of the ~3–4 µs RTT *in the knee* (→ the bump) but negligible against
the 2.1 µs floor at tiny `n` and against the ms-scale `beta*n` at the plateau — so
the model reproduces the full non-monotonic gap:

![hockney_bdp](hockney_bdp.png)

- **Left:** both models (solid) track the data; the ping-pong's plain-Hockney
  (`delta=0`, dashed) sits *above* the measured points through the knee — that gap
  *is* the BDP fill deficit.
- **Right:** plain Hockney (dashed) is monotonic and misses the bump; Hockney+BDP
  (solid) reproduces the ~1.5× peak at 32 KB and relaxes onto the 1.143× wire tax.

### 5.4 The one residual the model doesn't claim

The model treats the copy as pure Hockney, so it predicts the **wire-adjusted** gap
→ 1.0 in the 1–16 MB band. The data instead dips to ~0.96× there: the stock copy
runs **−3.6 %** below its own Hockney line in 1–16 MB (destination cache-eviction,
`stream_roof §4.3`), a *copy-side* artifact the ping-pong's uncached LL64 FIFO
avoids. We report this as a labeled residual rather than fold it into `delta`
(a dip-and-recover is not a `(1-exp)` ramp). It is the only part of the gap that is
**not** captured by {wire tax, `alpha`, BDP fill}.

### 5.5 Summary decomposition

The gap factors cleanly into three orthogonal, physically-named pieces:

    gap(n) = [64/56 wire tax]  x  [alpha latency ratio]  x  [BDP fill ramp]  (+ copy cache-dip residual)

- **wire tax `1.143×`** — constant, sets the plateau (from `beta`, preserved);
- **`alpha` ratio** — sets the tiny-`n` end (from `alpha`, preserved), ≈1 here
  since both floors are ~2 µs;
- **BDP fill ramp** (`delta`, `kappa`) — the *only* source of the knee bump, and
  the only thing the ping-pong pays that the copy does not: the latency to spin up
  enough concurrency to fill the fabric BDP.

---

## 6. Gotchas & caveats

- **BW basis differs by design.** Ping-pong counts payload (56/64); the copy
  counts raw bytes. The `D2D ×56/64` line exists precisely to put them on the same
  payload basis — read `adj/PP`, not `raw/PP`, for the "true" protocol gap.
- **Size rounding.** `streampingpong` rounds the message down to a whole number of
  56 B payload units (e.g. 1 KB → 1008 B). BW is computed on the actual payload, so
  this is exact; the ~1.6 % nominal-size mismatch vs the copy's power-of-two size is
  cosmetic on a log axis.
- **N=1, no reuse for D2D.** Using `NUM_SUBITERATIONS>1` would re-copy one buffer
  and inflate mid-size BW 3–6× from cache (see `stream_roof §3.2`); we use single
  pass so every byte crosses the fabric.
- **"Best" on both sides.** D2D takes the best of `CU ∈ {8,16,32}`; ping-pong takes
  the best of its geometry set. This is a fair best-vs-best; a fixed-geometry
  comparison would understate mid-size ping-pong BW (see `GEOMETRY_SWEEP.md`).
- **XGMI power management.** The D2D sweep runs all sizes in one sustained process
  (median of 7 passes) to keep the link clocked up; the ping-pong uses persistent
  kernels with warmups. Isolated single-size runs would read low/noisy.

---

## 7. How to reproduce

```bash
# Full sweep (1KB..1GB): D2D copy CU sweep + ping-pong geometry sweep (~4 min)
uv run experiments/pingpong_latency/d2d_compare.py

# Re-render the plot (and backfill wire-adjusted CSV columns) without re-running
uv run experiments/pingpong_latency/d2d_compare.py --replot

# Fit + plot the Hockney + BDP-fill model from the CSV (alpha, beta preserved)
uv run experiments/pingpong_latency/hockney_bdp.py
```

CSV schema (`d2d_compare.csv`): `nominal_bytes, d2d_gbps, d2d_cu, d2d_adj_gbps,
pp_bytes, pp_gbps, pp_geom, gap_ratio, gap_pct, gap_adj_ratio, gap_adj_pct`
(`d2d_adj_gbps = d2d_gbps × 56/64`; `gap_*` = raw D2D/PP; `gap_adj_*` = wire-adjusted
D2D/PP). Sweep ranges are module constants at the top of `d2d_compare.py`.
