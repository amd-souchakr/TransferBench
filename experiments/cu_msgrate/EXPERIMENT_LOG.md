# Per-CU Small-Message Injection Rate — Experiment Log & Reference

Direct measurement of the **per-CU message-issue rate** `R_msg` (Mmsg/s per CU) for the
handshake-dominated **LL / LL64** protocols, and of how that rate scales as CUs
(independent producer→consumer rings) are added — up to the point where a shared resource
(the single XGMI link's transaction/injection rate) saturates.

This is the fourth member of the streaming-roof family and a **precision follow-up** to
`experiments/window_roof/`:

- `experiments/stream_roof/` — raw one-way **injection bandwidth** of a plain copy kernel
  (no handshake, no window): the ~57 GB/s fabric roof.
- `experiments/proto_roof/` — application-usable **injection bandwidth** of RCCL-style
  staging protocols with unlimited credit: the wire-format roof.
- `experiments/window_roof/` — **message injection/delivery RATE** of a finite-window ring
  with backpressure, swept over window / message size / CU / protocol.
- `experiments/cu_msgrate/` (**this**) — the **true per-CU `R_msg`** measured *in isolation*
  (tiny messages, unlimited credit) by fitting the slope of the linear CU-scaling region,
  plus the CU count at which a single link's message-rate ceiling saturates.

- **Hardware:** 8× MI355X (gfx950), 256 CUs / 8 XCCs per GPU, single-hop XGMI mesh.
- **Tool:** TransferBench, preset `streamwindow` (`src/client/Presets/StreamWindow.hpp`),
  ROCm 7.2. **No preset/kernel/timing/validation change — only driver knobs.**
- **Scope:** 2-GPU point-to-point, GPU-executed paired persistent kernels, one direction.
- **Artifacts:**
  - `cu_msgrate_sweep.py` — headline chart + fit. Outputs `cu_msgrate_sweep.csv/.png`.

---

## 1. Why this experiment (the confounds it removes)

The earlier per-CU numbers (~0.79 / 0.75 Mmsg/s for LL / LL64) were **inferred, not
measured**, and were unreliable for two reasons:

1. **`window_roof/cu_sweep.py` used 4 KB messages** — near/past the payload knee, so at
   higher CU counts it is partly *bandwidth*-bound (the single XGMI link saturating), not
   purely message-rate-bound. Its plateau mixes the two.
2. **The `msgsize_sweep` per-CU figure was just the 16-CU aggregate ÷ 16** — which assumes
   perfectly linear CU scaling (never verified in the message-rate regime) and silently
   folds in any link saturation already present at 16 CU.

The fix isolates `R_msg`:

- **Smallest message (`SIZES=8`)** so cost is pure handshake, not payload copy. LL packs
  it into one 16 B line (8 B payload + dual 4 B flag); LL64 normalizes up to its 64 B line
  minimum (56 B payload + 8 B inline flag). One line/message ⇒ per-message time is
  dominated by the flag publish/poll — exactly what `R_msg` is.
- **One large fixed `WINDOW` (1024)** so credit is effectively unlimited *even at 1 CU*
  (aggregate credit is `CU × WINDOW`, so at 1 CU the window itself must exceed the
  single-ring BDP). A **second window (512)** is run purely as a control: if the two lines
  overlap, we are truly on the plateau and not still credit-limited.
- **Fine CU sweep, dense at the low end** (`1,2,3,4,6,8,12,16,24,32,48,64,96,128`): the
  low-CU points are the constant-per-CU (message-rate-bound) region; the high-CU points
  reveal where the shared link saturates.
- **Large `NUM_MESSAGES` (80 000)** and generous warmups (8 000) so the timed region is a
  long steady state; **best-of `NUM_ITERATIONS=7`** to reject XGMI power-state noise.

**Fitting the slope** of the linear region (rather than dividing one aggregate number)
gives a genuine per-CU rate *and* simultaneously exposes the saturation point.

---

## 2. Method

Config (all defaults except):

```
PROTOCOL=LL,LL64  SIZES=8  WINDOWS=512,1024
NUM_SUB_EXECS=1,2,3,4,6,8,12,16,24,32,48,64,96,128
BLOCKSIZES=256  NUM_MESSAGES=80000  NUM_WARMUPS=8000  NUM_ITERATIONS=7  VALIDATE=1
```

Metric = aggregate producer **injection** rate (Mmsg/s across all CU rings), from the
producer's own `wall_clock64` (single-GPU by construction; see `window_roof` §2.6). All
configs **PASS** validation (running-XOR of consumed payload + spin-timeout error flags).

**Wire-store refinement (this run).** The LL producer now publishes each 16 B line
`{data1|flag, data2|flag}` as a **single 128-bit store** (one `global_store_dwordx4` on
gfx950), matching RCCL `storeLL`'s whole-line write — the entire cacheline lands in one
non-tearing transaction (no separate flag pass, no fence, no per-line sync). Previously LL
issued two nontemporal 8 B stores (`dwordx2` ×2). LL64 is unchanged: its 64 B line is 4×
16 B (`dwordx4`) coalesced-lane stores with the flag inline in the last unit, non-tearing by
the gfx950 lane/coalescing behaviour RCCL LL128 relies on. Note the `b128` *builtins*
(`__builtin_amdgcn_global_{load,store}_b128`) are **unavailable** on ROCm 7.2.0/gfx950, so
we use the plain vector store that lowers to the same `dwordx4`; and because ROCm ≥ 7.0.2
fixed the uncached-memory path, **no release fence is needed** (RCCL only fences on
`ROCM_VERSION < 70002`). This lifted LL per-CU `R_msg` from ~0.85 to ~0.90, on par with LL64.

**Per-CU fit.** Over the linear region (`CU ≤ 8`) we fit a **through-origin** least-squares
line `aggregate = R_msg · CU`. The slope is the per-CU rate; a through-origin `R² ≈ 1`
(intercept ~0) is the sanity check that each ring adds a fixed, independent issue rate.

---

## 3. Results (MI355X, G0→G1, blockSize 256)

### 3.1 Per-CU `R_msg` (the headline number)

Through-origin fit over `CU ≤ 8`, `WINDOW=1024`:

| Protocol | per-CU `R_msg` (Mmsg/s/CU) | through-origin `R²` |
|----------|---------------------------:|--------------------:|
| **LL**   | **0.896** | 0.9999 |
| **LL64** | **0.890** | 0.9998 |

The near-perfect `R²` confirms rings scale independently at low CU. With LL now publishing
its whole line in one 128-bit transaction, **LL and LL64 have essentially the same per-CU
issue rate (~0.89–0.90)** — for an 8 B message both cost one non-tearing cacheline store
plus one flag poll, so the handshake dominates and the wire format barely matters. (Before
the single-store refinement LL sat at ~0.85, i.e. the second `dwordx2` cost ~5%.)

**Window control (512 vs 1024) overlaps across the entire sweep** — the per-CU shelf and
the aggregate curves are window-independent, so credit was never the limiter, even at 1 CU.
The per-CU fits agree to ~3% across windows (LL 0.867/0.896, LL64 0.885/0.890).

### 3.2 Aggregate vs CU (`cu_msgrate_sweep.png`, left panel)

Aggregate injection rate (Mmsg/s), `WINDOW=1024`:

| CU | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 | 96 | 128 |
|----|--:|--:|--:|--:|---:|---:|---:|---:|---:|----:|
| LL   | 0.93 | 1.83 | 3.59 | 7.14 | 14.1 | 27.8 | 42.1 | 53.2 | 68.6 | 79.1 |
| LL64 | 0.91 | 1.82 | 3.62 | 7.09 | 14.6 | 28.5 | 38.7 | 50.0 | 65.5 | 74.1 |

- **Linear (message-rate-bound) up to ~32 CU**, then bends over.
- **Small-message roof** is high: ~79 Mmsg/s (LL) / ~74 (LL64) at 128 CU and still rising
  slowly. This is *far* above the 4 KB `cu_sweep` plateau (~11 Mmsg/s), confirming that the
  4 KB saturation was **bandwidth** (the link filling), **not** the message-rate ceiling.

### 3.3 Per-CU vs CU (`cu_msgrate_sweep.png`, right panel)

Per-CU rate (aggregate ÷ CU), `WINDOW=1024`:

| CU | 1 | 8 | 16 | 32 | 48 | 64 | 96 | 128 |
|----|--:|--:|---:|---:|---:|---:|---:|----:|
| LL   | 0.93 | 0.89 | 0.88 | 0.87 | 0.88 | 0.83 | 0.71 | 0.62 |
| LL64 | 0.91 | 0.89 | 0.91 | 0.89 | 0.81 | 0.78 | 0.68 | 0.58 |

- **Flat shelf 1→~32 CU** — the shelf value *is* the per-CU `R_msg` (~0.89–0.90 for both),
  in direct agreement with the through-origin fit.
- **Departs linearity ~48–64 CU** and falls steeply beyond. LL64 begins to roll off a
  little earlier (~48 CU) than LL (~64 CU) but LL and LL64 converge (~0.60) by 128 CU as
  the **single link's message-rate ceiling** is the common limiter. This is the answer the
  ÷16 shortcut structurally could not give.

![cu_msgrate_sweep](cu_msgrate_sweep.png)

---

## 4. Takeaways

1. **Accurate per-CU small-message issue rate: LL ≈ 0.90, LL64 ≈ 0.89 Mmsg/s/CU** —
   measured as the slope of the linear region, not inferred by division. Both are **higher**
   than the earlier ÷16 estimates (0.79 / 0.75), because that shortcut folded in incipient
   link saturation and the 4 KB payload cost. With LL's single 128-bit line store the two
   protocols now match: an 8 B message is one non-tearing cacheline + one flag poll either
   way, so the handshake — not the wire format — sets `R_msg`.
2. **CU scaling is genuinely linear (independent rings) to ~32 CU**, then a single XGMI
   link's transaction/injection rate saturates; per-CU rate degrades and LL/LL64 converge.
3. **The small-message aggregate roof (~74–79 Mmsg/s) is unrelated to the bandwidth roof**
   — at 8 B the link is nowhere near byte-saturated, so it scales far past the CU count
   where 4 KB messages already plateaued.
4. **Window-independence (512 vs 1024)** proves the measurement is on the credit plateau
   at every CU count — the core correction that makes the slope trustworthy.

---

## 5. Gotchas & notes

- **Tiny-message runs are latency/issue-rate driven** and thus more sensitive to XGMI
  power-state and scheduler noise than the bandwidth experiments. Mitigations used:
  `NUM_ITERATIONS=7` (best-of), long steady state (80 k msgs, 8 k warmup), and the
  two-window control (overlap ⇒ trust the slope). Residual jitter shows up mostly at the
  highest CU counts (e.g. the 512-window LL point wandering at 64 CU) and does not affect
  the low-CU fit.
- **`LINEAR_FIT_MAX_CU` (=8) is the fit window.** It is deliberately conservative (well
  inside the flat shelf). If you extend the sweep or change hardware, confirm from the
  right-panel shelf that the fit range is still pre-saturation before trusting the slope.
- **All rates are the producer-clock injection rate** (single-GPU timing); delivery and
  payload GB/s are also in the CSV but are not the focus here.

### 5.1 Post-store `__syncthreads()` ablation (`syncthreads_ablation.png`)

The producer has two block barriers per message: (A) a **post-backpressure** barrier
(mandatory — rendezvouses the block each message, bounds thread skew to one iteration, and
thus serializes ring-slot writes) and (B) a **post-store** barrier (redundant for LL/LL64:
each line self-publishes via its embedded flag, the consumer polls per-line, and the final
timestamp has its own barrier). Barrier (B) is now toggled by env `SYNC_AFTER_STORE`
(default `1`). Running the CU sweep with (B) ON vs OFF (`syncthreads_ablation.py`):

- **The effect is within run-to-run noise.** Mean delta over CU ≤ 32 is **−1.1% (LL)** and
  **+0.5% (LL64)**; per-point deltas bounce ±1–4% with no consistent sign. Removing (B)
  neither reliably helps nor hurts — because it is a block-local barrier (~ns) against a
  ~µs fabric round-trip. **Conclusion: keep (B) on (the default); it is free insurance.**

![syncthreads_ablation](syncthreads_ablation.png)

### 5.2 Optional XCC-placement study (not run — needs a preset knob)

The task suggested optionally contrasting **tight** (all rings on one XCC) vs **spread**
(rings across all 8 XCCs) placement to see per-XCC vs multi-XCC injection scaling. This is
**not implemented** because `streamwindow` launches a plain `dim3 grid(numSubExec)` and the
gfx950 hardware round-robins workgroups across the 8 XCCs by workgroup id — there is no
env/driver hook to pin CUs to a chosen XCC from the current preset. Doing it properly needs
a small preset change (a `XCC_MODE`/CU-mask knob that either confines the grid to one XCC or
forces a spread) plus per-XCC accounting. Flagged as a clean follow-up; the current sweep
already exposes the *aggregate* single-link saturation, which is the dominant effect.

---

## 6. How to run

```bash
# Full sweep + fit + plot
uv run experiments/cu_msgrate/cu_msgrate_sweep.py

# Re-render the PNG / re-print the fit from the CSV without re-running the benchmark
uv run experiments/cu_msgrate/cu_msgrate_sweep.py --replot

# Post-store __syncthreads() ablation (barrier ON vs OFF): raw rate + delta
uv run experiments/cu_msgrate/syncthreads_ablation.py
uv run experiments/cu_msgrate/syncthreads_ablation.py --replot

# Direct preset invocation (human-readable table)
HIDE_ENV=1 PROTOCOL=LL,LL64 SIZES=8 WINDOWS=512,1024 \
  NUM_SUB_EXECS=1,2,4,8,16,32,64,128 NUM_MESSAGES=80000 NUM_WARMUPS=8000 \
  NUM_ITERATIONS=7 ./TransferBench streamwindow
```

CSV schema (`cu_msgrate_sweep.csv`): `proto, bytes, window, se, inject, deliver, gbps, valid`
(`inject`/`deliver` are Mmsg/s; `gbps` is injection-elapsed payload GB/s).
