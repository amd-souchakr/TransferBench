# Next Experiments — LL64 Protocol Roofline Roadmap (single-node MI355X)

Planning document for the four highest-ROI follow-ups to the single-message ping-pong
studies (`EXPERIMENT_LOG.md`, `GEOMETRY_SWEEP.md`, `ILP_TLP.md`). All four run on the
current **single-node 8× MI355X (gfx950)** box over the intra-node XGMI mesh; none needs a
NIC or a second node. (The inter-node NIC-RDMA roofline is deliberately **out of scope** —
no NIC / single-node system.)

Ordering is by ROI (insight ÷ effort). #1 and #2 extend the ping-pong preset directly;
#3 and #4 generalize the protocol kernels toward real collective traffic.

| # | Experiment | Preset / change | Effort | New capability exercised |
|--:|:-----------|:----------------|:-------|:-------------------------|
| 1 | Protocol × latency (SIMPLE/LL/LL64) | `streampingpong` + `PROTOCOL` knob | ~½ day | wire-format axis of latency |
| 2 | Adaptive-geometry auto-launch | `streampingpong` + `AUTO_GEOMETRY` knob | ~½–1 day | size→geometry heuristic |
| 3 | Multi-pair protocol contention | concurrent `streampingpong`/`streamproto` | ~1 day | fabric/XCC sharing |
| 4 | Full-duplex XGMI for the protocol | two opposing `streamproto` transfers | ~½ day | bidirectional link arbitration |

---

## Experiment 1 — Protocol × latency: SIMPLE vs LL vs LL64

### Goal
Separate what in the ping-pong roofline is a **wire-format** property vs a **fabric**
property, by measuring `T(n) = alpha + beta·n` for all three staging protocols instead of
LL64 only. Answers the two follow-ups already flagged in `EXPERIMENT_LOG.md §7.2` and
`GEOMETRY_SWEEP.md §7.4`.

### Scope
- Protocols: `SIMPLE` (bulk payload + fence + tail counter), `LL` (16 B line, 50 % wire
  efficiency), `LL64` (64 B line, 87.5 %).
- Sizes 64 B … 64 MB; the geometry sweep's best-everywhere `bs=512`; a small CU set
  (e.g. `{1, 8, 16, 64}`) to see whether the saturating-CU knee is protocol-independent.
- Single-node `G0 ↔ G1`, one message in flight (unchanged ping-pong semantics).

### Method
- **Code:** add a `PROTOCOL` env knob to `StreamPingPong.hpp` mirroring `StreamProto.hpp`
  (which already parses `SIMPLE|LL|LL64`). The LL64 kernels are already templated; `LL`
  reuses the dual-flag torn-line check; `SIMPLE` needs the fence + per-block tail-counter
  handshake and fine-grained (not uncached) FIFO — so the grid barrier gates on the tail
  counter rather than inline flags. Keep `UNROLL=1`.
- **Driver:** `proto_latency.py` following the isolated one-process-per-config protocol
  (`geometry_sweep.py`): each `(proto, size, CU)` in its own process, best-of-N RTT,
  `VALIDATE=1`.
- Fit `alpha`/`beta` over the large-`n` tail per protocol.

### Metrics & deliverables
- `alpha` (turnaround latency) and `beta = 1/B_wire` per protocol.
- Overlaid `T(n)` and `n/T(n)` curves; a table of `{alpha, B_wire, saturating-CU}` × proto.
- `PROTO_LATENCY.md`, `proto_latency.csv`, `proto_latency.png`.

### Hypothesis / expected outcome
`alpha` should be ~protocol-independent (it's fabric turnaround + barrier), while `beta`
tracks wire efficiency (`LL` ≈ 2× LL64's per-byte time; `SIMPLE` best asymptotically but
higher `alpha` from the fence/tail-counter round trip). If the saturating-CU knee is the
same for all three, it confirms the fabric-BDP interpretation from `GEOMETRY_SWEEP.md §5`.

---

## Experiment 2 — Adaptive-geometry auto-launch

### Goal
Turn the geometry-sweep finding into a **default**: pick `(CU, blockSize)` from the message
size in one launch and recover the 1.3–1.5× knee win *without* a per-size sweep or lookup
table. Optionally fold in the `ILP_TLP.md` result (an `UNROLL=8` fallback when CUs are
capped).

### Scope
- Same size range as the geometry sweep; compare **adaptive** vs the fixed `64/256`
  baseline and vs the swept per-size optimum (the achievable envelope).
- Single-node `G0 ↔ G1`.

### Method
- **Code:** add `AUTO_GEOMETRY=1` to `StreamPingPong.hpp`. Heuristic from
  `GEOMETRY_SWEEP.md §7.2`: launch `numCTAs = clamp(ceil(4·numLines / blockSize), 1,
  maxSubExec)` with `blockSize=512`, capped at the empirically-observed ~16–32 CU
  saturation. When a user-supplied CU cap is below the fabric-fill point, switch the
  kernels to `UNROLL=8` (the `ILP_TLP.md` low-CU lift).
- **Driver:** reuse `geometry_sweep.py`; add an `AUTO` row per size and compute
  `speedup = RTT(fixed 64/256) / RTT(auto)` and `gap = RTT(auto) / RTT(swept-best)`.

### Metrics & deliverables
- Per-size: adaptive RTT vs baseline and vs swept-best (want `gap ≈ 1.0`, i.e. adaptive
  matches the envelope).
- One overlay chart: adaptive envelope tracking the red-star best-geometry line from
  `geometry_sweep.png`. Append a section to `GEOMETRY_SWEEP.md` (or a short
  `AUTO_GEOMETRY.md`).

### Hypothesis / expected outcome
Adaptive should sit within a few % of the swept optimum everywhere and deliver the full
1.3–1.5× knee speedup over the fixed baseline in a single launch — making it a sane preset
default rather than a research artifact.

---

## Experiment 3 — Multi-pair protocol contention

### Goal
Bridge the **single-pair** roofline to real all-to-all: how do the LL64 protocol roof
(~50 GB/s) and `alpha` degrade when 2/4/8 GPU pairs run the handshake protocol concurrently
across the XCC/mesh? `a2a_interference.md` answered this for **SDMA copies**; this does it
for the **protocol kernels** RCCL actually runs (grid barriers + LL64 handshakes).

### Scope
- Pair counts `P ∈ {1, 2, 3, 4}` (up to 8 GPUs = 4 disjoint pairs), each pair a full
  ping-pong or a one-way `streamproto` stream.
- A representative size set spanning knee and plateau (e.g. 16 KB, 256 KB, 4 MB).
- Fixed near-optimal geometry (from Exp. 2) per pair.

### Method
- **Config-mostly:** launch `P` concurrent, disjoint `(srcGpu, dstGpu)` protocol transfers
  simultaneously (either `P` `streamproto` producer/consumer pairs via a driver that starts
  them together, or a single TransferBench config with `P` parallel transfers). Pin pairs to
  avoid shared XGMI hops where possible; record the mapping.
- Report per-pair and aggregate BW, and per-pair `alpha` (for ping-pong).
- Contrast additive-scaling (`P × single-pair`) vs measured aggregate to expose the sharing
  knee.

### Metrics & deliverables
- Aggregate & per-pair BW vs `P`; scaling efficiency `agg(P) / (P · single)`.
- `alpha(P)` — does contention inflate turnaround latency?
- `MULTIPAIR.md`, CSV, a scaling chart. Cross-reference `a2a_interference.md`.

### Hypothesis / expected outcome
Disjoint 1-hop pairs should scale near-linearly until XCC/fabric-injection sharing bites;
`alpha` likely rises modestly under contention (more barrier + fabric queueing). The point
where aggregate stops scaling is the practical all-to-all ceiling for the protocol.

---

## Experiment 4 — Full-duplex XGMI for the protocol

### Goal
Determine whether a single XGMI link sustains concurrent **A→B and B→A** LL64 streams at
~2× the one-way roof, or whether the two directions share an arbitration point — the XGMI
analog of the PCIe full-duplex result in `cpu_mediated/d2h_cpu_read_findings.md` (PCIe was
*not* free full-duplex).

### Scope
- One GPU pair, one XGMI link.
- Three configs: **A→B only**, **B→A only**, **A→B + B→A simultaneously**.
- Plateau sizes (≥4 MB) where the one-way roof is clean; `streamproto` (injection-only, no
  turnaround) to isolate raw bidirectional link behavior.

### Method
- **Config-only:** run two opposing one-way `streamproto` transfers concurrently on separate
  streams (producer on A→B, producer on B→A), each timed from its own GPU clock.
- Compare `BW(A→B) + BW(B→A)` under simultaneity against the two unidirectional roofs.

### Metrics & deliverables
- Bidirectional aggregate vs `2 × unidirectional`; the full-duplex ratio.
- `XGMI_FULLDUPLEX.md`, CSV, a simple bar/line comparison.

### Hypothesis / expected outcome
XGMI links are architecturally bidirectional, so the expectation is closer to `~2×` than
PCIe's shared behavior — but arbitration/injection limits may cap it below `2×`. Either
result is directly actionable for bidirectional collective (all-reduce/all-gather) modeling.

---

## Shared conventions (all four)

- **Isolation:** every point in its own TransferBench process, one at a time, never
  concurrent (except the *intentionally* concurrent lanes in #3/#4), matching
  `GEOMETRY_SWEEP.md §2.2` — avoids clock-ramp / residual-state contamination.
- **Timing:** GPU `wall_clock64`, KLL-free (persistent kernels); best (min) over
  `NUM_ITERATIONS` relaunches; `NUM_WARMUPS` excluded.
- **Validation:** `VALIDATE=1` on every point (both directions for ping-pong).
- **Drivers:** Python (uv script header), isolated-subprocess pattern from
  `geometry_sweep.py` / `ilp_knee.py`; CSV + PNG artifacts; a `--replot` path.
- **Reporting:** one `*.md` per experiment in `experiments/pingpong_latency/`, linked from
  `EXPERIMENT_LOG.md`'s companion-studies list.
