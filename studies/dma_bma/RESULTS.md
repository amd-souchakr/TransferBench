# DMA and batched-DMA study results

## Executive summary

This study demonstrates that transfer bandwidth is not solely a property of the memory
hardware or XGMI fabric. It is an emergent property of four things:

1. The physical transfer graph.
2. The way that graph is expressed as grouped operations, independent streams, or batches.
3. The number of hardware queues and copy resources exposed by the runtime backend.
4. The clock used to measure performance: per-stream HIP events or whole-workload CPU time.

The central findings are:

- For remote point-to-point traffic, `D` and `B` converge to approximately 47--49 GB/s per
  direction. Batching does not raise the large-message XGMI ceiling.
- For local GPU copies, `B` exposes substantial parallelism unavailable to standard `D`. At
  1 GiB, the best observed medians were 854 GB/s for `B` and 55 GB/s for `D`.
- For large one-to-many transfers, independent streams matter far more than batching.
  Seven-peer independent fan-out reached 292 GB/s, while grouped HIP `D` and `B` both remained
  near 47--48 GB/s.
- For small fan-out operations, grouping and batching reduce control-plane cost. At seven
  peers, grouped `B` was 2.07 times faster than independent `D` at 64 KiB and 1.74 times faster
  at 1 MiB. The relationship reversed between 1 and 16 MiB.
- Queue availability, rather than per-copy service rate, explains much of the large-message
  concurrency behavior. Individual HIP-event bandwidth remained near 341 GB/s in aggregate
  while CPU-observed throughput ranged from 51 GB/s with one hardware queue to 269 GB/s with
  16 queues.
- HSA DMA changed the effective execution graph of grouped fan-out, increasing throughput from
  about 47 GB/s to 290 GB/s. Grouping is therefore not intrinsically serial; its behavior
  depends on backend implementation.
- Large bidirectional transfers were almost perfectly full duplex, reaching 1.96--1.98 times
  unidirectional aggregate bandwidth with negligible direction asymmetry.
- Independent-edge eight-GPU all-to-all reached 1.63 TB/s aggregate, 4.5 times grouped
  all-to-all, despite moving the same bytes over the same physical links.

The practical conclusion is that executor, grouping, stream count, and hardware queue count
must be selected jointly according to message size and communication pattern. There is no
globally best choice between `D` and `B`.

## Scope and data

The analysis uses the four completed full-profile executions:

| Phase | Result directory | Planned cases | Successful cases |
|---|---|---:|---:|
| Size, latency, and direction | [`20260710T1914Z_full_phase1`](results/20260710T1914Z_full_phase1/) | 900 | 900 |
| Peer scaling | [`20260710T1942Z_full_phase2`](results/20260710T1942Z_full_phase2/) | 864 | 864 |
| Distributed patterns | [`20260710T2018Z_full_phase3`](results/20260710T2018Z_full_phase3/) | 216 | 216 |
| Queues and mechanisms | [`20260710T2028Z_full_phase4`](results/20260710T2028Z_full_phase4/) | 54 | 51 |
| **Total** | | **2,034** | **2,031** |

Two earlier phase-1 directories contain plans but no executed cases and are excluded. The quick
profile was used only as a supplementary consistency check, not as a source for the reported
full-profile medians.

The three failed full-profile cases were the three replicates of explicit engine placement.
TransferBench rejected `D0.0` for `G0 -> G1` before executing the remaining transfers. All
other full-profile cases completed.

### Test environment

- Eight AMD Instinct MI300X GPUs.
- TransferBench 1.68.00, develop revision `8999f31`.
- HIP 7.2.53211.
- Thirty timed iterations and five warmups per case.
- Three randomized, process-level replicates per configuration.
- `USE_HIP_EVENTS=1`.
- `GPU_MAX_HW_QUEUES=16`, except during the queue-scaling controls.
- No GPU processes were reported at the start of any completed full phase.
- No active thermal violation was reported in the captured pre-run metrics.

### Analysis conventions

Unless stated otherwise, reported values are medians of the three process-level replicates.
Aggregate bandwidth means the `Aggregate (CPU)` measurement after applying the study's
`payload_multiplier`:

- Grouped fan-out bandwidth is multiplied by the destination count.
- Grouped all-to-all bandwidth is multiplied by `N - 1`.
- Independent-edge patterns already account for every edge and use a multiplier of one.

The analysis considers CPU aggregate time, HIP-event time, executor duration, overhead, tail
latency, and per-edge fairness. This is necessary because a sum of per-transfer HIP-event
bandwidths can substantially overstate realized workload throughput.

## Phase 1: latency, size crossover, and direction

### Remote point-to-point transfers

The large-message remote bandwidth of `D` and `B` is nearly identical:

| Transfer size | `D` aggregate | Best `B` aggregate | Best observed SubExecutors | Best `B` / `D` |
|---:|---:|---:|---:|---:|
| 1 MiB | 1.36 GB/s | 1.28 GB/s | 4 | 0.94 |
| 4 MiB | 3.75 GB/s | 6.03 GB/s | 8 | 1.61 |
| 16 MiB | 12.16 GB/s | 12.78 GB/s | 2 | 1.05 |
| 64 MiB | 29.81 GB/s | 32.04 GB/s | 16 | 1.08 |
| 256 MiB | 42.02 GB/s | 43.10 GB/s | 16 | 1.03 |
| 1 GiB | 46.99 GB/s | 47.42 GB/s | 8 | 1.01 |

Remote traffic approaches an approximately 47 GB/s plateau between 256 MiB and 1 GiB. The
exact 90% crossing depends on regime and SubExecutor count: steady-state `D` crosses at
256 MiB, while the isolated-operation `D` median remains just below the threshold until 1 GiB.

The most important observation is the convergence at large sizes. A batch can alter launch
cost and decomposition, but it cannot substantially raise the bandwidth of a saturated remote
path. At 1 GiB, the best observed `B` advantage is only 0.9%.

### Small-message latency

At 4 KiB in the isolated-operation regime:

| Path | Executor | HIP-event p50 | CPU aggregate duration | Reported overhead |
|---|---|---:|---:|---:|
| Local | `D` | 28 us | 877 us | 351 us |
| Local | `B1` | 25 us | 1,011 us | 401 us |
| Remote | `D` | 19 us | 771 us | 285 us |
| Remote | `B1` | 24 us | 979 us | 384 us |

A one-entry remote batch adds approximately 5 us to median HIP-event latency and roughly
0.2 ms to the entire isolated operation in this harness. Under steady repetition, local `B1`
falls to approximately 4 us per operation, local `D` to 11 us, and both remote executors to
approximately 7 us. Much of the isolated-operation cost is therefore control-plane work that
is amortized when the queue remains active.

### Local point-to-point transfers

Local batched copies behave very differently from remote copies:

| Transfer size | `D` aggregate | Best `B` aggregate | Best observed SubExecutors | Best `B` / `D` |
|---:|---:|---:|---:|---:|
| 1 MiB | 0.99 GB/s | 1.18 GB/s | 1 | 1.19 |
| 4 MiB | 3.63 GB/s | 7.85 GB/s | 2 | 2.16 |
| 16 MiB | 12.67 GB/s | 18.22 GB/s | 1 | 1.44 |
| 64 MiB | 30.62 GB/s | 97.22 GB/s | 1 | 3.18 |
| 256 MiB | 48.58 GB/s | 491.50 GB/s | 8 | 10.12 |
| 1 GiB | 55.31 GB/s | 854.47 GB/s | 2 | 15.45 |

The local path contains parallel memory and copy resources that chunk decomposition can expose.
The remote path instead encounters a link-level ceiling. This produces a fundamental rule:

> Decomposition improves throughput only when the path behind the operation contains
> independently usable resources.

The local results should not be described as raw HBM bandwidth. Standard `D` reaches only
55 GB/s despite multi-terabyte-per-second HBM capability, and even the faster `B` result remains
far below the HBM hardware limit. These measurements characterize the selected copy mechanism,
runtime, and scheduling path.

Neither local executor convincingly reaches a plateau before the largest tested size. The
90%-of-largest-value crossing is 1 GiB and is right-censored; larger transfers are required to
establish the real plateau.

### SubExecutor selection and variability

There is no stable universal SubExecutor optimum. The best observed count changes with size,
path, and timing regime. For example, 1 GiB local `B2` has a median of 854 GB/s but spans
approximately 670--1,075 GB/s across the three replicates.

The robust conclusion is that local `B` is much faster than local `D` for large transfers. The
claim that `B2` is always optimal is not robust. Production tuning should optimize a lower
percentile or stability-adjusted objective rather than selecting the largest sample median.

### Tail behavior

Small isolated operations exhibit substantial tail amplification:

- Between 4 and 256 KiB, p99/p50 duration ratios are commonly 1.5--2.4.
- Remote transfers reach ratios near 1.01 by 64 MiB.
- At 256 MiB--1 GiB, bidirectional and independent-edge tails are generally near 1.00.

Tiny-message comparisons are consequently more sensitive to launch jitter, scheduling, and
process-level noise than large-message comparisons.

### Bidirectional transfers

Large simultaneous opposite-direction transfers nearly double aggregate bandwidth:

| Size | Unidirectional `D` | Bidirectional `D` | Gain |
|---:|---:|---:|---:|
| 256 MiB | 42.02 GB/s | 82.10 GB/s | 1.95 |
| 1 GiB | 46.99 GB/s | 92.14 GB/s | 1.96 |

Best `B` reaches 83.31 GB/s at 256 MiB and 93.26 GB/s at 1 GiB. Direction asymmetry at 1 GiB
is below 0.1%, and the CPU/event overlap ratio is approximately 0.95--0.96.

These results indicate that the tested pair has largely independent resources for opposite
directions. A single unidirectional link bandwidth should not be treated as a shared total
bidirectional budget.

## Phase 2: peer scaling and root contention

### Large-message scaling

At 256 MiB per edge:

| Pattern | Peers | Effective aggregate | Per-peer bandwidth | Scaling efficiency |
|---|---:|---:|---:|---:|
| Grouped `D` fan-out | 1 | 46.79 GB/s | 46.79 GB/s | 100% |
| Grouped `D` fan-out | 7 | 47.17 GB/s | 6.74 GB/s | 14% |
| Best grouped `B` fan-out | 7 | 47.82 GB/s | 6.83 GB/s | 15% |
| Independent `D` fan-out | 7 | 291.81 GB/s | 41.69 GB/s | 90% |
| Independent `B` fan-out | 7 | 292.52 GB/s | 41.79 GB/s | 89% |
| Independent `D` fan-in | 7 | 280.93 GB/s | 40.13 GB/s | 86% |
| Independent `B` fan-in | 7 | 285.71 GB/s | 40.82 GB/s | 87% |

Grouped HIP `D` and `B` remain near one remote path's bandwidth regardless of destination
count. Their destination work is effectively serialized inside the logical transfer.
Independent streams retain approximately 86--90% scaling efficiency through seven peers.

Because independent traffic scales well on the same GPU, memory, fabric, and payload, the
grouped plateau cannot be attributed primarily to source HBM, destination HBM, or aggregate
XGMI saturation. It is a submission-graph bottleneck.

### Fan-out, fan-in, and fairness

At seven peers and 256 MiB:

- `D` fan-in is 3.7% slower than fan-out.
- `B` fan-in is 2.3% slower than fan-out.
- Median per-edge coefficients of variation are below 1% for both `D` fan-out and fan-in.
- Total minimum-to-maximum edge spread is approximately 3%.

The near symmetry makes severe source-read versus destination-write imbalance, major
directional XGMI asymmetry, and one dominant slow peer unlikely explanations. The remaining
loss is more consistent with modest endpoint contention and incomplete queue overlap.

### Small-message grouping crossover

For seven-peer fan-out:

| Size per edge | Best grouped `B` / grouped `D` | Best grouped `B` / independent `D` |
|---:|---:|---:|
| 64 KiB | 0.96 | 2.07 |
| 1 MiB | 1.05 | 1.74 |
| 16 MiB | 0.98 | 0.44 |
| 256 MiB | 1.01 | 0.16 |

The grouped-versus-independent crossover lies between 1 and 16 MiB in the tested sweep:

- Below the crossover, fewer submissions and less scheduling work dominate.
- Above the crossover, simultaneous payload movement dominates.

For seven-peer grouped `B`, one or two SubExecutors are sufficient. For large independent
traffic, `B1` is generally best. More chunking does not recover the concurrency lost by placing
multiple destinations in one grouped HIP operation.

## Phase 3: distributed patterns

### Large-message aggregate throughput

At 256 MiB per directed edge:

| GPUs | Ring `D` | Grouped all-to-all `D` | Independent all-to-all `D` |
|---:|---:|---:|---:|
| 2 | 83.4 GB/s | 82.7 GB/s | 83.0 GB/s |
| 4 | 152.3 GB/s | 175.2 GB/s | 410.1 GB/s |
| 8 | 272.8 GB/s | 362.1 GB/s | 1,628.4 GB/s |

For eight GPUs:

- Ring bandwidth is approximately 34.1 GB/s per directed edge.
- Independent all-to-all is approximately 29.1 GB/s per directed edge across 56 edges.
- Grouped all-to-all is approximately 6.5 GB/s per directed edge.
- Independent all-to-all is 4.50 times faster than grouped all-to-all.

Each source in grouped all-to-all effectively drives roughly one link-equivalent of output and
divides it among seven destinations. Independent all-to-all allows each source to drive multiple
destinations concurrently.

This leads to an important collective-design principle:

> The scalable unit is the number of simultaneously progressing edges per source and
> destination, not the total number of logical edges in the communication graph.

### `D` versus `B` in distributed traffic

At 256 MiB, `D` and `B` are effectively tied:

- Eight-GPU ring: best `B` / `D` = 1.00.
- Eight-GPU grouped all-to-all: best `B` / `D` = 0.99.
- Eight-GPU independent all-to-all: best `B` / `D` = 0.97.

At 1 MiB, batching sometimes improves grouped submission cost, but results are much more
variable and CPU/event overlap is low. Those small-message aggregate values should not be used
as estimates of fabric capacity.

### Physical topology and submission topology

Grouped and independent all-to-all have the same physical byte graph but very different
performance. Communication topology therefore has two relevant layers:

1. **Physical topology:** GPUs, links, routes, and memory controllers.
2. **Submission topology:** streams, batches, queues, serialization constraints, and backend
   decomposition.

A performance model that describes only physical links cannot explain the 4.5-times gap between
the two eight-GPU all-to-all expressions.

## Phase 4: queue and mechanism controls

### Hardware queue scaling

Seven-peer independent fan-out with 256 MiB per edge produces the clearest serialization
signature:

| Hardware queues | `D` CPU aggregate | `B` CPU aggregate | Sum of individual event bandwidths |
|---:|---:|---:|---:|
| 1 | 51.23 GB/s | 52.24 GB/s | approximately 341 GB/s |
| 2 | 84.92 GB/s | 83.44 GB/s | approximately 342 GB/s |
| 4 | 152.77 GB/s | 153.50 GB/s | approximately 342 GB/s |
| 8 | 250.23 GB/s | 266.50 GB/s | approximately 340 GB/s |
| 16 | 269.38 GB/s | 266.47 GB/s | approximately 341 GB/s |

Individual HIP-event bandwidth is almost invariant, while CPU-observed workload throughput
increases by more than five times. HIP events describe how quickly a copy executes after its
stream becomes runnable; CPU makespan includes time spent waiting for queue availability.

This is directly analogous to queueing theory:

- HIP-event duration approximates service time.
- CPU aggregate duration includes waiting time and service time.
- Healthy service time does not imply low queueing delay.

Eight queues capture nearly all useful overlap for seven independent transfers. `B` shows no
gain from 8 to 16 queues, while `D` gains only about 8%. Grouped `D` remains around 46--47 GB/s
for every queue count because a one-stream expression cannot use the additional queues.

### HSA DMA

| Seven-peer, 256 MiB fan-out | Default HIP DMA at 16 queues | HSA DMA |
|---|---:|---:|
| Grouped `D` | 46.99 GB/s | 290.47 GB/s |
| Independent `D` | 269.38 GB/s | 259.72 GB/s |

HSA DMA increases grouped throughput by 6.2 times and brings it close to independent-stream
performance. It does not improve the already-independent form and is somewhat more variable
there.

This is not merely a constant-factor faster implementation. The backend changes the effective
concurrency semantics of the same high-level grouped expression. API-level grouping does not
fully determine whether destinations execute serially or concurrently.

### Explicit engine placement

All three explicit-engine replicates fail immediately with:

```text
[ERROR] Transfer 0: DMA 0.0 does not exist or cannot copy between src/dst
```

This establishes that engine 0 is invalid for `G0 -> G1` in this configuration. It does not
establish whether engines 1--6 are available, because the combined expression fails before they
are attempted. A useful engine-topology study must probe each source, destination, and engine in
a separate fail-independent case.

## Unified performance model

The observations can be summarized with a transfer-concurrency model:

```text
realized throughput = min(P * b, Q * b, F, M)
```

where:

- `P` is the number of independently progressing transfer fronts exposed by the expression and
  backend.
- `Q` is effective hardware queue concurrency.
- `b` is the single-edge service bandwidth.
- `F` is the relevant fabric limit.
- `M` is the source or destination memory-system limit.

Fixed launch and synchronization cost must also be added for small messages. This creates a
transfer equivalent of the compute roofline model:

1. **Latency region:** fixed control cost dominates tiny transfers.
2. **Concurrency region:** streams and hardware queues limit multi-edge workloads.
3. **Fabric or memory region:** sufficiently concurrent large transfers reach a physical
   bandwidth ceiling.

Changing `D` to `B` primarily moves the latency boundary. Changing grouped to independent, or
HIP to HSA, changes exposed concurrency. Neither can raise a fully saturated physical link
ceiling.

## Foundational conclusions

### The transfer expression is part of the machine

A custom expression is not just a description of desired bytes. It determines streams, queue
pressure, serialization, and therefore which hardware resources can participate. Grouping the
same edges differently changes performance by up to 6.2 times in fan-out and 4.5 times in
all-to-all.

### Batching is control-plane compression

Batching should not be assumed to create data-plane parallelism. Its primary general advantage
is reducing API and scheduling work. It is most valuable below the size at which serialized
payload time exceeds saved control time.

### A bandwidth plateau does not prove hardware saturation

Grouped fan-out plateaus near 47 GB/s, but independent fan-out reaches 292 GB/s on the same
hardware. Before attributing a plateau to HBM or XGMI, the workload must demonstrate that it
exposes enough independently schedulable work.

### Per-transfer health can coexist with workload failure

At one hardware queue, every transfer still reports approximately 49 GB/s on its own stream,
while the workload delivers only 51 GB/s instead of approximately 269 GB/s. Per-transfer event
measurements can therefore look healthy during severe system-level serialization.

### Backend semantics are performance semantics

HIP and HSA produce radically different grouped fan-out behavior. Backend selection determines
not only implementation overhead but also effective execution structure. Performance-sensitive
software should not assume that grouping semantics are portable across backends or runtime
versions.

## Recommended operating policy

| Workload | Recommended starting point | Reason |
|---|---|---|
| Remote one-to-one, large | `D` | `B` provides no material plateau improvement. |
| Local one-to-one, large | `B`, then tune conservatively | Batched decomposition exposes much more local parallelism. |
| Fan-out up to about 1 MiB per edge | Grouped `B1` | Submission-cost reduction outweighs serialization. |
| Fan-out from about 16 MiB per edge | One independent stream per peer | Payload concurrency dominates control overhead. |
| Seven independent large transfers | At least 8 hardware queues | Eight queues capture nearly all measured overlap. |
| Large all-to-all | Independent edges | Grouped per-source serialization severely limits throughput. |
| Grouped fan-out where supported | Evaluate HSA DMA | HSA restored destination concurrency in this study. |
| Performance diagnosis | Use CPU aggregate and event timing | Event-only measurements omit queue waiting. |

The 1--16 MiB crossover interval is specific to this software and machine state. An adaptive
runtime should calibrate it rather than hard-code it as an architectural constant.

## Limitations and cautions

### Preflight health state

The [`healthcheck.txt`](results/20260710T1855Z_preflight/healthcheck.txt) preflight did not pass:

- GPU 3 showed substantially reduced HBM read and write results.
- All XGMI pairs missed the health check's acceptance threshold.

The completed study was randomized and began each phase without reported GPU processes or
thermal violations, so its internal comparisons remain informative. Absolute bandwidth values
should nevertheless be treated as measurements of this node state, not a clean architectural
MI300X baseline.

### Replicate count

Three replicates are enough to identify large effects such as 47 versus 292 GB/s, but are not
enough to rank noisy SubExecutor choices with high confidence. Local `B` tuning in particular
would benefit from more replicates and confidence intervals.

### Right-censored plateaus

Local bandwidth continued to rise at the 1 GiB maximum size. The experiment identifies no true
local plateau, only the largest observed point.

### Engine topology coverage

The fail-fast explicit-engine expression tested only the first invalid assignment in practice.
It should not be interpreted as a complete engine-availability map.

## Open questions and follow-up experiments

1. **What mechanism gives local `B` its large advantage?** Capture SDMA-engine utilization,
   HBM traffic, and chunk overlap to distinguish multi-engine concurrency from another local
   copy path.
2. **Why does grouped HSA become concurrent?** Trace queue and engine assignment for every
   destination under HIP and HSA.
3. **Where is the true local plateau?** Extend the size range or use repeated fixed-size windows
   large enough to maintain steady local traffic.
4. **What causes local `B` variability?** Correlate replicates with engine mapping, GPU clocks,
   temperature, experiment order, and queue assignment.
5. **Where is the precise grouping crossover?** Add dense sizes between 1 and 16 MiB for each
   peer count.
6. **Does the queue threshold track peer count?** Repeat queue sweeps at 2, 4, and 7 peers,
   including queue counts close to the exact number of active transfers.
7. **Can explicit engine placement improve automatic scheduling?** Probe each engine and GPU
   pair independently, retaining unsupported combinations as topology data.
8. **Are these backend semantics stable across ROCm versions?** Repeat the mechanism controls
   after runtime or driver upgrades.
9. **How different is a healthy node?** Repeat on a system passing both HBM and XGMI preflight
   criteria.
10. **How does transfer concurrency interact with compute?** Add dependent and independent GPU
    kernels to determine whether queue waiting overlaps useful work or extends application
    critical paths.
11. **What is the energy cost of concurrency?** Measure power and joules per byte across grouped,
    independent, HIP, and HSA implementations.
12. **Can the runtime choose automatically?** Use calibrated latency, queue, and bandwidth
    parameters to choose grouping, executor, and queue count from message size and topology.

## Transformative perspective

The most general lesson is:

> Data movement performance should be modeled as scheduling a graph onto streams, hardware
> queues, copy engines, memory systems, and links--not merely as sending bytes across a fabric.

Under that model, the apparently separate observations become one coherent result:

- Local `B` wins because decomposition exposes latent endpoint parallelism.
- Remote `B` converges with `D` because the link becomes the ceiling.
- Grouped HIP fan-out plateaus because the submission graph exposes one progress front.
- Independent fan-out scales because it exposes multiple fronts and enough queues.
- HSA changes grouped behavior because it maps the same logical operation differently.
- HIP events remain healthy under serialization because they measure service rather than wait.
- Independent all-to-all outperforms grouped all-to-all because its queue topology better matches
  its physical topology.

This perspective turns executor selection, batching, grouping, and queue count from incidental
API details into first-class communication-algorithm parameters.

## Reproducing the case-level analysis

The included [`analyze_results.py`](analyze_results.py) script converts all executed cases into
a case-level CSV with effective payload and CPU/event overlap metrics:

```bash
python3 studies/dma_bma/analyze_results.py \
  studies/dma_bma/results/20260710T1914Z_full_phase1 \
  studies/dma_bma/results/20260710T1942Z_full_phase2 \
  studies/dma_bma/results/20260710T2018Z_full_phase3 \
  studies/dma_bma/results/20260710T2028Z_full_phase4 \
  --output dma_bma_full.csv
```

The raw logs, exact expressions, per-case environments, randomized execution manifests, and
machine metadata remain the authoritative record for every result in this document.
