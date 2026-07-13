# DMA and batched-DMA performance study

This study characterizes the performance and behavior of TransferBench's standard DMA
executor (`D`) and batched-DMA executor (`B`) on one eight-GPU MI300X node. It is designed
to separate API overhead, SDMA concurrency, queue serialization, batch decomposition, and
XGMI contention instead of mixing them into one large all-to-all result.

The completed study results, conclusions, and design guidance are documented in
[RESULTS.md](RESULTS.md).

The study uses custom transfer definitions so that the number of logical transfers, streams,
sources, destinations, and batched-DMA SubExecutors are controlled independently.

## Questions the study answers

1. At what message size does each executor transition from latency-bound to bandwidth-bound?
2. What overhead does `B` add or remove for a one-to-one copy relative to `D`?
3. For one-to-many traffic, when is one batched operation better than independent DMA streams?
4. How many batched-DMA SubExecutors are useful for each size and peer count?
5. At what peer count do source HBM, destination HBM, XGMI, SDMA engines, or HIP hardware
   queues become the bottleneck?
6. Are fan-out and fan-in symmetric? Are opposite directions between a pair symmetric?
7. How much does bidirectional traffic improve aggregate bandwidth, and when does it create
   contention?
8. How do ring and all-to-all traffic differ from isolated or root-centered traffic?
9. When do HIP-event bandwidth and CPU wall-clock aggregate bandwidth diverge, indicating
   delayed starts or queue serialization?
10. Does explicit HSA/SDMA-engine control change throughput, overlap, or variability?

## Important TransferBench semantics

- `D` is standard DMA. A logical transfer may have one source and multiple destinations.
  Its destination copies are queued on that transfer's stream.
- Multiple `D` transfer definitions using the same executor receive separate streams and can
  overlap, subject to `GPU_MAX_HW_QUEUES` and hardware limits.
- `B` uses `hipMemcpyBatchAsync`. It requires exactly one source and at least one destination.
- The `B` SubExecutor count splits the transfer into chunks. With `S` SubExecutors and `P`
  destinations, TransferBench creates `S * P` batch entries.
- `B` cannot select a specific SDMA engine. `D0.3` can request engine 3 and thereby uses the
  HSA copy path; all transfers sharing that executor must either specify engines or omit them.
- A single `B` operation cannot represent multiple sources. Many-to-one and all-to-all
  therefore require one `B` logical transfer per source.
- The HIP path normally uses the source GPU's DMA agent for GPU-memory sources, even if a
  different executor index is written in the expression. This study keeps each executor on
  its source GPU unless it is explicitly testing engine placement.
- `USE_HIP_EVENTS=1` measures an individual DMA operation on its stream. The aggregate CPU
  time measures completion of the whole test. Both are required: per-transfer numbers can
  look healthy even when transfers waited for an available hardware queue.
- TransferBench accounts `numBytes` once per logical transfer, not once per destination. For
  grouped fan-out, multiply the reported transfer and aggregate bandwidth by the peer count to
  obtain effective bytes moved. For grouped all-to-all, multiply by `N-1`. The generated plan
  records this as `payload_multiplier`; independent-edge patterns already have multiplier 1.
- Independent fan-in allocates a separate destination buffer for every logical transfer. It
  measures contention at the same destination GPU/HBM complex, not multiple writers racing on
  one address range.

## Controlled variables

Keep these constant within a comparison block:

- Same TransferBench binary, ROCm version, driver, firmware, GPU partition mode, clocks, and
  power cap.
- Same memory type (`G`, coarse-grained GPU memory) and byte count per source-destination edge.
- `USE_HIP_EVENTS=1`, five warmups, and validation once after all timed iterations.
- No other GPU processes, stable thermals, and the same host tuning.
- `GPU_MAX_HW_QUEUES=16` except in the queue-scaling phase.
- Randomized experiment order and independent process-level replicates.

Do not compare results collected while another GPU workload is present. On this machine a
long-running `hipblaslt-bench` process was observed on all GPUs while this plan was created.
The runner refuses execution in that condition unless `--allow-busy` is explicitly supplied.

## Experiment phases

### Phase 1: latency, size crossover, and batch decomposition

Sweep transfer size for local `G0 -> G0` and remote `G0 -> G1` copies:

- `D` with one logical transfer.
- `B` with 1, 2, 4, 8, and 16 SubExecutors.
- Remote unidirectional and simultaneous bidirectional copies.
- Single-operation timing (`NUM_SUBITERATIONS=1`) and a steady-state regime that repeats small
  operations within each timed iteration.

Sizes in the full profile: 4 KiB through 1 GiB in fourfold steps. The local copy separates
HBM/SDMA behavior from XGMI behavior. The important outputs are latency, bandwidth, p50/p95/p99,
the `B`/`D` crossover size, and the best `B` chunk count at each size.

### Phase 2: peer scaling and root contention

For peer counts 1, 2, 4, and 7, compare:

- Grouped fan-out: one source, one logical transfer, multiple destinations.
- Independent fan-out: one source, one logical transfer/stream per destination.
- Independent fan-in: multiple source GPUs, one destination, one logical transfer per source.
- `D` versus `B`, sweeping the `B` SubExecutor count.

Grouped `D` versus independent `D` isolates stream concurrency. Grouped `B` versus independent
`D` is the primary batching comparison. Fan-out versus fan-in reveals source/destination HBM and
directional XGMI pressure. Report aggregate bandwidth, per-peer bandwidth, scaling efficiency,
tail latency, and fairness.

### Phase 3: distributed communication patterns

Use 2, 4, and 8 GPUs for:

- Unidirectional ring: one outgoing and one incoming edge per GPU.
- Grouped all-to-all: one multi-destination logical transfer per source GPU.
- Independent-edge all-to-all: one logical transfer per directed edge.

Compare `D` and `B`. The grouped and independent-edge forms move the same bytes over the same
links but express different stream/batch structures. This reveals whether the limiting resource
is the fabric, memory controllers, stream scheduling, or submission mechanism.

### Phase 4: mechanism and serialization controls

- Repeat seven-peer independent fan-out with `GPU_MAX_HW_QUEUES=1,2,4,8,16`.
- Compare the default HIP DMA path, `USE_HSA_DMA=1`, and explicit `D0.<engine>` assignments.
- Retain a grouped one-stream control while changing hardware-queue limits.

The expected queue-serialization signature is stable individual HIP-event bandwidth combined
with worse aggregate CPU time. Explicit engine requests can fail when an engine is unavailable
for a source/destination pair; those failures are useful topology data and are retained in logs.

## Primary comparisons and derived metrics

For each comparison, use the median of process-level replicates and retain the spread.

- **Batch speedup:** `aggregate_B_grouped / aggregate_D_grouped` and
  `aggregate_B_grouped / aggregate_D_independent`.
- **Peer scaling efficiency:** `aggregate(P) / (P * one_peer_bandwidth)`.
- **Per-peer efficiency:** `aggregate(P) / P`.
- **Bidirectional gain:** `aggregate_bidirectional / aggregate_unidirectional`.
- **Queue-overlap ratio:** CPU-timed aggregate bandwidth divided by the sum of individual
  HIP-event bandwidths. A falling ratio indicates serialization or launch/scheduling overhead.
- **Fairness:** minimum/median/maximum per-edge bandwidth and coefficient of variation.
- **Tail behavior:** p95 and p99 duration divided by p50.
- **Direction asymmetry:** `abs(BW(A->B) - BW(B->A)) / mean(BW(A->B), BW(B->A))`.
- **Crossover points:** smallest size where bandwidth reaches 90% of the large-message plateau,
  and smallest size where `B` consistently exceeds `D` across replicates.

Do not use only the sum of per-transfer bandwidths. Always inspect the `Aggregate (CPU)` row,
Executor duration, overhead, and per-iteration distribution. Apply `payload_multiplier` before
comparing grouped and independent-edge patterns.

## Running the study

The runner defaults to planning only; it does not touch the GPUs:

```bash
./studies/dma_bma/run_study.sh --profile quick --phase all
```

Validate every generated custom expression using TransferBench `dryrun`:

```bash
./studies/dma_bma/run_study.sh --profile quick --phase all --validate
```

Execute a quick phase after the node is idle:

```bash
./studies/dma_bma/run_study.sh --profile quick --phase 1 --execute
```

Run the full study one phase at a time:

```bash
./studies/dma_bma/run_study.sh --profile full --phase 1 --execute
./studies/dma_bma/run_study.sh --profile full --phase 2 --execute
./studies/dma_bma/run_study.sh --profile full --phase 3 --execute
./studies/dma_bma/run_study.sh --profile full --phase 4 --execute
```

Useful overrides:

```bash
TB_BIN=/path/to/TransferBench \
RESULTS_ROOT=/scratch/transferbench-results \
NUM_ITERATIONS=50 NUM_WARMUPS=10 \
./studies/dma_bma/run_study.sh --profile full --phase 2 --execute
```

Run the built-in DMA/BMA comparison as a supplementary check:

```bash
GPU_MAX_HW_QUEUES=16 EXE_INDEX=0 NUM_GPU_DEVICES=8 \
NUM_SUB_EXECS=1,2,4,8,16 \
./build-perf/TransferBench bmasweep
```

## Result layout

Each invocation creates a timestamped directory beneath `studies/dma_bma/results/` unless
`RESULTS_ROOT` or `--output` is supplied:

```text
<run>/
  plan.tsv                 Complete plan, including actual-payload multiplier
  manifest.tsv             Actual randomized execution order and exit status
  metadata/                Host, ROCm, GPU, process, topology, git, and tuning state
  definitions/             Exact custom expression for every experiment
  environments/            Exact per-experiment environment
  raw/                     TransferBench CSV-like raw output and errors
  validation/              dryrun parser output when --validate is used
```

`plan.tsv`, `manifest.tsv`, definitions, environments, and raw logs together are the durable
record. Never discard failed runs: a nonzero status, queue warning, or unsupported engine is an
important observation. Add an analysis notebook or script later without rewriting the raw data.
