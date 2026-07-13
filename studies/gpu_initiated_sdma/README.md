# GPU-initiated SDMA all-to-all study

This study integrates the GPU-initiated SDMA (`GISDMA`, executor character `S`) implementation
from `origin/users/nileshnegi/feat/rad-sdma-anvil` onto the current `develop` branch and tests
large-message all-to-all performance on one eight-GPU MI300X node.

The completed measurements and conclusions are in [RESULTS.md](RESULTS.md). A follow-up audit of
completion semantics and aggregate-bandwidth interpretation is in
[COMPLETION_AUDIT.md](COMPLETION_AUDIT.md). The newer CTA/message-size study is in
[CTA_RESULTS.md](CTA_RESULTS.md).

## Integration

The `users/souchakr/feat/gi-sdma` branch incorporates the relevant Anvil/GISDMA changes from
`users/nileshnegi/feat/rad-sdma-anvil` onto `develop` revision `8999f31`. Unrelated experimental
TDM and dynamic-IB-verbs branch-base changes are intentionally excluded.

Build with Anvil/KFD support enabled:

```bash
cmake -S . -B build-gisdma \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LOCAL_GPU_TARGET_ONLY=ON \
  -DENABLE_ANVIL_EXEC=ON
cmake --build build-gisdma -j 16
```

The build requires `hsakmt/hsakmt.h`, `libhsakmt`, `libdrm_amdgpu`, and `libdrm`. GISDMA is
disabled by default so normal TransferBench builds do not acquire these dependencies.

Use GISDMA from a custom expression with executor character `S`, or from the all-to-all preset
with `USE_DMA_EXEC=3`:

```bash
NUM_GPU_DEVICES=8 USE_DMA_EXEC=3 NUM_SUB_EXEC=1 \
GPU_MAX_HW_QUEUES=8 MEM_TYPE=0 \
./build-gisdma/TransferBench a2a 1G
```

Set `ANVIL_LAUNCH_MODE=edge|cta`; the default is `edge` for compatibility. Edge mode launches one
single-thread kernel per physical copy. CTA mode flattens every physical copy owned by a source
GPU into a descriptor, assigns one active CTA lane to each descriptor, and launches one smallest
whole-wave CTA per source:

```text
edge all-to-all: 8 sources * 7 edge kernels = 56 launches per iteration
CTA all-to-all:  8 sources * 1 seven-lane CTA = 8 launches per iteration
```

Each physical copy retains its own persistent KFD queue, HSA-selected preferred SDMA engine, and
uncached completion word. Every active CTA lane submits `COPY+FENCE`, the CTA synchronizes, and
only then does each lane poll its own fence. The kernel cannot retire before all destinations have
completed. One Transfer may now contain several GPU destinations; this is used for a true
shared-source broadcast such as:

```bash
ANVIL_LAUNCH_MODE=cta ./build-gisdma/TransferBench cmdline 1G \
  '1 1 (G0->S0->G1G2G3G4G5G6G7)'
```

GISDMA remains local-rank only, requires executor GPU equal to source GPU, requires one
SubExecutor and `NUM_SUBITERATIONS=1`, permits at most 1,024 CTA work items per source, and limits
each destination packet to 1 GiB.

## Optimization implemented

The reference implementation creates one KFD SDMA queue per directed edge and selects a
preferred engine using HSA topology information. On this node, each source's seven remote
destinations map to seven distinct preferred engines (even-numbered engines 2 through 14).

The reference runner nevertheless launches all seven GPU kernels on one HIP stream. Each
kernel waits for its SDMA packet to complete, so the stream serializes the otherwise independent
engines. The integrated optimization creates one stream per edge, launches the seven queue-driving
kernels concurrently, and then synchronizes them. The completion-audited implementation appends
an SDMA fence packet after every copy and keeps the initiating kernel resident until it observes
the uncached fence word. Timing was changed at the same time:

- each edge is measured with HIP events that bracket the fence-waiting kernel;
- executor duration uses the source GPU's CPU-observed makespan;
- the old `makespan / edge_count` approximation is removed.

This is the same submission-topology lesson seen in the CPU-initiated DMA study: large all-to-all
bandwidth depends on simultaneous per-source edges, not merely on constructing multiple queues.

The CTA path keeps that engine concurrency while reducing host kernel submissions. On the tested
fully connected `gfx942` node, all seven peer masks for every source selected distinct engines.
No static engine mapping or switched-fabric assumption is used.

## Focused runner

The runner auto-detects the GPU count and scales three queue points around the number of peers per
source. On eight GPUs these are 4/8/16 queues; on four GPUs they are 2/4/8. It prints the plan by
default and refuses to launch TransferBench unless `--execute` is given. Execution also refuses
to start if another KFD process is active.

```bash
./studies/gpu_initiated_sdma/run_study.sh --plan
./studies/gpu_initiated_sdma/run_study.sh --execute
```

Useful overrides:

```bash
TB_BIN=/path/to/TransferBench NUM_ITERATIONS=7 NUM_WARMUPS=3 TIMEOUT_SECONDS=300 \
RESULTS_ROOT=/scratch/gisdma-results \
./studies/gpu_initiated_sdma/run_study.sh --execute
```

When HSA reports several eligible engines for a peer, the default
`ANVIL_ENGINE_SELECTION=peer` policy distributes a source GPU's peer queues across the mask.
Set `ANVIL_ENGINE_SELECTION=lowest` only as a serialization control. A failed HSA engine query is
fatal; the MI300X OAM table is used only when explicitly requested with
`ANVIL_USE_HSA_ENGINE=0`.

TransferBench always validates once after all iterations when `ALWAYS_VALIDATE=0`; there is no
`VALIDATE` environment switch. Each result directory contains `summary.tsv`, full raw logs,
GPU/ROCm metadata, git status, and the exact uncommitted integration patch used for the run.

## CTA message-size runner

`run_cta_sweep.sh` is plan-first and supports a reduced `quick` profile and the complete requested
`full` profile:

```bash
./studies/gpu_initiated_sdma/run_cta_sweep.sh --plan --profile quick
./studies/gpu_initiated_sdma/run_cta_sweep.sh --plan --profile full
./studies/gpu_initiated_sdma/run_cta_sweep.sh --execute --profile full
```

Before execution it requires exactly eight visible GPU agents and requires every agent to report
`gfx942`. It refuses to run while another KFD process is active, dry-runs every generated transfer
definition, applies size-dependent iteration counts, enables p50/p95/p99 event timing, and uses an
external timeout for every case. It benchmarks:

- `G0 -> G1` unidirectional;
- concurrent `G0 <-> G1` bidirectional;
- one shared `G0` source allocation broadcast to `G1..G7`;
- all 56 directed non-local pairs.

The analyzer computes physical bandwidth as `edge_count * message_size / CPU_makespan`, rather
than changing TransferBench's legacy byte-accounting rules. It also records per-source and
per-edge bandwidth, event timing and percentiles, CPU/event overlap, validation/timeout status,
launch count, CTA work items, and queue-to-engine mappings. Raw logs and run artifacts remain
ignored; only durable conclusions are committed.

These guards and results are specific to the fully connected, single-hop eight-GPU `gfx942`
topology. They must not be generalized to the four-GPU switched `gfx1250` system.
