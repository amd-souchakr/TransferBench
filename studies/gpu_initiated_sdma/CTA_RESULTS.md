# GI-SDMA CTA and message-size results on gfx942

## Conclusion

One-CTA-per-source GI-SDMA is correct and reaches the same large-message fabric plateau as the
one-kernel-per-edge path while reducing eight-GPU all-to-all host submissions from 56 kernels to
8. At 1 GiB per directed edge, three CTA runs produced a median **2.486 TB/s** physical node
aggregate, or **310.7 GB/s per source GPU**. This is consistent with seven 45--48 GB/s outgoing
XGMI links and is not 2.5 TB/s of egress from one GPU.

For 1 GiB all-to-all, CTA was essentially tied with edge-kernel GI-SDMA and was **10.2% faster**
than the same-run CPU-initiated DMA control:

| Path | Physical node aggregate | Per-source egress | Comparison with CTA |
|---|---:|---:|---:|
| GI-SDMA CTA, q8 (median of 3) | **2.486 TB/s** | **310.7 GB/s** | -- |
| GI-SDMA edge, q8 (median of 3) | 2.475 TB/s | 309.4 GB/s | CTA +0.4% |
| CPU-initiated DMA, q8 (1 run) | 2.255 TB/s | 281.9 GB/s | CTA +10.2% |

CTA's clearest launch benefit was shared-source broadcast: median CPU makespan fell from 0.542
to 0.122 ms at 1 KiB and from 0.667 to 0.469 ms at 1 MiB. All-to-all host makespan was dominated
by broader TransferBench orchestration and improved only slightly, but its event-latency tail did
improve: median p99 fell from 0.065 to 0.041 ms at 1 KiB, and median p95 fell from 0.177 to 0.065
ms at 1 MiB.

## Scope and validity

- One eight-GPU AMD Instinct MI300X node; every GPU agent reported `gfx942`.
- Fully connected, single-hop peer fabric. No `gfx1250` host was contacted or characterized.
- ROCm 7.2.1 and amdgpu 6.16.13.
- Default coarse-grained GPU memory, HSA preferred-engine selection, explicit ordered SDMA
  completion fences, and final full-destination validation.
- 136 full-profile cases: zero process failures, zero timeouts, 136 validation passes, and all 120
  GI-SDMA launch/engine checks passed. The 16 CPU-DMA controls have no GI launch check.
- Raw logs and allocation/build artifacts are intentionally not committed. The implementation
  run captured the working-tree patch and base revision `37e067e` in its ignored metadata.

CPU makespan is the primary timing metric. Physical bandwidth is calculated outside TransferBench
without changing its legacy logical-transfer byte accounting:

```text
physical BW = physical edge count * bytes per destination / node CPU makespan
```

HIP events bracket the fence-waiting CTA or edge kernel. They diagnose device service time and
launch skew; their summed bandwidth is not a separately measured node makespan.

## All-to-all CTA size curve

The broad CTA matrix was run once with q8. Each source owns seven persistent KFD queues and
completion words and launches one 64-thread CTA with seven active lanes.

| Size per edge | CPU makespan | Physical aggregate | Per-source egress |
|---:|---:|---:|---:|
| 1 KiB | 0.617 ms | 0.093 GB/s | 0.012 GB/s |
| 4 KiB | 0.606 ms | 0.379 GB/s | 0.047 GB/s |
| 16 KiB | 0.677 ms | 1.355 GB/s | 0.169 GB/s |
| 64 KiB | 1.137 ms | 3.228 GB/s | 0.403 GB/s |
| 256 KiB | 0.600 ms | 24.467 GB/s | 3.058 GB/s |
| 1 MiB | 1.180 ms | 49.763 GB/s | 6.220 GB/s |
| 4 MiB | 1.101 ms | 213.334 GB/s | 26.667 GB/s |
| 16 MiB | 1.334 ms | 704.291 GB/s | 88.036 GB/s |
| 64 MiB | 2.415 ms | 1.556 TB/s | 194.5 GB/s |
| 256 MiB | 7.066 ms | 2.127 TB/s | 265.9 GB/s |
| 1 GiB | 24.205 ms | 2.484 TB/s | 310.5 GB/s |

Small cases are launch- and host-scheduling-bound, so sub-millisecond process-level comparisons
show visible run variation. The monotonic payload trend is the meaningful result: the fabric is
already above 2.1 TB/s at 256 MiB and approaches its expected egress ceiling at 1 GiB.

## CTA versus edge timing

Three q8 process runs were collected for CTA and edge modes at 1 KiB, 1 MiB, and 1 GiB. The table
uses medians.

| Pattern/size | CTA CPU | Edge CPU | CTA event tail | Edge event tail |
|---|---:|---:|---:|---:|
| Broadcast, 1 KiB | **0.122 ms** | 0.542 ms | p99 0.029 ms | p99 0.055 ms |
| Broadcast, 1 MiB | **0.469 ms** | 0.667 ms | p95 0.057 ms | p95 0.060 ms |
| Broadcast, 1 GiB | 22.753 ms | 22.975 ms | p95 22.245 ms | p95 22.314 ms |
| All-to-all, 1 KiB | **0.617 ms** | 0.628 ms | p99 **0.041 ms** | p99 0.065 ms |
| All-to-all, 1 MiB | **1.146 ms** | 1.150 ms | p95 **0.065 ms** | p95 0.177 ms |
| All-to-all, 1 GiB | **24.189 ms** | 24.293 ms | p95 22.938 ms | p95 22.732 ms |

The CTA removes six of seven host submissions per active source but does not change queue count,
engine selection, or payload service rate. Consequently it helps launch-heavy cases and converges
with edge mode at the large-message plateau. The all-to-all CPU timer includes eight executor
threads, preparation, joining, and final synchronization; that fixed orchestration explains why
the 56-to-8 launch reduction is more visible in event tails than in the node makespan.

## CPU-DMA controls

For all-to-all, the same-run single controls were:

| Size per edge | CTA GI-SDMA | Edge GI-SDMA | CPU-initiated DMA |
|---:|---:|---:|---:|
| 1 MiB | 49.763 GB/s | 51.061 GB/s | 5.661 GB/s |
| 256 MiB | **2.127 TB/s** | 2.117 TB/s | 1.205 TB/s |
| 1 GiB | **2.484 TB/s** | 2.475 TB/s | 2.255 TB/s |

The 1 MiB result is dominated by host submission overhead and should not be interpreted as a link
rate. At 256 MiB CTA was 76.5% above the CPU-DMA control; at 1 GiB the advantage narrowed to
10.2% because launch overhead was better amortized for every path. CTA and edge GI-SDMA remain
equivalent in large-message payload service.

The broadcast CPU control intentionally uses the same single shared-source Transfer definition.
TransferBench queues its seven `hipMemcpyAsync` destinations on one stream, so its approximately
48 GB/s 1 GiB result is serialized and is not a best-possible multi-stream CPU broadcast. It is a
semantic control for the shared-source operation, not an optimized CPU broadcast claim.

## Hardware queues and engines

Every full all-to-all GI-SDMA case reported eight active sources, seven work items per source, and
seven distinct preferred engines per source. For example, source GPU 0 used engines
`2,10,12,8,6,14,4`. The mapping comes from HSA preferred-engine masks; it is not statically encoded.

At 1 GiB, CTA q1 and q8 converged for every pattern:

| Pattern | CTA q1 | CTA q8 | q1/q8 |
|---|---:|---:|---:|
| Unidirectional | 48.102 GB/s | 48.341 GB/s | 0.995 |
| Bidirectional | 94.657 GB/s | 94.661 GB/s | 1.000 |
| Broadcast | 328.749 GB/s | 330.731 GB/s | 0.994 |
| All-to-all | 2.496 TB/s | 2.484 TB/s | 1.005 |

This confirms that one HIP hardware queue per source is sufficient for steady-state CTA payload
service. q8 remains the conservative default: tiny cases are noisy, and an independent five-iter
quick q1 all-to-all sample saw a transient long-tail slowdown that did not reproduce in the full
run. More q1 process replication would be needed before changing a production default.

## Implementation lessons

1. Keep one persistent KFD queue, topology-selected engine, and uncached fence word per physical
   copy. A single kernel launch does not imply one SDMA queue.
2. Flatten source-owned copies and assign one active lane to each. Use the smallest whole hardware
   wave (64 threads on gfx942), not one CTA or stream per edge.
3. Submit all `COPY+FENCE` packets before any lane starts completion polling. The CTA barrier is
   necessary to expose all seven engines promptly and to prevent early CTA retirement.
4. Preserve one CTA launch per active source and `NUM_SUBITERATIONS=1`; the host observes one
   launch-latency critical path per source, with sources launched concurrently by TransferBench.
5. Use CPU makespan for collective throughput and physical edge count for the numerator. Use HIP
   events only for device execution and launch-skew diagnosis.
6. Validate every physical destination. A multi-destination broadcast must retain one shared
   source allocation rather than silently turning into seven independent sources.
7. Treat all conclusions as topology-specific. The engine mapping and q1 behavior established on
   fully connected gfx942 do not predict a switched gfx1250 fabric.
