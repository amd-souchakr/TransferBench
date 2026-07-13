# GPU-initiated SDMA all-to-all results

> [!IMPORTANT]
> The TB/s all-to-all values are eight-GPU node aggregates, not per-GPU egress rates. A subsequent
> completion-semantics audit replaced ring-read-pointer polling with an explicit SDMA fence. The
> audited implementation still reached 2.464 TB/s at 1 GiB per edge, corresponding to 325--332
> GB/s per source GPU. See [COMPLETION_AUDIT.md](COMPLETION_AUDIT.md).
>
> A newer CTA implementation reduces all-to-all launches from 56 to 8 while preserving explicit
> fence completion. Its adaptive 1 KiB--1 GiB measurements and current CPU-DMA comparison are in
> [CTA_RESULTS.md](CTA_RESULTS.md).

## Executive summary

GPU-initiated SDMA can outperform the CPU-initiated DMA all-to-all path substantially, but only
after exposing the independently selected SDMA engines to concurrent GPU kernel submissions.

- The reference single-stream GISDMA implementation reached **374.3 GB/s** CPU-timed at
  256 MiB per edge. Its seven destinations per source executed serially.
- The optimized multi-stream implementation reached **2.221 TB/s** at 256 MiB per edge and
  **2.486 TB/s** at 1 GiB per edge.
- At 256 MiB, optimized GISDMA was **1.56x** the focused CPU-DMA control (1.426 TB/s) and
  **5.93x** the reference single-stream GISDMA result.
- Eight hardware queues captured nearly all useful concurrency. At 1 GiB, 8 and 16 queues were
  effectively tied (2.484 versus 2.486 TB/s).
- Per-edge bandwidth remained approximately 47--48 GB/s. The optimization improves overlap;
  it does not change the saturated bandwidth of an individual XGMI path.

The best practical configuration from this focused study is one GISDMA queue and HIP stream per
directed edge, HSA preferred-engine selection, and `GPU_MAX_HW_QUEUES=8` or higher. Eight queues
are preferred unless a short 256 MiB workload justifies testing 16 on the target deployment.

## Environment and method

- Eight AMD Instinct MI300X GPUs (`gfx942`), fully connected by single-hop XGMI.
- TransferBench 1.68.00 based on `develop` revision `8999f31` plus the GISDMA integration.
- ROCm 7.2.1 / HIP 7.2.53211.
- Default coarse-grained GPU memory (`MEM_TYPE=0`).
- Five timed iterations and two warmups per focused case.
- One process-level run per configuration; conclusions avoid fine-grained ranking where the
  observed difference is small.
- `NUM_SUB_EXEC=1`; GISDMA queue count is determined by the seven destination edges, not this
  otherwise required parser field.
- Every case ran TransferBench's default end-of-test full-buffer validation and completed
  successfully. The runner's former `VALIDATE` variable was inert and has been removed.

Raw logs and machine-specific run artifacts are intentionally not committed. The focused summary
below records the measurements used for the conclusions.

## Focused results

| Executor | Size per edge | HIP hardware queues | CPU-timed aggregate | Sum of edge event bandwidths |
|---|---:|---:|---:|---:|
| CPU DMA | 256 MiB | 16 | 1.426 TB/s | 2.676 TB/s |
| GISDMA, optimized | 256 MiB | 4 | 1.170 TB/s | 2.704 TB/s |
| GISDMA, optimized | 256 MiB | 8 | 2.129 TB/s | 2.667 TB/s |
| GISDMA, optimized | 256 MiB | 16 | **2.221 TB/s** | 2.666 TB/s |
| GISDMA, optimized | 1 GiB | 8 | 2.484 TB/s | 2.684 TB/s |
| GISDMA, optimized | 1 GiB | 16 | **2.486 TB/s** | 2.684 TB/s |

The sum of edge event bandwidths is stable because service time remains near one saturated XGMI
path per edge. CPU-timed aggregate bandwidth captures queue waiting, submission skew, and the
actual all-to-all makespan, so it is the primary metric.

### Queue scaling

At 256 MiB, increasing the hardware queue limit from 4 to 8 raised CPU-timed throughput by
1.82x. Increasing from 8 to 16 added 4.3% in this single focused run. At 1 GiB, the difference
between 8 and 16 queues was only 0.1%.

This matches the earlier CPU-DMA study: seven concurrent edges per source need roughly eight HIP
hardware queues. Four queues execute the edge kernels in about two waves. For sufficiently large
messages, launch overhead is amortized and eight queues are enough.

### Message-size scaling

Moving from 256 MiB to 1 GiB increased the 16-queue result from 2.221 to 2.486 TB/s, an 11.9%
gain. At 1 GiB:

- aggregate edge-event bandwidth was 2.684 TB/s;
- CPU-timed bandwidth was 92.6% of that value;
- individual edges ranged from 46.95 to 48.65 GB/s.

The remaining gap is primarily whole-workload launch/synchronization overhead and start skew,
not loss of link service rate.

### Comparison with the previous DMA study

The previous study measured 1.628 TB/s for eight-GPU independent-edge DMA at 256 MiB per edge.
The focused DMA control here measured 1.426 TB/s, demonstrating normal run/method variability and
the importance of same-run controls. Optimized GISDMA reached 2.221 TB/s in the focused run,
36% above the prior reported result and 56% above the same-run control.

The stronger GISDMA result is consistent with its execution structure: the GPU directly writes
one packet to each destination's preferred KFD SDMA queue, while only tiny queue-driving kernels
consume HIP hardware queues. A larger replicated comparison would be required before claiming a
stable production speedup percentage.

## Optimization opportunities

The main submission bottleneck is resolved. The next opportunities, in priority order, are:

1. **Reduce launch skew and overhead.** A single cooperative kernel with one wave/thread per
   destination could ring all seven queues from one launch, then collectively wait for completion.
   This targets the remaining 7.4% gap at 1 GiB without sacrificing engine concurrency.
2. **Add a persistent queue-driving kernel.** Reusing resident GPU workers across iterations may
   remove repeated HIP launch cost, especially below 256 MiB. It adds lifecycle complexity and is
   not necessary for the large-message result established here.
3. **Support `NUM_SUBITERATIONS`.** The reference GISDMA path currently performs one transfer per
   executor call regardless of this setting. Looping inside the kernel or persistent worker would
   make steady-state studies accurate and reduce host control overhead.
4. **Replicate only the finalists.** For production tuning, repeat 1 GiB with 8 and 16 queues across
   process-level replicates. The present 0.1% difference is noise-sized; broad size or engine
   sweeps are unlikely to be more valuable.

Preferred-engine selection should remain enabled. The topology table shows a distinct preferred
engine for every destination from a source, which is precisely the hardware parallelism the
multi-stream change exposes.
