# GISDMA completion and timing audit

## Conclusion

The original 2+ TB/s result was easy to misread but was not 2+ TB/s of egress from one MI300X.
It was the physical bytes moved by all 56 directed edges divided by the eight-GPU node makespan.
At 1 GiB per edge, the completion-audited run measured:

- 60,129,542,144 total bytes across 56 edges;
- 24.399 ms node makespan;
- 2.464 TB/s node aggregate;
- 22.63--23.11 ms per-source makespan for seven GiB of egress;
- 325.3--332.1 GB/s per source GPU;
- 46.84--48.66 GB/s per directed edge.

Those per-GPU and per-link values are consistent with seven roughly 45--48 GB/s outgoing XGMI
links. Summing eight simultaneously active GPUs naturally produces a node aggregate near
2.5 TB/s.

The audit did find that the reference completion primitive was weaker than it should be. It
waited for the KFD SDMA ring read pointer to reach the submitted write pointer. AMD's ring-buffer
documentation describes `rptr` as where the engine is reading packets, and ROCr's KFD tests call
this packet *consumption*. Although KFD tests also use that condition for many synchronous SDMA
copies, it is not as explicit as a completion fence.

The benchmark now submits a copy packet and an SDMA fence packet in one reserved ring region. The
fence writes an uncached GPU-memory word only after preceding work on that SDMA queue completes.
The initiating GPU kernel polls this word and cannot return until it changes. The HIP stop event is
recorded after that kernel on the same stream, and the CPU aggregate timer stops only after all 56
streams have synchronized.

Primary implementation references:

- [Linux AMDGPU ring-buffer documentation](https://docs.kernel.org/gpu/amdgpu/ring-buffer.html)
  defines the roles of `rptr` and `wptr`.
- [ROCr KFD SDMA queue test](https://github.com/ROCm/ROCR-Runtime/blob/develop/libhsakmt/tests/kfdtest/src/SDMAQueue.cpp)
  distinguishes packet-consumption waiting and uses `FENCE` plus `TRAP` for event completion.
- [ROCr SDMA packet test implementation](https://github.com/ROCm/ROCR-Runtime/blob/develop/libhsakmt/tests/kfdtest/src/SDMAPacket.cpp)
  constructs explicit fence packets for completion notification.

## Before-and-after completion probes

All runs performed TransferBench's full destination-buffer comparison after the timed iterations.

| Completion method | GPUs | Edge size | Queues | CPU node aggregate |
|---|---:|---:|---:|---:|
| Ring `rptr` (`quiet`) | 8 | 256 MiB | 8 | 2.129 TB/s |
| Ordered atomic completion | 8 | 256 MiB | 8 | 2.073 TB/s |
| Ring `rptr` (`quiet`) | 8 | 1 GiB | 8 | 2.484 TB/s |
| Ordered atomic completion | 8 | 1 GiB | 8 | 2.454 TB/s |
| Explicit SDMA fence | 8 | 1 GiB | 8 | 2.464 TB/s |

The stronger completion methods change throughput by only 1--3%, consistent with ordinary run
variation and their small extra packet/polling overhead. There is no large collapse that would
indicate the old kernel returned while most payload movement remained outstanding.

## Timing and byte-accounting audit

### CPU aggregate

TransferBench starts the CPU clock before launching the eight source executors. Each source
executor launches seven fence-waiting kernels on separate streams. It joins every executor,
synchronizes every stream, and only then stops the clock. The numerator is one payload per
directed edge:

```text
8 sources * 7 destinations * 1 GiB = 56 GiB
56 GiB / 24.399 ms = 2.464e12 bytes/s
```

This is the correct node-aggregate bandwidth for an all-to-all physical-byte metric.

### Per-source executor bandwidth

Each source executor accounts for seven payloads and uses its own CPU-observed makespan. This is
the appropriate number to compare with one GPU's total XGMI egress. In the audited 1 GiB run it
was 325--332 GB/s.

### Per-edge event bandwidth

Each HIP event pair brackets one kernel. The kernel submits one copy plus fence and polls the
fence word. Thus its approximately 22.1--22.9 ms event duration includes remote completion of the
1 GiB copy. Per-edge bandwidth was approximately 47--49 GB/s.

The displayed `Aggregate bandwidth (GPU Timed)` is the sum of all 56 per-edge service rates. It
is useful as a link-service diagnostic but is not a separately timed node makespan.

## Other correctness defects found and fixed

The reference GISDMA executor accepted configurations it did not implement correctly:

- Multiple destinations were accepted, but execution copied only `dstMem[0]`.
- `NUM_SUBITERATIONS` affected TransferBench's byte/time normalization, but GISDMA executed only
  one operation.
- `NUM_SUB_EXEC` values other than one were accepted but ignored.
- Sizes above the 30-bit linear-copy packet limit could truncate in the packet bitfield.
- HSA initialization and agent-enumeration failures were printed but execution continued.
- The study runner set a nonexistent `VALIDATE` variable. TransferBench actually validates once
  at the end by default.

The original completion-audited edge path rejected multiple destinations until their queue,
completion, timing, and validation accounting could be implemented. The later CTA work now
supports one or more GPU destinations by flattening one queue/fence descriptor per physical copy;
shared-source broadcast is covered in [CTA_RESULTS.md](CTA_RESULTS.md). GISDMA still rejects
SubExecutor counts other than one, `NUM_SUBITERATIONS != 1`, non-GPU endpoints, cross-rank
transfers, and messages above 1 GiB. HSA initialization and agent lookup failures propagate as
errors. The runner explicitly uses `ALWAYS_VALIDATE=0` and labels every case as final-validation
mode.

## Remaining limitations

- The completion fence stores a 32-bit sequence in an uncached 64-bit word. Wraparound is not
  relevant to the current short benchmark, but a persistent service should define wrap handling.
- The device-side completion poll has no wall-clock timeout. A lost queue or GPU fault can hang
  the kernel until external process timeout or GPU recovery.
- Transfers above 1 GiB require packet chunking rather than the current explicit rejection.
- Multi-destination GISDMA is local-rank only and is capped at 1,024 physical copies per source;
  multi-node collective support remains out of scope.
- Process-level replication is still needed for stable performance ranking, but it does not alter
  the completion or byte-accounting conclusions above.
