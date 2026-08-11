# Methodology for low-latency ROCm D2D through the CPU

Date: 2026-07-29

## Recommended design

Implement two CPU-mediated variants and select between them at registration time:

1. **Register relay:** when both GPU VRAM allocations have valid CPU mappings,
   load the source aperture into SIMD registers and store those registers directly
   to the destination aperture. This avoids a host-RAM round trip and is the
   lowest-latency candidate.
2. **Shared-slot relay:** when the endpoints are separate processes or the
   destination VRAM cannot be mapped safely into the copying process, copy
   GPU A to a cache-line-aligned, pinned host slot, then copy that slot to GPU B.
   Preallocate and register the slot; never allocate or register on the message
   path.

Use the CPU path only below a measured crossover. For larger transfers, submit
asynchronous HSA copies through pinned host memory, or—if CPU staging is not a
semantic requirement—compare against one direct peer D2D asynchronous copy.

This is a clean-room design derived from published AMD API, memory-model, and
x86 instruction contracts. It does not require implementation details from
another communication library.

## Memory registration and addressability

- Source and destination payloads should normally be coarse-grained device
  allocations (`hipMalloc` or a GPU HSA memory pool). AMD documents `hipMalloc`
  memory as device-resident with host zero-copy access; the host access traverses
  Infinity Fabric or PCIe. A CPU path nevertheless must be capability-gated:
  large-BAR configuration, allocation flags, and virtualization can affect
  actual addressability. See AMD's
  [GPU memory model](https://rocm.docs.amd.com/en/docs-6.1.5/conceptual/gpu-memory.html)
  and [BAR troubleshooting guide](https://rocm.docs.amd.com/en/develop/how-to/Bar-Memory.html).
- At buffer registration, call `hsa_amd_pointer_info`, check that the allocation
  is known, that the requested interval is within `sizeInBytes`, and that
  `hostBaseAddress` is non-null. In runtimes that expose it, also require
  `HSA_AMD_POINTER_INFO_ALLOC_FLAG_HOST_ACCESS`. Derive the CPU alias using the
  byte offset from `agentBaseAddress`; do not assume the host and agent virtual
  addresses are identical. Cache the allocation bounds, aliases, owner agents,
  and access result. The
  [ROCr API](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/develop/api-reference/api.html)
  defines these pointer fields and the host-access flag.
- Query `HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS` for every agent/pool pair needed
  by an asynchronous copy. If access is disallowed by default but possible, call
  `hsa_amd_agents_allow_access` during registration. Reject
  `HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED`; do not discover this after posting
  a message. The
  [AMD HSA extension API](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/doxygen/html/hsa__ext__amd_8h.html)
  specifies this contract.
- For a reusable bounce slot, allocate pinned, mapped host memory with explicit
  coherence flags, or register a cache-line-aligned shared-memory region with
  `hipHostRegister` and obtain its GPU alias with
  `hipHostGetDevicePointer`. Use the host alias in CPU code and the agent/device
  alias in GPU or DMA operations. AMD recommends cache-line-aligned registered
  ranges and documents the aliases in the
  [HIP memory API](https://rocm.docs.amd.com/projects/HIP/en/latest/.doxygen/docBin/html/group___memory.html).
  For two processes, create the shared pages once and register/map them in each
  process. Keep mappings alive until all transfers complete.
- Prefer coarse-grained memory for bulk payloads and fine-grained coherent
  memory for control words and signals. AMD notes that fine-grained memory can
  require restrictive GPU caching, whereas coarse-grained memory provides
  better sequential bandwidth. See
  [HIP coherence control](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/coherence_control.html).

## Small-copy kernels

Use fixed-size specializations for common message sizes and a bounded general
loop. Never read before or after the registered allocation merely to obtain
alignment.

### D2H leg

For a write-combining (WC) CPU mapping of GPU VRAM:

1. Align the source to 16 bytes using an in-bounds scalar head, or arrange
   payload alignment so no head is needed.
2. Issue `_mm_stream_load_si128`, which maps to `MOVNTDQA`, for aligned 16-byte
   source blocks.
3. Unroll four independent loads per 64-byte cache line.
4. Store to a WB host slot with `_mm_storeu_si128`/`MOVDQU`; the slot is consumed
   immediately, so temporal host stores are appropriate.
5. Handle the tail without over-read.

`MOVNTDQA` is specifically useful for WC/MMIO-like source mappings and requires
alignment. AMD defines its alignment and non-temporal behavior in the
[AMD64 architecture manual](https://www.amd.com/content/dam/amd/en/documents/processor-tech-docs/programmer-references/24592.pdf).
Dispatch only after checking SSE4.1
(`CPUID.01H:ECX.SSE4_1[19]`). AVX2/AVX-512 variants are optional, separate
dispatch targets, and must win a benchmark before being enabled.

### H2D leg

Load a WB host slot with ordinary aligned or unaligned vector loads, then store
aligned blocks to the WC destination aperture with `_mm_stream_si128`
(`MOVNTDQ`). End the non-temporal store sequence with `_mm_sfence()` before
publishing completion. Benchmark this against a short, specialized ordinary
copy: the mapping's memory type controls caching, and explicit streaming stores
are not automatically faster for every tiny size.

### Fused register relay

When both VRAM CPU aliases are valid, combine the two legs:

```text
for each aligned 64-byte body block:
    r0..r3 = four MOVNTDQA loads from source VRAM
    four MOVNTDQ stores of r0..r3 to destination VRAM
copy only in-bounds head and tail
SFENCE
```

This passes data through CPU registers without writing host DRAM. AMD's
[AOCL-LibMem tuning guide](https://docs.amd.com/r/en-US/63859-AOCL-performance-tuning-guide/AOCL-LibMem)
describes the same instruction pairings for WC transfers and warns that aligned
non-temporal forms must not be used on unaligned operands. Do not add
`CLFLUSH` by default; use the runtime-provided mapping and its coherence
contract.

## Ordering and completion

The copying CPU must not race a GPU producer, and a GPU consumer must not start
before CPU writes are visible:

1. Obtain a **system-scope release** from the producing GPU before the CPU reads
   its source. `hipStreamSynchronize` and `hipDeviceSynchronize` provide this.
   For event-based handoff, create a timing-disabled event with
   `hipEventReleaseToSystem`; an ordinary cross-stream wait alone is not a
   system fence for coarse-grained memory.
2. Perform the CPU copy. Data dependencies order each loaded vector before its
   corresponding store.
3. Execute `SFENCE` after the WC/NT destination stores and before writing a
   completion flag, ringing a doorbell, reusing a slot, or returning completion.
4. Publish completion with release semantics. The destination GPU must perform
   a system-scope acquire before consuming the payload.

AMD documents synchronization visibility in
[HIP coherence control](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/coherence_control.html).
The HSA asynchronous-copy contract independently requires sender system release
and receiver system acquire because DMA engines may be outside the same
coherency domain; see the
[ROCr API](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/develop/api-reference/api.html).

## Asynchronous-copy fallback

Create a pool of pinned host slots and HSA completion signals during endpoint
setup. For a staged transfer:

```text
set d2h_done = 1
set h2d_done = 1
async_copy(host_slot, cpu_agent, src, src_gpu_agent,
           dependencies = producer_ready, completion = d2h_done)
async_copy(dst, dst_gpu_agent, host_slot, cpu_agent,
           dependencies = d2h_done, completion = h2d_done)
wait_scacquire(h2d_done < 1, ACTIVE)
check h2d_done >= 0
```

Use `hsa_amd_memory_async_copy` with explicit source and destination agents:
the API warns that zero-agent discovery may have variable or high latency.
Completion decrements the signal and a negative value reports an asynchronous
error. `HSA_WAIT_STATE_ACTIVE` is the low-latency wait hint because it can avoid
rescheduling overhead. Reuse signals only after completion; do not put a future
operation's completion signal in its own dependency chain.

If selecting an SDMA engine explicitly, first call
`hsa_amd_memory_copy_engine_status`, then
`hsa_amd_memory_async_copy_on_engine`. Do not mix explicit-engine and automatic
engine assignment concurrently without arbitration; AMD warns of resource
conflicts. Also record `HSA_ENABLE_SDMA` and `HSA_ENABLE_PEER_SDMA`, which
control whether the runtime uses DMA engines. These contracts are in the
[ROCr API](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/develop/api-reference/api.html)
and [ROCr environment-variable reference](https://rocm.docs.amd.com/en/latest/reference/environment-variables/index.html).

## Placement, thresholds, and validation

Pin the copy/progress thread to a core on the GPU-affine NUMA node, and place
host slots on that node. For a GPU pair with different CPU affinities, benchmark
both placements. Discover link access, type, hops, weight, bandwidth, and NUMA
affinity with `amd-smi topology` or the AMD SMI API; lower weight denotes a
closer path. See the official
[AMD SMI topology documentation](https://rocm.docs.amd.com/projects/amdsmi/en/latest/how-to/amdsmi-cli-tool.html).

Do not make 256 bytes a universal constant. It is a useful initial candidate
for this MI355X system, but tune separate thresholds for:

- D2H, H2D, staged D2D, and fused register-relay D2D;
- each CPU NUMA placement and GPU-pair direction;
- aligned and representative unaligned buffers;
- idle and contended copy engines.

Sweep every byte or small increments through the crossover and compare
end-to-end completion latency—not just copy submission time—for CPU scalar,
ordinary `memcpy`, `MOVNTDQA`/`MOVNTDQ`, staged HSA async copy, and direct peer
copy. Use warmed registrations and reusable signals, report median and tail
latency over multiple process launches, and validate random sizes, offsets,
overlap rejection, concurrent producers, cross-process lifetime, and GPU-side
checksums. Disable the fast path on an unknown pointer, missing host alias,
out-of-range interval, inaccessible pool, unsupported ISA, mapping/coherence
mismatch, or failed startup self-test.
