# Can a D2H path be a useful *additional* egress path for D2D / collectives?

Targeted follow-up to `cpu_mediated_collectives_findings.md`. The investigation has
**two parts** with **opposite verdicts**:

- **Part 1 — CPU-core reads only (discard).** Can raw CPU loads of VRAM over the large
  BAR be fast enough to augment xGMI? No — per-core latency-bound, ≤16 GB/s/socket, and
  strictly dominated by a single xGMI link. Details below.
- **Part 2 — relax to DMA copy engines (VIABLE).** Once the CPU-read restriction is
  dropped and the GPU's own **copy engines (SDMA)** move the bytes over PCIe, D2H becomes a
  **genuinely additive** egress path: **~53 GB/s on top of a fully-saturated ~380 GB/s xGMI
  fan-out with zero xGMI degradation** and zero CPU/compute cost. Closing the loop, the full
  **CPU-mediated relay** (concurrent `D2H`+`H2D` under xGMI load) also stacks additively to
  **~482 GB/s total** — but PCIe is **not free full-duplex**: the two directions contend
  (~65–91 GB/s bidirectional), and you must **over-provision send/D2H streams** or the send
  leg starves to ~7 GB/s. See "[Part 2](#part-2--relax-the-constraint-dma-copy-engine-d2h-is-a-real-additional-egress-path)".

## Part 1 — CPU-core reads only

**Question:** the CPU-mediated collective is bottlenecked on the D2H leg (CPU reading
VRAM over the large BAR). Earlier work inferred a "~16 outstanding reads / ~0.9 GB/s"
single-core ceiling. Here we (1) **directly measure the number of outstanding read
requests** (it looked suspiciously low — it is), and (2) test every lever that could
raise D2H bandwidth using *pure CPU loads only* — no GPU cores pushing, no `hipMemcpy`,
no copy engine — to decide whether a CPU-read D2H path can **augment** the
GPU/xGMI D2D path for point-to-point or collective communication.

- **Goal:** discover or *discard* a complementary D2H path that boosts performance
  over a D2D-only (xGMI) design.
- **System:** 8× MI355X `gfx950`, dual-socket EPYC 9575F (Zen5, AVX-512), 2 NUMA nodes
  (GPUs 0–3→node0 cores 0–63, GPUs 4–7→node1 cores 64–127). **Date:** 2026-07-29.
- **Code:** `scripts/probe_d2h_bw.cpp` (experiments MLP, A–F). Verified bitwise-vs-pattern.
- **Interconnect (measured, `lspci -vvv`):** each GPU exposes a **512 GB resizable
  prefetchable BAR** (full VRAM host-mapped), attached over **PCIe Gen5 x16
  (32 GT/s, ~64 GB/s theoretical)**, `MaxReadReq` already 512 B. These are
  **PCIe-attached discrete** GPUs — there is **no cache-coherent CPU↔GPU link**, which
  is decisive for experiment B.

## TL;DR — discard it as a bandwidth path; keep it only as the ≤512 B latency trick

1. **Outstanding CPU reads to VRAM = 1 for anything scattered or dependent.** A
   pointer-chase concurrency sweep shows *zero* memory-level parallelism: 1 vs 32
   independent random chains run at the **same ~1.2 µs/access**. The only overlap
   that exists is **write-combining streaming on long contiguous runs** (≥2 KB / ≥32
   cache lines), which yields ~15× overlap. Random-access D2H is therefore **~13 MB/s**
   — a gather over the BAR is hopeless.
2. **No allocation flag escapes write-combining.** `Default`, `Finegrained`, and
   `Uncached` all map identically for CPU reads: streaming ~0.85 GB/s, **plain cached
   loads ~0.01 GB/s** (catastrophic). `hipMallocManaged` looks fast (~124 GB/s) only
   because first touch **migrates the page to host DRAM** — it stops being a VRAM read.
   There is no WB-cacheable view of resident VRAM on this PCIe-attached box.
3. **Single-core BW was undersold by using 128-bit loads.** 512-bit `VMOVNTDQA`
   roughly **2.5–2.9×** the 128-bit path — up to **~2.4 GB/s** single-core at 16 KB.
   Full-line (64 B) 512-bit reads also largely fix the 256 B–1 KB "hump."
4. **Aggregate BW scales with cores but plateaus well below one xGMI link.** Persistent
   readers reach **~15–16 GB/s** hammering a single GPU with 16 cores, or ~12.6 GB/s
   spreading 8 cores across all 8 GPUs. **A single GPU-driven xGMI D2D stream already
   does ~25.7 GB/s** (`bench_results/p2p_stream_hbm`). The CPU path needs the *entire
   socket* to reach ~60% of one GPU link.
5. **Verdict:** CPU-read D2H **cannot boost a D2D/collective design on bandwidth** —
   it is 10–20× slower per core and, even fully parallelized, loses to one xGMI link
   while burning all the cores you'd want for compute. The one place it stays useful is
   the **already-documented ≤512 B latency regime** (host MPI shared-mem collective
   bracketed by CPU BAR read/write), where the transfer is tiny and latency, not
   bandwidth, dominates.

## Designs evaluated (what each experiment actually does)

All read a GPU's VRAM **directly through the 512 GB BAR alias** — `hipMalloc` returns a
pointer the CPU can dereference — so "D2H" here is literally a CPU load instruction
against the mapped device pointer. Reads use `MOVNTDQA` (`_mm_stream_load_si128` and
wider) except where noted; the destination is a pinned host buffer.

- **MLP (the crux) — pointer-chase rings.** Build *K* disjoint linked lists through
  VRAM: each 64 B line stores the byte-offset of the next line to visit. Following one
  ring is a **dependency chain** (each read's address comes from the previous read's
  returned data), so it can have at most one read in flight. Interleaving *K* rings from
  **one core** issues *K* address-independent reads per step — if the CPU/BAR can hold
  several reads in flight, ns/load must fall as *K* grows. Two ring layouts isolate the
  effect: **random** (coprime "golden" stride, defeats any sequential combining) and
  **sequential** (+1 line). A separate **independent stream** (no dependency, contiguous
  run of *N* lines) then shows exactly where write-combining overlap turns on.
- **A — persistent steady-state readers.** *N* threads pinned to distinct NUMA-local
  cores spin on a start flag, then continuously stream their **own disjoint** VRAM region
  for a fixed 0.4 s window, each counting bytes; aggregate BW = Σbytes / wall-time.
  Threads never sleep during the window, so there is **no wake-up cost** contaminating
  the number (the flaw in the earlier per-op multithread test).
- **B — memory type.** Allocate the same buffer four ways (`Default`, `Finegrained`,
  `Uncached`, `Managed`), then read each with both **streaming** and **plain cached**
  loads, timing + bitwise-verifying. A `SIGSEGV`/`SIGBUS`-guarded single dereference
  first checks whether the pointer is even CPU-readable (so a non-mapped alloc reports
  instead of crashing).
- **C — load width.** The same contiguous read at each size with 128- / 256- / 512-bit
  streaming loads.
- **E — 8-BAR fan-in.** A region on each of the 8 GPUs, read two ways: 8 cores each
  pinned to one GPU's BAR (core placed on that GPU's NUMA node) vs. one core
  round-robining all 8 — to tell a *per-core* limit from a *per-link* limit.
- **F — read granularity.** Same contiguous read via many 16 B unaligned loads vs. one
  512-bit load per aligned 64 B line.

## Non-obvious things this unlocked

- **Instruction-level independence does not create read parallelism on a WC BAR.** The
  textbook mental model (independent loads overlap via line-fill buffers) is *false*
  here: *K* independent random reads run exactly as slow as one (~1.2 µs each). The only
  overlap available is the write-combining **streaming** path, and it engages **only on
  contiguous runs ≥ 32 lines (2 KB)**. So "number of outstanding requests" splits into
  two different quantities — true MLP (**= 1**) vs. WC streaming depth (**~15×, ≥2 KB
  only**) — and prior work had conflated them.
- **A data dependency is more damaging than small size.** A *perfectly sequential*
  dependent chain never overlaps (~1020 ns/line at every length), while an independent
  sequential stream drops to ~68 ns/line past 2 KB. Ordering/independence, not address
  locality, is what unlocks bandwidth — which is exactly why a scatter/gather over the
  BAR is a dead end.
- **The 256 B–1 KB "hump" is a no-man's-land between two regimes**, not a fluke: a run
  of 4–16 lines is too long to be one latency yet too short to trip WC streaming, so it
  is *slower than both* 64 B and 2 KB.
- **`hipMallocManaged` reads look 120+ GB/s — and that's a trap.** First touch migrates
  the page to host DRAM, so you are no longer reading VRAM at all. Easy false positive
  for "cacheable VRAM."
- **Allocation flags change device-side caching, not the CPU BAR mapping.** `Finegrained`
  and `Uncached` read identically to `Default` from the CPU; there is no WB-cacheable
  view of resident VRAM on a PCIe-attached GPU (cached loads collapse to ~0.01 GB/s).
- **Wider streaming loads help because they occupy fewer instruction slots per WC line**,
  not because of raw width — 512-bit is ~2.5–2.9× the 128-bit path, meaning the earlier
  128-bit probes materially undersold single-core D2H.
- **The ceiling is per-core, not per-link.** One core saturates ~1.6 GB/s against any
  single GPU; you only approach the ~16 GB/s socket ceiling by spending many cores.

## The measurement that mattered: outstanding read requests = 1

`scripts/probe_d2h_bw.cpp` MLP experiment builds *K* disjoint pointer-chase rings in
VRAM and runs them round-robin from one core. Independent chains should overlap if the
core can keep multiple VRAM reads in flight.

**(i) Random-access, K dependent chains (single core, GPU0, ns per 16 B load):**

| chains K | 1 | 2 | 4 | 8 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|
| ns/load | 1223 | 1202 | 1201 | 1209 | 1207 | 1287 | 1213 |
| rel-BW | 1.00 | 1.02 | 1.02 | 1.01 | 1.01 | 0.95 | 1.01 |

Flat. **Adding parallel independent reads buys nothing → exactly one outstanding
request.** For scattered/gather access the CPU pays full ~1.2 µs uncached MMIO read
latency every time (~13 MB/s of useful data).

**(ii) Sequential access — dependent chain vs independent stream (ns per 64 B line):**

| lines (run) | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| dependent chain | 1026 | 1025 | 1024 | 1020 | 1017 | 1032 | 1019 | 1015 | 1077 |
| independent stream | 1030 | 1073 | 2601 | 2233 | 1817 | **68** | **68** | **69** | **73** |
| overlap× | 1.0 | 1.0 | 0.4 | 0.5 | 0.6 | **15.1** | **14.9** | **14.7** | **14.8** |

Two things:
- A **dependent** chain never overlaps — flat ~1020 ns/line even when sequential. The
  data dependency serializes it to the single-request latency.
- An **independent** stream overlaps **only past 32 contiguous lines (2 KB)**, where the
  write-combining fill path engages and gives ~15× (→ ~68 ns/line ≈ 0.9 GB/s). The
  256 B–1 KB window (4–16 lines) is the pathological "hump" — too long for one latency,
  too short to trigger streaming. This is the *same* WC-streaming depth earlier work
  mislabeled as general "MLP"; it is **not** available to scattered or short transfers.

**So the earlier "~16 outstanding" was really the WC streaming-buffer depth on long
runs. True MLP for the reads a collective/gather actually issues is 1.**

## Experiment results

### A — persistent steady-state multi-core reader (one GPU, NUMA-local cores)

Threads never park (no wakeup cost); each streams a disjoint region for 0.4 s.

| cores | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| aggregate GB/s | 1.58 | 3.31 | 6.67 | 8.53 | **15.32** | 16.57 |
| per-core GB/s | 1.58 | 1.66 | 1.67 | 1.07 | 0.96 | 0.52 |

Near-linear to 4 cores, then a socket-level knee; **~16 GB/s is the practical
single-GPU CPU-read ceiling**, bought with the whole socket.

### B — allocation flag / memory type (read 256 KB, GB/s)

| alloc | streaming | cached | note |
|---|---|---|---|
| Default (`hipMalloc`) | 0.83 | 0.01 | WC; cached loads catastrophic |
| Finegrained (0x1) | 0.83 | 0.01 | identical CPU mapping |
| Uncached (0x3) | 0.86 | 0.01 | identical CPU mapping |
| Managed | 124.8 | 124.4 | **page migrated to host DRAM — not a VRAM read** |

**Discards the "make it cacheable" hope.** On a PCIe-attached GPU the BAR is
write-combining and streaming loads are mandatory; there is no coherent WB view.

### C — streaming load width (GB/s)

| bytes | 128-bit | 256-bit | 512-bit |
|---|---|---|---|
| 256 | 0.03 | 0.05 | 0.10 |
| 1024 | 0.05 | 0.04 | 0.21 |
| 4096 | 0.93 | 1.82 | 1.23 |
| 16384 | 0.85 | 1.74 | **2.44** |
| 65536 | 0.88 | 1.74 | 2.30 |
| 262144 | 0.85 | 1.64 | 2.12 |

Wider streaming loads win by **~2.5–2.9×** once past the hump. Use
`_mm256_stream_load_si256` / `_mm512_stream_load_si512`, not 128-bit, for bulk D2H.

### E — 8-BAR fan-in (aggregate reading all GPUs at once)

| config | aggregate | per link |
|---|---|---|
| 8 cores × 8 GPUs (NUMA-matched, 1 core/GPU) | 12.64 GB/s | 1.58 GB/s |
| 1 core round-robin over 8 GPUs | 1.53 GB/s | — |

Spreading across GPUs beats piling cores on one GPU per-core, but each transfer is
still single-core-limited (~1.6 GB/s). The limit is **per-core**, not per-link, until
you throw many cores at it.

### F — 16 B-granular vs 64 B full-line (512-bit) streaming reads

| bytes | 16B-granular GB/s | 64B-line GB/s | ns (16B / line) |
|---|---|---|---|
| 64 | 0.06 | 0.21 | 1071 / 308 |
| 256 | 0.02 | 0.09 | 10327 / 2749 |
| 512 | 0.03 | **0.62** | 15558 / 821 |
| 1024 | 0.04 | 0.25 | 25507 / 4135 |
| 4096 | 0.93 | **1.28** | 4381 / 3210 |

Reading a whole 64 B line per 512-bit load largely defuses the 256 B–1 KB hump
(512 B: 15.6 µs → 0.8 µs). Cheap mitigation if you ever must do short back-to-back reads.

## D2D reference (why the verdict is "discard for bandwidth")

Single GPU-driven xGMI p2p stream (`bench_results/p2p_stream_hbm/stream_direct.csv`):
64B **1.07 GB/s**, 512B 6.5, 1KB 9.7, 4KB **23.9**, ≥8KB **~25.7 GB/s**.

| path | 4 KB | bulk | cores used | latency floor |
|---|---|---|---|---|
| GPU xGMI D2D (1 stream) | ~24 GB/s | ~25.7 GB/s | 0 CPU | low |
| CPU D2H, 1 core, 512-bit | ~1.3–1.8 GB/s | ~2.4 GB/s | 1 | ~1 µs |
| CPU D2H, 16 cores | — | ~15–16 GB/s | 16 | ~1 µs |
| CPU D2H, random/gather | 0.013 GB/s | 0.013 GB/s | 1 | ~1.2 µs |

Even the whole-socket CPU aggregate (~16 GB/s) is below **one** GPU xGMI stream, and it
consumes the cores you'd otherwise use for compute. There is no additive-bandwidth win.

## Part 1 recommendation

- **Discard CPU-read D2H as a bandwidth booster** for D2D point-to-point or collectives.
  It is per-core latency-bound (1 outstanding request, ~1 µs), tops out ~2.4 GB/s/core
  and ~16 GB/s/socket, cannot be made cacheable on this PCIe-attached hardware, and is
  strictly dominated by a single xGMI link.
- **Never use it for scattered/gather patterns** (~13 MB/s).
- **Keep it only where it already won:** the ≤512 B–1 KB CPU-mediated collective
  (`cpu_mediated_collectives_findings.md`), where the message is tiny and the CPU BAR
  read/write brackets an OMPI/UCX host shared-memory collective at ~2 µs — competitive
  with the GPU kernel and GPU-SE-free. Even there, bandwidth is irrelevant; latency wins.
- **If you do bulk CPU D2H anyway** (e.g. the result must land on the host): use
  **512-bit streaming loads**, keep runs **contiguous and ≥2 KB**, read **full 64 B
  lines**, and **fan out across GPUs and cores** — but budget the whole socket.

# Part 2 — Relax the constraint: DMA copy-engine D2H *is* a real additional egress path

Part 1 forbade `hipMemcpy` and copy engines on purpose. Dropping that restriction changes
the answer completely. The question is now the *right* one for a collective:

> While a source GPU is **already saturating all 7 of its xGMI links** fanning out to its
> peers, can it **simultaneously** push VRAM→host over **PCIe** to gain *extra* aggregate
> egress — without stealing from xGMI?

xGMI (GPU↔GPU fabric) and PCIe (GPU↔host) are **physically separate egress links**. The
only resource they share at the source is HBM read bandwidth (multi-TB/s — effectively
infinite here) and the on-die IO fabric. So D2H over PCIe *should* be additive. Part 2
measures whether it actually is.

## Design (`scripts/probe_d2h_concurrent.cpp`)

Everything runs from the source GPU; the CPU only orchestrates. Baselines, then the
concurrent combinations:

- **xGMI-only** — the source fans out `chunk`-sized copies to all 7 peers, saturating xGMI
  egress. Two saturation engines are offered so we can separate *link* contention from
  *engine* contention: `copy` = `hipMemcpyPeerAsync` (**SDMA copy engines**), `kernel` =
  a compute-push `float4` copy kernel (**CUs**, leaves SDMA free).
- **D2H-only** — VRAM→pinned-host over PCIe **upstream** on *N* streams (SDMA), swept.
- **H2D-only** — pinned-host→VRAM over PCIe **downstream** on *N* streams (SDMA), swept.
- **D2H+H2D (full-duplex, no xGMI)** — both PCIe directions at once, to see whether the
  link behaves as free full-duplex.
- **xGMI + D2H / + H2D / + D2H + H2D** — the concurrent tests. The last one is the full
  **CPU-mediated D2D relay** (src `D2H`→host→`H2D` dst) modeled on a single GPU that, like
  every rank in a symmetric collective, *both sends and receives on its own PCIe link*. We
  check whether `total ≈ Σ baselines` (**additive**) or something collapses (**contention**).

**The measurement detail that mattered (and first fooled us):** each path must run in its
**own host thread on its own stream with no cross-stream barrier**. An earlier version
synced *all* streams once per iteration; that made the fast xGMI path sit idle waiting on
the slow D2H barrier and manufactured a fake "xGMI collapsed to 25%" result. With
independent per-stream threads the artifact vanishes and the true, additive behavior
appears. Distinct per-stream source regions are used so streams don't all hit the same
L2-resident lines.

## Results — one PCIe direction (src = GPU0, 7 peers, chunk 8 MB; same on GPU4/node1)

| scenario | xGMI egress | D2H (PCIe) | total | xGMI kept | additivity |
|---|---|---|---|---|---|
| xGMI-only, SDMA peer-copy | **378** | — | 378 | — | — |
| xGMI-only, compute push (weak kernel) | 94 | — | 94 | — | — |
| D2H-only, DMA over PCIe (1–8 streams) | — | **53** | 53 | — | — |
| **SDMA peer-copy + D2H concurrent** | **388** | **53** | **441** | **1.02** | **1.02** |
| compute push + D2H concurrent | 94 | 53 | 147 | 1.00 | 1.00 |

- **D2H over PCIe adds a rock-steady ~53 GB/s on top of a fully-saturated ~380 GB/s xGMI
  fan-out, with xGMI completely preserved** (kept ≈ 1.0). ~14% extra egress off the source
  GPU for free — no CPU cores, no GPU compute, only otherwise-idle copy engines.

## Results — closing the loop: H2D and the full D2H+H2D relay

H2D-only hits ~57 GB/s (PCIe downstream, ≈ line rate). The interesting part is what happens
when both directions run together (values ~stable over repeats):

| scenario | xGMI | D2H | H2D | total | xGMI kept | additivity |
|---|---|---|---|---|---|---|
| H2D-only | — | — | **57** | 57 | — | — |
| D2H+H2D, **equal** streams (4:4), no xGMI | — | **7** | 57 | 64 | — | — |
| D2H+H2D, **D2H-favoured** streams (8:2), no xGMI | — | **38** | 53 | **91** | — | — |
| xGMI + H2D | 350 | — | 57 | 407 | 0.93 | 0.94 |
| xGMI + D2H + H2D, equal (4:4) | 344 | 7–18 | 57 | ~415 | 0.93 | 0.86 |
| **xGMI + D2H + H2D, D2H-favoured (8:2)** | **391** | **38** | **53** | **482** | **1.04** | **0.99** |

- **PCIe is *not* free full-duplex here.** D2H+H2D together do **not** reach 53+57≈110; with
  equal streams they hit only ~64 GB/s and **D2H is starved to ~7 GB/s** while H2D holds ~57.
  The two directions share an arbitration point (SDMA queue / link scheduling), and the
  write direction (H2D) wins by default.
- **The starvation is a schedulable artifact, not a hard wall.** Over-provisioning D2H
  streams (8 vs 2) rebalances to **38 + 53 = 91 GB/s** bidirectional — a 40 % higher PCIe
  aggregate than the naïve 4:4 split.
- **That balanced bidirectional PCIe aggregate is fully additive on top of saturated xGMI:**
  **482 GB/s total = ~391 xGMI (preserved) + 38 D2H + 53 H2D**, additivity 0.99. So the
  complete CPU-mediated relay — every GPU concurrently sending *and* receiving over its own
  PCIe link — costs xGMI essentially nothing.
- **A single PCIe direction is the clean additive case.** `xGMI+D2H` is perfectly additive;
  `xGMI+H2D` costs xGMI ~7% only when H2D uses many (≥4) streams (fewer streams → no tax).

## Non-obvious things Part 2 unlocked

- **PCIe D2H and xGMI D2D truly do not contend**, even though a naïve view says "it's all
  reads out of the same HBM." HBM read BW is so far from the bottleneck that the two egress
  links run fully in parallel. The bottleneck is always the *link*, never the source memory.
- **SDMA-peer (xGMI) and SDMA-D2H (PCIe) share the SDMA engine pool and *still* don't
  interfere.** One might expect copy-engine queue contention; there isn't any measurable
  amount. So you do **not** need to reserve CUs for the xGMI push to keep D2H free — plain
  `hipMemcpyPeerAsync` + `hipMemcpyAsync(...DeviceToHost)` on separate streams is enough.
- **D2H saturates PCIe with a *single* SDMA stream (~53 GB/s ≈ Gen5 x16 line rate).** Extra
  D2H streams add nothing — it is link-bound, not engine-bound. Contrast Part 1, where a
  single CPU core got ~1.6 GB/s and you needed the whole socket to reach ~16 GB/s.
- **This is the mirror image of Part 1.** The exact same "D2H" label is a dead end for CPU
  loads (latency-bound, 1 outstanding request) and a ~53 GB/s win for the DMA engines
  (link-bound, fully overlapped). The mechanism, not the direction, decides viability.
- **PCIe full-duplex is *not* free, and the split is tunable.** D2H+H2D contend at an SDMA/
  link arbitration point (bidirectional total ~65–91 GB/s, not ~110), and by default the
  write direction (H2D) starves the read (D2H) to ~7 GB/s. Giving D2H more streams than H2D
  (8:2) restores a usable 38:53 split. So a relay must **provision send streams generously**,
  or its send (D2H) leg silently collapses.
- **xGMI vs one PCIe direction is cleaner than xGMI vs both.** A single direction is
  ~perfectly additive; only the write direction under many streams nicks xGMI ~7%. The real
  contention in the full relay is PCIe-internal (D2H↔H2D), not xGMI↔PCIe.

## Verdict — the DMA relay is a real additive lane, but PCIe-duplex-bound and tuning-sensitive

- **Viable, both one-way and as a full relay.** A single-direction D2H adds ~53 GB/s (~14%)
  of extra egress on top of saturated xGMI at zero xGMI cost. The **full CPU-mediated D2D
  relay** — every GPU concurrently `D2H`-sending and `H2D`-receiving on its own PCIe link —
  also stacks additively: **~482 GB/s total = ~391 xGMI (preserved) + 38 D2H + 53 H2D**.
- **The binding limit is PCIe duplex, not xGMI.** The two PCIe directions contend; you get a
  bidirectional aggregate of ~65–91 GB/s (not ~110), so the relay's **send leg (D2H) is the
  bottleneck at ~38 GB/s per GPU** (≈10% of that GPU's xGMI egress).
- **How to use it (do this, or it silently fails):**
  - Push xGMI with `hipMemcpyPeerAsync`, the host legs with `hipMemcpyAsync` on **separate
    streams** — no CUs or CPU cores needed.
  - **Over-provision D2H (send) streams relative to H2D** (e.g. 8:2). With equal streams the
    write direction starves D2H to ~7 GB/s and the relay effectively stops.
  - Keep H2D to a **few streams** (fewer streams avoid the ~7% xGMI tax that many H2D streams
    impose).
- **Caveat.** The win is PCIe-bounded and a two-hop host-staged route adds latency, so it
  helps **bandwidth/egress-bound bulk** collectives, not latency-bound small messages.
  Contrast Part 1's CPU-read path, which helps *only* small messages and never bandwidth.

## Reproduce

```
# Part 1 — CPU-core reads (discard as bandwidth path):
hipcc -O3 -std=c++17 -msse4.1 -mavx -mavx2 -mavx512f --offload-arch=gfx950 \
  scripts/probe_d2h_bw.cpp -o scripts/probe_d2h_bw -lnuma -lpthread
scripts/probe_d2h_bw --gpu 0              # all experiments (MLP,A,B,C,E,F)
scripts/probe_d2h_bw --gpu 4 --only mlp,A # node1, subset

# Part 2 — DMA copy-engine D2H concurrent with saturated xGMI (viable, additive):
hipcc -O3 -std=c++17 --offload-arch=gfx950 \
  scripts/probe_d2h_concurrent.cpp -o scripts/probe_d2h_concurrent -lpthread
scripts/probe_d2h_concurrent --gpu 0 --peers 7 --d2h 4 --dur 1.0 --chunk 8
scripts/probe_d2h_concurrent --gpu 4        # node1 source

# PCIe/BAR facts:
sudo lspci -d 1002: -vvv | grep -iE "MaxReadReq|LnkSta|Region 0"
# D2D reference:
cat bench_results/p2p_stream_hbm/stream_direct.csv
```
