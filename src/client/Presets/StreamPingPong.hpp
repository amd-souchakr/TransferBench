/*
Copyright (c) Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// StreamPingPong preset
// =====================
// Measures the *single-message LL64 (LL128-class) ping-pong round-trip latency*
// T_RTT(n) between two GPUs, using two persistent kernels launched concurrently.
// Unlike `streamwindow` (which pipelines many logical messages through a finite ring
// to expose the injection-RATE roof) this preset keeps exactly ONE logical message in
// flight at a time and turns it around, so it isolates the coupled protocol LATENCY:
//
//   round m:
//     (1) A stamps t0 (A's own wall_clock64)
//     (2) A packs one LL64 message of size n (payload + inline seq flag) into a staging
//         buffer in B's memory and remote-publishes it; its internal LL64 lines stream
//         normally (all CUs / threads inject concurrently) -- the chunks stay pipelined.
//     (3) B polls the LL64 flags, consumes+unpacks the whole message into its receive
//         buffer.  ONLY after the entire message is received (grid barrier on B) does
//     (4) B reply with its own LL64 message of the same size n back into A's memory.
//     (5) A polls+unpacks the return message; once every A block has it (grid barrier)
//         A stamps t1.  T_RTT = t1 - t0.  No next message starts until this completes.
//
//   Data flow (both staging FIFOs uncached, poller always reads LOCAL memory):
//
//     GPU A (initiator, persistent)                 GPU B (responder, persistent)
//     ┌──────────┐   A->B: remote LL64 writes       ┌──────────────────────────┐
//     │  srcA    │──────────────────────────────────►  fifoAB (GPU B) ─► recvB  │
//     │  recvA   │◄─────────────────────────────────  fifoBA (GPU A) ◄─ srcB    │
//     └──────────┘   B->A: remote LL64 writes       └──────────────────────────┘
//
// Timing is SINGLE-GPU by construction: t0 and t1 are both taken from A's wall_clock64
// (A observes the return message itself by polling fifoBA in its own memory), so no clock
// is ever compared across GPUs.  The best (min) RTT over the timed rounds is reported.
//
// By directional symmetry the one-way time is  T(n) = T_RTT(n) / 2, and fitting the
// large-message tail to  T(n) = alpha + beta * n  gives the effective one-way protocol
// fill/drain latency alpha and the asymptotic per-byte time beta = 1 / B_LL128.
//
// Notes
//   - Both kernels are persistent (one launch runs all warmup+timed rounds), so kernel
//     launch latency is entirely outside the timed region.
//   - "One message in flight" is enforced at the logical-message boundary by the grid
//     barriers + monotonically increasing per-round sequence flags; the LL64 lines WITHIN
//     a message remain fully pipelined across all CUs, preserving the protocol BW roof.
//   - Grid barriers are hand-rolled (generation counter) and require all NUM_SUB_EXECS
//     blocks of each kernel to be co-resident.  Every spin has a timeout that raises an
//     error flag so an over-subscribed / hung config FAILS fast instead of deadlocking.

#pragma once

#include "EnvVars.hpp"
#include "Utilities.hpp"
#include "StreamProto.hpp"   // reuse SpHash64 + CUDA translation pattern

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace TransferBench;

// CUDA translation
#if defined(__NVCC__)
#define hipSetDevice         cudaSetDevice
#define hipStream_t          cudaStream_t
#define hipStreamCreate      cudaStreamCreate
#define hipStreamDestroy     cudaStreamDestroy
#define hipStreamSynchronize cudaStreamSynchronize
#endif

// Spin-loop stall budget: if a wait exceeds this many iterations, flag a timeout and
// bail so a hung config fails validation instead of hanging the whole sweep.
#define PP_SPIN_TIMEOUT 20000000000ull

// Error-flag bits
#define PP_ERR_RECV_TIMEOUT 1u
#define PP_ERR_BARRIER      16u

//======================================================================================
// Volatile polling load: forces a re-read every spin iteration (an ordinary nontemporal
// load would be hoisted out of the loop under -O3 and the concurrent peer would spin on
// the stale initial value).  The FIFO is uncached, so a volatile load bypasses cache and
// reads the freshest fabric value -- exactly RCCL's volatile readLL pointer.
//======================================================================================
__device__ __forceinline__ uint64_t PpPoll64(uint64_t const* p)
{
  return *(volatile uint64_t const*)p;
}

//======================================================================================
// Hand-rolled reusable grid-wide barrier (generation counter).
//
// Every arriving block first __threadfence()s so its prior global writes are visible
// device-wide before it announces arrival; the last arriver resets the count and bumps
// the generation to release the others.  All NUM_SUB_EXECS blocks must be co-resident.
//======================================================================================
__device__ __forceinline__ void PpGridBarrier(uint32_t* count, uint32_t* gen,
                                              uint32_t expected, uint32_t* errFlag)
{
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();                                   // publish this block's writes
    uint32_t const myGen = *(volatile uint32_t*)gen;
    uint32_t const old   = atomicAdd(count, 1u);
    if (old == expected - 1u) {                        // last arriver
      atomicExch(count, 0u);                           // safe: all blocks have arrived
      __threadfence();
      atomicAdd(gen, 1u);                              // release the waiters
    } else {
      unsigned long long spins = 0;
      while (*(volatile uint32_t*)gen == myGen) {
        if (++spins > PP_SPIN_TIMEOUT) { atomicOr(errFlag, PP_ERR_BARRIER); break; }
      }
    }
  }
  __syncthreads();
}

//======================================================================================
// LL64 wire-format primitives (identical layout to streamproto / streamwindow):
//   64B line = 7 payload u64 + 1 inline seq-flag u64 (word 7), published as FOUR
//   coalesced 16B (dwordx4) stores from four consecutive lanes so the memory system
//   write-combines them into one atomic 64B fabric transaction -- data and flag land
//   together, so the reader seeing the flag is guaranteed the whole line (no fence).
//======================================================================================
// A single 16B unit's pack (payload words or last-word+flag) into `v`.
__device__ __forceinline__ void PpLL64PackUnit(uint64_t const* __restrict src,
                                               size_t u, uint64_t seq, ulong2& v)
{
  int    const sub  = (int)(u & 3);
  size_t const line = u >> 2;
  uint64_t const* const s = src + line * 7;
  if (sub < 3) { v.x = s[sub * 2]; v.y = s[sub * 2 + 1]; } // two payload words
  else         { v.x = s[6];       v.y = seq; }           // last payload word + inline flag
}

// ILP-parameterized producer: each thread computes UNROLL independent 16B units and
// issues their remote stores back-to-back, so UNROLL stores are in flight per thread
// (memory-level parallelism) instead of one.  This raises bytes-in-flight at a FIXED
// thread count -- the instruction-level companion to raising CU/blockSize (TLP).  With
// UNROLL==1 this is byte-identical to the original single-store grid-stride loop.
template <int UNROLL>
__device__ __forceinline__ void PpLL64Produce(uint64_t* __restrict fifo,
                                              uint64_t const* __restrict src,
                                              size_t numLines, uint64_t seq,
                                              size_t gtid, size_t nThreads)
{
  size_t const totalUnits = numLines * 4;              // four 16B units per 64B line
  size_t u = gtid;
  // Main unrolled body: UNROLL units per thread per step (all independent -> overlap).
  size_t const step = (size_t)UNROLL * nThreads;
  for (; u + (UNROLL - 1) * nThreads < totalUnits; u += step) {
    ulong2 v[UNROLL];
    #pragma unroll
    for (int k = 0; k < UNROLL; k++) PpLL64PackUnit(src, u + (size_t)k * nThreads, seq, v[k]);
    #pragma unroll
    for (int k = 0; k < UNROLL; k++)
      *reinterpret_cast<ulong2*>(&fifo[(u + (size_t)k * nThreads) * 2]) = v[k];
  }
  // Remainder (fewer than UNROLL units left for this thread).
  for (; u < totalUnits; u += nThreads) {
    ulong2 v;
    PpLL64PackUnit(src, u, seq, v);
    *reinterpret_cast<ulong2*>(&fifo[u * 2]) = v;
  }
}

// ILP-parameterized consumer: each thread keeps UNROLL lines "open" at once, polling all
// of their inline flags every spin and copying each line out as soon as it arrives.  This
// overlaps the fabric-arrival wait of UNROLL lines within one thread (latency hiding)
// instead of serializing on one line's flag at a time.  UNROLL==1 reproduces the original
// one-line-at-a-time spin+copy.
template <int UNROLL>
__device__ __forceinline__ void PpLL64Consume(uint64_t const* __restrict fifo,
                                              uint64_t* __restrict dst,
                                              size_t numLines, uint64_t seq,
                                              size_t gtid, size_t nThreads,
                                              uint32_t* __restrict errFlag)
{
  size_t const step = (size_t)UNROLL * nThreads;
  size_t line = gtid;
  for (; line + (UNROLL - 1) * nThreads < numLines; line += step) {
    bool done[UNROLL];
    #pragma unroll
    for (int k = 0; k < UNROLL; k++) done[k] = false;
    int remaining = UNROLL;
    unsigned long long spins = 0;
    while (remaining > 0) {
      #pragma unroll
      for (int k = 0; k < UNROLL; k++) {
        if (!done[k]) {
          uint64_t const* const d = fifo + (line + (size_t)k * nThreads) * 8;
          if (PpPoll64(&d[7]) == seq) {
            uint64_t* const o = dst + (line + (size_t)k * nThreads) * 7;
            #pragma unroll
            for (int e = 0; e < 7; e++) o[e] = d[e];
            done[k] = true; remaining--;
          }
        }
      }
      if (++spins > PP_SPIN_TIMEOUT) { atomicOr(errFlag, PP_ERR_RECV_TIMEOUT); break; }
    }
  }
  // Remainder (fewer than UNROLL lines left for this thread).
  for (; line < numLines; line += nThreads) {
    uint64_t const* const d = fifo + line * 8;
    unsigned long long spins = 0;
    while (PpPoll64(&d[7]) != seq) {
      if (++spins > PP_SPIN_TIMEOUT) { atomicOr(errFlag, PP_ERR_RECV_TIMEOUT); break; }
    }
    uint64_t* const o = dst + line * 7;
    #pragma unroll
    for (int e = 0; e < 7; e++) o[e] = d[e];
  }
}

//======================================================================================
// Initiator kernel (GPU A, persistent): for each round it sends one LL64 message to B,
// then receives B's reply, timing the full round trip from A's own wall_clock64.
//======================================================================================
template <int UNROLL>
__global__ void PpKernelA(uint64_t const* __restrict srcA,     // GPU A: msgElems
                          uint64_t*       __restrict recvA,     // GPU A: msgElems (from B)
                          uint64_t*       __restrict fifoAB,    // GPU B: numLines*8 u64 (remote write)
                          uint64_t const* __restrict fifoBA,    // GPU A: numLines*8 u64 (local read)
                          size_t          const       numLines,
                          uint64_t        const       kWarm,
                          uint64_t        const       kTimed,
                          uint32_t*       __restrict barCount,  // GPU A
                          uint32_t*       __restrict barGen,    // GPU A
                          uint32_t*       __restrict errFlag,   // GPU A
                          long long*      __restrict outBestRtt,// host pinned (near A)
                          long long*      __restrict outMeanRtt)
{
  size_t   const gtid     = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t   const nThreads = (size_t)gridDim.x * blockDim.x;
  uint32_t const expected = gridDim.x;
  bool     const leader   = (blockIdx.x == 0 && threadIdx.x == 0);
  uint64_t const total    = kWarm + kTimed;

  long long bestRtt = LLONG_MAX;
  long long sumRtt  = 0;
  long long timedN  = 0;
  int64_t   t0      = 0;

  for (uint64_t m = 0; m < total; m++) {
    uint64_t const seq = m + 1;                        // monotonic; never re-zeroed

    if (leader) t0 = GetTimestamp();                   // A-clock start of this round

    // (2) send A->B : publish the whole LL64 message (lines pipelined across all CUs)
    PpLL64Produce<UNROLL>(fifoAB, srcA, numLines, seq, gtid, nThreads);

    // (5) receive B->A : poll the return message out of A-local memory and unpack it
    PpLL64Consume<UNROLL>(fifoBA, recvA, numLines, seq, gtid, nThreads, errFlag);

    // Round trip complete once EVERY A block has the full return message.
    PpGridBarrier(barCount, barGen, expected, errFlag);

    if (leader && m >= kWarm) {                         // exclude warmup rounds
      int64_t const t1 = GetTimestamp();
      long long const rtt = (long long)(t1 - t0);
      if (rtt < bestRtt) bestRtt = rtt;
      sumRtt += rtt; timedN++;
    }
  }

  if (leader) {
    *outBestRtt = bestRtt;
    *outMeanRtt = (timedN > 0) ? (sumRtt / timedN) : 0;
  }
}

//======================================================================================
// Responder kernel (GPU B, persistent): receives A's message, and ONLY after the entire
// message is consumed (grid barrier) replies with its own same-size LL64 message.
//======================================================================================
template <int UNROLL>
__global__ void PpKernelB(uint64_t const* __restrict srcB,     // GPU B: msgElems (reply payload)
                          uint64_t*       __restrict recvB,     // GPU B: msgElems (from A)
                          uint64_t const* __restrict fifoAB,    // GPU B: numLines*8 u64 (local read)
                          uint64_t*       __restrict fifoBA,    // GPU A: numLines*8 u64 (remote write)
                          size_t          const       numLines,
                          uint64_t        const       kWarm,
                          uint64_t        const       kTimed,
                          uint32_t*       __restrict barCount,  // GPU B
                          uint32_t*       __restrict barGen,    // GPU B
                          uint32_t*       __restrict errFlag)   // GPU B
{
  size_t   const gtid     = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t   const nThreads = (size_t)gridDim.x * blockDim.x;
  uint32_t const expected = gridDim.x;
  uint64_t const total    = kWarm + kTimed;

  for (uint64_t m = 0; m < total; m++) {
    uint64_t const seq = m + 1;

    // (3) receive A->B : consume + unpack the whole message into B's receive buffer
    PpLL64Consume<UNROLL>(fifoAB, recvB, numLines, seq, gtid, nThreads, errFlag);

    // Spec: B replies ONLY after the ENTIRE message is receiver-visible/consumed.
    PpGridBarrier(barCount, barGen, expected, errFlag);

    // (4) send B->A : reply with a same-size LL64 message (lines pipelined across CUs)
    PpLL64Produce<UNROLL>(fifoBA, srcB, numLines, seq, gtid, nThreads);
  }
}

//======================================================================================
// Host driver
//======================================================================================
namespace
{
  struct PpGeometry
  {
    size_t numLines;     // LL64 staging lines per message
    size_t msgElems;     // payload u64 elements per message (numLines * 7)
    size_t payloadBytes; // msgElems * 8
    size_t fifoBytes;    // numLines * 64
  };

  PpGeometry PpComputeGeometry(size_t numBytes)
  {
    PpGeometry g{};
    size_t totalElems = numBytes / sizeof(uint64_t);
    if (totalElems == 0) totalElems = 1;
    g.numLines     = std::max<size_t>(1, totalElems / 7);
    g.msgElems     = g.numLines * 7;
    g.payloadBytes = g.msgElems * sizeof(uint64_t);
    g.fifoBytes    = g.numLines * 64;                  // 56B payload + 8B inline flag per line
    return g;
  }
}

int StreamPingPongPreset(EnvVars&          ev,
                         size_t      const numBytesPerTransfer,
                         std::string const presetName,
                         bool        const bytesSpecified)
{
  int const numRanks = TransferBench::GetNumRanks();
  if (numRanks > 1) {
    Utils::Print("[ERROR] %s preset runs on a single rank (local GPUs) only\n", presetName.c_str());
    return ERR_FATAL;
  }

  int const numDetectedGpus = TransferBench::GetNumExecutors(EXE_GPU_GFX);
  if (numDetectedGpus < 2) {
    Utils::Print("[ERROR] %s preset requires at least 2 GPUs (found %d)\n", presetName.c_str(), numDetectedGpus);
    return ERR_FATAL;
  }
  int const maxSubExec = TransferBench::GetNumSubExecutors({EXE_GPU_GFX, 0});

  // Environment variables
  int              srcGpu        = EnvVars::GetEnvVar     ("SRC_GPU"       ,             0);
  int              dstGpu        = EnvVars::GetEnvVar     ("DST_GPU"       ,             1);
  std::vector<int> numSesList    = EnvVars::GetEnvVarArray("NUM_SUB_EXECS" ,          {8});
  std::vector<int> blockSizes    = EnvVars::GetEnvVarArray("BLOCKSIZES"    ,        {256});
  int              unroll        = EnvVars::GetEnvVar     ("UNROLL"        ,             1);
  int              numMessages   = EnvVars::GetEnvVar     ("NUM_MESSAGES"  ,          1000);
  int              numWarmups    = EnvVars::GetEnvVar     ("NUM_WARMUPS"   ,           200);
  int              numIterations = EnvVars::GetEnvVar     ("NUM_ITERATIONS",             3);
  int              validate      = EnvVars::GetEnvVar     ("VALIDATE"      ,             1);
  int              outputToCsv   = EnvVars::GetEnvVar     ("OUTPUT_TO_CSV" ,             0);
  int              showBorders   = EnvVars::GetEnvVar     ("SHOW_BORDERS"  ,             1);
  std::vector<std::string> sizeStrs = EnvVars::GetEnvVarStrArray("SIZES", {"1K", "16K", "256K", "1M"});

  // Parse sizes (bytes arg overrides SIZES list)
  std::vector<size_t> sizeList;
  if (bytesSpecified) {
    sizeList = {numBytesPerTransfer};
  } else {
    for (auto const& s : sizeStrs) {
      size_t val = 0;
      if (sscanf(s.c_str(), "%lu", &val) == 1 && val > 0) {
        switch (s[s.size()-1]) {
          case 'G': case 'g': val *= 1024;  // fallthrough
          case 'M': case 'm': val *= 1024;  // fallthrough
          case 'K': case 'k': val *= 1024;
        }
        sizeList.push_back(val);
      }
    }
  }
  if (sizeList.empty()) sizeList.push_back(64 * 1024);

  // Validate knobs
  if (srcGpu < 0 || srcGpu >= numDetectedGpus || dstGpu < 0 || dstGpu >= numDetectedGpus || srcGpu == dstGpu) {
    Utils::Print("[ERROR] Invalid SRC_GPU=%d / DST_GPU=%d (have %d GPUs, must differ)\n", srcGpu, dstGpu, numDetectedGpus);
    return ERR_FATAL;
  }
  for (int se : numSesList) {
    if (se <= 0 || se > maxSubExec) {
      Utils::Print("[ERROR] NUM_SUB_EXECS must be in [1, %d] (got %d)\n", maxSubExec, se);
      return ERR_FATAL;
    }
  }
  for (int bs : blockSizes) {
    if (bs <= 0 || bs % 64 != 0 || bs > 1024) {
      Utils::Print("[ERROR] BLOCKSIZES must be positive multiples of 64 up to 1024 (got %d)\n", bs);
      return ERR_FATAL;
    }
  }
  if (unroll != 1 && unroll != 2 && unroll != 4 && unroll != 8) {
    Utils::Print("[ERROR] UNROLL must be one of {1,2,4,8} (got %d)\n", unroll); return ERR_FATAL;
  }
  if (numMessages   <= 0) { Utils::Print("[ERROR] NUM_MESSAGES must be positive\n"); return ERR_FATAL; }
  if (numWarmups    <  0) { Utils::Print("[ERROR] NUM_WARMUPS must be non-negative\n"); return ERR_FATAL; }
  if (numIterations <= 0) { Utils::Print("[ERROR] NUM_ITERATIONS must be positive\n"); return ERR_FATAL; }

  if (Utils::RankDoesOutput() && !ev.hideEnv) {
    if (!ev.outputToCsv) Utils::Print("[StreamPingPong Related]\n");
    ev.Print("SRC_GPU"       , srcGpu                            , "Initiator GPU A (stamps t0/t1, holds fifoBA + recvA)");
    ev.Print("DST_GPU"       , dstGpu                            , "Responder GPU B (holds fifoAB + recvB)");
    ev.Print("NUM_SUB_EXECS" , EnvVars::ToStr(numSesList).c_str(), "Threadblocks (CUs) per kernel (must be co-resident)");
    ev.Print("BLOCKSIZES"    , EnvVars::ToStr(blockSizes).c_str(), "Threadblock sizes to sweep (multiples of 64)");
    ev.Print("UNROLL"        , unroll                            , "Per-thread ILP factor (stores/lines in flight): 1,2,4,8");
    ev.Print("SIZES"         , ev.GetStr(sizeStrs).c_str()       , "Message sizes to sweep (ignored if bytes arg given)");
    ev.Print("NUM_MESSAGES"  , numMessages                       , "Timed round trips per launch (best RTT reported)");
    ev.Print("NUM_WARMUPS"   , numWarmups                        , "Warmup round trips (excluded from timing)");
    ev.Print("NUM_ITERATIONS", numIterations                     , "Timed relaunches per config (best RTT reported)");
    ev.Print("VALIDATE"      , validate                          , "Validate both received buffers (A<-B and B<-A)");
    Utils::Print("\n");
  }

  // Enable peer access both directions
  {
    ErrResult e1 = TransferBench::EnablePeerAccess(srcGpu, dstGpu);
    if (e1.errType != ERR_NONE) { Utils::Print("[ERROR] %s\n", e1.errMsg.c_str()); return ERR_FATAL; }
    ErrResult e2 = TransferBench::EnablePeerAccess(dstGpu, srcGpu);
    if (e2.errType != ERR_NONE) { Utils::Print("[ERROR] %s\n", e2.errMsg.c_str()); return ERR_FATAL; }
  }

  // Initiator wall-clock rate (cycles per millisecond)
  auto getWallRate = [](int gpu) -> int {
#if defined(__NVCC__)
    return 1000000;
#else
    int rate = 0;
    (void)hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, gpu);
    if (rate == 0) rate = getenv("TB_WALLCLOCK_RATE") ? atoi(getenv("TB_WALLCLOCK_RATE")) : 100000;
    return rate;
#endif
  };
  int const wallRateA = getWallRate(srcGpu);

  // Streams
  hipStream_t streamA, streamB;
  HIP_CALL(hipSetDevice(srcGpu)); HIP_CALL(hipStreamCreate(&streamA));
  HIP_CALL(hipSetDevice(dstGpu)); HIP_CALL(hipStreamCreate(&streamB));

  // Timing scalars in pinned host memory closest to the initiator GPU
  long long *hBestRtt, *hMeanRtt;
  if (Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&hBestRtt) ||
      Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&hMeanRtt)) {
    Utils::Print("[ERROR] Unable to allocate pinned host timing memory\n");
    return ERR_FATAL;
  }

  struct PpRow { size_t bytes; int se; int bs; double rttUs; double rttMeanUs; double tUs; double gbps; bool valid; };
  std::vector<PpRow> rows;

  Utils::Print("Running StreamPingPong (GPU %d <-> GPU %d): ", srcGpu, dstGpu);
  fflush(stdout);

  for (size_t numBytes : sizeList) {
    PpGeometry g = PpComputeGeometry(numBytes);
    for (int numSubExec : numSesList) {
      for (int blockSize : blockSizes) {
        Utils::Print("."); fflush(stdout);

        size_t const appBytes  = g.payloadBytes;
        size_t const fifoElems = g.numLines * 8;        // 8 u64 per 64B line
        size_t const fifoBytes = fifoElems * sizeof(uint64_t);

        // srcA/recvA on A, srcB/recvB on B; fifoAB uncached on B, fifoBA uncached on A;
        // per-GPU barrier + error scalars local to each kernel's GPU.
        void *srcA = nullptr, *recvA = nullptr, *fifoBA = nullptr;
        void *srcB = nullptr, *recvB = nullptr, *fifoAB = nullptr;
        void *barCountA = nullptr, *barGenA = nullptr, *errFlagA = nullptr;
        void *barCountB = nullptr, *barGenB = nullptr, *errFlagB = nullptr;
        if (TransferBench::AllocateMemory({MEM_GPU,          srcGpu, 0}, appBytes,        &srcA).errType      != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU,          srcGpu, 0}, appBytes,        &recvA).errType     != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_UNCACHED, srcGpu, 0}, fifoBytes,       &fifoBA).errType    != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU,          dstGpu, 0}, appBytes,        &srcB).errType      != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU,          dstGpu, 0}, appBytes,        &recvB).errType     != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_UNCACHED, dstGpu, 0}, fifoBytes,       &fifoAB).errType    != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_FINE,     srcGpu, 0}, sizeof(uint32_t),&barCountA).errType != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_FINE,     srcGpu, 0}, sizeof(uint32_t),&barGenA).errType   != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_FINE,     srcGpu, 0}, sizeof(uint32_t),&errFlagA).errType  != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_FINE,     dstGpu, 0}, sizeof(uint32_t),&barCountB).errType != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_FINE,     dstGpu, 0}, sizeof(uint32_t),&barGenB).errType   != ERR_NONE ||
            TransferBench::AllocateMemory({MEM_GPU_FINE,     dstGpu, 0}, sizeof(uint32_t),&errFlagB).errType  != ERR_NONE) {
          Utils::Print("\n[ERROR] Allocation failed for size %lu\n", numBytes);
          return ERR_FATAL;
        }

        // Deterministic payloads: A and B send distinct patterns so each direction is
        // validated independently (recvB must match srcA, recvA must match srcB).
        std::vector<uint64_t> refA(g.msgElems), refB(g.msgElems);
        for (size_t i = 0; i < g.msgElems; i++) {
          refA[i] = SpHash64(i);
          refB[i] = SpHash64(i) ^ 0xA5A5A5A5A5A5A5A5ull;
        }
        HIP_CALL(hipSetDevice(srcGpu));
        HIP_CALL(hipMemcpy(srcA, refA.data(), appBytes, hipMemcpyHostToDevice));
        HIP_CALL(hipSetDevice(dstGpu));
        HIP_CALL(hipMemcpy(srcB, refB.data(), appBytes, hipMemcpyHostToDevice));

        dim3 grid((unsigned)numSubExec, 1, 1);
        dim3 block((unsigned)blockSize, 1, 1);

        double bestRttUs = std::numeric_limits<double>::max();
        double meanRttUs = 0.0;
        bool   allValid  = true;

        for (int it = 0; it < numIterations; it++) {
          // Reset all coupling state so seq (starting at 1) is never pre-satisfied and the
          // grid barriers start fresh.
          HIP_CALL(hipSetDevice(srcGpu));
          HIP_CALL(hipMemset(fifoBA,    0, fifoBytes));
          HIP_CALL(hipMemset(recvA,     0, appBytes));
          HIP_CALL(hipMemset(barCountA, 0, sizeof(uint32_t)));
          HIP_CALL(hipMemset(barGenA,   0, sizeof(uint32_t)));
          HIP_CALL(hipMemset(errFlagA,  0, sizeof(uint32_t)));
          HIP_CALL(hipSetDevice(dstGpu));
          HIP_CALL(hipMemset(fifoAB,    0, fifoBytes));
          HIP_CALL(hipMemset(recvB,     0, appBytes));
          HIP_CALL(hipMemset(barCountB, 0, sizeof(uint32_t)));
          HIP_CALL(hipMemset(barGenB,   0, sizeof(uint32_t)));
          HIP_CALL(hipMemset(errFlagB,  0, sizeof(uint32_t)));
          HIP_CALL(hipSetDevice(srcGpu)); HIP_CALL(hipDeviceSynchronize());
          HIP_CALL(hipSetDevice(dstGpu)); HIP_CALL(hipDeviceSynchronize());

          *hBestRtt = std::numeric_limits<long long>::max();
          *hMeanRtt = 0;

          // Launch the responder FIRST (async), then the initiator (async).  Neither
          // stream is synchronized until both persistent kernels have been launched.
          // UNROLL is a compile-time template parameter (no runtime cost); the host
          // selects the instantiation matching the env knob.
          auto launchPair = [&](auto kernelB, auto kernelA) {
            HIP_CALL(hipSetDevice(dstGpu));
            kernelB<<<grid, block, 0, streamB>>>(
                (uint64_t const*)srcB, (uint64_t*)recvB,
                (uint64_t const*)fifoAB, (uint64_t*)fifoBA,
                g.numLines, (uint64_t)numWarmups, (uint64_t)numMessages,
                (uint32_t*)barCountB, (uint32_t*)barGenB, (uint32_t*)errFlagB);
            HIP_CALL(hipSetDevice(srcGpu));
            kernelA<<<grid, block, 0, streamA>>>(
                (uint64_t const*)srcA, (uint64_t*)recvA,
                (uint64_t*)fifoAB, (uint64_t const*)fifoBA,
                g.numLines, (uint64_t)numWarmups, (uint64_t)numMessages,
                (uint32_t*)barCountA, (uint32_t*)barGenA, (uint32_t*)errFlagA,
                hBestRtt, hMeanRtt);
          };
          switch (unroll) {
            case 2:  launchPair(PpKernelB<2>, PpKernelA<2>); break;
            case 4:  launchPair(PpKernelB<4>, PpKernelA<4>); break;
            case 8:  launchPair(PpKernelB<8>, PpKernelA<8>); break;
            default: launchPair(PpKernelB<1>, PpKernelA<1>); break;
          }

          HIP_CALL(hipStreamSynchronize(streamA));
          HIP_CALL(hipStreamSynchronize(streamB));

          double const rttMsBest = (double)(*hBestRtt) / (double)wallRateA;
          double const rttMsMean = (double)(*hMeanRtt) / (double)wallRateA;
          if (rttMsBest > 0 && rttMsBest * 1e3 < bestRttUs) {
            bestRttUs = rttMsBest * 1e3;
            meanRttUs = rttMsMean * 1e3;
          }

          // Validate: no timeout flagged on either side, and both directions delivered.
          uint32_t hErrA = 0, hErrB = 0;
          HIP_CALL(hipSetDevice(srcGpu));
          HIP_CALL(hipMemcpy(&hErrA, errFlagA, sizeof(uint32_t), hipMemcpyDeviceToHost));
          HIP_CALL(hipSetDevice(dstGpu));
          HIP_CALL(hipMemcpy(&hErrB, errFlagB, sizeof(uint32_t), hipMemcpyDeviceToHost));
          if (hErrA != 0 || hErrB != 0) allValid = false;

          if (validate) {
            std::vector<uint64_t> outA(g.msgElems), outB(g.msgElems);
            HIP_CALL(hipSetDevice(srcGpu));
            HIP_CALL(hipMemcpy(outA.data(), recvA, appBytes, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(dstGpu));
            HIP_CALL(hipMemcpy(outB.data(), recvB, appBytes, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < g.msgElems; i++) {
              if (outB[i] != refA[i] || outA[i] != refB[i]) { allValid = false; break; }
            }
          }
        }

        double const tUs  = bestRttUs / 2.0;            // one-way time by symmetry
        double const gbps = (tUs > 0) ? ((double)g.payloadBytes / (tUs * 1e-6) / 1e9) : 0.0;
        rows.push_back({g.payloadBytes, numSubExec, blockSize, bestRttUs, meanRttUs, tUs, gbps, allValid});

        TransferBench::DeallocateMemory(MEM_GPU,          srcA,      appBytes);
        TransferBench::DeallocateMemory(MEM_GPU,          recvA,     appBytes);
        TransferBench::DeallocateMemory(MEM_GPU_UNCACHED, fifoBA,    fifoBytes);
        TransferBench::DeallocateMemory(MEM_GPU,          srcB,      appBytes);
        TransferBench::DeallocateMemory(MEM_GPU,          recvB,     appBytes);
        TransferBench::DeallocateMemory(MEM_GPU_UNCACHED, fifoAB,    fifoBytes);
        TransferBench::DeallocateMemory(MEM_GPU_FINE,     barCountA, sizeof(uint32_t));
        TransferBench::DeallocateMemory(MEM_GPU_FINE,     barGenA,   sizeof(uint32_t));
        TransferBench::DeallocateMemory(MEM_GPU_FINE,     errFlagA,  sizeof(uint32_t));
        TransferBench::DeallocateMemory(MEM_GPU_FINE,     barCountB, sizeof(uint32_t));
        TransferBench::DeallocateMemory(MEM_GPU_FINE,     barGenB,   sizeof(uint32_t));
        TransferBench::DeallocateMemory(MEM_GPU_FINE,     errFlagB,  sizeof(uint32_t));
      }
    }
  }
  Utils::Print("\n"); fflush(stdout);

  // Results table
  int const numRows = 1 + (int)rows.size();
  int const numCols = 8;
  Utils::TableHelper table(numRows, numCols, 2);
  table.DrawRowBorder(0);
  table.DrawRowBorder(1);
  table.DrawRowBorder(numRows);
  table.DrawColBorder(0);
  table.DrawColBorder(numCols);

  table.Set(0, 0, " Bytes ");
  table.Set(0, 1, " #SE ");
  table.Set(0, 2, " BlkSz ");
  table.Set(0, 3, " RTT_best(us) ");
  table.Set(0, 4, " RTT_mean(us) ");
  table.Set(0, 5, " T=RTT/2(us) ");
  table.Set(0, 6, " OneWay GB/s ");
  table.Set(0, 7, " Valid ");

  int r = 1;
  for (auto const& row : rows) {
    table.Set(r, 0, " %lu ", row.bytes);
    table.Set(r, 1, " %d ", row.se);
    table.Set(r, 2, " %d ", row.bs);
    table.Set(r, 3, " %10.3f ", row.rttUs);
    table.Set(r, 4, " %10.3f ", row.rttMeanUs);
    table.Set(r, 5, " %10.3f ", row.tUs);
    table.Set(r, 6, " %8.2f ", row.gbps);
    table.Set(r, 7, " %s ", row.valid ? "PASS" : "FAIL");
    r++;
  }
  table.PrintTable(outputToCsv, showBorders);

  // Cleanup
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, hBestRtt, sizeof(int64_t));
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, hMeanRtt, sizeof(int64_t));
  HIP_CALL(hipSetDevice(srcGpu)); HIP_CALL(hipStreamDestroy(streamA));
  HIP_CALL(hipSetDevice(dstGpu)); HIP_CALL(hipStreamDestroy(streamB));

  return ERR_NONE;
}

#if defined(__NVCC__)
#undef hipSetDevice
#undef hipStream_t
#undef hipStreamCreate
#undef hipStreamDestroy
#undef hipStreamSynchronize
#endif
