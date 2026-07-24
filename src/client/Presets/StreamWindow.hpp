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

// StreamWindow preset
// ===================
// Measures the *message injection / delivery-rate roofline* of a finite-WINDOW
// GPU->GPU FIFO ring with credit-based backpressure.  Unlike `streamproto` (which
// measures a single injection-BW number with UNLIMITED credit and runs the producer
// then the consumer sequentially), this preset couples a persistent producer kernel
// on the source GPU with a persistent consumer kernel on the destination GPU, both
// launched CONCURRENTLY, communicating through a ring of WINDOW payload slots plus
// per-slot ready/consumed sequence flags.  Sweeping WINDOW from 1 (=completion
// latency) up to >> BDP reveals the sustainable message-injection/delivery roof.
//
// Data flow (one direction, source GPU A -> destination GPU B):
//
//   GPU A (producer, persistent)                 GPU B (consumer, persistent)
//   ┌──────────┐   remote writes over XGMI       ┌──────────────────────────┐
//   │  srcApp  │──► payload + ready flag ───────►│ WINDOW-slot ring + flags  │
//   └──────────┘                                 │        │ (local drain)    │
//        ▲  poll consumed_seq (local)            │        ▼                  │
//        └────── remote consumed_seq writes ◄────┤   validate (XOR)          │
//                                                 └──────────────────────────┘
//
//   - Payload FIFO + ready_seq live in GPU B memory (producer remote-writes, consumer
//     local-reads).  consumed_seq lives in GPU A memory (consumer remote-writes,
//     producer local-reads) -- mirrors NCCL head/tail placement so every poller reads
//     LOCAL memory.
//   - The producer never reuses slot i until it observes the consumed_seq for the
//     message that previously occupied slot i (backpressure = finite credit = WINDOW).
//
// Timing (single-GPU, producer wall_clock64 only -- never compares clocks across GPUs):
//   - t0        : stamped after warmup, before the first timed message
//   - t_inject  : stamped when the producer PUBLISHES the last timed message K
//   - t_deliver : stamped when the producer OBSERVES the consumer ack for message K
//   injection_Mmsg/s = K / (t_inject - t0)
//   delivery_Mmsg/s  = K / (t_deliver - t0)
//   payload_GB/s     = K * MSG_SIZE / (t_deliver - t0)

#pragma once

#include "EnvVars.hpp"
#include "Utilities.hpp"
#include "StreamProto.hpp"   // reuse SpStoreNT64/SpLoadNT64/SpStoreRelease64/SpLoadAcquire64 + SpHash64

#include <algorithm>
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

//======================================================================================
// Protocol identifiers
//======================================================================================
enum StreamWindowProtoId
{
  SW_RAW         = 0,   ///< Plain copy + __threadfence_system + separate release ready flag
  SW_RAW_NOFENCE = 1,   ///< Plain copy + separate ready flag, NO fence (diagnostic; may FAIL)
  SW_LL          = 2,   ///< 16B line = 8B payload + dual 4B flag (embedded, no fence)
  SW_LL64        = 3    ///< 64B line = 56B payload + 8B inline flag (embedded, no fence)
};

// Spin-loop stall budget: if a wait exceeds this many iterations, flag a timeout and
// bail so a hung config fails validation instead of hanging the whole sweep.
#define SW_SPIN_TIMEOUT 20000000000ull

//======================================================================================
// System-scope u32 counter helpers (consumer readiness handshake).
//======================================================================================
__device__ __forceinline__ void SwCounterIncSystem(uint32_t* p)
{
#if defined(__NVCC__)
  atomicAdd_system(p, 1u);
#else
  __hip_atomic_fetch_add((__attribute__((address_space(1))) uint32_t*)p, 1u,
                         __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

// Volatile polling load: forces the compiler to RE-READ memory every spin iteration.
// The LL/LL64 embedded-flag poll must use this (not a plain nontemporal load), otherwise
// the compiler hoists the load out of the spin loop and the concurrent consumer spins
// forever on the stale initial value.  The FIFO is uncached, so a volatile load bypasses
// cache and reads the freshest fabric value -- exactly RCCL's volatile readLL pointer.
__device__ __forceinline__ uint64_t SwPoll64(uint64_t const* p)
{
  return *(volatile uint64_t const*)p;
}

__device__ __forceinline__ uint32_t SwCounterLoadSystem(uint32_t const* p)
{
#if defined(__NVCC__)
  uint32_t v = *(volatile uint32_t const*)p; __threadfence_system(); return v;
#else
  return __hip_atomic_load((__attribute__((address_space(1))) uint32_t const*)p,
                           __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

//======================================================================================
// Producer kernel (persistent): reads srcApp (local, GPU A), stages a message into the
// ring slot (remote, GPU B), publishes the ready flag, and applies backpressure by
// polling consumed_seq (local, GPU A).  All timestamps use the producer's wall_clock64.
//======================================================================================
template <int PROTO>
__global__ void SwProducerKernel(uint64_t const* __restrict src,        // GPU A: srcSlots*msgElems u64
                                 char*           __restrict fifo,        // GPU B: N*window*slotBytes
                                 uint64_t*       __restrict readySeq,    // GPU B: N*window   (RAW only)
                                 uint64_t*       __restrict consumedSeq, // GPU A: N*window
                                 uint32_t const* __restrict consumerReady,// GPU A: consumer resident count
                                 size_t          const       msgElems,
                                 size_t          const       linesPerMsg,
                                 size_t          const       slotBytes,
                                 int             const       window,
                                 size_t          const       srcSlots,
                                 uint64_t        const       kWarm,
                                 uint64_t        const       kTimed,
                                 uint32_t*       __restrict errFlag,     // GPU B
                                 long long*      __restrict minT0,       // host pinned (near A)
                                 long long*      __restrict maxTinj,
                                 long long*      __restrict maxTdel,
                                 int             const       syncAfterStore) // LL/LL64: toggle post-store barrier
{
  int    const b        = blockIdx.x;
  int    const tid      = threadIdx.x;
  int    const nt       = blockDim.x;
  uint64_t const total  = kWarm + kTimed;

  char*     const fifoB  = fifo + (size_t)b * window * slotBytes;
  uint64_t* const readyB = readySeq    + (size_t)b * window;
  uint64_t* const consB  = consumedSeq + (size_t)b * window;

  // Wait until ALL consumer blocks are resident (readiness handshake).  Only then does
  // any producer block begin, so no producer stalls on a not-yet-scheduled consumer.
  if (tid == 0) {
    unsigned long long spins = 0;
    while (SwCounterLoadSystem(consumerReady) < (uint32_t)gridDim.x) {
      if (++spins > SW_SPIN_TIMEOUT) { atomicOr(errFlag, 2u); break; }
    }
  }
  __syncthreads();

  for (uint64_t m = 0; m < total; m++) {
    // Stamp t0 right before the first timed message (warmup fully excluded).
    if (m == kWarm) {
      __syncthreads();
      if (tid == 0) { int64_t t = GetTimestamp(); atomicMin(minT0, (long long)t); }
      __syncthreads();
    }

    int const i = (int)(m % window);

    // Backpressure: slot i last held message (m - window); wait for its consumed ack.
    if (tid == 0) {
      int64_t const need = (int64_t)(m + 1) - window;
      if (need > 0) {
        unsigned long long spins = 0;
        while ((int64_t)SpLoadAcquire64(&consB[i]) < need) {
          if (++spins > SW_SPIN_TIMEOUT) { atomicOr(errFlag, 4u); break; }
        }
      }
    }
    __syncthreads();

    // Each block-pair reads a block-shifted slice of the working set so the N
    // independent rings do not all move identical data (which would make the global
    // validation XOR cancel for even N and weaken the check).
    size_t          const srcSlot = (size_t)((m + (uint64_t)b) % srcSlots);
    uint64_t const* const s       = src + srcSlot * msgElems;

    if (PROTO == SW_RAW || PROTO == SW_RAW_NOFENCE) {
      uint64_t* const d = reinterpret_cast<uint64_t*>(fifoB + (size_t)i * slotBytes);
      for (size_t e = tid; e < msgElems; e += nt) d[e] = s[e];
      __syncthreads();
      if (PROTO == SW_RAW) __threadfence_system();  // payload visible before flag publish
      if (tid == 0) SpStoreRelease64(&readyB[i], m + 1);
    }
    else if (PROTO == SW_LL) {
      // Publish each 16B line {data1|flag, data2|flag} as ONE 128-bit store (lowers to a
      // single global_store_dwordx4 on gfx950), matching RCCL storeLL's whole-line write:
      // the entire cacheline lands in one non-tearing transaction, so data and both flags
      // are visible together (no separate flag pass, no fence, no per-line sync).  The dual
      // flag is retained so the reader's torn-line check stays valid.
      uint64_t* const f      = reinterpret_cast<uint64_t*>(fifoB + (size_t)i * slotBytes);
      uint64_t  const flagHi = (uint64_t)(uint32_t)(m + 1) << 32;
      for (size_t line = tid; line < msgElems; line += nt) {
        uint64_t const val = s[line];
        ulong2 v;
        v.x = (val & 0xffffffffull) | flagHi;                 // data1 | flag1
        v.y = (val >> 32)           | flagHi;                 // data2 | flag2
        *reinterpret_cast<ulong2*>(f + line * 2) = v;         // one 16B non-tearing line store
      }
      if (syncAfterStore) __syncthreads();
    }
    else { // SW_LL64
      uint64_t* const f          = reinterpret_cast<uint64_t*>(fifoB + (size_t)i * slotBytes);
      size_t    const totalUnits = linesPerMsg * 4;           // four 16B units per 64B line
      uint64_t  const seqv       = m + 1;
      for (size_t u = tid; u < totalUnits; u += nt) {
        int    const sub  = (int)(u & 3);
        size_t const line = u >> 2;
        uint64_t const* const ss = s + line * 7;
        ulong2 v;
        if (sub < 3) { v.x = ss[sub * 2]; v.y = ss[sub * 2 + 1]; }
        else         { v.x = ss[6];       v.y = seqv; }        // last payload word + inline flag
        *reinterpret_cast<ulong2*>(&f[u * 2]) = v;
      }
      if (syncAfterStore) __syncthreads();
    }

    // Injection endpoint: publication of the final timed message K.
    if (m == total - 1) {
      __syncthreads();
      if (tid == 0) { int64_t t = GetTimestamp(); atomicMax(maxTinj, (long long)t); }
    }
  }

  // Delivery endpoint: producer observes the consumer ack for the final message.
  if (tid == 0) {
    int const i = (int)((total - 1) % window);
    unsigned long long spins = 0;
    while ((int64_t)SpLoadAcquire64(&consB[i]) < (int64_t)total) {
      if (++spins > SW_SPIN_TIMEOUT) { atomicOr(errFlag, 8u); break; }
    }
    int64_t t = GetTimestamp(); atomicMax(maxTdel, (long long)t);
  }
}

//======================================================================================
// Consumer kernel (persistent): drains the ring (local, GPU B) into a running XOR for
// validation, then publishes consumed_seq (remote, GPU A) to free the slot.
//======================================================================================
template <int PROTO>
__global__ void SwConsumerKernel(char const*     __restrict fifo,        // GPU B
                                 uint64_t const* __restrict readySeq,    // GPU B (RAW only)
                                 uint64_t*       __restrict consumedSeq, // GPU A
                                 uint32_t*       __restrict consumerReady,// GPU A
                                 unsigned long long* __restrict xorOut,  // GPU B (validation)
                                 uint32_t*       __restrict errFlag,     // GPU B
                                 size_t          const       msgElems,
                                 size_t          const       linesPerMsg,
                                 size_t          const       slotBytes,
                                 int             const       window,
                                 uint64_t        const       kWarm,
                                 uint64_t        const       kTimed)
{
  int    const b       = blockIdx.x;
  int    const tid     = threadIdx.x;
  int    const nt      = blockDim.x;
  uint64_t const total = kWarm + kTimed;

  char const*     const fifoB  = fifo + (size_t)b * window * slotBytes;
  uint64_t const* const readyB = readySeq    + (size_t)b * window;
  uint64_t*       const consB  = consumedSeq + (size_t)b * window;

  // Signal readiness: this block is resident and about to enter its drain loop.
  if (tid == 0) SwCounterIncSystem(consumerReady);

  unsigned long long localXor = 0;

  for (uint64_t m = 0; m < total; m++) {
    int const i = (int)(m % window);

    if (PROTO == SW_RAW || PROTO == SW_RAW_NOFENCE) {
      if (tid == 0) {
        unsigned long long spins = 0;
        while (SpLoadAcquire64(&readyB[i]) != m + 1) {
          if (++spins > SW_SPIN_TIMEOUT) { atomicOr(errFlag, 1u); break; }
        }
      }
      __syncthreads();
      uint64_t const* const d = reinterpret_cast<uint64_t const*>(fifoB + (size_t)i * slotBytes);
      for (size_t e = tid; e < msgElems; e += nt) localXor ^= d[e];
      __syncthreads();
      if (tid == 0) SpStoreRelease64(&consB[i], m + 1);
    }
    else if (PROTO == SW_LL) {
      uint64_t const* const f = reinterpret_cast<uint64_t const*>(fifoB + (size_t)i * slotBytes);
      for (size_t line = tid; line < msgElems; line += nt) {
        uint64_t const* const dd = f + line * 2;
        uint64_t w0, w1; unsigned long long spins = 0; bool ok = true;
        do {
          w0 = SwPoll64(&dd[0]);
          w1 = SwPoll64(&dd[1]);
          if (++spins > SW_SPIN_TIMEOUT) { atomicOr(errFlag, 1u); ok = false; break; }
        } while ((uint32_t)(w0 >> 32) != (uint32_t)(m + 1) ||
                 (uint32_t)(w1 >> 32) != (uint32_t)(m + 1));
        if (ok) localXor ^= (w0 & 0xffffffffull) | ((w1 & 0xffffffffull) << 32);
      }
      __syncthreads();
      if (tid == 0) SpStoreRelease64(&consB[i], m + 1);
    }
    else { // SW_LL64
      uint64_t const* const f = reinterpret_cast<uint64_t const*>(fifoB + (size_t)i * slotBytes);
      for (size_t line = tid; line < linesPerMsg; line += nt) {
        uint64_t const* const dd = f + line * 8;
        unsigned long long spins = 0; bool ok = true;
        while (SwPoll64(&dd[7]) != (uint64_t)(m + 1)) {
          if (++spins > SW_SPIN_TIMEOUT) { atomicOr(errFlag, 1u); ok = false; break; }
        }
        if (ok) {
          #pragma unroll
          for (int e = 0; e < 7; e++) localXor ^= dd[e];
        }
      }
      __syncthreads();
      if (tid == 0) SpStoreRelease64(&consB[i], m + 1);
    }
  }

  atomicXor(xorOut, localXor);
}

//======================================================================================
// Host driver
//======================================================================================
namespace
{
  char const* SwProtoName(int p)
  {
    switch (p) {
      case SW_RAW:         return "RAW";
      case SW_RAW_NOFENCE: return "RAW_NOFENCE";
      case SW_LL:          return "LL";
      case SW_LL64:        return "LL64";
      default:             return "?";
    }
  }

  int SwProtoFromStr(std::string s)
  {
    for (auto& c : s) c = toupper(c);
    if (s == "RAW")                        return SW_RAW;
    if (s == "RAW_NOFENCE" || s == "RAWNF")return SW_RAW_NOFENCE;
    if (s == "LL")                         return SW_LL;
    if (s == "LL64" || s == "LL128")       return SW_LL64;
    return -1;
  }

  struct SwGeometry
  {
    size_t msgElems;     // payload u64 elements per message (protocol-normalized)
    size_t linesPerMsg;  // LL/LL64 lines per message (0 for RAW)
    size_t slotBytes;    // wire bytes occupied by one message slot
    size_t payloadBytes; // msgElems * 8
  };

  SwGeometry SwComputeGeometry(int proto, size_t numBytes)
  {
    SwGeometry g{};
    size_t reqElems = numBytes / sizeof(uint64_t);
    if (reqElems == 0) reqElems = 1;

    if (proto == SW_RAW || proto == SW_RAW_NOFENCE) {
      g.msgElems    = reqElems;
      g.linesPerMsg = 0;
      g.slotBytes   = g.msgElems * sizeof(uint64_t);
    } else if (proto == SW_LL) {
      g.msgElems    = reqElems;
      g.linesPerMsg = reqElems;
      g.slotBytes   = g.linesPerMsg * 16;           // 8B payload + 8B flags per line
    } else { // SW_LL64
      g.linesPerMsg = std::max<size_t>(1, reqElems / 7);
      g.msgElems    = g.linesPerMsg * 7;
      g.slotBytes   = g.linesPerMsg * 64;           // 56B payload + 8B inline flag per line
    }
    g.payloadBytes = g.msgElems * sizeof(uint64_t);
    return g;
  }
}

int StreamWindowPreset(EnvVars&          ev,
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
  std::vector<std::string> protoStrs = EnvVars::GetEnvVarStrArray("PROTOCOL", {"RAW", "LL64"});
  int              srcGpu        = EnvVars::GetEnvVar     ("SRC_GPU"       ,             0);
  int              dstGpu        = EnvVars::GetEnvVar     ("DST_GPU"       ,             1);
  std::vector<int> numSesList    = EnvVars::GetEnvVarArray("NUM_SUB_EXECS" ,          {8});
  std::vector<int> blockSizes    = EnvVars::GetEnvVarArray("BLOCKSIZES"    ,        {256});
  std::vector<int> windowList    = EnvVars::GetEnvVarArray("WINDOWS"       ,
                                     {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024});
  int              numMessages   = EnvVars::GetEnvVar     ("NUM_MESSAGES"  ,         20000);
  int              numWarmups    = EnvVars::GetEnvVar     ("NUM_WARMUPS"   ,          2000);
  int              numIterations = EnvVars::GetEnvVar     ("NUM_ITERATIONS",             5);
  int              validate      = EnvVars::GetEnvVar     ("VALIDATE"      ,             1);
  int              syncAfterStore= EnvVars::GetEnvVar     ("SYNC_AFTER_STORE",           1);
  int              outputToCsv   = EnvVars::GetEnvVar     ("OUTPUT_TO_CSV" ,             0);
  int              showBorders   = EnvVars::GetEnvVar     ("SHOW_BORDERS"  ,             1);
  size_t           workingSet    = (size_t)EnvVars::GetEnvVar("WORKING_SET_MB",         64) * 1024 * 1024;
  size_t           srcCapBytes   = (size_t)EnvVars::GetEnvVar("SRC_CAP_MB"    ,        512) * 1024 * 1024;
  std::vector<std::string> sizeStrs = EnvVars::GetEnvVarStrArray("SIZES", {"4K"});

  // Parse protocols
  std::vector<int> protocols;
  for (auto const& s : protoStrs) {
    int p = SwProtoFromStr(s);
    if (p < 0) {
      Utils::Print("[ERROR] Unknown PROTOCOL '%s' (expected RAW, RAW_NOFENCE, LL, LL64)\n", s.c_str());
      return ERR_FATAL;
    }
    protocols.push_back(p);
  }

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
  if (sizeList.empty()) sizeList.push_back(4096);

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
  for (int w : windowList) {
    if (w <= 0) { Utils::Print("[ERROR] WINDOWS must be positive (got %d)\n", w); return ERR_FATAL; }
  }
  if (numMessages <= 0) { Utils::Print("[ERROR] NUM_MESSAGES must be positive\n"); return ERR_FATAL; }
  if (numWarmups  <  0) { Utils::Print("[ERROR] NUM_WARMUPS must be non-negative\n"); return ERR_FATAL; }
  if (numIterations <= 0) { Utils::Print("[ERROR] NUM_ITERATIONS must be positive\n"); return ERR_FATAL; }

  if (Utils::RankDoesOutput() && !ev.hideEnv) {
    if (!ev.outputToCsv) Utils::Print("[StreamWindow Related]\n");
    ev.Print("PROTOCOL"      , ev.GetStr(protoStrs).c_str()      , "Protocols (RAW, RAW_NOFENCE, LL, LL64)");
    ev.Print("SRC_GPU"       , srcGpu                            , "Producer GPU index");
    ev.Print("DST_GPU"       , dstGpu                            , "Consumer GPU index (holds ring + ready flags)");
    ev.Print("NUM_SUB_EXECS" , EnvVars::ToStr(numSesList).c_str(), "Threadblocks (independent ring pairs) per kernel");
    ev.Print("BLOCKSIZES"    , EnvVars::ToStr(blockSizes).c_str(), "Threadblock sizes to sweep (multiples of 64)");
    ev.Print("WINDOWS"       , EnvVars::ToStr(windowList).c_str(), "Ring window sizes (credit) to sweep");
    ev.Print("SIZES"         , ev.GetStr(sizeStrs).c_str()       , "Message sizes to sweep (ignored if bytes arg given)");
    ev.Print("NUM_MESSAGES"  , numMessages                       , "Timed messages per block (K, should be >> WINDOW)");
    ev.Print("SYNC_AFTER_STORE", syncAfterStore                  , "LL/LL64: post-store __syncthreads (1=on, 0=off)");
    ev.Print("NUM_WARMUPS"   , numWarmups                        , "Warmup messages per block (excluded from timing)");
    ev.Print("NUM_ITERATIONS", numIterations                     , "Timed relaunches per config (best rate reported)");
    ev.Print("VALIDATE"      , validate                          , "Validate consumed payload (running XOR)");
    ev.Print("WORKING_SET_MB", (int)(workingSet >> 20)           , "Source working-set target (avoid cache replay)");
    Utils::Print("\n");
  }

  // Enable peer access both directions
  {
    ErrResult e1 = TransferBench::EnablePeerAccess(srcGpu, dstGpu);
    if (e1.errType != ERR_NONE) { Utils::Print("[ERROR] %s\n", e1.errMsg.c_str()); return ERR_FATAL; }
    ErrResult e2 = TransferBench::EnablePeerAccess(dstGpu, srcGpu);
    if (e2.errType != ERR_NONE) { Utils::Print("[ERROR] %s\n", e2.errMsg.c_str()); return ERR_FATAL; }
  }

  // Producer wall-clock rate (cycles per millisecond)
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
  int const wallRateProd = getWallRate(srcGpu);

  // Streams
  hipStream_t streamProd, streamCons;
  HIP_CALL(hipSetDevice(srcGpu)); HIP_CALL(hipStreamCreate(&streamProd));
  HIP_CALL(hipSetDevice(dstGpu)); HIP_CALL(hipStreamCreate(&streamCons));

  // Timing atomics in pinned host memory closest to the producer GPU
  long long *tT0, *tInj, *tDel;
  if (Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&tT0)  ||
      Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&tInj) ||
      Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&tDel)) {
    Utils::Print("[ERROR] Unable to allocate pinned host timing memory\n");
    return ERR_FATAL;
  }

  struct SwRow { int proto; size_t bytes; int window; int se; int bs;
                 double injMps; double delMps; double gbps; bool valid; };
  std::vector<SwRow> rows;

  Utils::Print("Running StreamWindow (producer GPU %d -> consumer GPU %d): ", srcGpu, dstGpu);
  fflush(stdout);

  for (int proto : protocols) {
    for (size_t numBytes : sizeList) {
      SwGeometry g = SwComputeGeometry(proto, numBytes);
      for (int window : windowList) {
        for (int numSubExec : numSesList) {
          for (int blockSize : blockSizes) {
            Utils::Print("."); fflush(stdout);

            // Source working set: enough slots to exceed cache and avoid cache replay,
            // and at least window+1 so a slot is not re-read within one window.
            size_t srcSlots = std::max<size_t>((size_t)window + 1,
                                (workingSet + g.payloadBytes - 1) / std::max<size_t>(1, g.payloadBytes));
            size_t maxSlots = std::max<size_t>(1, srcCapBytes / std::max<size_t>(1, g.payloadBytes));
            srcSlots = std::min(srcSlots, std::max<size_t>((size_t)window + 1, maxSlots));
            if (srcSlots < 1) srcSlots = 1;

            size_t const N          = (size_t)numSubExec;
            size_t const srcElems   = srcSlots * g.msgElems;
            size_t const srcBytes   = srcElems * sizeof(uint64_t);
            size_t const fifoBytes  = N * (size_t)window * g.slotBytes;
            size_t const flagBytes  = N * (size_t)window * sizeof(uint64_t);

            // Allocation.  RAW/RAW_NOFENCE use a fine-grained ring (fence + release flag);
            // LL/LL64 use uncached (cache-bypassing, immediately fabric-visible) rings.
            MemType const fifoMem = (proto == SW_RAW || proto == SW_RAW_NOFENCE)
                                    ? MEM_GPU_FINE : MEM_GPU_UNCACHED;

            void *srcApp = nullptr, *fifo = nullptr, *readySeq = nullptr, *consumedSeq = nullptr;
            void *consumerReady = nullptr, *xorOut = nullptr, *errFlag = nullptr;
            if (TransferBench::AllocateMemory({MEM_GPU,      srcGpu, 0}, srcBytes,  &srcApp).errType        != ERR_NONE ||
                TransferBench::AllocateMemory({fifoMem,      dstGpu, 0}, fifoBytes, &fifo).errType          != ERR_NONE ||
                TransferBench::AllocateMemory({MEM_GPU_FINE, dstGpu, 0}, flagBytes, &readySeq).errType      != ERR_NONE ||
                TransferBench::AllocateMemory({MEM_GPU_FINE, srcGpu, 0}, flagBytes, &consumedSeq).errType   != ERR_NONE ||
                TransferBench::AllocateMemory({MEM_GPU_FINE, srcGpu, 0}, sizeof(uint32_t), &consumerReady).errType != ERR_NONE ||
                TransferBench::AllocateMemory({MEM_GPU_FINE, dstGpu, 0}, sizeof(uint64_t), &xorOut).errType != ERR_NONE ||
                TransferBench::AllocateMemory({MEM_GPU_FINE, dstGpu, 0}, sizeof(uint32_t), &errFlag).errType!= ERR_NONE) {
              Utils::Print("\n[ERROR] Allocation failed for proto %s size %lu window %d\n",
                           SwProtoName(proto), numBytes, window);
              return ERR_FATAL;
            }

            // Fill source with deterministic data; compute per-slot XOR for validation.
            std::vector<uint64_t> ref(srcElems);
            for (size_t k = 0; k < srcElems; k++) ref[k] = SpHash64(k);
            HIP_CALL(hipSetDevice(srcGpu));
            HIP_CALL(hipMemcpy(srcApp, ref.data(), srcBytes, hipMemcpyHostToDevice));

            // Expected XOR = XOR over every consumed word across all N block-pairs and all
            // (warmup+timed) messages.  Block b reads slot (m + b) % srcSlots, so we tally
            // per-slot read counts and XOR the per-slot XOR where the total count is odd.
            uint64_t const total = (uint64_t)numWarmups + (uint64_t)numMessages;
            std::vector<uint64_t> slotXor(srcSlots, 0);
            for (size_t sl = 0; sl < srcSlots; sl++) {
              uint64_t x = 0;
              for (size_t e = 0; e < g.msgElems; e++) x ^= ref[sl * g.msgElems + e];
              slotXor[sl] = x;
            }
            uint64_t expectedXor = 0;
            {
              uint64_t const full = total / srcSlots;   // each slot read `full` times per block
              uint64_t const rem  = total % srcSlots;   // plus a length-`rem` cyclic range per block
              std::vector<uint64_t> cnt(srcSlots, 0);
              for (size_t b = 0; b < N; b++) {
                size_t start = (size_t)(b % srcSlots);
                for (uint64_t k = 0; k < rem; k++) cnt[(start + k) % srcSlots]++;
              }
              for (size_t sl = 0; sl < srcSlots; sl++) {
                uint64_t c = full * (uint64_t)N + cnt[sl];
                if (c & 1ull) expectedXor ^= slotXor[sl];
              }
            }

            dim3 grid((unsigned)numSubExec, 1, 1);
            dim3 block((unsigned)blockSize, 1, 1);

            double bestInjMps = 0.0, bestDelMps = 0.0, bestGbps = 0.0;
            bool   allValid = true;

            for (int it = 0; it < numIterations; it++) {
              // Reset all coupling state so seq (starting at 1) is never pre-satisfied.
              HIP_CALL(hipSetDevice(dstGpu));
              HIP_CALL(hipMemset(fifo,     0, fifoBytes));
              HIP_CALL(hipMemset(readySeq, 0, flagBytes));
              HIP_CALL(hipMemset(xorOut,   0, sizeof(uint64_t)));
              HIP_CALL(hipMemset(errFlag,  0, sizeof(uint32_t)));
              HIP_CALL(hipSetDevice(srcGpu));
              HIP_CALL(hipMemset(consumedSeq,   0, flagBytes));
              HIP_CALL(hipMemset(consumerReady, 0, sizeof(uint32_t)));
              HIP_CALL(hipDeviceSynchronize());
              HIP_CALL(hipSetDevice(dstGpu)); HIP_CALL(hipDeviceSynchronize());

              *tT0 = std::numeric_limits<long long>::max();
              *tInj = 0; *tDel = 0;

              // Launch the consumer FIRST (async, no sync), then the producer (async).
              // Neither stream is synchronized until both kernels have been launched.
              HIP_CALL(hipSetDevice(dstGpu));
              #define SW_LAUNCH_CONS(P) SwConsumerKernel<P><<<grid, block, 0, streamCons>>>( \
                  (char const*)fifo, (uint64_t*)readySeq, (uint64_t*)consumedSeq,            \
                  (uint32_t*)consumerReady, (unsigned long long*)xorOut, (uint32_t*)errFlag, \
                  g.msgElems, g.linesPerMsg, g.slotBytes, window,                            \
                  (uint64_t)numWarmups, (uint64_t)numMessages)
              if      (proto == SW_RAW)         SW_LAUNCH_CONS(SW_RAW);
              else if (proto == SW_RAW_NOFENCE) SW_LAUNCH_CONS(SW_RAW_NOFENCE);
              else if (proto == SW_LL)          SW_LAUNCH_CONS(SW_LL);
              else                              SW_LAUNCH_CONS(SW_LL64);
              #undef SW_LAUNCH_CONS

              HIP_CALL(hipSetDevice(srcGpu));
              #define SW_LAUNCH_PROD(P) SwProducerKernel<P><<<grid, block, 0, streamProd>>>( \
                  (uint64_t const*)srcApp, (char*)fifo, (uint64_t*)readySeq,                 \
                  (uint64_t*)consumedSeq, (uint32_t const*)consumerReady,                    \
                  g.msgElems, g.linesPerMsg, g.slotBytes, window, srcSlots,                  \
                  (uint64_t)numWarmups, (uint64_t)numMessages, (uint32_t*)errFlag,           \
                  tT0, tInj, tDel, syncAfterStore)
              if      (proto == SW_RAW)         SW_LAUNCH_PROD(SW_RAW);
              else if (proto == SW_RAW_NOFENCE) SW_LAUNCH_PROD(SW_RAW_NOFENCE);
              else if (proto == SW_LL)          SW_LAUNCH_PROD(SW_LL);
              else                              SW_LAUNCH_PROD(SW_LL64);
              #undef SW_LAUNCH_PROD

              // Now (and only now) wait for both persistent kernels to finish.
              HIP_CALL(hipStreamSynchronize(streamProd));
              HIP_CALL(hipStreamSynchronize(streamCons));

              // Aggregate message count across the N independent block-pairs.
              double const K = (double)numMessages * (double)numSubExec;
              double injMs = (double)(*tInj - *tT0) / (double)wallRateProd;
              double delMs = (double)(*tDel - *tT0) / (double)wallRateProd;
              if (injMs > 0) {
                double injMps = K / (injMs * 1e3);                       // Mmsg/s
                double gbps   = (K * (double)g.payloadBytes) / (injMs / 1e3) / 1e9;
                bestInjMps = std::max(bestInjMps, injMps);
                bestGbps   = std::max(bestGbps,   gbps);
              }
              if (delMs > 0) bestDelMps = std::max(bestDelMps, K / (delMs * 1e3));

              // Validate: no stall/timeout flagged and consumed payload XOR matches.
              uint32_t hErr = 0; uint64_t hXor = 0;
              HIP_CALL(hipSetDevice(dstGpu));
              HIP_CALL(hipMemcpy(&hErr, errFlag, sizeof(uint32_t), hipMemcpyDeviceToHost));
              HIP_CALL(hipMemcpy(&hXor, xorOut,  sizeof(uint64_t), hipMemcpyDeviceToHost));
              if (hErr != 0) allValid = false;
              if (validate && hXor != expectedXor) allValid = false;
            }

            rows.push_back({proto, g.payloadBytes, window, numSubExec, blockSize,
                            bestInjMps, bestDelMps, bestGbps, allValid});

            TransferBench::DeallocateMemory(MEM_GPU,      srcApp,        srcBytes);
            TransferBench::DeallocateMemory(fifoMem,      fifo,          fifoBytes);
            TransferBench::DeallocateMemory(MEM_GPU_FINE, readySeq,      flagBytes);
            TransferBench::DeallocateMemory(MEM_GPU_FINE, consumedSeq,   flagBytes);
            TransferBench::DeallocateMemory(MEM_GPU_FINE, consumerReady, sizeof(uint32_t));
            TransferBench::DeallocateMemory(MEM_GPU_FINE, xorOut,        sizeof(uint64_t));
            TransferBench::DeallocateMemory(MEM_GPU_FINE, errFlag,       sizeof(uint32_t));
          }
        }
      }
    }
  }
  Utils::Print("\n"); fflush(stdout);

  // Results table
  int const numRows = 1 + (int)rows.size();
  int const numCols = 9;
  Utils::TableHelper table(numRows, numCols, 2);
  table.DrawRowBorder(0);
  table.DrawRowBorder(1);
  table.DrawRowBorder(numRows);
  table.DrawColBorder(0);
  table.DrawColBorder(numCols);

  table.Set(0, 0, " Proto ");
  table.Set(0, 1, " Bytes ");
  table.Set(0, 2, " Window ");
  table.Set(0, 3, " #SE ");
  table.Set(0, 4, " BlkSz ");
  table.Set(0, 5, " Inject(Mmsg/s) ");
  table.Set(0, 6, " Deliver(Mmsg/s) ");
  table.Set(0, 7, " Payload(GB/s) ");
  table.Set(0, 8, " Valid ");

  int r = 1;
  for (auto const& row : rows) {
    table.Set(r, 0, " %s ", SwProtoName(row.proto));
    table.Set(r, 1, " %lu ", row.bytes);
    table.Set(r, 2, " %d ", row.window);
    table.Set(r, 3, " %d ", row.se);
    table.Set(r, 4, " %d ", row.bs);
    table.Set(r, 5, " %10.4f ", row.injMps);
    table.Set(r, 6, " %10.4f ", row.delMps);
    table.Set(r, 7, " %8.2f ", row.gbps);
    table.Set(r, 8, " %s ", row.valid ? "PASS" : "FAIL");
    r++;
  }
  table.PrintTable(outputToCsv, showBorders);

  // Cleanup
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, tT0,  sizeof(int64_t));
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, tInj, sizeof(int64_t));
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, tDel, sizeof(int64_t));
  HIP_CALL(hipSetDevice(srcGpu)); HIP_CALL(hipStreamDestroy(streamProd));
  HIP_CALL(hipSetDevice(dstGpu)); HIP_CALL(hipStreamDestroy(streamCons));

  return ERR_NONE;
}

#if defined(__NVCC__)
#undef hipSetDevice
#undef hipStream_t
#undef hipStreamCreate
#undef hipStreamDestroy
#undef hipStreamSynchronize
#endif
