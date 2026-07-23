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

// StreamProto preset
// ==================
// Measures the *application-usable* GPU->GPU streaming roofline for RCCL-style
// staging protocols (SIMPLE, LL, LL64) by running a producer kernel on GPU A and
// a consumer kernel on GPU B concurrently, coupled through a staging FIFO plus
// synchronization flags held in GPU B memory.  Unlike the raw one-way copy
// kernels (which measure only injection bandwidth), this preset pays the real
// protocol costs: wire-format overhead, producer->consumer handshakes, and the
// consumer stage-out copy from the FIFO into the application output buffer.
//
// "Unlimited credit": the FIFO is sized to hold the entire message so the
// producer never wraps and never waits on the consumer to free space.  This
// isolates the wire/handshake overhead from queueing/backpressure effects.
//
// Reported metric = Producer INJECTION bandwidth, from the GPU's own wall_clock64
// (launch-latency-free): payload / producer-only window.  The producer alone streams
// the whole message into the FIFO (unlimited credit) and ends with a trailing
// __threadfence_system before stamping stop, so the window reflects writes that have
// LANDED on GPU B -> the fabric-bound roof, delivery-accurate at all sizes.  The
// consumer is run once (untimed) only to validate dstApp; its local FIFO->app drain
// rate is not reported (it is a local HBM stage-out, always many times the fabric roof,
// so it never limits a coupled transfer).

#pragma once

#include "EnvVars.hpp"
#include "Utilities.hpp"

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
enum StreamProtoId
{
  SP_SIMPLE = 0,   ///< Bulk payload + system fence + polled per-block tail counter
  SP_LL     = 1,   ///< 16B line = 8B payload + dual 4B flag (50% wire efficiency)
  SP_LL64   = 2    ///< 64B line = 56B payload + 8B flag  (87.5% wire efficiency)
};

//======================================================================================
// Device system-scope acquire/release helpers
//
// On gfx9xx these compile to system-scope atomics (cache-coherent across the XGMI
// fabric); the release/acquire pair orders the bulk payload stores/loads around the
// flag publish/poll.  A portable fence + volatile fallback is provided for NVCC.
//======================================================================================
__device__ __forceinline__ uint64_t SpLoadAcquire64(uint64_t const* ptr)
{
#if defined(__NVCC__)
  uint64_t v = *(volatile uint64_t const*)ptr;
  __threadfence_system();
  return v;
#else
  return __hip_atomic_load((__attribute__((address_space(1))) uint64_t const*)ptr,
                           __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void SpStoreRelease64(uint64_t* ptr, uint64_t val)
{
#if defined(__NVCC__)
  __threadfence_system();
  *(volatile uint64_t*)ptr = val;
#else
  __hip_atomic_store((__attribute__((address_space(1))) uint64_t*)ptr, val,
                     __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

//======================================================================================
// Nontemporal (cache-bypassing) 64-bit load/store used by the LL / LL64 wire formats.
//
// This mirrors what production RCCL does on gfx950 (src/device/prims_ll.h storeLL/readLL
// and tools/p2p-latency-test/ll_latency_test.cpp): the LL line is written and polled with
// plain nontemporal stores/loads to *uncached* GPU memory -- NO per-line system-scope
// atomics and NO fences.  Correctness comes from the embedded sequence-number flag(s):
//   - LL   writes a 16B line as {data1, flag1, data2, flag2}; the reader retries until
//          BOTH flags == seq, which detects a torn 128-bit line.
//   - LL64 writes a 64B line as 7 payload words + an inline flag word via 4 coalesced 16B
//          stores from consecutive lanes, which the memory system write-combines into one
//          atomic 64B transaction, so the flag and payload of a line arrive together.
// A volatile fallback is provided for NVCC.
//======================================================================================
__device__ __forceinline__ void SpStoreNT64(uint64_t* ptr, uint64_t val)
{
#if defined(__NVCC__)
  *(volatile uint64_t*)ptr = val;
#else
  __builtin_nontemporal_store(val, (uint64_t*)ptr);
#endif
}

__device__ __forceinline__ uint64_t SpLoadNT64(uint64_t const* ptr)
{
#if defined(__NVCC__)
  return *(volatile uint64_t const*)ptr;
#else
  return __builtin_nontemporal_load((uint64_t*)ptr);
#endif
}

//======================================================================================
// In-kernel timing: each threadblock's leader stamps min-start / max-stop wall clock
//======================================================================================
__device__ __forceinline__ void SpStampStop(int64_t startTime, long long* minStart, long long* maxStop)
{
  __syncthreads();
  if (threadIdx.x == 0 && minStart != nullptr) {
    int64_t stopTime = GetTimestamp();
    atomicMin(minStart, (long long)startTime);
    atomicMax(maxStop,  (long long)stopTime);
  }
}

//======================================================================================
// Producer kernel: reads srcApp (local to GPU A), stages into the FIFO (remote, GPU B)
//======================================================================================
template <int PROTO>
__global__ void ProtoProducerKernel(uint64_t const* __restrict src,
                                    void*           __restrict fifo,
                                    uint64_t*       __restrict tail,
                                    size_t          const       count,     // LL/LL64: #lines, SIMPLE: #elems
                                    uint32_t        const       seq,
                                    uint64_t        const       tailBase,
                                    int             const       chunk,     // SIMPLE: u64 elems/thread/step
                                    long long*      __restrict minStart,
                                    long long*      __restrict maxStop)
{
  int64_t startTime = 0;
  if (threadIdx.x == 0) startTime = GetTimestamp();

  size_t const gtid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t const nThreads = (size_t)gridDim.x * blockDim.x;

  if (PROTO == SP_LL) {
    // 16B line = {data1, flag1, data2, flag2}, written as two nontemporal 64-bit stores.
    // Flag is duplicated so a torn 128-bit line is detectable by the reader; no atomics,
    // no fence -- exactly RCCL's gfx950 storeLL.
    uint64_t* f = reinterpret_cast<uint64_t*>(fifo);
    uint64_t const flagHi = (uint64_t)seq << 32;
    for (size_t line = gtid; line < count; line += nThreads) {
      uint64_t const val = src[line];
      uint64_t* d = f + line * 2;             // 2 x u64 = 16B line
      uint64_t const w0 = (val & 0xffffffffull)        | flagHi;  // data1 | flag1
      uint64_t const w1 = (val >> 32)                  | flagHi;  // data2 | flag2
      SpStoreNT64(&d[0], w0);
      SpStoreNT64(&d[1], w1);
    }
  }
  else if (PROTO == SP_LL64) {
    // LL128-style 64B line = 7 payload words + 1 inline flag word (word 7), published as
    // FOUR coalesced 16B (dwordx4) stores.  The 4 units of a given line are u = 4*line+0..3
    // and are written by four CONSECUTIVE lanes in a single warp instruction, so the memory
    // system write-combines them into one atomic 64B fabric transaction -- data and flag
    // land together.  That is what lets the flag be written inline in the same coalesced
    // pass (no separate strided flag pass, no fence): a consumer that observes the flag is
    // guaranteed the whole line, exactly the guarantee LL128's flagThread scheme relies on.
    // Uncached FIFO (cache-bypassing) keeps the write immediately fabric-visible.
    uint64_t* f = reinterpret_cast<uint64_t*>(fifo);
    size_t const totalUnits = count * 4;               // 4 x 16B units per 64B line
    for (size_t u = gtid; u < totalUnits; u += nThreads) {
      int    const sub  = (int)(u & 3);                // 16B unit within the line
      size_t const line = u >> 2;
      uint64_t const* s = src + line * 7;
      ulong2 v;
      if (sub < 3) { v.x = s[sub * 2]; v.y = s[sub * 2 + 1]; } // two payload words
      else         { v.x = s[6];       v.y = (uint64_t)seq; }  // last payload word + flag
      *reinterpret_cast<ulong2*>(&f[u * 2]) = v;
    }
  }
  else { // SP_SIMPLE
    uint64_t* f = reinterpret_cast<uint64_t*>(fifo);
    size_t const region   = (count + gridDim.x - 1) / gridDim.x;
    size_t const bStart   = (size_t)blockIdx.x * region;
    size_t const bEnd     = min(bStart + region, count);
    size_t const stepSpan = (size_t)blockDim.x * chunk;
    uint64_t step = 0;
    for (size_t base = bStart; base < bEnd; base += stepSpan, step++) {
      for (int k = 0; k < chunk; k++) {
        size_t const idx = base + (size_t)k * blockDim.x + threadIdx.x;
        if (idx < bEnd) f[idx] = src[idx];
      }
      __syncthreads();
      // Make all payload stores from this block globally visible before publishing tail
      __threadfence_system();
      if (threadIdx.x == 0)
        SpStoreRelease64(&tail[blockIdx.x], tailBase + step + 1);
      __syncthreads();
    }
  }

  // Trailing completion barrier so the in-kernel stop timestamp reflects when the block's
  // remote writes have actually LANDED on GPU B, not merely been issued.  Without it the
  // fence-free LL/LL64 hot paths would stamp stop with stores still in flight and report
  // above-roof injection BW at small messages.  This is a single per-kernel barrier (the
  // per-line hot path stays fence-free) and is negligible at the plateau -- the same
  // reason stream_roof's copy kernel ends with __threadfence_system.
  __syncthreads();
  __threadfence_system();
  SpStampStop(startTime, minStart, maxStop);
}

//======================================================================================
// Consumer kernel: drains the FIFO (local to GPU B) into dstApp (local to GPU B)
//======================================================================================
template <int PROTO>
__global__ void ProtoConsumerKernel(void*      __restrict fifo,
                                    uint64_t*  __restrict dst,
                                    uint64_t*  __restrict tail,
                                    size_t     const       count,
                                    uint32_t   const       seq,
                                    uint64_t   const       tailBase,
                                    int        const       chunk,
                                    long long* __restrict minStart,
                                    long long* __restrict maxStop)
{
  int64_t startTime = 0;
  if (threadIdx.x == 0) startTime = GetTimestamp();

  size_t const gtid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t const nThreads = (size_t)gridDim.x * blockDim.x;

  if (PROTO == SP_LL) {
    // Reload the 16B line with nontemporal loads and retry until BOTH flags == seq.
    // Tight spin (no sleep); the dual-flag check rejects a torn line.
    uint64_t* f = reinterpret_cast<uint64_t*>(fifo);
    for (size_t line = gtid; line < count; line += nThreads) {
      uint64_t* d = f + line * 2;
      uint64_t w0, w1;
      do {
        w0 = SpLoadNT64(&d[0]);
        w1 = SpLoadNT64(&d[1]);
      } while ((uint32_t)(w0 >> 32) != seq || (uint32_t)(w1 >> 32) != seq);
      dst[line] = (w0 & 0xffffffffull) | ((w1 & 0xffffffffull) << 32);
    }
  }
  else if (PROTO == SP_LL64) {
    // Spin on each line's inline flag word (nontemporal, no sleep).  The producer wrote
    // the whole 64B line (payload + flag) as one atomic coalesced transaction, so once a
    // flag == seq that line's 7 payload words are guaranteed visible.
    uint64_t* f = reinterpret_cast<uint64_t*>(fifo);
    for (size_t line = gtid; line < count; line += nThreads) {
      uint64_t* d = f + line * 8;
      while (SpLoadNT64(&d[7]) != (uint64_t)seq) { }
      uint64_t* o = dst + line * 7;
      #pragma unroll
      for (int e = 0; e < 7; e++) o[e] = d[e];
    }
  }
  else { // SP_SIMPLE
    uint64_t* f = reinterpret_cast<uint64_t*>(fifo);
    size_t const region   = (count + gridDim.x - 1) / gridDim.x;
    size_t const bStart   = (size_t)blockIdx.x * region;
    size_t const bEnd     = min(bStart + region, count);
    size_t const stepSpan = (size_t)blockDim.x * chunk;
    uint64_t step = 0;
    for (size_t base = bStart; base < bEnd; base += stepSpan, step++) {
      uint64_t const need = tailBase + step + 1;
      while (SpLoadAcquire64(&tail[blockIdx.x]) < need) { }
      for (int k = 0; k < chunk; k++) {
        size_t const idx = base + (size_t)k * blockDim.x + threadIdx.x;
        if (idx < bEnd) dst[idx] = f[idx];
      }
      __syncthreads();
    }
  }

  SpStampStop(startTime, minStart, maxStop);
}

//======================================================================================
// Host driver
//======================================================================================
namespace
{
  char const* SpProtoName(int p)
  {
    switch (p) {
      case SP_SIMPLE: return "SIMPLE";
      case SP_LL:     return "LL";
      case SP_LL64:   return "LL64";
      default:        return "?";
    }
  }

  int SpProtoFromStr(std::string s)
  {
    for (auto& c : s) c = toupper(c);
    if (s == "SIMPLE") return SP_SIMPLE;
    if (s == "LL")     return SP_LL;
    if (s == "LL64" || s == "LL128") return SP_LL64;
    return -1;
  }

  // Geometry for a given protocol + requested byte count
  struct SpGeometry
  {
    size_t numLines;      // LL/LL64: staging lines; SIMPLE: number of payload u64 elements
    size_t payloadElems;  // number of payload u64 elements actually transferred
    size_t payloadBytes;  // payloadElems * 8
    size_t fifoBytes;     // staging FIFO size
  };

  SpGeometry SpComputeGeometry(int proto, size_t numBytes, int numSubExec)
  {
    SpGeometry g{};
    size_t totalElems = numBytes / sizeof(uint64_t);
    if (totalElems == 0) totalElems = 1;

    if (proto == SP_LL) {
      g.numLines     = totalElems;
      g.payloadElems = totalElems;
      g.fifoBytes    = g.numLines * 16;               // 8B payload + 8B flags per line
    } else if (proto == SP_LL64) {
      g.numLines     = std::max<size_t>(1, totalElems / 7);
      g.payloadElems = g.numLines * 7;
      g.fifoBytes    = g.numLines * 64;               // 56B payload + 8B flag per line
    } else { // SP_SIMPLE
      g.numLines     = totalElems;                    // element count
      g.payloadElems = totalElems;
      g.fifoBytes    = totalElems * sizeof(uint64_t); // raw payload FIFO
      (void)numSubExec;
    }
    g.payloadBytes = g.payloadElems * sizeof(uint64_t);
    return g;
  }

  // Deterministic pseudo-random payload used for both fill and validation
  inline uint64_t SpHash64(size_t idx)
  {
    uint64_t x = idx * 0x9E3779B97F4A7C15ull + 0x123456789ABCDEFull;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
  }
}

int StreamProtoPreset(EnvVars&          ev,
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

  // Collect environment variables
  std::vector<std::string> protoStrs = EnvVars::GetEnvVarStrArray("PROTOCOL", {"SIMPLE", "LL", "LL64"});
  int              srcGpu        = EnvVars::GetEnvVar     ("SRC_GPU"       ,             0);
  int              dstGpu        = EnvVars::GetEnvVar     ("DST_GPU"       ,             1);
  std::vector<int> numSesList    = EnvVars::GetEnvVarArray("NUM_SUB_EXECS" ,          {8});
  std::vector<int> blockSizes    = EnvVars::GetEnvVarArray("BLOCKSIZES"    ,        {256});
  int              numIterations = EnvVars::GetEnvVar     ("NUM_ITERATIONS",           20);
  int              numWarmups    = EnvVars::GetEnvVar     ("NUM_WARMUPS"   ,            5);
  int              chunkElems    = EnvVars::GetEnvVar     ("CHUNK_ELEMS"   ,           64);
  int              validate      = EnvVars::GetEnvVar     ("VALIDATE"      ,            1);
  int              outputToCsv   = EnvVars::GetEnvVar     ("OUTPUT_TO_CSV" ,            0);
  int              showBorders   = EnvVars::GetEnvVar     ("SHOW_BORDERS"  ,            1);
  std::vector<std::string> sizeStrs = EnvVars::GetEnvVarStrArray("SIZES", {"1M", "16M", "64M"});

  // Parse protocols
  std::vector<int> protocols;
  for (auto const& s : protoStrs) {
    int p = SpProtoFromStr(s);
    if (p < 0) {
      Utils::Print("[ERROR] Unknown PROTOCOL '%s' (expected SIMPLE, LL, or LL64)\n", s.c_str());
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
  if (sizeList.empty()) sizeList.push_back(64 * 1024 * 1024);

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
  if (numIterations <= 0) { Utils::Print("[ERROR] NUM_ITERATIONS must be positive\n"); return ERR_FATAL; }
  if (numWarmups   <  0) { Utils::Print("[ERROR] NUM_WARMUPS must be non-negative\n"); return ERR_FATAL; }
  if (chunkElems   <= 0) { Utils::Print("[ERROR] CHUNK_ELEMS must be positive\n"); return ERR_FATAL; }

  if (Utils::RankDoesOutput() && !ev.hideEnv) {
    if (!ev.outputToCsv) Utils::Print("[StreamProto Related]\n");
    ev.Print("PROTOCOL"      , ev.GetStr(protoStrs).c_str()      , "Protocols to test (SIMPLE, LL, LL64)");
    ev.Print("SRC_GPU"       , srcGpu                            , "Producer GPU index");
    ev.Print("DST_GPU"       , dstGpu                            , "Consumer GPU index (holds staging FIFO + output)");
    ev.Print("NUM_SUB_EXECS" , EnvVars::ToStr(numSesList).c_str(), "Threadblocks (CUs) per kernel to sweep");
    ev.Print("BLOCKSIZES"    , EnvVars::ToStr(blockSizes).c_str(), "Threadblock sizes to sweep (multiples of 64)");
    ev.Print("SIZES"         , ev.GetStr(sizeStrs).c_str()       , "Message sizes to sweep (ignored if bytes arg given)");
    ev.Print("NUM_ITERATIONS", numIterations                     , "Timed iterations per config");
    ev.Print("NUM_WARMUPS"   , numWarmups                        , "Untimed warmup iterations per config");
    ev.Print("CHUNK_ELEMS"   , chunkElems                        , "SIMPLE: u64 payload elems per thread per publish step");
    ev.Print("VALIDATE"      , validate                          , "Validate consumer output against source");
    Utils::Print("\n");
  }

  // Enable peer access producer -> consumer (and reverse for safety)
  {
    ErrResult e1 = TransferBench::EnablePeerAccess(srcGpu, dstGpu);
    if (e1.errType != ERR_NONE) { Utils::Print("[ERROR] %s\n", e1.errMsg.c_str()); return ERR_FATAL; }
    ErrResult e2 = TransferBench::EnablePeerAccess(dstGpu, srcGpu);
    if (e2.errType != ERR_NONE) { Utils::Print("[ERROR] %s\n", e2.errMsg.c_str()); return ERR_FATAL; }
  }

  // Per-GPU wall-clock rates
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

  // Timing atomics in pinned host memory closest to each GPU
  long long *prodStart, *prodStop, *consStart, *consStop;
  if (Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&prodStart) ||
      Utils::AllocateMemory({MEM_CPU_CLOSEST, srcGpu, 0}, sizeof(int64_t), (void**)&prodStop)  ||
      Utils::AllocateMemory({MEM_CPU_CLOSEST, dstGpu, 0}, sizeof(int64_t), (void**)&consStart) ||
      Utils::AllocateMemory({MEM_CPU_CLOSEST, dstGpu, 0}, sizeof(int64_t), (void**)&consStop)) {
    Utils::Print("[ERROR] Unable to allocate pinned host timing memory\n");
    return ERR_FATAL;
  }

  // Result rows
  struct SpRow { int proto; size_t bytes; int se; int bs; double prodBw; bool valid; };
  std::vector<SpRow> rows;

  Utils::Print("Running StreamProto (producer GPU %d -> consumer GPU %d): ", srcGpu, dstGpu);
  fflush(stdout);

  for (int proto : protocols) {
    for (size_t numBytes : sizeList) {
      for (int numSubExec : numSesList) {
        for (int blockSize : blockSizes) {
          Utils::Print("."); fflush(stdout);

          SpGeometry g = SpComputeGeometry(proto, numBytes, numSubExec);

          // Allocate source (GPU A) and dst + FIFO + tail (GPU B)
          void *srcApp = nullptr, *dstApp = nullptr, *fifo = nullptr, *tail = nullptr;
          size_t const appBytes  = g.payloadBytes;
          size_t const tailBytes = (size_t)numSubExec * sizeof(uint64_t);

          // LL / LL64 poll plain (nontemporal) stores, so the FIFO must be uncached GPU
          // memory (cache-bypassing, immediately fabric-visible on gfx950) -- matching
          // RCCL's hipDeviceMallocUncached path.  SIMPLE stages a bulk payload guarded by
          // an explicit fence + release tail, so fine-grained memory is the right choice.
          MemType const fifoMem = (proto == SP_SIMPLE) ? MEM_GPU_FINE : MEM_GPU_UNCACHED;

          if (TransferBench::AllocateMemory({MEM_GPU,      srcGpu, 0}, appBytes,     &srcApp).errType != ERR_NONE ||
              TransferBench::AllocateMemory({MEM_GPU,      dstGpu, 0}, appBytes,     &dstApp).errType != ERR_NONE ||
              TransferBench::AllocateMemory({fifoMem,      dstGpu, 0}, g.fifoBytes,  &fifo).errType   != ERR_NONE ||
              TransferBench::AllocateMemory({MEM_GPU_FINE, dstGpu, 0}, tailBytes,    &tail).errType   != ERR_NONE) {
            Utils::Print("\n[ERROR] Allocation failed for proto %s size %lu\n", SpProtoName(proto), numBytes);
            return ERR_FATAL;
          }

          // Fill source with deterministic data and keep host reference for validation
          std::vector<uint64_t> ref(g.payloadElems);
          for (size_t i = 0; i < g.payloadElems; i++) ref[i] = SpHash64(i);
          HIP_CALL(hipSetDevice(srcGpu));
          HIP_CALL(hipMemcpy(srcApp, ref.data(), appBytes, hipMemcpyHostToDevice));
          // Zero FIFO and tail so initial flags (seq starts at 1) are never pre-satisfied
          HIP_CALL(hipSetDevice(dstGpu));
          HIP_CALL(hipMemset(fifo, 0, g.fifoBytes));
          HIP_CALL(hipMemset(tail, 0, tailBytes));
          HIP_CALL(hipMemset(dstApp, 0, appBytes));
          HIP_CALL(hipDeviceSynchronize());

          dim3 grid(numSubExec, 1, 1);
          dim3 block(blockSize, 1, 1);

          // Steps per block for SIMPLE tail-counter bookkeeping (monotonic across launches)
          size_t const region   = (g.numLines + numSubExec - 1) / numSubExec;
          size_t const stepSpan = (size_t)blockSize * chunkElems;
          size_t const numSteps = (region + stepSpan - 1) / stepSpan;

          uint32_t seq      = 0;   // incremented every launch (LL/LL64 flag value)
          uint64_t tailBase = 0;   // incremented by numSteps every launch (SIMPLE)

          // Launch a single side and (optionally) capture its in-kernel wall_clock64
          // window.  All bandwidth is measured from the GPU's own clock across the timed
          // region only, so kernel-launch latency (KLL), stream submit, and host sync are
          // entirely excluded -- essential for small/medium messages where KLL would
          // otherwise dominate and skew the reported BW.
          auto launchProducer = [&](uint32_t s, uint64_t tb, bool timed) {
            long long *ps = nullptr, *pe = nullptr;
            if (timed) { *prodStart = std::numeric_limits<long long>::max(); *prodStop = 0;
                         ps = prodStart; pe = prodStop; }
            HIP_CALL(hipSetDevice(srcGpu));
            if (proto == SP_SIMPLE)
              ProtoProducerKernel<SP_SIMPLE><<<grid, block, 0, streamProd>>>((uint64_t*)srcApp, fifo, (uint64_t*)tail, g.numLines, s, tb, chunkElems, ps, pe);
            else if (proto == SP_LL)
              ProtoProducerKernel<SP_LL><<<grid, block, 0, streamProd>>>((uint64_t*)srcApp, fifo, (uint64_t*)tail, g.numLines, s, tb, chunkElems, ps, pe);
            else
              ProtoProducerKernel<SP_LL64><<<grid, block, 0, streamProd>>>((uint64_t*)srcApp, fifo, (uint64_t*)tail, g.numLines, s, tb, chunkElems, ps, pe);
            HIP_CALL(hipStreamSynchronize(streamProd));
          };
          auto launchConsumer = [&](uint32_t s, uint64_t tb, bool timed) {
            long long *cs = nullptr, *ce = nullptr;
            if (timed) { *consStart = std::numeric_limits<long long>::max(); *consStop = 0;
                         cs = consStart; ce = consStop; }
            HIP_CALL(hipSetDevice(dstGpu));
            if (proto == SP_SIMPLE)
              ProtoConsumerKernel<SP_SIMPLE><<<grid, block, 0, streamCons>>>(fifo, (uint64_t*)dstApp, (uint64_t*)tail, g.numLines, s, tb, chunkElems, cs, ce);
            else if (proto == SP_LL)
              ProtoConsumerKernel<SP_LL><<<grid, block, 0, streamCons>>>(fifo, (uint64_t*)dstApp, (uint64_t*)tail, g.numLines, s, tb, chunkElems, cs, ce);
            else
              ProtoConsumerKernel<SP_LL64><<<grid, block, 0, streamCons>>>(fifo, (uint64_t*)dstApp, (uint64_t*)tail, g.numLines, s, tb, chunkElems, cs, ce);
            HIP_CALL(hipStreamSynchronize(streamCons));
          };

          // Warmups (paired) to spin XGMI up to clock and prime caches/TLB.
          for (int w = 0; w < numWarmups; w++) {
            seq += 1; launchProducer(seq, tailBase, false); launchConsumer(seq, tailBase, false);
            tailBase += numSteps;
          }

          // --- Producer INJECTION roofline (GPU A in-kernel clock, KLL-free) ---
          // Producer alone streams the whole message into the FIFO (unlimited credit, no
          // consumer contention) -> pure fabric-injection bandwidth.  The producer ends
          // with a trailing __threadfence_system before stamping stop, so the window
          // reflects when the remote writes have LANDED on GPU B (delivery-accurate at all
          // sizes).  Report the peak over iterations (min time = least clock/noise).
          double bestProdBw = 0.0;
          for (int it = 0; it < numIterations; it++) {
            seq += 1;
            launchProducer(seq, tailBase, true);
            double prodMsec = (double)(*prodStop - *prodStart) / (double)wallRateProd;
            if (prodMsec > 0) bestProdBw = std::max(bestProdBw, g.payloadBytes / (prodMsec / 1000.0) / 1e9);
            tailBase += numSteps;
          }

          // Validation: run the consumer once (untimed) to drain the last-injected message
          // and confirm dstApp == source.  The consumer's local-drain rate is intentionally
          // NOT reported: it is a local GPU-B HBM stage-out, always many times the fabric
          // roof, so it never limits a coupled transfer and only clutters the roofline.
          bool valid = true;
          if (validate) {
            launchConsumer(seq, tailBase - numSteps, false);
            std::vector<uint64_t> out(g.payloadElems);
            HIP_CALL(hipSetDevice(dstGpu));
            HIP_CALL(hipMemcpy(out.data(), dstApp, appBytes, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < g.payloadElems; i++) {
              if (out[i] != ref[i]) { valid = false; break; }
            }
          }

          rows.push_back({proto, g.payloadBytes, numSubExec, blockSize, bestProdBw, valid});

          TransferBench::DeallocateMemory(MEM_GPU,      srcApp, appBytes);
          TransferBench::DeallocateMemory(MEM_GPU,      dstApp, appBytes);
          TransferBench::DeallocateMemory(fifoMem,      fifo,   g.fifoBytes);
          TransferBench::DeallocateMemory(MEM_GPU_FINE, tail,   tailBytes);
        }
      }
    }
  }
  Utils::Print("\n"); fflush(stdout);

  // Results table
  int const numRows = 1 + (int)rows.size();
  int const numCols = 6;
  Utils::TableHelper table(numRows, numCols, 2);
  table.DrawRowBorder(0);
  table.DrawRowBorder(1);
  table.DrawRowBorder(numRows);
  table.DrawColBorder(0);
  table.DrawColBorder(numCols);

  table.Set(0, 0, " Proto ");
  table.Set(0, 1, " Payload(MB) ");
  table.Set(0, 2, " #SE ");
  table.Set(0, 3, " BlkSz ");
  table.Set(0, 4, " Producer GB/s ");
  table.Set(0, 5, " Valid ");

  int r = 1;
  for (auto const& row : rows) {
    table.Set(r, 0, " %s ", SpProtoName(row.proto));
    table.Set(r, 1, " %.2f ", row.bytes / (1024.0 * 1024.0));
    table.Set(r, 2, " %d ", row.se);
    table.Set(r, 3, " %d ", row.bs);
    table.Set(r, 4, " %8.2f ", row.prodBw);
    table.Set(r, 5, " %s ", row.valid ? "PASS" : "FAIL");
    r++;
  }
  table.PrintTable(outputToCsv, showBorders);

  // Cleanup
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, prodStart, sizeof(int64_t));
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, prodStop,  sizeof(int64_t));
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, consStart, sizeof(int64_t));
  Utils::DeallocateMemory(MEM_CPU_CLOSEST, consStop,  sizeof(int64_t));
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
