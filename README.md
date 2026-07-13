# TransferBench

TransferBench is a utility for benchmarking simultaneous copies between user-specified
CPU and GPU memory locations using CPUs/GPU kernels/DMA engines/NIC devices.

## Experimental GPU-initiated SDMA executor

On supported AMD systems, build the optional Anvil/KFD GPU-initiated SDMA executor with:

```bash
cmake -S . -B build-gisdma \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LOCAL_GPU_TARGET_ONLY=ON \
  -DENABLE_ANVIL_EXEC=ON
cmake --build build-gisdma -j
```

This requires the ROCm `hsakmt` headers and library plus `libdrm_amdgpu` and `libdrm`.
Run an eight-GPU all-to-all with one CTA per source GPU (seven SDMA work items per CTA) using:

```bash
NUM_GPU_DEVICES=8 USE_DMA_EXEC=3 NUM_SUB_EXEC=1 \
ANVIL_LAUNCH_MODE=cta GPU_MAX_HW_QUEUES=8 MEM_TYPE=0 \
./build-gisdma/TransferBench a2a 1G
```

`ANVIL_LAUNCH_MODE=edge` remains the compatibility default. The guarded study runner can print
or execute adaptive one-to-one, bidirectional, broadcast, and all-to-all size sweeps:

```bash
./studies/gpu_initiated_sdma/run_cta_sweep.sh --plan --profile full
./studies/gpu_initiated_sdma/run_cta_sweep.sh --execute --profile full
```

Execution is intentionally restricted to a local node with exactly eight visible `gfx942` GPU
agents. It does not support or characterize a switched `gfx1250` fabric.

See [the GPU-initiated SDMA study](studies/gpu_initiated_sdma/README.md) for implementation,
completion, and performance guidance, [the CTA sweep results](studies/gpu_initiated_sdma/CTA_RESULTS.md)
for the current measurements, and [the CPU-DMA/BMA study](studies/dma_bma/README.md)
for the corresponding host-initiated DMA analysis.

> [!NOTE]
> The published documentation is available at [TransferBench](https://rocm.docs.amd.com/projects/TransferBench/en/latest/index.html) in an organized, easy-to-read format, with search and a table of contents. The documentation source files reside in the `TransferBench/docs` folder of this repository. As with all ROCm projects, the documentation is open source. For more information on contributing to the documentation, see [Contribute to ROCm documentation](https://rocm.docs.amd.com/en/latest/contribute/contributing.html).
