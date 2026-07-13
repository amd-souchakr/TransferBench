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
Run an eight-GPU all-to-all with one GPU-initiated SDMA transfer per directed edge using:

```bash
NUM_GPU_DEVICES=8 USE_DMA_EXEC=3 NUM_SUB_EXEC=1 \
GPU_MAX_HW_QUEUES=8 MEM_TYPE=0 \
./build-gisdma/TransferBench a2a 1G
```

See [the GPU-initiated SDMA study](studies/gpu_initiated_sdma/README.md) for implementation,
completion, and performance guidance, and [the CPU-DMA/BMA study](studies/dma_bma/README.md)
for the corresponding host-initiated DMA analysis.

> [!NOTE]
> The published documentation is available at [TransferBench](https://rocm.docs.amd.com/projects/TransferBench/en/latest/index.html) in an organized, easy-to-read format, with search and a table of contents. The documentation source files reside in the `TransferBench/docs` folder of this repository. As with all ROCm projects, the documentation is open source. For more information on contributing to the documentation, see [Contribute to ROCm documentation](https://rocm.docs.amd.com/en/latest/contribute/contributing.html).
