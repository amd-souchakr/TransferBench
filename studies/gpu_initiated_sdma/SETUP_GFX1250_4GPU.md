# Four-GPU gfx1250 setup

This setup targets `ctheliosp-1b112-a43-1.amd.com`, which exposes four `gfx1250` GPU agents under
ROCm 7.15. The setup was built and topology-checked without launching TransferBench or performing
DMA transfers.

## Build

```bash
cd /home/souchakr/dev/TransferBench
cmake -S . -B build-gisdma -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_LOCAL_GPU_TARGET_ONLY=ON \
  -DENABLE_ANVIL_EXEC=ON
cmake --build build-gisdma -j 16
```

The configured build detects `gfx1250`, `/opt/rocm/lib/libhsakmt.a`, `libdrm_amdgpu`, and
`libdrm`.

## Engine topology

KFD reports 16 SDMA engines and six queues per engine on each GPU. A topology-only HSA query
returned preferred-engine mask `0x0000fffc` for every directed GPU pair, meaning engines 2--15
are eligible. Selecting only the lowest set bit would put all three outbound queues on engine 2.

The default `ANVIL_ENGINE_SELECTION=peer` policy therefore assigns the three peer queues to
distinct eligible engines. `ANVIL_ENGINE_SELECTION=lowest` remains available as a control.
Automatic fallback to the MI300X OAM table is disabled on HSA-query failure because that mapping
is not valid for this machine.

## Experiment plan

Print the four-GPU plan without running TransferBench:

```bash
NUM_GPU_DEVICES=4 ./studies/gpu_initiated_sdma/run_study.sh --plan
```

The plan contains one CPU-DMA control and GI-SDMA queue-scaling cases at 2, 4, and 8 HIP hardware
queues for 256 MiB messages, followed by 4- and 8-queue GI-SDMA cases at 1 GiB. Three peers per
source makes four queues the expected concurrency threshold; eight is retained as the control.

When benchmarking is authorized, execute it explicitly with:

```bash
NUM_GPU_DEVICES=4 ./studies/gpu_initiated_sdma/run_study.sh --execute
```

The runner records verbose engine-selection logs, uses explicit SDMA-fence completion, performs
TransferBench's final validation, and refuses to run when `/dev/kfd` has active users.
