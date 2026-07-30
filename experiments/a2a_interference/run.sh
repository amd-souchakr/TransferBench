#!/usr/bin/env bash
# Run the alltoall-D2D interference study and save raw TransferBench output.
set -euo pipefail
cd "$(dirname "$0")"
TB=../../TransferBench
BYTES=${BYTES:-268435456}          # 256 MiB per transfer (bandwidth-bound)
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-16}
mkdir -p out
for cfg in a2a_d2d a2a_d2d_plus_d2h a2a_d2d_plus_relay a2a_d2d_plus_relay_d2hfav a2a_d2d_plus_d2d; do
  echo "=== running $cfg (bytes=$BYTES, GPU_MAX_HW_QUEUES=$GPU_MAX_HW_QUEUES) ==="
  $TB "$cfg.cfg" "$BYTES" > "out/$cfg.txt" 2>&1
  tail -n 1 "out/$cfg.txt" || true
done
echo "done"
