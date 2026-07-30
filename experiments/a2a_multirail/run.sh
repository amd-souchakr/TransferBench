#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TB=../../TransferBench
BYTES=${BYTES:-268435456}
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-16}
mkdir -p out
python3 gen.py
for cfg in \
  d2d_same2 relay_same2 d2d_diff2 relay_diff2 \
  d2d_same4 relay_same4 d2d_diff4 relay_diff4 \
  d2d_all8 relay_all8 \
  h2h_intra_k1 h2h_intra_k2 h2h_intra_k4 h2h_intra_k8 \
  h2h_cross_k1 h2h_cross_k2 h2h_cross_k4 h2h_cross_k8 ; do
  echo "=== $cfg ==="
  $TB "$cfg.cfg" "$BYTES" > "out/$cfg.txt" 2>&1
done
echo done
