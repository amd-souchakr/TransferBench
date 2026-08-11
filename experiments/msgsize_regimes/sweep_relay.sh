#!/usr/bin/env bash
# Large-message regime: sweep the relay lane size while xGMI a2a D2D is saturated.
# For each message size, run: baseline (D2D only), D2D+relay(1:1), D2D+relay(2:1).
# We measure per-lane GPU-timed BW (immune to the per-iteration barrier artifact).
set -euo pipefail
cd "$(dirname "$0")"
TB=../../TransferBench
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-16}
mkdir -p out
python3 gen_configs.py

# byte sizes per lane: 16 KiB .. 256 MiB (log2 steps)
SIZES=${SIZES:-"16384 65536 262144 1048576 4194304 16777216 67108864 268435456"}
CFGS="a2a_d2d a2a_d2d_plus_relay a2a_d2d_relay_d2hfav"

for B in $SIZES; do
  for cfg in $CFGS; do
    echo "=== $cfg @ $B bytes ==="
    $TB "$cfg.cfg" "$B" > "out/${cfg}_${B}.txt" 2>&1
  done
done
echo "done; run: python3 parse_relay.py"
