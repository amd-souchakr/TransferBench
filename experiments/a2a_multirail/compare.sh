#!/usr/bin/env bash
# Compare D2D-only a2a vs fixed-payload multi-rail a2a across GPU scales.
# Usage:  ./compare.sh                    # runs same2, same4, all8
#         MR_GROUPS="diff4" ./compare.sh  # pick groups: same2 diff2 same4 diff4 all8
set -euo pipefail
cd "$(dirname "$0")"
TB=../../TransferBench
BASE=${BASE:-268435456}                        # 256 MiB per xGMI lane
export GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-16}
mkdir -p out
python3 gen.py >/dev/null                       # (re)build d2d_<grp>.cfg baselines

for GROUP in ${MR_GROUPS:-same2 same4 all8}; do
  GROUP=$GROUP BASE=$BASE python3 gen_offload.py
  $TB "d2d_${GROUP}.cfg"     "$BASE" > "out/cmp_d2d_${GROUP}.txt"   2>&1
  $TB "offload_${GROUP}.cfg"         > "out/cmp_multi_${GROUP}.txt" 2>&1
  python3 compare.py "cmp_d2d_${GROUP}.txt" "cmp_multi_${GROUP}.txt" "[$GROUP]"
done
