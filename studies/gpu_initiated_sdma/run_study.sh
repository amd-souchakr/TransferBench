#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TB_BIN=${TB_BIN:-"${ROOT_DIR}/build-gisdma/TransferBench"}
RESULTS_ROOT=${RESULTS_ROOT:-"${ROOT_DIR}/studies/gpu_initiated_sdma/results"}
NUM_ITERATIONS=${NUM_ITERATIONS:-5}
NUM_WARMUPS=${NUM_WARMUPS:-2}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-300}
ANVIL_ENGINE_SELECTION=${ANVIL_ENGINE_SELECTION:-peer}
TB_VERBOSE=${TB_VERBOSE:-1}
MODE=plan

usage() {
  cat <<'EOF'
Usage: run_study.sh [--plan | --execute]

The default is --plan, which prints the topology-scaled case list and does
not launch TransferBench. --execute is required to run benchmarks.
EOF
}

while (($#)); do
  case "$1" in
    --plan) MODE=plan ;;
    --execute) MODE=execute ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

detect_gpu_count() {
  local rocminfo_bin
  rocminfo_bin=$(command -v rocminfo || true)
  if [[ -z "${rocminfo_bin}" && -x /opt/rocm/bin/rocminfo ]]; then
    rocminfo_bin=/opt/rocm/bin/rocminfo
  fi
  [[ -n "${rocminfo_bin}" ]] || return 1
  "${rocminfo_bin}" 2>/dev/null |
    awk '$1 == "Name:" && $2 ~ /^gfx[0-9]+$/ {count++} END {print count + 0}'
}

NUM_GPU_DEVICES=${NUM_GPU_DEVICES:-$(detect_gpu_count)}
if [[ ! "${NUM_GPU_DEVICES}" =~ ^[0-9]+$ ]] || ((NUM_GPU_DEVICES < 2)); then
  echo "NUM_GPU_DEVICES must be at least 2 (detected: ${NUM_GPU_DEVICES})" >&2
  exit 1
fi

PEER_COUNT=$((NUM_GPU_DEVICES - 1))
SAT_QUEUES=1
while ((SAT_QUEUES < PEER_COUNT)); do
  SAT_QUEUES=$((SAT_QUEUES * 2))
done
LOW_QUEUES=$((SAT_QUEUES > 1 ? SAT_QUEUES / 2 : 1))
HIGH_QUEUES=$((SAT_QUEUES * 2))
RUN_ID=${RUN_ID:-"$(date -u +%Y%m%dT%H%M%SZ)_${NUM_GPU_DEVICES}gpu"}
OUT_DIR=${OUT_DIR:-"${RESULTS_ROOT}/${RUN_ID}"}

CASES=(
  "dma_256m_q${HIGH_QUEUES} 1 256M ${HIGH_QUEUES}"
  "gisdma_256m_q${LOW_QUEUES} 3 256M ${LOW_QUEUES}"
  "gisdma_256m_q${SAT_QUEUES} 3 256M ${SAT_QUEUES}"
  "gisdma_256m_q${HIGH_QUEUES} 3 256M ${HIGH_QUEUES}"
  "gisdma_1g_q${SAT_QUEUES} 3 1G ${SAT_QUEUES}"
  "gisdma_1g_q${HIGH_QUEUES} 3 1G ${HIGH_QUEUES}"
)

if [[ ! -x "${TB_BIN}" ]]; then
  echo "TransferBench binary not found: ${TB_BIN}" >&2
  exit 1
fi

printf 'mode=%s gpus=%d peers_per_source=%d queue_points=%d,%d,%d engine_selection=%s\n' \
  "${MODE}" "${NUM_GPU_DEVICES}" "${PEER_COUNT}" "${LOW_QUEUES}" \
  "${SAT_QUEUES}" "${HIGH_QUEUES}" "${ANVIL_ENGINE_SELECTION}"
printf 'case\texecutor\tsize\tqueues\n'
for spec in "${CASES[@]}"; do
  read -r label executor size queues <<< "${spec}"
  printf '%s\t%s\t%s\t%s\n' "${label}" "${executor}" "${size}" "${queues}"
done

if [[ "${MODE}" == plan ]]; then
  echo "Plan only; no benchmark was run. Re-run with --execute to collect results."
  exit 0
fi

busy_pids=()
if command -v amd-smi >/dev/null; then
  mapfile -t busy_pids < <(
    amd-smi process --general --gpu all 2>/dev/null |
      awk '/PID:/ {print $2}' | sort -u)
elif command -v fuser >/dev/null && [[ -e /dev/kfd ]]; then
  mapfile -t busy_pids < <(
    fuser /dev/kfd 2>/dev/null | tr ' ' '\n' | awk 'NF' | sort -u)
fi
if ((${#busy_pids[@]} > 0)); then
  echo "GPU processes are active (${busy_pids[*]}); refusing to contaminate benchmark results." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}/raw" "${OUT_DIR}/metadata"
git -C "${ROOT_DIR}" status --short --branch > "${OUT_DIR}/metadata/git-status.txt"
git -C "${ROOT_DIR}" diff > "${OUT_DIR}/metadata/integration.patch"
if command -v rocm-smi >/dev/null; then
  rocm-smi --showproductname --showpids > "${OUT_DIR}/metadata/rocm-smi.txt"
elif [[ -x /opt/rocm/bin/rocminfo ]]; then
  /opt/rocm/bin/rocminfo > "${OUT_DIR}/metadata/rocminfo.txt"
fi
if command -v amd-smi >/dev/null; then
  amd-smi version > "${OUT_DIR}/metadata/amd-smi-version.txt" 2>&1 || true
fi

printf 'case\texecutor\tsize\tqueues\tvalidation_mode\texit_status\taggregate_cpu_gbps\n' > "${OUT_DIR}/summary.tsv"

run_case() {
  local label=$1 executor=$2 size=$3 queues=$4
  local log="${OUT_DIR}/raw/${label}.log"
  local status=0

  echo "Running ${label}: executor=${executor} size=${size} queues=${queues}"
  timeout "${TIMEOUT_SECONDS}" env \
    NUM_GPU_DEVICES="${NUM_GPU_DEVICES}" \
    USE_DMA_EXEC="${executor}" \
    NUM_SUB_EXEC=1 \
    NUM_ITERATIONS="${NUM_ITERATIONS}" \
    NUM_WARMUPS="${NUM_WARMUPS}" \
    ALWAYS_VALIDATE=0 \
    SHOW_DETAILS=1 \
    HIDE_ENV=0 \
    MEM_TYPE=0 \
    GPU_MAX_HW_QUEUES="${queues}" \
    ANVIL_USE_HSA_ENGINE=1 \
    ANVIL_ENGINE_SELECTION="${ANVIL_ENGINE_SELECTION}" \
    TB_VERBOSE="${TB_VERBOSE}" \
    "${TB_BIN}" a2a "${size}" > "${log}" 2>&1 || status=$?

  local aggregate
  aggregate=$(awk '/Aggregate bandwidth \(CPU Timed\):/ {value=$5} END {print value}' "${log}")
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${label}" "${executor}" "${size}" "${queues}" "final" "${status}" "${aggregate:-N/A}" \
    >> "${OUT_DIR}/summary.tsv"

  if (( status != 0 )); then
    echo "${label} failed; see ${log}" >&2
    return "${status}"
  fi
}

for spec in "${CASES[@]}"; do
  read -r label executor size queues <<< "${spec}"
  run_case "${label}" "${executor}" "${size}" "${queues}"
done

echo "Results: ${OUT_DIR}"
column -t -s $'\t' "${OUT_DIR}/summary.tsv" 2>/dev/null || cat "${OUT_DIR}/summary.tsv"
