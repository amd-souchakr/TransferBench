#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TB_BIN=${TB_BIN:-"${ROOT_DIR}/build-gisdma/TransferBench"}
RESULTS_ROOT=${RESULTS_ROOT:-"${ROOT_DIR}/studies/gpu_initiated_sdma/results"}
NUM_ITERATIONS=${NUM_ITERATIONS:-5}
NUM_WARMUPS=${NUM_WARMUPS:-2}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-300}
RUN_ID=${RUN_ID:-"$(date -u +%Y%m%dT%H%M%SZ)_focused"}
OUT_DIR=${OUT_DIR:-"${RESULTS_ROOT}/${RUN_ID}"}

if [[ ! -x "${TB_BIN}" ]]; then
  echo "TransferBench binary not found: ${TB_BIN}" >&2
  exit 1
fi

mapfile -t busy_pids < <(amd-smi process --general --gpu all 2>/dev/null | awk '/PID:/ {print $2}' | sort -u)
if ((${#busy_pids[@]} > 0)); then
  echo "GPU processes are active (${busy_pids[*]}); refusing to contaminate benchmark results." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}/raw" "${OUT_DIR}/metadata"
git -C "${ROOT_DIR}" status --short --branch > "${OUT_DIR}/metadata/git-status.txt"
git -C "${ROOT_DIR}" diff > "${OUT_DIR}/metadata/integration.patch"
rocm-smi --showproductname --showpids > "${OUT_DIR}/metadata/rocm-smi.txt"
amd-smi version > "${OUT_DIR}/metadata/amd-smi-version.txt" 2>&1 || true

printf 'case\texecutor\tsize\tqueues\tvalidation_mode\texit_status\taggregate_cpu_gbps\n' > "${OUT_DIR}/summary.tsv"

run_case() {
  local label=$1 executor=$2 size=$3 queues=$4
  local log="${OUT_DIR}/raw/${label}.log"
  local status=0

  echo "Running ${label}: executor=${executor} size=${size} queues=${queues}"
  timeout "${TIMEOUT_SECONDS}" env \
    NUM_GPU_DEVICES=8 \
    USE_DMA_EXEC="${executor}" \
    NUM_SUB_EXEC=1 \
    NUM_ITERATIONS="${NUM_ITERATIONS}" \
    NUM_WARMUPS="${NUM_WARMUPS}" \
    ALWAYS_VALIDATE=0 \
    SHOW_DETAILS=1 \
    HIDE_ENV=0 \
    MEM_TYPE=0 \
    GPU_MAX_HW_QUEUES="${queues}" \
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

# Six high-value cases: one CPU-DMA control, queue scaling around the seven
# concurrent destinations, and two 1 GiB confirmation points.
run_case dma_256m_q16       1 256M 16
run_case gisdma_256m_q4     3 256M  4
run_case gisdma_256m_q8     3 256M  8
run_case gisdma_256m_q16    3 256M 16
run_case gisdma_1g_q8       3   1G  8
run_case gisdma_1g_q16      3   1G 16

echo "Results: ${OUT_DIR}"
column -t -s $'\t' "${OUT_DIR}/summary.tsv" 2>/dev/null || cat "${OUT_DIR}/summary.tsv"
