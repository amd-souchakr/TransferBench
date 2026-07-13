#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TB_BIN=${TB_BIN:-"${ROOT_DIR}/build-gisdma/TransferBench"}
RESULTS_ROOT=${RESULTS_ROOT:-"${ROOT_DIR}/studies/gpu_initiated_sdma/results"}
TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-600}
ANVIL_ENGINE_SELECTION=${ANVIL_ENGINE_SELECTION:-peer}
MODE=plan
PROFILE=quick
NUM_GPU_DEVICES=8

usage() {
  printf '%s\n' \
    'Usage: run_cta_sweep.sh [--plan | --execute] [--profile quick|full]' \
    '' \
    'Plan mode is the default and never launches a benchmark.' \
    'Execute mode is hard-guarded to exactly eight visible gfx942 GPU agents.' \
    'quick: 1K/1M/1G controls once, plus CTA q1 controls (48 cases).' \
    'full: requested 1K..1G CTA sweep, controls, repeats, and q1 checks (136 cases).'
}

while (($#)); do
  case "$1" in
    --plan) MODE=plan ;;
    --execute) MODE=execute ;;
    --profile)
      shift
      (($#)) || { echo "--profile requires quick or full" >&2; exit 2; }
      PROFILE=$1
      ;;
    --profile=*) PROFILE=${1#*=} ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
[[ "${PROFILE}" == quick || "${PROFILE}" == full ]] || {
  echo "--profile must be quick or full" >&2
  exit 2
}

rocminfo_path() {
  if command -v rocminfo >/dev/null 2>&1; then
    command -v rocminfo
  elif [[ -x /opt/rocm/bin/rocminfo ]]; then
    printf '%s\n' /opt/rocm/bin/rocminfo
  else
    return 1
  fi
}

detect_gpu_arches() {
  local binary
  binary=$(rocminfo_path) || return 1
  "${binary}" 2>/dev/null |
    awk '$1 == "Name:" && $2 ~ /^gfx[0-9]+$/ {print $2}'
}

size_bytes() {
  case "$1" in
    1K) echo 1024 ;; 4K) echo 4096 ;; 16K) echo 16384 ;; 64K) echo 65536 ;;
    256K) echo 262144 ;; 1M) echo 1048576 ;; 4M) echo 4194304 ;;
    16M) echo 16777216 ;; 64M) echo 67108864 ;; 256M) echo 268435456 ;;
    1G) echo 1073741824 ;;
    *) echo "Unknown size: $1" >&2; return 1 ;;
  esac
}

iteration_policy() {
  case "$1" in
    1K|4K|16K|64K) echo '2000 100' ;;
    256K|1M|4M) echo '500 50' ;;
    16M|64M) echo '100 10' ;;
    256M) echo '20 5' ;;
    1G) echo '5 2' ;;
  esac
}

pattern_metadata() {
  case "$1" in
    unidirectional) echo '1 1 1' ;;
    bidirectional) echo '2 2 2' ;;
    broadcast) echo '7 1 1' ;;
    alltoall) echo '56 8 56' ;;
  esac
}

make_definition() {
  local pattern=$1 executor=$2 definition src dst
  case "${pattern}" in
    unidirectional)
      printf '1 1 (G0->%s0->G1)' "${executor}"
      ;;
    bidirectional)
      printf '2 1 (G0->%s0->G1) (G1->%s1->G0)' "${executor}" "${executor}"
      ;;
    broadcast)
      printf '1 1 (G0->%s0->G1G2G3G4G5G6G7)' "${executor}"
      ;;
    alltoall)
      definition='56 1'
      for ((src=0; src<8; ++src)); do
        for ((dst=0; dst<8; ++dst)); do
          if ((src != dst)); then
            definition+=" (G${src}->${executor}${src}->G${dst})"
          fi
        done
      done
      printf '%s' "${definition}"
      ;;
  esac
}

declare -a CASE_ROWS=()
add_case() {
  local impl=$1 pattern=$2 size=$3 queues=$4 rep=$5
  local executor mode edges sources logical iterations warmups bytes label definition
  case "${impl}" in
    cta) executor=S; mode=cta ;;
    edge) executor=S; mode=edge ;;
    dma) executor=D; mode=edge ;;
  esac
  read -r edges sources logical <<< "$(pattern_metadata "${pattern}")"
  read -r iterations warmups <<< "$(iteration_policy "${size}")"
  bytes=$(size_bytes "${size}")
  label="${impl}_${pattern}_${size,,}_q${queues}_r${rep}"
  definition=$(make_definition "${pattern}" "${executor}")
  CASE_ROWS+=("${label}|${impl}|${mode}|${pattern}|${size}|${bytes}|${edges}|${sources}|${logical}|${queues}|${rep}|${iterations}|${warmups}|${definition}")
}

patterns=(unidirectional bidirectional broadcast alltoall)
full_sizes=(1K 4K 16K 64K 256K 1M 4M 16M 64M 256M 1G)
anchor_sizes=(1K 1M 256M 1G)
repeat_sizes=(1K 1M 1G)

if [[ "${PROFILE}" == full ]]; then
  for pattern in "${patterns[@]}"; do
    for size in "${full_sizes[@]}"; do add_case cta "${pattern}" "${size}" 8 1; done
    for size in "${anchor_sizes[@]}"; do
      add_case edge "${pattern}" "${size}" 8 1
      add_case dma "${pattern}" "${size}" 8 1
    done
    for size in "${repeat_sizes[@]}"; do
      add_case cta "${pattern}" "${size}" 8 2
      add_case cta "${pattern}" "${size}" 8 3
      add_case edge "${pattern}" "${size}" 8 2
      add_case edge "${pattern}" "${size}" 8 3
      add_case cta "${pattern}" "${size}" 1 1
    done
  done
else
  for pattern in "${patterns[@]}"; do
    for size in "${repeat_sizes[@]}"; do
      add_case cta "${pattern}" "${size}" 8 1
      add_case edge "${pattern}" "${size}" 8 1
      add_case dma "${pattern}" "${size}" 8 1
      add_case cta "${pattern}" "${size}" 1 1
    done
  done
fi

printf 'mode=%s profile=%s cases=%d topology=gfx942-fully-connected-only\n' \
  "${MODE}" "${PROFILE}" "${#CASE_ROWS[@]}"
printf 'case\timpl\tpattern\tsize\tqueues\trep\titerations\twarmups\n'
for row in "${CASE_ROWS[@]}"; do
  IFS='|' read -r label impl launch_mode pattern size bytes edges sources logical queues rep iterations warmups definition <<< "${row}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${label}" "${impl}" "${pattern}" "${size}" "${queues}" "${rep}" "${iterations}" "${warmups}"
done

if [[ "${MODE}" == plan ]]; then
  echo "Plan only; no benchmark was run. Use --execute only on the local eight-GPU gfx942 node."
  exit 0
fi

[[ -x "${TB_BIN}" ]] || { echo "TransferBench binary not found: ${TB_BIN}" >&2; exit 1; }
mapfile -t gpu_arches < <(detect_gpu_arches)
if ((${#gpu_arches[@]} != NUM_GPU_DEVICES)); then
  echo "Execution requires exactly 8 visible GPU agents; detected ${#gpu_arches[@]}" >&2
  exit 1
fi
for arch in "${gpu_arches[@]}"; do
  if [[ "${arch}" != gfx942 ]]; then
    echo "Execution is restricted to gfx942; detected architecture ${arch}" >&2
    exit 1
  fi
done

busy_pids=()
if command -v amd-smi >/dev/null 2>&1; then
  mapfile -t busy_pids < <(
    amd-smi process --general --gpu all 2>/dev/null |
      awk '/PID:/ {print $2}' | sort -u)
elif command -v fuser >/dev/null 2>&1 && [[ -e /dev/kfd ]]; then
  mapfile -t busy_pids < <(
    fuser /dev/kfd 2>/dev/null | tr ' ' '\n' | awk 'NF' | sort -u)
fi
if ((${#busy_pids[@]} > 0)); then
  echo "GPU processes are active (${busy_pids[*]}); refusing to contaminate results." >&2
  exit 1
fi

RUN_ID=${RUN_ID:-"$(date -u +%Y%m%dT%H%M%SZ)_gfx942_cta_${PROFILE}"}
OUT_DIR=${OUT_DIR:-"${RESULTS_ROOT}/${RUN_ID}"}
mkdir -p "${OUT_DIR}/raw" "${OUT_DIR}/dryrun" "${OUT_DIR}/metadata"

printf '%s\n' "${gpu_arches[@]}" > "${OUT_DIR}/metadata/gpu-architectures.txt"
git -C "${ROOT_DIR}" rev-parse HEAD > "${OUT_DIR}/metadata/git-revision.txt"
git -C "${ROOT_DIR}" status --short --branch > "${OUT_DIR}/metadata/git-status.txt"
git -C "${ROOT_DIR}" diff > "${OUT_DIR}/metadata/integration.patch"
if [[ -r /opt/rocm/.info/version ]]; then
  cp /opt/rocm/.info/version "${OUT_DIR}/metadata/rocm-version.txt"
elif command -v hipconfig >/dev/null 2>&1; then
  hipconfig --version > "${OUT_DIR}/metadata/rocm-version.txt" 2>&1 || true
fi
if command -v rocm-smi >/dev/null 2>&1; then
  rocm-smi --showproductname --showtopo > "${OUT_DIR}/metadata/rocm-smi-topology.txt" 2>&1 || true
fi
if command -v amd-smi >/dev/null 2>&1; then
  amd-smi static --asic --bus --driver > "${OUT_DIR}/metadata/amd-smi-static.txt" 2>&1 || true
fi
printf '%s\n' \
  "profile=${PROFILE}" \
  "num_gpu_devices=${NUM_GPU_DEVICES}" \
  "anvil_engine_selection=${ANVIL_ENGINE_SELECTION}" \
  "num_subiterations=1" \
  "validation=final" \
  "topology_scope=fully-connected-gfx942-only" \
  "timeout_seconds=${TIMEOUT_SECONDS}" > "${OUT_DIR}/metadata/environment.txt"

printf 'case\timpl\tlaunch_mode\tpattern\tsize\tsize_bytes\tedge_count\tactive_sources\tlogical_transfers\tqueues\trep\titerations\twarmups\tdefinition\n' > "${OUT_DIR}/manifest.tsv"
for row in "${CASE_ROWS[@]}"; do
  IFS='|' read -r label impl launch_mode pattern size bytes edges sources logical queues rep iterations warmups definition <<< "${row}"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "${label}" "${impl}" "${launch_mode}" "${pattern}" "${size}" "${bytes}" \
    "${edges}" "${sources}" "${logical}" "${queues}" "${rep}" "${iterations}" \
    "${warmups}" "${definition}" >> "${OUT_DIR}/manifest.tsv"
done

echo "Dry-running all ${#CASE_ROWS[@]} generated definitions before execution..."
for row in "${CASE_ROWS[@]}"; do
  IFS='|' read -r label impl launch_mode pattern size bytes edges sources logical queues rep iterations warmups definition <<< "${row}"
  env NUM_GPU_DEVICES=8 NUM_SUBITERATIONS=1 ANVIL_LAUNCH_MODE="${launch_mode}" \
    "${TB_BIN}" dryrun "${size}" "${definition}" > "${OUT_DIR}/dryrun/${label}.log" 2>&1 || {
      echo "Dry-run failed for ${label}; no benchmarks were launched." >&2
      exit 1
    }
done

printf 'case\texit_status\ttimed_out\n' > "${OUT_DIR}/status.tsv"
failed=0
case_index=0
for row in "${CASE_ROWS[@]}"; do
  IFS='|' read -r label impl launch_mode pattern size bytes edges sources logical queues rep iterations warmups definition <<< "${row}"
  case_index=$((case_index + 1))
  log="${OUT_DIR}/raw/${label}.log"
  status=0
  echo "[${case_index}/${#CASE_ROWS[@]}] ${label}"
  timeout "${TIMEOUT_SECONDS}" env \
    NUM_GPU_DEVICES=8 \
    NUM_SUBITERATIONS=1 \
    NUM_ITERATIONS="${iterations}" \
    NUM_WARMUPS="${warmups}" \
    ALWAYS_VALIDATE=0 \
    SHOW_DETAILS=1 \
    SHOW_PERCENTILES=50,95,99 \
    OUTPUT_TO_CSV=1 \
    SHOW_BORDERS=0 \
    HIDE_ENV=1 \
    USE_HIP_EVENTS=1 \
    MEM_TYPE=0 \
    GPU_MAX_HW_QUEUES="${queues}" \
    ANVIL_USE_HSA_ENGINE=1 \
    ANVIL_ENGINE_SELECTION="${ANVIL_ENGINE_SELECTION}" \
    ANVIL_LAUNCH_MODE="${launch_mode}" \
    TB_VERBOSE=1 \
    "${TB_BIN}" cmdline "${size}" "${definition}" > "${log}" 2>&1 || status=$?
  timed_out=0
  ((status == 124)) && timed_out=1
  printf '%s\t%s\t%s\n' "${label}" "${status}" "${timed_out}" >> "${OUT_DIR}/status.tsv"
  if ((status != 0)); then
    echo "  failed with status ${status}; see ${log}" >&2
    failed=$((failed + 1))
  fi
done

analysis_status=0
"${ROOT_DIR}/studies/gpu_initiated_sdma/analyze_cta_sweep.py" "${OUT_DIR}" || analysis_status=$?
echo "Results: ${OUT_DIR}"
if ((failed != 0 || analysis_status != 0)); then
  echo "Sweep completed with ${failed} process failure(s) and analysis status ${analysis_status}." >&2
  exit 1
fi
echo "All cases completed and passed validation/launch checks."
