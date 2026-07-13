#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PROFILE="quick"
PHASE="all"
MODE="plan"
ALLOW_BUSY=0
TB_BIN="${TB_BIN:-${ROOT_DIR}/build-perf/TransferBench}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/results}"
OUTPUT_DIR=""
NUM_ITERATIONS="${NUM_ITERATIONS:-30}"
NUM_WARMUPS="${NUM_WARMUPS:-5}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-600}"

usage() {
  sed -n '/^# Usage:/,/^$/p' "$0" | sed 's/^# \{0,1\}//'
}

# Usage:
#   run_study.sh [--profile quick|full] [--phase 1|2|3|4|all]
#                [--validate | --execute] [--allow-busy] [--output DIR]
#

while (($#)); do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --phase) PHASE="$2"; shift 2 ;;
    --validate) MODE="validate"; shift ;;
    --execute) MODE="execute"; shift ;;
    --allow-busy) ALLOW_BUSY=1; shift ;;
    --output) OUTPUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PROFILE" in quick|full) ;; *) echo "Invalid profile: $PROFILE" >&2; exit 2 ;; esac
case "$PHASE" in 1|2|3|4|all) ;; *) echo "Invalid phase: $PHASE" >&2; exit 2 ;; esac

if [[ ! -x "$TB_BIN" ]]; then
  echo "TransferBench binary is not executable: $TB_BIN" >&2
  exit 1
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR="${RESULTS_ROOT}/${timestamp}_${PROFILE}_phase-${PHASE}_${MODE}"
fi
mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/definitions" "$OUTPUT_DIR/environments" \
  "$OUTPUT_DIR/raw" "$OUTPUT_DIR/validation" "$OUTPUT_DIR/metadata"

PLAN="$OUTPUT_DIR/plan.tsv"
MANIFEST="$OUTPUT_DIR/manifest.tsv"
printf 'case_id\tphase\tregime\tfamily\texecutor\tpattern\tpeers\tbytes\tsubexecs\tsubiterations\thw_queues\tuse_hsa_dma\tpayload_multiplier\treplicate\tdefinition\n' > "$PLAN"
printf 'utc_start\tcase_id\texit_status\telapsed_seconds\traw_log\n' > "$MANIFEST"

phase_enabled() {
  [[ "$PHASE" == "all" || "$PHASE" == "$1" ]]
}

size_to_bytes() {
  local value="$1" number suffix
  number="${value%[KkMmGg]}"
  suffix="${value:${#number}}"
  case "$suffix" in
    K|k) echo $((number * 1024)) ;;
    M|m) echo $((number * 1024 * 1024)) ;;
    G|g) echo $((number * 1024 * 1024 * 1024)) ;;
    *) echo "$number" ;;
  esac
}

steady_subiterations() {
  local bytes target n
  bytes="$(size_to_bytes "$1")"
  target=$((64 * 1024 * 1024))
  n=$((target / bytes))
  ((n < 1)) && n=1
  ((n > 1024)) && n=1024
  echo "$n"
}

schedule_case() {
  local base_id="$1" phase="$2" regime="$3" family="$4" executor="$5"
  local pattern="$6" peers="$7" bytes="$8" subexecs="$9" subiterations="${10}"
  local hw_queues="${11}" use_hsa="${12}" definition="${13}" rep case_id payload_multiplier
  case "$pattern" in
    fanout_grouped) payload_multiplier="$peers" ;;
    alltoall_grouped) payload_multiplier=$((peers - 1)) ;;
    *) payload_multiplier=1 ;;
  esac
  for ((rep=1; rep<=REPLICATES; rep++)); do
    case_id="${base_id}_r${rep}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$case_id" "$phase" "$regime" "$family" "$executor" "$pattern" "$peers" \
      "$bytes" "$subexecs" "$subiterations" "$hw_queues" "$use_hsa" "$payload_multiplier" \
      "$rep" "$definition" >> "$PLAN"
  done
}

destinations_from_zero() {
  local peers="$1" out="" i
  for ((i=1; i<=peers; i++)); do out+="G${i}"; done
  echo "$out"
}

fanout_independent_definition() {
  local executor peers subexecs out i
  executor="$1"
  peers="$2"
  subexecs="$3"
  out="${peers} ${subexecs}"
  for ((i=1; i<=peers; i++)); do out+=" (G0->${executor}0->G${i})"; done
  echo "$out"
}

fanin_definition() {
  local executor peers subexecs out i
  executor="$1"
  peers="$2"
  subexecs="$3"
  out="${peers} ${subexecs}"
  for ((i=1; i<=peers; i++)); do out+=" (G${i}->${executor}${i}->G0)"; done
  echo "$out"
}

ring_definition() {
  local executor n subexecs out i dst
  executor="$1"
  n="$2"
  subexecs="$3"
  out="${n} ${subexecs}"
  for ((i=0; i<n; i++)); do
    dst=$(((i + 1) % n))
    out+=" (G${i}->${executor}${i}->G${dst})"
  done
  echo "$out"
}

a2a_grouped_definition() {
  local executor n subexecs out i j dsts
  executor="$1"
  n="$2"
  subexecs="$3"
  out="${n} ${subexecs}"
  for ((i=0; i<n; i++)); do
    dsts=""
    for ((j=0; j<n; j++)); do ((j == i)) || dsts+="G${j}"; done
    out+=" (G${i}->${executor}${i}->${dsts})"
  done
  echo "$out"
}

a2a_edges_definition() {
  local executor n subexecs count out i j
  executor="$1"
  n="$2"
  subexecs="$3"
  count=$((n * (n - 1)))
  out="${count} ${subexecs}"
  for ((i=0; i<n; i++)); do
    for ((j=0; j<n; j++)); do ((j == i)) || out+=" (G${i}->${executor}${i}->G${j})"; done
  done
  echo "$out"
}

explicit_engine_definition() {
  local peers out i engine
  peers="$1"
  out="${peers} 1"
  for ((i=1; i<=peers; i++)); do
    engine=$((i - 1))
    out+=" (G0->D0.${engine}->G${i})"
  done
  echo "$out"
}

if [[ "$PROFILE" == "quick" ]]; then
  REPLICATES=1
  PHASE1_SIZES=(4K 1M 256M)
  PHASE2_SIZES=(1M 256M)
  PHASE3_SIZES=(256M)
  PEER_COUNTS=(1 3 7)
  GPU_COUNTS=(2 4 8)
  BMA_SUBEXECS=(1 4 16)
  PHASE3_BMA_SUBEXECS=(4)
else
  REPLICATES=3
  PHASE1_SIZES=(4K 16K 64K 256K 1M 4M 16M 64M 256M 1G)
  PHASE2_SIZES=(64K 1M 16M 256M)
  PHASE3_SIZES=(1M 256M)
  PEER_COUNTS=(1 2 4 7)
  GPU_COUNTS=(2 4 8)
  BMA_SUBEXECS=(1 2 4 8 16)
  PHASE3_BMA_SUBEXECS=(1 4 16)
fi

if phase_enabled 1; then
  for bytes in "${PHASE1_SIZES[@]}"; do
    for regime in operation steady; do
      if [[ "$regime" == "operation" ]]; then subiters=1; else subiters="$(steady_subiterations "$bytes")"; fi
      schedule_case "p1_${regime}_local_D_${bytes}" 1 "$regime" size D local_1to1 1 "$bytes" 1 "$subiters" 16 0 \
        "1 1 (G0->D0->G0)"
      schedule_case "p1_${regime}_remote_D_${bytes}" 1 "$regime" size D unidirectional_1to1 1 "$bytes" 1 "$subiters" 16 0 \
        "1 1 (G0->D0->G1)"
      for se in "${BMA_SUBEXECS[@]}"; do
        schedule_case "p1_${regime}_local_B${se}_${bytes}" 1 "$regime" size B local_1to1 1 "$bytes" "$se" "$subiters" 16 0 \
          "1 ${se} (G0->B0->G0)"
        schedule_case "p1_${regime}_remote_B${se}_${bytes}" 1 "$regime" size B unidirectional_1to1 1 "$bytes" "$se" "$subiters" 16 0 \
          "1 ${se} (G0->B0->G1)"
      done
    done
  done

  for bytes in "${PHASE1_SIZES[@]}"; do
    schedule_case "p1_bidir_D_${bytes}" 1 operation direction D bidirectional_1to1 1 "$bytes" 1 1 16 0 \
      "2 1 (G0->D0->G1) (G1->D1->G0)"
    for se in "${BMA_SUBEXECS[@]}"; do
      schedule_case "p1_bidir_B${se}_${bytes}" 1 operation direction B bidirectional_1to1 1 "$bytes" "$se" 1 16 0 \
        "2 ${se} (G0->B0->G1) (G1->B1->G0)"
    done
  done
fi

if phase_enabled 2; then
  for bytes in "${PHASE2_SIZES[@]}"; do
    for peers in "${PEER_COUNTS[@]}"; do
      dsts="$(destinations_from_zero "$peers")"
      schedule_case "p2_fanout_group_D_p${peers}_${bytes}" 2 operation peer_scaling D fanout_grouped "$peers" "$bytes" 1 1 16 0 \
        "1 1 (G0->D0->${dsts})"
      schedule_case "p2_fanout_ind_D_p${peers}_${bytes}" 2 operation peer_scaling D fanout_independent "$peers" "$bytes" 1 1 16 0 \
        "$(fanout_independent_definition D "$peers" 1)"
      schedule_case "p2_fanin_D_p${peers}_${bytes}" 2 operation peer_scaling D fanin_independent "$peers" "$bytes" 1 1 16 0 \
        "$(fanin_definition D "$peers" 1)"
      for se in "${BMA_SUBEXECS[@]}"; do
        schedule_case "p2_fanout_group_B${se}_p${peers}_${bytes}" 2 operation peer_scaling B fanout_grouped "$peers" "$bytes" "$se" 1 16 0 \
          "1 ${se} (G0->B0->${dsts})"
        schedule_case "p2_fanout_ind_B${se}_p${peers}_${bytes}" 2 operation peer_scaling B fanout_independent "$peers" "$bytes" "$se" 1 16 0 \
          "$(fanout_independent_definition B "$peers" "$se")"
        schedule_case "p2_fanin_B${se}_p${peers}_${bytes}" 2 operation peer_scaling B fanin_independent "$peers" "$bytes" "$se" 1 16 0 \
          "$(fanin_definition B "$peers" "$se")"
      done
    done
  done
fi

if phase_enabled 3; then
  for bytes in "${PHASE3_SIZES[@]}"; do
    for n in "${GPU_COUNTS[@]}"; do
      schedule_case "p3_ring_D_n${n}_${bytes}" 3 operation topology D ring "$n" "$bytes" 1 1 16 0 \
        "$(ring_definition D "$n" 1)"
      schedule_case "p3_a2agroup_D_n${n}_${bytes}" 3 operation topology D alltoall_grouped "$n" "$bytes" 1 1 16 0 \
        "$(a2a_grouped_definition D "$n" 1)"
      schedule_case "p3_a2aedge_D_n${n}_${bytes}" 3 operation topology D alltoall_independent "$n" "$bytes" 1 1 16 0 \
        "$(a2a_edges_definition D "$n" 1)"
      for se in "${PHASE3_BMA_SUBEXECS[@]}"; do
        schedule_case "p3_ring_B${se}_n${n}_${bytes}" 3 operation topology B ring "$n" "$bytes" "$se" 1 16 0 \
          "$(ring_definition B "$n" "$se")"
        schedule_case "p3_a2agroup_B${se}_n${n}_${bytes}" 3 operation topology B alltoall_grouped "$n" "$bytes" "$se" 1 16 0 \
          "$(a2a_grouped_definition B "$n" "$se")"
        schedule_case "p3_a2aedge_B${se}_n${n}_${bytes}" 3 operation topology B alltoall_independent "$n" "$bytes" "$se" 1 16 0 \
          "$(a2a_edges_definition B "$n" "$se")"
      done
    done
  done
fi

if phase_enabled 4; then
  bytes=256M
  peers=7
  dsts="$(destinations_from_zero "$peers")"
  for queues in 1 2 4 8 16; do
    schedule_case "p4_queue${queues}_D_group" 4 operation queue_scaling D fanout_grouped "$peers" "$bytes" 1 1 "$queues" 0 \
      "1 1 (G0->D0->${dsts})"
    schedule_case "p4_queue${queues}_D_ind" 4 operation queue_scaling D fanout_independent "$peers" "$bytes" 1 1 "$queues" 0 \
      "$(fanout_independent_definition D "$peers" 1)"
    schedule_case "p4_queue${queues}_B_ind" 4 operation queue_scaling B fanout_independent "$peers" "$bytes" 1 1 "$queues" 0 \
      "$(fanout_independent_definition B "$peers" 1)"
  done
  schedule_case "p4_hsa_D_group" 4 operation implementation D_hsa fanout_grouped "$peers" "$bytes" 1 1 16 1 \
    "1 1 (G0->D0->${dsts})"
  schedule_case "p4_hsa_D_ind" 4 operation implementation D_hsa fanout_independent "$peers" "$bytes" 1 1 16 1 \
    "$(fanout_independent_definition D "$peers" 1)"
  schedule_case "p4_explicit_engines_D" 4 operation implementation D_engine fanout_independent "$peers" "$bytes" 1 1 16 0 \
    "$(explicit_engine_definition "$peers")"
fi

capture_metadata() {
  {
    date -u
    uname -a
    cat /etc/os-release 2>/dev/null || true
    echo "command_line: $0 $*"
    echo "TB_BIN: $TB_BIN"
    echo "PROFILE: $PROFILE"
    echo "PHASE: $PHASE"
    echo "NUM_ITERATIONS: $NUM_ITERATIONS"
    echo "NUM_WARMUPS: $NUM_WARMUPS"
  } > "$OUTPUT_DIR/metadata/run.txt"
  "$TB_BIN" > "$OUTPUT_DIR/metadata/transferbench-topology.txt" 2>&1 || true
  hipconfig --full > "$OUTPUT_DIR/metadata/hipconfig.txt" 2>&1 || true
  rocminfo > "$OUTPUT_DIR/metadata/rocminfo.txt" 2>&1 || true
  amd-smi static --gpu all > "$OUTPUT_DIR/metadata/amd-smi-static.txt" 2>&1 || true
  amd-smi metric --clock --power --temperature --perf-level --violation --ecc --xgmi-err --gpu all \
    > "$OUTPUT_DIR/metadata/amd-smi-metrics-before.txt" 2>&1 || true
  amd-smi process --general --engine --gpu all > "$OUTPUT_DIR/metadata/amd-smi-processes-before.txt" 2>&1 || true
  lscpu > "$OUTPUT_DIR/metadata/lscpu.txt" 2>&1 || true
  numactl --hardware > "$OUTPUT_DIR/metadata/numactl.txt" 2>&1 || true
  cat /proc/cmdline > "$OUTPUT_DIR/metadata/kernel-cmdline.txt" 2>&1 || true
  {
    printf 'numa_balancing='; cat /proc/sys/kernel/numa_balancing 2>/dev/null || true
    printf 'transparent_hugepage='; cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || true
    for f in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do cat "$f"; done 2>/dev/null | sort | uniq -c
  } > "$OUTPUT_DIR/metadata/host-tuning.txt"
  {
    git -C "$ROOT_DIR" rev-parse HEAD
    git -C "$ROOT_DIR" status --short
  } > "$OUTPUT_DIR/metadata/git.txt" 2>&1 || true
}

validate_plan() {
  local failed=0 validated=0 key
  declare -A seen=()
  while IFS=$'\t' read -r case_id phase regime family executor pattern peers bytes se subiters queues use_hsa payload_multiplier rep definition; do
    [[ "$case_id" == "case_id" ]] && continue
    key="${bytes}|${definition}"
    [[ -n "${seen[$key]+present}" ]] && continue
    seen[$key]=1
    validated=$((validated + 1))
    log="$OUTPUT_DIR/validation/${case_id}.txt"
    if ! "$TB_BIN" dryrun "$bytes" "$definition" > "$log" 2>&1; then
      echo "Validation failed: $case_id" >&2
      failed=$((failed + 1))
    fi
  done < "$PLAN"
  if ((failed)); then
    echo "$failed definition(s) failed validation" >&2
    return 1
  fi
  echo "Validated $validated unique definitions"
}

active_gpu_pids() {
  amd-smi process --general --gpu all 2>/dev/null | awk '/PID:/ {print $2}' | sort -u
}

run_case() {
  local case_id="$1" phase="$2" regime="$3" family="$4" executor="$5" pattern="$6"
  local peers="$7" bytes="$8" se="$9" subiters="${10}" queues="${11}" use_hsa="${12}"
  local payload_multiplier="${13}" rep="${14}" definition="${15}"
  local raw envfile deffile start_epoch end_epoch status elapsed utc
  raw="$OUTPUT_DIR/raw/${case_id}.csv"
  envfile="$OUTPUT_DIR/environments/${case_id}.env"
  deffile="$OUTPUT_DIR/definitions/${case_id}.txt"
  printf '%s\n' "$definition" > "$deffile"
  {
    echo "GPU_MAX_HW_QUEUES=$queues"
    echo "NUM_ITERATIONS=$NUM_ITERATIONS"
    echo "NUM_SUBITERATIONS=$subiters"
    echo "NUM_WARMUPS=$NUM_WARMUPS"
    echo "ALWAYS_VALIDATE=0"
    echo "USE_HIP_EVENTS=1"
    echo "USE_HSA_DMA=$use_hsa"
    echo "SHOW_ITERATIONS=1"
    echo "SHOW_PERCENTILES=50,95,99"
    echo "OUTPUT_TO_CSV=1"
    echo "HIDE_ENV=1"
    echo "SHOW_BORDERS=0"
    echo "STUDY_PAYLOAD_MULTIPLIER=$payload_multiplier"
  } > "$envfile"

  utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  start_epoch="$(date +%s)"
  echo "[$utc] $case_id"
  timeout "$TIMEOUT_SECONDS" env \
    GPU_MAX_HW_QUEUES="$queues" NUM_ITERATIONS="$NUM_ITERATIONS" \
    NUM_SUBITERATIONS="$subiters" NUM_WARMUPS="$NUM_WARMUPS" ALWAYS_VALIDATE=0 \
    USE_HIP_EVENTS=1 USE_HSA_DMA="$use_hsa" SHOW_ITERATIONS=1 \
    SHOW_PERCENTILES=50,95,99 OUTPUT_TO_CSV=1 HIDE_ENV=1 SHOW_BORDERS=0 \
    "$TB_BIN" cmdline "$bytes" "$definition" > "$raw" 2>&1
  status=$?
  end_epoch="$(date +%s)"
  elapsed=$((end_epoch - start_epoch))
  printf '%s\t%s\t%s\t%s\t%s\n' "$utc" "$case_id" "$status" "$elapsed" "$raw" >> "$MANIFEST"
  if ((status != 0)); then echo "  failed with status $status (retained in $raw)" >&2; fi
}

case_count=$(( $(wc -l < "$PLAN") - 1 ))
echo "Generated $case_count cases in $PLAN"

case "$MODE" in
  plan)
    echo "Plan only; no GPU work was executed."
    ;;
  validate)
    validate_plan
    ;;
  execute)
    capture_metadata "$@"
    mapfile -t busy_pids < <(active_gpu_pids)
    if ((${#busy_pids[@]} > 0 && !ALLOW_BUSY)); then
      echo "Refusing to benchmark while GPU processes are active: ${busy_pids[*]}" >&2
      echo "Inspect $OUTPUT_DIR/metadata/amd-smi-processes-before.txt or use --allow-busy." >&2
      exit 3
    fi
    validate_plan
    while IFS=$'\t' read -r case_id phase regime family executor pattern peers bytes se subiters queues use_hsa payload_multiplier rep definition; do
      run_case "$case_id" "$phase" "$regime" "$family" "$executor" "$pattern" "$peers" \
        "$bytes" "$se" "$subiters" "$queues" "$use_hsa" "$payload_multiplier" "$rep" "$definition"
    done < <(tail -n +2 "$PLAN" | shuf)
    amd-smi metric --clock --power --temperature --perf-level --violation --ecc --xgmi-err --gpu all \
      > "$OUTPUT_DIR/metadata/amd-smi-metrics-after.txt" 2>&1 || true
    amd-smi process --general --engine --gpu all > "$OUTPUT_DIR/metadata/amd-smi-processes-after.txt" 2>&1 || true
    echo "Completed. Results: $OUTPUT_DIR"
    ;;
esac
