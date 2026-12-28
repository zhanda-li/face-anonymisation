#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source_project="${1:?usage: run_adaptive_benchmark.sh SOURCE_PROJECT [OUTPUT] [m3|m4]}"
output="${2:-results/adaptive_m3}"
mode="${3:-m3}"
export OPENBLAS_NUM_THREADS=1
mkdir -p -- "$output"

run_stage() {
    local stage="$1"
    local dataset pid
    local pids=() failed=0
    for dataset in hq pins fer; do
        python3 v2/benchmark_adaptive.py --source "$source_project" --output "$output" \
            --split "$stage" --dataset "$dataset" --mode "$mode" --threads 2 \
            >> "$output/${stage}_${dataset}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    if [[ "$failed" == 1 ]]; then
        tail -n 12 "$output"/"${stage}"_*.log
        return 1
    fi
}

run_stage dev
if [[ ! -f "$output/frozen_config.json" ]]; then
    python3 v2/benchmark_adaptive.py --source "$source_project" --output "$output" --mode "$mode" --split calibrate
fi
run_stage final
python3 v2/benchmark_adaptive.py --source "$source_project" --output "$output" --mode "$mode" --split report
