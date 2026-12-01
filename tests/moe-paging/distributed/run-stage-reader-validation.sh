#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 9 ]]; then
    echo "Usage: bash distributed/run-stage-reader-validation.sh ROLE READER MODEL PROMPT OUT DETAIL [WINDOW [EARLY [BUDGET_MIB]]]" >&2
    exit 2
fi
role=$1
reader=$2
model=$3
prompt=$4
out=$5
detail=$6
window=${7:-1}
early=${8:-0}
budget=${9:-512}
case "$role" in baseline|worker|coordinator) ;; *) exit 2 ;; esac
case "$reader" in sync|overlapped-1|overlapped-2|overlapped-4) ;; *) exit 2 ;; esac
case "$detail" in 0|1) ;; *) exit 2 ;; esac
case "$reader:$window" in *:1|overlapped-2:2|overlapped-4:2) ;; *) exit 2 ;; esac
case "$window:$early" in *:0|2:1) ;; *) exit 2 ;; esac
case "$budget" in 511|512) ;; *) exit 2 ;; esac

exe=bin/qwen3moe-stage-tcp.exe
port=50053
accept_timeout_ms=300000
flags=(--ctx 256 --batch 2 --threads 2 --pager-policy tinylfu --pager-budget-mib "$budget"
       --expert-prefetch-depth 1 --perf-details --perf-cache-state uncontrolled
       --accept-timeout-ms "$accept_timeout_ms" --response-timeout-ms 300000)
if [[ $detail == 1 ]]; then
    flags+=(--expert-trace-limit 200000 --expert-io-trace-limit 200000)
fi
generate=(--generate --chat --prompt-file "$prompt" --max-new-tokens 64)
transport=(--tcp-nodelay 0 --tcp-small-frame-coalesce 1)
mkdir -p "$out"
set -o noclobber
export LLAMA_EXPERT_READER="$reader"
export LLAMA_EXPERT_READER_STATS="$detail"
export LLAMA_EXPERT_PREFETCH_WINDOW="$window"
export LLAMA_EXPERT_PREFETCH_EARLY="$early"
case "$role" in
    baseline)
        "$exe" baseline "$model" 24 48 0 mmap "$out/baseline" auto "${flags[@]}" "${generate[@]}" >"$out/baseline.log" 2>&1 ;;
    worker)
        "$exe" worker "$model" 24 48 "$port" mmap "$out/worker" auto "${flags[@]}" "${transport[@]}" >"$out/worker.ready" 2>"$out/worker.log" ;;
    coordinator)
        "$exe" coordinator "$model" 24 48 "$port" mmap "$out/coordinator" auto "${flags[@]}" "${transport[@]}" "${generate[@]}" \
            --logits-response worker-greedy >"$out/coordinator.log" 2>&1 ;;
esac
