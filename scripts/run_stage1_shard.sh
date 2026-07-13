#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 SHARD_INDEX SHARD_COUNT" >&2
  exit 2
fi

shard_index="$1"
shard_count="$2"
root_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir"

rounds="${ROUNDS:-20}"
sessions="${SESSIONS:-1}"
top_count="${TOP_COUNT:-2000}"
seed="${SEED:-21}"
workers="${WORKERS:-1}"
progress_interval="${PROGRESS_INTERVAL:-10000}"
output_dir="${OUTPUT_DIR:-results/stage1-shards}"
output_prefix="${OUTPUT_PREFIX:-shard}"
snapshot_dir="${SNAPSHOT_DIR:-}"
snapshot_interval="${SNAPSHOT_INTERVAL:-0}"
print_count="${PRINT_COUNT:-20}"

mkdir -p "$output_dir"
snapshot_args=()
if [[ -n "$snapshot_dir" ]]; then
  mkdir -p "$snapshot_dir"
  snapshot_args=(
    --top-snapshot "${snapshot_dir}/${output_prefix}-${shard_index}.json"
    --top-snapshot-interval "$snapshot_interval"
  )
fi

PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --exhaustive-count-sweep \
  --allow-short-exhaustive \
  --rounds "$rounds" \
  --sessions "$sessions" \
  --seed "$seed" \
  --exhaustive-min-tag -2 \
  --exhaustive-max-tag 2 \
  --exhaustive-top-count "$top_count" \
  --exhaustive-print-count "$print_count" \
  --workers "$workers" \
  --shard-index "$shard_index" \
  --shard-count "$shard_count" \
  --progress-interval "$progress_interval" \
  --task-batch-size 88 \
  --process-chunksize 4 \
  --no-bonus-after-split \
  "${snapshot_args[@]}" \
  --output-json "${output_dir}/${output_prefix}-${shard_index}.json"
