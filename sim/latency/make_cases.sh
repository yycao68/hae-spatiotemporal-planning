#!/usr/bin/env bash
# Write the case files the C++ tests and benchmarks read, on a machine with the nuPlan
# mini logs and the Python environment. Copy the output directory to the target
# (for example an embedded ARM board) and run run_benchmark.sh there.
#
#   sim/latency/make_cases.sh [out_dir] [logs]      (defaults: ~/data/nuplan/latency_cases, 16 logs)
#
# About 0.6 GB for 16 logs (the cycle corpus another 0.16 GB). The corpus is reused if it exists.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$HOME/data/nuplan/latency_cases}"
LOGS="${2:-16}"
CORPUS="$OUT/corpus"
mkdir -p "$OUT"
cd "$ROOT"
if [ ! -f "$CORPUS/async_hae.jsonl.gz" ]; then
  python3 sim/latency/cycle_profile.py --logs "$LOGS" --record "$CORPUS" --out "$OUT/cycle_profile.json"
fi
python3 sim/latency/dump_corridor_cases.py --corpus "$CORPUS" --cycles 2000 --out "$OUT/corridor_cases.txt"
python3 sim/latency/dump_qp_cases.py --corpus "$CORPUS" --cycles 2000 --out "$OUT/qp_cases.txt"
python3 sim/latency/dump_fast_solve_cases.py --corpus "$CORPUS" --cycles 1000000 --out "$OUT/fs_cases.txt"
python3 sim/latency/dump_cycle_cases.py --corpus "$CORPUS" --cycles 1000000 --out "$OUT/cycle_cases.txt"
python3 sim/latency/dump_ladder_cases.py --corpus "$CORPUS" --out "$OUT/ladder_cases.txt"
echo "case files in $OUT"
