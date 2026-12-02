#!/usr/bin/env bash
# Build the C++ planner and run every parity test and benchmark on the case files
# written by make_cases.sh. Needs a C++17 compiler, CMake >= 3.20, Rust (cargo, for
# the Clarabel backstop; https://rustup.rs) and network access for the OSQP and
# Clarabel sources (no Python, no nuPlan data). Intended for the target hardware,
# e.g. an embedded ARM board.
#
#   sim/latency/run_benchmark.sh <case_dir> [result_dir]
#
# Results go to sim/latency/results/<arch>-<date>/ by default (no host name: it may be personal): the four test outputs
# and a host description. For stable timings close other work; on a Jetson set the
# maximum power mode and fixed clocks first (sudo nvpmodel -m 0 && sudo jetson_clocks).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CASES="${1:?usage: run_benchmark.sh <case_dir> [result_dir]}"
OUT="${2:-$HERE/results/$(uname -m)-$(date +%Y%m%d)}"
BUILD="$HERE/cpp/build-bench"
mkdir -p "$OUT"
# cargo first: a configure without it would cache HAE_CLARABEL=OFF in the build folder
command -v cargo > /dev/null || { echo "cargo not found: install Rust (https://rustup.rs)"; exit 2; }
cmake -S "$HERE/cpp" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DHAE_CLARABEL=ON > "$BUILD.log"
cmake --build "$BUILD" -j "$(getconf _NPROCESSORS_ONLN)" --target corridor_parity qp_parity fast_solve_parity \
  cycle_parity ladder_parity >> "$BUILD.log"
{
  echo "arch: $(uname -m)"; echo "os: $(uname -sr)"
  if [ -r /proc/cpuinfo ]; then grep -m1 -E "model name|Model" /proc/cpuinfo || true; fi
  if command -v sysctl > /dev/null; then sysctl -n machdep.cpu.brand_string 2> /dev/null || true; fi
  if [ -r /etc/nv_tegra_release ]; then head -1 /etc/nv_tegra_release; fi
  echo "compiler: $(c++ --version | head -1)"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "$OUT/host.txt"
status=0
for t in corridor:corridor_cases qp:qp_cases fast_solve:fs_cases cycle:cycle_cases ladder:ladder_cases; do
  name="${t%%:*}"; file="${t##*:}"
  echo "== ${name}_parity"
  if ! "$BUILD/${name}_parity" "$CASES/$file.txt" > "$OUT/$name.txt" 2>&1; then status=1; fi
  tail -n 4 "$OUT/$name.txt"
done
echo "== cycle_parity --ladder (HAE-async entirely in C++)"
if ! "$BUILD/cycle_parity" "$CASES/cycle_cases.txt" --ladder > "$OUT/cycle_ladder.txt" 2>&1; then status=1; fi
tail -n 3 "$OUT/cycle_ladder.txt"
echo "results in $OUT (exit $status: 0 = every test agrees with Python)"
exit $status
