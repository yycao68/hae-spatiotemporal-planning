#!/usr/bin/env bash
# interPlan development runs: each arm runs all 335 benchmark scenarios, but every comparison written here is restricted
# to the 10 development bases (interplan_dev_bases.txt), so the 4 hold-out bases stay unread until a frozen change is
# confirmed on them once (docs/nuplan.md, "Tuned runs and the development / hold-out split").
#
#   sim/nuplan_official/run_interplan_dev.sh                 # default arms, then the comparisons
#   STEPS=compare sim/nuplan_official/run_interplan_dev.sh   # only the comparisons of finished runs
#
# ARMS: space-separated NAME=PLANNER[,hydra override,...]; the first arm of each planner is that planner's control.
# PAIRS: space-separated CONTROL:CANDIDATE arm names to compare. PDM_RUN (optional): a PDM-Closed interPlan run directory
# (<root>/exp/<name> or its timestamp directory) for gap_breakdown --logs against each candidate.
# IP_DATA_ROOT: the nuPlan data root of the interPlan databases, if it differs from NUPLAN_DATA_ROOT.
# Runs: $NUPLAN_EXP_ROOT/exp/<PREFIX><name>; results: $OUT_DIR/<PREFIX>*.json (default nuplan_official/interplan_dev/).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(cd "$HERE/.." && pwd)"
WORKERS="${HAE_WORKERS:-16}"
PREFIX="${PREFIX:-ipdev_}"
EXP="${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/exp}/exp"
PY="${PY:-$HOME/nuplan-env/bin/python}"
LOGS="${TMPDIR:-/tmp}"
OUT_DIR="${OUT_DIR:-$HERE/interplan_dev}"
ARMS="${ARMS:-scored=scored_hae_planner scored_blend05=scored_hae_planner,planner.scored_hae_planner.stitch_blend=0.5 hae=hae_planner hae_blend05=hae_planner,planner.hae_planner.stitch_blend=0.5}"
PAIRS="${PAIRS:-scored:scored_blend05 hae:hae_blend05 hae:scored}"
BASES="$HERE/interplan_dev_bases.txt"
failed=0

run() {   # name, command...
  local name="$1"; shift
  if ls "$EXP/$name"/*/*/runner_report.parquet >/dev/null 2>&1; then
    echo "$(date '+%F %T') skip  $name (finished run exists)"; return
  fi
  echo "$(date '+%F %T') start $name"
  "$@" > "$LOGS/$name.log" 2>&1
  local rc=$?
  echo "$(date '+%F %T') done  $name rc=$rc $(grep -Eo 'Number of failed simulations: [0-9]+' "$LOGS/$name.log")"
  [ $rc = 0 ] || failed=1
}

if [ "${STEPS:-all}" = all ]; then
  for arm in $ARMS; do
    name="${arm%%=*}"; spec="${arm#*=}"
    planner="${spec%%,*}"; overrides=()
    [ "$spec" != "$planner" ] && IFS=',' read -r -a overrides <<< "${spec#*,}"
    run "${PREFIX}${name}" env SCENARIOS=benchmark_scenarios \
      NUPLAN_DATA_ROOT="${IP_DATA_ROOT:-${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/data}}" \
      "$HERE/run_interplan.sh" "$planner" "${PREFIX}${name}" ${overrides[@]+"${overrides[@]}"} \
      worker=ray_distributed worker.threads_per_node="$WORKERS" "~main_callback.metric_summary_callback"
  done
fi

cd "$SIM" || exit 1
mkdir -p "$OUT_DIR"
args=(--out "$OUT_DIR/${PREFIX}pairs.json" --bases "$BASES" --breakdown)
for arm in $ARMS; do name="${arm%%=*}"; args+=(--arm "$name=$EXP/${PREFIX}${name}"); done
for pair in $PAIRS; do args+=(--pair "${pair%%:*}->${pair#*:}=$EXP/${PREFIX}${pair%%:*}:$EXP/${PREFIX}${pair#*:}"); done
"$PY" -m nuplan_official.val14_paired "${args[@]}" || failed=1
"$PY" - "$OUT_DIR/${PREFIX}pairs.json" <<'EOF' || failed=1
import json, sys
d = json.load(open(sys.argv[1]))
for name, p in d["pairs"].items():
    print(f"{name:28s} dCLS {p['delta_cls']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]  road {p['road_failures']} (+{p['new_road']})  "
          f"at-fault {p['at_fault_cases']} (+{p['new_at_fault']})  no-progress {p['no_progress']}  n={p['n']}")
for base in sorted(next(iter(d["breakdown"].values()))["base"]):
    print(f"  {base}: " + "  ".join(f"{arm} {b['base'][base]['cls']:.1f} (road {b['base'][base]['road_failures']}, stuck {b['base'][base]['no_progress']})"
                                     for arm, b in d["breakdown"].items()))
EOF
if [ -n "${PDM_RUN:-}" ]; then
  for arm in $ARMS; do
    name="${arm%%=*}"
    "$PY" -m nuplan_official.gap_breakdown --run "$EXP/${PREFIX}${name}" --reference "$PDM_RUN" --bases "$BASES" --logs \
      --out "$OUT_DIR/${PREFIX}${name}_gap.json" > "$OUT_DIR/${PREFIX}${name}_gap.txt" 2>/dev/null || failed=1
  done
fi
exit "$failed"
