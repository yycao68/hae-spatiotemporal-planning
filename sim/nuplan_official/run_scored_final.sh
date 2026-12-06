#!/usr/bin/env bash
# The single pre-registered test of candidate scoring (scored_hae_planner, version 3; docs/nuplan.md, "Candidate
# scoring"): Val14 (1,118 scenarios) in both traffic modes and interPlan (all 335 scenarios, judged on the 4 hold-out
# bases), each paired with tuned HAE-Sync (hae_planner) run on the same commit and machine. Needs the val databases.
#
#   sim/nuplan_official/run_scored_final.sh            # all runs, then the comparison
#   STEPS=compare sim/nuplan_official/run_scored_final.sh   # only the comparison of finished runs
#
# IP_DATA_ROOT: the nuPlan data root of the interPlan runs when it differs from NUPLAN_DATA_ROOT (the Val14 databases).
# Runs: $NUPLAN_EXP_ROOT/exp/<PREFIX>{val14_nr,val14_r,ip}_{hae,scored}; comparison: nuplan_official/scored_final.json.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$(cd "$HERE/.." && pwd)"
WORKERS="${HAE_WORKERS:-16}"
PREFIX="${PREFIX:-final_}"
EXP="${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/exp}/exp"
PY="${PY:-$HOME/nuplan-env/bin/python}"
LOGS="${TMPDIR:-/tmp}"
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
  for mode in nr r; do
    challenge=closed_loop_nonreactive_agents; [ $mode = r ] && challenge=closed_loop_reactive_agents
    for arm in hae scored; do
      planner=hae_planner; [ $arm = scored ] && planner=scored_hae_planner
      run "${PREFIX}val14_${mode}_${arm}" env SPLIT=val14 "$HERE/run_official.sh" "$planner" "$challenge" \
        "${PREFIX}val14_${mode}_${arm}" worker=ray_distributed worker.threads_per_node="$WORKERS" \
        "~main_callback.metric_summary_callback"
    done
  done
  for arm in hae scored; do
    planner=hae_planner; [ $arm = scored ] && planner=scored_hae_planner
    run "${PREFIX}ip_${arm}" env SCENARIOS=benchmark_scenarios NUPLAN_DATA_ROOT="${IP_DATA_ROOT:-${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/data}}" "$HERE/run_interplan.sh" "$planner" "${PREFIX}ip_${arm}" \
      worker=ray_distributed worker.threads_per_node="$WORKERS" "~main_callback.metric_summary_callback"
  done
fi

cd "$SIM" || exit 1
source_json="$LOGS/${PREFIX}scored_source.json"
printf '{"test": "candidate scoring version 3, pre-registered single test", "revision": "%s", "planner": "scored_hae_planner vs hae_planner, same commit and machine"}\n' \
  "$(git rev-parse HEAD)" > "$source_json"
"$PY" -m nuplan_official.val14_paired --out "$LOGS/${PREFIX}val14.json" --source "$source_json" \
  --pair "val14_nr=$EXP/${PREFIX}val14_nr_hae:$EXP/${PREFIX}val14_nr_scored" \
  --pair "val14_r=$EXP/${PREFIX}val14_r_hae:$EXP/${PREFIX}val14_r_scored" || failed=1
for part in holdout dev; do
  "$PY" -m nuplan_official.val14_paired --out "$LOGS/${PREFIX}ip_$part.json" --bases "nuplan_official/interplan_${part}_bases.txt" \
    --pair "interplan_$part=$EXP/${PREFIX}ip_hae:$EXP/${PREFIX}ip_scored" \
    --arm "hae=$EXP/${PREFIX}ip_hae" --arm "scored=$EXP/${PREFIX}ip_scored" --breakdown || failed=1
done
"$PY" - "$LOGS" "$PREFIX" <<'EOF' || failed=1
import json, sys
logs, prefix = sys.argv[1:]
val14 = json.load(open(f"{logs}/{prefix}val14.json"))
out = dict(source=val14["source"], pairs=dict(val14["pairs"]))
for part in ("holdout", "dev"):
    data = json.load(open(f"{logs}/{prefix}ip_{part}.json"))
    out["pairs"][f"interplan_{part}"] = data["pairs"][f"interplan_{part}"]
    out[f"interplan_{part}_breakdown"] = data["breakdown"]
pairs = out["pairs"]
v = [pairs["val14_nr"], pairs["val14_r"]]
h = pairs["interplan_holdout"]
out["verdict"] = dict(
    val14_improves=all(p["ci95"][0] > 0 for p in v),
    val14_no_more_at_fault=all(p["at_fault_cases"][1] <= p["at_fault_cases"][0] for p in v),
    interplan_holdout_passes=(h["new_road"] == 0 and h["new_at_fault"] == 0 and h["delta_cls"] >= 0))
json.dump(out, open("nuplan_official/scored_final.json", "w"), indent=1)
for name, p in pairs.items():
    print(f"{name:18s} dCLS {p['delta_cls']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]  road {p['road_failures']} "
          f"(+{p['new_road']})  at-fault {p['at_fault_cases']} (+{p['new_at_fault']})  n={p['n']}")
print("verdict:", out["verdict"])
EOF
exit "$failed"
