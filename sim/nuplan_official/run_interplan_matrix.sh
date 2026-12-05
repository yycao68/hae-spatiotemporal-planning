#!/usr/bin/env bash
# interPlan for every planner: SCENARIOS=interplan10 (default, 80 scenarios) or benchmark_scenarios (all 335).
# Results: $NUPLAN_EXP_ROOT/exp/<PREFIX><planner>/ (PREFIX defaults to ip_; use a new prefix for a rerun so the
# archived runs are not overwritten, e.g. PREFIX=ip_tuned_ for the tuned planner configurations).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORKERS="${HAE_WORKERS:-9}"
PREFIX="${PREFIX:-ip_}"
PLANNERS="${PLANNERS:-pdm_closed_planner idm_planner hae_planner async_hae_planner no_hae_planner ssc_planner}"
failed=0
for p in $PLANNERS; do
  echo "$(date '+%F %T') start $p"
  "$HERE/run_interplan.sh" "$p" "${PREFIX}${p}" worker=ray_distributed worker.threads_per_node="$WORKERS" \
    "~main_callback.metric_summary_callback" > "${TMPDIR:-/tmp}/${PREFIX}${p}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') done  $p rc=$rc $(grep -Eo 'Number of failed simulations: [0-9]+' "${TMPDIR:-/tmp}/${PREFIX}${p}.log")"
  [ $rc = 0 ] || failed=1
done
exit "$failed"
