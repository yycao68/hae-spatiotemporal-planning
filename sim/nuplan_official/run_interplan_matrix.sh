#!/usr/bin/env bash
# interPlan's 80 scenarios for every planner. Results: $NUPLAN_EXP_ROOT/exp/ip_<planner>/
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORKERS="${HAE_WORKERS:-9}"
PLANNERS="${PLANNERS:-pdm_closed_planner idm_planner hae_planner async_hae_planner no_hae_planner ssc_planner}"
failed=0
for p in $PLANNERS; do
  echo "$(date '+%F %T') start $p"
  "$HERE/run_interplan.sh" "$p" "ip_${p}" worker=ray_distributed worker.threads_per_node="$WORKERS" \
    "~main_callback.metric_summary_callback" > "${TMPDIR:-/tmp}/ip_${p}.log" 2>&1
  rc=$?
  echo "$(date '+%F %T') done  $p rc=$rc $(grep -Eo 'Number of failed simulations: [0-9]+' "${TMPDIR:-/tmp}/ip_${p}.log")"
  [ $rc = 0 ] || failed=1
done
exit "$failed"
