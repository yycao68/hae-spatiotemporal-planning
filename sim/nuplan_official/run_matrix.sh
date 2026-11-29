#!/usr/bin/env bash
# Full official-protocol matrix on the mini logs (Val14 scenario types, 435 scenarios):
# every planner with non-reactive and reactive agents (PLANNERS="... log_future_planner" adds the log replay). Results: $NUPLAN_EXP_ROOT/exp/off_<planner>_<nr|r>/
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORKERS="${HAE_WORKERS:-9}"
PLANNERS="${PLANNERS:-pdm_closed_planner idm_planner hae_planner async_hae_planner no_hae_planner ssc_planner}"
failed=0
for p in $PLANNERS; do
  for c in nr r; do
    ch=closed_loop_nonreactive_agents; [ "$c" = r ] && ch=closed_loop_reactive_agents
    echo "$(date '+%F %T') start $p $c"
    "$HERE/run_official.sh" "$p" "$ch" "off_${p}_${c}" worker=ray_distributed worker.threads_per_node="$WORKERS" \
      "~main_callback.metric_summary_callback" > "${TMPDIR:-/tmp}/off_${p}_${c}.log" 2>&1
    rc=$?      # before any command substitution: $(date) would reset $?
    logfile="${TMPDIR:-/tmp}/off_${p}_${c}.log"
    failures=$(grep -Eo 'Number of failed simulations: [0-9]+' "$logfile")
    successes=$(grep -Eo 'Number of successful simulations: [0-9]+' "$logfile")
    echo "$(date '+%F %T') done  $p $c rc=$rc $failures"
    if [[ $rc != 0 || $failures != 'Number of failed simulations: 0' || ! $successes =~ ^Number\ of\ successful\ simulations:\ [1-9][0-9]*$ ]]; then
      failed=1
    elif [[ ${SPLIT:-mini} == mini && $successes != 'Number of successful simulations: 435' ]]; then
      failed=1
    fi
  done
done
exit "$failed"
