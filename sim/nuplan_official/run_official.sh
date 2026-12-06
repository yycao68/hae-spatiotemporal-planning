#!/usr/bin/env bash
# Official nuPlan closed-loop simulation on the mini logs (Val14 scenario types).
# Usage: sim/nuplan_official/run_official.sh <planner> <challenge> <experiment_name> [extra hydra overrides...]
#   planner:   pdm_closed_planner | idm_planner | log_future_planner (log replay) | hae_planner |
#              async_hae_planner | no_hae_planner | ssc_planner
#              hae_planner, async_hae_planner and no_hae_planner run the best profile of the Val14 study (comfort limits,
#              lateral shift, heading extent, turn limit); <name>_baseline gives the plain defaults of the paper's tables
#   challenge: closed_loop_nonreactive_agents | closed_loop_reactive_agents
# Comfort-limit ablation: append planner.hae_planner.comfort_a_max=2.2 planner.hae_planner.comfort_j_max=4.0
# (hae_planner and no_hae_planner only), experiment name off_hae_planner_c2.2_4.0_nr; with
# planner.hae_planner.comfort_a_min=-4.05 as well: off_hae_planner_c2.4_4.13_m4.05_nr (nuPlan's comfort thresholds).
# nuPlan-aligned profile of the full-Val14 comparison (README, ledger sec. 19), hae_planner only: append
# planner.hae_planner.comfort_a_max=2.2 planner.hae_planner.comfort_j_max=3.8 planner.hae_planner.comfort_a_min=-3.8
# planner.hae_planner.yaw_rate_max=0.85 planner.hae_planner.comfort_w_j=0.6
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PLANNER="$1"; CHALLENGE="$2"; NAME="$3"; shift 3
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/data}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$HOME/data/nuplan/maps}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/exp}"
export PYTHONPATH="$HERE/..:${PYTHONPATH:-}"
PY="${NUPLAN_PY:-$HOME/nuplan-env/bin/python}"
DEVKIT="${NUPLAN_DEVKIT_ROOT:-$HOME/nuplan-devkit}"
if [ "${SPLIT:-mini}" = val14 ]; then
  SCENARIOS=(scenario_filter=val14_split scenario_builder=nuplan)
elif [ "${SPLIT:-mini}" = proposal_train ]; then
  if [[ ! -d "${PROPOSAL_TRAIN_DBS:-}" ]]; then
    printf '%s\n' 'proposal_train requires an explicit staged PROPOSAL_TRAIN_DBS directory' >&2
    exit 2
  fi
  SCENARIOS=(scenario_filter=all_scenarios scenario_builder=nuplan "scenario_builder.db_files=$PROPOSAL_TRAIN_DBS")
else
  SCENARIOS=(scenario_filter=mini_val14_types scenario_builder=nuplan_mini
             scenario_builder.db_files="$NUPLAN_DATA_ROOT/cache/mini")
fi
# AEB_TRACKER=1 (opt-in, the AEB onset experiments): our planners' tagged emergency plans go through
# brake_intent.AEBReleaseTracker. Off (default), every planner uses the devkit LQR tracker, as PDM-Closed and
# IDM do and as in every reported official result.
case "${AEB_TRACKER:-0}:$PLANNER" in
  1:hae_planner|1:async_hae_planner|1:no_hae_planner|1:hae_planner_baseline|1:async_hae_planner_baseline|1:no_hae_planner_baseline|1:ssc_planner|1:corner_trial_planner|1:footprint_trial_planner)
    use_project_tracker=true
    for argument in "$@"; do
      case "$argument" in
        ego_controller=*|ego_controller.tracker=*|ego_controller.tracker._target_=*) use_project_tracker=false ;;
      esac
    done
    if [[ $use_project_tracker == true ]]; then
      set -- 'ego_controller.tracker._target_=nuplan_official.brake_intent.AEBReleaseTracker' "$@"
    fi ;;
esac
# SIM_LOG=0 (opt-in, score-only runs): no simulation_log callback; about 15 % less time per scenario and about 80 % less
# disk (measured on eight mini scenarios), but nuBoard and the per-step forensic scripts need the logs.
[ "${SIM_LOG:-1}" = 0 ] && set -- '~callback.simulation_log_callback' "$@"
exec "$PY" "$DEVKIT/nuplan/planning/script/run_simulation.py" \
  +simulation="$CHALLENGE" planner="$PLANNER" \
  "${SCENARIOS[@]}" \
  experiment_name="$NAME" \
  "hydra.searchpath=[file://$HERE/config/common, file://$HERE/config/simulation, pkg://tuplan_garage.planning.script.config.common, pkg://tuplan_garage.planning.script.config.simulation, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]" \
  "$@"
