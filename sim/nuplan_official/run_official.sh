#!/usr/bin/env bash
# Official nuPlan closed-loop simulation on the mini logs (Val14 scenario types).
# Usage: sim/nuplan_official/run_official.sh <planner> <challenge> <experiment_name> [extra hydra overrides...]
#   planner:   pdm_closed_planner | idm_planner | hae_planner | hae_async_planner
#   challenge: closed_loop_nonreactive_agents | closed_loop_reactive_agents
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PLANNER="$1"; CHALLENGE="$2"; NAME="$3"; shift 3
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/data}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$HOME/data/nuplan/maps}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/exp}"
export PYTHONPATH="$HERE/..:${PYTHONPATH:-}"
PY="${NUPLAN_PY:-$HOME/nuplan-env/bin/python}"
DEVKIT="${NUPLAN_DEVKIT_ROOT:-$HOME/nuplan-devkit}"
exec "$PY" "$DEVKIT/nuplan/planning/script/run_simulation.py" \
  +simulation="$CHALLENGE" planner="$PLANNER" \
  scenario_filter=mini_val14_types scenario_builder=nuplan_mini \
  scenario_builder.db_files="$NUPLAN_DATA_ROOT/cache/mini" \
  experiment_name="$NAME" \
  "hydra.searchpath=[file://$HERE/config/common, file://$HERE/config/simulation, pkg://tuplan_garage.planning.script.config.common, pkg://tuplan_garage.planning.script.config.simulation, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]" \
  "$@"
