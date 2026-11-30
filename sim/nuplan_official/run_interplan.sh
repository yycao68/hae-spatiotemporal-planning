#!/usr/bin/env bash
# interPlan benchmark (Hallgarten et al., IROS 2024; https://github.com/mh0797/interPlan) with our planners.
# Usage: sim/nuplan_official/run_interplan.sh <planner> <experiment_name> [extra hydra overrides...]
#   planner: hae_planner | async_hae_planner | no_hae_planner | ssc_planner | pdm_closed_planner | idm_planner
# Needs: interPlan installed in the devkit environment (`pip install -e ~/interPlan --no-deps`) and the nuPlan
# v1.1 databases that contain its 13 base scenarios under $NUPLAN_DATA_ROOT/nuplan-v1.1/trainval
# (check with `~/nuplan-env/bin/python sim/nuplan_official/check_interplan_data.py`). The mini split does not.
# SCENARIOS=interplan10 (default; the paper's 80 scenarios) or benchmark_scenarios (all 335).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PLANNER="$1"; NAME="$2"; shift 2
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/data}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$HOME/data/nuplan/maps}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/exp}"
export PYTHONPATH="$HERE/..:${PYTHONPATH:-}"
PY="${NUPLAN_PY:-$HOME/nuplan-env/bin/python}"
INTERPLAN="${INTERPLAN_ROOT:-$HOME/interPlan}"
exec "$PY" "$INTERPLAN/interplan/planning/script/run_simulation.py" \
  +simulation=default_interplan_benchmark planner="$PLANNER" \
  scenario_filter="${SCENARIOS:-interplan10}" \
  experiment_name="$NAME" \
  "hydra.searchpath=[pkg://interplan.planning.script.config.common, pkg://interplan.planning.script.config.simulation, pkg://interplan.planning.script.experiments, file://$HERE/config/common, file://$HERE/config/simulation, pkg://tuplan_garage.planning.script.config.common, pkg://tuplan_garage.planning.script.config.simulation, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.config.simulation, pkg://nuplan.planning.script.experiments]" \
  "$@"
