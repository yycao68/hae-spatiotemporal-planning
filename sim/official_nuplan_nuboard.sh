#!/bin/zsh
# nuBoard (the devkit's web viewer) on official runs: per scenario the map, ego, agents and our planned trajectory
# frame by frame, plus the metrics. Usage: ./official_nuplan_nuboard.sh hae_nonreactive idm_nonreactive ...
# then open http://localhost:5006 (NUBOARD_PORT to change it).
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/official} NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$HOME/data/nuplan/maps}
export NUPLAN_EXP_ROOT=${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/official/exp} NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$HOME/nuplan-devkit}
PY=${NUPLAN_PYTHON:-$HOME/nuplan-env/bin/python}
HERE=${0:A:h}
export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}     # the saved logs hold the planner object
(( $# )) || { echo "usage: $0 <experiment name> [...]" >&2; exit 2; }
files=()
for name in "$@"; do
  found=($NUPLAN_EXP_ROOT/exp/$name/*/*/*.nuboard(N.om[1]))
  [[ -n $found ]] || { echo "no .nuboard file under $NUPLAN_EXP_ROOT/exp/$name" >&2; exit 1; }
  files+=($found)
done
cd $NUPLAN_DEVKIT_ROOT
exec $PY nuplan/planning/script/run_nuboard.py scenario_builder=nuplan_mini \
  "simulation_path=[${(j:,:)files}]" port_number=${NUBOARD_PORT:-5006}
