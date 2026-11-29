#!/bin/zsh
# Official nuPlan closed-loop runs on the mini logs: devkit IDM (non-reactive and reactive agents) and the
# devkit log-replay planner (non-reactive). Needs the official devkit in its own Python 3.9 environment:
#   git clone --depth 1 https://github.com/motional/nuplan-devkit ~/nuplan-devkit
#   /usr/bin/python3 -m venv ~/nuplan-env && ~/nuplan-env/bin/pip install 'pip<24.1' && ... (devkit requirements,
#   numpy==1.23.4, hydra-core==1.1.0rc1, urllib3<1.27, torch, ray) && ~/nuplan-env/bin/pip install --no-deps -e ~/nuplan-devkit
# Data layout: $NUPLAN_DATA_ROOT/nuplan-v1.1/splits/mini -> the 64 mini .db files, $NUPLAN_MAPS_ROOT with nuplan-maps-v1.0.json.
# Scenarios: the 14 challenge scenario types, at most 20 per type, >= 15 s, ego moves >= 1 m (161 mini scenarios, no shuffling).
export NUPLAN_DATA_ROOT=${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/official} NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$HOME/data/nuplan/maps}
export NUPLAN_EXP_ROOT=${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/official/exp} NUPLAN_DEVKIT_ROOT=${NUPLAN_DEVKIT_ROOT:-$HOME/nuplan-devkit}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAY_DISABLE_IMPORT_WARNING=1
PY=${NUPLAN_PYTHON:-$HOME/nuplan-env/bin/python}
cd $NUPLAN_DEVKIT_ROOT
run() {  # name mode planner
  PYTHONWARNINGS=ignore $PY nuplan/planning/script/run_simulation.py \
    +simulation=closed_loop_$2_agents planner=$3 \
    scenario_filter=nuplan_challenge_scenarios \
    scenario_filter.num_scenarios_per_type=20 scenario_filter.timestamp_threshold_s=15 \
    scenario_filter.ego_displacement_minimum_m=1 \
    scenario_builder=nuplan_mini worker=ray_distributed worker.threads_per_node=${HAE_WORKERS:-16} \
    experiment_name=$1 hydra.run.dir=$NUPLAN_EXP_ROOT/$1 > /tmp/nuplan_$1.log 2>&1
}
run idm_nonreactive nonreactive idm_planner
run idm_reactive reactive idm_planner
run logreplay_nonreactive nonreactive log_future_planner
