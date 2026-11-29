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
HERE=${0:A:h}
# our planners (official_nuplan_planner.py): the devkit finds its Hydra config through a symlink into its planner
# config group, and the Ray workers import the module through PYTHONPATH
export PYTHONPATH=$HERE${PYTHONPATH:+:$PYTHONPATH}
ln -sf $HERE/official_nuplan_config/planner/hae_bridge_planner.yaml \
  $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/config/simulation/planner/hae_bridge_planner.yaml
cd $NUPLAN_DEVKIT_ROOT
run() {  # name mode planner [extra hydra overrides]
  local name=$1 mode=$2 planner=$3; shift 3
  PYTHONWARNINGS=ignore $PY nuplan/planning/script/run_simulation.py \
    +simulation=closed_loop_${mode}_agents planner=$planner "$@" \
    scenario_filter=nuplan_challenge_scenarios \
    scenario_filter.num_scenarios_per_type=20 scenario_filter.timestamp_threshold_s=15 \
    scenario_filter.ego_displacement_minimum_m=1 \
    scenario_builder=nuplan_mini worker=ray_distributed worker.threads_per_node=${HAE_WORKERS:-16} \
    experiment_name=$name hydra.run.dir=$NUPLAN_EXP_ROOT/$name > /tmp/nuplan_$name.log 2>&1
}
what=${1:-all}     # baselines | ours | comfort | all
if [[ $what == baselines || $what == all ]]; then
  run idm_nonreactive nonreactive idm_planner
  run idm_reactive reactive idm_planner
  run logreplay_nonreactive nonreactive log_future_planner
fi
if [[ $what == comfort ]]; then   # tighter QP acceleration / jerk bounds (nuPlan comfort: 2.4 m/s^2, 4.13 m/s^3), non-reactive
  for lim in "2.2 4.0" "2.0 3.5"; do
    set -- ${=lim}
    for p in no_hae hae; do
      run ${p}_c${1}_${2}_nonreactive nonreactive hae_bridge_planner planner.hae_bridge_planner.planner=$p \
        planner.hae_bridge_planner.comfort_a_max=$1 planner.hae_bridge_planner.comfort_j_max=$2
    done
  done
fi
if [[ $what == ours || $what == all ]]; then
  for mode in nonreactive reactive; do
    for p in ${=HAE_PLANNERS:-decoupled no_hae hae async_hae ssc}; do
      run ${p}_$mode $mode hae_bridge_planner planner.hae_bridge_planner.planner=$p
    done
  done
fi
