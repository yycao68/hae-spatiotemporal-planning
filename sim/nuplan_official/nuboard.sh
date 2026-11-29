#!/usr/bin/env bash
# nuBoard (the devkit's web viewer) on official runs: per scenario the map, ego, agents and our planned
# trajectory frame by frame, plus the metrics.
# Usage: sim/nuplan_official/nuboard.sh off_hae_planner_nr off_idm_planner_nr ...   (experiment names)
# then open http://localhost:5006 (NUBOARD_PORT changes the port).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export NUPLAN_DATA_ROOT="${NUPLAN_DATA_ROOT:-$HOME/data/nuplan/data}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$HOME/data/nuplan/maps}"
export NUPLAN_EXP_ROOT="${NUPLAN_EXP_ROOT:-$HOME/data/nuplan/exp}"
export PYTHONPATH="$HERE/..:${PYTHONPATH:-}"     # the saved logs hold the planner object
PY="${NUPLAN_PY:-$HOME/nuplan-env/bin/python}"
DEVKIT="${NUPLAN_DEVKIT_ROOT:-$HOME/nuplan-devkit}"
[ $# -ge 1 ] || { echo "usage: $0 <experiment name> [...]" >&2; exit 2; }
files=()
for name in "$@"; do
  f="$(ls -t "$NUPLAN_EXP_ROOT"/exp/"$name"/*/*/*.nuboard 2>/dev/null | head -1 || true)"
  [ -n "$f" ] || { echo "no .nuboard file under $NUPLAN_EXP_ROOT/exp/$name" >&2; exit 1; }
  files+=("$f")
done
joined="$(IFS=,; echo "${files[*]}")"
exec "$PY" "$DEVKIT/nuplan/planning/script/run_nuboard.py" scenario_builder=nuplan_mini \
  scenario_builder.db_files="$NUPLAN_DATA_ROOT/cache/mini" \
  "simulation_path=[$joined]" port_number="${NUBOARD_PORT:-5006}"
