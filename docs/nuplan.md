# nuPlan experiments

This page covers everything that needs the nuPlan devkit or nuPlan data: the devkit environment, the custom
closed-loop replay, the official closed-loop simulation, interPlan, Val14 and the opt-in experiments. Results
are in [RESULTS.md](../RESULTS.md) (sections 5-8).

## Environment and data

The nuPlan tools need Python 3.11, separate from the main Python 3.13 environment.

```bash
python3.11 -m venv ~/nuplan-env
git clone https://github.com/motional/nuplan-devkit ~/nuplan-devkit
~/nuplan-env/bin/pip install -e ~/nuplan-devkit --no-deps
git clone https://github.com/autonomousvision/tuplan_garage ~/tuplan_garage
~/nuplan-env/bin/pip install -e ~/tuplan_garage --no-deps
```

Install the devkit's `requirements.txt` (pinned, except NumPy 1.26.4; selenium is only needed for bokeh PNG
export) plus the dependencies it misses: `pytorch-lightning "sqlalchemy<2" guppy3 control rtree typer
nest-asyncio pyinstrument fiona msgpack tensorboard ray`. With Python 3.11, Hydra 1.1.0rc1 can fail at import;
an isolated overlay of `hydra-core==1.3.2`, `omegaconf==2.3.0` and `antlr4-python3-runtime==4.9.3` on
`PYTHONPATH` works. With NumPy 2, two changes outside this repository are needed: the devkit's
`controller/tracker/lqr.py` must convert three one-element arrays with `.item()`, and runs pass
`~main_callback.metric_summary_callback` (the plotting report needs bokeh 2; scores come from the aggregator).

Download the maps and logs from the nuPlan website (account and license required). Default locations used by
the scripts:

| Variable | Default | Contents |
|---|---|---|
| `NUPLAN_DATA_ROOT` | `~/data/nuplan/data` | `cache/mini/*.db` (mini split); `nuplan-v1.1/trainval/*.db` for full splits |
| `NUPLAN_MAPS_ROOT` | `~/data/nuplan/maps` | `nuplan-maps-v1.0.json` and one folder per map |
| `NUPLAN_EXP_ROOT` | `~/data/nuplan/exp` | simulation outputs |

The replay and the planner wrapper also need a lane cache per map, `~/data/nuplan/derived/<map>.npz`, written
once by `python3 sim/nuplan_map_cache.py` (needs shapely and pyproj). Without a cache for a map the wrapper
turns lane changes off.

## Custom closed-loop replay (`sim/nuplan_replay.py`)

The project's own protocol on the nuPlan **mini** logs: eight-second windows every 20 s, the expert's path as
the reference line, windows with turns over 30 deg skipped, planners fed past observations only (constant
velocity or constant acceleration; the logged future as an oracle reference), agents replaying the log or
following it with an IDM speed profile. The ego executes its plan exactly. Collisions use oriented boxes every
20 ms; an at-fault contact is one where the ego closes on an agent ahead, is more than 0.5 m off a lane centre,
or is hit by a follower within 3 s of entering its lane. Rates count windows, with intervals from a log-level
bootstrap.

```bash
cd sim
python3 nuplan_replay.py --workers 9 --pred cv --agents log --d0 1.662 --lat-buffer 0.2 \
    --planners decoupled,no_hae,hae,async_hae,ssc --out nuplan_results/cv_log_d01.66.json
~/nuplan-env/bin/python nuplan_replay.py --workers 9 --pred cv --agents log --d0 1.662 --lat-buffer 0.2 \
    --planners simple_planner,idm_planner --out nuplan_results/official_baselines_cv_log_d01.66.json
python3 nuplan_analysis.py      # rates and intervals for all twelve files -> nuplan_results/analysis.json
python3 nuplan_section6.py      # paired differences, events, lane-change split -> nuplan_results/section6.json
```

`run_batch.py` runs all six settings (CV with d0 = 1.66, 1.0 and 0.5 m; CA; IDM agents; oracle). The analyses
require all twelve files to contain the same 1,050 windows. For a quick check, write to a separate file
(`--logs 1 --out /tmp/replay-smoke.json`) and analyse it with `python3 nuplan_analysis.py /tmp/replay-smoke.json`;
running the analysis without arguments rewrites the archived report.

Two further planners run HAE-async in C++ (build the `hae_cpp` module first, see
[sim/latency](../sim/latency/README.md)): `cpp_async_hae` (C++ primary loop, Python escape ladder) and
`cpp_full_async_hae` (both in C++). `--cycle-iters <n>` gives HAE-async's primary loop an OSQP iteration budget per
cycle (opt-in; it needs `--out`). `python3 latency/compare_closed_loop.py <file> --b cpp_full_async_hae --ignore
backstop` compares two planners of one replay file window by window.

The devkit SimplePlanner and IDMPlanner (`nuplan_official_baselines.py`) run in the same replay with the
window's expert path as route (the windows carry no roadblock IDs) and the replay's virtual stop obstacles as
observations; IDM does not choose lane changes. These are custom-protocol scores, not challenge scores.

## Official closed-loop simulation (`sim/nuplan_official/`)

`hae_nuplan_planner.py` wraps HAE-sync (`hae_planner`), HAE-async (`async_hae_planner`), the coupled planner without
HAE (`no_hae_planner`) and SSC (`ssc_planner`) as devkit planners, run by
the devkit's `run_simulation` (LQR tracker on a kinematic bicycle, official metrics and CLS) next to PDM-Closed
(tuPlan Garage) and the devkit IDMPlanner. The default scenario filter `mini_val14_types` takes Val14's 14
scenario types, per-type cap and 15 s spacing from the mini logs: 435 scenarios.

Interface rules, all in the wrapper: the reference line is PDM-Closed's route centerline (curved, frozen per
scenario); the ego state is converted with the Frenet kinematics of that curved frame using the inertial
acceleration; planned headings follow the rear axle the tracker controls; the desired speed is capped by a
curvature limit (3 m/s^2 lateral, anticipated at 2 m/s^2); lane changes are offered only where the map's lane
graph has a neighbour lane over the look-ahead; red lights become stop lines; the planners replan every 0.2 s
from the measured position with the previous plan's speeds and accelerations while the tracked state stays
within 1 m, 0.5 m and 1 m/s of that plan; a plan that only creeps (below 0.5 m/s for 2 s) is executed as a stop.

```bash
# one run (from the repository root)
sim/nuplan_official/run_official.sh hae_planner closed_loop_nonreactive_agents off_hae_planner_nr \
    worker=ray_distributed worker.threads_per_node=9 "~main_callback.metric_summary_callback"
# every planner, both traffic modes (~3 h with 9 Ray workers; PLANNERS="..." selects)
sim/nuplan_official/run_matrix.sh
# summary with paired scenario-bootstrap intervals
~/nuplan-env/bin/python sim/nuplan_official/summarize.py --out /tmp/official.json
```

Planners: `pdm_closed_planner`, `idm_planner`, `hae_planner`, `async_hae_planner`, `no_hae_planner`,
`ssc_planner`, `log_future_planner` (log replay). Use a fresh `NUPLAN_EXP_ROOT` per matrix; the summarizer takes
the newest complete run per planner and mode and checks the 435 scenario IDs. A worker cannot mix `d0` or
`escape_ms`; use separate processes.

- **nuPlan comfort limits** (ablation): append `planner.hae_planner.comfort_a_max=2.4
  planner.hae_planner.comfort_j_max=4.13 planner.hae_planner.comfort_a_min=-4.05` (also for `no_hae_planner` and
  `async_hae_planner`) and name the run `off_hae_planner_c2.4_4.13_m4.05_nr`; only the nominal and L1 solves change
  (for HAE-async its primary L0 / L1 solves and its ladder's nominal and L1 solves).
- **Where the score is lost against PDM-Closed:** `~/nuplan-env/bin/python sim/nuplan_official/diagnose_vs_pdm.py
  <our run> <PDM-Closed run>` recomputes each scenario's CLS from its metrics and reports, per metric, the CLS our
  planner would gain with PDM-Closed's value, comfort failures by component and multiplier failures by scenario type.
- **Viewer:** `sim/nuplan_official/nuboard.sh off_hae_planner_nr off_idm_planner_nr` opens nuBoard at
  http://localhost:5006 with the map, agents, the planned trajectory and the metrics frame by frame.
- **Reading the scores:** the no-at-fault metric gives partial credit (one at-fault collision with a static
  object scores 0.5), so its mean is not a collision-free fraction; count affected scenarios from the per-scenario
  metrics instead.

## interPlan (`sim/nuplan_official/run_interplan.sh`)

[interPlan](https://github.com/mh0797/interPlan) (Hallgarten et al., IROS 2024) modifies nuPlan scenarios with
extra agents and changed goals so that lane changes, nudging and overtaking are required; its official split has
80 scenarios (10 per type). Our planners run in it through the same wrapper.

1. `git clone https://github.com/mh0797/interPlan ~/interPlan && ~/nuplan-env/bin/pip install -e ~/interPlan --no-deps`
2. Use the nuPlan v1.1 **test** databases, staged under `$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval` (the directory
   name is the devkit's, not the source split). Check them with
   `~/nuplan-env/bin/python sim/nuplan_official/check_interplan_data.py --filter interplan10` (80 IDs, 13 base
   scenarios in 7 logs; `--filter benchmark_scenarios` for all 335).
3. One planner: `sim/nuplan_official/run_interplan.sh hae_planner ip_hae_planner worker=ray_distributed
   worker.threads_per_node=9 "~main_callback.metric_summary_callback"`; all six:
   `sim/nuplan_official/run_interplan_matrix.sh`.

`summarize.py` is specific to the 435-scenario mini cohort; read interPlan scores from each run's aggregator
parquet or in nuBoard.

## Val14

Val14 is tuPlan Garage's `val14_split`: fixed scenario tokens from the nuPlan **val** logs (14 types, up to 100
per type, 15 s spacing). Only 12 of its 1,118 scenarios are in the mini logs, so it has not been run here. With
the val databases under `$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval`:

```bash
SPLIT=val14 sim/nuplan_official/run_official.sh pdm_closed_planner closed_loop_nonreactive_agents val14_pdm \
    worker=ray_distributed worker.threads_per_node=16
```

The same command runs `hae_planner`, `async_hae_planner`, `no_hae_planner` and `ssc_planner`; add
`scenario_filter.limit_total_scenarios=10` for a quick check.

## Opt-in experiments

All of these are off by default; the defaults reproduce every result in RESULTS.md. Outcomes are
summarized in [RESULTS.md, section 8](../RESULTS.md#8-opt-in-experiments-off-by-default). Each trial script
freezes its configuration, source digest, scenario IDs and log split in a manifest before running; use a new
output directory for every run.

| Experiment | How to enable | Script |
|---|---|---|
| Nominal acceleration cap / rising speed reference | `comfort_a_max`, `comfort_ref_rise` | `python -m nuplan_official.positive_comfort --cohort <runner_report.parquet> --root <dir> --workers 9` |
| Front-corner road-departure audit and shadow warning | offline, on a completed non-reactive matrix | `python -m nuplan_official.road_departure_audit`, `python -m nuplan_official.front_corner_warning [--actuator-aware]` |
| Reset the next replan after a corner warning | `corner_trial_planner` | `python -m nuplan_official.corner_reset_trial --cohort <...> --root <dir> --workers 9` |
| Release positive drive at braking onset | `AEB_TRACKER=1` for `run_official.sh` (our planners only); `DecoupledBaseline(model, release_on_detection=True)` | `python -m nuplan_official.onset_trial --source-root <matrix> --root <dir>` |
| Hard first-step braking in a confirmed AEB QP | `planner.hae_planner.sharp_aeb=true`; `CoupledSingleStageHAE(model, sharp_aeb=True)` | `python -m nuplan_official.onset_trial --compare-sharp ...`, `python -m nuplan_official.aeb_distance_audit ...` |
| Static-obstacle bypass | `planner.hae_planner.static_bypass=true` (also `ssc_planner`) | `run_interplan.sh` with the override |
| Per-cycle OSQP iteration budget of HAE-async's primary loop (hard cycle-time bound) | `nuplan_replay.py --cycle-iters <n>`; `CoupledAsyncHAE.CYCLE_ITERS = n` | [sim/latency](../sim/latency/README.md#per-cycle-iteration-budget-opt-in) |

Run the modules with the devkit Python and `sim/` on `PYTHONPATH`
(`export PYTHONPATH="$PWD/sim${PYTHONPATH:+:$PYTHONPATH}"` from the repository root).
