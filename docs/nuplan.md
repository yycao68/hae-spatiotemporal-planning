# nuPlan experiments

This page covers everything that needs the nuPlan devkit or nuPlan data: the devkit environment, the custom
closed-loop replay, the official closed-loop simulation, interPlan, Val14 and the opt-in experiments. Results
are in [RESULTS.md](../RESULTS.md) (sections 6-8) and [the archive](results_archive.md) (section 5).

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

The archived `official_results.json` holds the untuned runs under the plain planner keys and the tuned defaults under
`*_tuned` keys. Add tuned runs from a second matrix (`PLANNERS="hae_planner async_hae_planner no_hae_planner"`, its own
`NUPLAN_EXP_ROOT`) with `summarize.py --add-tuned <that NUPLAN_EXP_ROOT>`; a full `summarize.py` into the same file refuses
to drop the `*_tuned` keys, so give it a new `--out`.

- **nuPlan comfort limits** (ablation): append `planner.hae_planner.comfort_a_max=2.4
  planner.hae_planner.comfort_j_max=4.13 planner.hae_planner.comfort_a_min=-4.05` (also for `no_hae_planner` and
  `async_hae_planner`) and name the run `off_hae_planner_c2.4_4.13_m4.05_nr`; only the nominal and L1 solves change
  (for HAE-async its primary L0 / L1 solves and its ladder's nominal and L1 solves).
- **Where the score is lost against PDM-Closed:** `~/nuplan-env/bin/python sim/nuplan_official/diagnose_vs_pdm.py
  <our run> <PDM-Closed run>` recomputes each scenario's CLS from its metrics and reports, per metric, the CLS our
  planner would gain with PDM-Closed's value, comfort failures by component and multiplier failures by scenario type.
- **Faster score-only runs:** `SIM_LOG=0 sim/nuplan_official/run_official.sh ...` drops the simulation-log callback: about 15 %
  less time per scenario and about 80 % less disk (eight mini scenarios, one process). In a profile of four mini scenarios the
  planner took about 40 % of the (profiled) time, `propagate` 23 %, the end-of-run callbacks 18 %, initialization 13 % and
  `get_planner_input` 7 %; unprofiled the planner is about a quarter of the Val14 wall time and about 3 % on interPlan.
- **C++ primary loop** (`planner.async_hae_planner.cpp=true`, HAE-Async only): the tuned planner's primary loop runs in the
  `hae_cpp` module (`sim/latency/cpp`, adapter `sim/nuplan_official/cpp_backend.py`) with its comfort QP, nominal braking
  bound, lateral-shift offsets, turn-limit acceleration cap and heading margin; the off-loop escape ladder stays the Python
  oracle. Build once: `cmake -S sim/latency/cpp -B sim/latency/cpp/build -DHAE_PYTHON=ON -DHAE_CLARABEL=OFF
  -DPython_EXECUTABLE=$(which python3) && cmake --build sim/latency/cpp/build -j` (needs CMake and pybind11 for that Python).
  Same decisions as Python on the mini scenarios; see `sim/latency/README.md` for the measured agreement and time.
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

### Tuned runs and the development / hold-out split (pre-registered 2026-12-05)

The tuned configurations (the defaults of `hae_planner`, `async_hae_planner`, `no_hae_planner`) were chosen on mini,
Singapore and Val14, never on interPlan, so one run of them on all 335 scenarios is a held-out test. It is run once
and reported whatever the outcome ([RESULTS.md, section 7](../RESULTS.md)):

```bash
SCENARIOS=benchmark_scenarios PREFIX=ip_ sim/nuplan_official/run_interplan_matrix.sh   # six default arms
# the archived runs: <root>/<cohort>/exp/ip_<arm> with <root>/<cohort>/summary.json (hae, hae_bypass, async_hae,
# no_hae, ssc, ssc_bypass, idm, pdm_closed for interplan10 and benchmark_scenarios)
cd sim && ~/nuplan-env/bin/python -m nuplan_official.interplan_tuned --root <root> --out nuplan_official/interplan_tuned.json
```

`interplan_tuned.json` holds every arm and the paired differences for both cohorts and, for the 335 scenarios, the same
tables on the development and on the hold-out bases. Single arms can also be compared with
`val14_paired --bases nuplan_official/interplan_dev_bases.txt` (or `interplan_holdout_bases.txt`) and `--breakdown`.

Any change made to improve interPlan is developed only on the 10 development bases (244 scenarios,
`interplan_dev_bases.txt`) and confirmed once on the 4 hold-out bases (91 scenarios, `interplan_holdout_bases.txt`).
It is adopted only if, on the hold-out bases, it adds no drivable-area failure and no at-fault case and does not lower
the mean score; the hold-out result is reported either way. The tuned HAE-Sync has no drivable-area failure and no
at-fault case on the hold-out bases (score 57.2), so the hold-out test mainly guards against regressions.


### Where HAE-Sync loses on interPlan, and the development loop (2026-12-05)

From `interplan_tuned.json` (tuned defaults, all 335 scenarios) and the candidate-scoring test (`scored_final.json`).
On the 10 development bases tuned HAE-Sync scores 49.8 against PDM-Closed's 70.9: 54 against 12 road failures and 40
against 18 no-progress scenarios, but 2 against 7 at-fault cases. The failures follow the map, not the traffic: the
three other-agent modifiers give identical counts, and the left / right navigation goals (lane changes) hold 45 of the
54 road failures. One base, `18089089fbd655a5`, fails road compliance in 18 of its 27 variants (PDM-Closed: none),
about 4.8 points of the benchmark mean; `9e7581ef72155c9f` adds 6 road failures and 11 no-progress scenarios. Candidate
scoring took the development bases from 49.8 to 54.7 (road 54 -> 49, no-progress 40 -> 31), mostly on these two bases
(18089089: road 18 -> 12; 9e7581ef: no-progress 11 -> 2, but road 6 -> 9); `6dd20642`, `a457677a` and `c710330e` did
not change (6, 6 and 9 road failures).

The development loop runs on the M5 (interPlan needs the test databases); every comparison it writes is restricted to
the development bases:

```bash
PDM_RUN=<root>/exp/<pdm interPlan run> sim/nuplan_official/run_interplan_dev.sh
# default arms: pdm_closed_planner, hybrid_pdm_hae_planner, scored_hae_planner, hae_planner; set ARMS / PAIRS for others
# -> sim/nuplan_official/interplan_dev/ipdev_pairs.json (paired CLS on the development bases, per-base breakdown) and,
#    with PDM_RUN, ipdev_<arm>_gap.{json,txt} (gap_breakdown --bases ... --logs: road departures against the ego's
#    offset and heading error, comfort failures against recovery)
```

A change is then confirmed once on the hold-out bases by the rule above. The default arms use the current
`hae_planner` and `scored_hae_planner`, which now include `route_end_stop`; the figures above predate it.

## Val14

Val14 is tuPlan Garage's `val14_split`: 1,118 fixed scenario tokens from the nuPlan **val** logs (14 types, up to 100
per type, 15 s spacing). Only 12 of them are in the mini logs. With the val databases under
`$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval`:

```bash
SPLIT=val14 sim/nuplan_official/run_official.sh pdm_closed_planner closed_loop_nonreactive_agents val14_pdm \
    worker=ray_distributed worker.threads_per_node=16
```

The same command runs `hae_planner`, `async_hae_planner`, `no_hae_planner` and `ssc_planner` (and the `*_baseline`
configs below); add `scenario_filter.limit_total_scenarios=10` for a quick check. The wrapper needs the lane cache
`~/data/nuplan/derived/<map>.npz` of each map in the data; for a map without a cache it turns lane changes off.

### Results (all 1,118 scenarios, official CLS out of 100, non-reactive / reactive)

The complete tables (metric means, paired intervals, per-planner counts) are generated into
[RESULTS.md, section 10](../RESULTS.md#10-full-val14-1118-scenarios); the development studies behind the settings
are in [section 11 of the archive](results_archive.md#11-development-studies-behind-the-val14-profile-mini-and-singapore).

With the untuned settings, PDM-Closed leads HAE-Sync by 18.90 / 18.15 points (paired log-bootstrap 95 % intervals
[16.59, 21.34] and [16.00, 20.35]); HAE-Async minus HAE-Sync is -0.15 [-0.89, 0.61] / -0.10 [-0.95, 0.72]. Road
compliance is the largest contributor to the gap in both modes. The opt-in settings of the next table were developed
afterwards, each run against the preceding one:

| HAE-Sync setting (cumulative) | NR CLS | R CLS | Gap to PDM-Closed (NR / R) |
|---|---:|---:|---:|
| Untuned | 73.94 | 73.97 | 18.90 / 18.15 |
| + comfort limits | 76.63 | 77.01 | 16.21 / 15.12 |
| + lateral shift | 78.00 | 78.64 | 14.85 / 13.49 |
| + `turn_limit` | 80.79 | 81.96 | 12.06 / 10.17 |
| + `heading_extent` (tuned profile) | 81.19 | 83.23 | 11.65 / 8.90 |

| Planner | NR CLS | R CLS | Road failures NR / R | At-fault scenarios NR / R | No-progress NR / R |
|---|---:|---:|---:|---:|---:|
| PDM-Closed | 92.84 | 92.13 | 4 / 6 | 23 / 26 | 10 / 10 |
| HAE-Sync, tuned profile | 81.19 | 83.23 | 55 / 51 | 74 / 41 | 30 / 36 |
| HAE-Async, tuned profile | 80.82 | 82.73 | 51 / 49 | 83 / 48 | 32 / 37 |
| No HAE, tuned profile | 81.32 | 81.85 | 50 / 59 | 88 / 78 | 20 / 17 |
| HAE-Async, untuned | 73.80 | 73.88 | 114 / 125 | 98 / 83 | 27 / 27 |

HAE-Async gains +7.02 [+5.32, +8.72] / +8.86 [+7.03, +10.72] from the profile and differs from HAE-Sync by
-0.37 [-1.20, +0.46] / -0.50 [-1.26, +0.30]. HAE-Sync minus No HAE is -0.13 [-1.48, +1.26] (NR) and +1.38
[+0.13, +2.69] (R): with the profile the recovery levels make no measurable difference in non-reactive traffic and
help in reactive traffic (41 against 78 at-fault scenarios) at the cost of more no-progress scenarios (36 against 17)
and a lower comfort pass rate (0.854 against 0.938). Per-scenario outcomes are archived in
`sim/nuplan_official/{comfort_val14,lateral_shift_val14,turn_limit_val14,val14_best_profile}.json`.

Tracker: the runs above used the project's `AEBReleaseTracker` (the old `run_official.sh` default). The merged
`run_official.sh` uses the devkit LQR tracker unless `AEB_TRACKER=1` is set, so set it to reproduce these numbers. A rerun of
the tuned profile with the LQR tracker (the control of the cut-in check) scored 81.02 / 83.08 (-0.18 / -0.15 points, intervals include zero;
[RESULTS.md, section 10](../RESULTS.md#10-full-val14-1118-scenarios)). `cutin_relax=0.5` changed +0.06 / +0.04 points on the same
source (intervals include zero) and stays off.

Final code, LQR tracker: the three tuned defaults were run once each per mode on one frozen source (a separate run from
the cut-in control above, hence 83.07 rather than 83.08 reactive)
(`val14_tuned_final.json`, `val14-tuned-20261205`, source `a8cf293`; the eleventh look at Val14, not a holdout):

| Planner (devkit LQR tracker) | NR CLS | R CLS | Road failures NR / R | At-fault scenarios NR / R | No-progress NR / R |
|---|---:|---:|---:|---:|---:|
| PDM-Closed | 92.84 | 92.13 | 4 / 6 | 23 / 26 | 10 / 10 |
| HAE-Sync, tuned | 81.02 | 83.07 | 57 / 53 | 75 / 45 | 31 / 36 |
| HAE-Async, tuned | 80.92 | 82.71 | 51 / 49 | 79 / 47 | 33 / 38 |
| No HAE, tuned | 81.46 | 81.95 | 50 / 59 | 86 / 77 | 20 / 17 |

Tuned HAE-Sync gains +7.07 [+5.53, +8.67] / +9.09 [+7.55, +10.66] over untuned and trails PDM-Closed by 11.83 / 9.06
(intervals -13.93 to -9.83 and -10.91 to -7.27). HAE-Sync minus No HAE is -0.44 [-1.87, +0.96] / +1.12 [-0.15, +2.47] and
HAE-Async minus HAE-Sync -0.10 [-0.97, +0.77] / -0.36 [-1.16, +0.47]: not separable in CLS.

Caveat: Val14 was examined eleven times while these settings were developed (the tenth was the cut-in check, the eleventh the
rerun of the tuned defaults on the final code), so none of these rows is an independent
holdout. The settings were chosen on the mini logs, on Singapore training drives and on a development split of
Val14-disjoint mini logs first. The tuned profile (`comfort_a_max=2.2`, `comfort_j_max=3.8`, `comfort_a_min=-3.8`,
`yaw_rate_max=0.85`, `comfort_w_j=0.6`, `lateral_shift=true`, `shift_tracking=0.5`, `heading_extent=true`,
`turn_limit=true`) is now the default of `hae_planner`, `async_hae_planner` and `no_hae_planner`; the previous settings
(called untuned; this profile is called tuned) are kept as `hae_planner_baseline`, `async_hae_planner_baseline` and `no_hae_planner_baseline`, and the RESULTS.md rows
not labelled tuned were produced with those (the Val14 option rows with the listed options switched on); the tuned rows of
[RESULTS.md](../RESULTS.md) (sections 6 and 10) use the tuned profile above. The Python constructors keep their old defaults.

**`route_end_stop` (added to the tuned HAE-Sync defaults after these results).** Where the route's lanes end, the reference line is extended straight and the ego could drive on off the road; `route_end_stop=true` puts a stop line at the end of the route's lanes instead. It was developed on the interPlan development bases and passes the hold-out adoption rule (`sim/nuplan_official/route_end_stop.json`, paired with the tuned HAE-Sync run of the candidate-scoring test, same machine). All 335 interPlan scenarios: +3.39 [-0.21, +7.97], road failures 54 -> 39 (none new), at-fault 2 -> 2, no-progress 47 -> 47; development bases (244): 49.83 -> 54.21 (+4.38 [+1.15, +12.25]); hold-out (91): 57.15 -> 57.90 (+0.74 [-3.08, +5.15]), no road, at-fault or no-progress case new. Mini (435): +0.07 [0.00, +0.23] non-reactive and +0.07 [0.00, +0.23] reactive, 4 scenarios changed in each, no failure count changed. Val14 (1,118): -0.07 [-0.27, +0.09] non-reactive and -0.01 [-0.19, +0.23] reactive (24 and 23 scenarios changed; road failures 57 -> 57 and 53 -> 52, no-progress unchanged); non-reactive at-fault cases 75 -> 77 (two new, one of them in a scenario that already scored 0), reactive 45 -> 45. On the 434 Val14-disjoint mini scenarios (this repository's runs) it changed 6 non-reactive and 3 reactive scenarios: +0.07 [-0.00, +0.23] and +0.07 [+0.00, +0.23] points, with no road, at-fault or no-progress count changed in either mode. It is on in `hae_planner` and `scored_hae_planner` only; `async_hae_planner`, `no_hae_planner` and the `*_baseline` configs keep it off. With the same setting switched on for HAE-Async (C++ loop) and No HAE (same code and machine): Val14 changes are all within the intervals (CLS +0.09 / -0.01 and -0.03 / -0.01, NR / R); mini +0.00 (1 scenario) and +0.19 / +0.20; interPlan 335: HAE-Async +3.00 [-0.25, +6.65] (road failures 54 -> 39, none new; two new at-fault cases in scenarios that scored 0 before), No HAE +4.06 [+0.20, +9.28] (road failures 57 -> 42, at-fault 22 -> 16). These planners keep it off by default until their documented results are rerun with it. It has no measurable effect on Val14. **Every tuned result in this document and in RESULTS.md was produced without it** (Val14 81.02 / 83.07, the tuned mini and interPlan runs, the candidate-scoring test); to reproduce them, add `planner.hae_planner.route_end_stop=false` (or `planner.scored_hae_planner.route_end_stop=false`). Comparisons between the tuned HAE-Sync and the tuned HAE-Async or No HAE need the same setting on both sides.

## Candidate scoring (`scored_hae_planner`, opt-in, under evaluation)

`nuplan_official/scored_planner.py` keeps HAE-Sync (tuned profile) as the generator and the recovery layer and adds a
PDM-style selection step in nominal cycles. HAE's plan is forward-simulated with tuPlan Garage's PDMSimulator (LQR
tracker + kinematic bicycle, 4 s) and scored with its PDMScorer. If the scorer flags it (a hard multiplier below 1 or a
TTC infraction) on two consecutive checks, alternatives of the same lane topology (lateral target +-0.35 / +-0.75 m,
speed x1 / 0.8 / 0.6, solved on a private QP with the same limits, no backstop, 500 iterations) are scored with it and
one replaces it only if it removes the problem; among equally good fixes the alternative already followed is kept.
Recovery cycles are never changed.

```bash
sim/nuplan_official/run_official.sh scored_hae_planner closed_loop_nonreactive_agents <name> worker=ray_distributed
```

Development on the 434 Val14-disjoint official-mini scenarios against tuned HAE-Sync (`hae_planner`, before
`route_end_stop` was on by default), same machine:
CLS +1.10 [-0.40, +2.83] non-reactive and +1.17 [-0.01, +2.53] reactive; road failures 14 -> 11 and 12 -> 10;
at-fault scenarios 10 -> 8 and 10 -> 6; progress unchanged; comfort 0.876 -> 0.857 (non-reactive). The selection step
costs a median 20-21 ms per replan; cycles that search all alternatives reach 211-242 ms at p99 (1-2 % of cycles over
200 ms; simulated time stands still during planning).

**Final test (pre-registered 2026-12-05).** The setting (version 3, commit `0b6b0da`) is frozen and tested once, with
the val databases, against tuned HAE-Sync run on the same commit and machine; the result is reported whatever it is:

```bash
sim/nuplan_official/run_scored_final.sh     # Val14 NR and R, interPlan 335, both arms; -> nuplan_official/scored_final.json
```

* Val14 (the twelfth look at it): candidate scoring is said to *improve* HAE-Sync only if the lower end of the 95 %
  log-resampled interval of the CLS change is above zero in both traffic modes; at-fault cases must not increase in
  either mode. Otherwise the result is reported as no established difference.
* interPlan: judged on the 4 hold-out bases only, by the adoption rule above (no new drivable-area failure, no new
  at-fault case, mean score not lower); the development bases are reported alongside.

`scored_final.json` holds the pairs, the interPlan breakdowns and these three checks (`verdict`). Whatever the outcome,
`scored_hae_planner` stays an opt-in configuration; the paper's planner is unchanged.

**Result of the final test** (`scored_final.json`, run on the M5 at `934bf6c`; the planner is version 3 unchanged).
All three pre-registered checks pass. Against tuned HAE-Sync on the same commit and machine:

| Comparison | CLS change [95 % interval] | Road failures | At-fault scenarios | No-progress |
|---|---:|---:|---:|---:|
| Val14 NR (1,118) | +1.81 [+0.86, +2.77] | 57 -> 51 (+7 / -13) | 75 -> 68 (+10 / -17) | 31 -> 29 |
| Val14 R (1,118) | +1.27 [+0.36, +2.18] | 53 -> 51 (+8 / -10) | 45 -> 37 (+6 / -14) | 36 -> 32 |
| interPlan hold-out bases (91) | +2.39 [-0.00, +7.35] | 0 -> 0 | 0 -> 0 | 7 -> 7 |
| interPlan development bases (244, reference) | +4.91 [-0.05, +9.74] | 54 -> 49 | 2 -> 2 | 40 -> 31 |

With `route_end_stop` on in both (the default since `b074c94`; `nuplan_official/route_end_stop.json`): candidate scoring against tuned HAE-Sync is Val14 NR +1.76 [+0.82, +2.71] and R +1.20 [+0.31, +2.08] (at-fault 77 -> 70 and 45 -> 37, road failures 57 -> 50 and 52 -> 51), interPlan (335) +3.31 [+0.70, +6.89] (road failures 39 -> 37, at-fault 2 -> 2, no-progress 47 -> 38). Candidate scoring with it on, against candidate scoring without it: Val14 NR -0.12 [-0.34, +0.05], R -0.08 [-0.14, -0.04], interPlan +2.48 [-0.97, +7.80].

So, by the registered criteria, candidate scoring improves HAE-Sync on Val14 (the twelfth look) and passes the
interPlan hold-out rule; it stays an opt-in configuration. The gap to PDM-Closed narrows from 11.8 / 9.1 to about
10.0 / 7.8 points.

### Development after the final test (mini, Val14-disjoint; not tested on Val14)

`nuplan_official/gap_breakdown.py` splits the gap to a reference planner by metric, scenario type and failure, and with
`--logs` relates comfort failures to recovery and road departures to the ego's offset and heading error:

```bash
cd sim && ~/nuplan-env/bin/python -m nuplan_official.gap_breakdown --run <exp>/exp/<run> --reference <exp>/exp/<pdm run> \
    [--exclude val14_tokens.txt] [--logs] --out gap.json
```

On the 434 mini scenarios (tuned HAE-Sync against PDM-Closed, 88.2 against 94.2 NR): drivable area 2.0 points, TTC 1.1,
comfort 1.1 (24 of 26 longitudinal-acceleration failures come from recovery braking below -4.05 m/s^2), no-progress 0.4,
collisions 0.3. 13 of the 14 road departures leave on the side the ego is offset toward, 9 of them in nominal cycles; in
10 turn scenarios the car swings laterally by about +-1 m at level 0 (5 of the 14 departures). The scorer of candidate
scoring flags 10 of the 11 departures it does not remove about 4 s ahead, but its alternatives rarely stay on the road.

* PDM-style path candidates (the lane centre shifted by 0, +-0.5, +-1 m and the current offset, executed as the
  tracker rollout) were tried on top of version 3 and removed: -0.84 [-2.48, +0.65] NR and -1.18 [-2.34, -0.25] R
  against version 3, road failures 11 -> 14 and 10 -> 14.
* `stitch_blend` (removed): a stitched plan state took a share of the measured lateral speed, to let the planner see
  the drift behind the +-1 m swing. On the 19 mini scenarios with a departure or a swing, 0.5 gave road failures 14 -> 9,
  but on every full set it was worse: mini development set -1.94 [-4.05, -0.12] NR and -2.76 [-4.86, -0.87] R
  (no-progress 6 -> 20 and 5 -> 19, at-fault +6 / +4), interPlan development bases -9.85 [-33.44, -2.00] for HAE-Sync
  (road failures 39 -> 57) and -3.53 [-16.49, +6.52] for candidate scoring (`route_end_stop.json`). Why: the measured
  lateral speed carries the tracked car's heading error and tracker noise, so the QP's entry state often violates its
  hard heading row (|l_dot| <= 0.3 v plus the entry allowance) and lateral corridor. Non-optimal nominal cycles rose
  from 4.1 % to 9.7 % on mini NR (from 7.5 % to 44-95 % of cycles once |l_dot| / v exceeds 0.1), level-3 emergency
  cycles from 61 to 1,400 and level-4 stops from 1,187 to 1,681; the braking lowers v, raising |l_dot| / v further, and
  the car stops (no-progress) or the emergency manoeuvres collide or, in interPlan's dense low-speed lane changes,
  leave the road. The 19-scenario gain came from stopping before the edge. Lesson: the QP's entry state must stay
  consistent with its own constraints (hence stitching); the swing is left to selection through a tracker model
  (candidate scoring, the hybrid below).

### The heading mismatch behind HAE-Sync's road departures (diagnosis and four attempts, none adopted)

All on the mini development set; scratch planners, no code kept. Reference run: HAE-Sync with the current defaults.

* **D0, what goes wrong.** In the 3 s before each road departure (14 NR / 12 R), the plans stay within the steering
  limits (curvature 0.085 1/m median against a 0.20 limit; 5.6 % / 4.5 % of those cycles exceed the curvature limit,
  against 0-1 % in ordinary turns), but the car points away from the lane: measured heading error 0.16 / 0.15 rad median,
  0.33 / 0.32 p90, while the plan's implied heading atan(l_dot / s_dot) is 0.03 rad median. The gap is twice that of
  ordinary turns (0.19 against 0.08 rad NR), and the tracking error after 1 s doubles (0.23 against 0.11 m). The QP plans
  as if the car were aligned with the lane.
* **D1, why feeding the measured heading in fails.** With `stitch_blend` (half the measured lateral speed), nominal
  QP results on 19 affected scenarios: steering_violation 27 -> 485 (the first-step road-wheel angle / rate check,
  retried with gentler lateral jerk), truly infeasible solves unchanged (213 -> 189). The measured l_dot with the plan's
  l_ddot implies a curvature the car does not have.
* **H1': the whole measured lateral state (l, l_dot, l_ddot) at the stitch.** Worse: 17.6 -> 5.3 points on the 19
  scenarios, steering violations 1,038, level-4 stops 97 -> 616, at-fault 2 -> 6, no-progress 0 -> 6. The measured
  lateral acceleration (body acceleration plus yaw rate x speed) is too noisy to start a plan from.
* **H1'': a soft pull w (l_dot_1 - measured l_dot)^2 in the QP cost (the entry stays the plan's).** Feasibility kept,
  no effect: w = 2: 17.6 (unchanged), w = 10: 15.8, w = 50: 6.4 with road failures 14 -> 16; heading gap 0.139 -> 0.132 at
  best.
* **Output headings along the lane (as PDM-Closed's path proposals), planned positions unchanged.** Worse: 17.6 -> 9.2,
  infeasible solves 213 -> 629, level-4 stops 97 -> 230; the heading gap unchanged (0.139 -> 0.138). The heading moves the
  rear-axle reference the LQR tracks, and the car ends in states the next QP cannot solve.

Conclusion: the mismatch is not fixed through the QP's entry state, its cost or the output headings; it most likely
arises in how the devkit's LQR tracker follows the plan in turns. The remedies that work select among trajectories by
simulating them through a tracker model (candidate scoring against HAE-Sync, the hybrid below against PDM-Closed). Also
tried and not kept: HAE-Sync's QP steered by PDM-Closed's choice (each cycle the best PDM proposal's lateral offset and
speed fraction as the QP's targets, the QP's plan executed): 86.22 / 88.44 against HAE-Sync's 88.27 / 89.11 and
PDM-Closed's 94.23 / 93.52 (-8.01 [-11.84, -4.79] / -5.08 [-7.86, -2.68]); road failures 16 / 11, comfort 0.86. PDM-Closed's
advantage lies in executing tracker-checked trajectories, not in its decision rules.

## Hybrid: PDM-Closed with HAE-Sync (`hybrid_pdm_hae_planner`, opt-in, under development)

On the 434 Val14-disjoint mini scenarios, the better of candidate-scoring HAE-Sync and PDM-Closed per scenario would
score 96.1 / 95.7 against PDM-Closed's 94.2 / 93.5: HAE-Sync wins 37 / 28 scenarios by more than 5 points (several
where PDM-Closed collides), PDM-Closed 92 / 73 (road compliance and comfort). `nuplan_official/hybrid_planner.py`
approximates that choice cycle by cycle: tuned HAE-Sync runs in full every cycle, its trajectory joins PDM-Closed's 15
proposals in PDM-Closed's scorer, PDM-Closed's best proposal is executed as PDM-Closed executes it (with its emergency
brake) unless HAE-Sync's trajectory ranks strictly higher on (hard multipliers, TTC), in which case HAE-Sync's
trajectory is executed. The config keeps tuPlan Garage's PDM-Closed settings and nests the `hae_planner` settings under
`hae`. A 6-scenario smoke test: one scenario PDM-Closed fails (0) scored 83, the others equal PDM-Closed; cycle
51-86 ms median, up to 172 ms p99. Development on the 434 Val14-disjoint mini scenarios (per-cycle rule, this repository's runs; PDM-Closed: the archived
official mini runs): 94.53 against PDM-Closed's 94.23 NR, +0.30 [-0.43, +1.15], and 93.68 against 93.52 R,
+0.16 [-0.15, +0.48]; 31 and 14 scenarios changed, road failures unchanged (3 and 2), at-fault 8 -> 7 and 5 -> 5,
no-progress 2 -> 2 and 3 -> 4, comfort 0.972 in both modes. Against candidate scoring (version 3) +5.23 [+2.52, +8.39]
NR and +3.47 [+1.14, +6.28] R (road failures 11 -> 3 and 10 -> 2). HAE-Sync's trajectory was chosen in 0.5 % / 0.2 % of
cycles (54 / 22 scenarios); a cycle took 101 / 164 ms at the median and 275 / 455 ms at p99 (Python, both planners).
The first configuration above PDM-Closed on mini, but within the interval; the per-scenario oracle (96.1 / 95.7) leaves
room. Next: interPlan development bases and a training-log split on the M5 (`run_interplan_dev.sh` default arms).
Opt-in switching rules (M5): `hae_persistence` (consecutive cycles HAE-Sync's trajectory must rank strictly higher
before the first switch; default 1) and `hae_commit` (keep it while it ranks at least as high; default false). The
results above use the defaults. On the same mini scenarios (435, frozen source `6250b28`): persistence 2 gives +0.44 [-0.03, +1.18] NR and +0.07 [0.00, +0.23] R over PDM-Closed (defaults +0.30 / +0.16), persistence 2 with commit +0.12 / +0.04; against the defaults, persistence 2 is +0.14 [-0.23, +0.67] / -0.09 [-0.37, +0.19] and persistence 2 with commit -0.17 / -0.12. No arm differs from the defaults beyond its interval and no road or no-progress count changes, so the options stay at their defaults.

```bash
sim/nuplan_official/run_official.sh hybrid_pdm_hae_planner closed_loop_nonreactive_agents <name> worker=ray_distributed
```

## Opt-in experiments

The experiments below are off in the `*_baseline` configs; the first group of
options of the table is on in the tuned profile of the [Val14 section](#val14). Outcomes are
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
| Static-obstacle bypass | `planner.hae_planner.static_bypass=true` (also `ssc_planner`); refinements `bypass_oncoming` (oncoming lane next to the route is permitted), `bypass_standstill` (steeper departure and recovery from standstill), `bypass_dwell` (seconds; a long-stopped vehicle counts as a blocker unless it belongs to traffic: its group of closely spaced vehicles runs into moving traffic, has three or more stopped vehicles, or stands just before an intersection entry; fixed 2026-12-05, before which a stopped queue without a red light was treated as a blockage) | `run_interplan.sh` with the override; development results in section 7 of RESULTS.md and the hold-out rule above |
| Own-lane lateral target moved away from a close drivable-area edge | `lateral_shift`, `shift_tracking` | `run_official.sh` with the override (in the tuned profile) |
| Lane-clearance checks widened by the body's lateral extent from the heading error | `heading_extent` (`shift_heading` for the shift target) | same (`heading_extent` is in the tuned profile) |
| Speed and acceleration cap in and before turns (curvature >= 0.03 1/m) | `turn_limit`, `curve_a_lat` | same (`turn_limit` is in the tuned profile) |
| nuPlan-aligned comfort limits and jerk weight | `comfort_a_max`, `comfort_j_max`, `comfort_a_min`, `comfort_w_j`, `yaw_rate_max` | same (in the tuned profile; HAE-Async takes them too) |
| Safe front / rear / left / right distances | `front_tau`, `rear_tau`, `lat_gap`, `lat_tau` | same |
| Lateral-speed cost, yaw-aware drivable rows, adjacent-lane tolerance | `comfort_w_ld`, `drivable_rows` + `rows_yaw`, `adjacent_tol` | same |
| Predicted yaw error in the heading margins; L4 / fallback braking shaped for the LQR tracker | `yaw_ff`, `curv_ff`; `brake_inversion` | same |
| Cut-in margin relaxed for a leader that is not closing; proportional gain; lift-off cap; neighbouring-lane anticipation | `cutin_relax`, `cutin_gain`, `cutin_coast`, `cutin_anticipate` | `run_official.sh` with the override; synthetic faster cut-in family: `python3 cutin_family.py --out nuplan_official/cutin_family.json` (from `sim/`, devkit Python) |
| Pooled paired comparison of option arms on mini development splits (archive builder) | - | `python -m nuplan_official.mini_option_screens --out <json> --study NAME=DIR:BASE:ARM1,ARM2` |
| Per-cycle OSQP iteration budget of HAE-async's primary loop (hard cycle-time bound) | `nuplan_replay.py --cycle-iters <n>`; `CoupledAsyncHAE.CYCLE_ITERS = n` | [sim/latency](../sim/latency/README.md#per-cycle-iteration-budget-opt-in) |

Run the modules with the devkit Python and `sim/` on `PYTHONPATH`
(`export PYTHONPATH="$PWD/sim${PYTHONPATH:+:$PYTHONPATH}"` from the repository root).
