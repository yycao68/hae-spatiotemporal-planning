# Time-Aware Spatiotemporal Corridor Planning with Hybrid Asynchronous Escape

Code and manuscript for the paper *Time-Aware Spatiotemporal Corridor Planning with Hybrid Asynchronous Escape*
(Y. Cao). Everything is a point-mass / kinematic-bicycle **simulation**; the timings are from a
single-process Python prototype and validate the algorithm, not a real-time deployment.

Public repository: [yycao68/hae-spatiotemporal-planning](https://github.com/yycao68/hae-spatiotemporal-planning). The simulation and evaluation code is in [sim/](sim/). The nuPlan logs and maps are obtained separately.

- `paper_rewritten_ieee.tex`, `paper_rewritten_ieee.pdf` — the manuscript (IEEEtran; `latexmk -pdf`); `paper_rewritten_ieee_zh.tex`, `paper_rewritten_ieee_zh.pdf` — the Chinese version (`latexmk -xelatex`).
- `figures/` — Fig. 1 (failure modes of decoupled planning).
- `sim/` — planners, scenarios, the evaluation scripts, their JSON outputs, and `sim/figs/` (the other figures).

## Result versions

The paper reports the archived `6c575d3` runs (2026-11-29, nine workers; frozen custom batch, official mini matrix and comfort runs), after the `9a360c7` repairs to lane permission, steering, SSC footprints, entry recovery and replay admission. The `99d2fd6` repeat was reported to reproduce the non-timing results on that host. A later run on `d028fb9` gave async HAE 0.848 instead of 0.850 in reactive traffic (PDM-Closed and IDM matched within `1e-8`); that commit had made the AEB release tracker the default for our planners and changed the decoupled baseline's detection cycle, so it was not the reported protocol. Both are opt-in again (`AEB_TRACKER=1`, `DecoupledBaseline(release_on_detection=True)`), and the golden regression of the current defaults matches `99d2fd6` exactly. The interPlan results below use a separate cohort. The [verified solver replay](sim/nuplan_results/factorization_verified.json) covers 6,251 actual OSQP inputs across 101 windows (5,474 with nonzero curvature offsets), each checked against a digest recorded at the live call.

**Custom nuPlan replay** (12 files, 1,050 windows from 64 logs): in the main CV/log setting sync HAE had 5 filtered at-fault windows, async HAE 4, SSC 7 and no HAE 9 (IDM 8, SimplePlanner 183). Before filtering, sync HAE had **11 events in 10 windows** and SSC **19 events in 14 windows**. With CA prediction no HAE had 23 filtered windows versus 9 for sync HAE (paired -1.33 pp [-2.16, -0.58], the only HAE-vs-no-HAE interval that excludes zero). No HAE-vs-SSC at-fault interval excludes zero (main -0.19 pp [-0.64, +0.28]). Margin violations: HAE 5.9%, SSC 5.0%, no HAE 4.5% (HAE minus SSC excludes zero at d0 = 1.0 m, with IDM agents and with oracle prediction). See [the replay reports](sim/nuplan_results/section6.json) and [the comparison](hae_vs_ssc.md).

The **official mini benchmark** ([archive](sim/nuplan_official/official_results.json)) covers all six planners in both traffic modes and the comfort configuration; the overnight rerun reproduced the PDM-Closed and IDM scores of the archived runs exactly.

## Setup

Both coupled backends enforce physical bounds through the terminal state and validate
executed rollouts. Replay converts nuPlan rear-axle poses to Pacifica box centers and keeps
oncoming traffic on its logged trajectory. Within-step brake scoring holds the physical stop
position. SSC box durations must evenly divide the horizon; full-plan AxisQP timings are
reported wall times, not backend-only OSQP times.

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd sim
```

Python 3.13; the versions in `requirements.txt` are the ones used for the paper. Latency numbers depend on the
host, its load and the solver versions; run one timing script at a time.

## What reproduces what

| Paper item | Script (run in `sim/`) | Output | Time |
|---|---|---|---|
| Table II (main benchmark, 50 episodes), level ablation, Table IV (mixed, 50 episodes), oracle confusion matrix (Fig. 7) | `python3 coupled_tables.py --n-mc 50 --n-per-level 10` | `coupled_tables.json`, `figs/mixed_level_confusion.png` | ~1 h |
| SSC column / row, SSC box-duration check, SSC adversarial runs | `python3 ssc_compare.py` | `ssc_compare.json` | ~10 min |
| Asynchronous schedule: success and comfort (50 episodes, noise 0.2) | `python3 async_rerun.py` | `async_tables.json` | ~10 min |
| Asynchronous primary-loop latency (Table "Primary-Loop Latency") | `python3 async_latency.py` | `async_latency.json` | ~10 min |
| Adversarial events F / G1 / G2 and the 24 randomized reveals | `python3 adversarial.py` | stdout | ~10 min |
| Lemmas 1-2, Theorem 1 numbers, Fig. 3 (L4 stopping envelope and safe set) | `python3 reachability.py` | stdout, `figs/reach_combined.png` | seconds |
| Robustness map of the cut-in family (1632 cells) and SSC box-duration check | First `python3 robustness_map.py --workers 9` to regenerate the grid and figure; then `python3 robustness_map.py --workers 9 --ssc-boxes 0.2 0.4 1.0` to check the saved grid | `robustness_map.json`, `figs/robustness_map.png` | ~35 min (9 workers) |
| Threshold sensitivity (Section "Threshold sensitivity", 36 configurations) | `python3 threshold_sensitivity.py --workers 16` | `threshold_sensitivity.json` | ~20 min (16 workers, M5 Pro; ~5 h with 9 workers on a loaded older host) |
| 100-episode benchmark at +-20 % and +-30 %, 100-episode mixed set with oracle, extended comfort metrics (RMS and lateral jerk, lateral acceleration, steering rate) | `python3 comfort_study.py --workers 9` | `comfort_study.json` | ~4 min (9 workers) |
| nuPlan Section VI paired differences, affected windows, distinct at-fault events, and lane-change split (six settings, two replay files each) | `python3 nuplan_section6.py` | `nuplan_results/section6.json` | ~2 min |
| L3 cut-in severity sweep | `python3 l3_sweep.py --n-mc 12` | stdout | ~20 min |
| Bicycle closed-loop replay | `python3 bicycle_closed_loop.py` | `bicycle_closed_loop.json` | minutes |
| Lane-change steering / tire numbers | `python3 -c "from bicycle import run_lane_change; ..."` (see `bicycle.py`) | stdout | seconds |
| Fig. 1 failure-mode diagram | `cd .. && python3 figures/make_fig1_failure_modes.py` | `figures/fig1_failure_modes.png` | seconds |
| Fixed skeleton, coupling, Hessian unchanged by the HAE term | `python3 verify_skeleton.py` | stdout; exits nonzero if any check fails, including warm core p99 at or above 1 ms | ~1 min |
| Batch dynamics vs recursive integration | `python3 -c "import verify_results as v; print(v.check_batch_dynamics())"` | stdout | seconds |
| Warm start versus numerical re-factorization (101 windows; 6,251 verified OSQP inputs per mode) | `python3 nuplan_factorization.py --windows 120` | [nuplan_results/factorization_verified.json](sim/nuplan_results/factorization_verified.json) | host dependent |
| Figs. 4-5 (scenarios D, E) | `python3 make_scenario_figs.py` | `figs/scenario_D.png`, `figs/scenario_E.png` | ~1 min |
| Fig. 2 (architecture) | `python3 make_architecture_fig.py` | `figs/architecture.png` | seconds |
| L1 parts and lambda (Section III, L1) | `python3 l1_probe.py` | stdout | ~2 min |
| Official nuPlan mini protocol: six default planners, both traffic modes, 435 scenarios; requires the devkit environment and tuplan_garage | From the root: `sim/nuplan_official/run_matrix.sh`, then `~/nuplan-env/bin/python sim/nuplan_official/summarize.py --out /tmp/official-defaults.json` | New 12-run report; the tracked archive additionally contains four comfort runs | ~3 h (9 Ray workers) |

Table II uses episode seeds 0-49 and noise 0.20; the default mixed-event seed is 2026.
`baselines_ci.json` records the mixed-event `--seed` separately from the per-scenario episode sequence.
`verify_skeleton.py` is an independent structural prototype (with a smaller toy budget to make its coupling
demonstration bind), not a regression test for the production QP in `sim/coupled_planner.py`. Production solver
contracts are covered by the test suite.

### Full batch

Run `python run_batch.py` from a frozen **repository root**, using the main Python environment. `HAE_WORKERS` defaults to 9. `NUPLAN_PY` selects the devkit Python (default `~/nuplan-env/bin/python`); its adapters are checked before the long runs. Each of six custom replay settings produces one project-planner file and one `official_baselines_` file with SimplePlanner and IDMPlanner. Both canonical reports require all twelve configurations and identical sets of 1,050 distinct `(log, t0)` pairs from 64 logs; file order does not matter. The batch also runs the synthetic benchmarks, factorization and bicycle checks. The official nuPlan simulation matrix is a different experiment and still runs separately.

For a committed revision: `D=$(mktemp -d) && git archive HEAD | tar -x -C "$D" && cd "$D" && python run_batch.py`. To test uncommitted changes, snapshot the working files as well. `--dry-run` prints the commands without opening output files. Compare regenerated results against the paper before replacing any tracked artifacts.

Retain the per-window replay JSON if you need to regenerate the paired custom reports; it can be archived losslessly between analyses. For official runs, keep the effective configuration, runner reports, metrics, aggregator and any histories needed for nuBoard, timing or contact audits. Equal scores alone do not make histories interchangeable. Python bytecode and LaTeX build auxiliaries are disposable.

### Official nuPlan protocol (`sim/nuplan_official/`)

The planners also run inside the devkit's own closed-loop simulation (`run_simulation.py`: LQR tracker, kinematic bicycle, official metrics and CLS score), next to PDM-Closed (tuplan_garage, CoRL 2023) and the devkit IDMPlanner. This benchmark uses only the nuPlan **mini** logs. Only 12 of the 1,118 Val14 scenarios lie in them, so the scenario filter `mini_val14_types` takes Val14's 14 scenario types (same per-type cap and 15 s spacing) from the mini logs: 435 scenarios. The scores are official CLS scores on these scenarios, not Val14 scores.

- Setup: a Python 3.11 environment `~/nuplan-env` with the devkit (`pip install -e ~/nuplan-devkit --no-deps`, its `requirements.txt` pinned except NumPy 1.26.4 and without selenium, which only exports bokeh PNGs) and tuplan_garage (`git clone https://github.com/autonomousvision/tuplan_garage ~/tuplan_garage && pip install -e ~/tuplan_garage --no-deps`); dependencies the devkit requirements miss: `pytorch-lightning "sqlalchemy<2" guppy3 control rtree typer nest-asyncio pyinstrument fiona msgpack tensorboard ray`. With NumPy 2 two changes outside this repository are needed: the devkit's `controller/tracker/lqr.py` converts three 1-element arrays with `.item()` (NumPy 2 rejects `float()` on them), and runs pass `~main_callback.metric_summary_callback` (the plotting report needs bokeh 2; the scores come from the aggregator callback). Data on this machine: `NUPLAN_DATA_ROOT=~/data/nuplan/data` (`cache/mini/*.db`), `NUPLAN_MAPS_ROOT=~/data/nuplan/maps`, `NUPLAN_EXP_ROOT=~/data/nuplan/exp` (the defaults of the scripts), and the lane cache `~/data/nuplan/derived/<map>.npz` (`nuplan_map_cache.py`).
- `hae_nuplan_planner.py` wraps HAE, async HAE, the coupled planner without HAE and SSC as devkit planners. Frame: PDM-Closed's route centerline (curved; turns included), frozen per scenario. Inputs as in the replay: past-only CV prediction through `ReplayScenario.view`, map speed limit. Interface rules, all in the wrapper: Frenet conversion of the inertial ego state (the devkit reports body-frame acceleration); rear-axle-consistent headings for the LQR tracker; lane changes only where the map's lane graph has a neighbour lane over the look-ahead; red lights as stop lines; a curvature speed limit (3 m/s^2 lateral, anticipated at 2 m/s^2); re-planning every 0.2 s from the measured position with the previous plan's derivatives (stitching tolerance 1 m / 0.5 m / 1 m/s); a plan that only creeps (< 0.5 m/s for 2 s) is executed as a stop.
- Planner change made for this evaluation (`coupled_planner.lateral_entry_rows`): the lateral road rows and the heading rows are relaxed to the entry state's recovery envelope, as the acceleration rows already were. Under a tracking controller the entry state is not a state of the previous plan, and an outward entry near the road row made the QP infeasible by construction. Golden comparison against `baseline_78f3458` (with the heading allowance against the lowest reachable speed, 2026-11-29): synthetic results unchanged; one async-HAE nuPlan window no longer needs L4 (minimum gap 1.77 -> 1.39 m); other non-SSC changes <= 0.4 mm; SSC differences are solver noise. All six replay settings were rerun on `714a3fb` (2026-11-29, entry relaxation and centripetal term) and the paper's Section VI and `hae_vs_ssc.md` updated: decoupled and SSC reproduce exactly; async HAE main-setting at-fault windows 5 -> 4; HAE margin violations -0.1 to -0.3 pp; lane changes +-2. All six settings were rerun again with the closed-form `brake_primitive` of `e669530` (`825bcb1`); see the results section above.
- Run `sim/nuplan_official/run_official.sh <planner> <challenge> <name> [hydra overrides]` for one run or `sim/nuplan_official/run_matrix.sh` for the default matrix. Use a fresh `NUPLAN_EXP_ROOT` for each matrix. The launcher fails on a child error or missing/failed scenario status. The mini summarizer requires the newest run for each required planner/mode, successful runner reports and the exact 435 reference IDs. It refuses to remove previously archived runs. Use `--out /tmp/official-defaults.json` for defaults alone. A worker cannot mix `d0` or `escape_ms`; use separate processes. With Python 3.11, Hydra 1.1.0rc1 can fail at import; the reproduced environment used an isolated overlay of `hydra-core==1.3.2`, `omegaconf==2.3.0`, and `antlr4-python3-runtime==4.9.3` on `PYTHONPATH`.
- Comfort limits: `planner.hae_planner.comfort_a_max=2.4 planner.hae_planner.comfort_j_max=4.13 planner.hae_planner.comfort_a_min=-4.05` (also available for `no_hae_planner`) set the nominal QP to nuPlan's thresholds; L2-L4 retain their full authority. Name such runs `off_hae_planner_c2.4_4.13_m4.05_nr` so `summarize.py` includes them. The 161-scenario standalone study in [comparison report section 9.2](hae_vs_ssc.md#92-what-drives-the-gap-to-the-idm) used different limits: at 2.2 m/s² and 4.0 m/s³ the **no-HAE** comfort score rose from 0.621 to 0.783 (CLS 71.2 to 72.9 on its 0–100 scale). Those are not the 435-scenario ablation results below.
- Viewer: `sim/nuplan_official/nuboard.sh off_hae_planner_nr off_idm_planner_nr` starts the devkit's nuBoard on those experiments (one or several, to compare them) at http://localhost:5006: per scenario the map, ego, agents, our planned trajectory and the metrics, frame by frame. The runs already save what it needs. The own replay (`nuplan_replay.py`) has no viewer.
- History: an earlier standalone bridge (`sim/official_nuplan_planner.py`, the devkit IDM's route path as reference, 161 scenarios of the challenge filter, Python 3.9) was merged into this wrapper and removed; its results stay in `sim/nuplan_results/official_161_standalone.json` and report section 9, produced before `lateral_entry_rows` (rerunning it once on the planner code after `lateral_entry_rows` gave HAE 20 at-fault scenarios (11 before) and no HAE 17 (15), one run each).

- Official CLS-NR / CLS-R over 435 mini scenarios: PDM-Closed 0.942 / 0.935, async HAE 0.841 / 0.850, sync HAE 0.838 / 0.845, coupled without HAE 0.837 / 0.839, SSC 0.830 / 0.831, devkit IDM 0.794 / 0.805. The official no-at-fault metric allows partial credit; its mean is not a collision-free fraction. In NR traffic, 18/435 sync HAE scenarios (4.1%) and 8/435 PDM-Closed scenarios (1.8%) had at least one at-fault collision.
- Paired 95% bootstrap intervals: sync HAE minus PDM-Closed -0.104 [-0.131, -0.079] (NR); sync HAE minus IDM +0.044 [+0.008, +0.080] (NR) and +0.040 [+0.007, +0.074] (R), excluding zero; sync HAE minus no HAE +0.001 [-0.011, +0.014] / +0.007 [-0.003, +0.017]; sync HAE minus SSC +0.008 [-0.009, +0.025] / +0.015 [+0.0002, +0.0289]; async HAE minus SSC (R) +0.019 [+0.005, +0.033]; async minus sync (R) +0.004 [-0.006, +0.014]. Sync HAE used an escape in 53.3% of NR scenarios and L4 in 51.7%; async HAE 29.9% and 29.0%.
- With nuPlan's nominal comfort limits (`c2.4_4.13_m4.05`), sync HAE scored 0.847 / 0.851 (NR comfort 0.770) and no HAE 0.850 / 0.852 (0.795). Inner primary p50/p99 NR: sync 14.3/196 ms, async 13.7/47 ms (async including escape p99 131 ms); complete replanning callback p50/p99: sync 28.5/222 ms, async 27.0/178 ms; cached callbacks under 3 ms.


### interPlan benchmark (`sim/nuplan_official/run_interplan.sh`)

[interPlan](https://github.com/mh0797/interPlan) (Hallgarten et al., IROS 2024) augments nuPlan scenarios with extra agents and changed goals so that lane changes, nudging and overtaking are required; its official split has 80 scenarios (10 per type). Our planners run in it unchanged through the devkit wrapper.

1. Install it into the devkit environment: `git clone https://github.com/mh0797/interPlan ~/interPlan && ~/nuplan-env/bin/pip install -e ~/interPlan --no-deps`.
2. Use the nuPlan v1.1 **test** databases, not mini or train/validation data. The devkit reads the staged `.db` files from `$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval`; that directory name is not the source split. Run `~/nuplan-env/bin/python sim/nuplan_official/check_interplan_data.py --filter interplan10` for the paper split (80 IDs, 13 base scenarios in 7 logs), or use `--filter benchmark_scenarios` for the full split (335 IDs, 14 bases in 8 logs). The checker exits nonzero if any required base is missing.
3. One planner: `sim/nuplan_official/run_interplan.sh hae_planner ip_hae_planner worker=ray_distributed worker.threads_per_node=9 "~main_callback.metric_summary_callback"`; all six (PDM-Closed, IDM, HAE, async HAE, no HAE, SSC): `sim/nuplan_official/run_interplan_matrix.sh`. `SCENARIOS=benchmark_scenarios` runs all 335.

Published interPlan scores for reference: PDM-Closed 42, IDM 31 (interPlan README). `summarize.py` is specific to the 435-scenario mini cohort; read interPlan results from each run's aggregator parquet or with nuBoard.

**Experimental static-obstacle bypass (off by default).** Append `planner.hae_planner.static_bypass=true` or `planner.ssc_planner.static_bypass=true` to the corresponding single-planner command, using a fresh experiment name. The adapter may shift the reference around observed cones, barriers or an offset vehicle confirmed stationary from past observations. It requires a return to the route, checks the swept vehicle body against the map and observed obstacles, and does not authorize an opposing-lane pass. During the maneuver it replans from measured derivatives, limits the speed target to 3 m/s, and rechecks the next step before issuing it. This is a simulation experiment, not a guarantee of actuator tracking or collision avoidance.

All 80 `interplan10` scenario IDs were paired with the bypass-off baselines at `d028fb9`. Scores are out of 100; count columns show **off / on**.

| Planner | Score off | Score on | Static cases scoring above zero (of 40) | At-fault collision events | Scenarios failing drivable-area compliance |
| --- | ---: | ---: | ---: | ---: | ---: |
| HAE | 34.63 | 35.82 | 0 / 1 | 3 / 3 | 4 / 4 |
| SSC | 33.15 | 33.73 | 0 / 0 | 3 / 3 | 3 / 3 |

Only the parked-vehicle case `81f400b414215325-s1` activated the bypass in either planner. HAE passed the vehicle (0 to 95.60/100), with positive clearance and no drivable-area failure or at-fault collision. SSC stopped without contact and still scored zero. All nine SSC score changes were traffic-density variants of `feb82815b92a5512`, where the bypass never activated; they are not evidence of better obstacle passing.

Neither planner introduced a new at-fault or drivable-area failure case. The option remains off by default: one successful pass does not establish a general benefit.

### Positive acceleration and rising-reference trial

This opt-in experiment compares four **synchronous HAE** configurations on the official mini cohort. Every arm has a separate nominal/L1 QP so its warm-start history is not shared with escape solves. The control explicitly sets the factory upper acceleration bound (3.0); the cap-only arm uses 2.4 m/s². Independently, the ramp-only and combined arms use a speed-tracking target `min(requested_speed, max(entry_speed, 0) + 1.5 * k * dt)` at predicted states `k=1..N`. A lower requested speed is applied immediately. The ramp changes the objective, not the physical jerk limit. The nominal braking bound (-5 m/s²), longitudinal jerk limit (5 m/s³), scenario speed intent, and L2–L4 controls are unchanged. The production defaults are not changed by this experiment.

From the repository root, with the devkit environment and its Hydra overlay on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/sim${PYTHONPATH:+:$PYTHONPATH}"
~/nuplan-env/bin/python -m nuplan_official.positive_comfort \
  --cohort "$PRIOR_MINI_RUN/runner_report.parquet" --root "$NEW_TRIAL_ROOT" --prepare-only
~/nuplan-env/bin/python -m nuplan_official.positive_comfort \
  --cohort "$PRIOR_MINI_RUN/runner_report.parquet" --root "$NEW_TRIAL_ROOT" --workers 9
```

Use a new directory for `NEW_TRIAL_ROOT`. The prior runner report supplies only canonical IDs, log membership and success status; all four arms are simulated afresh in both traffic modes. The fixed split has 34 development logs (297 scenarios) and 17 held-out logs (138 scenarios), shared across arms and modes. The separate `--pilot` option uses one scenario from each of eight development logs, non-reactive only; it cannot select a winner. The manifest locks the configurations, source digest, IDs, split and decision rule before runs start. Split estimates are paired means of official per-scenario scores, with 5,000 paired log-bootstrap draws. An arm qualifies on development only if CLS and comfort improve in each mode, no new scenario incurs an at-fault collision, TTC and drivable-area compliance do not decline, and absolute progress loss is at most 0.01. The best eligible arm is then checked without reselection on held-out logs. No qualifying arm means keep the control. This is a retrospective mini benchmark, not external validation; the trial never writes the canonical official archive.

### Offline road-departure audit

For a completed official non-reactive mini matrix with simulation logs, compare the **issued** synchronous HAE trajectory with the tracked Pacifica footprint on every HAE-only drivable-area failure. From the repository root, using the devkit environment with `sim/` on `PYTHONPATH`:

```bash
~/nuplan-env/bin/python -m nuplan_official.road_departure_audit \
  --exp-root "$NUPLAN_EXP_ROOT" --out "$NEW_AUDIT_DIR"
```

The audit checks the 435 paired IDs, the effective road tolerance, per-frame corner flags for HAE and IDM, and their map and clocks. It distinguishes the first corner outside from the first official penalty. At each event it evaluates the previous controller command at the tracked timestamp, not the new plan anchored at that timestamp. `summary.md` lists cases; `cases.json` includes signed four-corner clearances over the preceding second, earlier forecasts, and tracking and stitching context. Positive clearance is inside the union of drivable-area, lane and lane-connector polygons. Official tolerance decisions use the devkit metric itself. An initial departure has no preceding command. Use repeated `--case TOKEN` arguments for a named subset and a fresh output directory for each report.

On the independent **pre-repair** 435-scenario NR run, HAE and IDM each failed 33 scenarios, nine in common. Of the 24 HAE-only cases, at the first 0.3 m penalty the applied plan was entirely inside in 10, outside but within tolerance in 12, and itself over tolerance in two. All 24 triggering corners were front corners (17 right, seven left). For the 22 not already penalizable in plan space, swapping the center and heading separately gave a larger geometric heading contribution in all 22 (median heading loss 0.228 m; translation 0.112 m). These are selected historical failures, not population rates or evidence that changing a controller improves CLS. They are separate from the 161-scenario standalone study and the positive-acceleration trial.

### Front-corner shadow test

With the same devkit environment and the same archived non-reactive matrix as the road-departure audit, run the warning **without modifying the planner or controller**:

```bash
~/nuplan-env/bin/python -m nuplan_official.front_corner_warning \
  --exp-root "$NUPLAN_EXP_ROOT" --out "$NEW_SHADOW_DIR"
```

The 100 and 200 ms forecasts hold measured rear-axle speed and tire angle fixed. The baseline uses the plan available at the same callback, including cache returns. Both use the same local map and geometric outside-distance threshold; outcomes are the first official breach and its offending corners. Ground truth uses the next one or two observations only when their elapsed time is within 20 ms of the forecast horizon. A warning on a different corner or after the first breach does not earn a hit. `summary.md` and `shadow.json` report detections before any raw departure separately from detections before the official penalty, and false warnings per scenario and per callback on the compliant cohort. A repeated `--case TOKEN` flag limits a diagnostic run; existing output directories are never replaced.

For the 300/400/500 ms actuator-aware follow-up, add `--actuator-aware` and use a **new** `--out` directory. This mode compares the issued plan, constant measured speed and steering, and the archived LQR with the steering and acceleration lags. All five forecast steps use the same plan known at issue time. The report measures signed time to the **first raw corner exit**, separately from time to the official 0.30 m penalty. It counts distinct failures with at least two control ticks of notice, whether a new plan was being issued, and distinct compliant scenarios warned at any tested horizon. It does not apply the predicted commands to the logged vehicle. On the historical non-reactive cohort, 870 independent one-step replay checks validated tracker reconstruction; two ticks of notice are not a guarantee of prevention.

### Closed-loop corner reset trial

This opt-in experiment compares warning-only against skipping the next eligible stitch after the same front-corner warning. Both arms run in the official simulator with the factory HAE limits. From the repository root, use the devkit environment with `sim/` and its Hydra overlay on `PYTHONPATH`:

```bash
~/nuplan-env/bin/python -m nuplan_official.corner_reset_trial \
  --cohort "$PRIOR_MINI_RUN/runner_report.parquet" --root "$NEW_TRIAL_ROOT" --prepare-only
~/nuplan-env/bin/python -m nuplan_official.corner_reset_trial \
  --cohort "$PRIOR_MINI_RUN/runner_report.parquet" --root "$NEW_TRIAL_ROOT" --workers 9
```

Use a new output directory. The manifest freezes the experiment, source digest and log split. `corner_reset.json` records actual changed entries, newly failed and newly compliant road scenarios, at-fault transitions and events, and paired comparisons for CLS, TTC, progress and comfort. The dedicated planner config does not enable the intervention in normal runs. See the [English trial results](hae_vs_ssc.md#97-does-resetting-the-next-replan-prevent-a-departure).

### AEB onset trials

These experiments are opt-in; the defaults reproduce every reported result. `AEB_TRACKER=1 sim/nuplan_official/run_official.sh ...` replaces the LQR tracker of our planners (not PDM-Closed or IDM) with `brake_intent.AEBReleaseTracker`, and `DecoupledBaseline(model, release_on_detection=True)` ramps toward -0.5 m/s^2 in the decoupled baseline's detection cycle instead of coasting; `onset_trial.py` sets its trackers explicitly. The project tracker delegates to LQR. On explicitly tagged emergency trajectories it removes positive drive and, for moving positive-acceleration entries, requests at most -0.5 m/s^2. It preserves stronger braking and steering; a request is not a measurement of vehicle acceleration. This does not turn ordinary slowing into AEB.

The separate first-step QP experiment is **off by default**. In synthetic HAE use `CoupledSingleStageHAE(model, sharp_aeb=True)` or `CoupledAsyncHAE(model, sharp_aeb=True)`; in official simulation use `planner.hae_planner.sharp_aeb=true` (or `planner.async_hae_planner.sharp_aeb=true`). On each confirmed forward emergency, only the first longitudinal jerk lower bound becomes -1000 m/s^3, not the commanded jerk. A new replan must qualify again. The deterministic stop is unchanged. The trial introduced a new at-fault collision and road failure in both traffic modes.

With the same devkit and Hydra setup as above, use a completed corner-warning matrix to generate the actuator-only control, or use its existing frozen onset matrix for the second command:

```bash
~/nuplan-env/bin/python -m nuplan_official.onset_trial \
  --source-root "$CORNER_TRIAL_MATRIX" --root "$ACTUATOR_TRIAL_MATRIX" --workers 9
~/nuplan-env/bin/python -m nuplan_official.onset_trial --compare-sharp \
  --source-root "$ACTUATOR_TRIAL_MATRIX" --root "$NEW_SHARP_MATRIX" --workers 9
```

`--prepare-only` freezes the cohort without running it. The sharp comparison reuses the control's worker count and verifies configuration, successful scenario IDs, raw controller histories and QP endpoints. `sharp.json` separates same-entry speed response from safety scores on the entire selected cohort. See [AEB QP results](hae_vs_ssc.md#99-first-step-jerk-in-a-confirmed-aeb-qp).

For measured travel at one and two seconds, observed sustained stops, and the optional fixed-traffic path diagnostic, run the three-arm audit on those same outputs:

```bash
~/nuplan-env/bin/python -m nuplan_official.aeb_distance_audit \
  --guard-root "$ACTUATOR_TRIAL_MATRIX" --sharp-root "$NEW_SHARP_MATRIX" \
  --geometry-case 8789b0d3e4535806 --out "$NEW_DISTANCE_AUDIT"
```

`distances.json` and `safety.json` distinguish observed stops from incomplete follow-up and at-fault events from affected scenarios. See [the stopping-distance comparison](hae_vs_ssc.md#910-does-earlier-braking-shorten-stopping-distance).

### Partial runs and provenance

- A partial nuPlan replay needs its own output, e.g. `python3 nuplan_replay.py --logs 1 --out /tmp/replay-smoke.json`. Analyse it with `python3 nuplan_analysis.py /tmp/replay-smoke.json`; add `--out /tmp/analysis-smoke.json` to save that summary. Running analysis without input arguments updates the canonical report.
- The official SimplePlanner and IDMPlanner can be added to this same replay and scoring protocol with `~/nuplan-env/bin/python sim/nuplan_replay.py --logs 1 --planners simple_planner,idm_planner --out /tmp/official-baselines-smoke.json`. The devkit IDMPlanner uses the window's expert reference path because these replay windows do not include route roadblock IDs; it retains the official IDM policy, occupancy-map lead selection and trajectory generation. Its target speed is the replay's map-derived speed limit, with the devkit IDM defaults for gap, headway, acceleration and deceleration; output uses the replay's 0.2 s / 8 s grid. This remains the project's custom protocol, not an official nuPlan challenge score. `--planners idm_planner` selects IDM for the ego; `--agents idm` instead switches the surrounding traffic to reactive IDM agents.
- The full six-setting comparison is archived in `sim/nuplan_results/analysis.json` under `official_baselines_*`; each baseline run uses the same 1,050 windows and 64 logs as the existing planners. In the main CV/log setting, genuine at-fault rates are 17.43% for SimplePlanner and 0.76% for IDMPlanner (HAE: 0.48%, SSC: 0.67%). These are custom-protocol results, not official nuPlan benchmark scores. The IDM adapter follows the expert reference path and does not choose lane changes.
- Omit `--d0` for the default 1.662 m margin. Its archive name rounds to `d01.66`; an explicit `--d0 1.66` is a different experiment and requires a separate `--out` path.
- `coupled_tables.py --tables 3` updates only the mixed table and its `n_per_level`. `table_n_mc` records the episode counts for `table1` and `table2`; the legacy `n_mc` field is `null` when their counts differ. Old archives are migrated from their recorded count, not independently revalidated.
- `bicycle_closed_loop.py --only A D` writes `bicycle_closed_loop_AD.json`. Omit `--only` to regenerate the full `bicycle_closed_loop.json`.
- Legacy renderers write `figs/legacy_scenario_*.png` and `figs/legacy_mixed_level_confusion.png`. Use the coupled commands above for the paper figures.
- Measured planners in the per-scenario benchmark and baseline CI start without an unrelated solver warm start. Their timing series includes the first measured solve. In the synthetic benchmark and adversarial runner, a no-plan step is scored along the same brake-and-hold path used for execution.
- Run `python3 -m unittest discover -s sim -q` from the repository root. Passing tests validate the contracts above; they do not regenerate paper results or establish new collision rates.

### Running the Val14 benchmark

Val14 is the tuPlan Garage `val14_split` (Dauner et al., CoRL 2023): a fixed list of scenario tokens from the nuPlan **val** logs, 14 scenario types, `num_scenarios_per_type: 100`, `timestamp_threshold_s: 15`, no shuffling. The tuPlan Garage README lists the devkit IDM at 77 / 76 (CLS-NR / CLS-R) on it. The runs of report section 9 use the mini logs (Val14's scenario types, 435 scenarios; the earlier standalone bridge 161 scenarios of the challenge filter), so they are not Val14. The steps below follow the tuPlan Garage README and the devkit docs; Val14 itself has not been run in this repository.

1. **Download** (account and terms at nuscenes.org/nuplan#download): the maps archive (`nuplan-maps-v1.0`) and the val split database archive (`.db` files). Sensor blobs, the test split and the mini split are not needed for planning evaluation. The devkit docs say to download all archives for the full dataset; check the archive names on the download page.
2. **Layout.** `scenario_builder=nuplan` reads `$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval`, so put the val `.db` files (or train and val together) there; the maps go under `$NUPLAN_MAPS_ROOT` with `nuplan-maps-v1.0.json` and one folder per map.

   ```
   export NUPLAN_DATA_ROOT=~/data/nuplan/official     # has nuplan-v1.1/trainval/*.db
   export NUPLAN_MAPS_ROOT=~/data/nuplan/maps
   export NUPLAN_EXP_ROOT=~/data/nuplan/official/exp
   export NUPLAN_DEVKIT_ROOT=~/nuplan-devkit
   ```

3. **Install** the devkit and tuplan_garage as in the setup bullet above (`~/nuplan-env`, Python 3.11).
4. **Run** one planner on the real split (`pdm_closed_planner` as in the tuPlan Garage example; `idm_planner` for the IDM baseline, `closed_loop_reactive_agents` for CLS-R):

   ```
   SPLIT=val14 NUPLAN_DATA_ROOT=~/data/nuplan/official NUPLAN_EXP_ROOT=~/data/nuplan/official/exp \
     sim/nuplan_official/run_official.sh pdm_closed_planner closed_loop_nonreactive_agents val14_pdm \
     worker=ray_distributed worker.threads_per_node=16
   ```

   `SPLIT=val14` selects `scenario_filter=val14_split scenario_builder=nuplan` (data from `$NUPLAN_DATA_ROOT/nuplan-v1.1/trainval`) and keeps the hydra search path of tuplan_garage and of `sim/nuplan_official/config`. The same command with `hae_planner` (or `async_hae_planner`, `no_hae_planner`, `ssc_planner`) runs our planners; add `scenario_filter.limit_total_scenarios=10` for a quick check first. Not run here: the val logs are not on this machine. The wrapper needs the lane cache `~/data/nuplan/derived/<map>.npz` of each map in the data, which exists for the four nuPlan maps (Las Vegas, Boston, Pittsburgh, Singapore); for a map without a cache it turns lane changes off.

### Interpreting safety and replay results

- The reported stopping boundary at zero epsilon is not itself certified: the worst-case stop must leave positive clearance. Both adversarial studies use the same membership test. An empty Monte Carlo group has no observed collision rate.
- At a planner contact, nuPlan checks the logged expert against the same agent at the unrounded contact time. The paper's filtered rates and unfiltered counts both describe **windows**. `at_fault_events.all` and `at_fault_events.genuine` separately count distinct at-fault events; an older raw file without event lists yields `null`, not zero. Backstop activation rates and duration samples exclude the warm-up cycle for compiling planners.
- The bicycle model feeds realized, tire-limited lateral acceleration back to the planner. Async HAE and SSC may reuse only the remaining rows of a previous plan; once those rows run out they cannot extend the hold. Free longitudinal corridor bounds move with the ego's station origin.
- `python3 direct_osqp_proto.py` compares both backends with an interior-point (Clarabel) optimum of the same rows and exits nonzero if the direct backend's objective is more than 1e-4 (relative) from it. The CVXPY-OSQP reference reports `optimal` after a few hundred iterations at its 5e-4 tolerance, so it can be tens of percent off the exact optimum; the comparison is made against the interior-point optimum, not against the reference.
- The decoupled baseline's AEB brakes at the same -8 m/s^2 as every other stop law (`planners.A_EMERGENCY`). In nuPlan windows without a map speed limit (11.9% of the 1,050), the desired speed is 1.05 x the ego's speed over the preceding second. The invariant checker exempts a step that ends at rest only if its entry speed can be removed within the step.
- The full benchmark batch was rerun on `78f3458` (`L2_RATIO` 0.80, the low-speed brake scheduling of `fdb656a` and the reachability pre-check below): all six nuPlan configurations cover 1,050 windows across 64 logs each, and the paper tables, figures, [comparison report](hae_vs_ssc.md), and English and Chinese manuscripts were updated. In adversarial event F the L2 trigger ratio of 0.65 adopted L2 at 2.2 s and HAE collided (minimum center gap 0.27 m; the event is outside the certified safe set, SSC avoids it by changing lanes); with 0.80 L2 is adopted at 2.0 s and there is no collision (gap 4.4 m). The change was chosen after seeing F, raised HAE's lane changes in the main nuPlan setting from 40 to 61 windows in that run (61 in the current results), and leaves the synthetic tables unchanged. G1 and G2 have no collisions.
- The pre-interPlan test run (2026-11-30) collected 363 tests; 336 passed in the main environment (Python 3.13). The 27 skipped tests needed the devkit environment or optional GeoPackage dependencies; the 24 official-wrapper tests and the GeoPackage tests passed in `~/nuplan-env` (Python 3.11). These are historical counts. `sim/golden/baseline_78f3458.json` remains the historical regression reference.
- A failed async solve can continue a checked previous plan. The immediate-stop certificate applies only when straight-line L4 is actually executed under its stated assumptions. The brake switches to constant acceleration at the exact saturation time, even between sample times. The `e669530` batch includes that repair; older explicitly dated comparisons remain historical.

## Code map (`sim/`)

- `common.py` — triple integrator with precomputed batch matrices, collision box, comfort metrics.
- `scenarios.py` — scenarios A-E, obstacle model, the time-aware corridor (`build_homotopy`).
- `coupled_planner.py` — the coupled QP (`DirectCoupledOSQP`: OSQP fast path; `CoupledQP`: CVXPY/SCS backstop),
  the synchronous HAE ladder (`CoupledSingleStageHAE`) and the coupled recovery baselines. The nine HAE trigger
  thresholds and L1 parameters are class attributes of `CoupledSingleStage` (`STALL_DS`, ..., `L2_GAIN`); the
  asynchronous planner reads the same attributes.
- `async_coupled_planner.py` — the asynchronous schedule (`CoupledAsyncHAE`): only the escape's level is reused
  and re-solved from the current state.
- `planners.py` — the classical decoupled baseline (`DecoupledBaseline`), the L4 brake primitive, and the earlier
  per-axis planners (legacy).
- `ssc_planner.py` — the SSC baseline (reimplementation of the core of Ding et al., RA-L 2019).
- `reachability.py` — closed-form L4 stopping distance and the L4-policy robust safe set.
- `benchmark.py` — the closed-loop `rollout` used by every evaluation; `mixed_benchmark.py` — the mixed-event sampler.
- `nuplan_replay.py` — the nuPlan replay; it reads the lane cache written once by `nuplan_map_cache.py` (preprocessing, needs shapely and pyproj, writes `~/data/nuplan/derived/`). `nuplan_official_baselines.py` adapts the devkit SimplePlanner and IDMPlanner to this replay. `golden.py` and `invariants.py` — the golden regression set and the per-step invariant checker.
- Legacy, kept for reference: `verify_results.py` (except `check_batch_dynamics`), `baselines_ci.py`,
  `ablation.py`, `direct_osqp_proto.py`, `profile_latency.py`, and the `__main__` of `benchmark.py`
  exercise the earlier per-axis planners.

## Notes

- Documents: the manuscripts and the JSON files under `sim/` are the source of the current numbers; [hae_vs_ssc.md](hae_vs_ssc.md) is the comparison report (its sections 1 and 4 and the official summary follow the current results; sections marked historical do not); [lane_change_rules_vs_apollo.md](lane_change_rules_vs_apollo.md) is the lane-change design reference; [review_history.md](review_history.md) is a condensed record of the review rounds and standing design decisions; [world_model_joint_spatiotemporal_optimization.md](world_model_joint_spatiotemporal_optimization.md) is a research memo, not a result source.

- The comfort metric is the peak jerk of the executed acceleration, without a rate limit and excluding the step on which
  the vehicle comes to rest (`common.peak_jerk`; the same definition in the synthetic, nuPlan and bicycle runs).
- The primary OSQP solve is capped at 500 iterations, not at a wall-clock deadline. Async escape completion
  uses a fixed 100 ms delay by default for reproducibility; in the nuPlan replay, `--escape-ms 0` selects
  measured wall-clock time. Run timing scripts serially.
- In the latest async synthetic rerun (50 episodes per scenario), A--E success was 100/100/100/100/92 percent
  and mixed success was 100 percent. The highest scenario p99 was 33.1 ms and the maximum cycle was 46.7 ms.
  The `6c575d3` replay (nine workers) measured async HAE at 9.2/54/115 ms p50/p99/max in the main setting (sync HAE 9.7/159/902 ms: the steering check can solve a candidate up to three times) (`analysis.json`); these are host-dependent measurements, not real-time guarantees. A targeted L4 update passes the reproduced low-speed case
  (`v_s=3`, `v_l=0.8`, `a_l=0`): the bicycle replay stayed within 0.363 rad steering, 0.6 rad/s steering rate,
  and 0.763 friction utilization, with 0.080 m maximum lateral tracking error and a 6.53 m stop. The joint
  braking search is gated to low speed, meaningful lateral velocity, and near-zero entry lateral acceleration
  to avoid the stopping-distance regressions found in broader cases. This does not resolve L4 feasibility
  generally: other states and fallback paths are not steering-certified.  The straight-line stopping certificate also does not cover braking during lateral motion
  when lateral damping needs part of the acceleration budget.
- A solve-time reachability pre-check (`TripleIntegrator.reach_envelope`, `corridor_unreachable`) returns `infeasible_fast` for a hard corridor that no plan of the frozen model can meet. In the earlier golden check none of 1,679 rejected corridors was solvable by OSQP. Skipping those solves changes OSQP's adaptive-rho and warm-start history, so results need not be bit-identical between revisions. In the current main replay, 2.3% of no-HAE cycles and 2.5% of sync HAE cycles used the exact backstop.
- `benchmark.rollout` executes the first planned state exactly (`X = lon_traj[0]`), so a planner must always plan
  from the state it is given; both the asynchronous planner and the SSC fallback check this.
