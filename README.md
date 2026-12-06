# Time-Aware Spatiotemporal Corridor Planning with Hybrid Asynchronous Escape (HAE)

Simulation code and evaluation scripts for a motion planner that optimizes both axes in one
fixed-structure quadratic program and recovers from planning failures with a four-level **Hybrid Asynchronous
Escape** (HAE) supervisor.

- **Planner.** A coupled station-lateral QP on a jerk-limited triple-integrator skeleton whose Hessian and
  constraint pattern never change; obstacle bounds are time-indexed (no swept footprint); the two axes share an
  octagonal friction budget with a centripetal term.
- **Recovery.** L1 injects a linear cost term (feasible but stalled plans), L2 rebuilds the lane topology, L3
  switches to an emergency intent, L4 is a solver-free jerk-limited stop. Every level reuses the same solver
  object and changes only vectors. The ladder can run **asynchronously**, off the control loop, behind a checked
  hold.
- **Guarantee.** A reachability analysis certifies the L4 stop longitudinally against a stopped blocker from an
  explicit robust safe set, under bounded acceleration disturbance and an idealized brake hold.

How it works: **[docs/method.md](docs/method.md)** (model, equations, recovery ladder, L4 guarantee). What is
evaluated and how: **[docs/experiments.md](docs/experiments.md)**.

### Names

**HAE** is the recovery ladder (L1-L4), not a planner by itself. It is evaluated in two schedules on the same
coupled QP:

| Name | Schedule | Code | Result key | nuPlan planner |
|---|---|---|---|---|
| **HAE-sync** | The ladder runs inside the control loop; a cycle waits for it. Reference schedule. | `CoupledSingleStageHAE` | `hae` | `hae_planner` |
| **HAE-async** | The ladder runs off the loop; only its level is adopted after a delay, behind a checked hold (the "asynchronous" in the name). | `CoupledAsyncHAE` | `async_hae` | `async_hae_planner` |
| **Coupled, no HAE** | The same QP without the ladder. | `CoupledSingleStage` | `no_hae` | `no_hae_planner` |

Everything here is **simulation** (point-mass axes, a kinematic-bicycle replay, nuPlan closed loop). The planners
are a single-process **Python** prototype; HAE-async also has a **C++** implementation (`sim/latency/`), checked
against the Python planner cycle by cycle and in closed loop. Timings are from the host they were measured on (a
laptop); they are not embedded or hardware results.

## Results at a glance

Headline tables: **[RESULTS.md](RESULTS.md)**; earlier and development tables: [docs/results_archive.md](docs/results_archive.md).

| Evaluation | Finding |
|---|---|
| Designed stress scenarios (50 episodes each) | HAE-sync and HAE-async 100 % on A-D and 92 % on E, the maximum-braking ceiling; the reimplemented SSC planner fails the stale-intent case (0 %) and passes D in 92 %. |
| Mixed-event benchmark (50 / 100 episodes) | HAE-sync and HAE-async 100 %, SSC 80 %, decoupled 60 %; runtime escalation matches the post-hoc minimum successful level in every episode. |
| Cut-in grid (1,632 cells) | HAE-sync and SSC solve all 1,376 avoidable cells; SSC comes to a full stop in 97 cells where HAE-sync does not (4 the other way). |
| nuPlan replay (1,050 windows, 64 mini logs, custom protocol) | At-fault windows, main setting: HAE-sync 5, HAE-async 4, SSC 7, coupled without HAE 9, devkit IDM 8. Intervals overlap: no safety ranking. HAE-sync has more margin violations, concentrated in lane-change windows. |
| Official nuPlan simulation (435 mini scenarios, Val14 types) | CLS-NR / CLS-R, tuned defaults: HAE-sync 0.882 / 0.890, HAE-async 0.881 / 0.890, coupled without HAE 0.886 / 0.881; untuned: HAE-async 0.841 / 0.850, HAE-sync 0.838 / 0.845. PDM-Closed 0.942 / 0.935, SSC 0.830 / 0.831, devkit IDM 0.794 / 0.805. Tuning adds about 0.044 to HAE-sync (interval excludes zero); the tuned planners do not separate from each other, and HAE-sync stays 0.060 / 0.045 behind PDM-Closed. |
| interPlan (335 scenarios; 80 in the interplan10 subset) | Tuned HAE-sync 51.8 (80: 35.8), SSC 42.6 (34.2), IDM 47.0 (31.4), PDM-Closed 69.6 (41.5), same protocol. HAE-sync has 2 at-fault scenarios against 7 but 54 road failures against 12; the 40 static-obstacle scenarios score 0. |
| C++ implementation ([sim/latency](sim/latency/README.md)) | HAE-async in C++ (primary loop and escape ladder, backstop on Clarabel) agrees with Python on all 12,000 recorded cycles and, in closed loop on all 1,050 replay windows, gives the same collisions and faults; primary loop 1.25 ms per cycle at the median, 16.6 ms p99, 43 ms max on one laptop core (Python 7.4 / 36 / 90 ms); an opt-in iteration budget bounds the cycle. No embedded timing yet. The tuned HAE-async also runs with its primary loop in C++ inside the nuPlan wrapper (`planner.async_hae_planner.cpp=true`): CLS within 0.01 of Python on the 435 mini scenarios and within 0.04 on the 335 interPlan scenarios, same road-failure and at-fault counts. |

The 435-scenario scores above are on the Val14 scenario **types** taken from the mini logs. The full Val14 split
(1,118 scenarios) is in [docs/nuplan.md](docs/nuplan.md#val14): untuned HAE-sync 73.94 / 73.97 CLS (non-reactive /
reactive, out of 100) against PDM-Closed 92.84 / 92.13; the tuned profile (comfort limits, lateral shift,
heading margin, turn limit; developed as opt-in settings, now the default of the `hae_planner` configs) reaches 81.19 / 83.23 (earlier code and tracker); the tuned defaults on the final code with the devkit LQR tracker, as PDM-Closed, score 81.02 / 83.07 (HAE-sync), 80.92 / 82.71 (HAE-async) and 81.46 / 81.95 (no HAE). Since then `route_end_stop` (a stop line where the route's lanes end; developed on interPlan) is also on in the tuned HAE-sync configs; it is not part of these results; on Val14 it changes CLS by -0.07 / -0.01 (intervals contain zero). The profile was
developed with repeated looks at Val14, so that is not an independent result. Tables: [RESULTS.md, section 10](RESULTS.md#10-full-val14-1118-scenarios) and the development studies in [section 11 of the archive](docs/results_archive.md).

## Repository layout

| Path | Contents |
|---|---|
| `docs/method.md` | The method: dynamics skeleton, time-aware corridor, coupled QP, HAE levels, asynchronous schedule, L4 reachability guarantee. |
| `docs/experiments.md` | Experimental design: planners, scenarios, metrics, nuPlan protocols. |
| `RESULTS.md`, `docs/results_archive.md` | Headline results and the archived tables, generated by `sim/make_results_md.py` from the JSON archives. |
| `docs/nuplan.md` | nuPlan setup and runs: devkit environment, official protocol, interPlan, Val14, opt-in experiments. |
| `sim/` | Planners, scenarios, evaluation scripts, tests and the archived JSON results. |
| `sim/nuplan_official/` | nuPlan devkit wrapper, launch scripts, Hydra configs and the official-results summarizer. |
| `sim/latency/` | C++ implementation of HAE-async (primary loop, escape ladder, Clarabel backstop), its parity tests against Python, the cycle profiler, timing and benchmark scripts. See its [README](sim/latency/README.md). |
| `sim/figs/`, `figures/` | Figures and their scripts. |
| `run_batch.py` | Full batch: every synthetic study, the six nuPlan replay settings and the analyses. |

## Installation

Python 3.13 for the main environment:

```bash
git clone https://github.com/yycao68/hae-spatiotemporal-planning.git
cd hae-spatiotemporal-planning
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The nuPlan experiments need a second environment (Python 3.11) with the nuPlan devkit and tuPlan Garage, and
the nuPlan maps and logs, which are downloaded separately under the nuPlan license. See
[docs/nuplan.md](docs/nuplan.md).

The C++ implementation (`sim/latency/cpp`, optional) needs a C++17 compiler, CMake 3.20 or newer and Rust (`cargo`,
for the Clarabel backstop); CMake fetches OSQP 1.0.0 and Clarabel 0.11.1 itself. Its Python module, for
closed-loop runs in the nuPlan replay, also needs `pybind11`:

```bash
cmake -S sim/latency/cpp -B sim/latency/cpp/build -DCMAKE_BUILD_TYPE=Release \
      -DHAE_PYTHON=ON -DPython_EXECUTABLE=$(which python3)
cmake --build sim/latency/cpp/build -j
```

## Quick start

```bash
cd sim
python3 -m unittest discover -q   # contract tests, ~30 s (devkit tests are skipped without the devkit)
python3 verify_skeleton.py        # fixed QP skeleton, coupling, Hessian unchanged by the HAE term
python3 l1_probe.py               # L1 linear-cost recovery of a stale zero-speed intent
python3 make_results_md.py        # rebuild RESULTS.md from the archived JSON files
```

## Reproducing the results

Run each script from `sim/`. Times are for a nine-worker run on an Apple-silicon laptop. **The scripts
overwrite the archived result files in `sim/`**; to compare a rerun against the archive, run it in a separate
copy (`git archive`, as in the full batch below) and diff the JSON files.

| Result | Command | Output | Time |
|---|---|---|---|
| Designed scenarios, level ablation, mixed benchmark, oracle confusion | `python3 coupled_tables.py --n-mc 50 --n-per-level 10` | `coupled_tables.json` | ~1 h |
| SSC baseline (scenarios, mixed, box durations, adversarial) | `python3 ssc_compare.py` | `ssc_compare.json` | ~10 min |
| Asynchronous schedule: success and primary-loop latency | `python3 async_rerun.py`, `python3 async_latency.py` | `async_tables.json`, `async_latency.json` | ~20 min |
| Adversarial events F, G1, G2 and 24 random reveals | `python3 adversarial.py` | stdout | ~10 min |
| L4 stopping certificate and safe set | `python3 reachability.py` | stdout, `figs/reach_combined.png` | seconds |
| Cut-in robustness map and SSC box durations | `python3 robustness_map.py --workers 9`, then `--ssc-boxes 0.2 0.4 1.0` | `robustness_map.json` | ~35 min |
| Threshold sensitivity (35 variations) | `python3 threshold_sensitivity.py --workers 9` | `threshold_sensitivity.json` | 20 min - 5 h |
| 100 episodes at +-20 % / +-30 %, extended comfort metrics | `python3 comfort_study.py --workers 9` | `comfort_study.json` | ~4 min |
| Kinematic-bicycle closed loop | `python3 bicycle_closed_loop.py` | `bicycle_closed_loop.json` | minutes |
| L3 severity sweep, L1 parameters | `python3 l3_sweep.py --n-mc 12`, `python3 l1_probe.py` | stdout | ~20 min |
| Fixed skeleton and unchanged Hessian | `python3 verify_skeleton.py` | stdout | ~1 min |
| nuPlan replay, six settings (needs the nuPlan mini logs) | `python3 nuplan_replay.py ...` (see `run_batch.py`), `python3 nuplan_analysis.py`, `python3 nuplan_section6.py` | `nuplan_results/analysis.json`, `section6.json` | ~2.5 h |
| Warm start versus factorization reuse | `python3 nuplan_factorization.py --windows 120` | `nuplan_results/factorization_verified.json` | host dependent |
| Official nuPlan simulation (devkit environment) | `sim/nuplan_official/run_matrix.sh` from the repository root | `nuplan_official/official_results.json` | ~3 h |
| C++ implementation: parity with Python and timing (needs the nuPlan mini logs to write the cases) | `latency/make_cases.sh`, then `latency/run_benchmark.sh <cases>` (from the repository root: `sim/latency/...`) | `latency/results/<arch>-<date>/` | ~1 h |
| C++ HAE-async in closed loop; per-cycle iteration budget | `python3 nuplan_replay.py --planners async_hae,cpp_async_hae ...` (or `cpp_full_async_hae`), `--cycle-iters <n>`; `python3 latency/compare_closed_loop.py <file>` | `latency/results/*.json` | 10-40 min |
| Figures (failure modes, architecture, scenarios D and E) | `python3 ../figures/make_fig1_failure_modes.py`, `make_architecture_fig.py`, `make_scenario_figs.py` | `figs/` | ~1 min |

**Full batch.** `python run_batch.py` from a frozen copy of the repository root runs every synthetic study, the
six nuPlan replay settings with the adapted devkit baselines, and the analyses (~3 h with nine workers):

```bash
D=$(mktemp -d) && git archive HEAD | tar -x -C "$D" && cd "$D" && python run_batch.py
```

`HAE_WORKERS` sets the worker count (default 9) and `NUPLAN_PY` the devkit Python (default
`~/nuplan-env/bin/python`). The official simulation runs separately (`sim/nuplan_official/run_matrix.sh`, then
`summarize.py`). Results reproduce exactly between runs on one host apart from timings; the regression set
`python3 golden.py --out new.json --compare <earlier>.json` compares two code versions field by field.

## Code map (`sim/`)

| Module | Role |
|---|---|
| `common.py` | Triple integrator with precomputed batch matrices, collision geometry, comfort metrics. |
| `scenarios.py` | Scenarios A-E, obstacle model, the time-aware corridor (`build_homotopy`). |
| `coupled_planner.py` | The coupled QP (`DirectCoupledOSQP`: OSQP fast path; `CoupledQP`: CVXPY/Clarabel backstop), the first-step steering check, HAE-sync (`CoupledSingleStageHAE`) and the coupled baselines. |
| `async_coupled_planner.py` | HAE-async (`CoupledAsyncHAE`): only the escape level is reused, re-solved from the current state. |
| `planners.py` | Decoupled DP + piecewise-jerk baseline, the L4 brake primitive. |
| `ssc_planner.py` | Reimplementation of the core of the spatio-temporal semantic corridor planner (Ding et al., RA-L 2019). |
| `reachability.py` | Closed-form L4 stopping distance and the robust safe set. |
| `benchmark.py`, `mixed_benchmark.py` | Closed-loop rollout and the mixed-event sampler. |
| `nuplan_replay.py`, `nuplan_analysis.py`, `nuplan_section6.py` | nuPlan replay, rates with log-bootstrap intervals, paired differences. |
| `nuplan_official/` | Devkit planner wrapper (`hae_nuplan_planner.py`), launchers, summarizer, interPlan launcher and opt-in experiments. |
| `golden.py`, `invariants.py` | Regression set and per-step invariant checker. |
| `latency/` | C++ HAE-async (`cpp/`: corridor, QP fast path, Clarabel backstop, primary loop, escape ladder, Python module), the case dumpers and parity tests, `cpp_planner.py` (`cpp_async_hae`, `cpp_full_async_hae` for the replay), `cycle_profile.py`. |
| `make_results_md.py` | Generates `RESULTS.md`. |

`verify_results.py` (except `check_batch_dynamics`), `baselines_ci.py`, `ablation.py`, `direct_osqp_proto.py`
and `profile_latency.py` exercise the earlier per-axis planners and are kept for reference.

## Scope and limitations

- **Simulation only.** Point-mass Frenet axes with kinematic-bicycle and nuPlan (LQR + bicycle) checks; no tire or
  actuator-delay model in the optimizer, no hardware.
- **Steering feasibility** is enforced by linear bounds and a sampled check of the executed step on a locally
  straight frame, not by a full-horizon or curved-road certificate.
- **The L4 certificate** is longitudinal: it assumes a stopped blocker, no lateral motion at L4 entry, a
  straight reference and an ideal brake hold.
- **nuPlan replay** is this project's own protocol (ego executes its plan exactly, expert path as reference
  line, turns skipped, idealized perception). The adapted devkit SimplePlanner and IDMPlanner use the same
  windows but are not official challenge scores.
- **Official nuPlan results** in RESULTS.md use the Val14 scenario types of the mini logs; the full Val14 runs are in
  [docs/nuplan.md](docs/nuplan.md#val14) and are not an independent test of the tuned profile. The interPlan comparison is in
  RESULTS.md section 7 (same-protocol baselines, development and hold-out bases).
- **SSC** is a reimplementation of the planner's core, not the authors' full system.
- **Timing** is measured on a laptop (Python, and C++ on one core); no embedded board has been measured. The
  primary loop's 500-iteration cap bounds one QP solve, not a cycle; the opt-in per-cycle iteration budget
  (`--cycle-iters`) bounds the cycle. A budget of 1,000 iterations leaves the replay's collisions and faults unchanged; 500 adds one at-fault
  window. The escape ladder's measured time exceeds the 100 ms escape-delay model in 1.7 % of launches (see
  [sim/latency](sim/latency/README.md)).

## Citation

If you use this code, please cite:

```bibtex
@misc{cao2026hae,
  title  = {Time-Aware Spatiotemporal Corridor Planning with Hybrid Asynchronous Escape},
  author = {Cao, Yongyan and Chen, Jianliang and Tang, Jinshan},
  year   = {2026},
  note   = {Code: https://github.com/yycao68/hae-spatiotemporal-planning}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The nuPlan dataset, the nuPlan devkit, tuPlan Garage (PDM-Closed) and interPlan are third-party projects under
their own licenses; they are not included here.
