# Latency

A C++ implementation of HAE-async, its primary planning loop and its escape ladder (with the exact backstop on
Clarabel), checked against the Python planner, and its timing.

* **Cycle by cycle** (16 nuPlan replay logs, 12,000 cycles): every cycle agrees with Python (status, level, hold,
  escape launches, trajectory within 2e-11).
* **Closed loop** (all 64 logs, 1,050 windows, main setting): the same 8 collisions and 4 at-fault windows as the
  Python planner; the same decisions in 1,049 windows; one window differs after the trajectories drift apart by
  last-bit differences (checked: fed Python's states, the C++ loop reproduces Python there exactly).
* **Latency** (Apple M1 Max laptop, one core): the C++ primary loop takes 1.25 ms per cycle at the median, 16.6 ms
  at p99 and 43 ms at most (closed loop over all 64 logs: 1.28 / 15.5 / 57.7 ms), against 7.4 / 36 / 90 ms in Python.
  Cycle time is about 0.2 ms plus 14.6 us per OSQP iteration.
* **Hard per-cycle bound** (opt-in): an OSQP iteration budget per cycle bounds the whole cycle; at 1,000
  iterations the C++ worst cycle is 16 ms (bound about 17 ms) and the closed-loop collisions and faults are
  unchanged; 500 is too tight (one more at-fault window). Off by default.
* **Embedded hardware**: not measured yet; `make_cases.sh` and `run_benchmark.sh` do it in two commands.
* **The escape ladder in C++** (`hae_ladder`, with the Clarabel backstop): the same level as Python at all 659
  launches of the corpus; HAE-async entirely in C++ agrees with Python on all 12,000 cycles and, in closed loop on
  all 1,050 windows, matches the run with only the primary loop in C++ (same collisions, faults and decisions).
  A ladder call takes 7.4 ms at the median but 185 ms at p99 and 0.46 s at most, as in Python: its tail is the
  solvers (6,000-iteration OSQP solves, Clarabel), so 1.7 % of launches exceed the 100 ms escape-delay model.

| File | Contents |
|---|---|
| `cycle_profile.py` | Times each planning cycle of HAE-sync and HAE-async by function on the nuPlan replay; records and replays a corpus of cycle inputs and outputs |
| `cycle_profile.json` | Profile of the first 16 replay logs (300 windows, 12,000 cycles per planner) |
| `dump_corridor_cases.py` | Replays a recorded corpus with the Python planners and dumps every corridor construction (inputs, outputs, Python time) |
| `dump_qp_cases.py` | Same for every fast-path QP attempt, per QP instance in call order (inputs, OSQP status and iterations, accepted plan, steering-check result, Python time without the backstop) |
| `dump_fast_solve_cases.py` | Same for every HAE-async fast solve (`CoupledAsyncHAE._fast_solve`, the primary loop's compute), per planner in call order |
| `cpp_planner.py` | `cpp_async_hae`: a replay planner running the C++ loop through the `hae_cpp` Python module, with the Python ladder off the loop |
| `compare_closed_loop.py` | Compares two planners of a replay file window by window (decisions exactly, continuous metrics by largest difference) and their latency |
| `make_cases.sh`, `run_benchmark.sh` | Write all case files (needs the nuPlan data); build and run every test on them (needs only a C++ compiler and CMake), e.g. on an ARM board |
| `dump_ladder_cases.py` | Same for every call HAE-async makes to its escape ladder (`CoupledSingleStageHAE.plan`): inputs, level, status, plan, Python time |
| `results/` | `closed_loop_cv_log_d01.66.json` (replay of `async_hae` and `cpp_async_hae`, all 64 logs, single process) and one folder of test outputs per benchmarked machine |
| `dump_cycle_cases.py` | Same for complete HAE-async planning cycles (`CoupledAsyncHAE.plan`): inputs, the off-loop ladder's level at each launch, Python's primary-loop latency, outputs |
| `cpp/` | C++ library (CMake): `hae_async_loop`, HAE-async's complete primary loop (mode state machine, hold check, brake law; `cycle_parity` replays recorded cycles end to end, with `--ladder` also the escape ladder); `hae_ladder`, the escape ladder (`ladder_parity`); the exact backstop on Clarabel 0.11.1 (built with cargo; `-DHAE_CLARABEL=OFF` leaves it out); `hae_corridor`, the time-aware corridor (`scenarios.build_homotopy` with the replay's obstacle predictions); `hae_qp`, the coupled QP's fast path (`DirectCoupledOSQP._solve_once` without the exact backstop, the steering-check retries) and `first_step_steering_ok`; `hae_primary`, HAE-async's per-mode fast solve (candidate lanes, `reach_max`, `solve_footprint_consistent` with the forward-AEB check, `merge_topology`); `corridor_parity`, `qp_parity` and `fast_solve_parity`, their parity tests and benchmarks |

```bash
python3 sim/latency/cycle_profile.py --logs 16                  # profile
python3 sim/latency/cycle_profile.py --logs 16 --record <dir>   # also record the cycle corpus
python3 sim/latency/cycle_profile.py --check <dir>              # replay the corpus without nuPlan data
```

The corpus (about 5 MB per planner per log) is not kept in the repository; regenerate it with `--record`.
A C++ implementation is checked against it cycle by cycle.

## C++ corridor

```bash
cmake -S sim/latency/cpp -B sim/latency/cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build sim/latency/cpp/build -j
python3 sim/latency/dump_corridor_cases.py --corpus <corpus> --cycles 2000 --out <cases.txt>
sim/latency/cpp/build/corridor_parity <cases.txt>      # exit 0 only if every corridor matches bit for bit
```

The port keeps Python's order of floating-point operations and builds without fused multiply-add
(`-ffp-contract=off`), so it returns the same doubles. On 16,440 corridor calls from 4,000 recorded cycles
(2,000 per planner, 55 obstacles per call on average; Apple M-series laptop, one core): every value identical;
5.5 us per call at the median (p99 21 us, warm cache, each call repeated 20 times) against 1.37 ms in Python
(p99 5.6 ms), about 250 times faster in total. Corridor construction is 54 % of a Python planning cycle.

## C++ QP fast path

```bash
python3 sim/latency/dump_qp_cases.py --corpus <corpus> --cycles 2000 --out <qp_cases.txt>
sim/latency/cpp/build/qp_parity <qp_cases.txt>   # exit 0 if every accept/reject and steering decision agrees
```

`hae_qp` assembles the same constraint matrix (checked against Python's CSC arrays), sets the same OSQP settings
and bounds, and keeps OSQP's factorization and warm start between solves as Python does; the attempts are replayed
per QP instance in call order. CMake fetches and builds OSQP 1.0.0, the version the Python `osqp` wheel bundles,
without OSQP's profiling, interrupt and printing hooks (`-DHAE_SYSTEM_OSQP=ON` uses an installed one; the Homebrew
build was about 20 % slower per solve). Because OSQP's iterations amplify last-bit differences, the comparison is by
decision and tolerance rather than bit for bit.

On 8,362 attempts from the same 4,000 recorded cycles (127 QP instances): every accept / reject decision, every
pre-check, and every OSQP status and iteration count agrees; accepted plans differ by at most 9e-14 and objectives by
1e-10 relative; the steering check agrees on all 7,056 accepted plans (23 rejected). Time per attempt:

| | p50 | p99 | max |
|---|---|---|---|
| C++ attempt, HAE-async primary (OSQP cap 500 iterations) | 0.85 ms | 7.4 ms | 7.6 ms |
| C++ attempt, 6000-iteration cap | 0.84 ms | 15.2 ms | 89 ms |
| of which C++ code around OSQP (all attempts) | 10 us | 18 us | |
| Python attempt (all) | 1.25 ms | 12.3 ms | 88 ms |

The QP attempt is OSQP itself: C++ removes only Python's bookkeeping around it (about 1.2 times faster in total).
Its bound is the iteration cap, about 15 us per OSQP iteration on this machine.

## C++ HAE-async fast solve

```bash
python3 sim/latency/dump_fast_solve_cases.py --corpus <corpus> --cycles 100000 --out <fs_cases.txt>
sim/latency/cpp/build/fast_solve_parity <fs_cases.txt>   # exit 0 if every call agrees with Python
```

`_fast_solve` is everything the HAE-async primary loop computes in a cycle: in modes 0, 1 and 3 the candidate lanes,
each solved by `solve_footprint_consistent` (corridor from lane membership, solve, rebuild the corridor from the
plan's own lateral path, re-solve up to three times; in L3 the forward-AEB check), the best objective winning; in
mode 2 `merge_topology` for both targets; in mode 4 the brake request. Only `_fast_solve` uses the primary QP, so
replaying its calls in order reproduces OSQP's warm-start sequence.

On all 13,258 fast solves of the 16-log corpus (300 windows, 12,000 cycles): every call returns a plan exactly when
Python does, with the same AEB and brake flags, and the plans agree to 9e-14. Modes 0, 2, 3 and 4 occur; mode 1 (L1)
does not in these logs.

| Mode | Calls | C++ p50 | C++ p99 | C++ max | Python p50 | Python p99 | Python max |
|---|---|---|---|---|---|---|---|
| 0 (nominal) | 12,533 | 1.24 ms | 14.4 ms | 29.2 ms | 7.09 ms | 26.7 ms | 62.7 ms |
| 2 (L2 topology) | 341 | 5.21 ms | 22.6 ms | 29.3 ms | 14.1 ms | 41.4 ms | 56.0 ms |
| 3 (L3) | 98 | 0.01 ms | 7.33 ms | 7.33 ms | 2.06 ms | 10.2 ms | 10.3 ms |
| 4 (L4 brake request) | 286 | 0 | 0 | 0 | 0 | 0 | 0 |
| all | 13,258 | 1.24 ms | 14.5 ms | 29.3 ms | 7.05 ms | 29.0 ms | 62.7 ms |

About 2.9 times faster in total. The tail is OSQP: a fast solve makes up to two candidates x three footprint solves
x three steering retries of at most 7.6 ms each (500 iterations); the C++ code around them is microseconds.

## C++ HAE-async primary loop, end to end

```bash
python3 sim/latency/dump_cycle_cases.py --corpus <corpus> --cycles 100000 --out <cycle_cases.txt>
sim/latency/cpp/build/cycle_parity <cycle_cases.txt>   # exit 0 if every cycle agrees with Python
```

`AsyncPrimaryLoop` is `CoupledAsyncHAE.plan`: the centripetal offsets from the reference curvature, the fast solve in
the current mode, the L1 / L2 triggers and their hysteresis, the L4 standing relaunch, launching an escape and adopting
its level after the modelled 100 ms delay, the checked hold (`shifted_plan_if_safe`: the executed step swept at 21
samples with segment tests, the margin over the certified rows, the first-step steering check) and the L4 brake law
(`coupled_brake`: lateral stop ramps, budget-limited braking, reduced braking near standstill, steering feasibility,
the slope fallback). The escape ladder itself runs off the loop and is not ported: the loop takes the level the
Python ladder returned at each launch as recorded input.

All 12,000 cycles of the 16-log corpus (300 windows, each a fresh loop) agree with Python: the same status, escape
level, hold flag and escape launches, the same number of trajectory rows, and trajectories within 2e-11.

| Cycle status | Cycles | C++ p50 | C++ p99 | C++ max | Python p50 | Python p99 | Python max |
|---|---|---|---|---|---|---|---|
| optimal | 10,630 | 1.24 ms | 14.4 ms | 43.4 ms | 6.94 ms | 33.3 ms | 83.9 ms |
| hold_track | 513 | 4.17 ms | 14.6 ms | 21.9 ms | 9.93 ms | 30.4 ms | 36.2 ms |
| escape_applied | 513 | 4.36 ms | 29.5 ms | 39.4 ms | 17.8 ms | 51.6 ms | 90.4 ms |
| hold_brake | 224 | 0.10 ms | 36.6 ms | 40.9 ms | 11.1 ms | 39.9 ms | 48.9 ms |
| escape_brake | 89 | 0.05 ms | 29.6 ms | 29.8 ms | 8.95 ms | 36.7 ms | 36.8 ms |
| hold_prev (+ brake) | 31 | 7.4 ms | 14.9 ms | 14.9 ms | 19.2 ms | 30.1 ms | 43.9 ms |
| **all** | **12,000** | **1.26 ms** | **16.8 ms** | **43.4 ms** | 7.37 ms | 36.2 ms | 90.4 ms |

Python's time is the planner's reported primary-loop latency (the off-loop escape excluded), measured while
dumping. The C++ tail is the number of QP solves a cycle makes (a cycle that returns to nominal or adopts an escape
solves in two modes), each bounded by OSQP's 500-iteration cap (at most 7.6 ms here).

## Closed loop in the nuPlan replay

```bash
cmake -S sim/latency/cpp -B sim/latency/cpp/build -DHAE_PYTHON=ON -DPython_EXECUTABLE=$(which python3)
cmake --build sim/latency/cpp/build -j
cd sim && python3 nuplan_replay.py --workers 1 --planners async_hae,cpp_async_hae \
    --out latency/results/closed_loop_cv_log_d01.66.json && cd ..
python3 sim/latency/compare_closed_loop.py sim/latency/results/closed_loop_cv_log_d01.66.json
```

`cpp_async_hae` (`cpp_planner.py`) runs the C++ loop every cycle; when the loop launches an escape it calls the
Python ladder (`CoupledSingleStageHAE`, the same off-loop oracle as `CoupledAsyncHAE`) for the level. Its reported
latency is the C++ loop without that call, as `CoupledAsyncHAE` reports its primary loop without the escape. The
run above is single-process, so both planners are timed without contention (about 40 minutes).

Main setting (CV prediction, logged agents, d0 = 1.66 m), all 1,050 windows:

| | `async_hae` (Python) | `cpp_async_hae` (C++ loop) |
|---|---|---|
| Windows with a collision / at fault | 8 / 4 | 8 / 4 |
| Primary-loop latency p50 / p95 / p99 / max | 7.93 / 23.5 / 41.0 / 97.7 ms | 1.28 / 8.88 / 15.5 / 57.7 ms |

Decisions (statuses, levels, collisions, faults, events, lane changes, brake cycles) are identical in 1,049 of
1,050 windows, and every non-timing field in 1,010. In closed loop the executed state feeds the next cycle, so
last-bit differences pass through OSQP's warm start and move later solutions within OSQP's tolerance: 40 windows
differ in continuous metrics (largest: final station 0.11 m, average speed 0.025 m/s, minimum gap 0.012 m). In one
window (`2021.07.09.20.59.12_veh-38_01208_01692`, t0 = 81 s, near standstill) Python's nominal solve fails at cycle 38
and it brakes, while the C++ loop's succeeds. Replayed open loop on Python's own states, the C++ loop reproduces
Python's 40 cycles of that window exactly, including the brake, so the difference is drift, not a porting error.

## Worst-case cycle time

`cycle_parity` counts OSQP solves and iterations per cycle. On the 12,000 recorded cycles: QP solves per cycle
p50 1, p99 5, max 10; OSQP iterations per cycle p50 75, p99 1,100, max 3,000. A least-squares fit gives cycle time
= 0.19 ms + 14.6 us per OSQP iteration on the M1 Max; no cycle spends more than 2.6 ms beyond its iteration term.

The structure allows more than was observed. One fast solve makes at most 2 candidates x 3 footprint solves x 3
steering retries = 18 QP solves (modes 0 / 1), 2 targets x 6 merge iterations x 3 = 36 (mode 2) or 9 (mode 3), and a
cycle runs at most two fast solves that reach the QP (the current mode and the nominal check, or the current mode
and the adopted escape). With every solve at the 500-iteration cap that is up to 72 x 500 = 36,000 iterations, about
0.53 s on this machine: the iteration cap bounds a solve, not a cycle, and the structural bound exceeds the 0.2 s
replanning period, although the observed maximum (43 ms) is far below it. A hard per-cycle bound needs a per-cycle
iteration budget, with the hold or brake as the outcome when it runs out; see the next section.

## Per-cycle iteration budget (opt-in)

`CoupledAsyncHAE.CYCLE_ITERS` (Python; `--cycle-iters` in `nuplan_replay.py` and `dump_cycle_cases.py`) and
`LoopParams::cycle_iters` (C++) give the primary loop an OSQP iteration budget per cycle. Each solve runs with
`max_iter = min(500, what is left)`; in a cycle that adopts an escape level, half of the budget is reserved for
the adopted level's re-solve (a pending L2 that is dropped because lane changes are no longer allowed reserves
nothing). Once it is spent, further solves report infeasible
without running OSQP (status `iteration_budget`). If the budget cuts the adopted level's
re-solve short (a solve refused, or stopped unconverged at a cap the budget lowered), the level stays adopted: the
loop holds the checked previous plan or brakes for that cycle instead of entering L4. Every other failure, also one
the budget caused, is handled as without a budget: the escape is launched (it runs off the loop, so it costs the
primary nothing). Two earlier rules were dropped: holding instead of escalating in every mode stalled an L2 lane
change in front of a follower at 500 iterations, and holding in nominal mode could mask real infeasibility (the
escape was never launched while the budget kept running out). `clarabel_only` cannot be combined with a budget. The cycle then
takes at most about budget x time per iteration + the fixed part (at most 2.6 ms here). It is off by default: with it
off, the golden regression shows 0 differing fields against the code before it was added.

The budget counts iterations, not time, so runs are deterministic, and the C++ loop agrees with Python with it on
(all 12,000 recorded cycles at 1,000 iterations; closed loop on 4 logs, 82 windows, identical decisions). Closed loop,
all 64 logs (1,050 windows), HAE-async in Python against the archived default run (`results/budget_*.json`):

| Budget per cycle | Collisions / at fault | Windows with L4 | Hold-brake cycles | Mean speed | Same decisions as off |
|---|---|---|---|---|---|
| off (default) | 8 / 4 | 35 | 108 | 4.326 m/s | - |
| 2,000 | 8 / 4 | 35 | 109 | 4.326 m/s | 1,047 |
| 1,000 | 8 / 4 | 36 | 111 | 4.320 m/s | 1,033 |
| 500 | 9 / 5 | 31 | 125 | 4.315 m/s | 935 |

At 500 iterations one window gains an at-fault collision (`2021.06.08.12.54.54_veh-26_04262_04732`, t0 = 321 s):
the primary solves stop at the cap and their truncated iterates still pass the acceptance test, so the planner
keeps a plan the converged solve would have replaced by an L2 escape, and later merges at 3.7 m/s in front of a
10 m/s follower. Every variant of the budget rule tried (a reserve in every cycle, holding instead of escalating in
every mode) changed a different window at 500, so 500 is too tight for this planner; at 1,000 and 2,000 every
variant kept 8 / 4. (An earlier version reserved nothing and treated a spent budget as infeasibility; it forced L4
after an adoption whose re-solve the primary had starved, inflating the L4 column: 39 windows at 1,000, 44 at 500.)

C++ primary loop with the budget (12,000 recorded cycles, M1 Max): at 1,000 iterations p50 1.27 ms, p99 14.9 ms,
max 16.0 ms (without: 43 ms); at 500, max 8.6 ms. The bound is about B x 14.9 us + 2.6 ms. The budget is a
per-target setting: on a board k times slower per iteration, B bounds the cycle near k x (14.9 us x B + 2.6 ms);
choose the largest B that fits the period, and not below 1,000 here.

## Embedded hardware

On a machine with the nuPlan mini logs and the Python environment:

```bash
sim/latency/make_cases.sh ~/data/nuplan/latency_cases      # corpus + four case files, about 0.6 GB
```

Copy that folder to the target (for example a Jetson Orin) with this repository, then:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks                   # Jetson: maximum power mode, fixed clocks
sim/latency/run_benchmark.sh <case_folder>                  # builds, runs the four tests, writes results/<arch>-<date>/
```

The script needs only a C++17 compiler, CMake 3.20 and network access for the OSQP source, and exits 0 only if every
test agrees with Python. `results/apple-m1max-20261202/` is its output on the laptop.

## The escape ladder in C++

`EscapeLadder` (`hae_ladder`) is `CoupledSingleStageHAE.plan` up to the plan and level it chooses: the candidate
lanes with the exact backstop, the L2 speed-gain upgrade, the L1 stall watchdog and `_escape` (L2 topology, the L3
emergency QP with the forward-AEB check, the L4 brake state). It is HAE-async's off-loop oracle and HAE-sync's
planning cycle; not ported is the trajectory of a cycle with no plan at all (coast and lateral settle, level 0).

The exact backstop (`CoupledQP.prob_exact`) runs on Clarabel 0.11.1, the version of the Python `clarabel` package,
through its C interface (Clarabel.cpp, built with cargo: Rust is needed to build). CVXPY hands Clarabel the problem
with auxiliary variables for the squared terms (640 variables); the C++ backstop gives Clarabel the same QP in the
direct form (356 variables, equalities in the zero cone, finite bounds in the nonnegative cone, default settings),
then accepts the result as Python does (rollout, every row against the true limits). On the 93 backstop solves of
the QP cases: the same status and the same plan / no plan as Python in all 93, plans within 1e-5 at the median and
7e-4 at most (solver tolerance).

```bash
python3 sim/latency/dump_ladder_cases.py --corpus <corpus> --out <ladder_cases.txt>
sim/latency/cpp/build/ladder_parity <ladder_cases.txt>          # exit 0 if every level agrees
sim/latency/cpp/build/cycle_parity <cycle_cases.txt> --ladder  # HAE-async entirely in C++
```

All 659 ladder calls of the 16-log corpus (300 windows): the same escape level (568 L0, 27 L2, 64 L4) and status as
Python, plans within 1e-6 in 655 (the other four within 1 cm, from the backstop's tolerance). With the C++ ladder
in the loop, all 12,000 cycles still agree with Python. Closed loop (`cpp_full_async_hae`, all 64 logs,
`results/closed_loop_full_cpp_cv_log_d01.66.json`, 9 workers): the same 8 collisions and 4 at-fault windows,
decisions identical in 1,049 of 1,050 windows, exactly as with only the primary loop in C++ (the replay's backstop
counter, which hooks the Python oracle, is left out of the comparison: `--ignore backstop`).

| Ladder call | p50 | p99 | max | above 100 ms |
|---|---|---|---|---|
| C++ | 7.4 ms | 185 ms | 0.46 s | 11 of 659 (1.7 %) |
| Python | 16.9 ms | 192 ms | 0.48 s | 13 of 659 |

The ladder gains little from C++ in the tail: there it is the solvers (OSQP up to 6,000 iterations per solve, then
Clarabel). HAE-async's evaluation models the escape delay as a fixed 100 ms (`ESCAPE_MS`); measured, 1.7 % of
launches take longer (two above 200 ms) even in C++. The safety argument does not depend on it (the loop holds a
checked plan or brakes while the escape is pending), but a deployment would set the delay model from the measured
tail of the target, or run the replay with the measured time (`--escape-ms 0`).

## Experiment: Clarabel in place of OSQP

`QPConfig::clarabel_only` (C++ only; `qp_parity <qp_cases.txt> --clarabel`) solves every QP with Clarabel instead of
OSQP, with the same rows and the same acceptance, and compares with Python's final outcome of each attempt (its fast
path, or its backstop where it used one). On the 7,193 attempts of the QP cases that reach a solver (M1 Max):

| | OSQP (planner) | Clarabel instead |
|---|---|---|
| Solve time p50 / p99 / max | 0.88 / 12.8 / 89 ms | 3.8 / 8.2 / 11.6 ms |
| Accepted | 7,136 (with Python's backstop) | 7,175 |
| Same accept / reject as Python | - | 99.4 % |
| Plan vs Python's accepted plan | - | p50 1e-5, p99 0.7 m, max 1.6 m |

Clarabel is four times slower at the median but bounded far more tightly (an interior-point method takes a nearly
constant number of iterations, with no warm start), and it accepts more plans because it reaches the exact optimum
where OSQP's capped iterates fail the acceptance test. Its plans differ from OSQP's by up to 1.6 m: OSQP stops at a
relative tolerance of 5e-4 (and at its cap), so on flat parts of the objective (the soft corridor tail) its accepted
plans are not the optimum. Replacing OSQP would change the planner's behaviour and every reported result; it is not
done. A better-targeted use is the off-loop ladder, whose tail (p99 185 ms) is the 6,000-iteration OSQP solves.

## Experiment: the escape ladder on Clarabel

The ladder's tail is its OSQP solves (6,000-iteration cap) and the backstop. With `QPConfig::clarabel_only` on the
ladder's QP only (C++; `ladder_parity <ladder_cases> --clarabel`, `cycle_parity <cycle_cases> --ladder-clarabel`,
replay planner `cpp_full_async_hae_clarabel`), every ladder solve runs on Clarabel; the primary loop is unchanged.

| Ladder call (659 launches of the corpus) | p50 | p99 | max | above 100 ms | same level as Python |
|---|---|---|---|---|---|
| C++, OSQP + Clarabel backstop (as Python) | 7.4 ms | 185 ms | 0.46 s | 11 | 659 |
| C++, Clarabel only | 14.9 ms | 42.7 ms | 131 ms | 1 | 659 |
| Python | 16.9 ms | 192 ms | 0.48 s | 13 | - |

The level, the only thing HAE-async takes from the ladder, is the same as Python's at every launch (the ladder's own
plans differ by up to 1.9 m, as in the QP experiment, but the loop never executes them). With it, all 12,000
recorded cycles still agree with Python, and in closed loop on all 64 logs
(`results/closed_loop_clarabel_ladder_cv_log_d01.66.json`, 9 workers) the results are identical to the C++ planner
with the OSQP ladder: 8 / 4 collisions / at fault, decisions identical in 1,049 of 1,050 windows. On Clarabel the
ladder's median doubles but its p99 falls from 185 to 43 ms, so the 100 ms escape-delay model holds for all but one
of 659 launches. It is an experiment, not the default: the Python ladder (and HAE-sync) still use OSQP.

## The tuned planner in the official nuPlan wrapper

`planner.async_hae_planner.cpp=true` (HAE-Async only; other planners raise `ValueError`) runs the primary loop in
`hae_cpp` through `nuplan_official/cpp_backend.py` (`CppAsyncComfort`). Build once with
`cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DHAE_PYTHON=ON -DHAE_CLARABEL=OFF
-DPython_EXECUTABLE=$(which python3) && cmake --build cpp/build -j`; the module is imported from `cpp/build`.

What the tuned profile needs in C++ (all optional constructor/`plan()` arguments, defaults reproduce the untuned loop):

- a second comfort QP (`comfort_qp`, `nominal_amin`) used in modes 0 and 1; modes 2 and 3 keep the full QP and the
  emergency bound. Not supported together with `cycle_iters > 0`;
- per-cycle `ego_extra` (heading margin in the in-lane test and the lane-clear distance), `target_offsets` (lateral
  shift, own lane only) and `accel_cap` (turn limit on the comfort QP's `a_max`; NaN means none).

The escape ladder stays the Python tuned HAE-Sync comfort planner (same oracle as the Python HAE-Async). Gaps: no Clarabel
backstop (no Rust toolchain here), HAE-Sync and No HAE are not ported, and a bypass or reference swap rebuilds the loop.

A stale-port bug found by the comparison: the Python commit that unified the rest-speed threshold to 0.01 m/s had not been
applied to the C++ loop (it still used 1e-8/1e-12), so at the first standstill cycle with lateral velocity the C++ loop
returned `hold_brake` where Python solved. Fixed in `qp.cpp` and `async_loop.cpp` (`kRestSpeed`, `LAT_REST_TOL`).

Agreement with the Python tuned HAE-Async on the official mini set (435 scenarios, `run_official.sh`, tuned profile, LQR
tracker, 9 workers; both runs have 0 failed simulations):

| | CLS Python | CLS C++ | identical score | max score difference | road failures | at-fault cases |
|---|---|---|---|---|---|---|
| non-reactive | 88.099 | 88.100 | 423 of 435 | 0.0022 | 14 / 14 | 12 / 12 |
| reactive | 88.966 | 88.959 | 425 of 435 | 0.0146 | 12 / 12 | 12 / 12 |
| interPlan, 335 scenarios | 52.376 | 52.407 | 319 of 335 | 0.052 | 54 / 54 | 2 / 2 |

The remaining differences are OSQP numeric drift (1e-8 to 1e-5 m late in a run) feeding the tracker. Planner time per
call on 24 scenarios: 12.0 ms (Python) vs 9.6 ms (C++); the C++ loop itself is about 1.3 ms, the rest is the Python
adapter and the unported ladder, so the end-to-end gain in the benchmark is small (the planner is about 40 % of the
profiled time on the mini scenarios and about 3 % on interPlan).
