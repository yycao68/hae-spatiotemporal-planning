# Experiments

What is evaluated, how, and which question each experiment answers. The method is in [method.md](method.md), the
numbers in [RESULTS.md](../RESULTS.md), and the commands in the [README](../README.md#reproducing-the-results) and
[nuplan.md](nuplan.md).

## Questions

1. Does graded recovery succeed where a nominal optimizer, a soft-constrained QP, a single stop fallback or a
   decoupled path-speed pipeline fail, and at what comfort cost?
2. Against an integrated spatiotemporal corridor planner (SSC), what does the recovery ladder add?
3. Does the runtime ladder pick the lowest level that would have sufficed?
4. Are the results specific to the designed geometries, the sample size, the perturbation band or the nine
   trigger thresholds?
5. Does the asynchronous schedule keep the primary loop bounded, and is the L4 certificate borne out?
6. What happens in ordinary recorded traffic, under this project's replay and under the official nuPlan
   simulation, against established baselines?

## Planners compared

| Planner | Description |
|---|---|
| Decoupled DP + piecewise jerk | A coarse SL dynamic program picks a lane on swept occupancy; lateral and longitudinal piecewise-jerk QPs follow. On nominal infeasibility it coasts one detection cycle, then brakes at -8 m/s^2 (8 m/s^3). A controlled path-speed decomposition, not Apollo itself. |
| Coupled, soft-constrained | The coupled QP with the longitudinal corridor penalized from the first predicted state; no recovery ladder. |
| Coupled, single fallback | The coupled QP plus one deterministic stop when no topology is feasible. |
| Coupled, no HAE | The coupled QP; when no candidate is feasible it holds acceleration while settling the lateral motion, or brakes both axes. |
| HAE-sync | The coupled QP with the full L1-L4 ladder run inside the control loop (`CoupledSingleStageHAE`). |
| HAE-async | The same ladder run off the loop; only its level is adopted, behind a checked hold (`CoupledAsyncHAE`). |
| SSC (reimplemented) | Core of the spatio-temporal semantic corridor planner (Ding et al., RA-L 2019): one axis-aligned (s, l) box per 0.4 s segment, degree-5 Bezier QPs per axis kept inside the boxes, behaviour chosen by cost, fallback to the previous plan and then a stop. The upstream behaviour planner (EUDM) and seed-and-inflate boxes are omitted. |
| devkit SimplePlanner / IDMPlanner (nuPlan only) | nuPlan's reference planners, adapted to the replay. |
| PDM-Closed (official nuPlan only) | The strongest rule-based nuPlan planner (Dauner et al., CoRL 2023), authors' code and configuration. |

All planners receive the same predictions, collision geometry, checker, 0.2 s replanning, 8 s horizon, comfort
limits and seeds.

## Designed stress scenarios

Each scenario isolates one failure cause; they are verification tests of the architecture, not a compliance test.

| Scenario | Setup | What it tests |
|---|---|---|
| A. Parallel blocking | Ego at 16.7 m/s behind an 8.3 m/s leader; a faster vehicle approaches in the adjacent lane | Time-aware corridors avoid both a phantom wall and a misleading lane change |
| B. Moderate cut-in | A vehicle at 8 m/s about 19 m ahead cuts in after 0.4 s | Recovery when comfort braking alone does not suffice |
| C. Stale intent | Clear road, but the upstream reference requests zero speed | L1: a feasible plan that makes no progress, with nothing infeasible to signal it |
| D. Slow-leader topology | A slow leader with the adjacent lane open | L2: the nominal lane-change candidate is costlier than following |
| E. Minimum-risk stop | A tighter cut-in that defeats the nominal and emergency QPs | L4 when the optimization levels fail |

Each table cell is 50 Monte-Carlo episodes with fixed seeds; every obstacle position, speed and event time is
scaled by an independent factor drawn from [0.8, 1.2]. For B and E a maximum-braking reference from t = 0 is also
run: a draw in which it collides cannot be saved by braking (accelerating past may still avoid it).

**Success** requires no collision and, where the scenario has one, its progress objective: in A and D no deadlock
(stopped below 0.5 m/s for 1 s with more than 8 m of clear road) and an average speed above 3 m/s (A) or 8 m/s (D); in
C an average speed above 1 m/s; in B and E a stable stop is acceptable. Collisions are checked at 20 cubic-Hermite
substeps per interval. **Comfort** is the per-episode peak longitudinal jerk of the executed acceleration (median
over episodes), without a rate limit and excluding the step at which the vehicle comes to rest. Intervals are
Wilson 95 % intervals.

### Further synthetic studies

The designed scenarios, the ablation, the L3 sweep, the robustness map, the threshold sensitivity and the
vehicle-model replay use HAE-sync; the adversarial events use HAE-async; the 100-episode study, the nuPlan replay
and the official simulation report both.

| Study | Design | Question |
|---|---|---|
| Escape-level ablation | Lowest enabled level (nominal, through L1, ..., through L4) on the dedicated scenarios | Is each level required exactly when its failure cause appears? |
| L3 severity sweep | Cut-in gap 12-22 m at 16.7 m/s, 12 trials each | Where L3 is the minimum sufficient level |
| Mixed-event benchmark | 50 episodes, ten from each of five families (nominal, stale intent, slow leader, intermediate cut-in, severe cut-in), no family label given to the planner | Overall success, and runtime level against the post-hoc lowest successful level (oracle) |
| Larger sample and wider perturbation | 100 episodes per scenario at +-20 % and +-30 %; 100-episode mixed set | Robustness to sample size and perturbation band |
| Extended comfort | RMS longitudinal jerk, peak and RMS lateral jerk, peak lateral acceleration, road-wheel steering rate (kinematic bicycle, 2.8 m wheelbase) in A and D | Lateral comfort of the lane changes |
| Cut-in robustness map | Full grid: gap 8-30 m, relative speed 0-12 m/s, cut-in time 0-1.2 s, ego speed 10-22.2 m/s (1,632 cells, 8 s each); SSC also with 0.2 s and 1.0 s boxes | Whether conclusions hold beyond the designed geometries; full stops where the other planner keeps moving |
| Threshold sensitivity | Each of the nine trigger constants at 0.5, 0.7, 1.3 and 1.5 times its value (stall count 2, 4, 5) | Whether results depend on tuned thresholds |
| Vehicle-model replay | Deterministic A-E on a friction-limited kinematic bicycle (30 deg steering, 0.6 rad/s rate, mu = 0.85), the planner fed from the bicycle state | Whether point-mass plans are trackable |
| Asynchronous schedule | A-E and mixed set with HAE-async; primary-loop latency per scenario | Success and bounded primary loop |
| Adversarial events | Constant-velocity prediction (the planner does not foresee the event). F: a lead at 16.7 m/s brakes at 9 m/s^2 with the lane open; G1 / G2: a stationary blocker revealed at 0.4 s inside / outside the L4 safe set; 24 randomized reveals | Asynchronous hold under surprise; agreement with the L4 certificate |
| Solver structure | Hessian identity under the HAE cost term; warm start versus factorization reuse on 6,251 recorded nuPlan QP inputs | What the fixed structure buys computationally |

## nuPlan closed-loop replay (project protocol)

1,050 eight-second windows from 64 nuPlan mini logs (Las Vegas, Boston, Pittsburgh, Singapore), one every 20 s of log;
windows where the expert turns by more than 30 deg (226) or that run past the log end (48) are skipped. The planners
work in an S-L frame along the expert's path, see **past observations only** (a constant-velocity or
constant-acceleration fit; the logged future as an oracle reference), and the ego executes its plan exactly. Agents
replay the log or follow it with an IDM speed profile that yields to the ego. A lane change is allowed only where the
map has a same-direction lane alongside over the whole look-ahead (402 windows). Where the expert stops, a virtual
stop obstacle stands in for the traffic-light layer.

**Fault.** Collisions use oriented boxes every 20 ms against the true agent states. A contact is at fault if the ego
closes on an agent ahead, is more than 0.5 m off a lane centre, or is hit by a follower within 3 s of entering its
lane. The filtered rate counts windows with at least one at-fault contact that is not also flagged on the logged
expert and happens above 0.5 m/s; intervals resample logs. A **margin violation** is a bumper gap below 1 m to an
in-lane lead or a time-to-collision below 1.5 s.

**Settings.** Constant velocity with logged agents and bumper gap d0 = 1.66 m (main), d0 = 1.0 and 0.5 m, constant
acceleration, IDM-reactive agents, oracle prediction. Paired differences between planners use a log-clustered
bootstrap.

## Official nuPlan closed-loop simulation

The planners run inside the nuPlan devkit simulation (LQR tracker on a kinematic bicycle at 0.1 s, 15 s scenarios,
official metrics and closed-loop score CLS), with non-reactive and reactive agents, next to PDM-Closed and the devkit
IDMPlanner. Only 12 of Val14's 1,118 scenarios lie in the mini logs, so the scenario set takes Val14's 14 scenario
types, per-type cap and spacing from the mini logs: 435 scenarios, turns and intersections included. These are
official CLS scores on this set, not Val14 scores. Our planners plan along the route centerline with past-only
constant-velocity prediction; the interface rules (Frenet conversion, rear-axle headings, curvature speed limit,
lane-graph lane changes, red lights, replan stitching) are listed in [nuplan.md](nuplan.md). Paired differences use a
scenario bootstrap (5,000 resamples).

## interPlan

[interPlan](https://github.com/mh0797/interPlan) (Hallgarten et al., IROS 2024) adds agents and changes goals in
nuPlan scenarios so that lane changes, nudging around parked vehicles and overtaking are required; its official split
has 80 scenarios (`interplan10`); the full benchmark has 335 scenarios from 14 base scenarios. Our planners run
unchanged through the devkit wrapper, and PDM-Closed, IDM and SSC run under the same protocol; results are in
RESULTS.md section 7.

## C++ implementation and timing

HAE-async is reimplemented in C++ (`sim/latency/`): the time-aware corridor, the QP fast path on the OSQP C library
(the version the Python package bundles), the exact backstop on Clarabel (the Python package's version), the
primary loop and the escape ladder. Each layer is checked against the Python planner on recorded inputs of the
nuPlan replay (16 logs, 12,000 cycles): the corridor bit for bit, the QP and the loop by decision (accept / reject,
status, escape level, hold) and by plan difference, because OSQP's iterations amplify last-bit differences. The
complete C++ planner then runs in closed loop in the replay (all 64 logs) next to the Python planner.

| Study | Design | Question |
|---|---|---|
| Cycle profile | Exclusive time per function of every planning cycle (16 logs) | Where a Python cycle spends its time |
| Parity | Recorded corridor calls, QP attempts, fast solves, complete cycles and ladder calls replayed in C++ | Does the C++ planner decide as the Python one? |
| Closed loop | `cpp_async_hae` (C++ loop, Python ladder) and `cpp_full_async_hae` (all C++) against `async_hae`, main setting, 1,050 windows | Same collisions, faults and decisions over whole windows? |
| Timing | Single core, per cycle and per ladder call; QP solves and OSQP iterations per cycle | Median, tail and worst-case cycle time; the cost per iteration |
| Per-cycle iteration budget | Closed loop with 2,000, 1,000 and 500 OSQP iterations per cycle | What a hard cycle-time bound costs in safety and progress |
| Clarabel in place of OSQP | Every recorded QP attempt solved with Clarabel instead | Solver choice: median, tail, decisions |

## Not evaluated

An independent Val14 test of the tuned profile (the profile was developed with repeated looks at Val14, see
[nuplan.md](nuplan.md#val14)), learning-based planners, the original EPSILON/SSC code, other integrated planners (for example
Frenetix), embedded timing, and hardware. A C++ implementation of HAE-async (primary loop and escape ladder), checked
cycle by cycle and in closed loop against the Python planner, is timed on a laptop in
[sim/latency](../sim/latency/README.md) (scripts for an ARM board are there).
