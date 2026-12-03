"""
Hybrid Asynchronous Escape (async HAE) for the coupled spatiotemporal planner.

The synchronous Adaptive HAE (coupled_planner.py) runs recovery---the exact
CVXPY/SCS backstop and the L2/L3 levels---inside the control loop, so a hard cycle
blocks for 0.1-1 s and the primary-loop latency has a heavy tail. This planner
decouples the two, following the asynchronous-escape architecture:

  * PRIMARY loop (every cycle): one fast OSQP solve in the current mode, with
    backstop=False so it NEVER calls the slow exact solver. Its per-cycle latency
    is therefore bounded at the fast-solve time regardless of recovery.
  * ESCAPE "thread" (off the control loop): when the primary cannot certify a
    solution, the expensive level-determination (which HAE level resolves the
    situation, including the exact solve) runs off-loop; its wall-clock cost is
    charged to the background, and the chosen mode becomes available
    ceil(t_escape / dt_cycle) cycles later. Until then the primary tracks a fast
    plan or a rechecked previous plan, and brakes if neither is available.
    A failed solve alone does not establish that L4 started. Recovery enters the primary QP only
    through mode parameters / the linear cost term, so the Hessian and feasible
    set are unchanged (Remark 1).

This is a single-process *model* of the asynchronous timing (deterministic and
reproducible): the escape computation is executed, but its latency is attributed
to the background and its result deferred, exactly as a real escape thread would
behave. The reported primary latency is the fast solve alone.

Modes: 0 nominal, 1 nominal+linear-cost (L1), 2 adjacent-lane corridor (L2),
3 emergency intent (L3), 4 minimum-risk brake (L4).
"""
from __future__ import annotations

import time
import numpy as np


from coupled_planner import (make_qp, CoupledSingleStageHAE, _split, A_EMERGENCY, coupled_brake, set_centripetal,
                             merge_topology, road_clear, solve_footprint_consistent, first_step_steering_ok)
from scenarios import (shifted_plan_if_safe, homotopy_builders, build_homotopy, nearest_lane, corridor_lane, reach_max,
                       EGO_LANE, ADJ_LANE)

class CoupledAsyncHAE:
    name = "Coupled QP + async HAE"
    use_hae = True
    # Escape delay model (ms): fixed by default so that results do not depend on
    # machine load (nuPlan, synthetic tables, adversarial); None: the measured wall-clock time of the oracle.
    ESCAPE_MS = 100.0
    CLEAR_CYCLES = 5        # consecutive nominal-feasible cycles before leaving L1 / L2
    CLEAR_CYCLES_L3 = 1     # ... before leaving L3 (no hysteresis; see _plan)
    L4_RELAUNCH = 5         # standing still in L4: cycles between oracle relaunches
    PRIMARY_ITERS = 500     # OSQP iteration cap of the primary solve (a few ms; not a wall-clock limit)
    # Opt-in OSQP iteration budget per planning cycle (None: off, the default). The
    # cap above bounds one solve; a cycle can make many (candidates x footprint
    # re-solves x steering retries, in up to two modes), so only a budget bounds the
    # cycle: each solve gets min(PRIMARY_ITERS, what is left), and once it is spent
    # the remaining solves report infeasible and the loop holds or brakes. In a
    # cycle that adopts an escape level half of it is reserved for that re-solve,
    # and if the budget still cuts that re-solve short the level stays adopted (hold
    # the checked previous plan or brake this cycle) instead of entering L4. Any
    # other failure, also a budget one, is handled as without a budget.
    CYCLE_ITERS = None
    NOMINAL_AMIN = -5.0     # braking bound of the L0 / L1 fast solves (the nuPlan comfort variant lowers it)
    COOLDOWN = 5            # cycles (1 s) without progress-triggered relaunch after a level-0 result

    def __init__(self, model, v_des=16.7, *, sharp_aeb=False):
        self.m = model
        self.v_des = v_des
        self.qp = make_qp(model, prepare_backstop=False)   # primary fast solver (never backstops)
        # Cap the primary solve so an infeasible/false-infeasible cycle returns
        # quickly instead of grinding to max_iter: the loop must stay bounded.
        # The cap is an iteration count (PRIMARY_ITERS ~ 6 ms on the evaluation
        # machine), not a wall-clock limit: before 2026-11-23 time_limit=6 ms made
        # the outcome depend on machine load (the same episode passed or failed).
        # Both backends take backstop=False (the primary never blocks on the exact
        # solver) and an iteration cap.
        import coupled_planner as _cp
        if isinstance(self.qp, _cp.DirectCoupledOSQP):
            self.qp.set_max_iter(self.PRIMARY_ITERS)
        else:
            self.qp.osqp_max_iter = self.PRIMARY_ITERS
        # the cvxpy backend compiles on its first solve (only
        # CoupledSingleStage had the flag, so that cycle stayed in the async latency)
        self.FIRST_SOLVE_COMPILES = isinstance(self.qp, _cp.CoupledQP)
        # off-loop oracle: the synchronous stack, used only to DETERMINE which
        # level resolves a hard cycle and to recover its trajectory + timing.
        self._oracle = CoupledSingleStageHAE(model, v_des, sharp_aeb=sharp_aeb)
        self.reset()

    def reset(self):
        """Episode start: no mode, no pending recovery, no previous plan. rollout()
        calls it, so a harness warm-up call cannot leak its escape into the episode
        (2026-11-26: a warm-up launched a 5 s first-call escape whose stale L4 level
        held scenario D for 25 cycles; the reported scripts build a fresh planner
        per episode and were not affected)."""
        self.mode = 0
        self.escape_left = 0
        self.pending_mode = None
        self._braking = False
        self.l4_wait = 0
        self.clear_cycles = 0
        self.cooldown = 0          # cycles in which a progress check may not relaunch
        self.last_lon = None
        self.last_lat = None

    def _x6(self, X0_lon, X0_lat):
        return np.concatenate([np.asarray(X0_lon, float)[:3],
                               np.asarray(X0_lat, float)[:3]])

    def _fast_solve(self, scn, X0_lon, t0, x6, mode, v_des):
        """One fast OSQP solve in the given mode (backstop disabled).
        Returns (X or None, is_brake): mode 4 requests the deterministic brake."""
        if mode == 4:                                  # deterministic brake
            return None, True
        ego_s = X0_lon[0]
        if mode == 2:                                  # adjacent-lane topology
            return self._fast_topology(scn, ego_s, t0, x6, v_des), False
        amin = A_EMERGENCY if mode == 3 else self.NOMINAL_AMIN
        o = self._oracle                               # one source for the HAE parameters
        # L1 only raises a stale intent (same rule as the synchronous planner)
        ref_v = 0.0 if mode == 3 else (max(o.L1_VREF, v_des) if mode == 1 else v_des)
        c_hae = (-o.L1_LAMBDA * np.ones(self.m.N)) if mode == 1 else None
        rear = (x6[3], reach_max(x6[:3], self.m))
        if mode == 3:                                  # emergency: the lane the ego is in
            cur = nearest_lane(x6[3])
            build = lambda path: build_homotopy(scn, ego_s, t0, cur, self.m,
                                                current_lane=corridor_lane(x6[3], cur),
                                                rear=rear, ego_l_path=path)
            _, X, solved = solve_footprint_consistent(self.qp, build, x6, cur, ref_v, amin,
                                                      None, backstop=False, check_forward_aeb=o.sharp_aeb)
            self._sharp_solution = X if solved == 'aeb_qp' else None
            return X, False
        best = None
        for L, build in homotopy_builders(scn, ego_s, t0, self.m, ego_l=x6[3], rear=rear):
            _, X, st = solve_footprint_consistent(self.qp, build, x6, L, ref_v, amin,
                                                  c_hae, backstop=False)
            if X is not None:
                obj = self.qp.obj_val
                if best is None or obj < best[1]:
                    best = (X, obj)
        return (best[0] if best else None), False

    def _fast_topology(self, scn, ego_s, t0, x6, v_des):
        """L2 lane change, fast path: mirror the synchronous _topology---build a
        merge homotopy sized to the remaining lateral distance and pick the target
        that maximizes planned speed---so the lane change sustains speed instead of
        decelerating through the maneuver."""
        best = None
        for target in (ADJ_LANE, EGO_LANE):
            # backstop=False: the primary never blocks on the exact solver (both backends)
            _, X = merge_topology(self.qp, scn, ego_s, t0, x6, target, self.m, v_des,
                                  backstop=False)
            if X is not None:
                score = X[1, min(14, self.m.N)]        # planned speed (maximize)
                if best is None or score > best[0]:
                    best = (score, X)
        return best[1] if best else None

    def _brake(self, X0_lon, X0_lat):
        # provenance stored with the plan, not inferred from a status string: any
        # path that executes the coupled brake marks this cycle
        self._brake_cycle = getattr(self, "_cycle", 0)
        return coupled_brake(self.m, X0_lon, X0_lat)

    def _prev_still_safe(self, scn, t0, X0_lon, X0_lat):
        """The previous plan shifted one cycle, if it continues from the current
        state, is collision-free, and keeps the PLANNING longitudinal margin
        (common.LON_MARGIN, read at call time because the nuPlan harness rescales
        it) to every predicted obstacle ahead that the planner's lane-membership
        test puts in the ego's lane, over the hard window. A bare footprint test
        (SSCPlanner._prev_still_safe before the same fix) kept a plan whose margin had already collapsed: 2026-11-23, nuPlan log
        2021.06.08.16.31.33 t0=401 -- an adjacent car merging alongside made the
        nominal QP infeasible, the footprint-only hold continued the stale plan
        for 0.6 s and the late brake could no longer avoid the contact."""
        # certified rows: the shifted hard window (QP steps >= k_hard are slacked)
        n_cert = getattr(self.qp, "k_hard", self.m.N) - 1
        kept = shifted_plan_if_safe(scn, t0, X0_lon, X0_lat, self.last_lon, self.last_lat,
                                    self.m.dt, n_cert)
        if kept is not None and not getattr(self, '_braking', False) and not first_step_steering_ok(
                X0_lon, X0_lat, kept[0][0], kept[1][0], self.m.dt):
            return None
        return kept

    def _stalled(self, scn, X0_lon, X0_lat, t0, X):
        """Velocity-stagnation trigger (sigma_2): the planned trajectory stalls on
        a clear road. Mirrors the synchronous L1 watchdog."""
        ego_s, ego_l = X0_lon[0], X0_lat[0]
        o = self._oracle
        predicted_stall = X[1, min(9, self.m.N)] < o.STALL_V
        return predicted_stall and road_clear(scn, t0, ego_s, ego_l, o.CLEAR_LAT, o.CLEAR_RANGE)

    def _slow_progress(self, scn, X, v_des):
        """L2 trigger (topology): the plan is feasible but the planned speed is
        far below desired while an adjacent lane is available."""
        return (getattr(scn, "allow_lane_change", False)
                and X[1, min(14, self.m.N)] < self._oracle.L2_RATIO * max(1.0, v_des))

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        set_centripetal(self, scn, X0_lon)
        if self.CYCLE_ITERS is not None and not hasattr(self.qp, "iter_budget"):
            raise ValueError("CYCLE_ITERS needs the direct OSQP backend (QP_BACKEND = 'direct')")
        if hasattr(self.qp, "iter_budget"):
            budget = self.CYCLE_ITERS
            # half the budget is reserved only in a cycle that will adopt an escape
            # level (its re-solve follows the primary solve); otherwise the primary
            # gets all of it (halving it every cycle starved L2 merges at 500)
            # (a pending L2 that _plan drops because lane changes are no longer allowed
            # is not adopted)
            adopting = (self.pending_mode is not None and self.escape_left <= 1
                        and not (self.pending_mode == 2 and not getattr(scn, "allow_lane_change", False)))
            self._reserve = budget - budget // 2 if budget is not None and adopting else 0
            self.qp.iter_budget = None if budget is None else (budget // 2 if adopting else budget)
            self.qp.budget_hit = False
        self._issued_sharp_qp = False
        self._cycle = getattr(self, "_cycle", 0) + 1
        lon, lat, info = self._plan(scn, X0_lon, X0_lat, t0)
        # a 'hold_prev' that replays a BRAKE plan (from hold_brake / escape_brake /
        # an L4 stop) is a brake-hold too: it was counted as a plan continuation
        # (hold_brake = False), so hold_brake_cycle_frac under-reported braking.
        # Whether the executed plan is a brake is tracked
        # where the brake is computed (_brake), not from status names.
        braked_now = getattr(self, "_brake_cycle", None) == self._cycle
        if info.get("status") == "hold_prev" and getattr(self, "_braking", False):
            info.update(status="hold_prev_brake", hold_brake=True)
            braked_now = True
        self._braking = braked_now
        if braked_now:
            info['brake_intent'] = 'l4_stop'
        elif self._issued_sharp_qp:
            info['brake_intent'] = 'aeb_qp'
        info['sharp_braking'] = self._issued_sharp_qp
        info['latency_ms'] = (time.perf_counter() - t_start) * 1e3 - info.pop('background_ms', 0.0)
        return lon, lat, info

    def _top_up(self):
        """Before the cycle's second solve: release the reserved half of the iteration
        budget, and clear budget_hit so that a failure is attributed to this solve."""
        if self.CYCLE_ITERS is None:
            return
        if self._reserve:
            self.qp.iter_budget += self._reserve
            self._reserve = 0
        self.qp.budget_hit = False

    def _budget_failed(self):
        return self.CYCLE_ITERS is not None and getattr(self.qp, "budget_hit", False)

    def _budget_hold(self, scn, t0, X0_lon, X0_lat, info):
        """A solve failed because the cycle's iteration budget ran out: hold the checked
        previous plan, else brake, without launching an escape or entering L4."""
        kept = self._prev_still_safe(scn, t0, X0_lon, X0_lat)
        if kept is not None:
            lon, lat = kept
            status = "hold_prev"
        else:
            lon, lat = self._brake(X0_lon, X0_lat)
            status = "hold_brake"
        self.last_lon, self.last_lat = lon, lat
        info.update(status=status, escaped=self.mode > 0, escape_level=self.mode,
                    hold_brake=status == "hold_brake")
        return lon, lat, info

    def _issue_solution(self, states):
        self._issued_sharp_qp = states is self._sharp_solution
        return _split(states)

    def _plan(self, scn, X0_lon, X0_lat, t0):
        self._sharp_solution = None
        x6 = self._x6(X0_lon, X0_lat)
        v_des = getattr(scn, "desired_speed", self.v_des)
        if not getattr(scn, "allow_lane_change", False):
            if self.mode == 2:
                self.mode, self.clear_cycles = 0, 0
            if self.pending_mode == 2:
                self.pending_mode, self.escape_left = None, 0

        # ---- PRIMARY: one fast solve in the current mode (never blocks) ----
        X, brake_flag = self._fast_solve(scn, X0_lon, t0, x6, self.mode, v_des)

        info = {"escape_ms": 0.0, "mode": self.mode,
                "escaped": self.mode > 0, "escape_level": self.mode, "aeb": False}

        # current mode certifies a solution -> apply unless it is a nominal stall
        if brake_flag:
            # L4 is a fallback, not an absorbing mode: leave it as soon as a
            # nominal fast solve is feasible again (as the synchronous planner,
            # which re-evaluates every cycle). Before 2026-11-23 mode 4 was never
            # left, so one time-limited solve failure mid-lane-change stopped the
            # ego between the lanes for the rest of the episode.
            self._top_up()
            Xn, _ = self._fast_solve(scn, X0_lon, t0, x6, 0, v_des)
            if Xn is not None:
                self.mode = 0; self.clear_cycles = 0
                self.pending_mode = None
                self.escape_left = 0
                lon, lat = self._issue_solution(Xn)
                self.last_lon, self.last_lat = lon, lat
                info.update(status="optimal", mode=0, escaped=False, escape_level=0)
                return lon, lat, info
            # nominal still infeasible: continue as a failed cycle below, which
            # re-launches the off-loop escape when none is pending (an L2 / L3
            # plan may have become feasible, as the synchronous ladder finds by
            # re-evaluating every cycle) and brakes meanwhile (hold: the previous
            # brake plan while safe, else the brake from the current state).
            # Before 2026-11-26 every later cycle only re-tried nominal and
            # braked, so the escape was never re-launched from L4.
            X, brake_flag = None, False
        # progress-triggered escapes are suppressed for COOLDOWN cycles after the
        # escape thread found no better level (otherwise a persistent slow leader
        # relaunches it every other cycle); infeasibility always launches it
        self.cooldown = max(0, self.cooldown - 1)
        needs_escape = (X is not None) and self.mode == 0 and self.cooldown == 0 and (
            self._stalled(scn, X0_lon, X0_lat, t0, X)
            or self._slow_progress(scn, X, v_des))
        if X is not None and not needs_escape:
            lon, lat = self._issue_solution(X)
            self.last_lon, self.last_lat = lon, lat
            # progressing in an escape mode: de-escalate only once a *nominal*
            # solve would also succeed for N_clear consecutive cycles (hysteresis).
            if self.mode > 0:
                self._top_up()
                Xn, bn = self._fast_solve(scn, X0_lon, t0, x6, 0, v_des)
                # "not slow" is the L2 condition only (L2 was adopted because the
                # nominal plan was slow); L1 / L3 leave once nominal is feasible and
                # not stalled -- a slow nominal then re-triggers the L2 escape.
                # Before 2026-11-26 L3 (target speed 0) was never left behind a slow
                # leader with the adjacent lane blocked: the ego braked to a stop
                # behind a moving car while synchronous HAE followed it.
                nominal_ok = (Xn is not None and not bn
                              and not self._stalled(scn, X0_lon, X0_lat, t0, Xn)
                              and (self.mode != 2 or not self._slow_progress(scn, Xn, v_des)))
                if nominal_ok:
                    self.clear_cycles += 1
                    # L3 (emergency, target speed 0) is left as soon as nominal is
                    # feasible and not stalled, as synchronous HAE does; the
                    # anti-chatter hysteresis is for L1 / L2 (intent / topology).
                    # With 5 cycles for L3 too, async kept braking ~1 s after
                    # nominal was feasible and stopped behind a moving leader
                    # (scenario A seeds 2, 3 with the fixed 100 ms escape; user's
                    # choice 2026-11-27).
                    if self.clear_cycles >= (self.CLEAR_CYCLES_L3 if self.mode == 3 else self.CLEAR_CYCLES):
                        self.mode = 0; self.clear_cycles = 0
                        # execute the feasible NOMINAL plan in the exit cycle (as
                        # the L4 exit above and synchronous HAE do); it executed
                        # this cycle's escape-mode plan, one more L3 step at up to
                        # -8
                        lon, lat = self._issue_solution(Xn)
                        self.last_lon, self.last_lat = lon, lat
                        info.update(mode=0, escaped=False, escape_level=0)
                else:
                    self.clear_cycles = 0
            self.escape_left = 0; self.pending_mode = None
            info["status"] = "optimal"
            return lon, lat, info
        # a primary failure, also one the iteration budget caused, launches the escape
        # as usual: the ladder runs off the loop with its own solver, so it costs the
        # primary nothing, and holding instead could mask real infeasibility
        self.clear_cycles = 0

        # ---- PRIMARY could not certify: run/await the asynchronous escape ----
        escape_ms = 0.0
        launched = False
        # Standing still in L4 the oracle was relaunched every other cycle although
        # nothing changes (adversarial G2: hold_brake / escape_brake alternated at
        # v = 0 to the end, each relaunch an oracle solve and possibly its exact
        # backstop, inflating the backstop share). At
        # standstill in L4 it is relaunched every L4_RELAUNCH cycles only.
        standing_l4 = self.mode == 4 and float(X0_lon[1]) <= 0.0
        self.l4_wait = (self.l4_wait - 1) if standing_l4 and getattr(self, "l4_wait", 0) > 0 else 0
        if self.escape_left <= 0 and self.pending_mode is None and standing_l4 and self.l4_wait > 0:
            # between oracle relaunches still try the fast L2 / L3 solves, so an
            # opening adjacent lane or a changed prediction is taken at once (as the
            # synchronous ladder does) rather than up to 4 cycles later; only if neither is feasible, keep braking
            for mode in ((2, 3) if getattr(scn, "allow_lane_change", False) else (3,)):
                self._top_up()
                Xm, bm = self._fast_solve(scn, X0_lon, t0, x6, mode, v_des)
                if Xm is not None and not bm:
                    self.mode, self.l4_wait = mode, 0
                    lon, lat = self._issue_solution(Xm)
                    self.last_lon, self.last_lat = lon, lat
                    info.update(status="escape_applied", mode=mode, escape_level=mode, escaped=True)
                    return lon, lat, info
            lon, lat = self._brake(X0_lon, X0_lat)
            self.last_lon, self.last_lat = lon, lat
            info.update(status="hold_brake", escaped=True, escape_level=4, hold_brake=True)
            return lon, lat, info
        if self.escape_left <= 0 and self.pending_mode is None and standing_l4:
            self.l4_wait = self.L4_RELAUNCH
        if self.escape_left <= 0 and self.pending_mode is None:
            # off-loop: the synchronous stack determines the level that resolves
            # this cycle and returns its recovered trajectory; its wall-clock cost
            # is measured and charged to the background, not the control loop.
            # The oracle is reset first so its decision depends on the current
            # state only (its stagnation counter / L1 flag would otherwise carry
            # over from whichever earlier cycles happened to call it).
            o = self._oracle
            o.stagnation, o.last_s, o.l1_active = 0, None, False
            te = time.perf_counter()
            _, _, oinfo = o.plan(scn, X0_lon, X0_lat, t0)
            escape_ms = (time.perf_counter() - te) * 1e3
            info['background_ms'] = escape_ms
            # the MEASURED off-loop solve time, kept for reporting (background_ms
            # is removed from the primary latency in plan(); escape_ms below may be
            # the fixed ESCAPE_MS model)
            info['oracle_ms'] = escape_ms
            if self.ESCAPE_MS is not None:             # deterministic latency model
                escape_ms = float(self.ESCAPE_MS)
            self.pending_mode = int(oinfo.get("escape_level", 4))   # only the level is reused
            # the result is available ceil(t / dt) cycles AFTER launch -- at the
            # earliest the next cycle (before 2026-11-22 a result faster than one
            # cycle was applied in the launch cycle itself, i.e. with zero latency)
            self.escape_left = max(1, int(np.ceil(escape_ms / (1e3 * self.m.dt))))
            info['hold_cycles'] = self.escape_left        # the hold the planner applies
            launched = True
        if self.escape_left > 0 and not launched:
            self.escape_left -= 1
        if self.escape_left <= 0 and self.pending_mode is not None:
            # escape result is ready: adopt its LEVEL only and re-solve that mode on
            # the fast path from the CURRENT state. The escape's own trajectory was
            # solved from the state at launch, possibly several cycles ago; applying
            # it would restart the vehicle from that old state (review 2026-11-19:
            # the simulator takes lon[0] as the next state, so a 1 s escape moved the
            # ego back by 7-15 m). The re-solve is primary-loop work, so its time is
            # added to the primary latency.
            self.mode = self.pending_mode
            self.pending_mode = None
            if self.mode == 0:
                # +1: the counter is decremented at the top of the next cycle,
                # before the relaunch test, so COOLDOWN cycles are suppressed (it
                # was COOLDOWN - 1 = 4)
                self.cooldown = self.COOLDOWN + 1
            self._top_up()
            X, brake_flag = self._fast_solve(scn, X0_lon, t0, x6, self.mode, v_des)
            info.update(mode=self.mode, escape_level=self.mode, escaped=self.mode > 0, escape_ms=escape_ms)
            if brake_flag:
                lon, lat = self._brake(X0_lon, X0_lat)
                self.last_lon, self.last_lat = lon, lat
                info["status"] = "escape_brake"
                return lon, lat, info
            if X is not None:
                lon, lat = self._issue_solution(X)
                self.last_lon, self.last_lat = lon, lat
                info["status"] = "escape_applied"
                return lon, lat, info
            # the adopted mode has no fast solution from the current state (e.g. the
            # oracle found level 0 feasible with the exact solve but the capped fast
            # path fails again): the same hold as while computing -- continue the
            # previous plan while it is still safe, keeping the adopted mode, so the
            # next failure relaunches the escape. Only without a safe plan the
            # minimum-risk brake (L4), and stay in L4. Before 2026-11-26 every such
            # cycle braked and was counted as L4.
            kept = self._prev_still_safe(scn, t0, X0_lon, X0_lat)
            if kept is not None:
                lon, lat = kept
                self.last_lon, self.last_lat = lon, lat
                info.update(status="hold_prev", escaped=self.mode > 0, escape_level=self.mode)
                return lon, lat, info
            if self._budget_failed():           # the adopted level stays; brake this cycle only
                return self._budget_hold(scn, t0, X0_lon, X0_lat, info)
            self.mode = 4
            lon, lat = self._brake(X0_lon, X0_lat)
            self.last_lon, self.last_lat = lon, lat
            info.update(status="escape_brake", mode=4, escape_level=4, escaped=True)
            return lon, lat, info

        # escape still computing -> safe hold. If the nominal plan is feasible
        # (slow-progress/stagnation case) keep tracking it so the vehicle does not
        # needlessly decelerate; only a genuine infeasibility brakes.
        # The level reported is the mode actually executed: tracking the nominal
        # plan while the escape computes is NOT an escape (it was reported as L1
        # before 2026-11-22); the brake-hold is flagged separately.
        # With no fast solution, the previous plan is continued while it still
        # starts at the current state and stays collision-free under the current
        # predictions (as the SSC baseline does); only then the brake-hold.
        # Before 2026-11-23 one failed primary solve mid-lane-change braked the
        # ego to a stop between the lanes while a 2 s escape was computing.
        kept = None if X is not None else self._prev_still_safe(scn, t0, X0_lon, X0_lat)
        if X is not None:
            lon, lat = self._issue_solution(X)
            status = "hold_track"
        elif kept is not None:
            lon, lat = kept
            status = "hold_prev"
        else:
            lon, lat = self._brake(X0_lon, X0_lat)
            status = "hold_brake"
        self.last_lon, self.last_lat = lon, lat
        info.update(status=status, escaped=self.mode > 0, escape_level=self.mode,
                    hold_brake=status == "hold_brake", escape_ms=escape_ms)
        return lon, lat, info
