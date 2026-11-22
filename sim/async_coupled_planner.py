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
    ceil(t_escape / dt_cycle) cycles later. Until then the primary applies a
    safe, deterministic brake-hold. The recovery enters the primary QP only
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

from coupled_planner import (make_qp, CoupledSingleStageHAE, _split, A_EMERGENCY)
from planners import brake_primitive, coast_trajectory
from scenarios import enumerate_homotopies, build_homotopy, EGO_LANE, ADJ_LANE

DT_CYCLE = 0.2          # replanning interval (s); the escape compute spans
                        # ceil(t_escape / DT_CYCLE) primary cycles


class CoupledAsyncHAE:
    name = "Coupled QP + async HAE"
    use_hae = True

    def __init__(self, model, v_des=16.7):
        self.m = model
        self.v_des = v_des
        self.qp = make_qp(model)                       # primary fast solver
        # Cap the primary solve so an infeasible/false-infeasible cycle returns
        # quickly instead of grinding to max_iter: the loop must stay bounded.
        try:
            self.qp.prob.update_settings(time_limit=0.006, max_iter=2000)
        except Exception:
            pass
        # off-loop oracle: the synchronous stack, used only to DETERMINE which
        # level resolves a hard cycle and to recover its trajectory + timing.
        self._oracle = CoupledSingleStageHAE(model, v_des)
        self.mode = 0
        self.escape_left = 0
        self.pending_mode = None
        self.clear_cycles = 0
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
        amin = A_EMERGENCY if mode == 3 else -5.0
        o = self._oracle                               # one source for the HAE parameters
        ref_v = 0.0 if mode == 3 else (o.L1_VREF if mode == 1 else v_des)
        c_hae = (-o.L1_LAMBDA * np.ones(self.m.N)) if mode == 1 else None
        best = None
        for homo in enumerate_homotopies(scn, ego_s, t0, self.m):
            X, st, _ = self.qp.solve(x6, homo.s_lb, homo.s_ub, homo.l_target,
                                     ref_v, amin, c_hae, backstop=False)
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
        l_now = x6[3]
        best = None
        for target in (ADJ_LANE, EGO_LANE):
            remaining = abs(target - l_now)
            merge_steps = max(1, int(np.ceil(4.0 * remaining / abs(ADJ_LANE))))
            cur = EGO_LANE if abs(l_now) < abs(l_now - ADJ_LANE) else ADJ_LANE
            homo = build_homotopy(scn, ego_s, t0, target, self.m,
                                  current_lane=cur, merge_step=merge_steps)
            X, st, _ = self.qp.solve(x6, homo.s_lb, homo.s_ub, target,
                                     max(5.0, v_des), backstop=False)
            if X is not None:
                score = X[1, min(14, self.m.N)]        # planned speed (maximize)
                if best is None or score > best[0]:
                    best = (score, X)
        return best[1] if best else None

    def _brake(self, X0_lon, X0_lat):
        # the L4 law Theorem 1 / reachability.py certify (and the synchronous L4 uses):
        # a_min = A_EMERGENCY = -8 m/s^2 at jerk 8. brake_primitive's defaults
        # (-7 m/s^2, jerk 5) were used here before the 2026-11-19 review.
        lon = brake_primitive(self.m, X0_lon, a_target=A_EMERGENCY, j_limit=8.0)
        lat = np.tile([X0_lat[0], 0.0, 0.0], (self.m.N, 1))
        return lon, lat

    def _stalled(self, scn, X0_lon, X0_lat, t0, X):
        """Velocity-stagnation trigger (sigma_2): the planned trajectory stalls on
        a clear road. Mirrors the synchronous L1 watchdog."""
        ego_s, ego_l = X0_lon[0], X0_lat[0]
        o = self._oracle
        predicted_stall = X[1, min(9, self.m.N)] < o.STALL_V
        clear_ahead = all(ob.state(t0)[0] < ego_s or
                          abs(ob.state(t0)[1] - ego_l) >= o.CLEAR_LAT or
                          ob.state(t0)[0] - ego_s > o.CLEAR_RANGE
                          for ob in scn.obstacles)
        return predicted_stall and clear_ahead

    def _slow_progress(self, scn, X, v_des):
        """L2 trigger (topology): the plan is feasible but the planned speed is
        far below desired while an adjacent lane is available."""
        return (getattr(scn, "allow_lane_change", False)
                and getattr(scn, "min_avg_speed", 3.0) > 3.0
                and X[1, min(14, self.m.N)] < self._oracle.L2_RATIO * max(1.0, v_des))

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        x6 = self._x6(X0_lon, X0_lat)
        v_des = getattr(scn, "desired_speed", self.v_des)

        # ---- PRIMARY: one fast solve in the current mode (never blocks) ----
        X, brake_flag = self._fast_solve(scn, X0_lon, t0, x6, self.mode, v_des)
        primary_ms = (time.perf_counter() - t_start) * 1e3

        info = {"latency_ms": primary_ms, "escape_ms": 0.0, "mode": self.mode,
                "escaped": self.mode > 0, "escape_level": self.mode, "aeb": False}

        # current mode certifies a solution -> apply unless it is a nominal stall
        if brake_flag:
            lon, lat = self._brake(X0_lon, X0_lat)
            self.last_lon, self.last_lat = lon, lat
            info["status"] = "L4"
            return lon, lat, info
        needs_escape = (X is not None) and self.mode == 0 and (
            self._stalled(scn, X0_lon, X0_lat, t0, X)
            or self._slow_progress(scn, X, v_des))
        if X is not None and not needs_escape:
            lon, lat = _split(X)
            self.last_lon, self.last_lat = lon, lat
            # progressing in an escape mode: de-escalate only once a *nominal*
            # solve would also succeed for N_clear consecutive cycles (hysteresis).
            if self.mode > 0:
                Xn, bn = self._fast_solve(scn, X0_lon, t0, x6, 0, v_des)
                nominal_ok = (Xn is not None and not bn
                              and not self._stalled(scn, X0_lon, X0_lat, t0, Xn)
                              and not self._slow_progress(scn, Xn, v_des))
                if nominal_ok:
                    self.clear_cycles += 1
                    if self.clear_cycles >= 5:
                        self.mode = 0; self.clear_cycles = 0
                else:
                    self.clear_cycles = 0
            else:
                self.escape_left = 0; self.pending_mode = None
            info["status"] = "optimal"
            return lon, lat, info
        self.clear_cycles = 0

        # ---- PRIMARY could not certify: run/await the asynchronous escape ----
        escape_ms = 0.0
        if self.escape_left <= 0 and self.pending_mode is None:
            # off-loop: the synchronous stack determines the level that resolves
            # this cycle and returns its recovered trajectory; its wall-clock cost
            # is measured and charged to the background, not the control loop.
            te = time.perf_counter()
            lon_e, lat_e, oinfo = self._oracle.plan(scn, X0_lon, X0_lat, t0)
            escape_ms = (time.perf_counter() - te) * 1e3
            self.pending_mode = int(oinfo.get("escape_level", 4))   # only the level is reused
            self.escape_left = max(1, int(np.ceil(escape_ms / 1e3 / DT_CYCLE)))
        if self.escape_left > 0:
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
            t_re = time.perf_counter()
            X, brake_flag = self._fast_solve(scn, X0_lon, t0, x6, self.mode, v_des)
            info["latency_ms"] += (time.perf_counter() - t_re) * 1e3
            info.update(mode=self.mode, escape_level=self.mode, escaped=True, escape_ms=escape_ms)
            if brake_flag:
                lon, lat = self._brake(X0_lon, X0_lat)
                self.last_lon, self.last_lat = lon, lat
                info["status"] = "escape_applied"
                return lon, lat, info
            if X is not None:
                lon, lat = _split(X)
                self.last_lon, self.last_lat = lon, lat
                info["status"] = "escape_applied"
                return lon, lat, info
            # the adopted mode has no fast solution from the current state: the
            # minimum-risk brake (L4) from the current state, and stay in L4
            self.mode = 4
            lon, lat = self._brake(X0_lon, X0_lat)
            self.last_lon, self.last_lat = lon, lat
            info.update(status="escape_applied", mode=4, escape_level=4)
            return lon, lat, info

        # escape still computing -> safe hold. If the nominal plan is feasible
        # (slow-progress/stagnation case) keep tracking it so the vehicle does not
        # needlessly decelerate; only a genuine infeasibility brakes.
        if X is not None:
            lon, lat = _split(X)
            status = "hold_track"
        else:
            lon, lat = self._brake(X0_lon, X0_lat)
            status = "hold_brake"
        self.last_lon, self.last_lat = lon, lat
        info.update(status=status, escaped=True, escape_level=max(1, self.mode),
                    escape_ms=escape_ms)
        return lon, lat, info
