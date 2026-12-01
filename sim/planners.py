"""
LEGACY NOTE (2026-11-27): only DecoupledBaseline and the shared helpers here
(AxisQP, brake_primitive, coast_trajectory, settle_or_brake, lateral_settle, ...)
feed the paper results. The per-axis SingleStage / SingleStageHAE /
SoftConstrained / SingleFallback planners are legacy (README) and are NOT kept to
the coupled planners' rules: no |a_s| + |a_l| budget (lateral box +-8), no
whole-horizon follower bound for lane changes (Homotopy.s_lb_hard), no own-lane
follower cap (rear) or alongside rule in the L2 / L3 corridors. Full code review
2026-11-27, findings 4 / 5 / 9 -- left as is by the user's choice.

Three planners that share the SAME vehicle model and corridor front-end, so that
the only thing being compared is the optimization architecture:

  1. DecoupledBaseline   -- the known/production method:
        DP lattice path search  ->  piecewise-jerk path QP  ->  piecewise-jerk
        speed QP.  Lane (homotopy) is committed on a time-blind snapshot and the
        speed stage cannot revisit it; an infeasible speed stage triggers an
        emergency-brake (AEB) fallback.

  2. SingleStage         -- single-stage spatiotemporal QP (no HAE):
        one fixed-matrix QP over the time-aware S-L-T corridor.  If the corridor
        is infeasible the cycle simply fails (no recovery).

  3. SingleStageHAE      -- proposed four-level Hybrid Adaptive Escape:
        L1 changes preference inside a feasible set; L2 reconstructs maneuver
        topology; L3 solves a safety-priority emergency QP; L4 returns a
        deterministic minimum-risk stop if optimization cannot provide a
        validated trajectory.
"""

from __future__ import annotations

import time
import numpy as np
import cvxpy as cp

from common import TripleIntegrator, A_BUDGET, budget_norm
from scenarios import (enumerate_homotopies, build_homotopy, corridor_lane, lane_clear_dist, nearest_lane, reach_max,
                       EGO_LANE, ADJ_LANE)

BIG = 1e4
# trigger look-aheads of the per-axis planners, as the coupled planner and the
# paper: row k of a (N, 3) trajectory is the state at (k+1)*dt, so 2.8 s ahead is
# row 13 and 1.8 s is row 8 (rows 14 and 9, i.e. 3.0 / 2.0 s, before 2026-11-26)
K_L2, K_STALL = 13, 8


# --------------------------------------------------------------------------- #
#  Reusable single-axis QP (used for the longitudinal corridor and, with wide
#  bounds, for lateral smoothing)
# --------------------------------------------------------------------------- #
class AxisQP:
    def __init__(self, model: TripleIntegrator, k_soft=10,
                 v_min=0.0, v_max=33.3, a_min=-5.0, a_max=3.0, j_max=5.0,
                 w_p=1.0, w_v=5.0, w_j=0.1, w_slack=2.0e3):
        self.m = model
        N = model.N
        self.k_soft = k_soft
        self.v_min, self.v_max = v_min, v_max
        self.a_min, self.a_max, self.j_max = a_min, a_max, j_max

        self.Mp, self.Mv, self.Ma = model.Mp_u, model.Mv_u, model.Ma_u

        self.J = cp.Variable(N)
        self.sig = cp.Variable(N, nonneg=True)

        # parameters (effective, free-response already subtracted in numpy)
        self.pref = cp.Parameter(N)
        self.vref = cp.Parameter(N)
        self.ub = cp.Parameter(N)
        self.lb = cp.Parameter(N)
        self.vhi = cp.Parameter(N)
        self.vlo = cp.Parameter(N)
        self.ahi = cp.Parameter(N)
        self.alo = cp.Parameter(N)
        self.smask = cp.Parameter(N, nonneg=True)
        self.hae = cp.Parameter(N)

        p_dev = self.Mp @ self.J
        v_dev = self.Mv @ self.J
        a_dev = self.Ma @ self.J

        cons = [
            p_dev <= self.ub + self.sig,
            p_dev >= self.lb - self.sig,
            self.sig <= self.smask,
            v_dev <= self.vhi, v_dev >= self.vlo,
            a_dev <= self.ahi, a_dev >= self.alo,
            self.J <= j_max, self.J >= -j_max,
        ]
        cost = (w_p * cp.sum_squares(p_dev - self.pref)
                + w_v * cp.sum_squares(v_dev - self.vref)
                + w_j * cp.sum_squares(self.J)
                + w_slack * cp.sum_squares(self.sig)
                + self.hae @ self.J)
        self.prob = cp.Problem(cp.Minimize(cost), cons)

    def _reachable_band(self, X0):
        """Cheap min/max station envelope under full brake / full accel.
        Used to detect a grossly infeasible corridor without invoking the solver."""
        m = self.m
        u_brake = np.full(m.N, -self.j_max)
        u_accel = np.full(m.N, self.j_max)
        brake = m.propagate(X0, u_brake)
        accel = m.propagate(X0, u_accel)
        # This is a conservative precheck only. Clipping widens the envelope and
        # avoids falsely rejecting a trajectory that the QP could realize.
        return np.minimum(brake[:, 0], accel[:, 0]), np.maximum(brake[:, 0], accel[:, 0])

    def solve(self, X0, p_ref, v_ref, s_lb, s_ub,
              soft=True, hae=None, allow_inner_slack=False):
        """Solve one axis. Returns (traj (N,3) or None, status, solve_time_s)."""
        m = self.m
        N = m.N
        X0 = np.asarray(X0, float).reshape(3)
        p_free = m.Mp_free @ X0
        v_free = m.Mv_free @ X0
        a_free = m.Ma_free @ X0

        # fast reachability precheck (skip when HAE softens everything)
        if not allow_inner_slack:
            t0 = time.perf_counter()
            pmin, pmax = self._reachable_band(X0)
            kh = self.k_soft if soft else N
            s_ub_a = np.asarray(s_ub, float); s_lb_a = np.asarray(s_lb, float)
            if (np.any(pmin[:kh] > s_ub_a[:kh] + 1e-3) or
                    np.any(pmax[:kh] < s_lb_a[:kh] - 1e-3)):
                return None, "infeasible", time.perf_counter() - t0

        self.pref.value = np.asarray(p_ref, float) - p_free
        self.vref.value = np.asarray(v_ref, float) - v_free
        self.ub.value = np.asarray(s_ub, float) - p_free
        self.lb.value = np.asarray(s_lb, float) - p_free
        self.vhi.value = self.v_max - v_free
        self.vlo.value = self.v_min - v_free
        # an entry acceleration outside [a_min, a_max] (e.g. -7 after the AEB) is
        # relaxed along the jerk-limited recovery envelope, as coupled_planner.
        # accel_floor and the SSC; before 2026-11-26 every solve from a0 < -6 was
        # infeasible by construction, so the AEB could only end at standstill
        ramp = self.j_max * m.dt * np.arange(1, N + 1)
        a_hi = np.maximum(self.a_max, X0[2] - ramp)
        a_lo = np.minimum(self.a_min, X0[2] + ramp)
        self.ahi.value = a_hi - a_free
        self.alo.value = a_lo - a_free

        smask = np.zeros(N)
        if soft:
            smask[self.k_soft:] = BIG
        if allow_inner_slack:                 # HAE: soften inner bounds too
            smask[:] = BIG
        self.smask.value = smask
        self.hae.value = np.zeros(N) if hae is None else np.asarray(hae, float)

        t0 = time.perf_counter()
        try:
            self.prob.solve(solver=cp.OSQP, warm_start=True,
                            max_iter=10000, eps_abs=5e-4, eps_rel=5e-4,
                            polish=True, verbose=False)
        except cp.error.SolverError:
            return None, "solver_error", time.perf_counter() - t0
        dt_solve = time.perf_counter() - t0

        if self.prob.status not in ("optimal", "optimal_inaccurate"):
            return None, self.prob.status, dt_solve
        traj = m.propagate(X0, self.J.value)
        tol = 5e-3
        hard_n = 0 if allow_inner_slack else (self.k_soft if soft else N)
        if hard_n:
            pos_upper = np.max(traj[:hard_n, 0] - np.asarray(s_ub)[:hard_n])
            pos_lower = np.max(np.asarray(s_lb)[:hard_n] - traj[:hard_n, 0])
        else:
            pos_upper = pos_lower = -np.inf
        residual = max(
            pos_upper,
            pos_lower,
            np.max(traj[:, 1] - self.v_max),
            np.max(self.v_min - traj[:, 1]),
            np.max(traj[:, 2] - a_hi),           # the same relaxed bounds as the QP
            np.max(a_lo - traj[:, 2]),
            np.max(np.abs(self.J.value) - self.j_max),
        )
        if not np.isfinite(residual) or residual > tol:
            return None, "residual_violation", dt_solve
        return traj, "optimal", dt_solve


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def cruise_reference(ego_s, v_des, model):
    t = (np.arange(model.N) + 1) * model.dt
    return ego_s + v_des * t, np.full(model.N, v_des)


A_EMERGENCY = -8.0             # emergency-brake authority (beyond comfort a_min=-5); every planner's stop law
AEB_RELEASE_REQUEST = -0.5     # net acceleration demand at detection, never a limit on stronger braking
AEB_FIRST_JERK_MIN = -1000.0


def first_jerk_bounds(accel, dt, j_max, sharp_braking):
    """For a confirmed AEB step, enforce a braking endpoint and nonpositive mean acceleration."""
    if not isinstance(sharp_braking, (bool, np.bool_)):
        raise ValueError('sharp_braking must be boolean')
    if not sharp_braking:
        return -j_max, j_max
    target_ceiling = min(AEB_RELEASE_REQUEST, -float(accel))
    return AEB_FIRST_JERK_MIN, min(j_max, (target_ceiling - accel) / dt)


def brake_primitive(model, X0, a_target=A_EMERGENCY, j_limit=5.0):
    """Sample a maximum-jerk ramp to a_target, constant acceleration, then rest."""
    station, speed, accel = map(float, X0[:3])
    if j_limit < 0.:
        raise ValueError("j_limit must be nonnegative")
    if speed <= 0.:
        return np.tile([station, 0., 0.], (model.N, 1))
    jerk = float(np.sign(a_target - accel)) * j_limit
    ramp_time = abs((a_target - accel) / jerk) if jerk else 0.
    hold_accel = a_target if jerk else accel
    stop_time = np.inf
    discriminant = accel**2 - 2. * jerk * speed
    if jerk and discriminant >= 0. and (jerk < 0. or accel < 0.):
        root = np.sqrt(discriminant)
        first_zero = (2. * speed / (root - accel) if accel < 0.
                      else (accel + root) / -jerk)
        if first_zero <= ramp_time:
            stop_time = first_zero
    if np.isinf(stop_time) and hold_accel < 0.:
        ramp_end_speed = speed + ramp_time * (accel + 0.5 * jerk * ramp_time)
        stop_time = ramp_time - ramp_end_speed / hold_accel

    times = model.dt * np.arange(1, model.N + 1)
    moving = np.minimum(times, stop_time)
    ramp = np.minimum(moving, ramp_time)
    hold = moving - ramp
    ramp_speed = speed + ramp * (accel + 0.5 * jerk * ramp)
    positions = (station + ramp * (speed + ramp * (0.5 * accel + jerk * ramp / 6.))
                 + hold * (ramp_speed + 0.5 * hold_accel * hold))
    speeds = np.where(times < stop_time, ramp_speed + hold_accel * hold, 0.)
    accelerations = np.where(times < ramp_time, accel + jerk * ramp, hold_accel)
    return np.column_stack((positions, speeds, np.where(times < stop_time, accelerations, 0.)))


def coast_trajectory(model, X0):
    """No new command: hold the last acceleration (including ongoing braking),
    stopping at zero speed without reversing -- the
    same model as common.hold_acceleration. Before 2026-11-26 it returned a = 0,
    i.e. a brake at -5 m/s^2 was released instantly when the QP failed."""
    from common import hold_acceleration
    state, lat0 = np.asarray(X0, float)[:3].copy(), np.zeros(3)
    traj = np.zeros((model.N, 3))
    for k in range(model.N):
        state, _ = hold_acceleration(state, lat0, model.dt)
        traj[k] = state
    return traj


def lateral_stop_ramps(model, initial, accel_limit, jerk_limit):
    """Yield grid-aligned ramps from the entry acceleration to a peak and then rest."""
    for steps in range(1, model.N // 2 + 1):
        duration = steps * model.dt
        peak = -initial[1] / duration - initial[2] / 2
        first = (peak - initial[2]) / duration
        second = -peak / duration
        if abs(peak) > accel_limit or max(abs(first), abs(second)) > jerk_limit + 1e-12:
            continue
        jerk = np.zeros(model.N)
        jerk[:steps] = first
        jerk[steps:2 * steps] = second
        lat = model.propagate(initial, jerk)
        lat[2 * steps - 1:, 0] = lat[2 * steps - 1, 0]
        lat[2 * steps - 1:, 1:] = 0.0
        yield lat


def _lateral_stop_limits():
    """The L3/L4 lateral stop law: steering caps at the 5 m/s floor (|a_l| <= 3,
    |j_l| <= 5.36), shared with coupled_brake (2026-11-26)."""
    from coupled_planner import steering_caps, A_LAT_STOP
    alat_cap, jlat_cap = steering_caps(np.zeros(6), 0.0, 8.0)
    return min(A_LAT_STOP, alat_cap), jlat_cap


def lateral_settle(model, X0_lat, lon_traj=None, budget=A_BUDGET, heading_tan=0.3,
                   lon_state=None):
    """Lateral stop from the entry state under the L4 lateral law, preferring a ramp
    that keeps the budget against lon_traj, is at rest once the ego has stopped and
    keeps the heading bound |v_l| <= heading_tan * v_s; it also checks the required
    steering angle and rate against the longitudinal speed. None if no such ramp.
    Before 2026-11-26 it used fixed 3 / 8 and no heading bound (a second stop law)."""
    a_lat, j_lat = _lateral_stop_limits()
    steering_feasible = None
    if lon_traj is not None:
        if lon_state is None:
            raise ValueError("lon_state is required when checking a lateral ramp against lon_traj")
        from coupled_planner import _steering_trajectory_feasible
        steering_feasible = _steering_trajectory_feasible
    for lat in lateral_stop_ramps(model, X0_lat, a_lat, j_lat):
        if lon_traj is not None:
            if np.any(budget_norm(lat[:, 2], lon_traj[:, 2]) > budget + 1e-10):
                continue
            prior = np.vstack((X0_lat, lat[:-1]))
            if np.any(abs(prior[lon_traj[:, 1] <= 0., 1:]) > 1e-10):
                continue
            if np.any(abs(lat[:, 1]) > heading_tan * lon_traj[:, 1] + 1e-10):
                continue
            if not steering_feasible(model, lon_state, X0_lat, lon_traj, lat):
                continue
        return lat
    return None


def settle_or_brake(model, lon_state, lat_state, lon):
    """Lateral plan for a failure whose longitudinal plan is given (the baselines'
    held-acceleration coast, the decoupled lateral-QP failure): the compatible
    lateral stop, else the fastest ramp of the same law -- the longitudinal failure
    model is kept. If none of these best-effort ramps satisfies the steering limits,
    retain the longitudinal plan rather than silently switching brake models.
    Before 2026-11-26 an incompatible case replaced it with coupled_brake, i.e. an
    unlabelled maximum brake (-6.4 instead of the held -5)."""
    lat = lateral_settle(model, lat_state, lon, lon_state=lon_state)
    if lat is not None or lon is None:
        return lon, lat
    # else the fastest ramp that still keeps the shared budget against lon (the
    # stop-at-rest and heading preferences dropped); only if none does, both axes
    # brake together. This last-resort ramp preserves the existing failure model
    # even when steering feasibility cannot be certified.
    a_lat, j_lat = _lateral_stop_limits()
    from coupled_planner import _steering_trajectory_feasible
    fallback = None
    for ramp in lateral_stop_ramps(model, lat_state, a_lat, j_lat):
        if not np.all(budget_norm(ramp[:, 2], lon[:, 2]) <= A_BUDGET + 1e-10):
            continue
        if fallback is None:
            fallback = ramp
        if _steering_trajectory_feasible(model, lon_state, lat_state, lon, ramp):
            return lon, ramp
    if fallback is not None:
        return lon, fallback
    from coupled_planner import coupled_brake
    return coupled_brake(model, lon_state, lat_state)


# --------------------------------------------------------------------------- #
#  1. Decoupled baseline
# --------------------------------------------------------------------------- #
# lateral box of the decoupled path QP: coupled_planner.axis_lateral_box() (octagon corner
# with the longitudinal box [-5, 3], capped at the coupled QP's steering cap; was 3 = 8 - 5
# under the diamond budget). Resolved in DecoupledBaseline.__init__ (coupled_planner imports
# this module).


def within_budget(lon, lat, budget=A_BUDGET, tol=5e-3):
    """Every planned step keeps the shared acceleration budget (octagon, common.budget_norm;
    coupled_planner.A_BUDGET) to the axis QPs' acceptance tolerance (5e-3, =
    coupled_planner.ROLLOUT_TOL): with 1e-9, OSQP residue (-5.0004 + 3.0003) discarded
    valid lateral plans."""
    n = min(len(lon), len(lat))
    return bool(np.all(budget_norm(lon[:n, 2], lat[:n, 2]) <= budget + tol))


class DecoupledBaseline:
    # AxisQP compiles its CVXPY problem on the first solve: the first cycle of a
    # fresh instance pays it (benchmark.aggregate leaves that cycle out)
    FIRST_SOLVE_COMPILES = True
    name = "Decoupled (DP + PJ-Path + PJ-Speed)"

    def __init__(self, model, v_des=16.7, *, release_on_detection=False):
        # release_on_detection (opt-in, the AEB onset experiments): in the detection cycle a
        # non-negative acceleration ramps toward AEB_RELEASE_REQUEST instead of being held. Off,
        # the baseline coasts one cycle before its AEB, as in every reported result.
        if not isinstance(release_on_detection, (bool, np.bool_)):
            raise ValueError('release_on_detection must be boolean')
        self.release_on_detection = bool(release_on_detection)
        self.m = model
        self.v_des = v_des
        self.lon = AxisQP(model)
        # |a_l| box: the octagon corner with the longitudinal box [-5, 3] (as SSC), capped at
        # the coupled QP's steering cap. It was +-8: the shared budget was
        # exceeded up to 12 m/s^2 (an AEB at -8 with the lateral plan still at 4),
        # found by the invariant checker (golden set, 2026-11-27)
        from coupled_planner import axis_lateral_box
        a_lat = axis_lateral_box()
        self.lat = AxisQP(model, k_soft=0, v_min=-10.0, v_max=10.0,
                          a_min=-a_lat, a_max=a_lat,
                          j_max=8.0, w_p=4.0, w_v=0.0, w_j=0.2, w_slack=1e3)
        self.aeb_latched = False

    def _dp_path(self, scn, ego_s, t0):
        """Coarse SL lattice path search committing a lane on a time-blind snapshot.

        Genuine (if small) graph search so its latency reflects the real cost of
        the decoupled path stage.  Obstacles are projected as their *swept* SL
        footprint over the prediction horizon (the classic SL projection).

        Where the scenario allows no lane change the path stays in the ego lane.
        Before 2026-11-26 the lattice always included the adjacent lane, so this
        baseline changed lane in scenarios B and E (and the mixed / robustness-map
        cut-ins) and in 224 nuPlan windows without an adjacent same-direction lane,
        a freedom no other planner had."""
        if not getattr(scn, "allow_lane_change", True):
            return EGO_LANE
        s_grid = np.linspace(ego_s + 2.0, ego_s + 80.0, 24)
        lat_grid = np.linspace(ADJ_LANE, 0.5, 7)
        # swept SL occupancy per lane lattice
        T = self.m.N * self.m.dt
        ts = np.linspace(0.0, T, 12)
        # occupancy counts by broadcasting over (samples, stations, laterals); was
        # nested Python loops (~80k iterations per nuPlan cycle), which inflated
        # this baseline's latency by interpreter overhead (full code review
        # 2026-11-27, finding 16). Sums of 50.0 are exact: results unchanged.
        cost = np.full((len(s_grid), len(lat_grid)), 0.0)
        for ob in scn.obstacles:
            sweep = np.array([ob.state(t0 + t)[:2] for t in ts], float)      # (12, 2)
            near_s = np.abs(s_grid[None, :] - sweep[:, :1]) < 6.0            # (12, 24)
            if getattr(ob, "all_lanes", False):                             # stop line
                near_l = np.ones((len(ts), len(lat_grid)), bool)
            else:
                near_l = np.abs(lat_grid[None, :] - sweep[:, 1:]) < 2.5      # (12, 7)
            cost += 50.0 * (near_s.T.astype(float) @ near_l.astype(float))
        # lane-keeping + smoothness prior
        for j, l in enumerate(lat_grid):
            cost[:, j] += 2.0 * abs(l - EGO_LANE)
        # DP forward over stations choosing lateral index minimising path cost
        dp = cost[0].copy()
        for i in range(1, len(s_grid)):
            new = np.empty_like(dp)
            for j in range(len(lat_grid)):
                trans = dp + 3.0 * (np.arange(len(lat_grid)) - j) ** 2
                new[j] = cost[i, j] + np.min(trans)
            dp = new
        j_best = int(np.argmin(dp))
        l_commit = lat_grid[j_best]
        # snap to nearest real lane
        return EGO_LANE if abs(l_commit - EGO_LANE) < abs(l_commit - ADJ_LANE) else ADJ_LANE

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        ego_s = X0_lon[0]
        # ---- stage 1: path (DP commit + lateral piecewise-jerk QP) ----
        l_commit = self._dp_path(scn, ego_s, t0)
        l_ref = np.full(self.m.N, l_commit)
        lat_traj, _, _ = self.lat.solve(
            X0_lat, l_ref, np.zeros(self.m.N),
            np.full(self.m.N, -BIG), np.full(self.m.N, BIG), soft=False)
        # ---- stage 2: speed (time-blind swept SL corridor in committed lane) ----
        # the lane it leaves constrains the wall only while the ego still overlaps
        # it (corridor_lane, as the coupled planners and SSC); before 2026-11-26
        # current_lane defaulted to EGO_LANE, so after a completed change into
        # ADJ_LANE the slow leader it had left stayed a wall for the whole horizon
        homo = build_homotopy(scn, ego_s, t0, l_commit, self.m, swept=True,
                              current_lane=corridor_lane(float(X0_lat[0]), l_commit),
                              ego_l=float(X0_lat[0]))     # same alongside rule as the others
        v_des = getattr(scn, "desired_speed", self.v_des)
        p_ref, v_ref = cruise_reference(ego_s, v_des, self.m)
        lon_traj, status, _ = self.lon.solve(
            X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub, soft=True)
        info = {"homotopy": homo.name, "escaped": False, "aeb": False}
        if lon_traj is None:                  # speed-stage infeasible
            if not self.aeb_latched:
                self.aeb_latched = True
                info['brake_intent'] = 'aeb_detection'
                if self.release_on_detection and X0_lon[2] >= 0.:
                    lon_traj = brake_primitive(self.m, X0_lon, a_target=AEB_RELEASE_REQUEST, j_limit=8.)
                    status = 'aeb_detect_release'
                else:
                    lon_traj = coast_trajectory(self.m, X0_lon)
                    status = 'aeb_detect_latency'
            else:
                lon_traj = brake_primitive(self.m, X0_lon, j_limit=8.0)  # harsh AEB
                info["aeb"] = True
                status = "aeb_fallback"
        else:
            self.aeb_latched = False
        if lat_traj is None or not within_budget(lon_traj, lat_traj):
            # the AEB (-8) or the held coast leaves no budget for the lateral plan:
            # settle laterally within it (longitudinal plan kept: "<status>_lateral_
            # settle"), else both axes brake together (coupled_brake: a brake
            # intervention, aeb = True, "shared_budget_brake"). Before 2026-11-27
            # every case was "<status>_shared_budget", so a coupled_brake stop after
            # a feasible speed QP counted as a certified plan with aeb = False.
            kept = lon_traj
            lon_traj, lat_traj = settle_or_brake(self.m, X0_lon, X0_lat, lon_traj)
            if lon_traj is kept:
                status += "_lateral_settle"
            else:
                status = "shared_budget_brake"
                info["aeb"] = True
        if info['aeb']:
            info['brake_intent'] = 'aeb_active'
        info["status"] = status
        info["latency_ms"] = (time.perf_counter() - t_start) * 1e3
        return lon_traj, lat_traj, info


# --------------------------------------------------------------------------- #
#  2/3. Single-stage spatiotemporal QP (+ optional HAE)
# --------------------------------------------------------------------------- #
class SingleStage:
    FIRST_SOLVE_COMPILES = True      # AxisQP (see DecoupledBaseline)
    name = "Single-stage spatiotemporal QP (no HAE)"
    use_hae = False

    def __init__(self, model, v_des=16.7):
        self.m = model
        self.v_des = v_des
        self.lon = AxisQP(model)
        self.lat = AxisQP(model, k_soft=0, v_min=-10.0, v_max=10.0,
                          a_min=-8.0, a_max=8.0,
                          j_max=8.0, w_p=4.0, w_v=0.0, w_j=0.2, w_slack=1e3)
        self.stagnation = 0
        self.last_s = None
        self.max_escape_level = 0
        self.l1_active = False

    def _solve_homotopies(self, scn, X0_lon, t0):
        ego_s = X0_lon[0]
        # L1 only RAISES a stale (too low) intent to 5 m/s, it never caps a valid
        # one (the coupled planner's rule since 2026-11-22; here before 2026-11-26
        # one L1 activation pinned v_des to 5 m/s for the rest of the episode)
        v_nom = getattr(scn, "desired_speed", self.v_des)
        v_des = max(5.0, v_nom) if self.l1_active else v_nom
        p_ref, v_ref = cruise_reference(ego_s, v_des, self.m)
        results = []
        for homo in enumerate_homotopies(scn, ego_s, t0, self.m, ego_l=getattr(self, "_ego_l", None),
                                         rear=_rear(self, X0_lon)):
            traj, status, _ = self.lon.solve(
                X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub, soft=True)
            obj = self.lon.prob.value if traj is not None else np.inf
            results.append((homo, traj, status, obj))
        return results

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        ego_s = X0_lon[0]
        # the candidates' corridors keep the lane the ego still overlaps and drop
        # the one it has left (corridor_lane, as the coupled planners); before
        # 2026-11-26 current_lane was always EGO_LANE here
        self._ego_l = float(X0_lat[0])
        results = self._solve_homotopies(scn, X0_lon, t0)
        feasible = [r for r in results if r[1] is not None]
        info = {"escaped": False, "escape_level": 0, "aeb": False}

        if feasible:
            homo, lon_traj, status, _ = min(feasible, key=lambda r: r[3])
        else:
            homo = results[0][0]
            lon_traj, status = None, "infeasible"
            if self.use_hae:
                homo, lon_traj, status, level = self._hae_escape(
                    scn, X0_lon, X0_lat, t0, results)
                info["escaped"] = level > 0
                info["escape_level"] = level

        # L2 can also replace a feasible but structurally poor topology.
        if (self.use_hae and self.max_escape_level >= 2 and feasible
                and scn.allow_lane_change
                # (no gate on the benchmark's success threshold min_avg_speed: it
                # made L2 depend on the episode label; removed 2026-11-26, as in
                # the coupled planner)
                and lon_traj[K_L2, 1]
                    < 0.65 * max(1.0, getattr(scn, "desired_speed", self.v_des))):
            l2_homo, l2_traj, l2_status = self._hae_topology(
                scn, X0_lon, X0_lat, t0)
            if l2_traj is not None and l2_traj[K_L2, 1] > lon_traj[K_L2, 1] + 1.0:
                homo, lon_traj, status = l2_homo, l2_traj, l2_status
                info["escaped"] = True
                info["escape_level"] = max(info["escape_level"], 2)

        # stagnation watchdog (HAE L1)
        from coupled_planner import road_clear          # (lazy: coupled_planner imports this module)
        clear_ahead = road_clear(scn, t0, ego_s, X0_lat[0], 2.5, 30.0)
        if not clear_ahead:                             # held: not a stall (as the coupled planner)
            self.stagnation = 0
        elif self.last_s is not None and abs(ego_s - self.last_s) < 0.02:
            self.stagnation += 1
        else:
            self.stagnation = max(0, self.stagnation - 1)
        self.last_s = ego_s
        predicted_stagnation = lon_traj is not None and lon_traj[K_STALL, 1] < 0.5
        if (self.use_hae and self.max_escape_level >= 1 and feasible and not info["escaped"]
                and clear_ahead and (self.stagnation >= 3 or predicted_stagnation)):
            candidate, candidate_status = self._hae_perturb(scn, X0_lon, t0, homo)
            if candidate is not None:
                lon_traj, status = candidate, candidate_status
                self.l1_active = True
                info["escaped"] = True
                info["escape_level"] = max(info["escape_level"], 1)

        # lateral smoothing toward chosen lane
        l_target = homo.l_target if lon_traj is not None else EGO_LANE
        l_ref = np.full(self.m.N, l_target)
        lat_traj, _, _ = self.lat.solve(
            X0_lat, l_ref, np.zeros(self.m.N),
            np.full(self.m.N, -BIG), np.full(self.m.N, BIG), soft=False)
        if lat_traj is None:
            lon_traj, lat_traj = settle_or_brake(self.m, X0_lon, X0_lat, lon_traj)

        info["homotopy"] = homo.name
        info["status"] = status
        info["latency_ms"] = (time.perf_counter() - t_start) * 1e3
        return lon_traj, lat_traj, info

    # ---- HAE escapes (subclass enables) ----
    def _hae_escape(self, scn, X0_lon, X0_lat, t0, results):
        return results[0][0], None, "infeasible", 0

    def _hae_perturb(self, scn, X0_lon, t0, homo):
        return None, "infeasible"

    def _hae_topology(self, scn, X0_lon, X0_lat, t0):
        return None, None, "infeasible"


# --------------------------------------------------------------------------- #
#  Recovery-architecture baselines (for comparison against the graded HAE ladder)
# --------------------------------------------------------------------------- #
class SoftConstrained(SingleStage):
    """Soft-constrained single QP: every corridor bound is a soft (slack)
    constraint, so the QP never reports infeasible -- it instead trades a
    safety-margin violation against the tracking objective. There is no
    recovery ladder. This isolates whether structured escalation is needed or
    whether 'just add slack everywhere' suffices."""

    name = "Soft-constrained single QP (slack only)"
    use_hae = False

    def _solve_homotopies(self, scn, X0_lon, t0):
        ego_s = X0_lon[0]
        v_des = getattr(scn, "desired_speed", self.v_des)
        p_ref, v_ref = cruise_reference(ego_s, v_des, self.m)
        results = []
        for homo in enumerate_homotopies(scn, ego_s, t0, self.m, ego_l=getattr(self, "_ego_l", None),
                                         rear=_rear(self, X0_lon)):
            traj, status, _ = self.lon.solve(
                X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub,
                soft=True, allow_inner_slack=True)   # soften the hard near-horizon too
            obj = self.lon.prob.value if traj is not None else np.inf
            results.append((homo, traj, status, obj))
        return results


def _rear(planner, X0_lon):
    """(ego offset, reach_max) for build_homotopy's own-lane follower cap."""
    ego_l = getattr(planner, "_ego_l", None)
    return None if ego_l is None else (ego_l, reach_max(np.asarray(X0_lon, float), planner.m))


def _stop_corridor(scn, ego_s, ego_l, t0, model):
    target = nearest_lane(ego_l)
    return build_homotopy(scn, ego_s, t0, target, model, ego_l=ego_l,
                          current_lane=corridor_lane(ego_l, target))


class SingleFallback(SingleStage):
    """Nominal time-aware QP plus a SINGLE emergency stop. When no nominal
    topology is feasible the planner immediately executes the deterministic
    minimum-risk stop -- there is no graded L1 preference, L2 topology, or L3
    emergency-intent layer. This isolates the value of graded escalation versus
    a single binary nominal/emergency-stop fallback."""

    name = "Time-aware QP + single fallback stop"
    use_hae = True

    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des)
        self.max_escape_level = 0      # disables the inline L1/L2 blocks in plan()

    def _hae_escape(self, scn, X0_lon, X0_lat, t0, results):
        ego_s = X0_lon[0]
        homo = _stop_corridor(scn, ego_s, X0_lat[0], t0, self.m)
        prim = brake_primitive(self.m, X0_lon, a_target=-8.0, j_limit=8.0)
        return homo, prim, "single_fallback_stop", 4      # the L4 stop law (was labelled L1)


class SingleStageHAE(SingleStage):
    name = "Proposed: Single-stage QP + HAE"
    use_hae = True

    def __init__(self, model, v_des=16.7, max_escape_level=4):
        super().__init__(model, v_des)
        self.max_escape_level = max_escape_level
        self.emergency_lon = AxisQP(
            model, a_min=-8.0, a_max=2.0, j_max=8.0,
            w_p=0.05, w_v=20.0, w_j=0.05, w_slack=1e5)

    def _hae_escape(self, scn, X0_lon, X0_lat, t0, results):
        """Escalate through L2 topology, L3 emergency intent, and L4 MRM."""
        ego_s = X0_lon[0]

        # L2: reconstruct lane-change topology with finite dual-lane occupancy.
        if self.max_escape_level >= 2 and scn.allow_lane_change:
            homo, traj, status = self._hae_topology(scn, X0_lon, X0_lat, t0)
            if traj is not None:
                return homo, traj, status, 2

        # L3: safety-priority QP with emergency authority and zero target speed.
        homo = _stop_corridor(scn, ego_s, X0_lat[0], t0, self.m)
        if self.max_escape_level >= 3:
            p_ref = np.full(self.m.N, ego_s)
            v_ref = np.zeros(self.m.N)
            traj, status, _ = self.emergency_lon.solve(
                X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub, soft=True)
            if traj is not None:
                return homo, traj, "l3_emergency_qp", 3

        # L4: deterministic minimum-risk stop, independent of QP availability.
        if self.max_escape_level >= 4:
            prim = brake_primitive(self.m, X0_lon, a_target=-8.0, j_limit=8.0)
            return homo, prim, "l4_minimum_risk_stop", 4
        return homo, None, "infeasible", 0

    def _hae_topology(self, scn, X0_lon, X0_lat, t0):
        ego_s = X0_lon[0]
        p_ref, v_ref = cruise_reference(
            ego_s, max(5.0, getattr(scn, "desired_speed", self.v_des)), self.m)
        best = None
        for target in (ADJ_LANE, EGO_LANE):
            # the merge step is where the planned lateral motion towards the target
            # leaves the lane it is in (corridor_lane / lane_clear_dist), as the
            # coupled merge_topology; before 2026-11-26 it was the fixed guess
            # ceil(4 * remaining / lane width) with the nearest lane as current
            # lane, which mid-change lay after the step the previous plan had
            # cleared the lane, so L2 failed and L4 stopped between the lanes
            cur = corridor_lane(float(X0_lat[0]), target)
            lat_plan, _, _ = self.lat.solve(
                X0_lat, np.full(self.m.N, target), np.zeros(self.m.N),
                np.full(self.m.N, -BIG), np.full(self.m.N, BIG), soft=False)
            if lat_plan is None:
                continue
            if cur == target:
                merge_steps = 0
            else:
                # the step after which the plan STAYS clear of the current lane
                # (merge_topology's last_near + 1); argmax(clear), the FIRST clear
                # step, was used before 2026-11-26 and let a plan that dips back
                # into the lane drop the current-lane leader too early
                near = np.flatnonzero(np.abs(lat_plan[:, 0] - cur) < lane_clear_dist())
                merge_steps = int(near[-1]) + 1 if near.size else 0
            homo = build_homotopy(
                scn, ego_s, t0, target, self.m, current_lane=cur, merge_step=merge_steps)
            traj, status, _ = self.lon.solve(
                X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub, soft=True)
            if traj is not None:
                score = traj[K_L2, 1]
                if best is None or score > best[0]:
                    best = (score, homo, traj)
        if best is None:
            return None, None, "infeasible"
        return best[1], best[2], "l2_topology"

    def _hae_perturb(self, scn, X0_lon, t0, homo):
        """L1: small tangential first-order perturbation to break a deadlock."""
        ego_s = X0_lon[0]
        p_ref, v_ref = cruise_reference(
            ego_s, max(5.0, getattr(scn, "desired_speed", self.v_des)), self.m)
        hae = -12.0 * np.ones(self.m.N)
        traj, status, _ = self.lon.solve(
            X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub, soft=True, hae=hae)
        return (traj, "l1_perturb") if traj is not None else (None, "infeasible")
