"""
SSC baseline: a reimplementation of the core of the spatio-temporal semantic
corridor planner of Ding, Zhang, Chen and Shen (IEEE RA-L 4(3), 2019) in this
simulator, for the TVT review's request for an integrated spatiotemporal baseline.

What is reproduced (the planner's core):
  * a corridor of axis-aligned (s, l) boxes, one per time segment of fixed
    duration H_SEG, clipped against predicted body footprints at 11 sample times;
  * piecewise Bezier trajectories (degree 5) in s and in l, optimized as two
    independent QPs (one per axis, as in SSC), with every position control point
    inside its box -- by the convex-hull property the continuous-time trajectory
    then stays inside the corridor -- and the velocity / acceleration / jerk
    control points inside per-axis comfort limits. The first step also gets a
    sampled collision check; box containment does not certify obstacle clearance;
  * C2 continuity between segments, the initial state as equality constraints;
  * one candidate per lane behaviour (keep lane, change lane when allowed), the
    lane-change corridor spanning both lanes during the change and only the target
    lane after it; the feasible candidate with the lowest cost is used.

What is NOT reproduced: the semantic elements beyond lanes and obstacles (traffic
rules, speed limits), the seed-and-inflate cube construction, variable cube
durations, and the upstream behaviour planner (EUDM in the
authors' EPSILON stack); here the behaviour is chosen by QP cost, as the coupled
planner chooses its homotopy.

Native fallback (no HAE): if no candidate is feasible, keep the previous plan
(shifted one cycle) while it is still collision-free against the current
predictions; otherwise the same jerk-limited emergency stop as HAE's L4
(brake_primitive at A_EMERGENCY, jerk 8 m/s^3). There is no stagnation or topology
recovery.

Same weights, limits, horizon and replanning period as the coupled QP
(coupled_planner.CoupledQP): w_v 5, w_l 4, w_j 0.1 sampled on the 0.2 s grid;
a in [-5, 3], |j_s| <= 5, |j_l| <= 8, v in [0, 33.33], N = 40 (8 s). The lateral
acceleration is boxed at |a_l| <= axis_lateral_box() (5.11: the octagon corner with a in
[-5, 3] is 5.93, capped at the coupled QP's steering cap) so the corners of the
longitudinal x lateral box stay inside the shared budget (octagon, A_BUDGET = 8;
largest budget_norm 7.12) without coupling the axes (SSC optimizes them separately).
"""
from __future__ import annotations

import time
from math import comb

import numpy as np
import clarabel
import scipy.sparse as sp

from common import LON_MARGIN, LANE_WIDTH, held_step_collides, hold_width
from coupled_planner import coupled_brake, axis_lateral_box
import scenarios as S          # module access: the nuPlan harness rescales EGO_HALF_W
from scenarios import EGO_LANE, ADJ_LANE, ob_in_lanes, nearest_lane

DEG = 5                 # Bezier degree per segment
H_SEG = 0.4             # segment (cube) duration [s]; see ssc_compare.py for 0.2 / 1.0
T_LC = 3.0              # lane-change duration of the corridor [s]
L_HALF_BOX = 0.6        # lateral half-width of a lane box [m]
A_LAT_MAX = axis_lateral_box()   # |a_l| box: octagon corner with a in [-5, 3], capped at the coupled QP's steering cap
S_AHEAD_FREE = 400.0    # finite "no obstacle" bounds (OSQP scaling)
S_BEHIND_FREE = 60.0


def segment_count(horizon, duration):
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("SSC box duration must be positive and finite")
    count = round(horizon / duration)
    if count < 1 or not np.isclose(count * duration, horizon, rtol=1e-12, atol=0.):
        raise ValueError(f"SSC box duration {duration} must evenly divide the {horizon} s horizon")
    return count


def _bern(n, j, tau):
    if j < 0 or j > n:
        return np.zeros_like(tau)
    return comb(n, j) * tau ** j * (1.0 - tau) ** (n - j)


def _bern_deriv(n, j, tau, order):
    """d^order/dtau^order of the Bernstein polynomial b_{j,n}."""
    if order == 0:
        return _bern(n, j, tau)
    return n * (_bern_deriv(n - 1, j - 1, tau, order - 1) - _bern_deriv(n - 1, j, tau, order - 1))


class _AxisBezierQP:
    """Piecewise-Bezier QP for one axis: constant P and A (fixed segment count and
    duration), only q, l and u change between solves."""

    def __init__(self, n_seg, h, dt, N, w_track, w_jerk, v_box, a_box, j_box):
        self.n_seg, self.h, self.N = n_seg, h, N
        nc = DEG + 1
        self.nv = n_seg * nc
        # sample matrices on the planner grid t_k = (k+1) dt, k = 0..N-1
        self.S = [np.zeros((N, self.nv)) for _ in range(4)]   # pos, vel, acc, jerk rows
        for k in range(N):
            t = (k + 1) * dt
            # segment index with a tolerance: a sample on a boundary whose float
            # value lies just below it (e.g. 2.3999999999999995 // 0.4 = 5) went
            # to the END of the previous segment before 2026-11-26 (C2-continuous,
            # so only the jerk row differed)
            i = min(int(np.floor(t / h + 1e-9)), n_seg - 1)
            tau = np.array([min(1.0, max(0.0, (t - i * h) / h))])
            for order in range(4):
                for j in range(nc):
                    self.S[order][k, i * nc + j] = _bern_deriv(DEG, j, tau, order)[0] / h ** order
        Spos, Svel, _, Sjerk = self.S
        self.Strack = Svel if w_track[0] == "v" else Spos
        self.w_track = w_track[1]
        P = 2.0 * (self.w_track * self.Strack.T @ self.Strack + w_jerk * Sjerk.T @ Sjerk)
        P += 1e-6 * np.eye(self.nv)
        rows, lo, up, self.r_box = [], [], [], []
        self.r_acc, self.t_acc = [], []      # acceleration control rows and their times
        self.j_hi = float(j_box[1])
        def add(row, l, u):
            rows.append(row); lo.append(l); up.append(u)
        e = np.eye(self.nv)
        # initial state (pos, vel, acc) -- bounds filled per solve
        self.r_init = []
        self.r_v_entry = []           # entry-determined velocity control points
        for order in range(3):
            r = np.zeros(self.nv)
            for j in range(nc):
                r[j] = _bern_deriv(DEG, j, np.array([0.0]), order)[0] / h ** order
            self.r_init.append(len(rows)); add(r, 0.0, 0.0)
        # C0..C2 continuity at segment junctions
        for i in range(n_seg - 1):
            for order in range(3):
                r = np.zeros(self.nv)
                for j in range(nc):
                    r[i * nc + j] += _bern_deriv(DEG, j, np.array([1.0]), order)[0] / h ** order
                    r[(i + 1) * nc + j] -= _bern_deriv(DEG, j, np.array([0.0]), order)[0] / h ** order
                add(r, 0.0, 0.0)
        # position control points inside the box of their segment
        for i in range(n_seg):
            for j in range(nc):
                self.r_box.append(len(rows)); add(e[i * nc + j], -1e3, 1e3)
        # derivative control points inside the comfort limits (convex hull)
        for i in range(n_seg):
            c = lambda j: i * nc + j
            if v_box is not None:
                for j in range(DEG):
                    if i == 0 and j < 2:
                        # the first two velocity control points are fixed by the
                        # entry state (w0 = v0, w1 = v0 + h a0 / (DEG - 1));
                        # relaxed in solve
                        self.r_v_entry.append(len(rows))
                    add(DEG / h * (e[c(j + 1)] - e[c(j)]), *v_box)
            for j in range(DEG - 1):
                self.r_acc.append(len(rows)); self.t_acc.append(i * h + j * h / (DEG - 2))
                add(DEG * (DEG - 1) / h ** 2 * (e[c(j + 2)] - 2 * e[c(j + 1)] + e[c(j)]), *a_box)
            for j in range(DEG - 2):
                add(DEG * (DEG - 1) * (DEG - 2) / h ** 3
                    * (e[c(j + 3)] - 3 * e[c(j + 2)] + 3 * e[c(j + 1)] - e[c(j)]), *j_box)
        # normalize every row to unit max coefficient (the jerk rows carry 60/h^3,
        # ~3e3 at h = 0.4 s); bounds are given in physical units
        # and divided by the same scale in solve()
        R = np.array(rows)
        self.rs = np.abs(R).max(axis=1)
        self.A = sp.csc_matrix(R / self.rs[:, None])
        self.l0, self.u0 = np.array(lo, float), np.array(up, float)
        self.Pu = sp.triu(sp.csc_matrix(P)).tocsc()
        self.settings = clarabel.DefaultSettings(); self.settings.verbose = False
        self.P = P
        self._stack_cache = {}            # equality mask -> (stacked A, cones)

    def solve(self, x0, box_lo, box_hi, ref, a_lo=None):
        """x0 = (pos, vel, acc); box_lo/hi per segment; ref = tracked value.
        Returns the control points or None (infeasible / not converged)."""
        nc = DEG + 1
        l, u = self.l0.copy(), self.u0.copy()
        for order, r in enumerate(self.r_init):
            l[r] = u[r] = x0[order]
        # the first velocity control point equals the entry speed, which a plan
        # accepted to tolerance can leave slightly negative: its box must admit it
        # (fourteenth code review; the coupled QPs relax their k = 0 speed row too)
        rows_v = self.r_v_entry
        if rows_v:
            implied = (float(x0[1]), float(x0[1]) + self.h * float(x0[2]) / (DEG - 1))
            for r, w in zip(rows_v, implied):
                l[r] = min(l[r], w); u[r] = max(u[r], w)
        # an entry acceleration outside the comfort box (e.g. -8 after the fallback
        # stop) is relaxed along the jerk-limited recovery envelope a0 +- j_max * t
        # at every acceleration control point, as the coupled QP's accel_floor.
        # Before 2026-11-26 only the first control point was widened, so every
        # candidate was infeasible for a0 <= -6 (the next points can move only
        # h * j_max / 3 = 0.67 m/s^2 each) and SSC replayed its stop to standstill.
        ramp = self.j_hi * np.asarray(self.t_acc)
        r = np.asarray(self.r_acc)
        l[r] = np.minimum(l[r], x0[2] + ramp); u[r] = np.maximum(u[r], x0[2] - ramp)
        for i in range(self.n_seg):
            for j in range(nc):
                r = self.r_box[i * nc + j]
                l[r], u[r] = box_lo[i], box_hi[i]
        if np.any(np.asarray(box_lo) > np.asarray(box_hi)):
            return None
        q = -2.0 * self.w_track * ref * self.Strack.sum(axis=0)
        # Clarabel (interior point): OSQP stalls on this cost (condition ~1e15 from
        # the 1/h^3 jerk terms). l <= A c <= u as equalities where l == u, else two
        # one-sided rows.
        lp, up_ = l / self.rs, u / self.rs
        eq = np.isclose(lp, up_, rtol=0.0, atol=1e-12)
        # The stacked matrix depends only on the equality mask (fixed except in
        # degenerate boxes): built once per mask, not on every call (full code
        # review 2026-11-27, finding 15; it inflated SSC's latency). Same data,
        # so the Clarabel result is unchanged.
        key = eq.tobytes()
        stacked = self._stack_cache.get(key)
        if stacked is None:
            A = self.A
            Ain = sp.vstack([A[~eq], -A[~eq]]).tocsc()
            stacked = (sp.vstack([A[eq], Ain]).tocsc(),
                       [clarabel.ZeroConeT(int(eq.sum())), clarabel.NonnegativeConeT(Ain.shape[0])])
            self._stack_cache[key] = stacked
        Aall, cones = stacked
        ball = np.r_[up_[eq], up_[~eq], -lp[~eq]]
        res = clarabel.DefaultSolver(self.Pu, q, Aall, ball, cones, self.settings).solve()
        if str(res.status) not in ("Solved", "AlmostSolved"):
            return None
        c = np.array(res.x)
        Ac = (self.A @ c) * self.rs                      # physical units
        viol = max(float(np.max(Ac - u)), float(np.max(l - Ac)))
        return c if viol <= 5e-3 else None

    def sample(self, c):
        """(N, 3): position, velocity, acceleration on the planner grid."""
        return np.c_[self.S[0] @ c, self.S[1] @ c, self.S[2] @ c]


class SSCPlanner:
    name = "SSC (Ding et al. 2019, reimplemented)"
    use_hae = False

    def __init__(self, model, v_des=16.7):
        self.m = model
        self.v_des = v_des
        N, dt = model.N, model.dt
        self.n_seg = segment_count(N * dt, H_SEG)
        self.qp_s = _AxisBezierQP(self.n_seg, H_SEG, dt, N, ("v", 5.0), 0.1,
                                  v_box=(0.0, 33.33), a_box=(-5.0, 3.0), j_box=(-5.0, 5.0))
        self.qp_l = _AxisBezierQP(self.n_seg, H_SEG, dt, N, ("p", 4.0), 0.1,
                                  v_box=None, a_box=(-A_LAT_MAX, A_LAT_MAX), j_box=(-8.0, 8.0))
        self.prev = None          # (lon, lat) of the last executed plan

    # ---- corridor ----
    def _corridor(self, scn, X0_lon, l0, t0, target):
        """Per-segment (s_lo, s_hi, l_lo, l_hi) boxes for one lane behaviour."""
        ego_s = X0_lon[0]
        cur = nearest_lane(l0)
        n_change = 0
        if abs(target - l0) > 0.3:
            n_change = int(np.ceil(T_LC * abs(target - l0) / LANE_WIDTH / H_SEG))
        s_lo, s_hi, l_lo, l_hi = [], [], [], []
        # alongside rule, identical to scenarios.build_homotopy: when the candidate
        # stays in the ego's lane, an obstacle that at t0 overlaps the ego
        # longitudinally but not laterally sets no upper bound this cycle
        skip = ({id(ob) for ob in scn.obstacles if S.alongside_at(ob, ego_s, l0, t0)}
                if target == cur else set())
        # while moving, the lane the ego still overlaps also constrains it
        # (scenarios.corridor_lane, the rule of the coupled and decoupled
        # planners); before 2026-11-26 an ego returning to its nearest lane from
        # l = -1.6 (target == cur) ignored the adjacent lane it still overlapped
        moving_lanes = {cur, target, S.corridor_lane(l0, target)}
        station0 = {id(ob): ob.state(t0)[0] for ob in scn.obstacles}   # once, not per sample
        # reachable station from t0 (incl. t0 itself); a segment's position control
        # points are non-decreasing (v >= 0), so the cap is the reach at the
        # segment START -- the first control point is the position there
        reach_t = np.r_[0.0, (np.arange(self.m.N) + 1) * self.m.dt]
        reach = np.r_[ego_s - 0.05, S.reach_max(X0_lon, self.m)]
        for i in range(self.n_seg):
            changing = i < n_change
            lanes = moving_lanes if changing else {target}
            if changing:
                l_lo.append(min(l0, target) - L_HALF_BOX); l_hi.append(max(l0, target) + L_HALF_BOX)
            else:
                l_lo.append(target - L_HALF_BOX); l_hi.append(target + L_HALF_BOX)
            lo, hi = ego_s - S_BEHIND_FREE, ego_s + S_AHEAD_FREE
            for t in np.linspace(t0 + i * H_SEG, t0 + (i + 1) * H_SEG, 11):
                for ob in scn.obstacles:
                    s_o, l_o, _ = S.ob_state(scn, ob, t)
                    if id(ob) in skip:
                        clearance = hold_width(ob)
                        if l_o - max(l0, target) >= clearance:
                            l_hi[-1] = min(l_hi[-1], l_o - clearance)
                            continue
                        if min(l0, target) - l_o >= clearance:
                            l_lo[-1] = max(l_lo[-1], l_o + clearance)
                            continue
                    closest = min(max(l_o, l_lo[-1]), l_hi[-1])
                    if not ob_in_lanes(ob, l_o, lanes) and not S.lateral_overlap(ob, l_o, closest):
                        continue
                    if station0[id(ob)] >= ego_s:
                        if id(ob) not in skip or S.lateral_overlap(ob, l_o, closest):
                            hi = min(hi, s_o - LON_MARGIN)
                    elif getattr(ob, "follows", True):
                        if id(ob) in skip and not S.lateral_overlap(ob, l_o, closest):
                            continue              # alongside, behind the ego's centre
                        # behind: only a follower sets a lower bound (same rule
                        # as the coupled corridor, scenarios.build_homotopy),
                        # capped for a follower in the ego's own lane at the
                        # station the ego can reach accelerating as hard as allowed
                        # (reach_max) -- pull away as far as possible. Before
                        # 2026-11-26 the cap was missing here, so a faster own-lane
                        # follower made every SSC candidate infeasible and SSC
                        # emergency-braked in front of it.
                        lb = s_o + LON_MARGIN
                        if ob_in_lanes(ob, l_o, {cur}):
                            lb = min(lb, float(np.interp(i * H_SEG, reach_t, reach)))
                        lo = max(lo, lb)
            s_lo.append(lo); s_hi.append(hi)
        return s_lo, s_hi, l_lo, l_hi

    def _candidate(self, scn, X0_lon, X0_lat, t0, target, v_ref):
        s_lo, s_hi, l_lo, l_hi = self._corridor(scn, X0_lon, X0_lat[0], t0, target)
        cs = self.qp_s.solve(X0_lon, s_lo, s_hi, v_ref)
        if cs is None:
            return None
        cl = self.qp_l.solve(X0_lat, l_lo, l_hi, target)
        if cl is None:
            return None
        lon, lat = self.qp_s.sample(cs), self.qp_l.sample(cl)
        if scn.obstacles and held_step_collides(scn.obstacles, t0, X0_lon, X0_lat, lon[0], lat[0], self.m.dt):
            return None
        # the same weights as the axis QPs and the coupled QP, incl. the jerk term
        # w_j = 0.1 (left out before 2026-11-27, so the behaviour choice did not use
        # the objective the QPs optimised; thirteenth code review). Jerk sampled on
        # the planner grid from the entry acceleration, as the coupled QP's U.
        dt = self.m.dt
        jerk_s = np.diff(np.r_[float(X0_lon[2]), lon[:, 2]]) / dt
        jerk_l = np.diff(np.r_[float(X0_lat[2]), lat[:, 2]]) / dt
        cost = (5.0 * np.sum((lon[:, 1] - v_ref) ** 2) + 4.0 * np.sum((lat[:, 0] - target) ** 2)
                + 0.1 * (np.sum(jerk_s ** 2) + np.sum(jerk_l ** 2)))
        return cost, lon, lat

    def _prev_still_safe(self, scn, t0, X0_lon, X0_lat):
        """The previous plan, shifted one cycle, if it continues from the CURRENT state and is still
        collision-free and keeps the planning margin to obstacles ahead in its lane. A plan from another state (e.g. the harness's warm-up call on this instance) is
        never continued: the simulator executes lon[0] as the next state."""
        if self.prev is None:
            return None
        return S.shifted_plan_if_safe(scn, t0, X0_lon, X0_lat, self.prev[0], self.prev[1],
                                      self.m.dt, self.m.N - 1)

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        v_ref = getattr(scn, "desired_speed", self.v_des)
        targets = S.candidate_lanes(scn, X0_lat[0])
        best = None
        for tgt in targets:
            r = self._candidate(scn, np.asarray(X0_lon, float), np.asarray(X0_lat, float), t0, tgt, v_ref)
            if r is not None and (best is None or r[0] < best[0]):
                best = r
        info = {"escaped": False, "escape_level": 0, "aeb": False}
        if best is not None:
            lon, lat = best[1], best[2]; info["status"] = "optimal"
        else:
            kept = self._prev_still_safe(scn, t0, np.asarray(X0_lon, float), np.asarray(X0_lat, float))
            if kept is not None:
                lon, lat = kept; info["status"] = "fallback_previous"
                if getattr(self, "_braking", False):
                    # replaying the previous fallback STOP is still that native
                    # emergency brake (it was aeb = False; fifteenth code review)
                    info.update(status="fallback_previous_stop", aeb=True)
            else:
                lon, lat = coupled_brake(self.m, X0_lon, X0_lat)
                info.update(status="fallback_stop", aeb=True)
        self.prev = (lon, lat)
        self._braking = bool(info.get("aeb"))
        info["latency_ms"] = (time.perf_counter() - t_start) * 1e3
        return lon, lat, info
