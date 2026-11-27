"""
SSC baseline: a reimplementation of the core of the spatio-temporal semantic
corridor planner of Ding, Zhang, Chen and Shen (IEEE RA-L 4(3), 2019) in this
simulator, for the TVT review's request for an integrated spatiotemporal baseline.

What is reproduced (the planner's core):
  * a corridor of axis-aligned (s, l) boxes, one per time segment of fixed
    duration H_SEG, each free of every predicted obstacle over the WHOLE segment;
  * piecewise Bezier trajectories (degree 5) in s and in l, optimized as two
    independent QPs (one per axis, as in SSC), with every position control point
    inside its box -- by the convex-hull property the continuous-time trajectory
    then stays inside the corridor -- and the velocity / acceleration / jerk
    control points inside the same comfort limits as the coupled planner;
  * C2 continuity between segments, the initial state as equality constraints;
  * one candidate per lane behaviour (keep lane, change lane when allowed), the
    lane-change corridor spanning both lanes during the change and only the target
    lane after it; the feasible candidate with the lowest cost is used.

What is NOT reproduced: the semantic elements beyond lanes and obstacles (traffic
rules, speed limits), the seed-and-inflate cube construction (with one-dimensional
lanes the obstacle-free interval that contains the ego is exactly what inflation
returns), variable cube durations, and the upstream behaviour planner (EUDM in the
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
acceleration is boxed at |a_l| <= 3 m/s^2 so that |a_s| + |a_l| <= 8 = A_BUDGET
holds without coupling the axes (SSC optimizes them separately).
"""
from __future__ import annotations

import time
from math import comb

import numpy as np
import clarabel
import scipy.sparse as sp

from common import LON_MARGIN, LON_HALF, LANE_WIDTH, collision, held_step_collides, hold_width
from coupled_planner import coupled_brake
import scenarios as S          # module access: the nuPlan harness rescales EGO_HALF_W
from scenarios import EGO_LANE, ADJ_LANE, _in_lane, ob_in_lanes, nearest_lane

DEG = 5                 # Bezier degree per segment
H_SEG = 0.4             # segment (cube) duration [s]; see ssc_compare.py for 0.2 / 1.0
T_LC = 3.0              # lane-change duration of the corridor [s]
L_HALF_BOX = 0.6        # lateral half-width of a lane box [m]
A_LAT_MAX = 3.0         # |a_l| box (|a_s| + |a_l| <= 8 without coupling)
S_AHEAD_FREE = 400.0    # finite "no obstacle" bounds (OSQP scaling)
S_BEHIND_FREE = 60.0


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
            i = min(int(t // h), n_seg - 1)
            tau = np.array([(t - i * h) / h])
            for order in range(4):
                for j in range(nc):
                    self.S[order][k, i * nc + j] = _bern_deriv(DEG, j, tau, order)[0] / h ** order
        Spos, Svel, Sacc, Sjerk = self.S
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
                    add(DEG / h * (e[c(j + 1)] - e[c(j)]), *v_box)
            for j in range(DEG - 1):
                if i == 0 and j == 0:
                    self.r_a0 = len(rows)        # equals the initial acceleration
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

    def solve(self, x0, box_lo, box_hi, ref, a_lo=None):
        """x0 = (pos, vel, acc); box_lo/hi per segment; ref = tracked value.
        Returns the control points or None (infeasible / not converged)."""
        nc = DEG + 1
        l, u = self.l0.copy(), self.u0.copy()
        for order, r in enumerate(self.r_init):
            l[r] = u[r] = x0[order]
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
        eq = np.isclose(lp, up_)
        A = self.A
        Aeq, beq = A[eq], up_[eq]
        Ain = sp.vstack([A[~eq], -A[~eq]]).tocsc(); bin_ = np.r_[up_[~eq], -lp[~eq]]
        Aall = sp.vstack([Aeq, Ain]).tocsc(); ball = np.r_[beq, bin_]
        cones = [clarabel.ZeroConeT(int(eq.sum())), clarabel.NonnegativeConeT(Ain.shape[0])]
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
        self.n_seg = int(round(N * dt / H_SEG))
        self.qp_s = _AxisBezierQP(self.n_seg, H_SEG, dt, N, ("v", 5.0), 0.1,
                                  v_box=(0.0, 33.33), a_box=(-5.0, 3.0), j_box=(-5.0, 5.0))
        self.qp_l = _AxisBezierQP(self.n_seg, H_SEG, dt, N, ("p", 4.0), 0.1,
                                  v_box=None, a_box=(-A_LAT_MAX, A_LAT_MAX), j_box=(-8.0, 8.0))
        self.prev = None          # (lon, lat) of the last executed plan

    # ---- corridor ----
    def _corridor(self, scn, X0_lon, l0, t0, target):
        """Per-segment (s_lo, s_hi, l_lo, l_hi) boxes for one lane behaviour."""
        ego_s = X0_lon[0]
        cur = EGO_LANE if abs(l0 - EGO_LANE) <= abs(l0 - ADJ_LANE) else ADJ_LANE
        n_change = 0
        if abs(target - l0) > 0.3:
            n_change = int(np.ceil(T_LC * abs(target - l0) / LANE_WIDTH / H_SEG))
        s_lo, s_hi, l_lo, l_hi = [], [], [], []
        # alongside rule, identical to scenarios.build_homotopy: when the candidate
        # stays in the ego's lane, an obstacle that at t0 overlaps the ego
        # longitudinally but not laterally sets no upper bound this cycle
        skip = set()
        if target == cur:
            for ob in scn.obstacles:
                if getattr(ob, "all_lanes", False):
                    continue
                s_o0, l_o0, _ = ob.state(t0)
                hw = getattr(ob, "half_w", None)
                hw = S.OBS_HALF_W if hw is None else hw
                if 0.0 <= s_o0 - ego_s < LON_HALF and abs(l_o0 - l0) >= S.EGO_HALF_W + hw:
                    skip.add(id(ob))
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
                    s_o, l_o, _ = ob.state(t)
                    if not ob_in_lanes(ob, l_o, lanes):
                        continue
                    if station0[id(ob)] >= ego_s:
                        closest = np.clip(l_o, min(l0, target), max(l0, target))
                        if id(ob) not in skip or S.lateral_overlap(ob, l_o, closest):
                            hi = min(hi, s_o - LON_MARGIN)
                    elif getattr(ob, "follows", True):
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
        cost = (5.0 * np.sum((lon[:, 1] - v_ref) ** 2) + 4.0 * np.sum((lat[:, 0] - target) ** 2))
        return cost, lon, lat

    def _prev_still_safe(self, scn, t0, X0_lon, X0_lat):
        """The previous plan, shifted one cycle, if it continues from the CURRENT state and is still
        collision-free and keeps the planning margin to obstacles ahead in its lane. A plan from another state (e.g. the harness's warm-up call on this instance) is
        never continued: the simulator executes lon[0] as the next state."""
        if self.prev is None:
            return None
        lon, lat = self.prev
        if not (np.allclose(lon[0], X0_lon, atol=1e-6, rtol=0) and np.allclose(lat[0], X0_lat, atol=1e-6, rtol=0)):
            return None
        lon = np.vstack([lon[1:], lon[-1:] + [lon[-1, 1] * self.m.dt, 0.0, 0.0]])
        lat = np.vstack([lat[1:], lat[-1:]])
        if held_step_collides(scn.obstacles, t0, X0_lon, X0_lat, lon[0], lat[0], self.m.dt):
            return None
        beside = {id(ob) for ob in scn.obstacles if S.alongside_at(ob, X0_lon[0], X0_lat[0], t0)}
        for k in range(self.m.N):
            t = t0 + (k + 1) * self.m.dt
            for ob in scn.obstacles:
                s_o, l_o, _ = ob.state(t)
                if getattr(ob, "all_lanes", False):
                    l_o = lat[k, 0]                  # a stop line spans every lane
                if collision(lon[k, 0], lat[k, 0], s_o + getattr(ob, 'sh', 0.), l_o,
                             lon=getattr(ob, 'hold_length', LON_HALF), lat=hold_width(ob)):
                    return None
                # same rule as AsyncCoupledHAE._prev_still_safe (2026-11-23): an
                # obstacle ahead in the ego's lane must keep the planning margin
                # (not on the extrapolated last row, which no corridor certified)
                ds = s_o - lon[k, 0]
                if (k < self.m.N - 1 and 0.0 <= ds < LON_MARGIN - 1e-2
                        and ob_in_lanes(ob, l_o, (nearest_lane(lat[k, 0]), lat[k, 0]))
                        and not (id(ob) in beside and not S.lateral_overlap(ob, l_o, lat[k, 0]))):
                    return None
        return lon, lat

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        v_ref = getattr(scn, "desired_speed", self.v_des)
        targets = [EGO_LANE, ADJ_LANE] if scn.allow_lane_change else \
            [EGO_LANE if abs(X0_lat[0] - EGO_LANE) <= abs(X0_lat[0] - ADJ_LANE) else ADJ_LANE]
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
            else:
                lon, lat = coupled_brake(self.m, X0_lon, X0_lat)
                info.update(status="fallback_stop", aeb=True)
        self.prev = (lon, lat)
        info["latency_ms"] = (time.perf_counter() - t_start) * 1e3
        return lon, lat, info
