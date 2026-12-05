"""
Coupled single-stage spatiotemporal planner (closed-loop).

Unlike the decoupled prototype in planners.py (separate longitudinal and lateral
QPs), this planner solves ONE quadratic program over a six-state, two-input
coupled model -- longitudinal [s,vs,as] and lateral [l,vl,al] sharing a single
decision vector, a single frozen Hessian, and a coupled acceleration-budget
constraint (regular octagon inscribed in the friction circle a_s^2 + a_l^2 <= A_max^2,
common.budget_norm <= A_max). It is the closed-loop realization of the kernel
verified open-loop in verify_skeleton.py.

The fixed dynamics skeleton is preserved: the QP is built once with cp.Parameter,
so every cycle (and every HAE recovery attempt) only updates the vectors q, l, u
and re-solves with the cached factorization. HAE recovery is injected, wherever
possible, through the linear cost term c_hae (L1) and through parameter-only
changes to bounds/reference (L3), leaving the Hessian byte-identical.

Interface matches the decoupled planners: plan() returns (lon_traj (N,3),
lat_traj (N,3), info), so benchmark.rollout / aggregate work unchanged.
"""

from __future__ import annotations

from functools import wraps

import os
import time
import numpy as np
import cvxpy as cp
import scipy.sparse as sp

from planner_variants import PlannerVariant
from common import TripleIntegrator, LON_MARGIN, A_BUDGET, OCT_T, budget_norm, budget_room  # noqa: F401 (LON_MARGIN: set_margin() in nuplan_replay.py writes it)
from scenarios import (build_homotopy, homotopy_builders,
                       nearest_lane, corridor_lane, lane_clear_dist, reach_max,
                       EGO_LANE, ADJ_LANE)
from planners import A_EMERGENCY, brake_primitive, coast_trajectory, first_jerk_bounds, lateral_stop_ramps, settle_or_brake

BIG = 1e4
ROLLOUT_TOL = 5e-3            # hard-row tolerance of a rolled-out (unconverged) plan
# A_BUDGET (common): radius of the friction circle; the shared budget is the regular
# octagon inscribed in it, common.budget_norm(a_s, a_l) <= A_BUDGET
WHEELBASE = 2.8                # bicycle replay wheelbase (m)
STEER_MAX = 0.52               # steering angle limit (~30 deg)
STEER_RATE_MAX = 0.6           # steering-rate limit (rad/s)
STEER_V_FLOOR = 5.0            # design speed floor for the linear steering caps
# Heading bound |v_l| <= HEADING_TAN * v_s on every predicted state (k >= 1):
# linear with constant coefficients, so the constraint matrix stays fixed. Without
# it the point-mass lateral axis could slide sideways at walking speed even with
# bounded lateral acceleration and jerk: on nuPlan the ego moved 2-3.5 m laterally
# at 0.75 m/s (found 2026-11-22). 0.3 ~ 17 deg.
HEADING_TAN = 0.3

# QP backend for the closed-loop planner: "direct" drives OSQP through its C API
# (sparse CSC assembled once, only q,l,u updated -> ~4x faster per solve); "cvxpy"
# uses the CVXPY/OSQP+SCS path. Both solve the identical QP (Section V-E).
QP_BACKEND = "direct"

# Exact (CVXPY/SCS) backstops are expensive to construct (~1 s canonicalization)
# but stateless between solves, so they are built once and shared across planner
# instances rather than rebuilt per rollout.
_BACKSTOP_CACHE = {}

# Exact solver for the fallback: "clarabel" (default; ~2.9x faster than SCS, no
# residual_violation) or "scs" (earlier results; verdicts differ on ~1.3% of calls).
# Read from the environment so spawned pool workers inherit it.
BACKSTOP_SOLVER = os.environ.get("HAE_BACKSTOP_SOLVER", "clarabel").lower()
if BACKSTOP_SOLVER not in ("scs", "clarabel"):
    raise ValueError(f"HAE_BACKSTOP_SOLVER must be 'scs' or 'clarabel', got {BACKSTOP_SOLVER!r}")


def steering_caps(x0_6, ref_v, jl_nominal, *, amin=None, j_max=None, dt=None, first_jerk_min=None):
    """Linearized steering caps used as QP bounds, not a steering-rate certificate.

    The horizon QP has fixed steering rows and executes only its first control
    before replanning. When longitudinal limits are supplied, use the lowest
    speed reachable during that first interval; later cycles recompute the caps
    from their new state. Static-envelope helpers retain the 5 m/s design cap.
    """
    speed = STEER_V_FLOOR
    if amin is not None:
        if j_max is None or dt is None:
            raise ValueError("j_max and dt are required with amin")
        x0 = np.asarray(x0_6, float)
        a0, v0 = float(x0[2]), max(0.0, float(x0[1]))
        a_floor = accel_floor(a0, min(0.0, float(amin)), j_max, dt, 2)[1]
        a1 = max(a0 + (-j_max if first_jerk_min is None else first_jerk_min) * dt, a_floor)
        jerk = (a1 - a0) / dt
        v1 = v0 + a0 * dt + 0.5 * jerk * dt ** 2
        speed = min(speed, v0, max(0.0, v1))
        if jerk > 0.0 and a0 < 0.0 < a1:
            t_min = -a0 / jerk
            if t_min < dt:
                speed = min(speed, max(0.0, v0 + a0 * t_min + 0.5 * jerk * t_min ** 2))
    alat_cap = speed ** 2 * np.tan(STEER_MAX) / WHEELBASE
    jlat_cap = min(float(jl_nominal), speed ** 2 * STEER_RATE_MAX / WHEELBASE)
    # The entry |a_l| above the cap is admitted by dynamic_bounds' decaying
    # envelope max(cap, |a_l0| - j * dt * k) (k = 0 holds the entry), not by raising
    # the cap: since the cap became constant (83704eb), max(cap, |a_l0|) here lifted
    # the bound to the entry value for the WHOLE horizon (entry 7 -> 7 at all 41
    # states).
    return float(alat_cap), float(jlat_cap)


REST_SPEED = 0.01          # [m/s, m/s^2] below this a speed or lateral state is at rest: the noise and vibration floor of a real vehicle
_STEERING_FRACTIONS = np.linspace(0., 1., 21)


def first_step_steering_ok(lon_start, lat_start, lon_end, lat_end, dt):
    """Check road-wheel angle/rate on the first constant-jerk step in local planar coordinates."""
    if max(abs(lat_start[1]), abs(lat_start[2]), abs(lat_end[1]), abs(lat_end[2])) < REST_SPEED:
        return True
    elapsed = dt * _STEERING_FRACTIONS
    jerk_s = (lon_end[2] - lon_start[2]) / dt
    jerk_l = (lat_end[2] - lat_start[2]) / dt
    speed_s = lon_start[1] + elapsed * (lon_start[2] + .5 * elapsed * jerk_s)
    speed_l = lat_start[1] + elapsed * (lat_start[2] + .5 * elapsed * jerk_l)
    accel_s = lon_start[2] + elapsed * jerk_s
    accel_l = lat_start[2] + elapsed * jerk_l
    speed_sq = speed_s**2 + speed_l**2
    if np.any(speed_sq <= REST_SPEED ** 2):
        return False
    cross = speed_s * accel_l - speed_l * accel_s
    curvature = cross / speed_sq**1.5
    curvature_rate = ((speed_s * jerk_l - speed_l * jerk_s) / speed_sq**1.5
                      - 3. * curvature * (speed_s * accel_s + speed_l * accel_l) / speed_sq)
    tangent = WHEELBASE * curvature
    return bool(np.all(np.abs(tangent) <= np.tan(STEER_MAX) + 1e-8)
                and np.all(np.abs(WHEELBASE * curvature_rate) <= STEER_RATE_MAX * (1. + tangent**2) + 1e-8))


def steering_checked(solve):
    @wraps(solve)
    def checked(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            for fraction in (1., .5, 0.):
                self._first_jlat_fraction = fraction
                states, status, _ = solve(self, *args, **kwargs)
                if states is None or first_step_steering_ok(states[:3, 0], states[3:, 0],
                                                            states[:3, 1], states[3:, 1], self.m.dt):
                    return states, status, time.perf_counter() - started
            self.obj_val = np.inf
            return None, "steering_violation", time.perf_counter() - started
        finally:
            self._first_jlat_fraction = 1.
    return checked


def accel_floor(a0, amin, j_max, dt, N):
    """(N,) longitudinal acceleration floor of steps 0..N-1: amin, relaxed to the
    jerk-limited recovery envelope a0 + j_max * k * dt where the current
    acceleration a0 is already below amin (after an L4 / emergency brake at
    -8 m/s^2). Before 2026-11-23 the floor was amin at every step INCLUDING the
    initial state, so a nominal (amin = -5) QP started during a brake was
    infeasible by construction: the brake could only be left once the ego had
    stopped (masked until then by accepting primal-infeasible iterates)."""
    return np.minimum(amin, float(a0) + j_max * dt * np.arange(N))


def accel_ceiling(a0, amax, j_max, dt, N):
    """(N,) upper counterpart of accel_floor: a_max, relaxed to a0 - j_max k dt
    where the current acceleration exceeds it (e.g. a measured x-acceleration in
    the bicycle replay). Before 2026-11-26 a_max bound the fixed initial state."""
    return np.maximum(amax, float(a0) - j_max * dt * np.arange(N))


def budget_cap(a0, al0, j_max, jl_max, dt, N, budget=None, offsets=0., lateral_cap=np.inf):
    """Relax only an over-budget entry, until a jerk-reachable recovery reaches the nominal radius."""
    budget = A_BUDGET if budget is None else budget
    offsets = np.broadcast_to(offsets, (N,))
    caps = np.full(N, float(budget))
    entry_norm = float(budget_norm(a0, al0 + offsets[0]))
    if entry_norm <= budget:
        return caps
    caps[0] = entry_norm
    lateral_limits = np.broadcast_to(lateral_cap, (N,))
    lateral = al0
    for step in range(1, N):
        longitudinal = max(0., abs(a0) - step * dt * j_max)
        target = np.clip(-offsets[step], -lateral_limits[step], lateral_limits[step])
        lateral += float(np.clip(target - lateral, -jl_max * dt, jl_max * dt))
        required = float(budget_norm(longitudinal, lateral + offsets[step]))
        if required <= budget:
            break
        caps[step] = required
    return caps


SOLVE_MARGIN = 0.05           # m/s^2: the QP's dynamic-limit rows are this much inside the true limits


def axis_lateral_box(a_lon_floor=5.0):
    """|a_l| box of the per-axis baselines (decoupled, SSC), whose longitudinal box is
    [-a_lon_floor, 3]: the largest lateral half-width whose corner with the longitudinal
    floor lies in the budget octagon (5.93), capped by the steering cap the coupled QP
    applies to |a_l| (5.11), so no planner has a larger lateral limit than HAE. It was 3
    (= 8 - 5) under the diamond budget."""
    return min(float(budget_room(a_lon_floor)), steering_caps(np.zeros(6), 0.0, 8.0)[0])


def dynamic_bounds(x0_6, amin, a_max, j_max, alat_cap, jlat_cap, dt, N1, margin=0.0, true=None, offsets=0.0):
    """(floor, ceiling, budget, lateral cap) per state k = 0..N1-1. With margin > 0
    the nominal limits are moved inward by margin for k >= 1, inside the same
    jerk-limited entry envelopes (still reachable from x0); k = 0 (the fixed entry
    state) keeps the true bounds. The QP is solved with the tightened rows and its
    plan is accepted against the TRUE rows to ROLLOUT_TOL: OSQP's converged
    iterates miss a bound by up to ~0.01-0.03 (its tolerance is relative to the
    ~240 m station rows), and before 2026-11-26 such plans -- every pull-away at
    a_max = 3 -- were rejected as infeasible."""
    a0, al0 = float(x0_6[2]), float(x0_6[5])
    k = np.arange(N1)
    floor = accel_floor(a0, amin + margin, j_max, dt, N1)
    ceil = accel_ceiling(a0, a_max - margin, j_max, dt, N1)
    lat = np.maximum(np.maximum(alat_cap - margin, 0.0), abs(al0) - jlat_cap * dt * k)
    budget = budget_cap(a0, al0, j_max, jlat_cap, dt, N1, A_BUDGET - margin, offsets, lat)
    if margin:
        # true: the caller's already computed true bounds (each solve computes
        # them for the acceptance check; recomputing them here was a third pass)
        if true is None:
            true = dynamic_bounds(x0_6, amin, a_max, j_max, alat_cap, jlat_cap, dt, N1, offsets=offsets)
        budget = np.minimum(budget, true[2])
        for tight, base in zip((floor, ceil, budget, lat), true):
            tight[0] = base[0]
    return floor, ceil, budget, lat


LAT_ROAD_LO, LAT_ROAD_HI = ADJ_LANE - 1.0, EGO_LANE + 1.0   # hard lateral road rows (m)
ENTRY_LAT_SCALE = 0.5         # fraction of the lateral caps the entry envelope assumes


def lateral_entry_rows(x0_6, lat_cap, jlat_cap, dt, N, floor=None, j_max=5.0, road=None):
    """Bounds of the lateral road rows (lo, hi) and the heading-row allowance
    (excess) for the predicted states k = 1..N, relaxed to what the entry state
    can recover -- the lateral counterpart of accel_floor / budget_cap.

    road: optional (lo, hi), each (N,), replacing the fixed [LAT_ROAD_LO, LAT_ROAD_HI]
    rows (set_centripetal takes them from a scenario's road_rows).

    The road rows |l| inside [LAT_ROAD_LO, LAT_ROAD_HI] and the heading rows
    |v_l| <= HEADING_TAN v_s bind every predicted state; an entry state moving
    outward near the road edge, or with a heading outside the cone, made the QP
    infeasible by construction (seen on the official nuPlan simulation, where a
    tracking controller, not the plan, sets the entry state: a tracker overshoot
    at a turn exit, l = 0.72 m moving out at 1.18 m/s, forced an L4 stop). Here the
    bounds are relaxed to the extremal recovery trajectory that brakes the lateral
    motion with ENTRY_LAT_SCALE of the lateral acceleration and jerk caps; with an
    admissible entry (every state of an executed plan) the rows are unchanged
    except where that envelope itself would leave them.

    The heading rows bind HEADING_TAN * v_s(k), and v_s may fall while the
    lateral speed is still being braked: a braking entry (a0 = -4 at 3 m/s) with
    lateral speed near the cone stayed infeasible when the allowance was taken
    against the entry speed. The allowance is therefore
    taken against the LOWEST longitudinal speed reachable at step k (braking with
    jerk j_max down to the acceleration floor `floor`, the solve's lower
    acceleration rows), for every entry."""
    x0 = np.asarray(x0_6, float)
    l0, ld0, ldd0, vs0 = float(x0[3]), float(x0[4]), float(x0[5]), max(0.0, float(x0[1]))
    A = ENTRY_LAT_SCALE * np.asarray(lat_cap, float) * np.ones(N + 1)
    J = ENTRY_LAT_SCALE * float(jlat_cap)

    def extremal(sign):
        l, v, a = l0, ld0, ldd0
        ls, vs = np.empty(N), np.empty(N)
        for k in range(N):
            j = float(np.clip((sign * A[k + 1] - a) / dt, -J, J))
            l += v * dt + 0.5 * a * dt ** 2 + j * dt ** 3 / 6.0
            v += a * dt + 0.5 * j * dt ** 2
            a += j * dt
            ls[k], vs[k] = l, v
        return ls, vs

    l_dn, v_dn = extremal(-1.0)
    l_up, v_up = extremal(+1.0)
    road_lo, road_hi = (LAT_ROAD_LO, LAT_ROAD_HI) if road is None else road
    hi = np.maximum(road_hi, l_dn + 1e-3)
    lo = np.minimum(road_lo, l_up - 1e-3)
    # lowest reachable longitudinal speed at the predicted states k = 1..N
    fl = np.full(N + 1, -5.0) if floor is None else np.asarray(floor, float) * np.ones(N + 1)
    a, v = float(x0[2]), vs0
    v_lo = np.empty(N)
    for k in range(N):
        a_next = max(fl[k + 1], a - j_max * dt)
        v = max(0.0, v + 0.5 * (a + a_next) * dt)
        a = a_next
        v_lo[k] = v
    v_ext = v_dn if ld0 > 0 else -v_up                # outward lateral speed while braking it
    need = np.maximum(v_ext, 0.0) - HEADING_TAN * v_lo
    excess = np.where(need > 0.0, need + 1e-3, 0.0)
    return lo, hi, excess


CENTRIPETAL_MAX = 6.0         # m/s^2: cap of |c_k| (below A_BUDGET, so the budget rows stay feasible)


def centripetal_offsets(scn, X0_lon, model):
    """(N+1,) centripetal lateral acceleration c_k = kappa(s_k) v_k^2 along the
    constant-speed extrapolation of the current state (s_k = s0 + v0 k dt, v_k = v0),
    for a scenario that provides `curvature` (signed reference-line curvature as a
    function of station, in the planner's lateral convention); zeros otherwise.

    The shared budget of eq. (coupledqp) bounds the Frenet accelerations; on a
    curved reference the vehicle's lateral acceleration is about l'' + kappa s'^2.
    Adding c_k to the lateral acceleration of the budget rows shifts only their
    bounds (the matrix is unchanged). The current speed is used for every step, so
    a plan that slows for the curve is held to the entry speed's centripetal demand
    (conservative); |c_k| is capped at CENTRIPETAL_MAX so that the rows stay
    feasible when the entry speed is too high for the curve (the desired speed's
    curvature limit is what slows the ego there)."""
    kappa = getattr(scn, "curvature", None)
    N, dt = model.N, model.dt
    if kappa is None:
        return np.zeros(N + 1)
    s0, v0 = float(X0_lon[0]), max(0.0, float(X0_lon[1]))
    stations = s0 + v0 * dt * np.arange(N + 1)
    c = np.asarray(kappa(stations), float) * v0 ** 2
    return np.clip(c, -CENTRIPETAL_MAX, CENTRIPETAL_MAX)


def set_centripetal(planner, scn, X0_lon):
    """Set the per-cycle scenario inputs of every QP the planner solves: the
    centripetal offsets and, if the scenario provides road_rows(X0_lon, model), the
    map-derived lateral road rows (None keeps the fixed rows)."""
    c = centripetal_offsets(scn, X0_lon, planner.m)
    rows_of = getattr(scn, "road_rows", None)
    rows = None if rows_of is None else rows_of(X0_lon, planner.m)
    shift_of = getattr(scn, "target_offsets", None)
    shift = None if shift_of is None else shift_of(X0_lon, planner.m)
    cap_of = getattr(scn, "accel_cap", None)
    cap = None if cap_of is None else cap_of(X0_lon, planner.m)
    safe_of = getattr(scn, "safe_rows", None)
    safe = rows
    if safe_of is not None:                      # lateral safe distance: the nominal QP only, like the accel cap
        safe = safe_of(X0_lon, planner.m, (np.full(planner.m.N, LAT_ROAD_LO), np.full(planner.m.N, LAT_ROAD_HI))
                       if rows is None else rows)
    nominal = getattr(planner, "qp_comfort", None)
    if nominal is not None:                      # the escape QP keeps its full authority
        base = nominal.__dict__.setdefault("_a_max_base", nominal.a_max)
        nominal.a_max = base if cap is None else min(base, cap)
        if getattr(nominal, "_bk", None) is not None:
            nominal._bk.a_max = nominal.a_max
    for qp, qp_rows in ((getattr(planner, "qp", None), rows), (getattr(planner, "qp_comfort", None), safe)):
        if qp is not None and hasattr(qp, "alat_offset"):
            qp.alat_offset = c
            qp.road_rows = qp_rows
            qp.target_offsets = shift


def road_clear(scn, t0, ego_s, ego_l, clear_lat, clear_range):
    """Clear-road test of the L1 watchdog: no obstacle ahead within clear_range
    that is laterally closer than clear_lat (stop lines block every lane)."""
    for ob in scn.obstacles:
        s_o, l_o, _ = ob.state(t0)
        if s_o < ego_s or s_o - ego_s > clear_range:
            continue
        if getattr(ob, "all_lanes", False) or abs(l_o - ego_l) < clear_lat:
            return False
    return True


def reference_increments(model, ref_rise):
    if ref_rise is None:
        return None
    if not np.isfinite(ref_rise) or ref_rise <= 0.:
        raise ValueError('ref_rise must be positive and finite')
    return float(ref_rise) * model.dt * np.arange(1, model.N + 1)


def tracking_speed(ref_v, entry_speed, increments, *, profile=None, profile_steps=None):
    requested = max(0., float(ref_v))
    if profile is not None:
        profile = np.asarray(profile, dtype=float)
        if (profile_steps is None or profile.shape != (profile_steps,) or not np.isfinite(profile).all()
                or np.any(profile < 0.) or not np.isclose(profile[0], requested, rtol=0., atol=1e-10)):
            raise ValueError('Invalid per-step tracking profile or initial target')
        requested = profile
    elif profile_steps is not None:
        requested = np.full(profile_steps, requested)
    return requested if increments is None else np.minimum(requested, max(0., float(entry_speed)) + increments)


def obj_constant(N, w_v, w_l, ref_v, l_target):
    """Constant part of the tracking cost sum_k w_v (v_k - v_ref)^2 + w_l (l_k - L)^2
    (k = 1..N, the predicted states) that the QP drops (it only changes q). Candidate lanes are ranked
    by objective value, so it must be added back: without it the l_target = -3.5 m
    candidate was credited N w_l L^2 = 1960 and won even on an empty road, i.e. the
    coupled planners changed lane without any reason (found 2026-11-25)."""
    lateral = w_l * float(np.sum(np.square(np.broadcast_to(l_target, (N,)))))     # l_target: scalar or (N,) per step
    if np.ndim(ref_v):
        return w_v * float(ref_v @ ref_v) + lateral
    return N * w_v * ref_v ** 2 + lateral


def lateral_targets(l_target, offsets, N):
    """(N,) lateral tracking targets: the lane target, plus the map-derived offsets for the ego's own lane only."""
    base = np.full(N, float(l_target))
    return base if offsets is None or abs(float(l_target)) > 1e-9 else base + np.asarray(offsets, float)


def make_qp(model, prepare_backstop=True, **kw):
    return (DirectCoupledOSQP(model, prepare_backstop=prepare_backstop, **kw) if QP_BACKEND == "direct"
            else CoupledQP(model, warm_exact=prepare_backstop, **kw))


class CoupledQP:
    """One coupled six-state QP, compiled once; only parameters change."""

    def __init__(self, model: TripleIntegrator, k_hard=10,
                 v_max=33.33, a_max=3.0, j_max=5.0, jl_max=8.0,
                 w_v=5.0, w_l=4.0, w_j=0.1, w_slack=2.0e3, warm_exact=False, *, ref_rise=None, profiled_tracking=False,
                 w_ld=0.0):
        self.m = model
        self._ref_increments = reference_increments(model, ref_rise)
        N = model.N
        self._profile_steps = N if profiled_tracking else None
        vector_target = ref_rise is not None or profiled_tracking
        self.N, self.k_hard = N, k_hard
        self.jl_nominal = jl_max
        self.j_max = j_max
        self.a_max = a_max
        self._w_v, self._w_l = w_v, w_l
        A1 = model.A; B1 = model.B
        self.A = sp.block_diag([A1, A1]).toarray()      # 6x6
        self.B = sp.block_diag([B1, B1]).toarray()      # 6x2

        self.X = cp.Variable((6, N + 1))
        self.U = cp.Variable((2, N))                    # [j_s, j_l]
        self.sig = cp.Variable(N - k_hard, nonneg=True)  # longitudinal soft slack

        # parameters (enter only q, l, u -- never the Hessian P)
        self.x0 = cp.Parameter(6)
        self.s_min = cp.Parameter(N)
        self.s_max = cp.Parameter(N)
        self.l_tgt = cp.Parameter(N)                    # lateral target per step
        self.ref_v = cp.Parameter(N, nonneg=True) if vector_target else cp.Parameter(nonneg=True)
        self.amin = cp.Parameter(N + 1, nonpos=True)
        self.amax = cp.Parameter(N + 1, nonneg=True)
        self.budget = cp.Parameter(N + 1, nonneg=True)
        self.alat_off = cp.Parameter(N + 1)             # centripetal offset of a_l (set_centripetal)
        self.alat_offset = np.zeros(N + 1)
        self.road_rows = None                            # (lo, hi) lateral road rows, None = fixed
        self.target_offsets = None                       # (N,) map-derived shift of the own-lane target, None = none
        self.c_hae = cp.Parameter(N)                    # HAE linear cost on station
        self.alat_abs_max = cp.Parameter(N + 1, nonneg=True)    # steering-angle feasibility cap per state
        self.s_min_tail = cp.Parameter(max(N - k_hard, 1))      # whole-horizon lower bound on the soft tail
        self.jl_abs_max = cp.Parameter(nonneg=True)      # steering-rate feasibility cap
        self.first_jl_max = cp.Parameter(nonneg=True)
        self.first_js_min = cp.Parameter(nonpos=True)
        self.first_js_max = cp.Parameter()
        self.lat_lo = cp.Parameter(N)                    # lateral road rows (lateral_entry_rows)
        self.lat_hi = cp.Parameter(N)
        self.head_ex = cp.Parameter(N, nonneg=True)      # heading-row allowance from the entry

        # speed limits on the PREDICTED states: X[1, 0] is the fixed entry, which a
        # plan accepted to ROLLOUT_TOL can leave at v = -3e-3; binding it made the
        # next QP infeasible by construction. The speed
        # rows are NOT solved tightened like the accel rows (SOLVE_MARGIN): v >= eps
        # would forbid standing still, so the entry relaxation is the fix.
        cons = [self.X[:, 0] == self.x0, self.X[1, 1:] >= 0., self.X[1, 1:] <= v_max,
            self.X[2] >= self.amin, self.X[2] <= self.amax,
            cp.abs(self.X[5]) <= self.alat_abs_max,
            # shared budget: regular octagon inscribed in the friction circle
            # on the true lateral acceleration a_l + kappa v^2 (centripetal_offsets)
            cp.abs(self.X[2]) + OCT_T * cp.abs(self.X[5] + self.alat_off) <= self.budget,
            OCT_T * cp.abs(self.X[2]) + cp.abs(self.X[5] + self.alat_off) <= self.budget]
        cons.append(cp.abs(self.U[1, 0]) <= self.first_jl_max)
        cost = 0
        for k in range(N):
            # DPP-safe tracking: square(var) - 2*param*var (drop param^2 constant).
            # On the PREDICTED states X[:, 1..N], like the corridor rows: before
            # 2026-11-27 the fixed X[:, 0] was penalized and X[:, N] untracked
            # (the last jerk was free of any tracking term).
            target_v = self.ref_v[k] if vector_target else self.ref_v
            cost += self.w(w_v) * (cp.square(self.X[1, k + 1]) - 2 * target_v * self.X[1, k + 1])
            cost += w_l * (cp.square(self.X[3, k + 1]) - 2 * self.l_tgt[k] * self.X[3, k + 1])
            cost += w_j * cp.sum_squares(self.U[:, k])
            if w_ld:
                cost += w_ld * cp.square(self.X[4, k + 1])
            cons += [self.X[:, k + 1] == self.A @ self.X[:, k] + self.B @ self.U[:, k]]
            cons += [self.U[0, k] <= (self.first_js_max if k == 0 else j_max),
                     self.U[0, k] >= (self.first_js_min if k == 0 else -j_max)]
            cons += [self.U[1, k] <= self.jl_abs_max,
                     self.U[1, k] >= -self.jl_abs_max]                  # lat. jerk / steer rate
            # longitudinal corridor: hard near-horizon, soft far-horizon
            kk = k                                       # X[:,k+1] is the predicted state
            if kk < k_hard:
                cons += [self.X[0, k + 1] >= self.s_min[kk],
                         self.X[0, k + 1] <= self.s_max[kk]]
            else:
                j = kk - k_hard
                cost += w_slack * self.sig[j]
                cons += [self.X[0, k + 1] >= self.s_min[kk] - self.sig[j],
                         self.X[0, k + 1] <= self.s_max[kk] + self.sig[j],
                         self.X[0, k + 1] >= self.s_min_tail[j]]     # Homotopy.s_lb_hard
            # keep lateral on the road (wide hard bound)
            # (bounds relaxed to the entry's recovery envelope: lateral_entry_rows)
            cons += [self.X[3, k + 1] >= self.lat_lo[k],
                     self.X[3, k + 1] <= self.lat_hi[k]]
            # heading bound (no sideways sliding at low speed)
            cons += [self.X[4, k + 1] <= HEADING_TAN * self.X[1, k + 1] + self.head_ex[k],
                     -self.X[4, k + 1] <= HEADING_TAN * self.X[1, k + 1] + self.head_ex[k]]
        cost += self.c_hae @ self.X[0, 1:N + 1]          # HAE linear-cost injection (predicted states)

        self.prob = cp.Problem(cp.Minimize(cost), cons)
        assert self.prob.is_dpp(), "coupled QP must be DPP for parameter reuse"
        # The exact solver gets its OWN Problem over the same variables, parameters
        # and constraints: CVXPY keeps one compiled chain per problem, so switching
        # one problem between OSQP and Clarabel re-canonicalized on every switch
        # (~0.2 s each way, inside the cycle).
        self.prob_exact = cp.Problem(cp.Minimize(cost), cons)
        self.osqp_max_iter = 6000
        if warm_exact:
            # the planner's OWN QP on the cvxpy backend: compile the exact chain now,
            # not in the first planning cycle that needs it
            free = np.full(N, 1e4)
            self.solve(np.array([0., 10., 0., 0., 0., 0.]), -free, free, 0., 10., exact_only=True)

    @staticmethod
    def w(x):
        return x

    def _obj_const(self):
        """The tracking constant N (w_v v_ref^2 + w_l l_target^2) dropped from the
        DPP cost. It differs between candidate lanes (l_target 0 vs -3.5), so the
        objectives of different candidates are comparable only with it added back
        (see DirectCoupledOSQP.obj_constant)."""
        return obj_constant(self.N, self._w_v, self._w_l,
                            self.ref_v.value, self.l_tgt.value)

    def _rollout_solution(self, s_lb, s_ub):
        """Replace the solver's states by its clipped jerks rolled out from x0
        through the model (and recompute the corridor slacks), as the direct
        backend does for unconverged iterates: the executed state then follows
        the dynamics from the true current state. Before 2026-11-26 the raw
        SCS/OSQP iterate was executed with x0 and dynamics rows loose by 1e-2."""
        U, X = self.U.value, self.X.value
        if U is None or X is None or not (np.all(np.isfinite(U)) and np.all(np.isfinite(X))):
            return None
        U = np.array(U, float)
        U[0, 1:] = np.clip(U[0, 1:], -self.j_max, self.j_max)
        U[0, 0] = np.clip(U[0, 0], self.first_js_min.value, self.first_js_max.value)
        jl = float(self.jl_abs_max.value)
        U[1] = np.clip(U[1], -jl, jl)
        U[1, 0] = np.clip(U[1, 0], -self.first_jl_max.value, self.first_jl_max.value)
        Xr = np.zeros_like(X)
        Xr[:, 0] = self.x0.value
        for k in range(self.N):
            Xr[:, k + 1] = self.A @ Xr[:, k] + self.B @ U[:, k]
        self.U.value, self.X.value = U, Xr
        if self.N > self.k_hard:
            s = Xr[0, self.k_hard + 1:]
            self.sig.value = np.maximum(0.0, np.maximum(np.asarray(s_lb)[self.k_hard:] - s,
                                                        s - np.asarray(s_ub)[self.k_hard:]))
        return Xr

    def _set_bounds(self, bounds):
        self.amin.value, self.amax.value, self.budget.value, self.alat_abs_max.value = bounds

    def _residual_ok(self, X, s_lb, s_ub):
        if X is None:
            return False
        X = self._rollout_solution(s_lb, s_ub)
        if X is None:
            return False
        # every constraint on the rolled-out plan against the TRUE limits (the
        # solve used rows tightened by SOLVE_MARGIN), not only the hard corridor
        self._set_bounds(self._bounds_true)
        try:
            viol = max(float(np.max(c.violation())) for c in self.prob.constraints)
        except (ValueError, TypeError):
            return False
        finally:
            self._set_bounds(self._bounds_tight)
        if not np.isfinite(viol) or viol > ROLLOUT_TOL:
            return False
        if self.k_hard == 0:                    # all-soft variant: nothing hard to check
            return True
        s = X[0, 1:self.k_hard + 1]
        viol = max(float(np.max(s - np.asarray(s_ub)[:self.k_hard])),
                   float(np.max(np.asarray(s_lb)[:self.k_hard] - s)))
        return np.isfinite(viol) and viol <= 5e-3

    @steering_checked
    def solve(self, x0_6, s_lb, s_ub, l_target, ref_v,
              amin=-5.0, c_hae=None, s_lb_hard=None, backstop=True, exact_only=False, *, sharp_braking=False, speed_profile=None):
        """OSQP first (unless exact_only), then the exact solver (unless
        backstop=False: the async primary, which must never block)."""
        N = self.N
        x0_6 = np.asarray(x0_6, float)
        # Finite corridor bounds: the BIG=1e4 sentinels wreck OSQP's scaling and
        # cause spurious infeasibility. Clip them to a finite window around the ego;
        # genuine (finite) obstacle bounds are untouched.
        s_lb = np.maximum(np.asarray(s_lb, float), x0_6[0] - 80.0)
        s_ub = np.minimum(np.asarray(s_ub, float), x0_6[0] + 240.0)
        tail = hard_tail(s_lb_hard, x0_6[0], self.k_hard, N)
        self.s_min_tail.value = tail if tail.size else np.full(1, x0_6[0] - 80.0)
        self.x0.value = x0_6
        self.s_min.value = s_lb
        self.s_max.value = s_ub
        self.l_tgt.value = lateral_targets(l_target, self.target_offsets, N)
        self.ref_v.value = tracking_speed(ref_v, x0_6[1], self._ref_increments, profile=speed_profile, profile_steps=self._profile_steps)
        self.c_hae.value = np.zeros(N) if c_hae is None else np.asarray(c_hae, float)
        amin = min(0.0, float(amin))
        lower, upper = first_jerk_bounds(x0_6[2], self.m.dt, self.j_max, sharp_braking)
        self.first_js_min.value, self.first_js_max.value = lower, upper
        emergency_min = lower if sharp_braking else None
        if lower > upper:
            self.obj_val = np.inf
            return None, 'infeasible_fast', 0.
        alat_cap, jlat_cap = steering_caps(
            x0_6, ref_v, self.jl_nominal, amin=amin,
            j_max=self.j_max, dt=self.m.dt, first_jerk_min=emergency_min)
        self.jl_abs_max.value = jlat_cap
        self.first_jl_max.value = jlat_cap * self._first_jlat_fraction
        args = (x0_6, amin, self.a_max, self.j_max, alat_cap, jlat_cap, self.m.dt, N + 1)
        self.alat_off.value = np.asarray(self.alat_offset, float)
        self._bounds_true = dynamic_bounds(*args, offsets=self.alat_offset)
        self._bounds_tight = dynamic_bounds(*args, margin=SOLVE_MARGIN, true=self._bounds_true, offsets=self.alat_offset)
        self._set_bounds(self._bounds_tight)
        self.lat_lo.value, self.lat_hi.value, self.head_ex.value = lateral_entry_rows(
            x0_6, self._bounds_true[3], jlat_cap, self.m.dt, N,
            floor=self._bounds_true[0], j_max=self.j_max, road=self.road_rows)

        t0 = time.perf_counter()
        if not exact_only:
            if corridor_unreachable(self.m, x0_6, self._bounds_true, self.j_max, s_lb, s_ub, tail, self.k_hard,
                                    first_jerk_min=emergency_min):
                self.obj_val = np.inf
                return None, "infeasible_fast", time.perf_counter() - t0
            # First-order OSQP: fast path, with tight infeasibility tolerances so it
            # is reluctant to declare a false-infeasible, and accept-by-residual
            # (trust the validated trajectory, not the status flag).
            try:
                self.prob.solve(solver=cp.OSQP, warm_start=True,
                                eps_abs=5e-4, eps_rel=5e-4, max_iter=self.osqp_max_iter, polish=True,
                                eps_prim_inf=1e-8, eps_dual_inf=1e-8)
            except cp.error.SolverError:
                # no solution from this solve: the variables still hold the
                # previous solve's values (this problem is cached and shared across
                # planners, windows and episodes), which must not be rolled out as
                # this cycle's plan (before 2026-11-26 they were)
                self.X.value = None; self.U.value = None
            if self._residual_ok(self.X.value, s_lb, s_ub):
                self.obj_val = float(self.prob.objective.value) + self._obj_const()   # of the rolled-out plan
                return self.X.value, "optimal", time.perf_counter() - t0
            if not backstop:
                self.obj_val = np.inf
                return None, "infeasible_fast", time.perf_counter() - t0
        # Fallback to the exact (SCS) solver: OSQP can mis-flag this larger coupled
        # QP as infeasible at states an exact solver handles. Only after SCS also
        # fails do we treat the cycle as genuinely infeasible.
        try:
            if BACKSTOP_SOLVER == "clarabel":
                self.prob_exact.solve(solver=cp.CLARABEL)
            else:
                self.prob_exact.solve(solver=cp.SCS, eps=1e-4, max_iters=20000)
        except cp.error.SolverError:
            self.obj_val = np.inf
            return None, "solver_error", time.perf_counter() - t0
        dt = time.perf_counter() - t0
        if self._residual_ok(self.X.value, s_lb, s_ub):
            self.obj_val = float(self.prob.objective.value) + self._obj_const()   # of the rolled-out plan
            return self.X.value, f"optimal_{BACKSTOP_SOLVER}", dt     # optimal_scs / optimal_clarabel
        self.obj_val = np.inf
        status = self.prob_exact.status
        return None, ("residual_violation" if status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) else status), dt


class DirectCoupledOSQP:
    """Same coupled QP as CoupledQP, but driven through OSQP's C API directly:
    the sparse CSC matrices are assembled once and only q,l,u change each cycle
    via osqp.update (cached factorization). The CVXPY/SCS path is kept as a lazy
    exact backstop for the rare states OSQP mis-flags, so success matches CoupledQP
    while the fast path runs ~4x quicker. Drop-in for CoupledQP (same solve())."""

    OSQP_INF = 1e30

    def __init__(self, model, k_hard=10, v_max=33.33, a_max=3.0,
                 j_max=5.0, jl_max=8.0, w_v=5.0, w_l=4.0, w_j=0.1, w_slack=2.0e3, *, solver=None,
                 prepare_backstop=True, ref_rise=None, profiled_tracking=False, w_ld=0.0):
        import osqp
        self.m = model
        self._ref_increments = reference_increments(model, ref_rise)
        N = model.N
        self._profile_steps = N if profiled_tracking else None
        self.N, self.k_hard = N, k_hard
        self.w_v, self.w_l, self.w_slack = w_v, w_l, w_slack
        self.jl_nominal = jl_max
        self.j_max = j_max
        self.a_max = a_max
        self._bk = None                       # CVXPY backstop, attached on first use
        self._bk_kw = dict(k_hard=k_hard, v_max=v_max, a_max=a_max, j_max=j_max,
                           jl_max=jl_max, w_v=w_v, w_l=w_l, w_j=w_j, w_slack=w_slack, ref_rise=ref_rise,
                           profiled_tracking=profiled_tracking, w_ld=w_ld)
        if prepare_backstop:                  # build + compile now, outside any cycle
            self._backstop_problem()          # (not for a QP that never uses it)
        self.obj_val = np.inf
        Ad = sp.block_diag([model.A, model.A]).toarray()
        Bd = sp.block_diag([model.B, model.B]).toarray()
        self.Ad, self.Bd = Ad, Bd
        M = N - k_hard
        nz = 6 * (N + 1) + 2 * N + M
        self.M = M
        xi = lambda k: 6 * k
        ui = lambda k: 6 * (N + 1) + 2 * k
        si = lambda j: 6 * (N + 1) + 2 * N + j
        kk = np.arange(1, N + 1)              # predicted states X[:, 1..N] (as CoupledQP)
        self.iq_s, self.iq_v, self.iq_l = 6 * kk, 6 * kk + 1, 6 * kk + 3
        self.iq_sig = (si(0) + np.arange(M)) if M > 0 else np.array([], int)

        Pd = np.zeros(nz)
        for k in range(N):
            Pd[xi(k + 1) + 1] = 2 * w_v; Pd[xi(k + 1) + 3] = 2 * w_l; Pd[xi(k + 1) + 4] = 2 * w_ld
            Pd[ui(k) + 0] = 2 * w_j; Pd[ui(k) + 1] = 2 * w_j
        P = sp.diags(Pd).tocsc()
        self.Pd = Pd                          # diagonal Hessian (objective evaluation)
        self.q = np.zeros(nz)

        rows, cols, vals, lo, up = [], [], [], [], []
        r = 0

        def add(coeffs, l, u):
            nonlocal r
            for c, v in coeffs:
                rows.append(r); cols.append(c); vals.append(v)
            lo.append(l); up.append(u); r += 1

        self.r_init = r
        for d in range(6):
            add([(xi(0) + d, 1.0)], 0.0, 0.0)
        for k in range(N):
            for d in range(6):
                co = [(xi(k + 1) + d, 1.0)]
                co += [(xi(k) + dd, -Ad[d, dd]) for dd in range(6) if Ad[d, dd]]
                co += [(ui(k) + dd, -Bd[d, dd]) for dd in range(2) if Bd[d, dd]]
                add(co, 0.0, 0.0)
        self.r_accel = []
        self.r_budget = []                    # 8 octagon rows per step (budget_norm <= budget)
        self.budget_lcoef = []                # each budget row's coefficient on a_l (centripetal shift)
        self.alat_offset = np.zeros(N + 1)    # centripetal offset per state (set_centripetal)
        self.road_rows = None                 # (lo, hi) lateral road rows, None = fixed
        self.target_offsets = None            # (N,) map-derived shift of the own-lane target, None = none
        self.r_lat_accel = []
        self.r_lat_jerk = []
        self.r_speed0 = r                     # k = 0 speed row (relaxed to the entry, solve())
        self.r_lat_pos, self.r_head_p, self.r_head_n = [], [], []
        self.v_max = v_max
        for k in range(N + 1):
            add([(xi(k) + 1, 1.0)], 0.0, v_max)
            self.r_accel.append(r); add([(xi(k) + 2, 1.0)], -5.0, a_max)
            self.r_lat_accel.append(r); add([(xi(k) + 5, 1.0)], -A_BUDGET, A_BUDGET)
            self.r_budget += list(range(r, r + 8))
            for sa in (1.0, -1.0):
                for sl in (1.0, -1.0):
                    add([(xi(k) + 2, sa), (xi(k) + 5, OCT_T * sl)], -np.inf, A_BUDGET)
                    add([(xi(k) + 2, OCT_T * sa), (xi(k) + 5, sl)], -np.inf, A_BUDGET)
                    self.budget_lcoef += [OCT_T * sl, sl]
            if k == N:
                break
            if k == 0:
                self.r_first_lon_jerk = r
            add([(ui(k) + 0, 1.0)], -j_max, j_max)
            self.r_lat_jerk.append(r); add([(ui(k) + 1, 1.0)], -jl_max, jl_max)
            self.r_lat_pos.append(r); add([(xi(k + 1) + 3, 1.0)], LAT_ROAD_LO, LAT_ROAD_HI)
            # heading bound |v_l| <= HEADING_TAN * v_s (constant coefficients; the
            # upper bound carries the entry allowance of lateral_entry_rows)
            self.r_head_p.append(r); add([(xi(k + 1) + 4, 1.0), (xi(k + 1) + 1, -HEADING_TAN)], -np.inf, 0.0)
            self.r_head_n.append(r); add([(xi(k + 1) + 4, -1.0), (xi(k + 1) + 1, -HEADING_TAN)], -np.inf, 0.0)
        self.r_hard, self.r_lo, self.r_hi = [], [], []
        for k in range(N):
            if k < k_hard:
                self.r_hard.append(r); add([(xi(k + 1) + 0, 1.0)], 0.0, 0.0)
            else:
                j = k - k_hard
                self.r_lo.append(r); add([(xi(k + 1) + 0, 1.0), (si(j), 1.0)], 0.0, np.inf)
                self.r_hi.append(r); add([(xi(k + 1) + 0, 1.0), (si(j), -1.0)], -np.inf, 0.0)
        for j in range(M):
            add([(si(j), 1.0)], 0.0, np.inf)
        # whole-horizon lower bound on the soft tail (Homotopy.s_lb_hard)
        self.r_tail = []
        for k in range(k_hard, N):
            self.r_tail.append(r); add([(xi(k + 1) + 0, 1.0)], -np.inf, np.inf)

        self.A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nz))
        self.l, self.u = np.array(lo), np.array(up)
        # OSQP uses 1e30 as infinity; np.inf fails osqp.update's data validation.
        self.l[np.isneginf(self.l)] = -self.OSQP_INF
        self.u[np.isposinf(self.u)] = self.OSQP_INF
        self.r_accel = np.array(self.r_accel, int)
        self.r_budget = np.array(self.r_budget, int)
        self.budget_lcoef = np.array(self.budget_lcoef, float)
        self.r_lat_accel = np.array(self.r_lat_accel, int)
        self.r_lat_jerk = np.array(self.r_lat_jerk, int)
        self.r_lat_pos = np.array(self.r_lat_pos, int)
        self.r_head_p = np.array(self.r_head_p, int); self.r_head_n = np.array(self.r_head_n, int)
        self.r_hard = np.array(self.r_hard, int)
        self.r_lo = np.array(self.r_lo, int); self.r_hi = np.array(self.r_hi, int)
        self.r_tail = np.array(self.r_tail, int)
        self._ws = None                       # last converged (x, y) for warm starts
        # Optional per-cycle OSQP iteration budget (opt-in, HAE-async's primary loop:
        # CoupledAsyncHAE.CYCLE_ITERS). None: no budget, every solve runs to its cap.
        self.iter_budget = None
        self.max_iter = 6000                  # the configured cap (set_max_iter)
        self._max_iter_now = 6000             # the cap OSQP currently has
        # a solve this cycle was refused or cut short by the budget (the caller resets
        # it per cycle): a failure may then be the budget's, not infeasibility
        self.budget_hit = False
        self.prob = osqp.OSQP() if solver is None else solver
        self.prob.setup(P, self.q, self.A, self.l, self.u, verbose=False,
                        eps_abs=5e-4, eps_rel=5e-4, max_iter=6000, polish=True,
                        eps_prim_inf=1e-8, eps_dual_inf=1e-8, warm_start=True)

    def set_max_iter(self, n):
        """The configured OSQP iteration cap of every solve."""
        self.max_iter = self._max_iter_now = int(n)
        self.prob.update_settings(max_iter=self.max_iter)

    def _rollout(self, xr, x0_6, s_lb, s_ub):
        """The iterate's jerk sequence (clipped to its bounds) propagated from x0
        through the discrete model, with the corridor slacks recomputed."""
        N, kh = self.N, self.k_hard
        z = xr.copy()
        u0 = 6 * (N + 1)
        U = z[u0:u0 + 2 * N].reshape(N, 2)
        U[1:, 0] = np.clip(U[1:, 0], -self.j_max, self.j_max)
        U[0, 0] = np.clip(U[0, 0], self.l[self.r_first_lon_jerk], self.u[self.r_first_lon_jerk])
        U[:, 1] = np.clip(U[:, 1], self.l[self.r_lat_jerk], self.u[self.r_lat_jerk])
        x = np.asarray(x0_6, float).copy()
        z[0:6] = x
        for k in range(N):
            x = self.Ad @ x + self.Bd @ U[k]
            z[6 * (k + 1):6 * (k + 2)] = x
        z[u0:u0 + 2 * N] = U.ravel()
        if self.M:
            s = z[6 * (kh + 1):6 * (N + 1):6]
            z[u0 + 2 * N:] = np.maximum(0.0, np.maximum(np.asarray(s_lb)[kh:N] - s,
                                                        s - np.asarray(s_ub)[kh:N]))
        return z

    def _apply_rows(self, l, u, bounds):
        floor, ceil, budget, lat = bounds
        l[self.r_accel] = floor; u[self.r_accel] = ceil
        # budget rows on the true lateral acceleration a_l + c_k: a bound shift only
        u[self.r_budget] = np.repeat(budget, 8) - self.budget_lcoef * np.repeat(self.alat_offset, 8)
        l[self.r_lat_accel] = -lat; u[self.r_lat_accel] = lat

    def _residual_ok(self, X, s_lb, s_ub, xr=None):
        """Check the hard corridor and every constraint row of a supplied rollout."""
        if X is None:
            return False
        if xr is not None:
            # xr is the rolled-out plan (exact x0 and dynamics), so a remaining
            # violation of a speed / accel / budget / heading / jerk row is real:
            # the same 5e-3 as the corridor test. Before 2026-11-26 RESID_TOL = 0.2
            # (+1e-3|r|) let rolled-out plans reverse at -0.2 m/s or exceed the
            # budget by 0.2 (18 of 280 rolled-out iterates in 16 async episodes)
            r = self.A @ xr
            tol = ROLLOUT_TOL
            # against the TRUE dynamic limits (the solve used rows tightened by
            # SOLVE_MARGIN, so a converged iterate's error stays inside them)
            lo, hi = self.l.copy(), self.u.copy()
            if getattr(self, "_true_rows", None) is not None:
                self._apply_rows(lo, hi, self._true_rows)
            bad = (r < lo - tol) | (r > hi + tol)
            bad[self.r_lo] = False; bad[self.r_hi] = False   # soft (slacked) corridor
            if bad.any():
                return False
        if self.k_hard == 0:
            return True
        s = X[0, 1:self.k_hard + 1]
        viol = max(float(np.max(s - np.asarray(s_ub)[:self.k_hard])),
                   float(np.max(np.asarray(s_lb)[:self.k_hard] - s)))
        return np.isfinite(viol) and viol <= 5e-3

    def _solve_once(self, x0_6, s_lb, s_ub, l_target, ref_v, amin=-5.0, c_hae=None,
              backstop=True, s_lb_hard=None, *, sharp_braking=False, speed_profile=None):
        """Fast OSQP solve. With backstop=True (the HAE-Sync default) an
        uncertifiable cycle falls to the exact CVXPY/SCS solve; with
        backstop=False (the asynchronous primary loop) it returns None instead,
        so the slow exact solve never sits on the control loop."""
        N, kh = self.N, self.k_hard
        x0_6 = np.asarray(x0_6, float)
        s_lb = np.maximum(np.asarray(s_lb, float), x0_6[0] - 80.0)
        s_ub = np.minimum(np.asarray(s_ub, float), x0_6[0] + 240.0)
        c_hae = np.zeros(N) if c_hae is None else np.asarray(c_hae, float)
        ref_v = max(0.0, float(ref_v)); amin = min(0.0, float(amin))
        t0 = time.perf_counter()
        q = self.q; q.fill(0.0)
        target_v = tracking_speed(ref_v, x0_6[1], self._ref_increments, profile=speed_profile, profile_steps=self._profile_steps)
        q[self.iq_v] = -2 * self.w_v * target_v
        targets = lateral_targets(l_target, self.target_offsets, N)
        q[self.iq_l] = -2 * self.w_l * targets
        q[self.iq_s] = c_hae
        if self.M:
            q[self.iq_sig] = self.w_slack
        l, u = self.l, self.u
        l[self.r_init:self.r_init + 6] = x0_6; u[self.r_init:self.r_init + 6] = x0_6
        # the fixed entry speed may be the -3e-3 an accepted plan left (0 <= v at k = 0 made the next QP infeasible by construction)
        l[self.r_speed0] = min(0.0, float(x0_6[1])); u[self.r_speed0] = max(self.v_max, float(x0_6[1]))
        lower, upper = first_jerk_bounds(x0_6[2], self.m.dt, self.j_max, sharp_braking)
        l[self.r_first_lon_jerk], u[self.r_first_lon_jerk] = lower, upper
        emergency_min = lower if sharp_braking else None
        alat_cap, jlat_cap = steering_caps(
            x0_6, ref_v, self.jl_nominal, amin=amin, j_max=self.j_max, dt=self.m.dt, first_jerk_min=emergency_min)
        l[self.r_lat_jerk] = -jlat_cap; u[self.r_lat_jerk] = jlat_cap
        first_cap = self._first_jlat_fraction * jlat_cap
        l[self.r_lat_jerk[0]], u[self.r_lat_jerk[0]] = -first_cap, first_cap
        args = (x0_6, amin, self.a_max, self.j_max, alat_cap, jlat_cap, self.m.dt, N + 1)
        self._true_rows = dynamic_bounds(*args, offsets=self.alat_offset)
        self._apply_rows(l, u, dynamic_bounds(*args, margin=SOLVE_MARGIN, true=self._true_rows, offsets=self.alat_offset))
        lat_lo, lat_hi, head_ex = lateral_entry_rows(x0_6, self._true_rows[3], jlat_cap, self.m.dt, N,
                                                     floor=self._true_rows[0], j_max=self.j_max, road=self.road_rows)
        l[self.r_lat_pos] = lat_lo; u[self.r_lat_pos] = lat_hi
        u[self.r_head_p] = head_ex; u[self.r_head_n] = head_ex
        if kh:
            l[self.r_hard] = s_lb[:kh]; u[self.r_hard] = s_ub[:kh]
        l[self.r_lo] = s_lb[kh:N]; u[self.r_hi] = s_ub[kh:N]
        if self.r_tail.size:
            l[self.r_tail] = hard_tail(s_lb_hard, x0_6[0], kh, N)
        # An inverted hard corridor (s_lb > s_ub) is infeasible for every solver:
        # the exact backstop has the same hard rows. Before 2026-11-26 it was still
        # handed to the backstop (CVXPY OSQP + SCS, up to 20000 iterations), which
        # only inflated the synchronous latency tail and the backstop share. A corridor
        # the frozen model cannot reach (corridor_unreachable) is skipped the same way.
        if np.any(l > u) or corridor_unreachable(
            self.m, x0_6, self._true_rows, self.j_max, s_lb, s_ub, l[self.r_tail], kh, first_jerk_min=emergency_min):
            self.obj_val = np.inf
            return None, "infeasible_fast", time.perf_counter() - t0
        # per-cycle iteration budget (opt-in): a solve gets at most what is left of
        # it; once it is spent the solve reports infeasible without running OSQP, so
        # the caller holds or brakes. Off (None) it changes nothing.
        cap = self.max_iter if self.iter_budget is None else min(self.max_iter, int(self.iter_budget))
        if cap <= 0:
            self.budget_hit = True
            self.obj_val = np.inf
            return None, "iteration_budget", time.perf_counter() - t0
        if cap != self._max_iter_now:
            self.prob.update_settings(max_iter=cap)
            self._max_iter_now = cap
        self.prob.update(q=q, l=l, u=u)
        res = self.prob.solve()
        if self.iter_budget is not None:
            self.iter_budget -= int(res.info.iter)
            # stopped at the budget's lowered cap without converging (OSQP may report
            # an inaccurate status there instead of max_iter_reached)
            if cap < self.max_iter and int(res.info.iter) >= cap and res.info.status_val != 1:
                self.budget_hit = True
        # Warm start only from a CONVERGED solve: an infeasible or capped solve
        # leaves a far-off iterate behind, and the next candidate warm-started
        # from it (e.g. the open lane right after the blocked one) then failed to
        # converge within the async primary's iteration cap and returned a poor
        # iterate (before 2026-11-23). Restore the last converged primal/dual.
        solver_status = res.info.status_val
        xr = res.x if solver_status in (1, 2, 7, 8) else None
        if xr is not None and not np.all(np.isfinite(xr)):
            xr = None
        solved = solver_status == 1 and xr is not None
        if solved and res.y is not None and np.all(np.isfinite(res.y)):
            self._ws = (res.x.copy(), res.y.copy())
        elif self._ws is not None:
            self.prob.warm_start(x=self._ws[0], y=self._ws[1])
        # Accept by residual rather than by status code: a time-limited iterate
        # (status "time_limit_reached", used by the async primary) that already
        # satisfies the hard corridor is a valid plan and must not be discarded
        # as infeasible---otherwise the loop needlessly brakes mid-maneuver.
        if xr is not None:
            xr = self._rollout(xr, x0_6, s_lb, s_ub)
        X = (xr[:6 * (N + 1)].reshape(N + 1, 6).T
             if xr is not None and np.all(np.isfinite(xr[:6 * (N + 1)])) else None)
        if self._residual_ok(X, s_lb, s_ub, xr):
            # objective of the ACCEPTED iterate (also for an unconverged one, whose
            # res.info.obj_val may be nan -- it was replaced by 0 before, i.e. the
            # best possible score) plus the dropped tracking constant (obj_constant)
            self.obj_val = (0.5 * float(xr @ (self.Pd * xr)) + float(q @ xr)
                            + obj_constant(N, self.w_v, self.w_l, target_v, targets))
            return X, "optimal", time.perf_counter() - t0
        if not backstop:
            self.obj_val = np.inf
            return None, "infeasible_fast", time.perf_counter() - t0
        kw = {'sharp_braking': True} if sharp_braking else {}
        if speed_profile is not None:
            kw['speed_profile'] = speed_profile
        return self._backstop(x0_6, s_lb, s_ub, l_target, ref_v, amin, c_hae, t0, s_lb_hard, **kw)

    solve = steering_checked(_solve_once)

    def _backstop_problem(self):
        """The process-wide cached exact problem, built AND compiled on first use
        (a throw-away solve: CVXPY canonicalizes on the first solve of a problem,
        ~0.2 s). Called from __init__, so that one-time cost is not charged to the
        planning cycle that first needs the backstop (it
        inflated the synchronous planners' latency max / p99 on nuPlan)."""
        # keyed by horizon, step and weights, not id(model): a new model per log or
        # table cell rebuilt (~1 s) and kept another problem (2026-11-26)
        key = (self.m.N, float(self.m.dt), tuple(sorted(self._bk_kw.items())))
        bk = _BACKSTOP_CACHE.get(key)
        if bk is None:
            bk = CoupledQP(self.m, **self._bk_kw)
            free = np.full(self.m.N, 1e4)
            bk.solve(np.array([0., 10., 0., 0., 0., 0.]), -free, free, 0., 10., exact_only=True)
            _BACKSTOP_CACHE[key] = bk
        return bk

    def _backstop(self, x0_6, s_lb, s_ub, l_target, ref_v, amin, c_hae, t0, s_lb_hard=None, *, sharp_braking=False, speed_profile=None):
        """Exact CVXPY/OSQP+SCS solve, identical to CoupledQP, for the rare states
        the first-order fast path cannot certify. The exact problem is constructed
        once and cached at module level (keyed by horizon and weights): in a
        persistent process---and in this evaluation---the one-time construction is
        paid only on the first invocation, not per planner instance."""
        if self._bk is None:
            bk = self._backstop_problem()
            # The cached problem keeps the canonicalization (the expensive part)
            # but must not carry OSQP's warm start from whatever episode / nuPlan
            # window this process solved before: with it, borderline windows
            # depended on the order in which a worker processed them (found
            # 2026-11-26 when a matrix contact did not reproduce in isolation).
            bk.prob_exact._solver_cache = {}  # the backstop only solves prob_exact
            self._bk = bk
        # straight to the exact solver: the CVXPY-OSQP stage re-ran the QP the
        # direct OSQP fast path had just failed
        self._bk.alat_offset = self.alat_offset       # the same centripetal offsets
        self._bk.road_rows = self.road_rows
        self._bk.target_offsets = self.target_offsets
        options = {'speed_profile': speed_profile} if speed_profile is not None else {}
        # one exact solve at the caller's first lateral jerk fraction: the steering
        # retry loop is this solver's (steering_checked on solve); the backstop's own
        # loop would restart at the full bound on every outer retry
        self._bk._first_jlat_fraction = getattr(self, '_first_jlat_fraction', 1.)
        Xb, st, _ = type(self._bk).solve.__wrapped__(self._bk, x0_6, s_lb, s_ub, l_target, ref_v, amin, c_hae,
                                                     s_lb_hard, exact_only=True, sharp_braking=sharp_braking,
                                                     **options)
        self._bk._first_jlat_fraction = 1.
        self.obj_val = self._bk.obj_val
        return Xb, st, time.perf_counter() - t0


FOOTPRINT_ITERS = 3           # re-solves allowed for footprint consistency


def squeezed(homo) -> bool:
    """A lane-change corridor whose entered-lane followers' whole-horizon bound
    passes its upper bound at some step: the ego cannot both stay ahead of the
    follower and stop for what is ahead (in every nuPlan case, a stop line across
    all lanes). The candidate is infeasible -- with s_lb_hard hard and s_ub soft
    on the tail the plan would instead drive through the stop line in the tail."""
    hard = getattr(homo, "s_lb_hard", None)
    return hard is not None and bool(np.any(np.asarray(hard) > np.asarray(homo.s_ub)))


def hard_tail(s_lb_hard, s0, k_hard, N):
    """(N - k_hard,) row bound for the whole-horizon lower bound on the soft tail,
    clipped like s_lb (a finite floor 80 m behind the ego when there is none)."""
    floor = np.full(N - k_hard, s0 - 80.0)
    if s_lb_hard is None:
        return floor
    return np.maximum(np.asarray(s_lb_hard, float)[k_hard:N], floor)


def corridor_unreachable(model, x0_6, true_rows, j_max, s_lb, s_ub, tail, k_hard, *, first_jerk_min=None):
    """No plan of the frozen model can meet the hard corridor rows (the hard window and
    the whole-horizon tail bound) within the acceptance tolerance, whatever the solver
    does: the QP would only spend its iteration cap (and the exact backstop) to say
    infeasible. Uses the true dynamic limits, which are looser than the solved rows,
    so it never rejects a corridor the QP could satisfy."""
    lo, hi = model.reach_envelope(np.asarray(x0_6, float)[:3], true_rows[0], true_rows[1], j_max, first_jerk_min=first_jerk_min)
    if k_hard and (np.any(s_lb[:k_hard] > hi[:k_hard] + ROLLOUT_TOL)
                   or np.any(s_ub[:k_hard] < lo[:k_hard] - ROLLOUT_TOL)):
        return True
    return bool(np.any(tail > hi[k_hard:] + ROLLOUT_TOL))


def corridor_satisfied(qp, X, homo, tol=5e-3):
    """X satisfies homo's corridor over the certified hard window."""
    kh = getattr(qp, "k_hard", qp.m.N if hasattr(qp, "m") else len(homo.s_lb))
    s = X[0, 1:kh + 1]
    ok = bool(np.all(s <= np.asarray(homo.s_ub)[:kh] + tol)
              and np.all(s >= np.asarray(homo.s_lb)[:kh] - tol))
    hard = getattr(homo, "s_lb_hard", None)
    if ok and hard is not None:
        n = min(len(hard), X.shape[1] - 1)
        ok = bool(np.all(X[0, 1:n + 1] >= np.asarray(hard)[:n] - tol))
    return ok


def solve_footprint_consistent(qp, build, x6, l_target, ref_v, amin=-5.0, c_hae=None,
                               max_iter=FOOTPRINT_ITERS, *, check_forward_aeb=False, **kw):
    """Solve on build(None) (lane membership), then rebuild the corridor from the
    plan's own lateral path (build(X[3, 1:]), see build_homotopy ego_l_path) and
    re-solve until the plan satisfies the corridor of the path it drives. A plan
    whose lateral path never crosses into another obstacle's reach is accepted
    after one solve (no extra cost). Returns (homo, X or None, status)."""
    homo = build(None)
    min_station = None
    if check_forward_aeb and x6[1] > 0. and qp.k_hard:
        min_station, _ = qp.m.reach_envelope(x6[:3], min(amin, x6[2]), max(qp.a_max, x6[2]), qp.j_max)

    def needs_sharp(corridor):
        return min_station is not None and bool(np.any(
            np.asarray(corridor.s_ub)[:qp.k_hard] + ROLLOUT_TOL < min_station[:qp.k_hard]))

    for _ in range(max_iter):
        if squeezed(homo):
            return homo, None, "squeezed"
        sharp = needs_sharp(homo)
        options = dict(kw, sharp_braking=True) if sharp else kw
        X, st, _ = qp.solve(x6, homo.s_lb, homo.s_ub, l_target, ref_v, amin, c_hae,
                            s_lb_hard=getattr(homo, "s_lb_hard", None), **options)
        if X is None:
            return homo, None, st
        h2 = build(X[3, 1:])
        if corridor_satisfied(qp, X, h2) and (not sharp or needs_sharp(h2)):
            return h2, X, 'aeb_qp' if sharp else st
        homo = h2
    return homo, None, "infeasible"


def merge_topology(qp, scn, ego_s, t0, x6, target, model, ref_v, backstop=True,
                   max_iter=6):
    """L2 corridor with a finite merge interval that is CONSISTENT with the
    planned lateral motion.

    build_homotopy(merge_step=m) stops constraining the station by the current
    lane after step m. A fixed guess of m does not match the lateral motion the QP
    realizes, so without a check the plan may pass a current-lane obstacle while
    the ego still overlaps that lane. After each solve, the step
    from which the planned lateral position stays clear of the current lane is
    taken as the new merge step and the QP is re-solved, until the corridor and
    the lateral trajectory agree (a later merge step only tightens the corridor).
    Returns (homotopy, X) or (None, None)."""
    l_now = float(x6[3])
    cur = corridor_lane(l_now, target)
    # Start from the EARLIEST merge step and raise it to the first step consistent
    # with the planned lateral motion (raising m only tightens the corridor, so the
    # loop stops at the least conservative consistent merge). Before 2026-11-23 the
    # start was ceil(4 * remaining / lane width) and m was only ever raised: once
    # the ego was mid-change that guess lay AFTER the step at which the previous
    # plan had already cleared the lane, so the corridor that plan satisfied was
    # rejected and the lane change ended in an L4 stop between the lanes
    # (scenario A, found when the min_avg_speed gate on L2 was removed).
    m = 0                       # 0: the first planned state already clears the lane
    clear = lane_clear_dist()
    N = model.N
    rear = (l_now, reach_max(x6[:3], model))
    path = None                 # planned lateral path for the footprint test (build_homotopy)
    kw = {"backstop": backstop}                    # both backends take the flag
    for _ in range(max_iter):
        homo = build_homotopy(scn, ego_s, t0, target, model,
                              current_lane=cur, merge_step=m, rear=rear,
                              ego_l_path=path)
        if squeezed(homo):
            return None, None
        X, _, _ = qp.solve(x6, homo.s_lb, homo.s_ub, target, max(5.0, ref_v),
                           s_lb_hard=getattr(homo, "s_lb_hard", None), **kw)
        if X is None:
            return None, None
        # the plan must also satisfy the corridor of its own lateral path
        h_fp = build_homotopy(scn, ego_s, t0, target, model,
                              current_lane=cur, merge_step=m, rear=rear,
                              ego_l_path=X[3, 1:])
        fp_ok = corridor_satisfied(qp, X, h_fp)
        if target == cur:
            if fp_ok:
                return h_fp, X
            path = X[3, 1:]
            continue
        # horizon step k <-> state X[:, k+1] (as in build_homotopy)
        far = np.abs(X[3, 1:N + 1] - cur) >= clear
        if far.all():
            k_clear = 0
        else:
            last_near = int(np.nonzero(~far)[0].max())
            k_clear = last_near + 1          # = N if never clear: whole horizon
        if k_clear <= m and fp_ok:
            return h_fp, X
        m = max(m, k_clear)
        path = X[3, 1:]
    return None, None


def _split(X):
    """6x(N+1) coupled state -> (lon_traj (N,3), lat_traj (N,3))."""
    lon = X[0:3, 1:].T.copy()
    lat = X[3:6, 1:].T.copy()
    return lon, lat


class CoupledSingleStage:
    QP_KW = {}                                  # extra make_qp arguments (subclasses)
    name = PlannerVariant.NO_HAE.label
    use_hae = False

    # HAE trigger thresholds and L1 parameters (the values used for every table;
    # threshold_sensitivity.py perturbs them on the class, one per process). The asynchronous
    # planner reads the same attributes.
    STALL_DS = 0.02        # sigma_1: per-cycle displacement below which a cycle counts as stagnant (m)
    STALL_COUNT = 3        # sigma_1: stagnant cycles before L1 fires
    STALL_V = 0.5          # sigma_2: planned speed at step 9 below which the plan is a predicted stall (m/s)
    CLEAR_RANGE = 30.0     # clear-road test: obstacles farther ahead than this are ignored (m)
    CLEAR_LAT = 2.5        # clear-road test: obstacles laterally farther than this are ignored (m)
    L1_LAMBDA = 12.0       # L1 linear-cost weight lambda
    L1_VREF = 5.0          # L1 speed reference (m/s)
    L2_RATIO = 0.80        # L2 trigger: planned speed at step 14 below this fraction of v_des
    L2_GAIN = 1.0          # L2 adoption: reconstructed plan must be this much faster at step 14 (m/s)

    def __init__(self, model, v_des=16.7):
        self.m = model
        self.v_des = v_des
        self.qp = make_qp(model, **self.QP_KW)
        # the CVXPY backend compiles on its first solve (cvxpy QP_BACKEND only)
        self.FIRST_SOLVE_COMPILES = isinstance(self.qp, CoupledQP)
        self.max_escape_level = 0
        self.stagnation = 0
        self.last_s = None
        self.l1_active = False

    # ---- helpers ----
    def _x6(self, X0_lon, X0_lat):
        return np.concatenate([np.asarray(X0_lon, float)[:3],
                               np.asarray(X0_lat, float)[:3]])

    def _solve_candidates(self, scn, X0_lon, t0, x6, ref_v, amin=-5.0, c_hae=None):
        ego_s = X0_lon[0]
        results = []
        for L, build in homotopy_builders(scn, ego_s, t0, self.m, ego_l=x6[3],
                                          rear=(x6[3], reach_max(x6[:3], self.m))):
            homo, X, status = solve_footprint_consistent(self.qp, build, x6, L,
                                                         ref_v, amin, c_hae)
            obj = self.qp.obj_val if X is not None else np.inf
            results.append((homo, X, status, obj))
        return results

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        ego_s = X0_lon[0]
        set_centripetal(self, scn, X0_lon)
        x6 = self._x6(X0_lon, X0_lat)
        # L1 only RAISES a stale (too low) speed intent to L1_VREF; it never caps a
        # valid one (before 2026-11-22 an L1 activation pinned v_des at 5 m/s for
        # the rest of the run because l1_active is never cleared).
        v_nom = getattr(scn, "desired_speed", self.v_des)
        v_des = max(self.L1_VREF, v_nom) if self.l1_active else v_nom
        info = {"escaped": False, "escape_level": 0, "aeb": False}

        results = self._solve_candidates(scn, X0_lon, t0, x6, v_des)
        feas = [r for r in results if r[1] is not None]
        if feas:
            homo, X, status, _ = min(feas, key=lambda r: r[3])
        else:
            homo, X, status = results[0][0], None, "infeasible"
            if self.use_hae:
                homo, X, status, level = self._escape(scn, X0_lon, X0_lat, t0, x6)
                info["escaped"] = level > 0
                info["escape_level"] = level
                if level == 4 and X is not None:
                    info['brake_intent'] = 'l4_stop'
                elif level == 3 and status == 'aeb_qp' and X is not None:
                    info['brake_intent'] = 'aeb_qp'

        # L2: replace a feasible-but-slow topology with a reconstructed merge
        if (self.use_hae and self.max_escape_level >= 2 and feas
                and scn.allow_lane_change
                and X[1, min(14, self.m.N)] < self.L2_RATIO * max(1.0, v_des)):
            h2, X2, st2 = self._topology(scn, X0_lon, t0, x6, v_des)
            if X2 is not None and X2[1, min(14, self.m.N)] > X[1, min(14, self.m.N)] + self.L2_GAIN:
                homo, X, status = h2, X2, st2
                info["escaped"] = True
                info["escape_level"] = max(info["escape_level"], 2)

        # L1: stagnation watchdog (pure linear-cost injection)
        # stagnation counts only on a clear road (a stall without a reason): held at
        # a stop line or in a queue the counter is reset, so a release does not
        # fire L1 although the nominal plan already moves off. Before 2026-11-26 it
        # kept counting while held (15 at a 3 s release); the async oracle resets
        # it before every call, so the two schedules now agree.
        clear_ahead = road_clear(scn, t0, ego_s, X0_lat[0], self.CLEAR_LAT, self.CLEAR_RANGE)
        if not clear_ahead:
            self.stagnation = 0
        elif self.last_s is not None and abs(ego_s - self.last_s) < self.STALL_DS:
            self.stagnation += 1
        else:
            self.stagnation = max(0, self.stagnation - 1)
        self.last_s = ego_s
        predicted_stall = X is not None and X[1, min(9, self.m.N)] < self.STALL_V
        if (self.use_hae and self.max_escape_level >= 1 and feas and not info["escaped"]
                and clear_ahead and (self.stagnation >= self.STALL_COUNT or predicted_stall)):
            c_hae = -self.L1_LAMBDA * np.ones(self.m.N)
            res = self._solve_candidates(scn, X0_lon, t0, x6, max(self.L1_VREF, v_nom),
                                         c_hae=c_hae)
            f = [r for r in res if r[1] is not None]
            if f:
                homo, X, status, _ = min(f, key=lambda r: r[3])
                self.l1_active = True
                info["escaped"] = True
                info["escape_level"] = max(info["escape_level"], 1)

        braked = False
        if X is None:
            coast = coast_trajectory(self.m, X0_lon)
            lon_traj, lat_traj = settle_or_brake(self.m, X0_lon, X0_lat, coast)
            # settle_or_brake falls through to coupled_brake when no lateral ramp
            # keeps the budget against the held acceleration: that is a maximum
            # brake of both axes, reported as such (it was 'infeasible' with
            # aeb = False -- the decoupled mislabel of 5124917)
            braked = lon_traj is not coast
        else:
            lon_traj, lat_traj = _split(X)
        info["homotopy"] = homo.name
        info["status"] = "shared_budget_brake" if braked else status
        if braked:
            info["aeb"] = True
            info['brake_intent'] = 'aeb_active'
        info['sharp_braking'] = info.get('brake_intent') == 'aeb_qp'
        info["latency_ms"] = (time.perf_counter() - t_start) * 1e3
        return lon_traj, lat_traj, info

    # ---- HAE escapes (overridden by the HAE subclass) ----
    def _escape(self, scn, X0_lon, X0_lat, t0, x6):
        return None, None, "infeasible", 0

    def _topology(self, scn, X0_lon, t0, x6, ref_v):
        return None, None, "infeasible"


class CoupledSingleStageHAE(CoupledSingleStage):
    name = PlannerVariant.HAE_SYNC.label
    use_hae = True

    def __init__(self, model, v_des=16.7, max_escape_level=4, *, sharp_aeb=False):
        if not isinstance(sharp_aeb, (bool, np.bool_)):
            raise ValueError('sharp_aeb must be boolean')
        super().__init__(model, v_des)
        self.max_escape_level = max_escape_level
        self.sharp_aeb = sharp_aeb

    def _topology(self, scn, X0_lon, t0, x6, ref_v):
        ego_s = X0_lon[0]
        best = None
        for target in (ADJ_LANE, EGO_LANE):
            homo, X = merge_topology(self.qp, scn, ego_s, t0, x6, target, self.m, ref_v)
            if X is not None:
                score = X[1, min(14, self.m.N)]
                if best is None or score > best[0]:
                    best = (score, homo, X)
        if best is None:
            return None, None, "infeasible"
        return best[1], best[2], "l2_topology"

    def _escape(self, scn, X0_lon, X0_lat, t0, x6):
        ego_s = X0_lon[0]
        # L2: topology reconstruction
        if self.max_escape_level >= 2 and scn.allow_lane_change:
            h, X, st = self._topology(scn, X0_lon, t0, x6, getattr(scn, "desired_speed", self.v_des))
            if X is not None:
                return h, X, st, 2
        # L3: emergency intent -- parameter-only change (amin, zero target speed),
        # in the lane the ego is in (EGO_LANE was hard-coded before 2026-11-22, so
        # after a lane change L3 braked against the wrong lane and steered back)
        cur = nearest_lane(x6[3])
        rear = (x6[3], reach_max(x6[:3], self.m))
        build = lambda path: build_homotopy(scn, ego_s, t0, cur, self.m,
                                            current_lane=corridor_lane(x6[3], cur),
                                            rear=rear, ego_l_path=path)
        if self.max_escape_level >= 3:
            h3, X, st = solve_footprint_consistent(self.qp, build, x6, cur,
                                                   ref_v=0.0, amin=A_EMERGENCY, check_forward_aeb=self.sharp_aeb)
            if X is not None:
                return h3, X, 'aeb_qp' if st == 'aeb_qp' else 'l3_emergency', 3
        # the corridor for the L4 / failure return only (it was built on every L3
        # cycle too)
        homo = build(None)
        # L4: deterministic minimum-risk stop (longitudinal), hold lateral
        if self.max_escape_level >= 4:
            return homo, _brake_state(self.m, X0_lon, x6), "l4_minimum_risk_stop", 4
        return homo, None, "infeasible", 0


A_LAT_STOP = 3.0        # lateral deceleration authority of the L4 lateral stop [m/s^2]
JOINT_BRAKE_MIN_LAT_SPEED = 0.5       # [m/s] meaningful low-speed lateral motion
JOINT_BRAKE_MAX_ENTRY_LAT_ACCEL = 0.5  # [m/s^2] avoid extending stops already in a hard lateral ramp


def _steering_trajectory_feasible(model, lon_state, lat_state, lon, lat):
    """Check the steering angle and rate needed by a coupled trajectory."""
    dt = float(model.dt)
    sample_t = np.linspace(0.0, dt, 21)
    lon0 = np.asarray(lon_state, float)
    lat0 = np.asarray(lat_state, float)
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    lon_start = np.vstack((lon0, lon[:-1]))
    lat_start = np.vstack((lat0, lat[:-1]))
    lon_jerk = np.diff(np.r_[lon0[2], lon[:, 2]]) / dt
    lat_jerk = np.diff(np.r_[lat0[2], lat[:, 2]]) / dt
    t = sample_t[None, :]

    active = ((np.abs(lat_start[:, 1]) > LAT_REST_TOL)
              | (np.abs(lat_start[:, 2]) > LAT_REST_TOL)
              | (np.abs(lat[:, 1]) > LAT_REST_TOL)
              | (np.abs(lat[:, 2]) > LAT_REST_TOL))
    for k in np.flatnonzero(active):
        speed = (lon_start[k, 1] + lon_start[k, 2] * t
                 + 0.5 * lon_jerk[k] * t ** 2)
        a_lon = lon_start[k, 2] + lon_jerk[k] * t
        a_lat = lat_start[k, 2] + lat_jerk[k] * t
        if np.any(speed <= REST_SPEED):
            return False

        ratio = WHEELBASE * a_lat / speed ** 2
        delta = np.arctan(ratio)
        delta_rate = (WHEELBASE * (lat_jerk[k] / speed ** 2
                                    - 2.0 * a_lat * a_lon / speed ** 3)
                      / (1.0 + ratio ** 2))
        if (np.max(np.abs(delta)) > STEER_MAX + 1e-9
                or np.max(np.abs(delta_rate)) > STEER_RATE_MAX + 1e-9):
            return False
    return True


def _budget_brake(model, lon_state, a_lat, brake_scale=1.0):
    """Longitudinal maximum braking that yields |a_l| of the shared budget.
    a_lat: (N,) lateral acceleration at the grid points k = 1..N. Constant jerk per
    step (|j| <= 8), target -brake_scale * budget_room(a_l) (what the octagon leaves
    of the budget: A_BUDGET - 0.414 |a_l| for |a_l| <= 5.66), exact stop at zero
    speed without reversing. ``brake_scale`` may be a scalar or per-step values in
    [0, 1]. Returns (N, 3) or None if the entry state violates the budget."""
    p, v, a = (float(x) for x in lon_state[:3])
    dt = model.dt
    scale = np.broadcast_to(np.asarray(brake_scale, float), (model.N,))
    if not np.all(np.isfinite(scale)) or np.any((scale < 0.0) | (scale > 1.0)):
        raise ValueError("brake_scale must contain finite values in [0, 1]")
    out = np.zeros((model.N, 3))
    stopped = v <= 0.0
    for k in range(model.N):
        if stopped:
            out[k] = [p, 0.0, 0.0]
            continue
        target = -float(scale[k] * budget_room(a_lat[k]))
        a_next = float(np.clip(target, a - 8.0 * dt, a + 8.0 * dt))
        if float(budget_norm(a_next, a_lat[k])) > A_BUDGET + 1e-9:
            return None
        j = (a_next - a) / dt
        v_next = v + a * dt + 0.5 * j * dt ** 2
        if v_next <= 0.0:                                 # stop inside this step
            roots = np.roots([0.5 * j, a, v]) if abs(j) > 1e-12 else np.array([-v / a])
            valid = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and 0.0 <= r.real <= dt]
            tau = min(valid) if valid else dt
            p += v * tau + 0.5 * a * tau ** 2 + j * tau ** 3 / 6.0
            v, a, stopped = 0.0, 0.0, True
        else:
            p += v * dt + 0.5 * a * dt ** 2 + j * dt ** 3 / 6.0
            v, a = v_next, a_next
        out[k] = [p, v, a]
    return out


LAT_REST_TOL = REST_SPEED     # |v_l| [m/s], |a_l| [m/s^2] below which the lateral state is at rest


def coupled_brake(model, lon_state, lat_state):
    """L4 minimum-risk stop of both axes from the entry state.

    Lateral at rest: the certified straight-line law (brake_primitive, a_min = -8,
    jerk 8; Theorem 1). With lateral motion, it searches two-segment lateral
    constant-jerk ramps. At or below the 5 m/s steering-envelope floor, when
    |v_l| >= 0.5 m/s and |a_l| < 0.5 m/s^2 at entry, it also searches reduced
    longitudinal braking while lateral motion remains active. Those candidates
    must satisfy the shared budget, steering angle and rate limits, and (when the
    entry state permits it) the heading bound. The least-distance feasible
    candidate is selected, and full braking resumes after lateral settling.
    Other states retain the maximum-braking law to avoid broad stopping-distance
    penalties. Both accelerations are linear within a step, so the shared budget
    holds between grid points too.
    Known limitation (2026-11-27): a lateral stop that outlasts maximum braking
    (e.g. entry a_l -2.2, v_l -0.88 at v_s 10.5) reaches that branch and a_l jumps
    in one step (nuPlan: once each for the decoupled baseline and SSC, never for
    HAE). Braking less -- to keep the heading, or until the lateral motion has
    ended -- was tried and reverted: it gave up stopping distance (up to +48 m in
    extreme lateral states). A jerk-limited blend of a_l towards braking along the
    heading would remove the jump without that cost. For an entry already outside
    the heading bound, the legacy continuous-lateral fallback is retained if no
    steering-feasible candidate exists; that exceptional path is not certified
    against the steering limits.
    """
    # lateral at rest up to solver residue: the certified straight-line law. An exact
    # "== 0.0" test sent SSC's lane-keeping Bezier output (|v_l| ~ 1e-12) into the
    # joint branch (2026-11-26: G1/G2 collided)
    if abs(lat_state[1]) < LAT_REST_TOL and abs(lat_state[2]) < LAT_REST_TOL:
        lat = np.tile([lat_state[0], 0.0, 0.0], (model.N, 1))
        return brake_primitive(model, lon_state, A_EMERGENCY, 8.0), lat
    velocity = np.array([lon_state[1], lat_state[1]])
    accel = np.array([lon_state[2], lat_state[2]])
    alat_cap, jlat_cap = steering_caps(np.r_[lon_state, lat_state], 0.0, 8.0)
    a_lat_max = min(A_LAT_STOP, alat_cap)
    beyond_heading = abs(velocity[1]) > HEADING_TAN * max(velocity[0], 0.0) + 1e-10
    joint_schedule = (velocity[0] <= STEER_V_FLOOR
                     and abs(velocity[1]) >= JOINT_BRAKE_MIN_LAT_SPEED
                     and abs(accel[1]) < JOINT_BRAKE_MAX_ENTRY_LAT_ACCEL)
    best = None
    for lat in lateral_stop_ramps(model, lat_state, a_lat_max, jlat_cap):
        prior_lat = np.vstack((lat_state, lat[:-1]))
        active = ((np.abs(prior_lat[:, 1]) > LAT_REST_TOL)
                  | (np.abs(prior_lat[:, 2]) > LAT_REST_TOL))
        fractions = (1.0, 0.75, 0.5, 0.25, 0.0) if joint_schedule else (1.0,)
        for fraction in fractions:
            scale = np.where(active, fraction, 1.0)
            lon = _budget_brake(model, lon_state, lat[:, 2], scale)
            if lon is None:
                continue
            if joint_schedule and not _steering_trajectory_feasible(
                    model, lon_state, lat_state, lon, lat):
                continue
            if not beyond_heading:
                if np.any(np.abs(lat[:, 1]) > HEADING_TAN * lon[:, 1] + 1e-10):
                    continue
                moving = lon[:, 1] > 0.
                if np.any(np.abs(prior_lat[~moving, 1:]) > 1e-10):
                    continue
                prior_lon = np.vstack((lon_state, lon[:-1]))
                # The middle Bernstein control of quadratic velocity is v0 + dt*a0/2.
                control_lat = prior_lat[moving, 1] + model.dt / 2 * prior_lat[moving, 2]
                control_lon = prior_lon[moving, 1] + model.dt / 2 * prior_lon[moving, 2]
                if abs(velocity[1]) > HEADING_TAN * velocity[0] + 1e-10 or np.any(
                        abs(control_lat) > HEADING_TAN * control_lon + 1e-10):
                    continue
            if not joint_schedule:
                return lon, lat
            if best is None or lon[-1, 0] < best[0]:
                best = (lon[-1, 0], lon, lat)
    if best is not None:
        return best[1], best[2]

    if beyond_heading:
        # Preserve lateral-velocity continuity for states that already violate the
        # heading bound, including standstill. This legacy fallback is not certified
        # by the steering check above.
        for lat in lateral_stop_ramps(model, lat_state, a_lat_max, jlat_cap):
            lon = _budget_brake(model, lon_state, lat[:, 2])
            if lon is not None:
                return lon, lat

    # If the input state is already outside the bicycle steering envelope, a
    # steering-feasible ramp may not exist; preserve the deterministic heading
    # fallback rather than silently claiming such a trajectory is feasible.
    slope = np.clip(velocity[1] / velocity[0], -HEADING_TAN, HEADING_TAN) if velocity[0] > 0 else 0.0
    authority = A_BUDGET / float(budget_norm(1.0, slope))
    if slope:
        authority = min(authority, alat_cap / abs(slope))
    entry = [lon_state[0], lon_state[1], np.clip(accel[0], -authority, authority)]
    lon = brake_primitive(model, entry, -authority, min(8.0, jlat_cap / abs(slope)) if slope else 8.0)
    lat = slope * lon
    lat[:, 0] = lat_state[0] + slope * (lon[:, 0] - lon_state[0])
    return lon, lat


def _brake_state(model, X0_lon, x6):
    lon, lat = coupled_brake(model, X0_lon, x6[3:])
    return np.column_stack((x6, np.column_stack((lon, lat)).T))


# --------------------------------------------------------------------------- #
#  Recovery-architecture baselines on the coupled QP (for Table I)
# --------------------------------------------------------------------------- #
class CoupledSoftConstrained(CoupledSingleStage):
    """Coupled QP with every corridor bound soft (k_hard=0): never reports
    infeasible, trades a safety-margin violation against tracking, no recovery."""

    name = "Coupled soft-constrained QP (slack only)"
    use_hae = False

    QP_KW = {"k_hard": 0}                       # all corridor bounds soft

    def __init__(self, model, v_des=16.7):
        # the base constructor builds the QP from QP_KW (it built a k_hard = 10 QP
        # that was then discarded)
        super().__init__(model, v_des)


class CoupledSingleFallback(CoupledSingleStage):
    """Coupled nominal QP plus a single deterministic emergency stop; no graded
    L1/L2/L3."""

    name = "Coupled QP + single fallback stop"
    use_hae = True

    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des)
        self.max_escape_level = 0

    def _escape(self, scn, X0_lon, X0_lat, t0, x6):
        lane = nearest_lane(float(x6[3]))       # the lane the ego is in (was EGO_LANE)
        homo = build_homotopy(scn, X0_lon[0], t0, lane, self.m, ego_l=float(x6[3]))
        return homo, _brake_state(self.m, X0_lon, x6), "single_fallback_stop", 4   # L4 law (was L1)


# --------------------------------------------------------------------------- #
#  Escape-level ablation variants on the coupled QP (for Tables II/III)
# --------------------------------------------------------------------------- #
class CoupledHAELevel1(CoupledSingleStageHAE):
    name = "HAE-Sync through L1"

    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des, max_escape_level=1)


class CoupledHAELevel2(CoupledSingleStageHAE):
    name = "HAE-Sync through L2"

    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des, max_escape_level=2)


class CoupledHAELevel3(CoupledSingleStageHAE):
    name = "HAE-Sync through L3"

    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des, max_escape_level=3)
