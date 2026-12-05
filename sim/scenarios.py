"""
Scenario definitions and the corridor / homotopy front-end.

Five targeted scenarios from the paper are modelled:

  * Scenario A -- Parallel Blocking Trap:
        A near slow leader in the ego lane plus a fast vehicle approaching from
        the blind spot of the adjacent lane.  A *snapshot* (time-blind) lane
        decision is fooled into choosing the overtake (the adjacent lane *looks*
        open ahead), but the fast approacher closes the gap in time.  Only a
        time-aware joint decision yields correctly.

  * Scenario B -- Moderate Cut-In:
        A vehicle in the adjacent lane cuts in ahead of the ego.  The
        longitudinal corridor collapses, driving a naive single-stage QP
        infeasible and forcing the decoupled pipeline into an emergency-brake
        fallback.

  * Scenario C -- Stale-Intent Stagnation:
        The upstream nominal speed reference is stale at zero although the road
        is clear.  This isolates the L1 preference escape.

  * Scenario D -- Conservative Topology Trap:
        A slow current-lane leader and an open adjacent lane expose the
        conservatism of treating both lanes as occupied for the full horizon.
        L2 reconstructs the corridor using a finite merge interval.

  * Scenario E -- Minimum-Risk Stop:
        A tighter cut-in requires the optimizer-independent L4 fallback.

The same obstacle predictions feed every planner.  The architectural difference
is encoded in *how* a planner reads the predictions:
  * a time-aware S-L-T corridor follows each obstacle at its predicted time, while
  * a decoupled snapshot decision only looks at the instantaneous forward gap.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from common import LANE_WIDTH, LON_HALF, LAT_HALF, LON_MARGIN

EGO_LANE = 0.0
ADJ_LANE = -LANE_WIDTH


@dataclass
class Obstacle:
    s0: float
    v: float
    lane0: float
    # cut-in event: at t >= t_cut the lateral target becomes lane1, accel becomes a_after
    t_cut: float = np.inf
    lane1: float = 0.0
    a_after: float = 0.0          # longitudinal accel applied after t_cut (e.g. braking)

    def state(self, t: float):
        """Return (s, l, v) of the obstacle at absolute time t."""
        if t < self.t_cut:
            return self.s0 + self.v * t, self.lane0, self.v
        dt = t - self.t_cut
        s_cut = self.s0 + self.v * self.t_cut
        v = max(0.0, self.v + self.a_after * dt)
        # integrate with clamping at v=0
        if self.a_after < 0:
            t_stop = -self.v / self.a_after
            if dt < t_stop:
                s = s_cut + self.v * dt + 0.5 * self.a_after * dt ** 2
            else:
                s = s_cut + self.v * t_stop + 0.5 * self.a_after * t_stop ** 2
        else:
            s = s_cut + self.v * dt + 0.5 * self.a_after * dt ** 2
        # lateral cut-in modelled as a fast (0.6 s) lateral slew
        slew = np.clip(dt / 0.6, 0.0, 1.0)
        l = self.lane0 + slew * (self.lane1 - self.lane0)
        return s, l, v


@dataclass
class Scenario:
    name: str
    ego_s: float
    ego_v: float
    obstacles: list = field(default_factory=list)
    allow_lane_change: bool = True
    sim_T: float = 5.0
    desired_speed: float = 16.7
    min_avg_speed: float = 3.0


def _pert(rng, noise):
    """Multiplicative perturbation factor 1 + U(-noise, noise), one independent draw
    per call: every obstacle position, speed and event time is scaled by +-noise
    (noise = 0.2 in the tables, i.e. +-20%). Before 2026-11-26 the draw was ADDED
    (s0 + U(-0.2, 0.2) m, v + U(-0.06, 0.06) m/s, E's cut-in time fixed), i.e.
    about +-1%, although the paper stated +-20%."""
    if rng is None or not noise:
        return lambda: 1.0
    return lambda: 1.0 + rng.uniform(-noise, noise)


def make_scenario_A(rng=None, noise=0.0) -> Scenario:
    """Parallel Blocking Trap."""
    f = _pert(rng, noise)
    return Scenario(
        name="A_parallel_blocking_trap",
        ego_s=0.0, ego_v=16.7,
        obstacles=[
            # near slow leader in ego lane
            Obstacle(s0=20.0 * f(), v=8.3 * f(), lane0=EGO_LANE),
            # fast approacher from the blind spot of the adjacent lane:
            # the adjacent lane *looks* open ahead (a snapshot is fooled) but B
            # closes the gap in time, so the overtake corridor is infeasible.
            Obstacle(s0=-4.0 * f(), v=26.0 * f(), lane0=ADJ_LANE),
        ],
        allow_lane_change=True, sim_T=5.0,
    )


def make_scenario_B(rng=None, noise=0.0) -> Scenario:
    """Aggressive cut-in: comfort braking is insufficient, emergency braking is feasible."""
    f = _pert(rng, noise)
    return Scenario(
        name="B_aggressive_cut_in",
        ego_s=0.0, ego_v=16.7,
        obstacles=[
            # Cuts in 19 m ahead at 8 m/s. The safety-priority emergency QP can
            # stop safely, while the comfort-bounded nominal planner is too weak.
            # comfort corridor is infeasible, so a bare QP gives up.
            Obstacle(s0=19.0 * f(), v=8.0 * f(), lane0=ADJ_LANE,
                     t_cut=0.4 * f(), lane1=EGO_LANE, a_after=0.0),
        ],
        allow_lane_change=False, sim_T=5.0,
    )


def make_scenario_E(rng=None, noise=0.0) -> Scenario:
    """Severe cut-in that requires the optimizer-independent L4 stop."""
    f = _pert(rng, noise)
    return Scenario(
        name="E_minimum_risk_stop",
        ego_s=0.0, ego_v=16.7,
        obstacles=[
            Obstacle(s0=16.0 * f(), v=8.0 * f(), lane0=ADJ_LANE,
                     t_cut=0.4 * f(), lane1=EGO_LANE, a_after=0.0),
        ],
        allow_lane_change=False, sim_T=5.0,
    )


def make_scenario_C(rng=None, noise=0.0) -> Scenario:
    """Clear road with a stale zero-speed nominal intent (L1 trigger)."""
    return Scenario(
        name="C_stale_intent_stagnation",
        ego_s=0.0, ego_v=0.0, obstacles=[],
        allow_lane_change=False, sim_T=4.0, desired_speed=0.0,
    )


def make_scenario_D(rng=None, noise=0.0) -> Scenario:
    """A finite lane-change occupancy resolves a conservative two-lane conflict."""
    f = _pert(rng, noise)
    return Scenario(
        name="D_topology_reconstruction",
        ego_s=0.0, ego_v=12.0,
        obstacles=[
            Obstacle(s0=20.0 * f(), v=5.0 * f(), lane0=EGO_LANE),
        ],
        allow_lane_change=True, sim_T=5.0, desired_speed=12.0,
        min_avg_speed=8.0,
    )


# --------------------------------------------------------------------------- #
#  Homotopy / corridor generation
# --------------------------------------------------------------------------- #
@dataclass
class Homotopy:
    name: str
    l_target: float
    s_lb: np.ndarray            # (N,) longitudinal lower bound per horizon step
    s_ub: np.ndarray            # (N,) longitudinal upper bound per horizon step
    forward_gap0: float         # snapshot forward gap in the target lane (time-blind metric)
    # (N,) lower bound that holds over the WHOLE horizon (the QP keeps s_lb hard
    # only on its first k_hard steps): the followers in the lane a lane-change
    # candidate enters. None: no such bound.
    s_lb_hard: np.ndarray | None = None


# Lane membership of an obstacle: the obstacle overlaps a lane if its centre is
# closer to the lane centre than ego half-width + obstacle half-width + buffer.
# Defaults (both half-widths CAR_WID/2 = LAT_HALF/2, buffer 0.5) give the original
# LAT_HALF + 0.5 = 2.5 m test exactly; the nuPlan evaluation sets EGO_HALF_W to the
# real ego and gives each obstacle its own half_w.
EGO_HALF_W = LAT_HALF / 2
OBS_HALF_W = LAT_HALF / 2
LAT_BUFFER = 0.5
# Extra ego half-width of the lane-membership tests (_in_lane, lane_clear_dist) from the heading offset of the body, set per
# cycle by the nuPlan wrapper. Not in lateral_overlap/alongside_at: an obstacle beside the ego must keep setting no bound.
EGO_EXTRA = 0.0


def _in_lane(l_obs: float, l_lane: float, half_w: float | None = None) -> bool:
    hw = OBS_HALF_W if half_w is None else half_w
    return abs(l_obs - l_lane) < EGO_HALF_W + EGO_EXTRA + hw + LAT_BUFFER


def alongside_at(ob, ego_s, ego_l, t0, state0=None):
    """The alongside test of the corridor rule: at t0 the obstacle overlaps the
    ego longitudinally (0 <= s_o - ego_s < LON_HALF) but not laterally (true
    widths, no LAT_BUFFER). Braking cannot separate such a pair."""
    if getattr(ob, "all_lanes", False):
        return False
    s_o0, l_o0, _ = ob.state(t0) if state0 is None else state0
    hw = getattr(ob, "half_w", None)
    hw = OBS_HALF_W if hw is None else hw
    # true geometry: the agent's real centre (undo the facing-end shift) and the
    # real ego + agent half-lengths (hold_length), as the hold check's footprint
    # test; synthetic obstacles have neither, so LON_HALF (4.5 m) as before.
    # Before 2026-11-26 the synthetic 4.5 m was used on nuPlan too, where the
    # shifted CAR_LEN box and the 5.18 m ego overlap up to 4.84 m.
    # symmetric: a car beside the ego with its centre just behind it is as
    # inseparable by braking / accelerating as one just ahead (one-sided before
    # 2026-11-26: the one behind became a reach_max lower bound -- full throttle)
    gap = s_o0 + getattr(ob, "sh", 0.0) - ego_s
    return (abs(gap) < getattr(ob, "hold_length", LON_HALF)
            and abs(l_o0 - ego_l) >= EGO_HALF_W + hw)


def ob_state(scn, ob, t):
    """ob.state(t), memoized on the scenario object: build_homotopy is rebuilt for
    every footprint / merge-step iteration and SSC samples every segment boundary
    twice and per candidate, so the same predictions were evaluated many times.
    Each entry keeps the obstacle object itself and is used only for that same
    object, so a reused id (Python recycles the addresses of freed predictions)
    can never return another agent's state; nuPlan's view() also clears the cache
    whenever it replaces the obstacle list. Before 2026-11-26 (175bc18) the key was
    (id(ob), t) only and view() returns the same scenario object every cycle, so
    stale or wrong agents' states were returned on nuPlan."""
    cache = scn.__dict__.setdefault("_state_cache", {})
    key = (id(ob), float(t))
    hit = cache.get(key)
    if hit is not None and hit[0] is ob:
        return hit[1]
    state = ob.state(t)
    cache[key] = (ob, state)
    return state


def shifted_plan_if_safe(scn, t0, X0_lon, X0_lat, prev_lon, prev_lat, dt, n_cert):
    """The previous plan shifted one cycle, if it continues from the current state,
    is collision-free (true footprints, including between samples) and keeps the
    PLANNING longitudinal margin (LON_MARGIN, read at call time: the nuPlan harness
    rescales it) to every obstacle ahead that the lane test puts in the lane of
    the plan or under its footprint, over the n_cert shifted rows the plan was
    certified for. An obstacle alongside at t0 sets no margin while it does not
    overlap the plan laterally (the corridor's alongside rule). Shared by the
    async HAE hold and the SSC fallback (two near-copies before 2026-11-26)."""
    from common import collision, held_step_collides, hold_width
    if prev_lon is None or len(prev_lon) < 2:
        return None
    lon, lat = prev_lon, prev_lat
    if not (np.allclose(lon[0], X0_lon, atol=1e-6, rtol=0) and np.allclose(lat[0], X0_lat, atol=1e-6, rtol=0)):
        return None
    lon, lat = lon[1:], lat[1:]
    occupied = nearest_lane(float(X0_lat[0]))
    if not getattr(scn, "allow_lane_change", True) and any(nearest_lane(offset) != occupied for offset in lat[:, 0]):
        return None
    if held_step_collides(scn.obstacles, t0, X0_lon, X0_lat, lon[0], lat[0], dt):
        return None
    # the alongside exemption is the corridor's rule for a plan that STAYS in the
    # ego's lane (build_homotopy: staying); a held lane-change plan gets none
    # (before 2026-11-26 it did, so a hold kept a lane change the planner itself
    # would have bounded on its approach rows)
    staying = nearest_lane(lat[-1, 0]) == nearest_lane(float(X0_lat[0]))
    beside = ({id(ob) for ob in scn.obstacles
               if alongside_at(ob, X0_lon[0], X0_lat[0], t0, ob_state(scn, ob, t0))}
              if staying else set())
    for k in range(len(lon)):
        t = t0 + (k + 1) * dt
        for ob in scn.obstacles:
            s_o, l_o, _ = ob_state(scn, ob, t)
            if getattr(ob, "all_lanes", False):
                l_o = lat[k, 0]                  # a stop line spans every lane
            if collision(lon[k, 0], lat[k, 0], s_o + getattr(ob, 'sh', 0.), l_o,
                         lon=getattr(ob, 'hold_length', LON_HALF), lat=hold_width(ob)):
                return None
            ds = s_o - lon[k, 0]
            if (k < n_cert and 0.0 <= ds < LON_MARGIN - 1e-2
                    and ob_in_lanes(ob, l_o, (nearest_lane(lat[k, 0]), lat[k, 0]))
                    and not (id(ob) in beside and not lateral_overlap(ob, l_o, lat[k, 0]))):
                return None
    return lon, lat


def lateral_overlap(obstacle, lateral, ego_lateral):
    width = getattr(obstacle, "half_w", None)
    return abs(lateral - ego_lateral) < EGO_HALF_W + (OBS_HALF_W if width is None else width)


LAT_ALONG_BUFFER, MIN_ROW_WIDTH = 1.0, 0.2   # m: slack on the longitudinal overlap of lateral_safe_rows, narrowest corridor it leaves


def lateral_safe_rows(scn, t0, ego_s, ego_l, ego_v, model, rows, distance):
    """Lateral rows (lo, hi), each (N,), that keep `distance` of free space between the ego's side and every
    obstacle it passes, intersected with `rows`. At step k an obstacle counts when it overlaps the ego's
    constant-speed station longitudinally (hold_length + LAT_ALONG_BUFFER) and is already laterally clear of the
    ego (no overlap at t0): one on the left bounds the row from above, one on the right from below. An obstacle in
    the ego's way is the corridor's business, and stop lines span every lane, so neither sets a row. A squeezed
    corridor is kept MIN_ROW_WIDTH wide around its middle."""
    N, dt = model.N, model.dt
    lo, hi = (np.array(r, float) for r in rows)
    stations = ego_s + max(float(ego_v), 0.0) * dt * np.arange(1, N + 1)
    for ob in scn.obstacles:
        if getattr(ob, "all_lanes", False):
            continue
        half_w = getattr(ob, "half_w", None)
        half_w = OBS_HALF_W if half_w is None else half_w
        reach = getattr(ob, "hold_length", LON_HALF) + LAT_ALONG_BUFFER
        need = EGO_HALF_W + half_w + distance
        for k in range(N):
            s_o, l_o, _ = ob_state(scn, ob, t0 + (k + 1) * dt)
            if abs(s_o + getattr(ob, "sh", 0.0) - stations[k]) >= reach or abs(l_o - ego_l) < EGO_HALF_W + half_w:
                continue
            if l_o > ego_l:
                hi[k] = min(hi[k], l_o - need)
            else:
                lo[k] = max(lo[k], l_o + need)
    narrow = hi - lo < MIN_ROW_WIDTH
    mid = 0.5 * (lo + hi)
    return np.where(narrow, mid - 0.5 * MIN_ROW_WIDTH, lo), np.where(narrow, mid + 0.5 * MIN_ROW_WIDTH, hi)


TTC_STOP_DECEL, TTC_STOP_LAG = 3.0, 0.4     # m/s^2, s: the stop that the TTC-aware margin always leaves reachable


def comfort_stop_station(ego_s, v0, dt, n):
    """(n,) ego station at steps 1..n of a stop that holds the speed for TTC_STOP_LAG, then brakes at
    TTC_STOP_DECEL: the closest a corridor bound may come before the QP (braking limit >= 4) is infeasible."""
    t = dt * np.arange(1, n + 1)
    v0 = max(float(v0), 0.0)
    braking = np.minimum(np.maximum(t - TTC_STOP_LAG, 0.0), v0 / TTC_STOP_DECEL)
    return ego_s + v0 * np.minimum(t, TTC_STOP_LAG) + v0 * braking - 0.5 * TTC_STOP_DECEL * braking ** 2


def lane_clear_dist(half_w: float | None = None) -> float:
    """Lateral distance from a lane centre beyond which the ego no longer
    overlaps an obstacle in that lane (same test as _in_lane)."""
    return EGO_HALF_W + EGO_EXTRA + (OBS_HALF_W if half_w is None else half_w) + LAT_BUFFER


def ob_in_lanes(ob, l_o: float, lanes) -> bool:
    """Obstacle `ob` (predicted lateral position l_o) constrains any lane in
    `lanes`. Obstacles flagged all_lanes (stop lines) constrain every lane."""
    if getattr(ob, "all_lanes", False):
        return True
    hw = getattr(ob, "half_w", None)
    return any(_in_lane(l_o, L, hw) for L in lanes)


def nearest_lane(l: float) -> float:
    return EGO_LANE if abs(l - EGO_LANE) <= abs(l - ADJ_LANE) else ADJ_LANE


def candidate_lanes(scn, ego_l):
    return (EGO_LANE, ADJ_LANE) if scn.allow_lane_change else (nearest_lane(ego_l),)


def corridor_lane(ego_l: float, target: float) -> float:
    """`current_lane` argument for build_homotopy: the lane other than the target
    if the ego still overlaps it (then both lanes constrain the station), else the
    target itself. For an ego in EGO_LANE this is the original behaviour."""
    other = ADJ_LANE if target == EGO_LANE else EGO_LANE
    return other if abs(ego_l - other) < lane_clear_dist() else target


def build_homotopy(scn: Scenario, ego_s: float, t0: float, l_target: float,
                   model, swept: bool = False, current_lane: float = EGO_LANE,
                   merge_step: int | None = None, big: float = 1e4,
                   rear=None, ego_l_path=None, ego_l=None) -> Homotopy:
    """
    Build a longitudinal corridor for a candidate target lane.

    Obstacles in the ego's *current* lane and the *target* lane both constrain
    the station, because while a lane change is in progress the ego must not
    drive through a leader in either lane.

    ``swept=False`` (single-stage):  S-L-T corridor.  For every horizon step the
        bound is evaluated at the obstacle's *predicted time*, so a moving leader
        is followed rather than treated as a wall.

    ``swept=True`` (decoupled path/speed stage):  the classic time-blind SL
        projection.  Each obstacle blocks its whole swept station interval, which
        collapses the upper bound to a constant wall at the obstacle's nearest
        station -- the well-known source of decoupling over-conservatism.

    An obstacle BEHIND the ego sets a lower bound only if it is a follower
        (``ob.follows``, default True): a same-direction vehicle that would run
        into the ego if it braked. Objects flagged follows=False (pedestrians,
        cyclists, cross traffic passing behind; set by the nuPlan replay) only
        made the corridor infeasible and forced an emergency stop in front of
        them. All synthetic obstacles keep the default.

    ``rear=(ego_l, reach)`` (given by the coupled planners): a follower already in
        the lane holding the ego centre cannot be avoided by not merging, so its
        lower bound is capped at ``reach`` (the station the ego reaches at full
        acceleration, reach_max): the corridor then asks the ego to pull away as
        hard as it can instead of turning infeasible and escalating to an
        emergency brake in front of the follower. Followers in a lane the ego is
        entering keep the hard bound (the ego must not cut in ahead of them).

    ``ego_l_path`` ((N,) planned ego lateral position per step, optional): lane
        membership alone is judged against lane CENTRES, so an ego whose centre is
        in its lane but whose footprint crosses the lane line (an aborted or
        partial lane change) ignored a vehicle in the neighbouring lane that was
        laterally within reach of the ego's actual footprint (nuPlan full matrix,
        2026-11-24: the dominant HAE collision, ego straddling the line and struck
        by an adjacent-lane follower). An obstacle laterally within
        lane_clear_dist of the planned ego position at step k also constrains step
        k; a follower included this way is capped at ``reach`` like an own-lane
        follower (the ego already overlaps it, so not merging cannot avoid it).
        The planners call this through solve_footprint_consistent, which
        re-solves until the plan satisfies the corridor of its own lateral path.

    ``ego_l`` (ego lateral position at t0; defaults to rear[0]): enables the
        ALONGSIDE rule for a candidate that stays in the lane the ego is in. An
        obstacle that at t0 already overlaps the ego longitudinally
        (0 <= s_o - ego_s < LON_HALF, one car length between centres) but not
        laterally (|l_o - ego_l| >= EGO_HALF_W + its half width, true geometry,
        without LAT_BUFFER) sets no upper bound at laterally separate samples: braking cannot
        separate two vehicles side by side, and the bound s_o - LON_MARGIN lies
        behind the ego, so every candidate was infeasible and HAE ran L4 (nuPlan,
        2026-11-26: adjacent-lane cars in narrow lanes inside the 0.2 m buffer,
        a pedestrian beside the ego). The rule is re-evaluated every cycle (the
        normal bound returns once the obstacle is ahead) and does NOT apply to a
        lane-change candidate, for which a vehicle alongside in the target lane
        is exactly what must block the merge.
    """
    N, dt = model.N, model.dt
    own = None if rear is None else nearest_lane(rear[0])
    if ego_l is None and rear is not None:
        ego_l = rear[0]
    staying = ego_l is not None and nearest_lane(ego_l) == l_target

    def alongside(ob):
        return staying and alongside_at(ob, ego_s, ego_l, t0, ob_state(scn, ob, t0))

    skip_ub = {id(ob) for ob in scn.obstacles if alongside(ob)}
    s_ub = np.full(N, ego_s + big)
    s_lb = np.full(N, ego_s - big)
    # A candidate that enters another lane must stay ahead of that lane's
    # followers over the whole horizon, not only the QP's hard window: with the
    # soft tail, lane changes in front of a faster follower were accepted whose
    # own plan drove through the follower 2-8 s later (overlap 5-41 m); the
    # follower then reached the hard window, every candidate became infeasible
    # and the ego braked in the target lane in front of it (nuPlan 2026-11-27:
    # 8 of the 12 windows with an at-fault contact for HAE but not for SSC or
    # no-HAE, also under oracle prediction). SSC's boxes are hard over the
    # horizon; this applies the same rule to the entered lane's followers.
    entering = (ego_l is not None and nearest_lane(ego_l) != l_target) or \
        (ego_l is None and current_lane != l_target)
    s_lb_hard = np.full(N, ego_s - big) if entering else None
    swept_lb = ego_s - big          # swept: followers frozen at their t0 station
    forward_gap0 = big
    # station at t0, once per obstacle (it was re-evaluated at every step k)
    station0 = {id(ob): ob_state(scn, ob, t0)[0] for ob in scn.obstacles}
    # TTC-aware margin: nuPlan's TTC metric projects the ego and every object at constant velocity,
    # so a leader is also kept ttc_tau seconds of CLOSING speed away, except that the bound never
    # comes closer than a comfortable stop (comfort_stop_station) leaves reachable
    ttc_tau = float(getattr(scn, "ttc_tau", 0.0) or 0.0)
    # safe distances that grow with speed: a leader is kept front_tau seconds of the ego's own speed away (same
    # comfortable-stop floor), a follower rear_tau seconds of its closing speed behind the ego
    front_tau = float(getattr(scn, "front_tau", 0.0) or 0.0)
    rear_tau = float(getattr(scn, "rear_tau", 0.0) or 0.0)
    ego_speed = max(float(getattr(scn, "ego_v", 0.0)), 0.0)
    # a leader or cut-in vehicle that is at least as fast as the ego is not closing: its margin shrinks to the current
    # gap (never below contact plus cutin_relax metres), so a faster vehicle that cuts in closer than LON_MARGIN does not
    # make the corridor infeasible and force a hard brake
    cutin_relax = float(getattr(scn, "cutin_relax", 0.0) or 0.0) if getattr(scn, "ego_v", None) is not None else 0.0
    # with cutin_gain the margin follows the relative speed instead of the current gap:
    # LON_MARGIN - cutin_gain * (v_obj - v_ego), between contact + cutin_relax and LON_MARGIN
    cutin_gain = float(getattr(scn, "cutin_gain", 0.0) or 0.0)
    if ttc_tau or front_tau:
        stop_station = comfort_stop_station(ego_s, ego_speed, dt, N)
    for k in range(N):
        t = t0 + (k + 1) * dt
        # Nominal construction is deliberately conservative and treats both lanes
        # as occupied throughout the horizon. L2 supplies a finite merge_step:
        # after that step only the target lane constrains longitudinal motion.
        if merge_step is not None and l_target != current_lane and k >= merge_step:
            lanes = {l_target}
        else:
            lanes = {current_lane, l_target}
        for ob in scn.obstacles:
            s_o, l_o, v_o = ob_state(scn, ob, t)
            by_lane = ob_in_lanes(ob, l_o, lanes)
            by_footprint = (not by_lane and ego_l_path is not None
                            and not getattr(ob, "all_lanes", False)
                            and abs(l_o - ego_l_path[k])
                            < lane_clear_dist(getattr(ob, "half_w", None)))
            if not (by_lane or by_footprint):
                continue
            s_o0 = station0[id(ob)]
            if s_o0 >= ego_s:
                # without a planned lateral path use the ego's current offset (as
                # SSC does), not the lane centre (2026-11-26)
                l_ego_k = (ego_l_path[k] if ego_l_path is not None
                           else ego_l if ego_l is not None else l_target)
                if id(ob) not in skip_ub or lateral_overlap(ob, l_o, l_ego_k):
                    margin = LON_MARGIN
                    if cutin_relax and v_o >= ego_speed and not getattr(ob, "all_lanes", False):
                        floor = getattr(ob, "hold_length", LON_HALF) + abs(getattr(ob, "sh", 0.0)) + cutin_relax
                        margin = min(LON_MARGIN, max(floor, LON_MARGIN - cutin_gain * (v_o - ego_speed) if cutin_gain
                                                     else s_o0 - ego_s))
                    bound = s_o - margin
                    if ttc_tau and not getattr(ob, "all_lanes", False):
                        bound -= min(ttc_tau * max(0.0, ego_speed - v_o), max(0.0, bound - stop_station[k]))
                    if front_tau and not getattr(ob, "all_lanes", False):
                        bound -= min(front_tau * ego_speed, max(0.0, bound - stop_station[k]))
                    s_ub[k] = min(s_ub[k], bound)
            elif getattr(ob, "follows", True):
                l_ego_k = (ego_l_path[k] if ego_l_path is not None
                           else ego_l if ego_l is not None else l_target)
                if id(ob) in skip_ub and not lateral_overlap(ob, l_o, l_ego_k):
                    continue                      # alongside, behind the ego's centre
                rear_gap = LON_MARGIN
                if rear_tau and not getattr(ob, "all_lanes", False):
                    rear_gap += rear_tau * max(0.0, v_o - ego_speed)
                lb = s_o + rear_gap
                if swept:   # frozen at its station at the first horizon step
                    swept_lb = max(swept_lb, ob_state(scn, ob, t0 + dt)[0] + rear_gap)
                capped = rear is not None and (by_footprint or ob_in_lanes(ob, l_o, {own}))
                if capped:
                    lb = min(lb, rear[1][k])
                s_lb[k] = max(s_lb[k], lb)
                if (s_lb_hard is not None and not capped and not getattr(ob, "all_lanes", False)
                        and ob_in_lanes(ob, l_o, {l_target})):
                    s_lb_hard[k] = max(s_lb_hard[k], lb)

    if swept:                       # collapse to a static wall (SL projection)
        # every obstacle frozen at its current position: the earliest (tightest)
        # upper bound of a leader, and the EARLIEST lower bound of a follower,
        # which lies behind the ego. Before 2026-11-26 lb = s_lb.max(), i.e. the
        # follower's position 8 s ahead, applied from step 0 -- a wall in front
        # of the ego that forced the decoupled baseline into AEB on nuPlan
        ub = s_ub.min()
        # every follower that constrains some step, frozen at its station at the
        # first horizon step. Leaders and followers differ ON PURPOSE: a leader's
        # wall is its earliest station over the steps it occupies the lane
        # (s_ub.min(), the classic time-blind SL projection: conservative, at most
        # as far as it really is); the same rule for a follower would put the
        # station it reaches only later -- far ahead -- in front of the ego. Not
        # s_lb.min(), which dropped the bound when one step had no follower, and
        # not the min over constrained steps (3f8b311), which for a follower that
        # enters the lane test only late put its station at that late step -- far
        # ahead of the ego -- in front of the ego from step 0
        lb = swept_lb
        s_ub[:] = ub
        s_lb[:] = lb

    initial_lanes = {current_lane, l_target}
    for ob in scn.obstacles:
        s_o0, l_o0, _ = ob_state(scn, ob, t0)
        if ob_in_lanes(ob, l_o0, initial_lanes) and s_o0 >= ego_s:
            forward_gap0 = min(forward_gap0, s_o0 - ego_s)
    if s_lb_hard is not None and (swept or not np.any(s_lb_hard > ego_s - big)):
        s_lb_hard = None
    return Homotopy(name=f"lane@{l_target:.1f}", l_target=l_target,
                    s_lb=s_lb, s_ub=s_ub, forward_gap0=forward_gap0, s_lb_hard=s_lb_hard)


def reach_max(x_lon, model, a_max: float | None = None, j_max: float = 5.0,
              backoff: float = 0.1, v_max: float = 33.33) -> np.ndarray:
    """(N,) station the ego reaches at steps 1..N accelerating as hard as the
    QP allows, minus a small backoff so a lower bound capped at it stays strictly
    feasible. 'As the QP allows' is the TIGHTENED QP: the
    ceiling 3 - SOLVE_MARGIN, the budget (octagon, A_BUDGET - SOLVE_MARGIN) less the
    steering cap on |a_l| (so with any planned lateral acceleration), and the
    speed limit; with a_max = 3 and no speed limit the capped bound could exceed
    what the solve can reach (late steps near v_max, or |a_l| > 5)."""
    if a_max is None:
        from coupled_planner import SOLVE_MARGIN, A_BUDGET, steering_caps
        from common import budget_room
        alat_cap, _ = steering_caps(np.zeros(6), 0.0, 8.0)
        a_max = min(3.0 - SOLVE_MARGIN, float(budget_room(alat_cap, A_BUDGET - SOLVE_MARGIN)))
    s, v, a = (float(x) for x in np.asarray(x_lon, float)[:3])
    out = np.empty(model.N)
    for k in range(model.N):
        target = a_max if v < v_max else 0.0
        j = float(np.clip((target - a) / model.dt, -j_max, j_max))
        v_next = v + a * model.dt + 0.5 * j * model.dt ** 2
        if v_next > v_max:
            # at the speed limit: advance at most at the current speed (a lower
            # bound of any motion that stays <= v_max from here), a = 0. Before,
            # v was clamped while s still integrated the acceleration on top.
            s += v * model.dt
            v, a = v_max, 0.0
            out[k] = s - backoff * (k + 1)
            continue
        s += v * model.dt + 0.5 * a * model.dt ** 2 + j * model.dt ** 3 / 6.0
        v = v_next
        a += j * model.dt
        out[k] = s - backoff * (k + 1)
    return out


def enumerate_homotopies(scn: Scenario, ego_s: float, t0: float, model,
                         ego_l: float | None = None, rear=None) -> list:
    """Candidate lanes. The corridor of every candidate also respects every lane
    the ego currently overlaps (corridor_lane); ego_l=None keeps the old
    behaviour (current lane = EGO_LANE)."""
    lanes = candidate_lanes(scn, EGO_LANE if ego_l is None else ego_l)
    # ego_l also reaches build_homotopy, so the alongside rule and (with rear) the
    # own-lane follower cap apply here too (they did not before 2026-11-26)
    return [build_homotopy(scn, ego_s, t0, L, model,
                           current_lane=EGO_LANE if ego_l is None else corridor_lane(ego_l, L),
                           rear=rear, ego_l=ego_l)
            for L in lanes]


def homotopy_builders(scn: Scenario, ego_s: float, t0: float, model,
                      ego_l: float, rear=None) -> list:
    """The candidates of enumerate_homotopies as (l_target, build) pairs, where
    build(ego_l_path) returns the corridor for a given planned lateral path (None:
    lane membership only). Used with solve_footprint_consistent."""
    lanes = candidate_lanes(scn, ego_l)
    return [(L, (lambda path, L=L: build_homotopy(
                scn, ego_s, t0, L, model, current_lane=corridor_lane(ego_l, L),
                rear=rear, ego_l_path=path)))
            for L in lanes]
