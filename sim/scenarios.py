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


def make_scenario_A(rng=None, noise=0.0) -> Scenario:
    """Parallel Blocking Trap."""
    j = (lambda s: rng.uniform(-noise, noise) if (rng is not None and noise) else 0.0)
    return Scenario(
        name="A_parallel_blocking_trap",
        ego_s=0.0, ego_v=16.7,
        obstacles=[
            # near slow leader in ego lane
            Obstacle(s0=20.0 + j(0), v=8.3 + 0.3 * j(0), lane0=EGO_LANE),
            # fast approacher from the blind spot of the adjacent lane:
            # the adjacent lane *looks* open ahead (a snapshot is fooled) but B
            # closes the gap in time, so the overtake corridor is infeasible.
            Obstacle(s0=-4.0 + j(0), v=26.0 + 0.3 * j(0), lane0=ADJ_LANE),
        ],
        allow_lane_change=True, sim_T=5.0,
    )


def make_scenario_B(rng=None, noise=0.0) -> Scenario:
    """Aggressive cut-in: comfort braking is insufficient, emergency braking is feasible."""
    j = (lambda s: rng.uniform(-noise, noise) if (rng is not None and noise) else 0.0)
    t_cut = 0.4 + (0.2 * j(0) if noise else 0.0)
    return Scenario(
        name="B_aggressive_cut_in",
        ego_s=0.0, ego_v=16.7,
        obstacles=[
            # Cuts in 19 m ahead at 8 m/s. The safety-priority emergency QP can
            # stop safely, while the comfort-bounded nominal planner is too weak.
            # comfort corridor is infeasible, so a bare QP gives up.
            Obstacle(s0=19.0 + j(0), v=8.0 + 0.3 * j(0), lane0=ADJ_LANE,
                     t_cut=max(0.0, t_cut), lane1=EGO_LANE, a_after=0.0),
        ],
        allow_lane_change=False, sim_T=5.0,
    )


def make_scenario_E(rng=None, noise=0.0) -> Scenario:
    """Severe cut-in that requires the optimizer-independent L4 stop."""
    j = (lambda: rng.uniform(-noise, noise) if (rng is not None and noise) else 0.0)
    return Scenario(
        name="E_minimum_risk_stop",
        ego_s=0.0, ego_v=16.7,
        obstacles=[
            Obstacle(s0=16.0 + j(), v=8.0 + 0.2 * j(), lane0=ADJ_LANE,
                     t_cut=0.4, lane1=EGO_LANE, a_after=0.0),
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
    j = (lambda: rng.uniform(-noise, noise) if (rng is not None and noise) else 0.0)
    return Scenario(
        name="D_topology_reconstruction",
        ego_s=0.0, ego_v=12.0,
        obstacles=[
            Obstacle(s0=20.0 + j(), v=5.0 + 0.2 * j(), lane0=EGO_LANE),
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


def _in_lane(l_obs: float, l_lane: float) -> bool:
    return abs(l_obs - l_lane) < LAT_HALF + 0.5


def build_homotopy(scn: Scenario, ego_s: float, t0: float, l_target: float,
                   model, swept: bool = False, current_lane: float = EGO_LANE,
                   merge_step: int | None = None, big: float = 1e4) -> Homotopy:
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
    """
    N, dt = model.N, model.dt
    s_ub = np.full(N, big)
    s_lb = np.full(N, ego_s - big)
    forward_gap0 = big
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
            s_o, l_o, _ = ob.state(t)
            if not any(_in_lane(l_o, L) for L in lanes):
                continue
            s_o0, _, _ = ob.state(t0)
            if s_o0 >= ego_s:
                s_ub[k] = min(s_ub[k], s_o - LON_MARGIN)
            else:
                s_lb[k] = max(s_lb[k], s_o + LON_MARGIN)

    if swept:                       # collapse to a static wall (SL projection)
        ub = s_ub.min()
        lb = s_lb.max()
        s_ub[:] = ub
        s_lb[:] = lb

    initial_lanes = {current_lane, l_target}
    for ob in scn.obstacles:
        s_o0, l_o0, _ = ob.state(t0)
        if any(_in_lane(l_o0, L) for L in initial_lanes) and s_o0 >= ego_s:
            forward_gap0 = min(forward_gap0, s_o0 - ego_s)
    return Homotopy(name=f"lane@{l_target:.1f}", l_target=l_target,
                    s_lb=s_lb, s_ub=s_ub, forward_gap0=forward_gap0)


def enumerate_homotopies(scn: Scenario, ego_s: float, t0: float, model) -> list:
    lanes = [EGO_LANE]
    if scn.allow_lane_change:
        lanes.append(ADJ_LANE)
    return [build_homotopy(scn, ego_s, t0, L, model) for L in lanes]
