"""The project's planners (coupled HAE, asynchronous HAE, coupled without HAE, SSC)
as nuPlan devkit planners, for the official closed-loop simulation and metrics.

Frame. At the first iteration the route centerline is taken from the map exactly as
PDM-Closed does it (starting lane, then a Dijkstra search over the on-route lane
graph; tuplan_garage AbstractPDMPlanner) and frozen for the scenario. It is curved:
turns and intersections are planned in this curvilinear S-L frame (RefLine of the
replay harness: nearest-point projection with the local tangent). Keeping one frame
keeps the planners' internal state (previous plan, stall counter, asynchronous
mode) consistent across cycles.

Inputs per planning cycle, as in sim/nuplan_replay.py (main setting): every tracked
object's observed past positions are projected onto the frame and the replay's
ReplayScenario.view builds the planner's obstacles (past-only constant-velocity
estimate over 0.6 s, observed-heading box extents, follower rules). Desired speed is
the map speed limit at the ego (derived lane cache), else 1.05 x the ego's recent
speed, clipped to [5, 22] m/s, and capped by a curvature speed limit. A lane change
is offered on one side, chosen at the first iteration from the map's lane graph (the
side whose route lanes have a neighbour lane, `adjacent_edges`, over the larger share
of the look-ahead), and allowed on a cycle only while route lanes with a neighbour
on that side cover 95 % of the look-ahead from the ego (lane connectors inside
intersections have none, so no lane change is offered into turn pockets). Red traffic lights on the route become a stop line at the start of the red
lane connector (the replay used the expert's stop points instead; here nothing
from the future is used). Stop signs are not modelled (nor are they by PDM-Closed).

Cadence. The planners are designed for a 0.2 s cycle; the simulator calls every
0.1 s, so the planner re-plans on every second call and returns its last
trajectory in between.
"""
from __future__ import annotations

import logging
import os
import sys
import time
import warnings
from types import SimpleNamespace
from typing import List, Optional, Type

import numpy as np

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from tuplan_garage.planning.simulation.planner.pdm_planner.abstract_pdm_planner import AbstractPDMPlanner
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import (
    get_drivable_area_map,
)
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.graph_search.dijkstra import Dijkstra

logger = logging.getLogger(__name__)

SIM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SIM_DIR not in sys.path:
    sys.path.insert(0, SIM_DIR)

import nuplan_replay as R                      # noqa: E402  (project modules)
from common import TripleIntegrator           # noqa: E402
from nuplan_official.brake_intent import BrakeIntentTrajectory, CREEP_V
from nuplan_official import static_bypass as bypass

DT_PLAN = 0.2
# Trajectory stitching (as Apollo / Autoware): while the tracked ego stays within
# these tolerances of the previous plan's state at the current time, re-plan from
# the measured position with the plan's speeds and accelerations; otherwise from
# the measured state.
STITCH_DS, STITCH_DL, STITCH_DV = 1.0, 0.5, 1.0     # m, m, m/s
CREEP_STEPS = 10   # a plan below CREEP_V for 2 s is executed as a stop
MIN_STEP = 0.3        # m per planning step below which the plan defines no heading
KAPPA_MAX = 0.2       # 1/m, about the Pacifica's minimum turning radius
A_LAT_CURVE = 3.0     # m/s^2: centripetal acceleration allowed in curves (the planners' comfort a_max)
B_CURVE = 2.0         # m/s^2: comfortable deceleration that anticipates a curve
CURVE_LOOKAHEAD = 80.0  # m
V_DES_MIN, V_DES_MAX = 5.0, 22.0
FALLBACK_DECEL = 4.0  # m/s^2 of the braking plan after a planner exception
SEARCH_DEPTH = 30
_PROCESS_SETTINGS = None


def _init_project(d0: float, escape_ms: float) -> None:
    """The replay's main-setting globals (margin, lane-membership buffer, async
    escape delay), applied once per process."""
    global _PROCESS_SETTINGS
    requested = (float(d0), float(escape_ms))
    if not np.all(np.isfinite(requested)) or min(requested) < 0.:
        raise ValueError(f"Invalid (d0, escape_ms): {requested}")
    if _PROCESS_SETTINGS is None:
        warnings.filterwarnings("ignore")
        np.seterr(all="ignore")
        R._init(dict(d0=d0, lat_buffer=R.LAT_BUFFER, escape_ms=escape_ms))
        _PROCESS_SETTINGS = requested
    elif requested != _PROCESS_SETTINGS:
        raise ValueError(f"Worker already uses (d0, escape_ms)={_PROCESS_SETTINGS}; run {requested} in a separate process")


_VARIANTS = ("hae", "async_hae", "no_hae", "ssc")
_COMFORT_VARIANTS = ("hae", "no_hae", "async_hae")


def _planner_class(variant: str, qp_limits: Optional[dict] = None):
    """The project's planner class; qp_limits (a_max, j_max) tighten the nominal QP
    bounds only (the escape levels keep their authority).

    The limits go into a second QP used only by _solve_candidates (the nominal
    and L1 solves); self.qp keeps the default limits for L2 (merge_topology) and
    L3 (the emergency solve). Before, the limits were put into QP_KW, i.e. into
    the one QP every level solves, so an L3 stop could ramp only at the comfort
    jerk."""
    import inspect
    from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE, make_qp
    from async_coupled_planner import CoupledAsyncHAE
    from ssc_planner import SSCPlanner
    cls = {"hae": CoupledSingleStageHAE, "async_hae": CoupledAsyncHAE,
           "no_hae": CoupledSingleStage, "ssc": SSCPlanner}[variant]
    if not qp_limits:
        return cls
    limits = dict(qp_limits)
    a_min = limits.pop("a_min", None)     # a solve argument, not a QP constructor one
    if variant == "async_hae":
        return _async_comfort_class(cls, qp_limits, limits, a_min)

    def __init__(self, model, *args, **kwargs):
        cls.__init__(self, model, *args, **kwargs)
        self.qp_comfort = make_qp(model, **{**cls.QP_KW, **limits})

    solve_signature = inspect.signature(cls._solve_candidates)

    def _solve_candidates(self, *args, **kwargs):
        # nominal and L1 braking bound, unless the caller passed amin (by name or position)
        if a_min is not None and "amin" not in solve_signature.bind(self, *args, **kwargs).arguments:
            kwargs["amin"] = a_min
        full, self.qp = self.qp, self.qp_comfort
        try:
            return cls._solve_candidates(self, *args, **kwargs)
        finally:
            self.qp = full

    return type(cls.__name__ + "Comfort", (cls,), {"__init__": __init__, "COMFORT_LIMITS": dict(qp_limits),
                                                   "_solve_candidates": _solve_candidates})


def _async_comfort_class(cls, qp_limits, limits, a_min):
    """HAE-async with the comfort limits: its L0 / L1 fast solves run on a second QP
    with the limits (same iteration cap, no backstop), L2 and L3 on the full QP, and
    its off-loop ladder is HAE-sync's comfort variant with the same limits, so that
    the levels it chooses are decided under the same nominal limits."""
    from coupled_planner import make_qp, DirectCoupledOSQP

    def __init__(self, model, *args, **kwargs):
        cls.__init__(self, model, *args, **kwargs)
        self.qp_comfort = make_qp(model, prepare_backstop=False, **limits)
        if isinstance(self.qp_comfort, DirectCoupledOSQP):
            self.qp_comfort.set_max_iter(cls.PRIMARY_ITERS)
        else:
            self.qp_comfort.osqp_max_iter = cls.PRIMARY_ITERS
        oracle = self._oracle
        self._oracle = _planner_class("hae", qp_limits)(model, oracle.v_des, sharp_aeb=oracle.sharp_aeb)

    def _fast_solve(self, scn, X0_lon, t0, x6, mode, v_des):
        if mode not in (0, 1):
            return cls._fast_solve(self, scn, X0_lon, t0, x6, mode, v_des)
        full, self.qp = self.qp, self.qp_comfort
        try:
            return cls._fast_solve(self, scn, X0_lon, t0, x6, mode, v_des)
        finally:
            self.qp = full

    attrs = {"__init__": __init__, "COMFORT_LIMITS": dict(qp_limits), "_fast_solve": _fast_solve}
    if a_min is not None:
        attrs["NOMINAL_AMIN"] = float(a_min)
    return type(cls.__name__ + "Comfort", (cls,), attrs)


def _category(obj) -> str:
    return obj.tracked_object_type.name.lower()


class HAENuPlanPlanner(AbstractPDMPlanner):
    """nuPlan planner around one of the project's S-L planners."""

    requires_scenario: bool = False

    def __init__(self, variant: str = "hae", map_radius: float = 50.0,
                 d0: float = R.DEFAULT_D0, escape_ms: float = R.ESCAPE_MS_DEFAULT,
                 comfort_a_max: Optional[float] = None, comfort_j_max: Optional[float] = None,
                 comfort_a_min: Optional[float] = None, comfort_ref_rise: Optional[float] = None, *, sharp_aeb: bool = False,
                 static_bypass: bool = False):
        super().__init__(map_radius)
        if variant not in _VARIANTS:
            raise ValueError(f"variant must be one of {_VARIANTS}, got {variant!r}")
        if not isinstance(sharp_aeb, bool) or (sharp_aeb and variant not in ('hae', 'async_hae')):
            raise ValueError('sharp_aeb must be boolean and is only supported by HAE emergency QPs')
        self._sharp_aeb = sharp_aeb
        if not isinstance(static_bypass, bool) or (static_bypass and variant not in ('hae', 'ssc')):
            raise ValueError('static_bypass is supported only by the synchronous HAE and SSC adapters')
        self._static_bypass = static_bypass
        if variant not in _COMFORT_VARIANTS and any(value is not None for value in
                                (comfort_a_max, comfort_j_max, comfort_a_min, comfort_ref_rise)):
            raise ValueError(f"comfort limits are implemented for {_COMFORT_VARIANTS}, not {variant!r}")
        self._variant = variant
        self._d0, self._escape_ms = d0, escape_ms
        self._qp_limits = {key: float(val) for key, val in
                           (("a_max", comfort_a_max), ("j_max", comfort_j_max), ("a_min", comfort_a_min),
                            ("ref_rise", comfort_ref_rise))
                           if val is not None}

    def __getstate__(self):
        """The simulation log pickles the planner; solver objects (OSQP, Clarabel)
        and map handles cannot be pickled and are not needed to read the log."""
        # every constructor setting must be kept: the devkit also pickles the planner
        # to hand it to the Ray workers (a setting left out is silently lost there)
        keep = ("_variant", "_d0", "_escape_ms", "_qp_limits", "_sharp_aeb", "_static_bypass",
                "_map_radius", "_iteration", "stats")
        return {k: v for k, v in self.__dict__.items() if k in keep}

    # ------------------------------------------------------------------ API
    def name(self) -> str:
        return f"HAENuPlanPlanner[{self._variant}]"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks  # type: ignore

    def initialize(self, initialization: PlannerInitialization) -> None:
        _init_project(self._d0, self._escape_ms)
        self._iteration = 0
        self._map_api = initialization.map_api
        self._load_route_dicts(initialization.route_roadblock_ids)
        self._lmap = R.LaneMap(self._map_api.map_name)
        self._model = TripleIntegrator(N=40, dt=DT_PLAN)
        self._planner = self._new_planner()
        self._ref = None
        self._last_traj: Optional[InterpolatedTrajectory] = None
        self._prev_plan = None          # (t, lon, lat) of the last plan, planner frame
        self._t0_us: Optional[int] = None
        self._home = SimpleNamespace(lane=0.0, since=-np.inf)
        self.stats = dict(cycles=0, latency_ms=[], levels=[], call_ms=[],
                  callback_replan_ms=[], callback_cached_ms=[])

    def _new_planner(self):
        options = {'sharp_aeb': True} if self._sharp_aeb else {}
        return _planner_class(self._variant, self._qp_limits)(self._model, **options)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        started = time.perf_counter()
        ego, _ = current_input.history.current_state
        if self._iteration == 0:
            self._route_roadblock_correction(ego)
            self._build_frame(ego, current_input)
        replan = (self._iteration % 2 == 0) or self._last_traj is None
        self._iteration += 1
        if replan:
            self._last_traj = self._plan(current_input, ego)
        self.stats['callback_replan_ms' if replan else 'callback_cached_ms'].append((time.perf_counter() - started) * 1e3)
        return self._last_traj

    # ---------------------------------------------------------------- frame
    def _build_frame(self, ego: EgoState, current_input: PlannerInput) -> None:
        self._drivable_area_map = get_drivable_area_map(self._map_api, ego, self._map_radius)
        lane = self._get_starting_lane(ego)
        roadblocks = list(self._route_roadblock_dict.values())
        ids = list(self._route_roadblock_dict.keys())
        start = int(np.argmax(np.array(ids) == lane.get_roadblock_id()))
        window = roadblocks[start:start + SEARCH_DEPTH]
        route_plan, _ = Dijkstra(lane, list(self._route_lane_dict.keys())).search(window[-1])
        xy, lanes = [], []
        for ln in route_plan:
            pts = np.array([[p.x, p.y] for p in ln.baseline_path.discrete_path])
            lanes.append((ln, len(xy)))
            xy.extend(pts.tolist())
        xy = np.array(xy)
        # consecutive lanes share their end points: drop repeated points, else the
        # start heading came from a zero-length segment (atan2(0, 0) = east)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-3])
        index = np.cumsum(keep) - 1                     # old -> new index (lane offsets)
        xy = xy[keep]
        lanes = [(ln, int(index[min(k, len(index) - 1)])) for ln, k in lanes]
        c = np.array([ego.center.x, ego.center.y])
        i0 = int(np.argmin(np.linalg.norm(xy - c, axis=1)))
        # s = 0 at the centerline point nearest the ego centre: RefLine puts s = 0
        # at its first point and extends 60 m backwards along the start heading
        xy_fwd = xy[i0:] if len(xy) - i0 >= 2 else xy[-2:]
        self._ref = R.RefLine(xy_fwd, self._end_heading(xy_fwd, first=True),
                              self._end_heading(xy_fwd, first=False))
        # signed curvature of the reference line (left turn > 0), lightly smoothed:
        # the Frenet conversion below needs it
        self._kappa = R.ref_curvature(self._ref)
        # red lights: start station of every lane connector on the centerline
        self._connector_s = {}
        for ln, k in lanes:
            if k + 1 >= i0 and ln.id in self._route_lane_dict:
                p0 = ln.baseline_path.discrete_path[0]
                s, l, _ = self._ref.project(np.array([[p0.x, p0.y]]))
                if abs(float(l[0])) < 1.0:
                    self._connector_s[str(ln.id)] = float(s[0])
        # lane-change availability from the map's lane graph: the s-range of every
        # route lane on the reference line and whether it has a neighbour lane on
        # the left / right (adjacent_edges; lane connectors in intersections have
        # none). The replay's geometric test (an aligned centreline 3-4 m to the
        # side) also accepted the start of turn pockets and offered lane changes
        # into them.
        self._lane_ranges = []
        for ln, k in lanes:
            dp = ln.baseline_path.discrete_path
            s_a, _, _ = self._ref.project(np.array([[dp[0].x, dp[0].y], [dp[-1].x, dp[-1].y]]))
            left, right = ln.adjacent_edges
            self._lane_ranges.append((float(s_a[0]), float(s_a[1]), {+1: left is not None, -1: right is not None}))
        # lane-change side, fixed for the scenario (the planners model the
        # adjacent lane at -l; mirror when it is on the left, as the replay does)
        # the same look-ahead as _allow_lc (from the desired speed, not the start
        # speed: from rest the side was chosen on 40 m and could be one whose lane
        # ends just after, which then never allowed a lane change)
        s_need = self._s_need(self._v_des(ego, current_input, 0.0))
        cov = {k: self._adjacent_fraction(0.0, s_need, k) for k in (+1, -1)}
        side = max(cov, key=lambda k: (cov[k], -k))
        self._side = side
        self._sgn = -1.0 if side == +1 else 1.0
        self.stats["ref_xy"] = self._ref.P[::4].tolist()
        self.stats["side"] = side
        if self._static_bypass:
            self._base_ref, self._base_stops = self._ref, self._connector_s.copy()
            self._bypass_edges = tuple(route_plan)
            self._bypass_end, self._bypass_check = None, -np.inf
            self._bypass_map_center = None
            self.stats['bypass_entered'] = self.stats['bypass_step_rejected'] = 0

    def _set_reference(self, ref):
        self._ref = ref
        self._kappa = R.ref_curvature(ref)
        self._connector_s = {key: float(ref.project(bypass.reference_xy(self._base_ref, [station]))[0][0])
                             for key, station in self._base_stops.items()} if ref is not self._base_ref else self._base_stops.copy()
        self._prev_plan = None
        self._home = SimpleNamespace(lane=0., since=-np.inf)
        self._planner = self._new_planner()

    def _update_bypass(self, current_input, ego, t_now):
        center = np.array([ego.center.x, ego.center.y])
        along, lateral, _ = self._base_ref.project(center)
        station = float(along[0])
        if self._bypass_end is not None:
            if station > self._bypass_end + ego.car_footprint.length / 2.:
                self._set_reference(self._base_ref)
                self._bypass_end = None
            return
        if t_now + .001 < self._bypass_check or abs(lateral[0]) > 1. or ego.dynamic_car_state.rear_axle_velocity_2d.x < 0.:
            return
        self._bypass_check = t_now + .4
        length, width = ego.car_footprint.length, ego.car_footprint.width
        blockers, occupied = bypass.observed_boxes(current_input.history, self._base_ref, station, width)
        if not blockers or self._red_stops(current_input, station):
            return
        if self._bypass_map_center is None or np.linalg.norm(center - self._bypass_map_center) > 12.:
            try:
                self._bypass_center_area, self._bypass_surface = bypass.nudge_surface(self._map_api, ego.center, self._bypass_edges, width)
            except (KeyError, ValueError, bypass.shapely.errors.GEOSException):
                return
            self._bypass_map_center = center
        path = bypass.find_bypass(self._base_ref, station, blockers, self._bypass_surface,
            length=length, width=width, occupied=occupied, center_area=self._bypass_center_area)
        if path is not None:
            ref, self._bypass_end = bypass.splice_reference(self._base_ref, path)
            self._set_reference(ref)
            self.stats['bypass_entered'] += 1

    @staticmethod
    def _end_heading(xy, first: bool, min_len: float = 0.5) -> float:
        """Heading of the first (or last) segment at least min_len long."""
        pts = xy if first else xy[::-1]
        d = np.linalg.norm(pts - pts[0], axis=1)
        j = int(np.argmax(d >= min_len)) if np.any(d >= min_len) else len(pts) - 1
        v = (pts[j] - pts[0]) * (1.0 if first else -1.0)
        return float(np.arctan2(v[1], v[0]))

    def _s_need(self, v_des: float) -> float:
        return max(40.0, v_des * R.HORIZON_T)

    def _adjacent_fraction(self, s0: float, length: float, side: int) -> float:
        """Fraction of [s0, s0 + length] on the reference line covered by route
        lanes that have a neighbour lane on `side` (+1 left, -1 right)."""
        ss = np.arange(s0, s0 + length, 2.0)
        ok = 0
        for s in ss:
            for a, b, adj in self._lane_ranges:
                if a - 1e-3 <= s <= b + 1e-3:
                    ok += bool(adj[side])
                    break
        return ok / max(1, len(ss))

    def _allow_lc(self, s_ego: float, v_des: float) -> bool:
        return self._adjacent_fraction(s_ego, self._s_need(v_des), self._side) >= 0.95

    # ----------------------------------------------------------- per cycle
    def _kappa_at(self, s: float) -> float:
        i = int(np.clip(np.searchsorted(self._ref.s, s), 0, len(self._ref.s) - 1))
        return float(self._kappa[i])

    def _ego_sl(self, ego: EgoState):
        """Ego state in the curvilinear frame. World velocity v and acceleration a
        of the centre are converted with the Frenet kinematics of a reference line
        of curvature kappa (offset l, k = 1 - kappa l):
            s' = v.T / k,  l' = v.n,
            s'' = (a.T + 2 kappa s' l') / k,  l'' = a.n - kappa k s'^2
        (terms in kappa' dropped). a is inertial: without the centripetal
        correction a turn reads as a lateral acceleration and the planner steers
        across the curve."""
        c = np.array([[ego.center.x, ego.center.y]])
        s, l, T = self._ref.project(c)
        s, l, T = float(s[0]), float(l[0]), T[0]
        n = np.array([-T[1], T[0]])
        h = ego.center.heading
        rot = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        v = rot @ np.array([ego.dynamic_car_state.center_velocity_2d.x,
                            ego.dynamic_car_state.center_velocity_2d.y])
        # the devkit reports the acceleration in the rotating body frame; the
        # inertial acceleration adds omega x v (the centripetal part of a turn)
        omega = float(ego.dynamic_car_state.angular_velocity)
        a = rot @ np.array([ego.dynamic_car_state.center_acceleration_2d.x,
                            ego.dynamic_car_state.center_acceleration_2d.y]) \
            + omega * np.array([-v[1], v[0]])
        kap = self._kappa_at(s)
        k = max(1.0 - kap * l, 0.2)
        s_d = max(0.0, float(v @ T) / k)
        l_d = float(v @ n)
        s_dd = (float(a @ T) + 2.0 * kap * s_d * l_d) / k
        l_dd = float(a @ n) - kap * k * s_d ** 2
        self._dbg = dict(a_n=float(a @ n), a_t=float(a @ T), cent=kap * k * s_d ** 2, kap=kap, yaw_err=float(np.angle(np.exp(1j * (h - np.arctan2(T[1], T[0]))))))
        sg = self._sgn
        X_lon = np.array([s, s_d, s_dd])
        X_lat = np.array([sg * l, sg * l_d, sg * l_dd])
        return X_lon, X_lat

    def _agents(self, current_input: PlannerInput, t_now: float, s_ego: float):
        tracks = {}
        # time each observation by the simulation clock (the ego state stored with
        # it), not by the object's metadata: the devkit's reactive IDM agents keep
        # their initial metadata, so every sample of a track had the same time and
        # the past-only velocity fit failed (all reactive runs, 2026-11-28)
        hist = current_input.history
        for ego_k, obs in zip(hist.ego_states, hist.observations):
            tt = (ego_k.time_point.time_us - self._t0_us) * 1e-6
            for o in obs.tracked_objects.tracked_objects:
                rec = tracks.setdefault(o.track_token, dict(cat=_category(o), L=o.box.length,
                                                             W=o.box.width, r=[]))
                rec["r"].append((tt, o.center.x, o.center.y, o.center.heading))
        agents = []
        for tok, tr in tracks.items():
            r = np.array(sorted(set(tr["r"])))
            r = r[np.isfinite(r).all(axis=1) & (r[:, 0] <= t_now + 1e-6)]    # a non-finite box breaks the CV fit
            if len(r) == 0:
                continue
            s, l, _ = self._ref.project(r[:, 1:3])
            lim = 8.0 + 0.5 * np.hypot(tr["L"], tr["W"])
            if abs(l[-1]) > lim:
                continue
            a = SimpleNamespace(t=r[:, 0], s=s, l=self._sgn * l, L=tr["L"], W=tr["W"], cat=tr["cat"],
                                observed_yaw=np.unwrap(r[:, 3]), reactive=False, sim=None, hist=[],
                                static_cat=tr["cat"] in R.STATIC_CATS)
            agents.append(a)
        return agents

    def _red_stops(self, current_input: PlannerInput, s_ego: float):
        stops = []
        for data in current_input.traffic_light_data or []:
            key = str(data.lane_connector_id)
            if data.status == TrafficLightStatusType.RED and key in self._connector_s:
                s_line = self._connector_s[key]
                if s_line > s_ego + 0.5 * R.EGO_L:          # front bumper not past the line
                    # the planners keep the ego centre LON_MARGIN behind an obstacle's
                    # station: put it so that the front bumper stops at the line
                    stops.append(R.VirtualStop(s_line - 0.5 * R.EGO_L + R.lon_margin(), np.inf))
        return stops

    def _v_des(self, ego: EgoState, current_input: PlannerInput, s_ego: float) -> float:
        i = int(np.clip(np.searchsorted(self._ref.s, s_ego), 0, len(self._ref.s) - 1))
        vlim = self._lmap.speed_limit(self._ref.P[i], self._ref.T[i])
        if not np.isfinite(vlim):
            now = ego.time_point.time_us
            recent = [e.dynamic_car_state.speed for e in current_input.history.ego_states
                      if now - e.time_point.time_us <= 1_000_000]
            vlim = 1.05 * max(recent)
        v = float(np.clip(vlim, V_DES_MIN, V_DES_MAX))
        return min(v, self._v_curve(s_ego))

    def _v_curve(self, s_ego: float) -> float:
        """Curvature speed limit of the reference line ahead, as a map layer would
        supply it: v <= sqrt(A_LAT_CURVE / |kappa|) at every station, reachable by
        braking at B_CURVE from the ego's station (so the limit is anticipated).
        The planners' acceleration budget is stated in the locally straight Frenet
        frame and contains no centripetal term (paper, Section V-G)."""
        m = (self._ref.s >= s_ego) & (self._ref.s <= s_ego + CURVE_LOOKAHEAD)
        if not np.any(m):
            return np.inf
        kap = np.maximum(np.abs(self._kappa[m]), 1e-6)
        v_at = np.sqrt(A_LAT_CURVE / kap)
        return float(np.min(np.sqrt(v_at ** 2 + 2.0 * B_CURVE * (self._ref.s[m] - s_ego))))

    def _plan(self, current_input: PlannerInput, ego: EgoState) -> InterpolatedTrajectory:
        if self._t0_us is None:
            self._t0_us = ego.time_point.time_us
        t_now = (ego.time_point.time_us - self._t0_us) * 1e-6
        if self._static_bypass:
            self._update_bypass(current_input, ego, t_now)
        detouring = self._static_bypass and self._bypass_end is not None
        X_lon, X_lat = self._ego_sl(ego)
        stitched = False
        if not detouring:
            X_lon, X_lat, stitched = self._stitch(t_now, X_lon, X_lat)
        v_des = self._v_des(ego, current_input, X_lon[0])
        if detouring:
            v_des = min(3., v_des)
        scn = R.ReplayScenario(self._agents(current_input, t_now, X_lon[0]),
                               self._red_stops(current_input, X_lon[0]), "cv", name="N",
                               ego_s=float(X_lon[0]), ego_v=float(X_lon[1]),
                               allow_lane_change=not detouring and self._allow_lc(X_lon[0], v_des),
                               sim_T=R.SIM_T, desired_speed=v_des, min_avg_speed=0.0)
        scn.ref, scn.sgn = self._ref, self._sgn
        scn.curvature = R.curvature_function(self._ref, self._sgn)   # centripetal term of the budget
        scn.home_lane, scn.home_since = self._home.lane, self._home.since
        tic = time.perf_counter()
        t_view = tic
        try:
            view = scn.view(X_lon[0], X_lat[0], t_now)
            self._home.lane, self._home.since = scn.home_lane, scn.home_since
            t_view = time.perf_counter()
            lon, lat, info = self._planner.plan(view, X_lon, X_lat, t_now)
            if lon is not None and not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat))):
                raise FloatingPointError("non-finite plan")
        except Exception as err:        # a planner failure must not end the scenario (it would drop out of the score)
            logger.warning("%s: plan failed at t=%.1f (%s: %s); braking", self.name(), t_now,
                           type(err).__name__, err)
            self.stats["failures"] = self.stats.get("failures", 0) + 1
            view, (lon, lat), info = scn, self._brake(X_lon, X_lat), {'brake_intent': 'fallback_brake'}
        self.stats["cycles"] += 1
        # primary-loop latency: building the view plus the planner's own cycle time,
        # which for the asynchronous schedule excludes the off-loop escape solve
        # (CoupledAsyncHAE subtracts it as background_ms, as in nuplan_replay.py).
        # Timing the whole call counted that solve in the primary loop for async HAE;
        # call_ms covers view + inner plan, including escape.
        toc = time.perf_counter()
        plan_ms = info.get("latency_ms", (toc - t_view) * 1e3)
        self.stats["latency_ms"].append((t_view - tic) * 1e3 + float(plan_ms))
        self.stats.setdefault("call_ms", []).append((toc - tic) * 1e3)
        self.stats["levels"].append(int(info.get("escape_level", 0)))
        brake_intent = info.get('brake_intent') or ('aeb_active' if info.get('aeb') else None)
        ahead = [(float(o.state(t_now)[0]), float(o.state(t_now)[1]), type(o).__name__)
                 for o in view.obstacles if o.state(t_now)[0] >= X_lon[0]]
        self.stats.setdefault("trace", []).append(dict(
            t=t_now, s=float(X_lon[0]), v=float(X_lon[1]), l=float(X_lat[0]),
            v_des=v_des, allow_lc=bool(view.allow_lane_change), status=str(info.get("status", "")),
            level=int(info.get("escape_level", 0)), brake_intent=brake_intent, sharp_braking=info.get('sharp_braking', False), n_obs=len(view.obstacles),
            plan_l=[float(x) for x in np.asarray(lat)[:6, 0]] if lat is not None else None,
            dbg=dict(self._dbg),
            stitched=stitched,
            X_lat=[float(x) for x in X_lat], X_lon=[float(x) for x in X_lon],
            plan_ld=[float(x) for x in np.asarray(lat)[:4, 1]] if lat is not None else None,
            plan_ldd=[float(x) for x in np.asarray(lat)[:4, 2]] if lat is not None else None,
            nearest=min(ahead, default=None, key=lambda x: x[0] if abs(x[1]) < 2.5 else 1e9)))
        if brake_intent == 'aeb_qp':
            self.stats['trace'][-1]['qp_first_va'] = np.asarray(lon)[0, 1:3].tolist()
        if lon is None:                 # no plan (coupled without HAE): keep speed, as the replay
            lon, lat = self._hold(X_lon, X_lat)
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        if X_lon[1] < CREEP_V and np.max(lon[:CREEP_STEPS, 1]) < CREEP_V:
            # standstill hold: a plan that only creeps (it approaches a stopped lead
            # asymptotically) is executed as a stop. At walking pace the tracker
            # lets the heading wander and the creeping car slid sideways into a
            # neighbour (seen behind a stopped lead)
            lon, lat = self._standstill(X_lon, X_lat)
        trajectory = self._to_trajectory(ego, lon, lat, brake_intent=brake_intent)
        if detouring and not bypass.executable_step(ego, trajectory.get_sampled_trajectory()[1], self._bypass_surface,
                                                    current_input.history.observations[-1].tracked_objects, center_area=self._bypass_center_area):
            from coupled_planner import coupled_brake
            lon, lat = coupled_brake(self._model, X_lon, X_lat)
            trajectory = self._to_trajectory(ego, lon, lat, brake_intent='fallback_brake')
            self.stats['bypass_step_rejected'] += 1
            record = self.stats['trace'][-1]
            record.pop('qp_first_va', None)
            self.stats['levels'][-1] = 4 if self._variant == 'hae' else 0
            record.update(status='bypass_step_brake', brake_intent='fallback_brake', sharp_braking=False,
                          level=self.stats['levels'][-1], stitched=False,
                          plan_l=lat[:6, 0].tolist(), plan_ld=lat[:4, 1].tolist(), plan_ldd=lat[:4, 2].tolist())
            if self._variant == 'ssc':
                self._planner.prev, self._planner._braking = (lon, lat), True
        if self._static_bypass:
            self.stats['trace'][-1]['static_bypass'] = detouring
        self._prev_plan = (t_now, lon, lat)
        return trajectory

    def _stitch(self, t_now, X_lon, X_lat):
        """Previous plan's state at t_now (its first row: the cadence is DT_PLAN)
        when the measured state is within the tolerances, else the measured one."""
        if self._prev_plan is None:
            return X_lon, X_lat, False
        t_prev, lon, lat = self._prev_plan
        k = int(round((t_now - t_prev) / DT_PLAN)) - 1
        if k < 0 or k >= len(lon):
            return X_lon, X_lat, False
        p_lon, p_lat = lon[k].copy(), lat[k].copy()
        if (abs(p_lon[0] - X_lon[0]) <= STITCH_DS and abs(p_lat[0] - X_lat[0]) <= STITCH_DL
                and abs(p_lon[1] - X_lon[1]) <= STITCH_DV):
            # positions are measured; speeds and accelerations come from the plan
            # (with the whole planned state the plan drifted from the tracked car
            # until the tolerance tripped, then re-initialised with the tracker's
            # overshoot: a lateral oscillation of up to 1.9 m after sharp turns)
            p_lon[0], p_lat[0] = X_lon[0], X_lat[0]
            return p_lon, p_lat, True
        return X_lon, X_lat, False

    def _standstill(self, X_lon, X_lat):
        n = self._model.N
        lon = np.tile(np.array([X_lon[0], 0.0, 0.0]), (n, 1))
        lat = np.tile(np.array([X_lat[0], 0.0, 0.0]), (n, 1))
        return lon, lat

    def _brake(self, X_lon, X_lat):
        """Fallback after a planner exception: constant deceleration to a stop in the lane."""
        n = self._model.N
        k = np.arange(1, n + 1) * DT_PLAN
        v0 = max(float(X_lon[1]), 0.0)
        tk = np.minimum(k, v0 / FALLBACK_DECEL)
        lon = np.stack([X_lon[0] + v0 * tk - 0.5 * FALLBACK_DECEL * tk ** 2,
                        np.maximum(v0 - FALLBACK_DECEL * k, 0.0),
                        np.where(k < v0 / FALLBACK_DECEL, -FALLBACK_DECEL, 0.0)], 1)
        lat = np.tile(X_lat * np.array([1.0, 0.0, 0.0]), (n, 1))
        return lon, lat

    def _hold(self, X_lon, X_lat):
        n = self._model.N
        k = np.arange(1, n + 1) * DT_PLAN
        v = X_lon[1]
        lon = np.stack([X_lon[0] + v * k, np.full(n, v), np.zeros(n)], 1)
        lat = np.tile(X_lat * np.array([1.0, 0.0, 0.0]), (n, 1))
        return lon, lat

    def _to_trajectory(self, ego: EgoState, lon, lat, *, brake_intent=None) -> InterpolatedTrajectory:
        """World trajectory of the planned centre path. The devkit's LQR tracks the
        REAR AXLE, and in a kinematic bicycle the body heading is not the tangent
        theta of the centre's path: the centre slips outwards by
        beta = asin(d kappa), d the rear-axle-to-centre distance, kappa the centre
        path's curvature. Headings are therefore psi = theta - beta, with theta and
        kappa taken from the planned positions themselves; with psi = theta the
        rear-axle reference contradicts the positions and the tracked car settles
        on the inside of a turn (seen in a left turn: 1 m inside on a zero-offset
        plan, 3 m with the plan)."""
        params = get_pacifica_parameters()
        d = params.rear_axle_to_center
        n = len(lon)
        P = np.zeros((n, 2)); yaw_ref = np.zeros(n); speed = np.zeros(n); acc = np.zeros(n)
        for k in range(n):
            s, sd, sdd = lon[k]
            l, ld, ldd = self._sgn * lat[k]
            p, yr = R.ref_pose(self._ref, float(s), float(l))
            sd = max(float(sd), 0.0)
            P[k] = p
            kap = self._kappa_at(float(s))
            speed[k] = float(np.hypot(sd * max(1.0 - kap * l, 0.2), ld))
            yaw_ref[k] = yr + (float(np.arctan2(ld, sd)) if sd > 0.1 else 0.0)
            acc[k] = float(sdd)
        # centre path through the current centre and the planned points
        C = np.vstack([[ego.center.x, ego.center.y], P])
        seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        # heading and curvature from the positions only where the planned step is
        # long enough to define them; at creep speed finite differences of nearly
        # coincident points are noise, and the tracker turned the wheel to its stop
        # (-46 deg) and slid the car sideways out of its lane
        theta = np.unwrap(np.arctan2(np.gradient(C[:, 1]), np.gradient(C[:, 0])))
        moving = np.concatenate([[seg[0]], np.minimum(seg[:-1], seg[1:]), [seg[-1]]]) > MIN_STEP
        base = np.unwrap(np.concatenate([[ego.center.heading], yaw_ref]))
        theta = base + np.angle(np.exp(1j * np.where(moving, theta - base, 0.0)))
        kappa = np.zeros(len(C))
        if moving.sum() >= 3:
            dth = np.gradient(theta, arc + 1e-6 * np.arange(len(arc)))
            kappa = np.where(moving, np.clip(dth, -KAPPA_MAX, KAPPA_MAX), 0.0)
        beta = np.arcsin(np.clip(d * kappa, -0.5, 0.5))
        psi = theta - beta
        states: List[EgoState] = [ego]
        t0 = ego.time_point.time_us
        for k in range(n):
            states.append(EgoState.build_from_center(
                center=StateSE2(float(P[k, 0]), float(P[k, 1]), float(psi[k + 1])),
                center_velocity_2d=StateVector2D(float(speed[k]), 0.0),
                center_acceleration_2d=StateVector2D(float(acc[k]), 0.0),
                tire_steering_angle=float(np.arctan(params.wheel_base * kappa[k + 1])),
                time_point=TimePoint(int(t0 + (k + 1) * DT_PLAN * 1e6)),
                vehicle_parameters=params))
        return BrakeIntentTrajectory(states, brake_intent) if brake_intent else InterpolatedTrajectory(states)
