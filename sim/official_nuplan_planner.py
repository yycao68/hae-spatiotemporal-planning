"""Our planners inside the OFFICIAL nuPlan closed-loop simulator (devkit planner plug-in).

`HaeBridgePlanner` is an `AbstractPlanner` for `run_simulation.py`. Each simulator
step it receives the ego state, the tracked objects and the traffic lights, builds
the S-L problem our planners solve (`nuplan_replay.ReplayScenario.view`), plans, and
returns a trajectory that the devkit's own LQR tracker + kinematic bicycle execute;
the devkit metrics then score the executed ego motion. Compared with
`nuplan_replay.py` (own closed loop, own contact test) nothing about the ego motion,
the agents or the metrics is ours.

Inputs the planner is given (all causal; nothing from the expert or the future):
  * reference line   the devkit IDM planner's route path: breadth-first search over
                     the route roadblocks from the lane the ego starts in, i.e. the
                     same geometry the devkit IDM baseline follows (s = 0 at its
                     start). Not the expert's driven path.
  * desired speed    the IDM baseline's: speed limit of the starting lane (or the
                     ego speed if higher; 10 m/s without a map limit), clipped to
                     [5, 22].
  * stop intent      red lights only (lane connectors on the route that are red in
                     the current traffic-light data, as the devkit IDM planner),
                     as a stop line at the connector's entry. Stop signs and queues
                     are NOT known (the replay harness derives them from the
                     expert).
  * agents           tracked objects from the simulator observation, histories
                     accumulated here (the buffer is pre-filled from the simulation
                     history); prediction from positions only (`--pred cv`).
  * lane change      allowed if a same-direction lane runs alongside the route path
                     over the look-ahead (same map test as the replay harness).
Re-planning runs every 0.2 s (the planners' step); on the simulator's intermediate
0.1 s step the previous plan is interpolated.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, List, Optional

import numpy as np

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType, SemanticMapLayer
from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import nuplan_replay as nr  # noqa: E402
from common import TripleIntegrator  # noqa: E402

logger = logging.getLogger(__name__)

HISTORY_S = 1.5               # seconds of object history kept
AGENT_RADIUS = 120.0          # m around the ego: objects handed to the planner
STOP_GAP = 0.5                # m between the ego front and a red-light stop line
LC_REFRESH = 5                # re-evaluate lane-change availability every n plans
EMERGENCY_DECEL = 4.0         # m/s^2 fallback when a planner call fails
V_DES_RANGE = (5.0, 22.0)
_PLANNERS = ("decoupled", "no_hae", "hae", "async_hae", "ssc")
_COMFORT_PLANNERS = ("no_hae", "hae")   # classes that build their QP from QP_KW
_LANE_MAPS: Dict[str, Optional[nr.LaneMap]] = {}
_INITIALISED = []


def _lane_map(name: str) -> Optional[nr.LaneMap]:
    """Per-process cache of the lane-centreline map (None if no derived file)."""
    if name not in _LANE_MAPS:
        try:
            _LANE_MAPS[name] = nr.LaneMap(name)
        except OSError:
            logger.warning("no derived lane map for %s: lane changes disabled", name)
            _LANE_MAPS[name] = None
    return _LANE_MAPS[name]


def _setup() -> None:
    """Same planner settings as `nuplan_replay.py` (margin d0, fixed 100 ms escape)."""
    if not _INITIALISED:
        nr._init(dict(d0=nr.DEFAULT_D0, lat_buffer=nr.LAT_BUFFER, escape_ms=nr.ESCAPE_MS_DEFAULT))
        _INITIALISED.append(True)


class HaeBridgePlanner(IDMPlanner):
    """Devkit planner that runs one of our planners on the S-L problem of the IDM route path."""

    def __init__(self, planner: str, pred: str = "cv", comfort_a_max: Optional[float] = None,
                 comfort_j_max: Optional[float] = None, plan_period_s: float = 0.2,
                 wheelbase: Optional[float] = None, **idm_kwargs):
        if plan_period_s not in (0.1, 0.2):
            raise ValueError(f"plan_period_s must be 0.1 (every simulator step) or 0.2, got {plan_period_s!r}")
        if planner not in _PLANNERS:
            raise ValueError(f"planner must be one of {_PLANNERS}, got {planner!r}")
        if pred not in ("cv", "ca"):
            raise ValueError(f"pred must be 'cv' or 'ca' (causal), got {pred!r}")
        if (comfort_a_max, comfort_j_max) != (None, None) and planner not in _COMFORT_PLANNERS:
            raise ValueError(f"comfort limits are implemented for {_COMFORT_PLANNERS}, not {planner!r}")
        super().__init__(**idm_kwargs)
        self._name, self._pred = planner, pred
        self._period_us = int(round(plan_period_s * 1e6))
        self._wheelbase = None if wheelbase is None else float(wheelbase)
        self._qp_limits = {key: float(val) for key, val in
                           (("a_max", comfort_a_max), ("j_max", comfort_j_max)) if val is not None}
        self._reset()

    def _reset(self) -> None:
        self._started = False
        self._engine = None
        self._scn = None
        self._ref: Optional[nr.RefLine] = None
        self._lmap: Optional[nr.LaneMap] = None
        self._t0_us = 0
        self._plan_us = None
        self._traj: Optional[InterpolatedTrajectory] = None
        self._tracks: Dict[str, dict] = {}
        self._seen_us = -1
        self._sgn = 1.0
        self._allow_lc = False
        self._n_plans = 0
        self._n_fail = 0
        self._v_des = 10.0

    def name(self) -> str:
        return f"HaeBridge_{self._name}"

    def __getstate__(self):
        """The simulation log pickles the planner: drop the solver objects, the
        scenario cache and the lane map (all rebuilt by `_start`)."""
        state = self.__dict__.copy()
        for key in ("_engine", "_scn", "_lmap", "_ref", "_tracks", "_traj", "_map_api",
                    "_ego_path", "_ego_path_linestring", "_route_roadblocks"):
            state[key] = None if key not in ("_tracks",) else {}
        return state

    def initialize(self, initialization) -> None:
        super().initialize(initialization)
        self._reset()

    # ------------------------------------------------------------------ #
    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        history = current_input.history
        ego_state, _ = history.current_state
        now_us = ego_state.time_point.time_us
        if not self._started:
            self._start(ego_state, history)
        self._ingest(history, now_us)
        if self._traj is not None and now_us - self._plan_us < self._period_us - 1000:
            return self._traj
        self._traj = self._plan(ego_state, current_input, now_us)
        self._plan_us = now_us
        return self._traj

    # ------------------------------------------------------------------ #
    def _start(self, ego_state: EgoState, history) -> None:
        _setup()
        if self._wheelbase is not None:     # steering caps use the vehicle's wheelbase
            import coupled_planner
            coupled_planner.WHEELBASE = self._wheelbase
        self._initialize_ego_path(ego_state)
        pts = np.asarray(self._ego_path_linestring.coords, float)[:, :2]
        if len(pts) < 2:
            raise RuntimeError("route path has fewer than two points")
        h0 = np.arctan2(*(pts[1] - pts[0])[::-1])
        d = pts[-1] - pts[-2]
        self._ref = nr.RefLine(pts, h0, float(np.arctan2(d[1], d[0])))
        self._lmap = _lane_map(self._map_api.map_name)
        self._v_des = float(np.clip(self._policy.target_velocity, *V_DES_RANGE))
        self._t0_us = ego_state.time_point.time_us
        model = TripleIntegrator(N=40, dt=0.2)
        self._engine = self._planner_class()(model, v_des=self._v_des)
        self._scn = nr.ReplayScenario([], [], self._pred, name="N", ego_s=0.0, ego_v=0.0,
                                      allow_lane_change=False, sim_T=nr.SIM_T,
                                      desired_speed=self._v_des)
        self._scn.ref, self._scn.sgn = self._ref, 1.0
        # the simulation history buffer holds the last ~2 s: pre-fill the object tracks
        for ego, obs in zip(history.ego_states[:-1], history.observations[:-1]):
            self._add_observation(ego.time_point.time_us, obs)
        self._started = True

    def _planner_class(self):
        cls = nr.make_planners([self._name])[self._name]
        if self._qp_limits:                 # tighter nominal acceleration / jerk bounds in the QP
            cls = type(cls.__name__ + "Comfort", (cls,), {"QP_KW": {**cls.QP_KW, **self._qp_limits}})
        return cls

    def _ingest(self, history, now_us: int) -> None:
        if now_us > self._seen_us:
            self._add_observation(now_us, history.current_state[1])

    def _add_observation(self, time_us: int, observation) -> None:
        objects = getattr(getattr(observation, "tracked_objects", None), "tracked_objects", None)
        self._seen_us = max(self._seen_us, time_us)
        if objects is None:
            return
        t = (time_us - self._t0_us) * 1e-6
        for obj in objects:
            token = obj.track_token
            if token is None:
                continue
            box = obj.box
            velocity = getattr(obj, "velocity", None)
            vxy = (velocity.x, velocity.y) if velocity is not None else (0.0, 0.0)
            track = self._tracks.setdefault(token, dict(
                cat=obj.tracked_object_type.fullname, L=box.length, W=box.width, rows=[]))
            track["L"], track["W"] = box.length, box.width
            track["rows"].append((t, obj.center.x, obj.center.y, obj.center.heading, *vxy))
        for token in list(self._tracks):
            rows = self._tracks[token]["rows"]
            while rows and rows[0][0] < t - HISTORY_S:
                rows.pop(0)
            if not rows:
                del self._tracks[token]

    # ------------------------------------------------------------------ #
    def _plan(self, ego_state: EgoState, current_input: PlannerInput, now_us: int) -> InterpolatedTrajectory:
        ref, scn = self._ref, self._scn
        t = (now_us - self._t0_us) * 1e-6
        center = ego_state.center
        station, lateral, tangent = ref.project(np.array([center.x, center.y]))
        s_e, l_raw, T = float(station[0]), float(lateral[0]), tangent[0]
        normal = np.array([-T[1], T[0]])
        c, sn = np.cos(center.heading), np.sin(center.heading)
        rot = np.array([[c, -sn], [sn, c]])
        dyn = ego_state.dynamic_car_state
        v_w = rot @ np.array([dyn.center_velocity_2d.x, dyn.center_velocity_2d.y])
        a_w = rot @ np.array([dyn.center_acceleration_2d.x, dyn.center_acceleration_2d.y])

        self._update_lane_change(s_e)
        sgn = self._sgn
        X_lon = np.array([s_e, float(v_w @ T), float(a_w @ T)])
        X_lat = sgn * np.array([l_raw, float(v_w @ normal), float(a_w @ normal)])

        scn.agents = self._agents(ego_state, t, sgn)
        scn.stops = self._stops(current_input, s_e)
        scn.sgn, scn.ego_s, scn.ego_v = sgn, s_e, float(X_lon[1])
        scn.allow_lane_change = self._allow_lc
        scn.min_avg_speed = 8.0 if self._allow_lc else 0.0
        scn.desired_speed = self._v_des
        try:
            view = scn.view(X_lon[0], X_lat[0], t)
            lon, lat, _ = self._engine.plan(view, X_lon, X_lat, t)
            lon, lat = np.asarray(lon, float), np.asarray(lat, float)
            if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat))):
                raise FloatingPointError("non-finite plan")
        except Exception as err:               # a planner failure must not stop the simulation
            self._n_fail += 1
            logger.warning("%s: plan failed at t=%.1f (%s: %s); braking", self.name(), t,
                           type(err).__name__, err)
            lon, lat = self._emergency_plan(X_lon, X_lat)
        self._n_plans += 1
        return self._to_trajectory(ego_state, now_us, X_lon, X_lat, lon, lat, sgn, center.heading)

    def _update_lane_change(self, s_e: float) -> None:
        """Adjacent-lane availability (same test as the replay harness), refreshed
        every LC_REFRESH plans; the S-L frame is mirrored if that lane is on the +l side."""
        if self._n_plans % LC_REFRESH:
            return
        allow, sgn = False, self._sgn
        if self._lmap is not None:
            s_need = max(40.0, self._v_des * nr.HORIZON_T)
            cov, on_centre = self._lmap.adjacent_coverage(self._ref, s_need, s_start=s_e)
            side = max(cov, key=lambda k: (cov[k], -k))
            allow = cov[side] >= 0.95 and on_centre >= 0.9
            if allow:                       # without a lane the previous frame is kept
                sgn = -1.0 if side == +1 else 1.0
        if sgn != self._sgn:
            self._scn.home_lane = -self._scn.home_lane
        self._allow_lc, self._sgn = bool(allow), sgn

    def _agents(self, ego_state: EgoState, t: float, sgn: float) -> List[nr.Agent]:
        ref = self._ref
        ego_xy = np.array([ego_state.center.x, ego_state.center.y])
        agents = []
        for track in self._tracks.values():
            rows = np.array(track["rows"], float)
            if rows[-1, 0] < t - 1e-6:                    # not in the current frame
                continue
            if np.linalg.norm(rows[-1, 1:3] - ego_xy) > AGENT_RADIUS:
                continue
            s, l, tan = ref.project(rows[:, 1:3])
            limit = 8.0 + 0.5 * np.hypot(track["L"], track["W"])
            if l.min() > limit or l.max() < -limit:
                continue
            static_cat = track["cat"] in nr.STATIC_CATS
            yaw = rows[:, 3]
            if static_cat:
                yaw = np.full_like(yaw, nr.axial_median(yaw))
            agent = nr.Agent(rows[:, 0], s, sgn * l, np.einsum("ij,ij->i", rows[:, 4:6], tan),
                             track["L"], track["W"], track["cat"], xy=rows[:, 1:3], yaw=np.unwrap(yaw),
                             final_vxy=np.zeros(2), ref=ref, sgn=sgn)
            agent.observed_yaw = np.unwrap(rows[:, 3])
            agent.static = static_cat
            agent.static_cat = static_cat
            agents.append(agent)
        return agents

    def _stops(self, current_input: PlannerInput, s_e: float) -> List[nr.VirtualStop]:
        """Stop lines at the entry of red lane connectors on the route (as the devkit IDM)."""
        stops = []
        for data in current_input.traffic_light_data or []:
            if data.status != TrafficLightStatusType.RED:
                continue
            edge_id = str(data.lane_connector_id)
            if edge_id not in (self._candidate_lane_edge_ids or []):
                continue
            connector = self._map_api.get_map_object(edge_id, SemanticMapLayer.LANE_CONNECTOR)
            if connector is None:
                continue
            crossing = self._ego_path_linestring.intersection(connector.polygon)
            if crossing.is_empty:
                continue
            coords = np.array([p for g in getattr(crossing, "geoms", [crossing])
                               for p in getattr(g, "coords", [])], float)
            if len(coords) == 0:
                continue
            s_line = float(self._ref.project(coords[:, :2])[0].min())
            bound = s_line - 0.5 * nr.EGO_L - STOP_GAP         # ego-centre limit
            if bound < s_e - 0.5:                              # already past the line
                continue
            stops.append(nr.VirtualStop(max(bound, s_e + STOP_GAP) + nr.lon_margin(), 1e9))
        return stops

    # ------------------------------------------------------------------ #
    def _emergency_plan(self, X_lon: np.ndarray, X_lat: np.ndarray):
        k = (np.arange(1, 41) * 0.2)
        v0 = max(float(X_lon[1]), 0.0)
        t_stop = v0 / EMERGENCY_DECEL
        tk = np.minimum(k, t_stop)
        s = X_lon[0] + v0 * tk - 0.5 * EMERGENCY_DECEL * tk ** 2
        v = np.maximum(v0 - EMERGENCY_DECEL * k, 0.0)
        a = np.where(k < t_stop, -EMERGENCY_DECEL, 0.0)
        lon = np.column_stack((s, v, a))
        lat = np.column_stack((np.full(40, X_lat[0]), np.zeros(40), np.zeros(40)))
        return lon, lat

    def _to_trajectory(self, ego_state, now_us, X_lon, X_lat, lon, lat, sgn, heading0):
        """S-L plan -> world-frame EgoState trajectory (current state, then 0.2 s steps)."""
        ref = self._ref
        params = ego_state.car_footprint.vehicle_parameters
        _, road0 = nr.ref_pose(ref, X_lon[0], sgn * X_lat[0])
        rel0 = float(np.angle(np.exp(1j * (heading0 - road0))))   # current heading relative to the road
        states = [EgoState.build_from_center(
            center=StateSE2(ego_state.center.x, ego_state.center.y, ego_state.center.heading),
            center_velocity_2d=StateVector2D(float(ego_state.dynamic_car_state.center_velocity_2d.magnitude()), 0.0),
            center_acceleration_2d=StateVector2D(float(X_lon[2]), 0.0),
            tire_steering_angle=0.0, time_point=TimePoint(now_us), vehicle_parameters=params)]
        for k in range(min(len(lon), len(lat))):
            s_k, v_k, a_k = lon[k]
            l_k, vl_k = lat[k][0], lat[k][1]
            xy, road = nr.ref_pose(ref, s_k, sgn * l_k)
            speed = float(np.hypot(v_k, vl_k))
            w = float(np.clip(speed / 2.0, 0.0, 1.0))
            rel = float(np.clip(np.arctan2(sgn * vl_k, max(v_k, 1e-3)), -nr.HEADING_MAX, nr.HEADING_MAX))
            yaw = road + w * rel + (1.0 - w) * rel0
            states.append(EgoState.build_from_center(
                center=StateSE2(float(xy[0]), float(xy[1]), float(yaw)),
                center_velocity_2d=StateVector2D(max(speed, 0.0), 0.0),
                center_acceleration_2d=StateVector2D(float(a_k), 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(now_us + int(round((k + 1) * 0.2 * 1e6))),
                vehicle_parameters=params))
        return InterpolatedTrajectory(states)
