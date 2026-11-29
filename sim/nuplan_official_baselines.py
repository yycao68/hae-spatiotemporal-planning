"""Adapters for the nuPlan devkit planners in the project replay harness."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np


IDM_MIN_GAP = 1.0
IDM_HEADWAY = 1.5
IDM_ACCEL_MAX = 1.0
IDM_DECEL_MAX = 3.0
IDM_OCCUPANCY_RADIUS = 40.0


def _load_official_api():
    try:
        from shapely.geometry import LineString
        from nuplan.common.actor_state.agent import Agent
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.oriented_box import OrientedBox
        from nuplan.common.actor_state.scene_object import SceneObjectMetadata
        from nuplan.common.actor_state.state_representation import (
            ProgressStateSE2, StateSE2, StateVector2D, TimePoint,
        )
        from nuplan.common.actor_state.tracked_objects import TrackedObjects
        from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
        from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
        from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
        from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
        from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    except ImportError as exc:
        raise RuntimeError(
            "The official nuPlan baselines require the nuPlan devkit; run this replay "
            "with its environment (for example, ~/nuplan-env/bin/python)."
        ) from exc

    return SimpleNamespace(
        Agent=Agent,
        DetectionsTracks=DetectionsTracks,
        EgoState=EgoState,
        IDMPlanner=IDMPlanner,
        InterpolatedPath=InterpolatedPath,
        LineString=LineString,
        OrientedBox=OrientedBox,
        PlannerInput=PlannerInput,
        ProgressStateSE2=ProgressStateSE2,
        SceneObjectMetadata=SceneObjectMetadata,
        SimplePlanner=SimplePlanner,
        StateSE2=StateSE2,
        StateVector2D=StateVector2D,
        TimePoint=TimePoint,
        TrackedObjects=TrackedObjects,
        TrackedObjectType=TrackedObjectType,
        get_pacifica_parameters=get_pacifica_parameters,
    )


def _ego_state(api, scn, X0_lon, X0_lat, t0):
    from nuplan_replay import HEADING_MAX, ref_pose

    vs, vl = float(X0_lon[1]), float(X0_lat[1])
    rel_heading = np.arctan2(vl, vs) if np.hypot(vs, vl) > 1e-8 else 0.0
    rel_heading = float(np.clip(rel_heading, -HEADING_MAX, HEADING_MAX))
    center, road_heading = ref_pose(scn.ref, float(X0_lon[0]), scn.sgn * float(X0_lat[0]))
    heading = road_heading + scn.sgn * rel_heading
    tangent = np.array([np.cos(road_heading), np.sin(road_heading)])
    normal = np.array([-tangent[1], tangent[0]])
    world_accel = float(X0_lon[2]) * tangent + scn.sgn * float(X0_lat[2]) * normal
    forward = np.array([np.cos(heading), np.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    accel = api.StateVector2D(float(world_accel @ forward), float(world_accel @ left))
    return api.EgoState.build_from_center(
        center=api.StateSE2(float(center[0]), float(center[1]), float(heading)),
        center_velocity_2d=api.StateVector2D(float(np.hypot(vs, vl)), 0.0),
        center_acceleration_2d=accel,
        tire_steering_angle=0.0,
        time_point=api.TimePoint(int(round(t0 * 1e6))),
        vehicle_parameters=api.get_pacifica_parameters(),
    )


def _trajectory_to_sl(api, trajectory, scn, X0_lon, X0_lat, model, t_start, status):
    states = trajectory.get_sampled_trajectory()
    expected = model.N + 1
    if len(states) != expected:
        raise RuntimeError(f"Official planner returned {len(states)} states; expected {expected}.")

    centers = np.array([[state.center.x, state.center.y] for state in states], dtype=float)
    station, lateral, tangents = scn.ref.project(centers)
    world_velocity = []
    for state in states:
        heading = state.center.heading
        forward = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-forward[1], forward[0]])
        velocity = state.dynamic_car_state.center_velocity_2d
        world_velocity.append(velocity.x * forward + velocity.y * left)
    world_velocity = np.asarray(world_velocity)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    projected_vs = np.einsum("ij,ij->i", world_velocity, tangents)
    projected_vl = scn.sgn * np.einsum("ij,ij->i", world_velocity, normals)

    # Keep the simulator's actual entry state as sample zero. The official IDM
    # planner projects its first sample onto the supplied reference path.
    stations = np.r_[float(X0_lon[0]), station[1:]]
    laterals = np.r_[float(X0_lat[0]), scn.sgn * lateral[1:]]
    vs = np.r_[float(X0_lon[1]), projected_vs[1:]]
    vl = np.r_[float(X0_lat[1]), projected_vl[1:]]
    lon = np.column_stack((stations[1:], vs[1:], np.diff(vs) / model.dt))
    lat = np.column_stack((laterals[1:], vl[1:], np.diff(vl) / model.dt))
    if not np.all(np.isfinite(lon)) or not np.all(np.isfinite(lat)):
        raise RuntimeError("Official planner produced non-finite replay states.")
    return lon, lat, {"status": status, "latency_ms": (time.perf_counter() - t_start) * 1e3}


class SimplePlannerAdapter:
    """Run the devkit SimplePlanner on the replay's local 8-second horizon."""

    def __init__(self, model, v_des=16.7):
        api = _load_official_api()
        self.m = model
        self._api = api
        self._planner = api.SimplePlanner(
            horizon_seconds=model.N * model.dt,
            sampling_time=model.dt,
            acceleration=np.zeros(2, dtype=np.float32),
            max_velocity=float(v_des),
        )

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        ego = _ego_state(self._api, scn, X0_lon, X0_lat, t0)
        planner_input = self._api.PlannerInput(
            iteration=None,
            history=SimpleNamespace(current_state=(ego, None)),
            traffic_light_data=[],
        )
        trajectory = self._planner.compute_planner_trajectory(planner_input)
        return _trajectory_to_sl(
            self._api, trajectory, scn, X0_lon, X0_lat, self.m, t_start, "official_simple"
        )


class IDMPlannerAdapter:
    """Run the official IDMPlanner with the replay window's expert path as route."""

    def __init__(self, model, v_des=16.7):
        api = _load_official_api()
        self.m = model
        self._api = api
        self._planner = api.IDMPlanner(
            target_velocity=float(v_des),
            min_gap_to_lead_agent=IDM_MIN_GAP,
            headway_time=IDM_HEADWAY,
            accel_max=IDM_ACCEL_MAX,
            decel_max=IDM_DECEL_MAX,
            planned_trajectory_samples=model.N,
            planned_trajectory_sample_interval=model.dt,
            occupancy_map_radius=IDM_OCCUPANCY_RADIUS,
        )
        self._path_ref = None

    def _set_path(self, scn):
        if self._path_ref is scn.ref:
            return
        api = self._api
        ref = scn.ref
        path = [
            api.ProgressStateSE2(
                float(point[0]),
                float(point[1]),
                float(np.arctan2(tangent[1], tangent[0])),
                float(progress - ref.s[0]),
            )
            for point, tangent, progress in zip(ref.P, ref.T, ref.s)
        ]
        if len(path) < 2:
            raise ValueError("IDMPlanner requires at least two reference-path points.")

        self._planner._ego_path = api.InterpolatedPath(path)
        self._planner._ego_path_linestring = api.LineString(ref.P)
        # Replay windows carry a path, not map-route IDs. Traffic-light intent is
        # represented by the same held-stop observations seen by the other planners.
        self._planner._map_api = object()
        self._planner._candidate_lane_edge_ids = []
        self._planner._initialized = True
        self._path_ref = scn.ref

    def _observations(self, scn, t0):
        from nuplan_replay import EGO_L, EGO_W, LANE_WIDTH, lon_margin, ref_pose

        api = self._api
        objects = []
        for index, obstacle in enumerate(scn.obstacles):
            s, l, velocity = obstacle.state(t0)
            is_stop = bool(getattr(obstacle, "all_lanes", False))
            if is_stop:
                # Translate the corridor's virtual-stop bound into a physical
                # barrier with the same intended ego-centre stopping position.
                s = s - lon_margin() + EGO_L / 2 + IDM_MIN_GAP
                l = 0.0
                length, width = 0.1, LANE_WIDTH + EGO_W
                dpsi, category = 0.0, "virtual_stop"
            else:
                s += float(getattr(obstacle, "sh", 0.0))
                length, width = float(obstacle.L), float(obstacle.W)
                dpsi = float(getattr(obstacle, "dpsi", 0.0))
                category = str(getattr(obstacle, "cat", "generic_object"))

            center, road_heading = ref_pose(scn.ref, float(s), scn.sgn * float(l))
            heading = road_heading + dpsi
            token = f"replay-{index}"
            metadata = api.SceneObjectMetadata(
                timestamp_us=int(round(t0 * 1e6)),
                token=token,
                track_id=index,
                track_token=token,
                category_name=category,
            )
            tracked_type = (
                api.TrackedObjectType.VEHICLE
                if category == "vehicle" else api.TrackedObjectType.GENERIC_OBJECT
            )
            objects.append(api.Agent(
                tracked_object_type=tracked_type,
                oriented_box=api.OrientedBox(
                    api.StateSE2(float(center[0]), float(center[1]), float(heading)),
                    length,
                    width,
                    1.5,
                ),
                velocity=api.StateVector2D(abs(float(velocity)), 0.0),
                metadata=metadata,
            ))
        return api.DetectionsTracks(api.TrackedObjects(objects))

    def plan(self, scn, X0_lon, X0_lat, t0):
        t_start = time.perf_counter()
        self._set_path(scn)
        ego = _ego_state(self._api, scn, X0_lon, X0_lat, t0)
        observations = self._observations(scn, t0)
        planner_input = self._api.PlannerInput(
            iteration=None,
            history=SimpleNamespace(current_state=(ego, observations)),
            traffic_light_data=[],
        )
        trajectory = self._planner.compute_planner_trajectory(planner_input)
        return _trajectory_to_sl(
            self._api, trajectory, scn, X0_lon, X0_lat, self.m, t_start, "official_idm"
        )
