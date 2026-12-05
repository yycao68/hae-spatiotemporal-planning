"""Opt-in footprint experiments on HAE-Sync; trial modes do not change the HAE schedule."""

import math
from dataclasses import asdict
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from .front_corner_warning import MapTiles, TICK_US, forecasts_at_callback
from .hae_nuplan_planner import HAENuPlanPlanner, KAPPA_MAX
from .proposal_window import TrafficWindow, evaluate_sweeps
from .static_bypass import executable_step
from planner_variants import PlannerVariant

HORIZONS = tuple(range(TICK_US, 1_000_001, TICK_US))
TURN_HORIZONS = tuple(range(TICK_US, 2_000_001, TICK_US))
TURN_ANGLE_RAD = np.deg2rad(12.)
TRIGGER_M = .15
MIN_CLEARANCE_M = .05
MIN_GAIN_M = .05
MIN_PROGRESS_RATIO = .90
PROPOSALS = ((.70, 0.), (.85, .45), (.85, -.45))
LATERAL_ONLY_PROPOSALS = tuple((1., offset) for _, offset in PROPOSALS if offset != 0.)
MATCHED_PROPOSALS = {
    'proposal_path': ((1., .35), (1., -.35), (1., .75), (1., -.75)),
    'proposal_speed': ((.9, 0.), (.8, 0.), (.7, 0.), (.6, 0.)),
    'proposal_joint': ((.8, .35), (.8, -.35), (.6, .75), (.6, -.75)),
}
MODE_PROPOSALS = {'select': PROPOSALS, 'lateral_only': LATERAL_ONLY_PROPOSALS,
                  'turn_speed': ((.85, 0.), (.70, 0.), (.55, 0.)), **MATCHED_PROPOSALS}
PREPARED_MODES = ('joint_cached', 'compact_guarded', 'guarded_shadow', 'return_guarded', 'return_shadow', 'release_guarded', 'release_shadow')
COMPACT_ROAD = ((1., .35), (1., -.35), (.80, .35), (.80, -.35))
COMPACT_TRAFFIC = ((.85, 0.), (.65, 0.), (.80, .35), (.80, -.35))
COMPACT_OFFSET_M = max(abs(offset) for _, offset in COMPACT_ROAD)
RETURN_SPAN_M = (4. / KAPPA_MAX) * math.sin(math.acos(1. - .5 * KAPPA_MAX * COMPACT_OFFSET_M))


def yield_speed_profile(model, desired, fraction):
    if not np.isfinite(desired) or desired < 0. or not 0. < fraction <= 1.:
        raise ValueError('Invalid yield target')
    horizon = TURN_HORIZONS[-1] * 1e-6
    blend = np.clip((model.dt * np.arange(1,model.N+1) - horizon) / horizon, 0., 1.)
    return desired * (fraction + (1. - fraction) * blend)


def guarded_proposals(nominal, *, return_room=False):
    """Use the ideal outward-and-back S-arc span as a local reference-distance screen, not a certificate."""
    if nominal.road < .30 or not nominal.map_ok:
        options = COMPACT_ROAD
    elif nominal.traffic <= 0. or not nominal.step_ok:
        options = COMPACT_TRAFFIC
    else:
        return ()
    if return_room and nominal.progress < RETURN_SPAN_M:
        return MATCHED_PROPOSALS['proposal_speed']
    return options


def rear_axle_orientations(centers, initial_yaw, center_offset, max_curvature):
    """Constant-arc headings through given centers with each rear chord along its midpoint heading."""
    centers = np.asarray(centers, float)
    if centers.ndim != 2 or centers.shape[1] != 2 or len(centers) < 2 or not np.isfinite(centers).all():
        raise ValueError('Expected finite planar center poses')
    if not all(map(math.isfinite, (initial_yaw, center_offset, max_curvature))) or min(center_offset, max_curvature) <= 0.:
        raise ValueError('Invalid bicycle geometry')
    yaw, curvature = np.empty(len(centers)), np.zeros(len(centers))
    yaw[0] = initial_yaw
    for index, (dx, dy) in enumerate(np.diff(centers, axis=0), 1):
        previous = yaw[index - 1]
        if math.hypot(dx, dy) < 1e-8:
            yaw[index], curvature[index] = previous, curvature[index - 1]
            continue
        forward = math.cos(previous) * dx + math.sin(previous) * dy
        left = -math.sin(previous) * dx + math.cos(previous) * dy
        half = math.atan2(left, forward + 2. * center_offset)
        rear_chord = forward * math.cos(half) + left * math.sin(half)
        if rear_chord <= 1e-8 or abs(half) >= math.pi / 2.:
            return None
        curvature[index] = 2. * math.sin(half) / rear_chord
        if abs(curvature[index]) > max_curvature + 1e-9:
            return None
        yaw[index] = previous + 2. * half
    return yaw, curvature


class FootprintTrialPlanner(HAENuPlanPlanner):
    def __init__(self, mode, tracker, motion_model):
        if mode not in ('shadow', 'rear_axle', 'proposal_shadow', *PREPARED_MODES) and mode not in MODE_PROPOSALS:
            raise ValueError(f'Unsupported footprint trial mode: {mode}')
        super().__init__(variant=PlannerVariant.HAE_SYNC)
        self._mode = mode
        self._forecast_tracker = tracker
        self._forecast_model = motion_model

    def name(self):
        return f'FootprintTrialPlanner[{self._mode}]'

    def __getstate__(self):
        return {**super().__getstate__(), '_mode': self._mode, '_forecast_tracker': self._forecast_tracker,
                '_forecast_model': self._forecast_model}

    def initialize(self, initialization):
        super().initialize(initialization)
        self._tiles = MapTiles(self._map_api)
        self._alternative = None
        self._family_planners = {}
        self.stats['footprint_trial'] = dict(mode=self._mode, checked=0, warnings=0, adopted=0, errors=0, decisions=[])
        if self._mode == 'rear_axle':
            self.stats['rear_axle_trial'] = dict(checked=0, geometry_rejected=0, step_rejected=0, adopted=0, errors=0,
                                                adopted_at_us=[])

    def _to_trajectory(self, ego, lon, lat, *, brake_intent=None):
        nominal = super()._to_trajectory(ego, lon, lat, brake_intent=brake_intent)
        current = getattr(self, '_rear_input', None)
        if self._mode != 'rear_axle' or current is None or brake_intent:
            return nominal
        self._rear_input = None
        trial = self.stats['rear_axle_trial']
        trial['checked'] += 1
        try:
            from coupled_planner import STEER_MAX, STEER_RATE_MAX
            states = nominal.get_sampled_trajectory()
            params = ego.car_footprint.vehicle_parameters
            points = np.array([(state.center.x, state.center.y) for state in states])
            orientations = rear_axle_orientations(points, ego.center.heading, params.rear_axle_to_center,
                                                   min(KAPPA_MAX, math.tan(STEER_MAX) / params.wheel_base))
            if orientations is None:
                trial['geometry_rejected'] += 1
                return nominal
            yaw, curvature = orientations
            steering = np.arctan(params.wheel_base * curvature)
            steering[0] = ego.tire_steering_angle
            duration = np.diff([state.time_us for state in states]) * 1e-6
            if np.any(np.abs(np.diff(steering)) > STEER_RATE_MAX * duration + 1e-8):
                trial['geometry_rejected'] += 1
                return nominal
            projected = [ego]
            for index, state in enumerate(states[1:], 1):
                projected.append(EgoState.build_from_center(
                    center=StateSE2(state.center.x, state.center.y, float(yaw[index])),
                    center_velocity_2d=state.dynamic_car_state.center_velocity_2d,
                    center_acceleration_2d=state.dynamic_car_state.center_acceleration_2d,
                    tire_steering_angle=float(steering[index]), time_point=state.time_point, vehicle_parameters=params))
            candidate = InterpolatedTrajectory(projected)
            sample = SimpleNamespace(iteration=current.iteration, ego_state=ego, trajectory=candidate)
            forecast = forecasts_at_callback(sample, self._forecast_model, tracker=self._forecast_tracker,
                                             horizons=(TICK_US, 2 * TICK_US))
            _, surface = self._tiles.tile((int(ego.center.x // 64.), int(ego.center.y // 64.)))
            _, observation = current.history.current_state
            if not all(executable_step(ego, forecast[2 * TICK_US][kind], surface, observation.tracked_objects,
                                       intermediate_ego=forecast[TICK_US][kind]) for kind in ('plan', 'actuator')):
                trial['step_rejected'] += 1
                return nominal
            trial['adopted'] += 1
            trial['adopted_at_us'].append(ego.time_us)
            return candidate
        except Exception as error:
            trial['errors'] += 1
            trial.setdefault('first_error', f'{type(error).__name__}: {error}')
            return nominal

    def _preview(self, current_input, lon, lat, horizons, *, center_crop=False):
        ego, _ = current_input.history.current_state
        plan = self._to_trajectory(ego, lon, lat)
        sample = SimpleNamespace(iteration=current_input.iteration, ego_state=ego, trajectory=plan)
        forecast = forecasts_at_callback(sample, self._forecast_model, tracker=self._forecast_tracker, horizons=horizons,
                         fit_once=self._mode in PREPARED_MODES)
        corners = np.array([[[tuple(point) for point in forecast[horizon][kind].car_footprint.all_corners()]
                             for kind in ('plan', 'actuator')] for horizon in horizons])
        key = (int(ego.center.x // 64.), int(ego.center.y // 64.))
        if center_crop:
            coords = corners.reshape(-1, 2)
            key = tuple(np.floor((coords.min(axis=0) + coords.max(axis=0)) / 128.).astype(int))
        margin = float(self._tiles.footprint_margins(key, corners).min())
        end = forecast[horizons[-1]]['actuator'].center
        stations, _, _ = self._ref.project(np.array([[ego.center.x, ego.center.y], [end.x, end.y]]))
        progress = float(stations[1] - stations[0])
        if not np.isfinite(progress):
            raise ValueError('Nonfinite projected route progress')
        return margin, progress, forecast, key

    def _assess(self, current_input, lon, lat):
        horizons = TURN_HORIZONS if self._mode == 'turn_speed' else HORIZONS
        margin, progress, forecast, key = self._preview(current_input, lon, lat, horizons)
        return margin, progress, (forecast[TICK_US], forecast[2 * TICK_US]), key

    def _candidates(self, view, X_lon, X_lat, t_now, homotopy, *, family=None, attempts=None, options=None):
        from coupled_planner import CoupledSingleStage, make_qp, reach_max, set_centripetal, solve_footprint_consistent
        from scenarios import homotopy_builders
        if family is None:
            if self._alternative is None:
                self._alternative = CoupledSingleStage(self._model)
            alternative = self._alternative
        else:
            if family not in self._family_planners:
                self._family_planners[family] = (SimpleNamespace(m=self._model, qp=make_qp(self._model,profiled_tracking=True))
                                                 if family=='release_guarded' else CoupledSingleStage(self._model))
            alternative = self._family_planners[family]
        set_centripetal(alternative, view, X_lon)
        entry = np.r_[X_lon, X_lat]
        proposals = MODE_PROPOSALS[family or self._mode] if options is None else options
        for lane, build in homotopy_builders(view, X_lon[0], t_now, self._model, ego_l=X_lat[0],
                                             rear=(X_lat[0], reach_max(X_lon, self._model))):
            if build(None).name != homotopy:
                continue
            for fraction, offset in proposals:
                profile = ({'speed_profile':yield_speed_profile(self._model,view.desired_speed,fraction)}
                           if family=='release_guarded' else {})
                _, states, status = solve_footprint_consistent(alternative.qp, build, entry, lane + offset,
                                                               fraction * view.desired_speed, **profile)
                solved = states is not None and status == 'optimal' and np.isfinite(states).all()
                if attempts is not None:
                    attempts.append(dict(fraction=fraction, offset=offset, status=str(status), solved=bool(solved)))
                if solved:
                    yield fraction, offset, states[:3, 1:].T.copy(), states[3:, 1:].T.copy()
            if family is not None:
                return

    def _proposal_window(self, current, lon, lat, traffic):
        margin, progress, forecast, key = self._preview(current, lon, lat, TURN_HORIZONS, center_crop=True)
        _, surface = self._tiles.tile(key)
        return evaluate_sweeps(current.history.current_state[0], forecast, surface, traffic, margin, progress)

    def _matched_select(self, current, view, X_lon, X_lat, t_now, lon, lat, info):
        _, observation = current.history.current_state
        traffic = TrafficWindow(observation.tracked_objects, TURN_HORIZONS)
        nominal = self._proposal_window(current, lon, lat, traffic)
        trial = self.stats['footprint_trial']
        trial['checked'] += 1
        if nominal.headroom >= .30:
            return lon, lat
        return_room = self._mode in ('return_guarded', 'return_shadow', 'release_guarded', 'release_shadow')
        guarded = return_room or self._mode in ('compact_guarded', 'guarded_shadow')
        kwargs = {}
        if guarded:
            options = guarded_proposals(nominal, return_room=return_room)
            if not options:
                trial['advisory_skips'] = trial.get('advisory_skips', 0) + 1
                return lon, lat
            kwargs['options'] = options
        trial['warnings'] += 1
        decision = dict(t=t_now, nominal=asdict(nominal), families={}, selected=False)
        trial['decisions'].append(decision)
        shadow = self._mode in ('proposal_shadow', 'guarded_shadow', 'return_shadow', 'release_shadow')
        if self._mode == 'release_shadow':
            families = ('return_guarded','release_guarded')
        elif self._mode == 'release_guarded':
            families = ('release_guarded',)
        elif guarded:
            families = ('return_guarded' if return_room else 'compact_guarded',)
        elif self._mode == 'joint_cached':
            families = ('proposal_joint',)
        else:
            families = MATCHED_PROPOSALS if shadow else (self._mode,)
        chosen = lon, lat
        for family in families:
            attempts = []
            best, winner = None, None
            for _, _, candidate_lon, candidate_lat in self._candidates(view, X_lon, X_lat, t_now, info['homotopy'],
                                                                       family=family, attempts=attempts, **kwargs):
                result = self._proposal_window(current, candidate_lon, candidate_lat, traffic)
                available = result.available(nominal, MIN_CLEARANCE_M, MIN_PROGRESS_RATIO)
                eligible = available and result.headroom >= nominal.headroom + MIN_GAIN_M
                attempts[-1].update(asdict(result), available=bool(available), eligible=bool(eligible))
                rank = (result.progress, result.headroom)
                if eligible and (best is None or rank > best):
                    best, winner = rank, len(attempts) - 1
                    if not shadow:
                        chosen = candidate_lon, candidate_lat
            decision['families'][family] = dict(attempts=attempts, recommended=winner)
            if winner is not None and not shadow:
                decision['selected'] = True
                trial['adopted'] += 1
        return chosen

    def _approaching_turn(self, view, entry_station, lon):
        curvature = getattr(view, 'curvature', None)
        if curvature is None:
            return False
        steps = max(1, int(round(TURN_HORIZONS[-1] * 1e-6 / self._model.dt)))
        stations = np.r_[entry_station, lon[:steps, 0]]
        magnitude = np.broadcast_to(np.abs(curvature(stations)), stations.shape)
        angle = np.sum(np.maximum(0., np.diff(stations)) * .5 * (magnitude[1:] + magnitude[:-1]))
        if not np.isfinite(angle):
            raise ValueError('Nonfinite turn preview')
        return angle >= TURN_ANGLE_RAD

    def _select(self, current_input, view, X_lon, X_lat, t_now, lon, lat, info):
        trial = self.stats['footprint_trial']
        turn_speed = self._mode == 'turn_speed'
        if turn_speed and not self._approaching_turn(view, X_lon[0], lon):
            return lon, lat
        margin, progress, _, key = self._assess(current_input, lon, lat)
        trial['checked'] += 1
        if margin >= TRIGGER_M:
            return lon, lat
        trial['warnings'] += 1
        decision = dict(t=t_now, nominal_margin_m=margin, nominal_progress_m=progress, selected=False)
        trial['decisions'].append(decision)
        if self._mode == 'shadow':
            return lon, lat
        ego, observation = current_input.history.current_state
        _, surface = self._tiles.tile(key)
        best = None
        selected = None
        chosen = lon, lat
        minimum = max(TRIGGER_M if turn_speed else MIN_CLEARANCE_M, margin + MIN_GAIN_M)
        counts = dict(solved=0, clearance_rejected=0, progress_rejected=0, step_rejected=0)
        if turn_speed:
            decision['candidates'] = counts
        for fraction, offset, alt_lon, alt_lat in self._candidates(view, X_lon, X_lat, t_now, info['homotopy']):
            counts['solved'] += 1
            clearance, advance, (mid_tick, next_tick), _ = self._assess(current_input, alt_lon, alt_lat)
            if clearance < minimum:
                counts['clearance_rejected'] += 1
                continue
            if advance < MIN_PROGRESS_RATIO * max(0., progress):
                counts['progress_rejected'] += 1
                continue
            rank = (advance, clearance) if turn_speed else (min(clearance, TRIGGER_M), advance)
            if best is not None and rank <= best:
                continue
            if not all(executable_step(ego, next_tick[kind], surface, observation.tracked_objects, intermediate_ego=mid_tick[kind])
                       for kind in ('plan', 'actuator')):
                counts['step_rejected'] += 1
                continue
            best, chosen = rank, (alt_lon, alt_lat)
            selected = dict(selected=True, fraction=fraction, offset_m=offset, margin_m=clearance, progress_m=advance)
        if selected is not None:
            decision.update(selected)
            trial['adopted'] += 1
        return chosen

    def _plan_view(self, current_input, view, X_lon, X_lat, t_now):
        if self._mode == 'rear_axle':
            self._rear_input = None
        lon, lat, info = super()._plan_view(current_input, view, X_lon, X_lat, t_now)
        if (info.get('status') != 'optimal' or info.get('escape_level') != 0 or info.get('aeb')
                or info.get('brake_intent') or self._planner.l1_active or X_lon[1] < 1.):
            return lon, lat, info
        started = perf_counter()
        try:
            if self._mode == 'rear_axle':
                if self._approaching_turn(view, X_lon[0], lon):
                    self._rear_input = current_input
            elif self._mode in MATCHED_PROPOSALS or self._mode in ('proposal_shadow', *PREPARED_MODES):
                lon, lat = self._matched_select(current_input, view, X_lon, X_lat, t_now, lon, lat, info)
            else:
                lon, lat = self._select(current_input, view, X_lon, X_lat, t_now, lon, lat, info)
        except Exception as error:
            trial = self.stats['footprint_trial']
            trial['errors'] += 1
            trial.setdefault('first_error', f'{type(error).__name__}: {error}')
        info['latency_ms'] += (perf_counter() - started) * 1e3
        return lon, lat, info