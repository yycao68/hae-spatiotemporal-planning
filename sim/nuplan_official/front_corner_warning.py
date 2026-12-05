"""Shadow evaluation of a measured-state front-corner warning on official nuPlan logs."""

import argparse
from collections import Counter, defaultdict
from copy import copy
from functools import lru_cache
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
import yaml
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBoxPointType
from nuplan.common.actor_state.state_representation import Point2D, StateVector2D, TimePoint
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import DrivableAreaComplianceStatistics
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.tracker.tracker_utils import (
    get_interpolated_reference_trajectory_poses, get_velocity_curvature_profiles_with_derivatives_from_poses)
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from .brake_intent import AEBReleaseTracker
from .road_departure_audit import configured_threshold, corner_flags, official_event_indices, paired_cohort, read_history, road_union

TICK_US = 100_000
HORIZONS_US = (TICK_US, 2 * TICK_US)
LONG_HORIZONS_US = (3 * TICK_US, 4 * TICK_US, 5 * TICK_US)
ALIGN_TOL_US = 20_000
METHODS = ('measured', 'plan')
ACTUATOR_METHODS = ('actuator', *METHODS)
FRONT = (OrientedBoxPointType.FRONT_LEFT, OrientedBoxPointType.FRONT_RIGHT)


def forecast_axes(actuator):
    return (LONG_HORIZONS_US, ACTUATOR_METHODS) if actuator else (HORIZONS_US, METHODS)


def controller_settings(controller):
    """Resolve only the archived devkit controller types, using each logged ego's vehicle geometry."""
    if controller['_target_'] != 'nuplan.planning.simulation.controller.two_stage_controller.TwoStageController':
        raise ValueError('Unsupported archived ego controller')
    result = {}
    for key, cls in (('tracker', LQRTracker), ('motion_model', KinematicBicycleModel)):
        params = dict(controller[key])
        target = params.pop('_target_')
        if key == 'tracker' and target == f'{AEBReleaseTracker.__module__}.{AEBReleaseTracker.__name__}':
            cls = AEBReleaseTracker
            result['brake_intent_interlock'] = True
        if target != f'{cls.__module__}.{cls.__name__}':
            raise ValueError(f'Unsupported archived {key}')
        params.pop('_convert_', None)
        if params.pop('vehicle', '${scenario_builder.vehicle_parameters}') != '${scenario_builder.vehicle_parameters}':
            raise ValueError(f'Unexpected archived vehicle parameters for {key}')
        bound = inspect.signature(cls).bind(vehicle=None, **params)
        bound.apply_defaults()
        result[key] = {name: value for name, value in bound.arguments.items() if name != 'vehicle'}
    if result['tracker']['discretization_time'] != TICK_US / 1e6:
        raise ValueError('The tracker tick must match the forecast tick')
    return result


def fixed_plan_tracker(tracker, plan):
    """Use the devkit fit once for this rollout; leave the configured tracker and its brake law untouched."""
    if type(tracker) not in (AEBReleaseTracker, LQRTracker):
        raise ValueError('Fixed-plan preview requires a known LQR tracker')
    step = tracker._discretization_time
    horizon = tracker._tracking_horizon
    times, poses = get_interpolated_reference_trajectory_poses(plan, step)
    velocity, _, curvature, _ = get_velocity_curvature_profiles_with_derivatives_from_poses(
        discretization_time=step, poses=poses, jerk_penalty=tracker._jerk_penalty,
        curvature_rate_penalty=tracker._curvature_rate_penalty)
    offsets = np.arange(horizon) * step

    def profile_at(current_iteration, trajectory):
        if trajectory is not plan:
            raise ValueError('Fixed reference used with a different trajectory')
        now = current_iteration.time_point.time_s
        return (float(np.interp(now + horizon * step, times[:-1], velocity)),
                np.interp(now + offsets, times[:-1], curvature))

    preview = copy(tracker)
    preview._compute_reference_velocity_and_curvature_profile = profile_at
    return preview


def forecasts_at_callback(sample, model, *, tracker=None, horizons=None, fit_once=False):
    """Forecast from this callback alone; later controls, timestamps and measurements are not inputs."""
    measured = sample.ego_state
    plan = sample.trajectory
    if not plan.start_time.time_us <= measured.time_us < plan.end_time.time_us:
        raise ValueError('The available command does not cover this callback')
    speed = measured.dynamic_car_state.rear_axle_velocity_2d.x
    if not all(math.isfinite(value) for value in (speed, measured.tire_steering_angle, *measured.rear_axle)):
        raise ValueError('Nonfinite measured bicycle state')
    state = EgoState.build_from_rear_axle(rear_axle_pose=measured.rear_axle, rear_axle_velocity_2d=StateVector2D(speed, 0.),
                rear_axle_acceleration_2d=StateVector2D(0., 0.), tire_steering_angle=measured.tire_steering_angle,
                time_point=measured.time_point, vehicle_parameters=measured.car_footprint.vehicle_parameters)
    command = state.dynamic_car_state
    if horizons is None:
        horizons = HORIZONS_US if tracker is None else LONG_HORIZONS_US
    else:
        horizons = tuple(horizons)
        if not horizons or horizons != tuple(sorted(set(horizons))) or any(
                not isinstance(horizon, int) or horizon <= 0 or horizon % TICK_US for horizon in horizons):
            raise ValueError('Forecast horizons must be increasing positive multiples of the tracker tick')
    tracked = measured
    tick = TimePoint(TICK_US)
    if measured.time_us + horizons[-1] > plan.end_time.time_us:
        raise ValueError('Command horizon does not cover the forecast')
    if fit_once:
        tracker = fixed_plan_tracker(tracker, plan)
    result = {}
    for step in range(horizons[-1] // TICK_US):
        state = model.propagate_state(state, command, tick)
        if tracker is not None:
            current = SimulationIteration(tracked.time_point, sample.iteration.index + step)
            following = SimulationIteration(state.time_point, current.index + 1)
            control = tracker.track_trajectory(current, following, tracked, plan)
            tracked = model.propagate_state(tracked, control, tick)
        horizon = (step + 1) * TICK_US
        if horizon in horizons:
            result[horizon] = {'measured': state, 'plan': plan.get_state_at_time(state.time_point)}
            if tracker is not None:
                result[horizon]['actuator'] = tracked
    return result


class MapTiles:
    """Static map crops selected only by the measured center at forecast time."""

    def __init__(self, map_api):
        self.map_api = map_api

    @lru_cache(maxsize=128)
    def tile(self, key):
        center = Point2D(*(64. * (value + .5) for value in key))
        window, surface = road_union(self.map_api, center, 72.)
        shapely.prepare(surface)
        return window.bounds, surface

    def footprint_margins(self, key, coordinates):
        """Signed four-corner clearances in metres, saturated at +/-1 m inside a known map crop."""
        bounds, surface = self.tile(key)
        corners = np.asarray(coordinates, dtype=float)
        if corners.shape[-2:] != (4, 2) or not corners.size or not np.isfinite(corners).all():
            raise ValueError('Expected finite four-corner footprints')
        flat = corners.reshape(-1, 2)
        if np.any(flat.min(axis=0) <= np.array(bounds[:2]) + 1.) or np.any(flat.max(axis=0) >= np.array(bounds[2:]) - 1.):
            raise ValueError('Unknown footprint clearance outside fixed local map crop')
        points = shapely.points(flat)
        inside = shapely.covers(surface, points)
        distance = shapely.distance(surface.boundary, points)
        if not np.isfinite(distance).all():
            raise ValueError('Unknown footprint clearance on empty or invalid map surface')
        return (np.where(inside, 1., -1.) * np.minimum(distance, 1.)).reshape(corners.shape[:-1])

    def masks(self, key, coordinates, threshold):
        bounds, surface = self.tile(key)
        flat = coordinates.reshape(-1, 2)
        if (not np.isfinite(flat).all() or np.any(flat.min(axis=0) <= np.array(bounds[:2]) + threshold)
                or np.any(flat.max(axis=0) >= np.array(bounds[2:]) - threshold)):
            raise ValueError('Unknown front-corner clearance outside fixed local map crop')
        outside = ~shapely.contains_xy(surface, flat[:, 0], flat[:, 1])
        beyond = np.zeros(len(flat), dtype=bool)
        beyond[outside] = shapely.distance(surface, shapely.points(flat[outside])) >= threshold
        pair = beyond.reshape(coordinates.shape[:-1])
        return pair[..., 0].astype(np.uint8) + 2 * pair[..., 1].astype(np.uint8)


def front_xy(state):
    corners = [state.car_footprint.corner(side) for side in FRONT]
    return [(point.x, point.y) for point in corners]


def geometric_masks(samples, tiles, threshold, *, model=None, tracker=None):
    if model is None:
        model = KinematicBicycleModel(samples[0].ego_state.car_footprint.vehicle_parameters)
    horizons, methods = forecast_axes(tracker is not None)
    columns = [('observed', 0), *((method, horizon) for horizon in horizons for method in methods)]
    coordinates = np.empty((len(samples), len(columns), 2, 2))
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        measured = sample.ego_state
        groups[(math.floor(measured.center.x / 64.), math.floor(measured.center.y / 64.))].append(index)
        predicted = forecasts_at_callback(sample, model, tracker=tracker)
        coordinates[index, 0] = front_xy(measured)
        for column, (method, horizon) in enumerate(columns[1:], 1):
            coordinates[index, column] = front_xy(predicted[horizon][method])
    masks = np.empty(coordinates.shape[:2], dtype=np.uint8)
    for key, indices in groups.items():
        masks[indices] = tiles.masks(key, coordinates[indices], threshold)
    return {key: masks[:, column] for column, key in enumerate(columns)}


def score_horizon(stamps, raw_inside, masks, horizon, event_index, event_mask, fresh, methods=METHODS):
    steps = horizon // TICK_US
    lead = stamps[steps:] - stamps[:-steps]
    valid = np.abs(lead - horizon) <= ALIGN_TOL_US
    source = None if event_index is None or event_index < steps else event_index - steps
    if source is not None and not valid[source]:
        source = None
    raw_exits = np.flatnonzero(~raw_inside)
    first_raw = int(raw_exits[0]) if raw_exits.size else None
    signed_us = int(stamps[first_raw] - stamps[source]) if first_raw is not None and source is not None else None
    result = dict(valid_callbacks=int(valid.sum()), misaligned=int((~valid).sum()), event_source=source,
                  actual_lead_us=int(lead[source]) if source is not None else None,
                  raw_exit_lead_us=signed_us, ticks_before_first_exit=first_raw - source if signed_us is not None else None,
                  before_first_raw_exit=signed_us > 0 if signed_us is not None else None,
                  inside_at_issue=bool(raw_inside[source]) if source is not None else None,
                  new_plan_at_issue=bool(fresh[source]) if source is not None else None)
    for method in methods:
        predicted = masks[method, horizon][:-steps]
        alerted = np.flatnonzero(valid & (predicted != 0))
        event_prediction = int(predicted[source]) if source is not None else None
        result[method] = dict(alert_frames=len(alerted), first_alert_frame=int(alerted[0]) if len(alerted) else None,
                              event_mask=event_prediction, hit=bool(event_mask & event_prediction)
                              if event_mask and event_prediction is not None else None)
    return result


def controller_replay_check(samples, tracker, model):
    """Fidelity check only: apply the archived command at the recorded time interval, after forecasts are fixed."""
    errors = []
    middle = (len(samples) - 2) // 2
    for index in (middle, middle + 1):
        current, following = samples[index:index + 2]
        control = tracker.track_trajectory(current.iteration, following.iteration, current.ego_state, current.trajectory)
        tick = following.iteration.time_point - current.iteration.time_point
        predicted = model.propagate_state(current.ego_state, control, tick)
        actual = following.ego_state
        yaw = predicted.rear_axle.heading - actual.rear_axle.heading
        errors.append((math.hypot(predicted.rear_axle.x - actual.rear_axle.x, predicted.rear_axle.y - actual.rear_axle.y),
                       abs(math.atan2(math.sin(yaw), math.cos(yaw))), abs(predicted.tire_steering_angle - actual.tire_steering_angle),
                       abs(predicted.dynamic_car_state.rear_axle_velocity_2d.x - actual.dynamic_car_state.rear_axle_velocity_2d.x)))
    maxima = np.max(errors, axis=0)
    if not np.isfinite(maxima).all() or (maxima > 1e-6).any():
        raise ValueError(f'Archived controller did not reproduce mid-scenario transitions: {maxima}')
    return dict(zip(('position_m', 'heading_rad', 'steering_rad', 'speed_mps'), maxima.tolist()))


def evaluate_scenario(simulation, archive, passed, threshold, tiles, *, controller=None):
    horizons, methods = forecast_axes(controller is not None)
    samples = simulation.simulation_history.data
    states = [sample.ego_state for sample in samples]
    stamps = np.array([state.time_us for state in states], dtype=np.int64)
    raw = np.asarray(archive.time_series_values)
    if (len(stamps) <= horizons[-1] // TICK_US or np.any(np.diff(stamps) <= 0) or not np.array_equal(stamps, archive.time_series_timestamps)
            or raw.shape != stamps.shape or not np.isin(raw, [0., 1.]).all()):
        raise ValueError('Invalid or unmatched archived execution times and corner flags')
    vehicle = samples[0].ego_state.car_footprint.vehicle_parameters
    model = KinematicBicycleModel(vehicle, **controller['motion_model']) if controller else KinematicBicycleModel(vehicle)
    tracker_cls = AEBReleaseTracker if controller and controller.get('brake_intent_interlock') else LQRTracker
    tracker = tracker_cls(vehicle=vehicle, **controller['tracker']) if controller else None
    masks = geometric_masks(samples, tiles, threshold, model=model, tracker=tracker)
    fidelity = controller_replay_check(samples, tracker, model) if tracker is not None else None
    fresh = np.array([sample.trajectory.start_time.time_us == sample.ego_state.time_us for sample in samples])
    event_index, event_mask, offending = None, 0, []
    if not passed:
        metric = DrivableAreaComplianceStatistics('drivable_area_compliance', 'shadow', None, threshold)
        _, event_index, centers, corners = official_event_indices(tiles.map_api, states, metric, raw, stamps)
        if event_index is None:
            raise ValueError('Archived official breach did not reproduce')
        offending = corner_flags(tiles.map_api, metric, states[event_index], centers[event_index],
                                 corners[event_index])['over_tolerance']
        event_mask = int('FL' in offending) + 2 * int('FR' in offending)
        if not offending:
            raise ValueError('No offending corner at the official breach')
    observed = masks['observed', 0]
    raw_exits = np.flatnonzero(raw == 0.)
    return dict(frames=len(states), compliant=bool(passed), first_breach=event_index, offending=offending,
                controller_replay_max_error=fidelity,
                first_raw_exit=int(raw_exits[0]) if len(raw_exits) else None,
                observed_front_mask_at_event=int(observed[event_index]) if event_index is not None else None,
                observed_geometric_breach_frames=int(np.count_nonzero(observed)),
                horizons={str(horizon // 1000): score_horizon(stamps, raw.astype(bool), masks, horizon,
                          event_index, event_mask, fresh, methods) for horizon in horizons})


def positive_lead_ms(times_us):
    if not times_us:
        return None
    values = np.asarray(times_us) / 1000.
    return dict(n=len(values), min=float(values.min()), median=float(np.median(values)), max=float(values.max()))


def aggregate(cases, *, actuator=False):
    horizons, methods = forecast_axes(actuator)
    compliant = [case for case in cases if case['compliant']]
    failed = [case for case in cases if not case['compliant']]
    front = [case for case in failed if set(case['offending']) & {'FL', 'FR'}]
    result = dict(scenarios=len(cases), logs=len({case['log'] for case in cases}),
                  frames=sum(case['frames'] for case in cases), groups=dict(Counter(case['group'] for case in cases)),
                  compliant=len(compliant), failures=len(failed), first_breach_front=len(front),
                  first_breach_rear_only=len(failed) - len(front),
                  geometric_positive_controls=sum(case['observed_geometric_breach_frames'] > 0 for case in compliant),
                  horizons={})
    for horizon in horizons:
        key = str(horizon // 1000)
        eligible = [(case['group'], case['horizons'][key]) for case in front if case['horizons'][key]['event_source'] is not None]
        controls = [case['horizons'][key] for case in compliant]
        if any(row['valid_callbacks'] == 0 for row in controls):
            raise ValueError('Compliant scenario has no scorable callback')
        section = dict(eligible=len(eligible), no_eligible_issue=len(front) - len(eligible),
                       before_any_exit_eligible=sum(row['before_first_raw_exit'] for _, row in eligible),
                       two_ticks_eligible=sum(row['ticks_before_first_exit'] >= 2 for _, row in eligible),
                       fully_inside_eligible=sum(row['inside_at_issue'] for _, row in eligible),
                       new_plan_eligible=sum(row['new_plan_at_issue'] for _, row in eligible),
                       groups_eligible=dict(Counter(group for group, _ in eligible)),
                       control_scenarios=len(controls), control_callbacks=sum(row['valid_callbacks'] for row in controls),
                       misaligned_callbacks=sum(case['horizons'][key]['misaligned'] for case in cases))
        for method in methods:
            hits = [(group, row) for group, row in eligible if row[method]['hit']]
            section[method] = dict(hits=len(hits), hits_before_any_exit=sum(row['before_first_raw_exit'] for _, row in hits),
                                   hits_two_ticks_early=sum(row['ticks_before_first_exit'] >= 2 for _, row in hits),
                                   positive_raw_lead_ms=positive_lead_ms([row['raw_exit_lead_us'] for _, row in hits if row['before_first_raw_exit']]),
                                   hits_while_inside=sum(row['inside_at_issue'] for _, row in hits),
                                   hits_on_new_plan=sum(row['new_plan_at_issue'] for _, row in hits),
                                   hits_by_group=dict(Counter(group for group, _ in hits)),
                                   false_alert_scenarios=sum(row[method]['alert_frames'] > 0 for row in controls),
                                   false_alert_callbacks=sum(row[method]['alert_frames'] for row in controls))
        result['horizons'][key] = section
    if actuator:
        result['controller_replay_steps'] = 2 * len(cases)
        result['controller_replay_max_error'] = {key: max(case['controller_replay_max_error'][key] for case in cases)
                            for key in cases[0]['controller_replay_max_error']}
        result['across_horizons'] = {}
        for method in methods:
            detections = [[row for row in case['horizons'].values() if row[method]['hit']] for case in front]
            earliest = [max(row['raw_exit_lead_us'] for row in rows) for rows in detections if rows]
            result['across_horizons'][method] = dict(
                hits=sum(bool(rows) for rows in detections), before_first_exit=sum(lead > 0 for lead in earliest),
                two_ticks_early=sum(any(row['ticks_before_first_exit'] >= 2 for row in rows) for rows in detections),
                two_ticks_early_on_replan=sum(any(row['ticks_before_first_exit'] >= 2 and row['new_plan_at_issue'] for row in rows) for rows in detections),
                earliest_positive_raw_lead_ms=positive_lead_ms([lead for lead in earliest if lead > 0]),
                false_alert_scenarios=sum(any(row[method]['alert_frames'] for row in case['horizons'].values()) for case in compliant))
    return result


def markdown(out):
    stats = out['summary']
    methods = out['methods']
    title = 'Actuator-aware front-corner warning' if out['actuator_aware'] else 'Front-corner warning'
    lines = [f'# {title}: offline shadow test', '',
             f"HAE-Sync, official mini, non-reactive traffic. {stats['scenarios']} scenarios, "
             f"{stats['logs']} logs, {stats['frames']} execution frames. Source: `{Path(out['run']).name}`.", '',
             'A hit predicts the same front corner as the first official breach at the specified horizon. '
             'False alerts are counted in all ultimately road-compliant HAE-Sync scenarios. No forecast changes the command.', '',
             '| Horizon | Predictor | Hits / eligible first breaches | Hits before first raw exit / eligible | '
             'Hits at least two ticks before first exit / eligible | Compliant scenarios warned / total | False warning callbacks / eligible |',
             '|---|---|---:|---:|---:|---:|---:|']
    for horizon, row in stats['horizons'].items():
        for method in methods:
            values = row[method]
            lines.append(f"| {horizon} ms | {method} | {values['hits']}/{row['eligible']} | "
                         f"{values['hits_before_any_exit']}/{row['before_any_exit_eligible']} | "
                         f"{values['hits_two_ticks_early']}/{row['two_ticks_eligible']} | "
                         f"{values['false_alert_scenarios']}/{row['control_scenarios']} | "
                         f"{values['false_alert_callbacks']}/{row['control_callbacks']} |")
    lines += ['', f"{stats['failures']} official failures; {stats['first_breach_front']} first breaches involved a front corner. "
              f"Rear-only first breaches: {stats['first_breach_rear_only']}. Compliant scenarios where the *observed* fronts "
              f"crossed the geometric tolerance: {stats['geometric_positive_controls']}.", '',
              f"The warning uses distance of FL or FR to the static road/lane/lane-connector union, at least "
              f"{out['threshold_m']:.2f} m outside; the outcome is the devkit metric, which also uses route context. "
              'Each 10 Hz callback, including cache returns, supplies only its current measured state and '
              'available plan. The measured predictor holds speed and steering fixed. '
              'The plan baseline samples the available command at the same fixed future time. Ground truth uses the '
              'corresponding recorded frame only when elapsed time is within 20 ms of that horizon. No warning '
              'after the first breach is credited as a detection. Missing issue times are not counted as forecastable.', '',
              'This is a retrospective, simulator-specific alarm test, not a prevention experiment. The simulator '
              'uses the same forward-Euler bicycle; its next pose already depends on the current speed and steering, '
              'making the one-step result partly a consistency check. A warning before the official penalty may still '
              'arrive after the first uncompensated corner exit. Scenario and callback counts are not independent samples.']
    if out['actuator_aware']:
        motion = out['controller']['motion_model']
        lines += ['', '## Actionable lead time', '',
                  f"The actuator predictor re-runs the archived LQR every 0.1 s on the plan already issued; it never sees "
                  f"later replans. Steering and acceleration time constants are {motion['steering_angle_time_constant']} and "
                  f"{motion['accel_time_constant']} s. Separate one-step fidelity checks: {stats['controller_replay_steps']}.", '',
                  'Distinct scenarios across the three horizons. Two recorded ticks before first raw exit are roughly '
                  'one planner period (0.2 s); this is an opportunity to respond, not proof of sufficient stopping distance.', '',
                  '| Predictor | Detected | Before first exit | Two ticks early | Two ticks early on a new plan | '
                  'Median positive lead to first exit (ms) | Compliant scenarios warned |', '|---|---:|---:|---:|---:|---:|---:|']
        for method, row in stats['across_horizons'].items():
            lead = row['earliest_positive_raw_lead_ms']
            median = f"{lead['median']:.1f}" if lead else 'n/a'
            lines.append(f"| {method} | {row['hits']}/{stats['first_breach_front']} | {row['before_first_exit']} | "
                         f"{row['two_ticks_early']} | {row['two_ticks_early_on_replan']} | {median} | "
                         f"{row['false_alert_scenarios']}/{stats['compliant']} |")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-root', type=Path, required=True, help='Official experiment root containing exp/')
    parser.add_argument('--out', type=Path, required=True, help='New output directory; no existing report is replaced')
    parser.add_argument('--case', action='append', dest='tokens', help='Optional diagnostic subset of the canonical cohort')
    parser.add_argument('--actuator-aware', action='store_true', help='Compare archived LQR plus actuator lags, held steering and plan at 300/400/500 ms')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output directory')
    roots, all_cases, counts = paired_cohort(args.exp_root / 'exp', select_hae_only=False)
    run = roots['hae']
    controller = yaml.safe_load((run / 'code/hydra/config.yaml').read_text())['ego_controller']
    if (not controller['motion_model']['_target_'].endswith('.KinematicBicycleModel')
            or controller['tracker']['discretization_time'] != TICK_US / 1e6):
        raise ValueError('This protocol requires the archived 0.1 s kinematic-bicycle configuration')
    setup = controller_settings(controller) if args.actuator_aware else None
    horizons, methods = forecast_axes(args.actuator_aware)
    threshold = configured_threshold(run)
    archive = pd.read_parquet(run / 'metrics/corners_in_drivable_area.parquet', columns=['scenario_name', 'log_name',
             'scenario_type', 'time_series_values', 'time_series_timestamps']).set_index('scenario_name', verify_integrity=True).sort_index()
    if not archive[['log_name', 'scenario_type']].equals(all_cases[['log_name', 'scenario_type']]):
        raise ValueError('Official corner data and scored cohorts differ')
    if args.tokens and (len(set(args.tokens)) != len(args.tokens) or not set(args.tokens) <= set(all_cases.index)):
        parser.error('Invalid or duplicate case tokens')
    selection = all_cases.loc[sorted(args.tokens)] if args.tokens else all_cases
    maps, cases = {}, []
    for index, (token, meta) in enumerate(selection.iterrows(), 1):
        if index == 1 or index % (5 if args.actuator_aware else 10) == 0 or index == len(selection):
            print(f'{index}/{len(selection)} {token}', flush=True)
        simulation = read_history(run, token, meta, 'HAENuPlanPlanner[hae]')
        api = simulation.simulation_history.map_api
        if api.map_name not in maps:
            maps[api.map_name] = MapTiles(api)
        passed = bool(meta.drivable_area_compliance)
        values = evaluate_scenario(simulation, archive.loc[token], passed, threshold, maps[api.map_name], controller=setup)
        group = 'compliant' if passed else 'hae_only' if meta.idm_compliant else 'shared_failure'
        cases.append(dict(token=token, log=meta.log_name, scenario_type=meta.scenario_type, group=group, **values))
    stats = aggregate(cases, actuator=args.actuator_aware)
    if not args.tokens and (stats['scenarios'] != counts['scenarios'] or stats['failures'] != counts['hae_only'] + counts['both']):
        raise ValueError('Incomplete official cohort')
    out = dict(run=str(run.resolve()), subset=bool(args.tokens), cohort=counts, threshold_m=threshold,
               horizons_us=horizons, methods=methods, actuator_aware=args.actuator_aware, controller=setup,
               alignment_tolerance_us=ALIGN_TOL_US, summary=stats, cases=cases)
    payload = json.dumps(out, indent=1, allow_nan=False) + '\n'
    summary = markdown(out)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'shadow.json').write_text(payload)
    (args.out / 'summary.md').write_text(summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()