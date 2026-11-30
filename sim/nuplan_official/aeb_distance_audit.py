"""Measure travel, observed stops, and safety from paired actuator and sharp-QP histories."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from hydra.utils import instantiate
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import EgoAtFaultCollisionStatistics
from nuplan.planning.simulation.history.simulation_history import SimulationHistory

from . import summarize
from .onset_trial import NAME, check_run_counts, longitudinal, read_history
from .road_departure_audit import DrivableAreaComplianceStatistics, configured_threshold, corner_flags


STOP_SPEED = .10
STOP_HOLD_US = 500_000
STOP_HORIZON_US = 8_000_000


def distances(stamps, positions, speeds):
    stamps, positions, speeds = map(np.asarray, (stamps, positions, speeds))
    if (stamps.ndim != 1 or len(stamps) < 2 or not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)
            or positions.shape != (len(stamps), 2) or speeds.shape != stamps.shape
            or not np.isfinite(positions).all() or not np.isfinite(speeds).all() or np.any(speeds < 0.)):
        raise ValueError('Invalid physical trajectory')
    elapsed = stamps - stamps[0]
    travelled = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    result = {f'd{seconds}': float(np.interp(seconds * 1_000_000, elapsed, travelled))
              if elapsed[-1] >= seconds * 1_000_000 else None for seconds in (1, 2)}
    result.update(stop=None, stop_s=None, available_s=float(elapsed[-1] * 1e-6))
    for index in np.flatnonzero((elapsed <= STOP_HORIZON_US) & (speeds <= STOP_SPEED)):
        end = np.searchsorted(elapsed, elapsed[index] + STOP_HOLD_US)
        if end < len(elapsed) and np.all(speeds[index:end + 1] <= STOP_SPEED):
            result.update(stop=float(travelled[index]), stop_s=float(elapsed[index] * 1e-6))
            break
    return result


def load_cell(root, name, ids):
    check_run_counts(root, name, len(ids))
    data, directory = summarize.load(name, exp=root / 'exp')
    meta = data[data.log_name.notna()].set_index('scenario', verify_integrity=True)
    if set(meta.index) != set(ids):
        raise ValueError(f'{name}: unexpected scored cohort')
    return Path(directory), meta


def sample_case(simulation, first):
    samples = simulation.simulation_history.data[first['frame']:]
    states = [sample.ego_state for sample in samples]
    stamps = np.array([state.time_us for state in states])
    if not len(stamps) or stamps[0] != first['stamp_us']:
        raise ValueError('No common onset timestamp')
    entry = states[0]
    positions = [[state.rear_axle.x, state.rear_axle.y] for state in states]
    speeds = [state.dynamic_car_state.rear_axle_velocity_2d.magnitude() for state in states]
    return stamps, dict(entry=[*longitudinal(entry), *entry.rear_axle, entry.tire_steering_angle],
                        tag=getattr(samples[0].trajectory, 'brake_intent', None), **distances(stamps, positions, speeds))


def paired_values(cases, left, right, key):
    eligible = [row for row in cases if row[left][key] is not None and row[right][key] is not None]
    if not eligible:
        return {'pairs': 0}
    base, active = (np.array([row[arm][key] for row in eligible]) for arm in (left, right))
    delta = active - base
    logs, inverse = np.unique([row['log'] for row in eligible], return_inverse=True)
    draws = np.random.default_rng(0).integers(len(logs), size=(5000, len(logs)))
    weights, totals = np.bincount(inverse), np.bincount(inverse, weights=delta)
    ci = np.percentile(totals[draws].sum(axis=1) / weights[draws].sum(axis=1), [2.5, 97.5])
    return dict(pairs=len(delta), logs=len(logs), mean_base_m=float(base.mean()), mean_test_m=float(active.mean()),
                mean_delta_m=float(delta.mean()), median_delta_m=float(np.median(delta)),
                range_delta_m=[float(delta.min()), float(delta.max())], exploratory_mean_ci95_m=ci.tolist(),
                shorter_over_1cm=int((delta < -.01).sum()), longer_over_1cm=int((delta > .01).sum()))


def comparison(cases, left, right, *, exposed=False):
    matched = [row for row in cases.values() if row[f'match_{left}_{right}'] and (not exposed or row[right]['tag'] == 'aeb_qp')]
    stops = [(row[left]['stop'] is not None, row[right]['stop'] is not None) for row in matched]
    return dict(matched=len(matched), complete_eight_s_plus_hold=sum(row[left]['available_s'] >= 8.5 for row in matched),
                stop_status=dict(both=stops.count((True, True)), base_only=stops.count((True, False)),
                                 test_only=stops.count((False, True)), neither_observed=stops.count((False, False))),
                distances={key: paired_values(matched, left, right, key) for key in ('d1', 'd2', 'stop')})


def spatial_replay(motion, path, frame):
    def poses_and_arc(samples):
        poses = np.array([list(sample.ego_state.rear_axle) for sample in samples[frame:]])
        poses[:, 2] = np.unwrap(poses[:, 2])
        return poses, np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]

    source, distance = poses_and_arc(motion.data)
    poses, arc = poses_and_arc(path.data)
    if not np.allclose(source[0], poses[0], atol=1e-6, rtol=0.) or distance[-1] > arc[-1] + 1e-8 or np.any(np.diff(arc) <= 0.):
        raise ValueError('Path requires extrapolation or has ambiguous poses')
    interpolated = np.column_stack([np.interp(distance, arc, values) for values in poses.T])
    samples = list(motion.data[:frame])
    for sample, pose in zip(motion.data[frame:], interpolated, strict=True):
        state = sample.ego_state
        dynamics = state.dynamic_car_state
        ego = EgoState.build_from_rear_axle(StateSE2(*pose), dynamics.rear_axle_velocity_2d, dynamics.rear_axle_acceleration_2d,
            state.tire_steering_angle, state.time_point, state.car_footprint.vehicle_parameters,
            angular_vel=dynamics.angular_velocity, angular_accel=dynamics.angular_acceleration, tire_steering_rate=dynamics.tire_steering_rate)
        samples.append(replace(sample, ego_state=ego))
    return SimulationHistory(motion.map_api, motion.mission_goal, samples)


def path_outcomes(history, scenario, lane_config, tolerance, onset_us):
    lane = instantiate(lane_config)
    lane.compute(history, scenario)
    collisions = EgoAtFaultCollisionStatistics('no_ego_at_fault_collisions', 'audit', lane)
    collisions.compute(history, scenario)
    metric = DrivableAreaComplianceStatistics('drivable_area_compliance', 'audit', lane, tolerance)
    first_road = None
    for state, center, corners in zip(history.extract_ego_state, lane.ego_driven_route, lane.corners_route, strict=True):
        _, far = metric.compute_violation_for_iteration(history.map_api, state.car_footprint.all_corners(), corners, center, False)
        if far:
            first_road = dict(after_onset_s=(state.time_us - onset_us) * 1e-6, **corner_flags(history.map_api, metric, state, center, corners))
            break
    return dict(all_contacts=sum(len(group.collisions_id_data) for group in collisions.all_collisions),
                fault_times_s=[(stamp - onset_us) * 1e-6 for stamp in collisions.timestamps_at_fault_collisions], first_road=first_road)


def nonreactive_geometry(cells, frame, stamp, token):
    simulations = {arm: read_history(directory, token, meta.loc[token], NAME) for arm, (directory, meta) in cells.items()}
    histories = {arm: simulation.simulation_history for arm, simulation in simulations.items()}
    settings = [yaml.safe_load((directory / 'code/hydra/config.yaml').read_text())['simulation_metric']['low_level']['ego_lane_change_statistics']
                for directory, _ in cells.values()]
    limits = [configured_threshold(directory) for directory, _ in cells.values()]
    if settings[0] != settings[1] or limits[0] != limits[1]:
        raise ValueError('Road or lane definitions differ')

    def boxes(sample):
        return sorted((obj.track_token, obj.tracked_object_type.name, *obj.box.center, obj.box.length, obj.box.width)
                      for obj in sample.observation.tracked_objects)

    for base, sharp in zip(histories['guard'].data, histories['sharp'].data, strict=True):
        if base.ego_state.time_us != sharp.ego_state.time_us or boxes(base) != boxes(sharp):
            raise ValueError('Non-reactive world geometry changed')
    results = {}
    for timing, path in (('guard', 'guard'), ('sharp', 'sharp'), ('sharp', 'guard')):
        history = spatial_replay(histories[timing], histories[path], frame)
        row = path_outcomes(history, simulations[timing].scenario, settings[0], limits[0], stamp)
        if timing == path:
            directory, scores = cells[timing]
            raw = pd.read_parquet(directory / 'metrics/no_ego_at_fault_collisions.parquet').set_index('scenario_name', verify_integrity=True)
            if (len(row['fault_times_s']) != raw.loc[token].number_of_all_at_fault_collisions_stat_value
                    or (row['first_road'] is None) != bool(scores.loc[token].drivable_area_compliance)):
                raise ValueError('Identity path does not reproduce archived scores')
        results[f'{timing}_timing_{path}_path'] = row
    return results


def audit(guard_root, sharp_root, geometry_case=None):
    source = json.loads((guard_root / 'onset.json').read_text())
    original = json.loads((guard_root / 'manifest.json').read_text())
    protocol = json.loads((sharp_root / 'manifest.json').read_text())
    official = json.loads((sharp_root / 'sharp.json').read_text())
    if not (source['source_sha256'] == original['source_sha256'] == protocol['control_sha256'] == official['control_sha256']
            and protocol['source_sha256'] == official['source_sha256'] and set(protocol['selected']) == {'nr', 'r'}):
        raise ValueError('Mismatched experiment sources or traffic modes')
    result = dict(guard_root=str(guard_root), sharp_root=str(sharp_root), stop_speed_mps=STOP_SPEED,
                  stop_horizon_s=STOP_HORIZON_US / 1e6, stop_hold_s=STOP_HOLD_US / 1e6, modes={})
    safety = {}
    for mode, ids in protocol['selected'].items():
        known = official['modes'][mode]['cases']
        if set(ids) != known.keys() or len(set(ids)) != len(ids):
            raise ValueError('Registered and scored tokens differ')
        cells = {arm: load_cell(guard_root, f'brake_{arm}_{mode}', original['emergency_cases'][mode]) for arm in ('stock', 'guard')}
        cells['sharp'] = load_cell(sharp_root, f'sharp_qp_{mode}', ids)
        cases = {}
        for token in ids:
            stock_first, first = (source['emergency_runs'][mode][arm]['events'][token]['first_positive'] for arm in ('stock', 'guard'))
            row = dict(log=original['scenarios'][token]['log'], frame=first['frame'], stamp_us=first['stamp_us'])
            clocks = []
            for arm, (directory, meta) in cells.items():
                if meta.loc[token].log_name != row['log'] or meta.loc[token].scenario_type != original['emergency_cases'][mode][token]['scenario_type']:
                    raise ValueError('Log or scenario type differs')
                stamps, row[arm] = sample_case(read_history(directory, token, meta.loc[token], NAME), first)
                clocks.append(stamps)
            if not all(np.array_equal(clocks[0], clock) for clock in clocks[1:]):
                raise ValueError('Physical clocks differ')
            row['match_stock_guard'] = bool(stock_first and stock_first['stamp_us'] == first['stamp_us']
                and row['stock']['tag'] == row['guard']['tag'] and np.allclose(row['stock']['entry'], row['guard']['entry'], atol=1e-4, rtol=0.))
            row['match_guard_sharp'] = bool(np.allclose(row['guard']['entry'], row['sharp']['entry'], atol=1e-4, rtol=0.))
            if row['match_guard_sharp'] != known[token]['matched']:
                raise ValueError('State match differs from registered analysis')
            for arm, archived in (('guard', 'base'), ('sharp', 'active')):
                if row[arm]['tag'] != known[token][archived]['tag'] or not np.allclose(row[arm]['entry'], known[token][archived]['entry'], atol=1e-6, rtol=0.):
                    raise ValueError('Onset does not reproduce the archived entry')
            cases[token] = row
        summary = dict(actuator=comparison(cases, 'stock', 'guard'), sharp=comparison(cases, 'guard', 'sharp'),
                       sharp_at_onset=comparison(cases, 'guard', 'sharp', exposed=True))
        result['modes'][mode] = dict(cases=cases, summary=summary)
        prevented = sorted(token for token, row in known.items() if row['matched'] and row['active']['tag'] == 'aeb_qp'
                           and row['base']['first_gain'] > 1e-6 and row['active']['first_gain'] <= 1e-6)
        rows = [cases[token] for token in prevented]
        safety[mode] = dict(prevented_ids=prevented, prevented_distances={key: paired_values(rows, 'guard', 'sharp', key) for key in ('d1', 'd2', 'stop')}, arms={})
        for arm in ('guard', 'sharp'):
            directory, meta = cells[arm]
            counts = pd.read_parquet(directory / 'metrics/no_ego_at_fault_collisions.parquet').set_index('scenario_name', verify_integrity=True)
            counts = counts.number_of_all_at_fault_collisions_stat_value
            safety[mode]['arms'][arm] = dict(fault_events=int(counts.loc[ids].sum()), affected=int((counts.loc[ids] > 0).sum()),
                road_failures=int(meta.loc[ids].drivable_area_compliance.eq(0.).sum()), prevented_faults=counts.loc[prevented].astype(int).to_dict(),
                prevented_road=meta.loc[prevented].drivable_area_compliance.eq(0.).to_dict())
        if mode == 'nr' and geometry_case is not None:
            case = cases[geometry_case]
            safety[mode]['geometry'] = nonreactive_geometry({arm: cells[arm] for arm in ('guard', 'sharp')}, case['frame'], case['stamp_us'], geometry_case)
        print(f'{mode}: {len(cases)} three-arm histories verified', flush=True)
    return result, safety


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guard-root', type=Path, required=True)
    parser.add_argument('--sharp-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New audit directory')
    parser.add_argument('--geometry-case', help='Optional non-reactive token for a fixed-traffic geometry replay')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Audit output already exists')
    result, safety = audit(args.guard_root.resolve(), args.sharp_root.resolve(), args.geometry_case)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in (('distances', result), ('safety', safety)):
        (args.out / f'{name}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()