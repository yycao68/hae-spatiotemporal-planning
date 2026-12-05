"""Offline audit of planned and tracked footprints in official nuPlan simulation logs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point, box
from shapely.ops import unary_union

from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import DrivableAreaComplianceStatistics
from nuplan.planning.metrics.utils.route_extractor import extract_corners_route, get_route
from nuplan.planning.metrics.utils.state_extractors import extract_ego_center
from nuplan.planning.simulation.simulation_log import SimulationLog

from . import summarize

CORNERS = ('FL', 'RL', 'RR', 'FR')


def prior_plan(samples, index, min_lead_us=0):
    """Last available plan issued at least min_lead_us before this pose, never the current callback."""
    if not 0 <= index < len(samples) or min_lead_us < 0:
        raise ValueError('Invalid event index or lead time')
    target = samples[index].ego_state.time_point
    for callback in range(index - 1, -1, -1):
        sample = samples[callback]
        trajectory = sample.trajectory
        issued = trajectory.start_time.time_us
        if not issued <= sample.ego_state.time_us < target.time_us:
            raise ValueError('Noncausal history timestamps')
        if target.time_us - issued < min_lead_us:
            continue
        if trajectory.end_time.time_us < target.time_us:
            return None
        return callback, trajectory, trajectory.get_state_at_time(target)
    return None


def configured_threshold(run):
    config = yaml.safe_load((Path(run) / 'code/hydra/config.yaml').read_text())

    def find_metric(node):
        if isinstance(node, dict):
            if str(node.get('_target_', '')).endswith('.DrivableAreaComplianceStatistics'):
                yield float(node['max_violation_threshold'])
            else:
                for child in node.values():
                    yield from find_metric(child)

    values = list(find_metric(config['simulation_metric']))
    if len(values) != 1 or not np.isfinite(values[0]) or values[0] <= 0.:
        raise ValueError(f'{run}: missing or ambiguous road tolerance: {values}')
    return values[0]


def road_union(map_api, center, radius):
    window = box(center.x - radius, center.y - radius, center.x + radius, center.y + radius)
    drive = map_api._get_vector_map_layer(SemanticMapLayer.DRIVABLE_AREA)
    indices = drive.sindex.query(window, predicate='intersects')
    polygons = list(drive.geometry.iloc[indices])
    lanes = map_api.get_proximal_map_objects(center, radius, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR])
    polygons.extend(edge.polygon for objects in lanes.values() for edge in objects)
    if not polygons:
        raise ValueError('No road polygons around query')
    return window, unary_union(polygons)


class RoadSurface:
    """Union of whole local drivable-area, lane and lane-connector polygons; no internal lane boundaries."""

    def __init__(self, map_api, states):
        centers = np.array([(state.center.x, state.center.y) for state in states])
        low, high = centers.min(axis=0), centers.max(axis=0)
        center = Point2D(*((low + high) / 2.))
        radius = float(max(high - low) / 2. + 60.)
        self.window, self.surface = road_union(map_api, center, radius)
        self.boundary = self.surface.boundary

    def clearances(self, state, *, heading=None):
        footprint = state.car_footprint
        if heading is not None:
            center = StateSE2(state.center.x, state.center.y, heading)
            footprint = OrientedBox(center, footprint.length, footprint.width, footprint.height)
        distances = {}
        for label, corner in zip(CORNERS, footprint.all_corners()):
            point = Point(corner.x, corner.y)
            distance = self.boundary.distance(point) if self.surface.covers(point) else -self.surface.distance(point)
            if not self.window.contains(point) or abs(distance) >= self.window.boundary.distance(point):
                raise ValueError('Local polygon window cannot establish exact clearance')
            distances[label] = float(distance)
        return distances


def road_context(map_api, states):
    return (get_route(map_api, extract_ego_center(states)),
            extract_corners_route(map_api, [state.car_footprint for state in states]))


def official_event_indices(map_api, states, metric, inside, timestamps):
    if not np.array_equal([state.time_us for state in states], timestamps) or len(inside) != len(states):
        raise ValueError('Official footprint times do not match simulation history')
    centers, corners = road_context(map_api, states)
    first_out, first_far = None, None
    for index, state in enumerate(states):
        outside, far = metric.compute_violation_for_iteration(map_api, state.car_footprint.all_corners(),
                                                              corners[index], centers[index], first_far is not None)
        if float(not outside) != inside[index]:
            raise ValueError(f'Archived corner flag disagrees with official reconstruction at frame {index}')
        if outside and first_out is None:
            first_out = index
        if far and first_far is None:
            first_far = index
    return first_out, first_far, centers, corners


def corner_flags(map_api, metric, state, center_objects, corner_objects):
    outside, over = [], []
    for name, point, objects in zip(CORNERS, state.car_footprint.all_corners(), corner_objects):
        if metric.not_in_drivable_area_with_route_object(point, objects, map_api):
            outside.append(name)
            if metric.is_corner_far_from_drivable_area(map_api, center_objects, point):
                over.append(name)
    return dict(outside=outside, over_tolerance=over)


def tracking_error(actual, plan):
    dx, dy = actual.center.x - plan.center.x, actual.center.y - plan.center.y
    heading = plan.center.heading
    yaw = actual.center.heading - heading
    return dict(along_m=dx * math.cos(heading) + dy * math.sin(heading),
                left_m=-dx * math.sin(heading) + dy * math.cos(heading),
                yaw_deg=math.degrees(math.atan2(math.sin(yaw), math.cos(yaw))))


def margin_split(surface, actual, planned, corner, actual_m, planned_m):
    """Split signed margin loss symmetrically between translation and yaw, not as causal effects."""
    moved = surface.clearances(actual, heading=planned.center.heading)[corner]
    turned = surface.clearances(planned, heading=actual.center.heading)[corner]
    center_loss = .5 * ((planned_m - moved) + (turned - actual_m))
    heading_loss = .5 * ((planned_m - turned) + (moved - actual_m))
    return dict(corner=corner, actual_center_plan_heading_m=moved, plan_center_actual_heading_m=turned,
                loss_m=planned_m - actual_m, center_loss_m=center_loss, heading_loss_m=heading_loss)


def planned_flags(map_api, metric, trajectory, state):
    poses = {sample.time_us: sample for sample in trajectory.get_sampled_trajectory()}
    poses[state.time_us] = state
    ordered = sorted(poses)
    centers, corners = road_context(map_api, [poses[stamp] for stamp in ordered])
    index = ordered.index(state.time_us)
    return corner_flags(map_api, metric, state, centers[index], corners[index])


def footprint_class(flags):
    if flags is None:
        return 'no_preceding_plan'
    if flags['over_tolerance']:
        return 'plan_over_tolerance'
    return 'plan_outside_within_tolerance' if flags['outside'] else 'plan_inside'


def audit_case(simulation, archived, threshold, *, idm_simulation, idm_archived):
    history = simulation.simulation_history
    samples, states, map_api = history.data, history.extract_ego_state, history.map_api
    stamps = [state.time_us for state in states]
    if not stamps or np.any(np.diff(stamps) <= 0):
        raise ValueError('Expected strictly increasing execution times')
    inside = archived.time_series_values
    metric = DrivableAreaComplianceStatistics('drivable_area_compliance', 'audit', None, threshold)
    first_out, first_far, centers, corners = official_event_indices(map_api, states, metric, inside,
                                                                   archived.time_series_timestamps)
    if first_far is None or first_out is None:
        raise ValueError('Could not reproduce an archived scenario failure')
    idm_history = idm_simulation.simulation_history
    idm_states = idm_history.extract_ego_state
    if (simulation.scenario.token != idm_simulation.scenario.token or idm_history.map_api.map_name != map_api.map_name
            or [state.time_us for state in idm_states] != stamps):
        raise ValueError('Comparator scenario, world map or clock differs from HAE-Sync')
    _, idm_breach, idm_centers, idm_corners = official_event_indices(map_api, idm_states, metric,
                idm_archived.time_series_values, idm_archived.time_series_timestamps)
    if idm_breach is not None:
        raise ValueError('IDM unexpectedly breaches the official tolerance')
    surface = RoadSurface(map_api, [*states, *idm_states])
    by_time = {stamp: index for index, stamp in enumerate(stamps)}
    trace = {round(row['t'] * 1e6) + stamps[0]: row for row in simulation.planner.stats['trace']}
    if len(trace) != simulation.planner.stats['cycles'] or not trace.keys() <= by_time.keys():
        raise ValueError('Replanning trace is missing or not aligned with the controller clock')

    def event(index):
        state = states[index]
        actual = corner_flags(map_api, metric, state, centers[index], corners[index])
        actual['clearance_m'] = surface.clearances(state)
        idm = corner_flags(map_api, metric, idm_states[index], idm_centers[index], idm_corners[index])
        idm['clearance_m'] = surface.clearances(idm_states[index])
        forecasts = {}
        for key, min_lead in [('applied', 0), ('lead_0.5s', 500_000), ('lead_1s', 1_000_000)]:
            match = prior_plan(samples, index, min_lead)
            if match is None:
                forecasts[key] = None
                continue
            callback, trajectory, forecast = match
            issued = trajectory.start_time.time_us
            info = trace[issued]
            flags = planned_flags(map_api, metric, trajectory, forecast)
            forecasts[key] = dict(callback_frame=callback, issue_frame=by_time[issued],
                                  lead_s=(state.time_us - issued) * 1e-6,
                                  inside_at_issue=bool(inside[by_time[issued]]), status=info['status'],
                                  level=info['level'], stitched=info['stitched'], **flags,
                                  clearance_m=surface.clearances(forecast), tracking=tracking_error(state, forecast))
            if key == 'applied':
                worst = min(actual['over_tolerance'] or actual['outside'], key=actual['clearance_m'].get)
                forecasts[key]['margin_split'] = margin_split(surface, state, forecast, worst,
                                  actual['clearance_m'][worst], forecasts[key]['clearance_m'][worst])
                issue_index = by_time[issued]
                prior = prior_plan(samples, issue_index)
                forecasts[key]['tracking_at_issue'] = tracking_error(states[issue_index], prior[2]) if prior else None
        applied = forecasts['applied']
        if index and applied is None:
            raise ValueError('Preceding controller command has no pose at event time')
        return dict(frame=index, time_us=state.time_us, time_s=(state.time_us - stamps[0]) * 1e-6, actual=actual,
                idm_at_same_time=idm, forecasts=forecasts, classification='initial' if index == 0 else footprint_class(applied))

    timeline = []
    for index, state in enumerate(states):
        if not any(0 <= stamps[event_index] - state.time_us <= 1_000_000 for event_index in (first_out, first_far)):
            continue
        match = prior_plan(samples, index)
        timeline.append(dict(frame=index, time_s=(state.time_us - stamps[0]) * 1e-6,
                             actual_clearance_m=surface.clearances(state),
                             plan_clearance_m=surface.clearances(match[2]) if match else None,
                             tracking=tracking_error(state, match[2]) if match else None))
    out_event = event(first_out)
    return dict(frames=len(states), map=map_api.map_name, replans=len(trace),
                stitched_replans=sum(bool(row['stitched']) for row in trace.values()), first_outside=out_event,
                first_breach=out_event if first_out == first_far else event(first_far), before_events=timeline)


def paired_cohort(exp, *, select_hae_only=True):
    frames, roots = {}, {}
    canonical = set(json.loads(Path(summarize.REFERENCE).read_text())['runs']['hae_planner/nr']['scenario_scores'])
    if len(canonical) != 435:
        raise ValueError('Expected canonical mini cohort of 435')
    for planner in ('hae', 'idm'):
        data, run = summarize.load(f'off_{planner}_planner_nr', exp=exp)
        if data is None:
            raise ValueError(f'Missing non-reactive {planner} run')
        frame = data[data.log_name.notna()].set_index('scenario').sort_index()
        if set(frame.index) != canonical or not frame.drivable_area_compliance.isin([0., 1.]).all():
            raise ValueError(f'{planner}: incorrect cohort or nonbinary road metric')
        roots[planner], frames[planner] = Path(run), frame
    hae, idm = frames['hae'], frames['idm']
    if not hae[['log_name', 'scenario_type']].equals(idm[['log_name', 'scenario_type']]):
        raise ValueError('Mismatched paired scenario metadata')
    hae_fail, idm_fail = hae.drivable_area_compliance.eq(0), idm.drivable_area_compliance.eq(0)
    counts = dict(scenarios=len(hae), logs=hae.log_name.nunique(), hae_only=int((hae_fail & ~idm_fail).sum()),
                  idm_only=int((idm_fail & ~hae_fail).sum()), both=int((hae_fail & idm_fail).sum()),
                  neither=int((~hae_fail & ~idm_fail).sum()))
    labelled = hae.assign(idm_compliant=~idm_fail)
    return roots, labelled[hae_fail & ~idm_fail] if select_hae_only else labelled, counts


def read_history(run, token, meta, expected_name):
    files = list(run.glob(f'simulation_log/*/{meta.scenario_type}/{meta.log_name}/{token}/{token}.msgpack.xz'))
    if len(files) != 1:
        raise ValueError(f'{token}: missing or duplicate history in {run}')
    simulation = SimulationLog.load_data(files[0])
    if (simulation.scenario.token != token or simulation.scenario.log_name != meta.log_name
            or simulation.planner.name() != expected_name):
        raise ValueError(f'{token}: serialized planner or scenario mismatch')
    return simulation


def aggregate(cases):
    def counts(event):
        return dict(Counter(case[event]['classification'] for case in cases))

    forecasts = [case['first_breach']['forecasts'] for case in cases]
    applied = [row['applied'] for row in forecasts if row['applied'] is not None]
    within = [plan for plan in applied if not plan['over_tolerance']]
    geometry = {}
    if within:
        geometry = dict(n=len(within), median_center_loss_m=float(np.median([plan['margin_split']['center_loss_m'] for plan in within])),
                        median_heading_loss_m=float(np.median([plan['margin_split']['heading_loss_m'] for plan in within])),
                        heading_loss_larger=sum(plan['margin_split']['heading_loss_m'] > plan['margin_split']['center_loss_m'] for plan in within),
                        median_abs_yaw_error_deg=float(np.median([abs(plan['tracking']['yaw_deg']) for plan in within])))
    return dict(cases=len(cases), paired_frames_per_planner=sum(case['frames'] for case in cases),
                first_outside=counts('first_outside'), first_breach=counts('first_breach'),
                breach_longer_leads={lead: dict(Counter(footprint_class(row[lead]) for row in forecasts))
                                     for lead in ('lead_0.5s', 'lead_1s')},
                applied_plans=len(applied), already_outside_at_issue=sum(not row['inside_at_issue'] for row in applied),
                applied_stitched=sum(bool(row['stitched']) for row in applied),
                all_replans=sum(case['replans'] for case in cases), all_stitched_replans=sum(case['stitched_replans'] for case in cases),
                triggering_corners=dict(Counter(corner for case in cases for corner in case['first_breach']['actual']['over_tolerance'])),
                within_tolerance_margin_split=geometry,
                applied_levels=dict(Counter(str(row['level']) for row in applied)))


def markdown(report):
    stats, cohort = report['summary'], report['cohort']
    lines = ['# Official mini: road departures unique to HAE-Sync versus IDM (non-reactive)', '',
             f"Matched {cohort['scenarios']} scenarios across {cohort['logs']} logs. Failures: HAE-Sync only "
             f"{cohort['hae_only']}, IDM only {cohort['idm_only']}, both {cohort['both']}. "
             f"Audited {stats['cases']} selected scenarios; {stats['paired_frames_per_planner']} frames per planner.", '',
             f"Official tolerance: {report['tolerance_m']} m. The uncompensated first corner exit and the first "
             'penalized frame are different events. Clearances use the union of drivable, lane, and lane-connector '
             'polygons: positive inside, negative outside. Official tolerance decisions use the devkit metric, '
             'not a threshold on that signed distance. The displayed plan was sent before the '
             'event and is interpolated at the executed timestamp. An initial violation has no preceding command.', '',
             '| Token | Scenario | First exit / breach (s) | Actual corner | Actual / planned (m), same corner | Plan at breach |',
             '|---|---|---:|---|---:|---|']
    for case in report['cases']:
        event = case['first_breach']
        actual, applied = event['actual'], event['forecasts']['applied']
        worst = min(actual['over_tolerance'], key=actual['clearance_m'].get)
        planned = f"{applied['clearance_m'][worst]:+.3f}" if applied is not None else 'n/a'
        lines.append(f"| {case['token']} | {case['scenario_type']} | {case['first_outside']['time_s']:.2f} / "
                     f"{event['time_s']:.2f} | {worst} | {actual['clearance_m'][worst]:+.3f} / {planned} | "
                     f"{event['classification']} |")
    lines += ['', '## At the first event', '',
              '| Forecast evaluated at event time | Inside | Outside within tolerance | Over tolerance | Unavailable |',
              '|---|---:|---:|---:|---:|']
    for label, values in [('Applied, first unbuffered exit', stats['first_outside']),
                          ('Applied, first official breach', stats['first_breach']),
                          ('Issued at least 0.5 s before breach', stats['breach_longer_leads']['lead_0.5s']),
                          ('Issued at least 1 s before breach', stats['breach_longer_leads']['lead_1s'])]:
        lines.append(f"| {label} | {values.get('plan_inside', 0)} | {values.get('plan_outside_within_tolerance', 0)} | "
                     f"{values.get('plan_over_tolerance', 0)} | {values.get('no_preceding_plan', 0) + values.get('initial', 0)} |")
    lines += ['', '## Interpretation', '',
              f"At the first breach, {stats['already_outside_at_issue']}/{stats['applied_plans']} applied plans "
              'were issued when the tracked footprint was already outside. A plan can inherit tracking drift. '
              'Conversely an in-bounds plan need not have enough tracking margin.', '',
              f"Stitched commands at breach: {stats['applied_stitched']}/{stats['applied_plans']}; across all replans "
             f"in these selected HAE-Sync scenarios: {stats['all_stitched_replans']}/{stats['all_replans']}. "
              'This is not a test of turning stitching off.', '',
              'See `cases.json` for each corner at every available frame in the second before either event, '
              'earlier forecasts (at least 0.5 and 1 s lead), tracking errors, and the same-time IDM footprint. '
              'These selected historical failures diagnose discrepancies, not population prevalence or proof of cause.']
    geom = stats['within_tolerance_margin_split']
    if geom:
        lines += ['', f"For the {geom['n']} applied plans not already beyond tolerance, the same offending corner's "
                  f"median clearance loss assigned to translation / heading was {geom['median_center_loss_m']:.3f} / "
                  f"{geom['median_heading_loss_m']:.3f} m. The heading term was larger in {geom['heading_loss_larger']} "
                  'cases. Both orders of swapping planned/tracked center and heading are averaged; these are geometry '
                  'terms on the observed poses, not changes achievable by a controller.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-root', type=Path, required=True, help='Official experiment root containing exp/')
    parser.add_argument('--out', type=Path, required=True, help='New directory for cases.json and summary.md')
    parser.add_argument('--case', action='append', dest='tokens', help='Limit to these HAE-Sync-only case tokens')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output directory; existing results will not be overwritten')
    roots, selected, counts = paired_cohort(args.exp_root / 'exp')
    if args.tokens:
        if not set(args.tokens) <= set(selected.index) or len(set(args.tokens)) != len(args.tokens):
            parser.error('Case tokens must be distinct members of the HAE-Sync-only cohort')
        selected = selected.loc[sorted(args.tokens)]
    tolerance = configured_threshold(roots['hae'])
    if configured_threshold(roots['idm']) != tolerance:
        raise ValueError('Different official road tolerances')
    flags = {key: pd.read_parquet(run / 'metrics/corners_in_drivable_area.parquet').set_index('scenario_name',
                                    verify_integrity=True) for key, run in roots.items()}
    cases = []
    for token, meta in selected.iterrows():
        print(f'{len(cases) + 1}/{len(selected)} {token} {meta.scenario_type}', flush=True)
        result = audit_case(read_history(roots['hae'], token, meta, 'HAENuPlanPlanner[hae]'), flags['hae'].loc[token],
                            tolerance, idm_simulation=read_history(roots['idm'], token, meta, 'IDMPlanner'),
                            idm_archived=flags['idm'].loc[token])
        cases.append(dict(token=token, log=meta.log_name, scenario_type=meta.scenario_type, **result))
    report = dict(runs={key: str(run.resolve()) for key, run in roots.items()}, cohort=counts, tolerance_m=tolerance,
                  summary=aggregate(cases), cases=cases)
    payload = json.dumps(report, indent=1, allow_nan=False) + '\n'
    text = markdown(report)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'cases.json').write_text(payload)
    (args.out / 'summary.md').write_text(text)
    print(json.dumps(report['summary']), flush=True)
    print(f'Wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()