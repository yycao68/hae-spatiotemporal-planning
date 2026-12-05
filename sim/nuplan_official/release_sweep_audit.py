"""Localize swept-road refusals without changing the guarded planner or its proposals."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely
import yaml
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_log import SimulationLog

from nuplan_official import proposal_study as study
from nuplan_official.footprint_trial_planner import FootprintTrialPlanner, MIN_CLEARANCE_M, MIN_GAIN_M, MIN_PROGRESS_RATIO, TURN_HORIZONS
from nuplan_official.proposal_window import TrafficWindow, Window, evaluate_sweeps
from nuplan_official.static_bypass import BODY_MARGIN, swept_footprints


AREA_RESOLUTION_M2 = 1e-8
OVERLAY_GRID_M = 1e-6
OFFSET_WEIGHTS = {'control':4.,'earlier':8.}
PROBE_SLOT = (1.,-.35)


def offset_response(seconds, lateral_m, target_m):
    times = np.asarray(seconds,dtype=float)
    positions = np.asarray(lateral_m,dtype=float)
    if (times.ndim!=1 or len(times)<2 or positions.shape!=times.shape or times[0]!=0. or times[-1]<1.
            or not np.isfinite(times).all() or not np.isfinite(positions).all() or not np.isfinite(target_m)
            or np.any(np.diff(times)<=0.)):
        raise ValueError('Invalid lateral approach samples')
    error = positions-target_m
    def first_band(radius):
        if abs(error[0])<=radius:
            return 0.
        for index,(before,after) in enumerate(zip(error[:-1],error[1:])):
            if before*after<0. or abs(after)<=radius:
                fraction = (before-math.copysign(radius,before))/(before-after)
                return float(times[index]+fraction*(times[index+1]-times[index]))
        return None
    early = np.r_[times[times<1.],1.]
    absolute = np.abs(np.interp(early,times,error))
    return dict(initial_lateral_m=float(positions[0]),target_m=float(target_m),
                half_error_s=first_band(.5*abs(error[0])),within_5cm_s=first_band(.05),
                first_second_mean_abs_error_m=float(np.sum(.5*(absolute[1:]+absolute[:-1])*np.diff(early))))


def path_intervals(states, clocks, surface, bounds, *, measure_clearance=False):
    poses = np.asarray([list(state.center) for state in states])
    body = states[0].car_footprint
    padded = swept_footprints(poses[:,:2], headings=poses[:,2], length=body.length, width=body.width)
    boxes = np.asarray([state.car_footprint.geometry for state in states], dtype=object)
    bare = shapely.convex_hull(shapely.union(boxes[:-1], boxes[1:]))
    covered = shapely.covers(surface, padded)
    bare_ok = shapely.covers(surface, bare)
    box_ok = shapely.covers(surface, boxes)
    if not shapely.is_valid(surface) or surface.is_empty or not np.isfinite(poses).all():
        raise ValueError('Invalid map or forecast geometry')
    if np.any(covered & ~bare_ok) or np.any(bare_ok & ~(box_ok[:-1] & box_ok[1:])):
        raise ValueError('Padded hull, physical hull and boxes disagree on containment')
    failed = np.flatnonzero(~covered)
    raw_failed = np.flatnonzero(~bare_ok)
    outside = shapely.difference(padded[failed],surface)
    areas = shapely.area(outside)
    raw_areas = shapely.area(shapely.difference(bare[raw_failed],surface))
    snapped = shapely.difference(padded[failed],surface,grid_size=OVERLAY_GRID_M)
    snapped_areas = shapely.area(snapped)
    def positive_ends(indices, values):
        return [clocks[index+1] for index,area in zip(indices,values) if area>AREA_RESOLUTION_M2]
    rotation_margin = math.hypot(body.length,body.width)*float(np.max(np.diff(np.unwrap(poses[:,2]))**2))/16.
    record = dict(guard_failure_ends_us=[clocks[index+1] for index in failed],
                  outside_padded_areas_m2=areas.tolist(),positive_area_ends_us=positive_ends(failed,areas),
                  snapped_outside_areas_m2=snapped_areas.tolist(),snapped_positive_area_ends_us=positive_ends(failed,snapped_areas),
                  physical_hull_failure_ends_us=[clocks[index+1] for index in raw_failed],
                  outside_physical_hull_areas_m2=raw_areas.tolist(),physical_positive_area_ends_us=positive_ends(raw_failed,raw_areas),
                  physical_box_failure_us=[clocks[index] for index in np.flatnonzero(~box_ok)],
                  total_padding_m=BODY_MARGIN+rotation_margin,first=None)
    if measure_clearance:
        record['padded_clearance'] = None
        if not len(failed):
            distances = shapely.distance(padded,surface.boundary)
            study.require(np.isfinite(distances).all(),'Invalid padded boundary clearance')
            index = int(np.argmin(distances))
            if bounds is not None:
                crop = shapely.box(*bounds)
                study.require(shapely.covers(crop,padded).all() and shapely.distance(padded,crop.boundary).min()>distances[index],
                              'Map crop cannot resolve minimum padded clearance')
            record['padded_clearance'] = dict(min_m=float(distances[index]),interval_us=[clocks[index],clocks[index+1]])
    if len(failed):
        index = int(failed[0]); hull = padded[index]
        point = None if outside[0].is_empty else outside[0].representative_point()
        bare_area = float(bare[index].difference(surface).area)
        endpoint_areas = shapely.area(shapely.difference(boxes[index:index+2],surface))
        cause = ('unresolved_overlay' if areas[0]<=AREA_RESOLUTION_M2 else 'physical_endpoint' if max(endpoint_areas)>AREA_RESOLUTION_M2 else
                 'between_endpoints' if bare_area>AREA_RESOLUTION_M2 else 'padding_only')
        independent_surface = shapely.from_wkb(surface.wkb)
        first = dict(interval_us=[clocks[index],clocks[index+1]],cause=cause,
                     outside_padded_m2=float(areas[0]),outside_physical_hull_m2=bare_area,outside_endpoint_areas_m2=endpoint_areas.tolist(),
                     outside_point_xy_m=[point.x,point.y] if point is not None and not surface.covers(point) else None,
                     unprepared_covers=bool(independent_surface.covers(hull)),hull_to_surface_relation=hull.relate(independent_surface),
                     start_box_covered=bool(box_ok[index]),end_box_covered=bool(box_ok[index+1]))
        if bounds is not None:
            crop = shapely.box(*bounds)
            if not crop.covers(hull):
                raise ValueError('First rejection intersects or extends beyond the audit crop')
            first['crop_boundary_distance_m'] = float(hull.distance(crop.boundary))
        record['first'] = first
    return record


def locate_sweeps(ego, forecast, horizons, surface, *, bounds=None, measure_clearance=False):
    clocks = [0,*(int(value) for value in horizons)]
    if len(clocks)<2 or np.any(np.diff(clocks)<=0) or set(clocks[1:])!=set(forecast):
        raise ValueError('Invalid sweep clock')
    paths = {}
    for kind in ('plan','actuator'):
        states = [ego,*(forecast[stamp][kind] for stamp in clocks[1:])]
        if any(state.time_us!=ego.time_us+offset for state,offset in zip(states,clocks)):
            raise ValueError('Forecast state does not match the issue clock')
        paths[kind] = path_intervals(states,clocks,surface,bounds,measure_clearance=measure_clearance)
    endings = {kind:row['first']['interval_us'][1] for kind,row in paths.items() if row['first']}
    first_end = min(endings.values(), default=None)
    return dict(map_ok=not endings,first_end_us=first_end,first_paths=[kind for kind,end in endings.items() if end==first_end],paths=paths)


class SweepObserver(FootprintTrialPlanner):
    def __init__(self, archived_planner, timestamps, *, probe=False):
        super().__init__('release_guarded',archived_planner._forecast_tracker,archived_planner._forecast_model)
        self.captures = {stamp:{} for stamp in timestamps}
        self.slot = None
        self.probe_calls = [] if probe else None

    def _candidates(self, view, X_lon, X_lat, t_now, homotopy, *, family=None, attempts=None, options=None):
        if self.probe_calls is not None:
            call = SimpleNamespace(view=view,lon=X_lon.copy(),lat=X_lat.copy(),time=t_now,homotopy=homotopy,
                                   family=family,options=tuple(options),current=self.probe_input,states={},
                                   frame=(self._ref,self._sgn,self._kappa))
            self.probe_calls.append(call)
        for fraction,offset,lon,lat in super()._candidates(view,X_lon,X_lat,t_now,homotopy,family=family,attempts=attempts,options=options):
            self.slot = (fraction,offset)
            if self.probe_calls is not None:
                call.states[self.slot] = np.column_stack((lon,lat))
            try:
                yield fraction,offset,lon,lat
            finally:
                self.slot = None

    def _preview(self, current, lon, lat, horizons, **kwargs):
        result = super()._preview(current,lon,lat,horizons,**kwargs)
        if self.probe_calls is not None and self.slot is None:
            self.probe_input = SimpleNamespace(iteration=current.iteration,history=SimpleNamespace(current_state=current.history.current_state))
        stamp = current.iteration.time_point.time_us
        if stamp in self.captures:
            margin,progress,forecast,key = result
            study.require(tuple(horizons)==TURN_HORIZONS and self.slot not in self.captures[stamp], 'Unexpected forecast or duplicate proposal')
            bounds,surface = self._tiles.tile(key)
            self.captures[stamp][self.slot] = (margin,progress,current.history.current_state[0],forecast,horizons,surface,bounds)
        return result


def command_error(actual, expected):
    pair = [plan.get_sampled_trajectory() for plan in (actual,expected)]
    study.require([state.time_us for state in pair[0]]==[state.time_us for state in pair[1]] and
                  getattr(actual,'brake_intent',None)==getattr(expected,'brake_intent',None),'Issued command clock or brake intent changed')
    values = np.asarray([[[*state.rear_axle,*state.dynamic_car_state.rear_axle_velocity_2d.array,
                           *state.dynamic_car_state.rear_axle_acceleration_2d.array,state.tire_steering_angle]
                          for state in states] for states in pair])
    error = float(np.max(np.abs(values[0]-values[1])))
    study.require(error<=1e-8,f'Regenerated issued command differs from archive: {error}')
    return error


def check_window(before, after):
    numeric = ('road','traffic','progress')
    flags = ('map_ok','step_ok','available','eligible')
    study.require(all(before.get(key)==after.get(key) for key in flags),'Window eligibility changed')
    error = max(abs(before[key]-after[key]) for key in numeric)
    study.require(error<=1e-8,'Regenerated window differs from archive')
    return float(error)


def assess_offset(shadow, call, lon, lat, qp, nominal):
    if hasattr(qp,'iq_l'):
        targets = qp.q[qp.iq_l]/(-2.*qp.w_l)
        speeds = qp.q[qp.iq_v]/(-2.*qp.w_v)
    else:
        targets,speeds = qp.l_tgt.value,qp.ref_v.value
    target = float(targets[0]); desired = float(call.view.desired_speed)
    np.testing.assert_allclose(targets,target,atol=1e-10,rtol=0.)
    np.testing.assert_allclose(speeds,desired,atol=1e-10,rtol=0.)
    ego,observation = call.current.history.current_state
    margin,progress,forecast,key = shadow._preview(call.current,lon,lat,TURN_HORIZONS,center_crop=True)
    bounds,surface = shadow._tiles.tile(key)
    traffic = TrafficWindow(observation.tracked_objects,TURN_HORIZONS)
    window = evaluate_sweeps(ego,forecast,surface,traffic,margin,progress)
    detail = locate_sweeps(ego,forecast,TURN_HORIZONS,surface,bounds=bounds,measure_clearance=True)
    study.require(detail['map_ok']==window.map_ok,'Map audit disagrees with guard')
    gates = dict(map=window.map_ok,corner=window.road>=MIN_CLEARANCE_M,traffic=window.traffic>0.,step=window.step_ok,
                 progress=window.progress>=MIN_PROGRESS_RATIO*max(0.,nominal.progress),clearance_gain=window.headroom>=nominal.headroom+MIN_GAIN_M)
    available = window.available(nominal,MIN_CLEARANCE_M,MIN_PROGRESS_RATIO)
    eligible = available and gates['clearance_gain']
    study.require(all(gates.values())==eligible,'Eligibility mismatch')
    seconds = np.r_[0.,TURN_HORIZONS]*1e-6
    response = {}
    for kind in ('plan','actuator'):
        states = [ego,*(forecast[stamp][kind] for stamp in TURN_HORIZONS)]
        points = np.array([(state.center.x,state.center.y) for state in states])
        _,lateral,_ = shadow._ref.project(points)
        response[kind] = offset_response(seconds,shadow._sgn*lateral,target)
    return dict(target_m=target,requested_speed_mps=desired,window=asdict(window),gates=gates,available=available,
                eligible=eligible,response=response,sweep=detail)


def replacement_winner(attempts, replacement):
    contenders = []
    for item in attempts:
        slot = (item['fraction'],item['offset'])
        if slot==PROBE_SLOT:
            if not replacement.get('eligible',False):
                continue
            data = replacement['window']
        else:
            if not item.get('eligible',False):
                continue
            data = item
        window = Window(**{key:data[key] for key in Window.__dataclass_fields__})
        contenders.append((slot,(window.progress,window.headroom)))
    return max(contenders,key=lambda item:item[1])[0] if contenders else None


def probe_offset(planner, targets, original):
    from coupled_planner import make_qp
    results = {stamp:{} for stamp in targets}; max_control_error = 0.; verified = 0
    for label,weight in OFFSET_WEIGHTS.items():
        shadow = FootprintTrialPlanner('release_guarded',planner._forecast_tracker,planner._forecast_model)
        shadow._model,shadow._tiles = planner._model,planner._tiles
        qp = make_qp(shadow._model,profiled_tracking=True,w_l=weight)
        shadow._family_planners = {'release_guarded':SimpleNamespace(m=shadow._model,qp=qp)}
        for call in planner.probe_calls:
            elapsed = round(call.time*1e6); row = original[elapsed]; bank = row['families']['release_guarded']
            study.require(call.family=='release_guarded','Wrong private bank')
            shadow._ref,shadow._sgn,shadow._kappa = call.frame
            attempts = []; assessed = None
            for fraction,offset,lon,lat in shadow._candidates(call.view,call.lon,call.lat,call.time,call.homotopy,
                                                             family=call.family,attempts=attempts,options=call.options):
                slot = (fraction,offset)
                if label=='control':
                    error = float(np.max(np.abs(np.column_stack((lon,lat))-call.states[slot])))
                    study.require(error<=1e-8,f'Private weight-4 control changed an original proposal: {error}')
                    max_control_error = max(max_control_error,error); verified += 1
                if elapsed in targets and slot==PROBE_SLOT:
                    assessed = assess_offset(shadow,call,lon,lat,qp,Window(**row['nominal']))
            if label=='control':
                keys = ('fraction','offset','solved','status')
                study.require([[item[key] for key in keys] for item in attempts]==[[item[key] for key in keys] for item in bank['attempts']],
                              'Private control changed proposal order or solver status')
            if elapsed not in targets:
                continue
            focal, = [item for item in attempts if (item['fraction'],item['offset'])==PROBE_SLOT]
            study.require((assessed is not None)==focal['solved'],'Missing focal candidate evaluation')
            result = dict(status=focal['status'],solved=focal['solved'],**(assessed or {}))
            winner = replacement_winner(bank['attempts'],result)
            result['selected_in_original_bank'] = winner==PROBE_SLOT
            result['winning_slot'] = list(winner) if winner else None
            if label=='control':
                scored, = [item for item in bank['attempts'] if (item['fraction'],item['offset'])==PROBE_SLOT]
                study.require(result['solved'] and not result['eligible'],'Lost negative control')
                check_window(scored,dict(**result['window'],available=result['available'],eligible=result['eligible']))
                incumbent = bank['attempts'][bank['recommended']]
                study.require(winner==(incumbent['fraction'],incumbent['offset']),'Control ranking changed')
                stamp = call.current.iteration.time_point.time_us
                _,_,ego,forecast,horizons,surface,bounds = planner.captures[stamp][winner]
                checked = locate_sweeps(ego,forecast,horizons,surface,bounds=bounds,measure_clearance=True)
                study.require(checked['map_ok'] and incumbent['eligible'],'Lost accepted control')
                results[elapsed].update(elapsed_us=elapsed,nominal=row['nominal'],incumbent=incumbent,
                                        incumbent_padded_clearance={key:path['padded_clearance'] for key,path in checked['paths'].items()})
            elif result['solved']:
                control = results[elapsed]['control']
                study.require(result['target_m']==control['target_m'] and result['requested_speed_mps']==control['requested_speed_mps'],
                              'Changed lateral or speed target')
            results[elapsed][label] = result
    study.require(all('control' in row and 'earlier' in row for row in results.values()),'Incomplete paired probe')
    return dict(private_control_solutions_verified=verified,private_control_max_state_error=max_control_error,issues=list(results.values()))


def audit_scene(scene, targets, history_duration, *, probe=False):
    samples = scene.simulation_history.data; scenario = scene.scenario
    origin = samples[0].ego_state.time_us
    planner = SweepObserver(scene.planner,[origin+elapsed for elapsed in targets],probe=probe)
    step = scenario.database_interval
    buffer_size = int((history_duration+step)/step)+1
    history = SimulationHistoryBuffer.initialize_from_scenario(buffer_size,scenario,planner.observation_type())
    planner.initialize(PlannerInitialization(route_roadblock_ids=scenario.get_route_roadblock_ids(),
                                            mission_goal=scenario.get_mission_goal(),map_api=scenario.map_api))
    callbacks = 0; max_command_error = 0.
    for sample in samples:
        elapsed = sample.ego_state.time_us-origin
        if elapsed>max(targets):
            break
        history.append(sample.ego_state,sample.observation)
        current = PlannerInput(iteration=sample.iteration,history=history,traffic_light_data=sample.traffic_light_status)
        issued = planner.compute_planner_trajectory(current)
        max_command_error = max(max_command_error,command_error(issued,sample.trajectory))
        callbacks += 1
    study.require(planner.stats['footprint_trial']['errors']==0 and not planner.stats.get('failures',0),
                  f"Replay planner failed: {planner.stats['footprint_trial'].get('first_error')}")
    def decisions(owner):
        return {round(row['t']*1e6):row for row in owner.stats['footprint_trial']['decisions'] if round(row['t']*1e6)<=max(targets)}
    original,replayed = decisions(scene.planner),decisions(planner)
    study.require(original.keys()==replayed.keys() and targets.keys()<=original.keys(),'Warning clocks changed')
    issues = []; max_forecast_error = 0.
    for elapsed,old in original.items():
        new = replayed[elapsed]
        bank = old['families']['release_guarded']; rerun = new['families']['release_guarded']
        study.require(old['selected']==new['selected'] and bank['recommended']==rerun['recommended'] and
                      len(bank['attempts'])==len(rerun['attempts']),'Selection changed')
        max_forecast_error = max(max_forecast_error,check_window(old['nominal'],new['nominal']))
        for before,after in zip(bank['attempts'],rerun['attempts']):
            study.require(all(before[key]==after[key] for key in ('fraction','offset','solved','status')),'Proposal identity or solve changed')
            if before['solved']:
                max_forecast_error = max(max_forecast_error,check_window(before,after))
        if elapsed not in targets:
            continue
        capture = planner.captures[origin+elapsed]
        solved = {(item['fraction'],item['offset']):item for item in bank['attempts'] if item['solved']}
        study.require(set(capture)=={None,*solved},'Missing or extra captured forecasts')
        def verify(slot, archived):
            margin,progress,ego,forecast,horizons,surface,bounds = capture[slot]
            detail = dict(corner_margin_m=margin,progress_m=progress,**locate_sweeps(ego,forecast,horizons,surface,bounds=bounds))
            study.require(detail['map_ok']==archived['map_ok'] and abs(margin-archived['road'])<=1e-8 and
                          abs(progress-archived['progress'])<=1e-8, 'Independent sweep differs from the scored guard')
            return detail if slot is None else dict(fraction=slot[0],offset_m=slot[1],**detail)
        nominal = verify(None,old['nominal'])
        available = {slot:verify(slot,item) for slot,item in solved.items()}
        winner = bank['attempts'][bank['recommended']]; selected = (winner['fraction'],winner['offset'])
        full = [available[slot] for slot in solved if slot[0]==1.]
        study.require(not nominal['map_ok'] and old['selected'] and winner['eligible'] and selected[0]<1. and available[selected]['map_ok']
                      and selected==(targets[elapsed]['fraction'],targets[elapsed]['offset_m']),'Wrong road refusal or accepted control')
        study.require(len(full)==2 and all(not row['map_ok'] for row in full) and
                      {row['offset_m'] for row in full}=={item['offset'] for item in targets[elapsed]['full_speed']},'Wrong full-speed bank')
        issues.append(dict(elapsed_us=elapsed,issue_time_us=origin+elapsed,nominal=nominal,full_speed=full,accepted=available[selected]))
    study.require(len(issues)==len(targets),'Incomplete target replay')
    record = dict(callbacks_verified=callbacks,warnings_verified=len(original),max_command_error=max_command_error,
                  max_forecast_metric_error=max_forecast_error,issues=issues)
    if probe:
        record['approach'] = probe_offset(planner,targets,original)
    return record


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(cases):
    issues = [issue for scene in cases.values() for issue in scene['issues']]
    full = [row for issue in issues for row in issue['full_speed']]
    first,ever,geometry = Counter(),Counter(),Counter()
    unresolved_peaks,leads,crop_distances = [],[],[]
    for row in full:
        paths = row['paths']; bad = [name for name,path in paths.items() if path['first']]
        first['+'.join(row['first_paths'])] += 1
        ever['+'.join(bad)] += 1
        raw = any(path['physical_positive_area_ends_us'] for path in paths.values())
        padded = any(path['positive_area_ends_us'] for path in paths.values())
        geometry['physical_hull' if raw else 'padding_only' if padded else 'unresolved_overlay'] += 1
        if not padded:
            unresolved_peaks.append(max(area for path in paths.values() for area in path['outside_padded_areas_m2']))
        leads.append(row['first_end_us'])
        crop_distances.extend(paths[name]['first']['crop_boundary_distance_m'] for name in bad)
    study.require(full and all(issue['accepted']['map_ok'] for issue in issues),'Missing full-speed rejections or invalid controls')
    return dict(decisions=len(issues),full_speed=len(full),accepted_controls=len(issues),first_path=dict(first),ever_failed=dict(ever),
                horizon_geometry=dict(geometry),first_end_range_us=[min(leads),max(leads)],min_crop_boundary_distance_m=min(crop_distances),
                max_unresolved_overlay_m2=max(unresolved_peaks,default=None),
                reported_intervals_changed_by_grid=sum(len(set(path['positive_area_ends_us'])^set(path['snapped_positive_area_ends_us']))
                                                      for row in full for path in row['paths'].values()),
                verified_callbacks=sum(scene['callbacks_verified'] for scene in cases.values()),
                verified_warnings=sum(scene['warnings_verified'] for scene in cases.values()),
                max_command_error=max(scene['max_command_error'] for scene in cases.values()),
                max_forecast_metric_error=max(scene['max_forecast_metric_error'] for scene in cases.values()))


def analyze(root, source_report, *, early_offset=None):
    root = root.resolve(); snapshot = root/'source/sim'
    study.require(study.SIM==snapshot,'Put the original study source/sim first on PYTHONPATH and execute the audit script by path')
    cohort,manifest,evidence = (study.read(path) for path in (root/'cohort.json',root/'manifest.json',source_report))
    study.require(manifest['phase']=='release' and manifest['source_sha256']==evidence['source_sha256']==study.source_digest(snapshot)
                  and manifest['cohort_sha256']==evidence['cohort_sha256']==file_hash(root/'cohort.json') and
                  evidence['development_comparison_sha256']==file_hash(root/'development_comparison.json'),'Frozen input mismatch')
    development = {token for token,case in cohort['cases'].items() if case['split']=='development'}
    report = dict(archive=root.name,source_sha256=manifest['source_sha256'],cohort_sha256=manifest['cohort_sha256'],
                  replay_report_sha256=file_hash(source_report),scope='Post-hoc rejected proposals on development histories; not an official road metric, new score or validation set.',
                  definition='First uncovered consecutive-pose hull, from issue in microseconds. The guard adds its body and rotation margins. Physical hull omits both. An unresolved overlay means that a false covers predicate has no outside area above the diagnostic resolution; it is not counted as a pass. The grid check repeats only the area calculation. Outside points are witnesses, not penetration depths.',
                  body_margin_m=BODY_MARGIN,area_resolution_m2=AREA_RESOLUTION_M2,sensitivity_grid_m=OVERLAY_GRID_M,
                  modes={},summaries={})
    prior = None if early_offset is None else study.read(early_offset)
    if prior is not None:
        study.require(prior['source_sha256']==report['source_sha256'] and prior['cohort_sha256']==report['cohort_sha256'] and
                      prior['replay_report_sha256']==report['replay_report_sha256'],'Wrong sweep interval evidence')
        report.update(scope='Exploratory non-actuating same-state lateral response test. No closed-loop scores or reserve outcomes.',
                      interval_report_sha256=file_hash(early_offset),audit_script_sha256=file_hash(Path(__file__)),
                      contrast=dict(lateral_weights=OFFSET_WEIGHTS,slot=list(PROBE_SLOT),
                                    selection='All previous negative-offset full-speed proposals whose planned padded sweep and unpadded tracked hull passed but tracked padding measurably crossed.',
                                    design='Private QPs replay the same original candidate inputs in order. Change only the lateral tracking weight from 4 to 8. Evaluate just the full-speed -0.35 m slot as a non-actuating replacement; all competitors and original checks stay fixed.',
                                    response='Project planned and tracked centers onto the same signed reference. Times to halve the initial absolute error and enter a 5 cm target band use linear interpolation of 100 ms samples over 2 s. Mean absolute error uses the first second.'))
    for mode in study.MODES:
        rows = evidence['modes'][mode]['cases']; name = f'development_{mode}_release_guarded'
        raw = study.read(root/(name+'.json')); directory = (root/raw['report']).resolve().parent
        study.require(set(rows)==set(raw['cases'])==development and raw['source_sha256']==manifest['source_sha256'] and
                      directory.parent==root/'exp'/name/study.MODES[mode],'Wrong source histories')
        config = yaml.safe_load((directory/'code/hydra/config.yaml').read_text())
        study.require(config['planner']['footprint_trial_planner']['mode']=='release_guarded' and config['job_name']==study.MODES[mode]
                      and set(config['scenario_filter']['scenario_tokens'])==development,'Wrong development planner configuration')
        cases = {}
        for token,row in rows.items():
            event = row['release']
            if not event:
                continue
            targets = {event['elapsed_us']+issue['elapsed_from_window_us']:issue['action'] for issue in event['stream']['scheduled_only_yields']
                       if not issue['action']['map_ok'] and issue['action']['full_speed']}
            if prior is not None:
                old = prior['modes'][mode].get(token)
                if old is None:
                    continue
                selected = {issue['elapsed_us']:issue for issue in old['issues'] for candidate in issue['full_speed']
                            if (candidate['fraction'],candidate['offset_m'])==PROBE_SLOT and not candidate['paths']['plan']['first'] and
                            not candidate['paths']['actuator']['physical_hull_failure_ends_us'] and candidate['paths']['actuator']['positive_area_ends_us']}
                study.require(selected.keys()<=targets.keys() and old['history_sha256']==row['sha256']['release_guarded'],'Inconsistent probe population')
                targets = {stamp:targets[stamp] for stamp in selected}
            if not targets:
                continue
            path, = (directory/'simulation_log').glob(f'*/*/*/{token}/*.msgpack.xz')
            study.require(file_hash(path)==row['sha256']['release_guarded'],'Simulation history digest differs')
            scene = SimulationLog.load_data(path); meta = cohort['cases'][token]
            study.require(scene.scenario.scenario_name==token and scene.scenario.log_name==meta['log'] and scene.scenario.scenario_type==meta['type']
                          and scene.planner.name()=='FootprintTrialPlanner[release_guarded]','Mismatched scenario identity')
            audited = audit_scene(scene,targets,config['simulation_history_buffer_duration'],probe=prior is not None)
            if prior is not None:
                study.require(all(issue==selected[issue['elapsed_us']] for issue in audited.pop('issues')),'Baseline differs from prior sweep audit')
            cases[token] = dict(drive=meta['drive'],type=meta['type'],history_sha256=row['sha256']['release_guarded'],**audited)
            print('Verified',mode,token,len(targets),'road decisions',flush=True)
        report['modes'][mode] = cases
        if prior is None:
            report['summaries'][mode] = summarize(cases)
        else:
            paired = [issue for scene in cases.values() for issue in scene['approach']['issues']]
            study.require(paired,'No timing probe states')
            report['summaries'][mode] = dict(drives=len(cases),issue_states=len(paired),control_eligible=sum(issue['control']['eligible'] for issue in paired),
                solved=sum(issue['earlier']['solved'] for issue in paired),
                eligible=sum(issue['earlier'].get('eligible',False) for issue in paired),would_select=sum(issue['earlier']['selected_in_original_bank'] for issue in paired))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--replay',required=True,type=Path)
    parser.add_argument('--early-offset',type=Path,metavar='INTERVAL_REPORT',help='test one earlier lateral approach on prior tracked-padding refusals only')
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    study.require(not args.out.exists() and not args.out.resolve().is_relative_to(args.root.resolve()),'Use a new report outside the archive')
    study.save(args.out,analyze(args.root,args.replay,early_offset=args.early_offset))


if __name__=='__main__':
    main()