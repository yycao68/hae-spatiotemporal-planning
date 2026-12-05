"""Development-only replay of subsequent commands in the lane-change screen's flagged windows."""

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely
import yaml
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import DrivableAreaComplianceStatistics
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from nuplan_official import offset_shadow_screen as screen
from nuplan_official.footprint_trial_planner import MIN_CLEARANCE_M, MIN_GAIN_M, MIN_PROGRESS_RATIO, TURN_HORIZONS
from nuplan_official.front_corner_warning import AEBReleaseTracker, KinematicBicycleModel, MapTiles, controller_settings, forecasts_at_callback
from nuplan_official.proposal_study import MODES, read, require, save, source_digest
from nuplan_official.proposal_window import TrafficWindow, Window, evaluate_sweeps
from nuplan_official.release_replay import FIDELITY_TOL, action_table, state_difference
from nuplan_official.release_sweep_audit import AREA_RESOLUTION_M2, PROBE_SLOT, command_error, file_hash, path_intervals
from nuplan_official.road_departure_audit import configured_threshold, corner_flags, official_event_indices
from nuplan_official.static_bypass import swept_footprints


TARGET = 'a7be7b458d0e5976'
GRIDS = {'micrometre':1e-6,'millimetre':.001}


def clipped(states, end_us):
    require(len(states)>=2 and states[-2].time_us<end_us<=states[-1].time_us,'Missing or excessive window tail')
    if states[-1].time_us==end_us:
        return list(states)
    final=InterpolatedTrajectory(states[-2:]).get_state_at_time(TimePoint(int(end_us)))
    return [*states[:-1],final]


def held_prefixes(samples, end_us, tracker, model):
    """Use the recorded command stream up to each fresh issue, then hold just that command to the same endpoint."""
    times=[sample.ego_state.time_us for sample in samples]
    require(len(times)>=2 and times[-2]<end_us<=times[-1] and np.all(np.diff(times)>0),'Invalid replay window')
    fresh=[]; actual=[samples[0].ego_state]; errors={}
    for index,(sample,later) in enumerate(zip(samples,samples[1:])):
        now,next_time=sample.iteration,later.iteration
        require(now.time_point.time_us==times[index] and next_time.time_point.time_us==times[index+1] and next_time.index==now.index+1,
                'Nonconsecutive simulation clock')
        if sample.trajectory.start_time.time_us==times[index]:
            fresh.append(index)
        else:
            require(fresh and sample.trajectory.start_time==samples[fresh[-1]].trajectory.start_time,'Unmatched cached command')
            if sample.trajectory is not samples[fresh[-1]].trajectory:
                command_error(sample.trajectory,samples[fresh[-1]].trajectory)
        control=tracker.track_trajectory(now,next_time,actual[-1],sample.trajectory)
        actual.append(model.propagate_state(actual[-1],control,next_time.time_point-now.time_point))
        for key,value in state_difference(actual[-1],later.ego_state).items():
            errors[key]=max(errors.get(key,0.),value)
    require(max(errors.values())<=FIDELITY_TOL,'Original command stream did not reproduce measured states')
    require(fresh and fresh[0]==0,'Window did not start on an issued plan')
    paths=[]
    for issue in fresh:
        path=actual[:issue+1]; plan=samples[issue].trajectory
        require(plan.end_time.time_us>=end_us,'Issued command is too short to hold')
        for index in range(issue,len(samples)-1):
            now,next_time=samples[index].iteration,samples[index+1].iteration
            control=tracker.track_trajectory(now,next_time,path[-1],plan)
            path.append(model.propagate_state(path[-1],control,next_time.time_point-now.time_point))
        paths.append((issue,clipped(path,end_us)))
    observed=clipped([sample.ego_state for sample in samples],end_us)
    require(all(max(state_difference(left,right).values())<=FIDELITY_TOL for left,right in zip(paths[-1][1],observed)),
            'Final prefix differs from actual trajectory')
    return paths,observed,errors


def interval_union(intervals):
    merged=[]
    for start,stop in sorted(intervals):
        require(start<stop,'Empty or reversed interval')
        if merged and start<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],stop)
        else:
            merged.append([start,stop])
    return merged


def fixed_hulls(poses, length, width, margin):
    path=poses[:,:2]; yaw=np.unwrap(poses[:,2])
    forward=(length/2.+margin)*np.column_stack([np.cos(yaw),np.sin(yaw)])
    left=(width/2.+margin)*np.column_stack([-np.sin(yaw),np.cos(yaw)])
    corners=np.stack([path+forward+left,path+forward-left,path-forward-left,path-forward+left],axis=1)
    return shapely.convex_hull(shapely.multipoints(np.concatenate([corners[:-1],corners[1:]],axis=1)))


def map_context(tiles, key, cache):
    if key not in cache:
        bounds,surface=tiles.tile(key)
        cache[key]=SimpleNamespace(bounds=bounds,crop=shapely.box(*bounds),surface=surface,
                                   grids={name:shapely.set_precision(surface,grid) for name,grid in GRIDS.items()})
    return cache[key]


def road_trace(states, origin, context, *, common_margin=None):
    offsets=[int(state.time_us-origin) for state in states]; poses=np.asarray([list(state.center) for state in states])
    require(len(states)>=2 and offsets[0]==0 and np.all(np.diff(offsets)>0),'Invalid sweep timestamps')
    body=states[0].car_footprint; surface=context.surface
    native=swept_footprints(poses[:,:2],headings=poses[:,2],length=body.length,width=body.width)
    require(shapely.covers(context.crop,native).all(),'Window leaves common map crop')
    detail=path_intervals(states,offsets,surface,context.bounds,measure_clearance=True)
    margin=detail['total_padding_m']; fixed=fixed_hulls(poses,body.length,body.width,margin if common_margin is None else common_margin)
    require(shapely.covers(context.crop,fixed).all(),'Fixed-padding comparison leaves common map crop')
    def failed(hulls, area):
        return [offsets[index+1] for index in np.flatnonzero(~shapely.covers(area,hulls))]
    fixed_fail=failed(fixed,surface)
    if common_margin is None or common_margin==margin:
        require(fixed_fail==detail['guard_failure_ends_us'],'Fixed-margin control differs from the native guard')
    boxes=np.asarray([state.car_footprint.geometry for state in states]); physical=shapely.convex_hull(shapely.union(boxes[:-1],boxes[1:]))
    require(failed(physical,surface)==detail['physical_hull_failure_ends_us'],'Unpadded sweep does not match reference')
    grids={name:dict(padded=failed(shapely.set_precision(native,grid),context.grids[name]),
                     physical=failed(shapely.set_precision(physical,grid),context.grids[name])) for name,grid in GRIDS.items()}
    first=detail['first']; native_fail=detail['guard_failure_ends_us']; bare_fail=detail['physical_hull_failure_ends_us']
    def ranges(ends):
        times=set(ends)
        return [[before,after] for before,after in zip(offsets,offsets[1:]) if after in times]
    return dict(padded_ok=not native_fail,first=None if first is None else {key:first[key] for key in
                ('interval_us','cause','outside_padded_m2','outside_physical_hull_m2','outside_endpoint_areas_m2','crop_boundary_distance_m')},
                min_padded_clearance_m=None if native_fail else detail['padded_clearance']['min_m'],padding_m=margin,
                padded_intervals_us=ranges(native_fail),measurable_padded_ends_us=detail['positive_area_ends_us'],
                physical_intervals_us=ranges(bare_fail),measurable_physical_ends_us=detail['physical_positive_area_ends_us'],
                physical_endpoint_us=detail['physical_box_failure_us'],max_outside_padded_m2=max(detail['outside_padded_areas_m2'],default=0.),
                max_outside_physical_m2=max(detail['outside_physical_hull_areas_m2'],default=0.),fixed_margin_failed_ends_us=fixed_fail,grid_failures=grids)


def switches(rows, failed):
    flags=[bool(failed(row)) for row in rows]
    return dict(initial_failed=flags[0],flips_to_failure=[index for index in range(1,len(rows)) if flags[index] and not flags[index-1]],
                restorations=[index for index in range(1,len(rows)) if not flags[index] and flags[index-1]],final_failed=flags[-1])


def previous_horizon(interval, issue_us, previous_us):
    require(previous_us<issue_us,'Expected the immediately preceding issue')
    endpoint=previous_us+TURN_HORIZONS[-1]
    if interval is None:
        return dict(previous_end_us=endpoint,first_rejected_scenario_us=None,location='covered')
    left,right=(issue_us+value for value in interval)
    require(issue_us<=left<right<=issue_us+TURN_HORIZONS[-1],'Invalid fresh-horizon interval')
    location='within_previous_horizon' if right<=endpoint else 'added_tail' if left>=endpoint else 'straddles_previous_end'
    return dict(previous_end_us=endpoint,first_rejected_scenario_us=[left,right],location=location)


def at_issue(sample, plan, tracker, model, tiles, precision_cache, reference=None, nominal=None):
    ego=sample.ego_state; source=SimpleNamespace(iteration=sample.iteration,ego_state=ego,trajectory=plan)
    forecast=forecasts_at_callback(source,model,tracker=tracker,horizons=TURN_HORIZONS,fit_once=True)
    corners=np.array([[[tuple(point) for point in forecast[stamp][kind].car_footprint.all_corners()] for kind in ('plan','actuator')]
                      for stamp in TURN_HORIZONS])
    flat=corners.reshape(-1,2); key=tuple(np.floor((flat.min(axis=0)+flat.max(axis=0))/128.).astype(int))
    _,surface=tiles.tile(key); road=float(tiles.footprint_margins(key,corners).min()); end=forecast[TURN_HORIZONS[-1]]['actuator'].center
    advance=None
    if reference is not None:
        stations,_,_=reference.project(np.asarray([[ego.center.x,ego.center.y],[end.x,end.y]])); advance=float(stations[1]-stations[0])
    window=evaluate_sweeps(ego,forecast,surface,TrafficWindow(sample.observation.tracked_objects,TURN_HORIZONS),road,advance if advance is not None else 0.)
    geom=screen.forecast_padding((ego,forecast,key),tiles,precision_cache)
    require(window.map_ok==all(item['covered'] for item in geom.values()),'Forecast coverage disagrees with guard')
    for kind,geometry in geom.items():
        geometry['first_uncovered_interval_us']=None
        if not geometry['covered']:
            poses=np.array([list(ego.center),*(list(forecast[stamp][kind].center) for stamp in TURN_HORIZONS)])
            body=ego.car_footprint; hulls=swept_footprints(poses[:,:2],headings=poses[:,2],length=body.length,width=body.width)
            first=int(np.flatnonzero(~shapely.covers(surface,hulls))[0])
            geometry['first_uncovered_interval_us']=[[0,*TURN_HORIZONS][first],TURN_HORIZONS[first]]
    gates=None
    if nominal is not None and advance is not None:
        gates=dict(map=window.map_ok,corner=window.road>=MIN_CLEARANCE_M,traffic=window.traffic>0.,step=window.step_ok,
                   progress=window.progress>=MIN_PROGRESS_RATIO*max(0.,nominal.progress),gain=window.headroom>=nominal.headroom+MIN_GAIN_M)
        gates={name:bool(value) for name,value in gates.items()}
        require(all(gates.values())==bool(window.available(nominal,MIN_CLEARANCE_M,MIN_PROGRESS_RATIO) and gates['gain']),'Eligibility check mismatch')
    anchor=plan.get_state_at_time(ego.time_point); yaw=anchor.rear_axle.heading-ego.rear_axle.heading
    return dict(map_tile=[int(val) for val in key],map_ok=window.map_ok,corner_m=window.road,traffic_m=window.traffic,
                step_ok=bool(window.step_ok),advance_m=advance,geometry=geom,relative_gates=gates,
                reference_entry_error=dict(rear_position_m=anchor.rear_axle.distance_to(ego.rear_axle),
                                           heading_rad=float(abs(np.arctan2(np.sin(yaw),np.cos(yaw))))))


def action_record(scene, origin, decisions):
    actions=action_table(scene); traces={origin+round(row['t']*1e6):row for row in scene.planner.stats['trace']}
    result={}
    for stamp,action in actions.items():
        trace=traces[stamp]; decision=decisions.get(stamp-origin)
        entry=dict(kind=action['kind'],fraction=action['fraction'],offset_m=action['offset_m'],level=trace['level'],status=trace['status'],
                   brake=trace['brake_intent'],speed_mps=trace['v'],warning=decision is not None,outcome='no_recorded_trial_warning')
        if decision is not None:
            bank=decision['families']['release_guarded']; options=bank['attempts']
            entry.update(outcome='proposal_selected' if decision['selected'] else 'new_nominal_no_eligible_alternative',
                         selected=decision['selected'],recommended=bank['recommended'],nominal=decision['nominal'],attempts=options,
                         solved=sum(bool(option['solved']) for option in options),eligible=sum(bool(option.get('eligible')) for option in options),
                         map_pass=sum(bool(option.get('map_ok')) for option in options),traffic_pass=sum(option.get('traffic',0.)>0. for option in options),
                         step_pass=sum(bool(option.get('step_ok')) for option in options))
        result[stamp]=entry
    return result


def control_request(current, following, plan, tracker):
    control=tracker.track_trajectory(current.iteration,following.iteration,current.ego_state,plan)
    return dict(acceleration_mps2=float(control.rear_axle_acceleration_2d.x),steering_rate_radps=float(control.tire_steering_rate))


def verify_forecast(forecast, expected):
    require(forecast['map_ok']==expected['map_ok'] and forecast['step_ok']==expected['step_ok'],'Issued forecast flags disagree with archive')
    np.testing.assert_allclose([forecast['corner_m'],forecast['traffic_m'],forecast['advance_m']],
                               [expected['road'],expected['traffic'],expected['progress']],atol=1e-8,rtol=0.)


def forecast_pair(samples, index, previous, tracker, model, tiles, precision, reference, nominal, actions):
    now=samples[index]; later=samples[index+1]; before=samples[previous].trajectory; after=now.trajectory
    old=at_issue(now,before,tracker,model,tiles,precision,reference,nominal)
    new=at_issue(now,after,tracker,model,tiles,precision,reference,nominal)
    record=actions[now.ego_state.time_us]
    if record['warning']:
        expected=record['attempts'][record['recommended']] if record['selected'] else record['nominal']
        verify_forecast(new,expected)
    new_req=control_request(now,later,after,tracker); old_req=control_request(now,later,before,tracker)
    issued_us=now.ego_state.time_us-samples[0].ego_state.time_us; previous_us=samples[previous].ego_state.time_us-samples[0].ego_state.time_us
    horizon={kind:previous_horizon(path['first_uncovered_interval_us'],issued_us,previous_us) for kind,path in old['geometry'].items()}
    return dict(issued_elapsed_us=issued_us,previous_elapsed_us=previous_us,predecessor_horizon_comparison=horizon,
                previous_action=actions[samples[previous].ego_state.time_us],new_action=record,
                previous_from_same_state=old,new_from_same_state=new,previous_request=old_req,new_request=new_req,
                request_delta={key:new_req[key]-old_req[key] for key in new_req})


def official_events(scene, directory, token, metrics):
    corner_file=directory/'metrics/corners_in_drivable_area.parquet'; road_file=directory/'metrics/drivable_area_compliance.parquet'
    archived=pd.read_parquet(corner_file).set_index('scenario_name',verify_integrity=True).loc[token]
    scored=pd.read_parquet(road_file).set_index('scenario_name',verify_integrity=True).loc[token]
    require(archived.planner_name==scene.planner.name() and archived.log_name==scene.scenario.log_name,'Incorrect official corner series')
    require(scored.planner_name==archived.planner_name and scored.log_name==archived.log_name and
            scored.metric_score==scored.drivable_area_compliance_stat_value==metrics['road'],'Inconsistent official road score')
    states=scene.simulation_history.extract_ego_state; stamps=[state.time_us for state in states]; origin=stamps[0]
    tolerance=configured_threshold(directory); metric=DrivableAreaComplianceStatistics('drivable_area_compliance','audit',None,tolerance)
    outside,penalty,centers,corners=official_event_indices(scene.scenario.map_api,states,metric,archived.time_series_values,archived.time_series_timestamps)
    require(float(penalty is None)==metrics['road'],'Official tolerance crossing disagrees with case score')
    def event(index):
        if index is None: return None
        return dict(frame=index,elapsed_us=stamps[index]-origin,**corner_flags(scene.scenario.map_api,metric,states[index],centers[index],corners[index]))
    outside_us=[stamp-origin for stamp,flag in zip(stamps,archived.time_series_values) if flag==0]
    return dict(tolerance_m=tolerance,first_outside=event(outside),first_penalty=event(penalty),outside_sample_us=outside_us,metrics=metrics,
                corner_metric_sha256=file_hash(corner_file),road_metric_sha256=file_hash(road_file))


def trace_window(samples, clocks, elapsed, registered, tracker, model, tiles, contexts, precision, references, decisions, actions, switch_records):
    origin=int(clocks[0]); start=origin+elapsed; finish=start+TURN_HORIZONS[-1]; begin,end=map(int,np.searchsorted(clocks,[start,finish]))
    require(end<len(samples) and clocks[begin]==start,'Incomplete registered issue window')
    segment=samples[begin:end+1]; sample=segment[0]; action=actions[start]
    require(action['kind']=='proposal' and (action['fraction'],action['offset_m'])==PROBE_SLOT and registered['choice']=='retained_changed'
            and registered['comparison']['original_realized_2s']['padded']['covered'] is False,'Wrong registered starting command')
    predicted=at_issue(sample,sample.trajectory,tracker,model,tiles,precision,references[elapsed],Window(**decisions[elapsed]['nominal']))
    verify_forecast(predicted,action['attempts'][action['recommended']]); require(predicted['map_ok'],'Initial command was not covered')
    for kind,geometry in predicted['geometry'].items():
        previous=registered['comparison']['original']['geometry'][kind]
        require(geometry['covered'] and geometry['grids']==previous['grids'] and geometry['interval_us']==previous['interval_us'],'Initial forecast differs from screen')
        np.testing.assert_allclose(geometry['min_mm'],previous['min_mm'],atol=1e-6,rtol=0.)
    context=map_context(tiles,tuple(predicted['map_tile']),contexts)
    paths,measured,errors=held_prefixes(segment,finish,tracker,model)
    held=road_trace(paths[0][1],start,context); common_margin=held['padding_m']
    actual=road_trace(measured,start,context,common_margin=common_margin)
    recorded=registered['comparison']['original_realized_2s']['padded']
    require(not actual['padded_ok'] and recorded['crop_resolved'] and all(recorded['grids'][grid]==(not check['padded'])
            for grid,check in actual['grid_failures'].items()),'Measured outcome differs from original screen')
    rows=[]
    for num,(local,states) in enumerate(paths):
        issue=int(clocks[begin+local])-origin; choice=actions[origin+issue]
        sweep=held if num==0 else road_trace(states,start,context,common_margin=common_margin)
        rows.append(dict(issue_elapsed_us=issue,frame=segment[local].iteration.index,lead_from_window_us=issue-elapsed,
                         action={key:choice[key] for key in ('kind','fraction','offset_m','level','status','brake','warning')},sweep=sweep))
    require(rows[-1]['sweep']==actual,'Final held prefix did not reproduce measured road geometry')
    first_end=actual['first']['interval_us'][1]
    tests={'native':lambda row:not row['sweep']['padded_ok'],
           'fixed_padding':lambda row:bool(row['sweep']['fixed_margin_failed_ends_us']),
           'positive_area':lambda row:bool(row['sweep']['measurable_padded_ends_us']),
           'physical_area':lambda row:bool(row['sweep']['measurable_physical_ends_us']),
           'at_measured_first_interval':lambda row:any(stop==first_end for _,stop in row['sweep']['padded_intervals_us'])}
    for grid in GRIDS:
        tests[grid]=lambda row,grid=grid:bool(row['sweep']['grid_failures'][grid]['padded'])
    transitions={}
    for name,predicate in tests.items():
        change=switches(rows,predicate)
        transitions[name]={key:([rows[item]['issue_elapsed_us'] for item in value] if isinstance(value,list) else value) for key,value in change.items()}
    first_flip=transitions['native']['flips_to_failure']; first_flip=first_flip[0] if first_flip else None
    for num in range(1,len(paths)):
        local,states=paths[num]; previous,preceding_states=paths[num-1]; issue=rows[num]['issue_elapsed_us']
        if issue not in transitions['native']['flips_to_failure'] and issue not in transitions['native']['restorations']: continue
        require(all(max(state_difference(left,right).values())<=FIDELITY_TOL for left,right in
                    zip(preceding_states[:local+1],states[:local+1])),'Changed controller state before the replan')
        if str(issue) not in switch_records:
            nominal=Window(**decisions[issue]['nominal']) if issue in decisions else None
            switch_records[str(issue)]=forecast_pair(samples,begin+local,begin+previous,tracker,model,tiles,precision,
                                                      references.get(issue),nominal,actions)
    differences=[state_difference(before,after) for before,after in zip(paths[0][1],measured)]
    def divergence(keys):
        return next((state.time_us-start for state,diff in zip(measured,differences) if max(diff[key] for key in keys)>FIDELITY_TOL),None)
    return dict(issue_elapsed_us=elapsed,end_elapsed_us=finish-origin,initial_native_forecast=predicted,
                actual_clock_held=held,measured=actual,first_measured_failure_scenario_us=[elapsed+value for value in actual['first']['interval_us']],
                common_padding_m=common_margin,original_transitions=len(measured)-1,stream_max_error=errors,
                first_later_replan_us=rows[1]['issue_elapsed_us'] if len(rows)>1 else None,first_loss_replan_us=first_flip,
                first_state_departure_from_initial_hold_us=divergence(differences[0].keys()),
                first_pose_departure_from_initial_hold_us=divergence(('position_m','heading_rad')),
                transitions=transitions,prefixes=rows)


def summarize(windows, official):
    def absolute_intervals(window, kind):
        measured=window['measured']; start=window['issue_elapsed_us']
        if kind=='padded': ranges=measured['padded_intervals_us']
        else:
            ends=set(measured['measurable_physical_ends_us'])
            ranges=[pair for pair in measured['physical_intervals_us'] if pair[1] in ends]
        return [(start+left,start+right) for left,right in ranges]
    groups=[]
    for left,right in interval_union((row['issue_elapsed_us'],row['end_elapsed_us']) for row in windows):
        members=[row for row in windows if left<=row['issue_elapsed_us'] and row['end_elapsed_us']<=right]
        first_loss=Counter(row['first_loss_replan_us'] for row in members)
        observed=Counter(tuple(row['first_measured_failure_scenario_us']) for row in members)
        groups.append(dict(issue_window_envelope_us=[left,right],windows=len(members),starts_us=[row['issue_elapsed_us'] for row in members],
                           first_losses=[dict(issue_us=issue,windows=count) for issue,count in first_loss.items()],
                           first_measured_intervals=[dict(interval_us=list(pair),windows=count) for pair,count in observed.items()],
                           measured_padded_union_us=interval_union(pair for row in members for pair in absolute_intervals(row,'padded')),
                           measured_physical_area_union_us=interval_union(pair for row in members for pair in absolute_intervals(row,'physical')),
                           windows_with_actual_physical_area=sum(bool(row['measured']['measurable_physical_ends_us']) for row in members),
                           official_outside_sample_us=[stamp for stamp in official['outside_sample_us'] if left<=stamp<=right],
                           official_first_penalty_in_group=official['first_penalty'] is not None and left<=official['first_penalty']['elapsed_us']<=right))
    agreement={name:sum(row['transitions'][name]==row['transitions']['native'] for row in windows)
               for name in ('fixed_padding','positive_area','micrometre','millimetre','at_measured_first_interval')}
    return dict(windows=len(windows),groups=groups,initial_held_covered_actual_clock=sum(row['actual_clock_held']['padded_ok'] for row in windows),
                first_later_replan_is_first_loss=sum(row['first_later_replan_us']==row['first_loss_replan_us'] for row in windows),
                first_measured_causes=dict(Counter(row['measured']['first']['cause'] for row in windows)),
                native_restoration_count=sum(len(row['transitions']['native']['restorations']) for row in windows),
                identical_transition_patterns=agreement,verified_transitions_with_overlap=sum(row['original_transitions'] for row in windows),
                unique_verified_transitions=len({(row['prefixes'][0]['frame']+index) for row in windows for index in range(row['original_transitions'])}),
                max_replay_error=max(max(row['stream_max_error'].values()) for row in windows))


def analyze(root, source):
    root=root.resolve(); manifest,manifest_hash=screen.verify_root(root); report=read(source); parent=Path(manifest['parent'])
    require(screen.study.SIM==root/'source/sim','Run the diagnostic script with the frozen screen source first on PYTHONPATH')
    require(report['archive']==root.name and report['manifest_sha256']==manifest_hash and report['source_sha256']==manifest['source_sha256']
            and report['base_sha256']==manifest['base_sha256']==source_digest(parent/'source/sim') and report['cohort_sha256']==manifest['cohort_sha256']
            and report['alternative_commands_issued']==report['new_scored_simulations']==0,'Wrong input shadow screen')
    meta=manifest['cases'][TARGET]
    require(meta['split']=='development' and meta['type']=='changing_lane' and meta['drive']!=manifest['excluded_parent'],'Not the target lane-change development drive')
    output=dict(archive=root.name,parent=parent.name,token=TARGET,drive=meta['drive'],log=meta['log'],screen_sha256=file_hash(source),
                screen_manifest_sha256=manifest_hash,screen_source_sha256=manifest['source_sha256'],base_sha256=manifest['base_sha256'],
                cohort_sha256=manifest['cohort_sha256'],analysis_sha256=file_hash(Path(__file__)),new_scored_simulations=0,
                alternative_commands_issued=0,unique_drives=1,scope='Retrospective attribution on the one development lane-change drive with the most previously flagged windows. Stored original commands only, no policy or agent simulation change.',
                definitions=dict(clocks='Scenario-elapsed microseconds for replans and official events. Sweep intervals inside each window are relative to that window start. Original irregular controller ticks; interpolate only the last pose to the exact 2 s endpoint.',
                    prefixes='For each fresh command, replay the archive up to issue, then hold that command to the original endpoint. Adjacent prefixes share the incoming state. A flip identifies a command-stream effect at that endpoint, not a population effect or proof that keeping a stale plan is safe.',
                    geometry='Native guard uses a padded endpoint hull and a window-wide rotation allowance. Physical hull omits padding. Repeat the test using initial actual-clock held padding for all prefixes and native, 1 micrometre, and 1 mm overlays. Nonzero outside area above the diagnostic resolution is reported separately from strict covers.',
                    full_horizon='At coverage switches, evaluate the preceding and the issued trajectories from the same measured state and current observation over a fresh two seconds. Relative gates use the contemporaneous nominal window when recorded. These preview checks do not re-solve a corridor or certify braking, stitching or future traffic.',
                    groups='Unions of flagged time intervals are shown per traffic mode. Overlapping forecast windows and the two traffic modes are not independent drives.'),
                overlay_grids_m=GRIDS,area_resolution_m2=AREA_RESOLUTION_M2,modes={})
    for mode in MODES:
        group=report['modes'][mode]; previous=group['cases'][TARGET]; ticket=manifest['tickets'][mode][TARGET]
        receipt=root/mode/(TARGET+'.json'); history_file=parent/ticket['path']
        require(file_hash(receipt)==previous['receipt_sha256'] and file_hash(history_file)==previous['history_sha256']==ticket['sha256'] and
                history_file.resolve().is_relative_to(parent/'exp'/f'development_{mode}_release_guarded'),'Unmatched history or receipt')
        raw=screen.load_case(root,mode,TARGET,manifest,manifest_hash)
        def flagged(rows):
            return {row['elapsed_us']:row for row in rows if 'comparison' in row and row['comparison']['original_realized_2s'] is not None
                    and row['comparison']['original_realized_2s']['padded']['crop_resolved'] and not row['comparison']['original_realized_2s']['padded']['covered']}
        windows=flagged(previous['choice_changes']); recorded=flagged(raw['warnings']); reference=group['diagnostics']['observed_original_uncovered_by_drive'][TARGET]
        require(set(windows)==set(recorded)==set(reference['issue_times_us']) and len(windows)==8 and
                reference['drive']==meta['drive'] and all(row['comparison']==recorded[stamp]['comparison'] for stamp,row in windows.items()),
                'Missing or extra registered windows')
        scene=SimulationLog.load_data(history_file); scenario=scene.scenario
        require(scenario.scenario_name==TARGET and scenario.log_name==meta['log'] and scenario.scenario_type==meta['type'] and
                scene.planner.name()=='FootprintTrialPlanner[release_guarded]' and len(scene.simulation_history.data)==ticket['frames'],'Unexpected archived scenario or planner')
        casebook=read(parent/f'development_{mode}_release_guarded.json'); directory=(parent/casebook['report']).resolve().parent
        cfg=yaml.safe_load((directory/'code/hydra/config.yaml').read_text()); setup=controller_settings(cfg['ego_controller'])
        require(casebook['source_sha256']==manifest['base_sha256'] and directory.parent==parent/'exp'/f'development_{mode}_release_guarded'/MODES[mode]
                and cfg['job_name']==MODES[mode] and setup.get('brake_intent_interlock') and cfg['planner']['footprint_trial_planner']['mode']=='release_guarded',
                'Wrong simulator or controller configuration')
        planner,decisions,neutral=screen.replay_baseline(scene,ticket); ref={round(call.time*1e6):call.frame[0] for call in planner.probe_calls}
        samples=scene.simulation_history.data; clocks=np.asarray([sample.ego_state.time_us for sample in samples],dtype=np.int64)
        vehicle=samples[0].ego_state.car_footprint.vehicle_parameters
        tracker=AEBReleaseTracker(vehicle=vehicle,**setup['tracker']); model=KinematicBicycleModel(vehicle,**setup['motion_model'])
        actions=action_record(scene,int(clocks[0]),decisions); tiles=MapTiles(scenario.map_api); contexts={}; precision={}; changed={}
        rows=[trace_window(samples,clocks,stamp,windows[stamp],tracker,model,tiles,contexts,precision,ref,decisions,actions,changed) for stamp in sorted(windows)]
        official=official_events(scene,directory,TARGET,casebook['cases'][TARGET]); summary=summarize(rows,official)
        output['modes'][mode]=dict(history_sha256=ticket['sha256'],receipt_sha256=previous['receipt_sha256'],controller=setup,command_parity=neutral,
                                  official=official,summary=summary,coverage_switches=changed,windows=rows)
        print(mode,len(rows),'windows; first-loss issue times:',[row['first_loss_replan_us'] for row in rows],
              'official first penalty:',official['first_penalty'],flush=True)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--screen',required=True,type=Path); parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(); root=args.root.resolve(); parent=Path(read(root/'manifest.json')['parent']).resolve()
    require(not args.out.exists() and not any(args.out.resolve().is_relative_to(folder) for folder in (root,parent)),
            'Publish a new report outside both archives')
    save(args.out,analyze(root,args.screen))


if __name__=='__main__':
    main()