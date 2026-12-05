"""Offline command swaps on paired development histories; no planner is run or modified."""

import argparse
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.simulation_log import SimulationLog

from .front_corner_warning import AEBReleaseTracker, KinematicBicycleModel, TICK_US, controller_settings, forecasts_at_callback
from .proposal_study import MODES, read, release_motion, require, save, source_digest


ARMS = ('return_guarded','release_guarded')
FIDELITY_TOL = 1e-6
POSE_TOL = 1e-8
WINDOW_US = 2_000_000


def state_difference(left, right):
    if left.time_us != right.time_us or left.car_footprint.vehicle_parameters != right.car_footprint.vehicle_parameters:
        raise ValueError('Different state clocks or vehicles')
    yaw = right.rear_axle.heading - left.rear_axle.heading
    old, new = left.dynamic_car_state, right.dynamic_car_state
    errors = dict(position_m=math.hypot(right.rear_axle.x-left.rear_axle.x,right.rear_axle.y-left.rear_axle.y),
                  heading_rad=abs(math.atan2(math.sin(yaw),math.cos(yaw))),
                  velocity_mps=float(np.linalg.norm(new.rear_axle_velocity_2d.array-old.rear_axle_velocity_2d.array)),
                  acceleration_mps2=float(np.linalg.norm(new.rear_axle_acceleration_2d.array-old.rear_axle_acceleration_2d.array)),
                  steering_rad=abs(right.tire_steering_angle-left.tire_steering_angle),
                  steering_rate_radps=abs(new.tire_steering_rate-old.tire_steering_rate),
                  yaw_rate_radps=abs(new.angular_velocity-old.angular_velocity),
                  yaw_accel_radps2=abs(new.angular_acceleration-old.angular_acceleration))
    if not all(map(math.isfinite,errors.values())):
        raise ValueError('Nonfinite replay state')
    return errors


def split_effect(cells):
    old_old,old_new = cells[0]
    new_old,new_new = cells[1]
    command = .5*((old_new-old_old)+(new_new-new_old))
    state = .5*((new_old-old_old)+(new_new-old_new))
    if not math.isclose(new_new-old_old,command+state,abs_tol=1e-10,rel_tol=1e-10):
        raise ValueError('Unbalanced crossed replay')
    return dict(own_delta=new_new-old_old,command=command,state=state)


def crossed_tick(current, following, tracker, model):
    """Rows are measured states; columns are world-frame issued commands, prior then scheduled release."""
    if len(current)!=2 or len(following)!=2:
        raise ValueError('Expected paired histories')
    start, stop = current[0].iteration, following[0].iteration
    for pair,clock in ((current,start),(following,stop)):
        if any(sample.iteration.index!=clock.index or sample.iteration.time_point!=clock.time_point
               or sample.ego_state.time_us!=clock.time_point.time_us for sample in pair):
            raise ValueError('Mismatched simulation clock')
    tick = stop.time_point - start.time_point
    if tick.time_us<=0 or stop.index!=start.index+1:
        raise ValueError('Nonconsecutive simulation ticks')
    entry = state_difference(current[0].ego_state,current[1].ego_state)
    matrix, fidelity = [], []
    for row,sample in enumerate(current):
        cells = []
        for column,issued in enumerate(current):
            command = tracker.track_trajectory(start,stop,sample.ego_state,issued.trajectory)
            predicted = model.propagate_state(sample.ego_state,command,tick)
            cell = dict(request_mps2=float(command.rear_axle_acceleration_2d.x),
                        steering_request_radps=float(command.tire_steering_rate),
                        delivered_mps2=float(predicted.dynamic_car_state.rear_axle_acceleration_2d.x),
                        next_speed_mps=float(predicted.dynamic_car_state.rear_axle_velocity_2d.x))
            if not all(map(math.isfinite,cell.values())):
                raise ValueError('Nonfinite replay response')
            if row==column:
                errors = state_difference(predicted,following[row].ego_state)
                if max(errors.values())>FIDELITY_TOL:
                    raise ValueError(f'Own command did not reproduce archived next state: {errors}')
                fidelity.append(errors)
            cells.append(cell)
        matrix.append(cells)
    effects = {key:split_effect([[cell[key] for cell in row] for row in matrix]) for key in matrix[0][0]}
    return dict(tick_us=tick.time_us,entry_difference=entry,own_errors=fidelity,cells=matrix,effects=effects)


def first_command(histories):
    clocks = [[(sample.iteration.index,sample.iteration.time_point.time_us,sample.ego_state.time_us) for sample in history]
              for history in histories]
    if len(clocks)!=2 or clocks[0]!=clocks[1] or len(clocks[0])<2 or any(sim!=ego for _,sim,ego in clocks[0]):
        raise ValueError('Histories do not share the same simulation clocks')
    if np.any(np.diff([when for _,when,_ in clocks[0]])<=0) or not np.all(np.diff([index for index,_,_ in clocks[0]])==1):
        raise ValueError('Nonconsecutive archive')
    first, sensitivity, prefix_max = None, None, 0.
    previous = None
    for index,pair in enumerate(zip(*histories)):
        if first is None:
            prefix_max = max(prefix_max,max(state_difference(pair[0].ego_state,pair[1].ego_state).values()))
        plans = tuple(sample.trajectory for sample in pair)
        if previous is not None and all(plan is prior for plan,prior in zip(plans,previous)):
            continue
        previous = plans
        knots = [plan.get_sampled_trajectory() for plan in plans]
        if [state.time_us for state in knots[0]] != [state.time_us for state in knots[1]]:
            raise ValueError('Issued trajectories have different knot clocks')
        pose = np.asarray([[list(state.rear_axle) for state in states] for states in knots])
        if not np.isfinite(pose).all():
            raise ValueError('Nonfinite issued pose')
        delta = pose[1]-pose[0]
        position = float(np.linalg.norm(delta[:,:2],axis=1).max())
        yaw = float(np.abs(np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))).max())
        intent = getattr(plans[0],'brake_intent',None)!=getattr(plans[1],'brake_intent',None)
        if first is None and (intent or max(position,yaw)>POSE_TOL):
            first = index
        if intent or max(position,yaw)>1e-5:
            sensitivity = index
            break
    if prefix_max>FIDELITY_TOL:
        raise ValueError(f'No common state up to first differing command: {prefix_max}')
    return first,sensitivity,prefix_max


def held_command(sample, plan, tracker, model):
    steps = tuple(range(TICK_US,WINDOW_US+1,TICK_US))
    common = SimpleNamespace(ego_state=sample.ego_state,iteration=sample.iteration,trajectory=plan)
    forecast = forecasts_at_callback(common,model,tracker=tracker,horizons=steps,fit_once=True)
    lookahead_us = round(tracker._tracking_horizon*tracker._discretization_time*1e6)
    when = sample.ego_state.time_us+lookahead_us
    near,at,far = plan.get_state_at_times([TimePoint(when+offset) for offset in (-TICK_US,0,TICK_US)])
    fitted,_ = tracker._compute_reference_velocity_and_curvature_profile(sample.iteration,plan)
    result = dict(stored_speed_mps=float(at.dynamic_car_state.center_velocity_2d.x),
                  chord_speed_mps=near.rear_axle.distance_to(far.rear_axle)/(2*TICK_US*1e-6),fitted_speed_mps=float(fitted))
    for key in ('plan','actuator'):
        initial = plan.get_state_at_time(sample.ego_state.time_point) if key=='plan' else sample.ego_state
        points = np.array([(state.center.x,state.center.y) for state in [initial,*(forecast[step][key] for step in steps)]])
        result[key+'_travel_m'] = float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
    if not all(map(math.isfinite,result.values())):
        raise ValueError('Nonfinite held command')
    return result


def action_table(scene):
    stats = scene.planner.stats
    origin = scene.simulation_history.data[0].ego_state.time_us
    actions = {}
    for step in stats['trace']:
        stamp = origin+round(step['t']*1e6)
        require(stamp not in actions,'Duplicate replanning time')
        actions[stamp] = dict(kind='unchanged' if step['level']==0 and step['status']=='optimal' and not step['brake_intent']
                              else 'other_base',fraction=None,offset_m=None,brake=step['brake_intent'])
    for decision in stats['footprint_trial']['decisions']:
        if decision['selected']:
            stamp = origin+round(decision['t']*1e6)
            entry, = decision['families'].values()
            item = entry['attempts'][entry['recommended']]
            require(actions[stamp]['kind']=='unchanged' and item['eligible'],'Invalid archived adoption')
            nominal = decision['nominal']
            road = bool(nominal['road']<.30 or not nominal['map_ok'])
            traffic = bool(nominal['traffic']<=0. or not nominal['step_ok'])
            require(road or traffic,'Unidentified guarded proposal trigger')
            actions[stamp] = dict(kind='proposal',fraction=item['fraction'],offset_m=item['offset'],brake=None,
                                  road_trigger=road,traffic_or_step_trigger=traffic,map_ok=bool(nominal['map_ok']),
                                  step_ok=bool(nominal['step_ok']),road_m=float(nominal['road']),traffic_m=float(nominal['traffic']),
                                  full_speed=[{key:attempt[key] for key in ('offset','solved','status','available','eligible','road',
                                              'traffic','step_ok','map_ok','progress') if key in attempt}
                                              for attempt in entry['attempts'] if attempt['fraction']==1.])
    return actions


def crossed_window(histories, start, tracker, model, measured, actions):
    clocks = np.array([sample.ego_state.time_us for sample in histories[0]],dtype=np.int64)
    finish = clocks[start]+WINDOW_US
    stop = int(np.searchsorted(clocks,finish))
    if stop>=len(clocks):
        raise ValueError('Incomplete release window')
    states = [[history[start].ego_state]*2 for history in histories]
    travel = np.zeros((2,2)); max_error = {}; verified = 0
    hybrids = [histories[0][start].ego_state]*2
    mixed_travel = np.zeros(2); extra_issues = {}; extra_ticks = 0
    for index in range(start,stop):
        now,next_time = histories[0][index].iteration,histories[0][index+1].iteration
        tick = next_time.time_point-now.time_point
        fraction = min(1.,(finish-clocks[index])/tick.time_us)
        if not 0.<fraction<=1.:
            raise ValueError('Invalid partial final tick')
        for row in range(2):
            for column,history in enumerate(histories):
                state = states[row][column]
                cmd = tracker.track_trajectory(now,next_time,state,history[index].trajectory)
                following = model.propagate_state(state,cmd,tick)
                travel[row,column] += fraction*following.center.distance_to(state.center)
                states[row][column] = following
                if row==column:
                    errors = state_difference(following,history[index+1].ego_state)
                    if max(errors.values())>FIDELITY_TOL:
                        raise ValueError(f'Command stream did not reproduce archive: {errors}')
                    for key,value in errors.items():
                        max_error[key] = max(max_error.get(key,0.),value)
                    verified += 1
        plans = [history[index].trajectory for history in histories]
        selections = [table[plan.start_time.time_us] for table,plan in zip(actions,plans)]
        slow = [choice['fraction'] is not None and choice['fraction']<1. for choice in selections]
        extra = slow[1] and not slow[0]
        if extra:
            issued_us = int(plans[1].start_time.time_us)
            extra_issues[issued_us] = dict(elapsed_from_window_us=issued_us-int(clocks[start]),action=selections[1])
            extra_ticks += 1
        for variant,column in enumerate((int(extra),int(not extra))):
            state = hybrids[variant]
            cmd = tracker.track_trajectory(now,next_time,state,plans[column])
            following = model.propagate_state(state,cmd,tick)
            mixed_travel[variant] += fraction*following.center.distance_to(state.center)
            hybrids[variant] = following
    np.testing.assert_allclose(travel.diagonal(),[measured['return_m'],measured['release_m']],atol=1e-7,rtol=0.)
    local = split_effect([[travel[0,0],mixed_travel[0]],[mixed_travel[1],travel[0,1]]])
    return dict(verified_transitions=verified,max_error=max_error,travel_m=travel.tolist(),effect_m=split_effect(travel.tolist()),
                scheduled_only_yield_issues=len(extra_issues),scheduled_only_yield_ticks=extra_ticks,
                scheduled_only_yields=list(extra_issues.values()),
                prior_state_stream_delta_m=local['own_delta'],scheduled_only_yield_effect_m=local['command'],
                remaining_commands_effect_m=local['state'])


def replay_mode(root, mode, comparison, manifest, cohort):
    ids = {token for token,entry in cohort['cases'].items() if entry['split']=='development'}
    results = comparison['outcomes'][mode]; windows = results['release_vs_return']['windows']
    require(len(ids)==comparison['n'] and ids==set(results['cases']) and set(windows)<=ids,'Wrong development set')
    paths,configs = [],[]
    for arm in ARMS:
        name = f'development_{mode}_{arm}'
        raw = read(root/(name+'.json')); directory = (root/raw['report']).resolve().parent
        require(directory.parent==root/'exp'/name/MODES[mode] and raw['source_sha256']==manifest['source_sha256']
                and raw['totals']==results['arms'][arm] and set(raw['cases'])==ids,'Unmatched archived arm')
        cfg = yaml.safe_load((directory/'code/hydra/config.yaml').read_text())
        require(cfg['job_name']==MODES[mode] and cfg['planner']['footprint_trial_planner']['mode']==arm and
                set(cfg['scenario_filter']['scenario_tokens'])==ids,'Unexpected executed configuration')
        configs.append(controller_settings(cfg['ego_controller']))
        files = list((directory/'simulation_log').glob('*/*/*/*/*.msgpack.xz'))
        by_token = {path.parent.name:path for path in files}
        require(len(files)==len(ids) and set(by_token)==ids,'Missing or duplicate paired history')
        paths.append(by_token)
    require(configs[0]==configs[1] and configs[0].get('brake_intent_interlock'),'Controllers differ between arms')
    cases = {}
    for token in sorted(ids):
        files = [group[token] for group in paths]
        scenes = [SimulationLog.load_data(path) for path in files]
        metadata = cohort['cases'][token]
        require(all(scene.scenario.scenario_name==token and scene.scenario.log_name==metadata['log'] and
                    scene.scenario.scenario_type==metadata['type'] and scene.planner.name()==f'FootprintTrialPlanner[{arm}]'
                    and scene.planner.stats['footprint_trial']['errors']==0 for arm,scene in zip(ARMS,scenes)),'Wrong paired history')
        histories = [scene.simulation_history.data for scene in scenes]
        first,coarser,prefix_max = first_command(histories)
        vehicle = histories[0][0].ego_state.car_footprint.vehicle_parameters
        tracker = AEBReleaseTracker(vehicle=vehicle,**configs[0]['tracker']); model = KinematicBicycleModel(vehicle,**configs[0]['motion_model'])
        tables = [action_table(scene) for scene in scenes]; origin = histories[0][0].ego_state.time_us
        def replay_at(index):
            current = [history[index] for history in histories]
            selected = [table[sample.trajectory.start_time.time_us] for table,sample in zip(tables,current)]
            result = dict(frame=index,elapsed_us=current[0].ego_state.time_us-origin,actions=selected,
                          matched_slot=all(selected[0][key]==selected[1][key] for key in ('kind','fraction','offset_m','brake')))
            if index+1<len(histories[0]):
                require(all(sample.trajectory.start_time.time_us==sample.ego_state.time_us for sample in current),'Expected a newly issued command')
                result['tick'] = crossed_tick(current,[history[index+1] for history in histories],tracker,model)
                held = [held_command(current[0],sample.trajectory,tracker,model) for sample in current]
                result['held'] = dict(prior=held[0],scheduled=held[1],delta={key:held[1][key]-value for key,value in held[0].items()})
            return result
        record = dict(type=metadata['type'],drive=metadata['drive'],sha256={arm:hashlib.sha256(path.read_bytes()).hexdigest()
                      for arm,path in zip(ARMS,files)},frames=len(histories[0]),prefix_max_error=prefix_max,first_coarser_frame=coarser,
                      first=None if first is None else replay_at(first),release=None)
        recorded = release_motion(scenes[0].planner.stats,scenes[0].simulation_history)['released_at']
        require((token in windows)==(recorded is not None),'Previously registered release window differs')
        if token in windows:
            window = windows[token]
            require(abs(recorded-window['t'])<1e-9,'Release timestamp differs')
            stamp = origin+round(window['t']*1e6)
            index, = [index for index,sample in enumerate(histories[0]) if sample.ego_state.time_us==stamp]
            record['release'] = replay_at(index)
            record['release']['stream'] = crossed_window(histories,index,tracker,model,window,tables)
        if first is None:
            scores = results['cases'][token]['scores_100']
            require(math.isclose(scores[ARMS[0]],scores[ARMS[1]],abs_tol=1e-8,rel_tol=0.),'Scored difference without a command difference')
            index = (len(histories[0])-2)//2
            negative = crossed_tick([history[index] for history in histories],[history[index+1] for history in histories],tracker,model)
            require(all(abs(value)<=FIDELITY_TOL for effect in negative['effects'].values() for value in effect.values()),
                    'Tracker response changed on a negative control')
            record['unchanged_control'] = dict(frame=index,own_errors=negative['own_errors'],effects=negative['effects'])
        cases[token] = record
    return dict(controller=configs[0],cases=cases,summary=summarize_mode(cases))


def summarize_mode(cases):
    def describe(values):
        return dict(n=len(values),mean=float(np.mean(values)) if values else None,median=float(np.median(values)) if values else None,
                    lower=int(np.count_nonzero(np.asarray(values)<-1e-8)),higher=int(np.count_nonzero(np.asarray(values)>1e-8)))
    rows = list(cases.values()); changes = [row['first'] for row in rows if row['first'] and 'tick' in row['first']]
    windows = [row for row in rows if row['release']]; streams = [row['release']['stream'] for row in windows]
    first_held = [row['first']['held']['delta']['actuator_travel_m'] for row in windows if row['first'] and 'held' in row['first']]
    triggers = [issue['action'] for stream in streams for issue in stream['scheduled_only_yields']]
    return dict(pairs=len(rows),first_changed=sum(row['first'] is not None for row in rows),first_replayed=len(changes),
                identical=sum(row['first'] is None for row in rows),same_slot=sum(event['matched_slot'] for event in changes),
                sensitivity_disagreements=sum(row['first_coarser_frame']!=(row['first']['frame'] if row['first'] else None) for row in rows),
                max_prefix_error=max(row['prefix_max_error'] for row in rows),
                first_lookahead={key:describe([event['held']['delta'][key] for event in changes])
                                 for key in ('stored_speed_mps','chord_speed_mps','fitted_speed_mps')},
                first_request_mps2=describe([event['tick']['effects']['request_mps2']['command'] for event in changes]),
                first_held_travel_on_window_drives_m=describe(first_held),windows=len(windows),
                window_distance_m={key:describe([stream['effect_m'][key] for stream in streams]) for key in ('own_delta','command','state')},
                prior_state_distance_m={key:describe([stream[key] for stream in streams]) for key in
                                       ('prior_state_stream_delta_m','scheduled_only_yield_effect_m','remaining_commands_effect_m')},
                scheduled_only_yield_windows=sum(stream['scheduled_only_yield_ticks']>0 for stream in streams),
                scheduled_only_yield_issues=len(triggers),scheduled_only_road_trigger=sum(action['road_trigger'] for action in triggers),
                scheduled_only_traffic_or_step_trigger=sum(action['traffic_or_step_trigger'] for action in triggers),
                scheduled_only_map_failure=sum(not action['map_ok'] for action in triggers),
                scheduled_only_traffic_conflict=sum(action['traffic_m']<=0. for action in triggers),
                scheduled_only_with_full_speed_offer=sum(bool(action['full_speed']) for action in triggers),
                scheduled_only_with_full_speed_available=sum(any(item.get('available',False) for item in action['full_speed']) for action in triggers),
                scheduled_only_with_full_speed_eligible=sum(any(item.get('eligible',False) for item in action['full_speed']) for action in triggers),
                original_window_transitions=sum(stream['verified_transitions'] for stream in streams),
                max_original_window_error=max((max(stream['max_error'].values()) for stream in streams),default=None))


def analyze(root):
    root = root.resolve()
    manifest,cohort,comparison = (read(root/name) for name in ('manifest.json','cohort.json','development_comparison.json'))
    require(manifest.get('phase')=='release' and comparison['group']=='development' and
            comparison['source_sha256']==manifest['source_sha256']==source_digest(root/'source/sim') and
            comparison['cohort_sha256']==manifest['cohort_sha256']==hashlib.sha256((root/'cohort.json').read_bytes()).hexdigest(),
            'Frozen study identity mismatch')
    report = dict(archive=root.name,source_sha256=manifest['source_sha256'],cohort_sha256=manifest['cohort_sha256'],
                  development_comparison_sha256=hashlib.sha256((root/'development_comparison.json').read_bytes()).hexdigest(),
                  scope='Retrospective fixed-command development replay. No new closed-loop scores or reserve outcomes.',
                  arms=ARMS,pose_tolerance=POSE_TOL,coarser_tolerance=1e-5,own_state_tolerance=FIDELITY_TOL,
                  definitions=dict(first='First changed issued rear-axle pose knot (m or rad) or brake intent; actual state and clock verified through issue.',
                    held='Both newly issued plans on the prior measured state, held for 2 s at 100 ms ticks; speed comparison at native LQR lookahead. Chord speed is the central 200 ms rear-axle distance/time.',
                    stream='Rows: prior/scheduled entry state. Columns: prior/scheduled archived command stream. Full original ticks, fractional final chord, no replanning, agent response or state reset.',
                    effects='Scheduled minus prior. Average marginal change across both possible orders of substitution; these assignments are conditional on the recorded commands.',
                    hybrids='On the prior entry state, switch commands at ticks when only the scheduled arm issued a reduced-speed proposal, or at all remaining ticks. Split the fixed-state stream change symmetrically.'),
                  modes={})
    for mode in MODES:
        report['modes'][mode] = replay_mode(root,mode,comparison,manifest,cohort)
        print('Verified',mode,len(report['modes'][mode]['cases']),'paired development histories',flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    require(not args.out.exists() and not args.out.resolve().is_relative_to(args.root.resolve()),'Use a new report outside the frozen study')
    save(args.out,analyze(args.root))


if __name__=='__main__':
    main()