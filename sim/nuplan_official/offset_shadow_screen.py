"""Non-actuating screen of the fixed weight-8 full-speed slot on other development drives."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import shapely
import yaml
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from nuplan_official import proposal_study as study
from nuplan_official.footprint_trial_planner import FootprintTrialPlanner, MIN_CLEARANCE_M, MIN_GAIN_M, MIN_PROGRESS_RATIO, TURN_HORIZONS
from nuplan_official.one_command_fork import coverage_summary
from nuplan_official.proposal_window import TrafficWindow, Window, evaluate_sweeps
from nuplan_official.release_sweep_audit import OFFSET_WEIGHTS, PROBE_SLOT, SweepObserver, check_window, command_error, file_hash, replacement_winner
from nuplan_official.static_bypass import swept_footprints


CHOICES=('not_offered','neither','gained','lost','retained_same','retained_changed')
CHANGED=('gained','lost','retained_changed')
GRID_M={'micrometre':1e-6,'millimetre':.001}


def remaining_drives(cases, original_token):
    study.require(original_token in cases and cases[original_token]['split']=='development','Unknown development anchor')
    study.require(all(row['split'] in ('development','reserve') for row in cases.values()),'Unknown cohort split')
    original=cases[original_token]['drive']; reserve={row['drive'] for row in cases.values() if row['split']=='reserve'}
    development={token:row for token,row in cases.items() if row['split']=='development'}
    study.require(not reserve.intersection(row['drive'] for row in development.values()),'Reserve parent overlaps development')
    selected={token:row for token,row in sorted(development.items()) if row['drive']!=original}
    study.require(selected and len({row['drive'] for row in selected.values()})==len(selected),'Expected distinct remaining development drives')
    return selected


def worker_history_size(duration, step, process_pool):
    study.require(np.isfinite([duration,step]).all() and duration>=step>0.,'Invalid simulator history settings')
    local_duration=duration+step
    effective_duration=local_duration+step if process_pool else local_duration
    return int(effective_duration/step)+1


def choice_transition(bank, replacement, command_delta=None):
    attempts=bank['attempts']; recommended=bank['recommended']
    slots=[(item['fraction'],item['offset']) for item in attempts]
    study.require(len(set(slots))==len(slots) and (recommended is None or 0<=recommended<len(slots)),'Invalid original bank')
    original=slots[recommended] if recommended is not None else None
    index=slots.index(PROBE_SLOT) if PROBE_SLOT in slots else None
    if index is None:
        study.require(replacement is None,'Cannot introduce an unoffered slot')
        return 'not_offered',original,original
    study.require(replacement is not None,'Missing replacement outcome')
    focal=attempts[index]
    control=dict(eligible=focal.get('eligible',False),window=focal)
    study.require(replacement_winner(attempts,control)==original,'Archived winner disagrees with the ranking rule')
    revised=replacement_winner(attempts,replacement)
    if revised==PROBE_SLOT and original!=PROBE_SLOT:
        category='gained'
    elif original==PROBE_SLOT and revised!=PROBE_SLOT:
        category='lost'
    elif revised==original==PROBE_SLOT:
        study.require(command_delta is not None and np.isfinite(command_delta) and command_delta>=0.,'Missing retained-command comparison')
        category='retained_changed' if command_delta>1e-8 else 'retained_same'
    else:
        study.require(revised==original,'Unmodified competitors changed order')
        category='neither'
    return category,original,revised


def freeze(root, parent, fork_path):
    parent=parent.resolve(); root=root.resolve(); local=Path(__file__).parent
    study.require(not root.is_relative_to(parent) and not parent.is_relative_to(root) and
                  (not root.exists() or not any(root.iterdir())),'Use a new empty directory outside the scored study')
    manifest=study.read(parent/'manifest.json'); cohort=study.read(parent/'cohort.json'); fork=study.read(fork_path)
    approach_path=fork_path.with_name('singapore_release_offset_approach.json'); approach=study.read(approach_path)
    replay_path=fork_path.with_name('singapore_release_replay.json'); replay=study.read(replay_path)
    study.require(manifest['phase']=='release' and manifest['source_sha256']==fork['base_sha256']==approach['source_sha256']==
                  replay['source_sha256']==study.source_digest(parent/'source/sim') and manifest['cohort_sha256']==fork['cohort_sha256']==
                  approach['cohort_sha256']==replay['cohort_sha256']==file_hash(parent/'cohort.json'),'Unmatched frozen study')
    study.require(fork['approach_sha256']==file_hash(approach_path) and approach['replay_report_sha256']==file_hash(replay_path) and
                  fork['analysis_sha256']==file_hash(local/'one_command_fork.py') and approach['audit_script_sha256']==file_hash(local/'release_sweep_audit.py') and
                  approach['contrast']['lateral_weights']==OFFSET_WEIGHTS and tuple(approach['contrast']['slot'])==PROBE_SLOT,'Unmatched fixed contrast')
    anchor=fork['token']; selected=remaining_drives(cohort['cases'],anchor); tickets={}
    reserve={row['drive'] for row in cohort['cases'].values() if row['split']=='reserve'}
    study.require(len(selected)==27 and len(reserve)==14 and len(cohort['cases'])==42 and
                  not study.reserve_record(parent).exists() and not list((parent/'exp').glob('reserve*')),'Wrong development or reserve disposition')
    for mode in study.MODES:
        casebook=study.read(parent/f'development_{mode}_release_guarded.json'); directory=(parent/casebook['report']).resolve().parent
        cfg=yaml.safe_load((directory/'code/hydra/config.yaml').read_text()); ids=set(selected)|{anchor}
        study.require(casebook['source_sha256']==manifest['source_sha256'] and directory.parent==parent/'exp'/f'development_{mode}_release_guarded'/study.MODES[mode] and
                      cfg['job_name']==study.MODES[mode] and cfg['planner']['footprint_trial_planner']['mode']=='release_guarded' and
                      cfg['worker']['_target_'].endswith('.SingleMachineParallelExecutor') and cfg['worker']['use_process_pool'] is True and
                      set(cfg['scenario_filter']['scenario_tokens'])==set(casebook['tracing'])==set(replay['modes'][mode]['cases'])==ids,'Wrong archive population')
        tickets[mode]={}
        for token,row in selected.items():
            path,=(directory/'simulation_log').glob(f'*/*/*/{token}/*.msgpack.xz')
            traced=casebook['tracing'][token]; reference=replay['modes'][mode]['cases'][token]
            study.require(reference['drive']==row['drive'] and row['drive']==study.drive(row['log']) and traced['errors']==0,'Wrong drive or broken baseline')
            tickets[mode][token]=dict(path=str(path.relative_to(parent)),sha256=reference['sha256']['release_guarded'],
                                      duration=cfg['simulation_history_buffer_duration'],process_pool=cfg['worker']['use_process_pool'],frames=reference['frames'],
                                      stats={key:traced[key] for key in ('checked','warnings','adopted','errors','advisory_skips')})
    dest=root/'source/sim'; shutil.copytree(parent/'source/sim',dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    study.require(study.source_digest(dest)==manifest['source_sha256'],'Base source copy differs')
    for name in ('release_replay.py','release_sweep_audit.py','one_command_fork.py','offset_shadow_screen.py'):
        target=dest/'nuplan_official'/name; study.require(not target.exists(),'Refusing to overwrite scored source'); shutil.copy2(local/name,target)
    for mode in study.MODES: (root/mode).mkdir()
    study.save(root/'manifest.json',dict(parent=str(parent),base_sha256=manifest['source_sha256'],cohort_sha256=manifest['cohort_sha256'],
        source_sha256=study.source_digest(dest),fork_sha256=file_hash(fork_path),approach_sha256=file_hash(approach_path),replay_sha256=file_hash(replay_path),
        excluded_parent=cohort['cases'][anchor]['drive'],excluded_token=anchor,reserve_parents_excluded=len(reserve),cases=selected,tickets=tickets,
        weights=OFFSET_WEIGHTS,slot=PROBE_SLOT,grid_m=GRID_M,design='Every archived release_guarded warning on all other development parent drives, both traffic modes. Replace only the original full-speed -0.35 m slot for ranking; use private QPs on identical candidate inputs in original order. Never issue the alternative. Previously scored development, not new validation.',
        endpoints='Count all drives including zero opportunities; attempted, solved, available, eligible, gained, lost and retained winners. For native-eligible focal options and changed choices, check both padded paths at native, 1 micrometre and 1 mm precision. Measure only the archived original trajectory over complete subsequent 2 s windows. No counterfactual realized outcomes.',
        shortlist='Descriptive only: newly winning focal slot with positive forecast route-advance difference (>1e-8 m) against the original choice, both padded paths with at least 1 mm native clearance and covered on both rounded grids. No authorization to actuate or open reserve.'))
    print('Frozen screen:',len(selected),'other development parents per mode;',len(reserve),'reserve parents excluded',flush=True)


class ScreenObserver(SweepObserver):
    def _preview(self, current, lon, lat, horizons, **kwargs):
        if self.slot is None:
            self.nominal_states=np.column_stack((lon,lat))
        return super()._preview(current,lon,lat,horizons,**kwargs)

    def _candidates(self, *args, **kwargs):
        yield from super()._candidates(*args,**kwargs)
        self.probe_calls[-1].nominal_states=self.nominal_states


def replay_baseline(scene, ticket):
    samples=scene.simulation_history.data; scenario=scene.scenario; original=scene.planner.stats
    counters,_,_=study.proposal_counts(original,'release_guarded')
    study.require(len(samples)==ticket['frames'] and not original.get('failures',0) and all(counters[key]==value for key,value in ticket['stats'].items()),
                  'Unmatched archived counters or history length')
    planner=ScreenObserver(scene.planner,(),probe=True); step=scenario.database_interval
    capacity=worker_history_size(ticket['duration'],step,ticket['process_pool'])
    history=SimulationHistoryBuffer.initialize_from_scenario(capacity,scenario,planner.observation_type())
    planner.initialize(PlannerInitialization(route_roadblock_ids=scenario.get_route_roadblock_ids(),mission_goal=scenario.get_mission_goal(),map_api=scenario.map_api))
    maximum=0.
    for sample in samples:
        history.append(sample.ego_state,sample.observation)
        current=PlannerInput(iteration=sample.iteration,history=history,traffic_light_data=sample.traffic_light_status)
        issued=planner.compute_planner_trajectory(current)
        maximum=max(maximum,command_error(issued,sample.trajectory))
    repeat,_,_=study.proposal_counts(planner.stats,'release_guarded')
    study.require(counters==repeat and not planner.stats.get('failures',0) and planner.stats['cycles']==original['cycles'],'Non-neutral control replay')
    def indexed(stats):
        return {round(row['t']*1e6):row for row in stats['footprint_trial']['decisions']}
    baseline,replayed=indexed(original),indexed(planner.stats); error=0.
    study.require(list(baseline)==list(replayed)==[round(call.time*1e6) for call in planner.probe_calls] and
                  len(baseline)==ticket['stats']['warnings'],'Warning schedule changed')
    for elapsed,before in baseline.items():
        after=replayed[elapsed]; left=before['families']['release_guarded']; right=after['families']['release_guarded']
        study.require(before['selected']==after['selected'] and left['recommended']==right['recommended'] and
                      len(left['attempts'])==len(right['attempts']),'Original choices changed')
        error=max(error,check_window(before['nominal'],after['nominal']))
        for older,newer in zip(left['attempts'],right['attempts']):
            study.require(all(older[key]==newer[key] for key in ('fraction','offset','solved','status')),'Changed proposal identity')
            if older['solved']: error=max(error,check_window(older,newer))
    return planner,baseline,dict(frames=len(samples),replans=original['cycles'],history_samples=capacity,**ticket['stats'],max_command_error=maximum,max_window_error=error)


def padding(states, clocks, tiles, key, cache):
    poses=np.asarray([list(state.center) for state in states]); body=states[0].car_footprint
    hulls=swept_footprints(poses[:,:2],headings=poses[:,2],length=body.length,width=body.width)
    bounds,surface=tiles.tile(key); crop=shapely.box(*bounds)
    native=coverage_summary(hulls,surface,clocks)
    inside=bool(shapely.covers(crop,hulls).all()); distance=native['min_clearance_m']
    resolved=inside and (distance is None or float(shapely.distance(hulls,crop.boundary).min())>distance)
    checked={}
    for label,grid in GRID_M.items():
        if (key,label) not in cache: cache[key,label]=shapely.set_precision(surface,grid)
        checked[label]=bool(shapely.covers(cache[key,label],shapely.set_precision(hulls,grid)).all()) if inside else None
    return dict(covered=native['covered'],min_mm=1000.*distance if resolved and distance is not None else None,
                interval_us=native['closest_interval_us'],crop_resolved=resolved,grids=checked)


def candidate(shadow, call, states, nominal, traffic):
    ego=call.current.history.current_state[0]
    margin,progress,forecast,key=shadow._preview(call.current,states[:,:3],states[:,3:],TURN_HORIZONS,center_crop=True)
    _,surface=shadow._tiles.tile(key); window=evaluate_sweeps(ego,forecast,surface,traffic,margin,progress)
    available=window.available(nominal,MIN_CLEARANCE_M,MIN_PROGRESS_RATIO)
    gates=dict(road=window.map_ok and window.road>=MIN_CLEARANCE_M,traffic=window.traffic>0.,step=window.step_ok,
               progress=window.progress>=MIN_PROGRESS_RATIO*max(0.,nominal.progress),gain=window.headroom>=nominal.headroom+MIN_GAIN_M)
    eligible=available and gates['gain']; study.require(bool(eligible)==all(gates.values()),'Window gates disagree')
    return dict(window=asdict(window),available=bool(available),eligible=bool(eligible),failed=[name for name,value in gates.items() if not value]),(ego,forecast,key)


def forecast_padding(context, tiles, cache):
    ego,forecast,key=context; clocks=[0,*TURN_HORIZONS]
    return {kind:padding([ego,*(forecast[date][kind] for date in TURN_HORIZONS)],clocks,tiles,key,cache) for kind in ('plan','actuator')}


def original_motion(samples, stamps, elapsed_index, context, shadow, cache):
    start=int(stamps[elapsed_index]); finish=start+TURN_HORIZONS[-1]; stop=int(np.searchsorted(stamps,finish))
    if stop>=len(samples): return None
    states=[sample.ego_state for sample in samples[elapsed_index:stop+1]]
    if states[-1].time_us!=finish:
        states[-1]=InterpolatedTrajectory(states[-2:]).get_state_at_time(TimePoint(finish))
    points=np.array([[state.center.x,state.center.y] for state in (states[0],states[-1])]); stations,_,_=shadow._ref.project(points)
    return dict(route_advance_m=float(stations[1]-stations[0]),padded=padding(states,[state.time_us-start for state in states],shadow._tiles,context[2],cache))


def knot_difference(shadow, ego, first, second):
    def values(states):
        plan=shadow._to_trajectory(ego,states[:,:3],states[:,3:]); knots=plan.get_sampled_trajectory()
        return np.asarray([[*state.rear_axle,*state.dynamic_car_state.rear_axle_velocity_2d.array,
                            *state.dynamic_car_state.rear_axle_acceleration_2d.array,state.tire_steering_angle] for state in knots])
    delta=float(np.max(np.abs(values(first)-values(second)))); study.require(np.isfinite(delta),'Nonfinite command difference')
    return delta


def precision_pass(geometry):
    return set(geometry)=={'plan','actuator'} and all(path['covered'] and path['crop_resolved'] and path['min_mm'] is not None and path['min_mm']>=1. and
               all(path['grids'][grid] is True for grid in GRID_M) for path in geometry.values())


def screen_calls(scene, planner, baseline):
    from coupled_planner import make_qp
    samples=scene.simulation_history.data; stamps=np.array([sample.ego_state.time_us for sample in samples],dtype=np.int64)
    index_by_time={int(stamp-stamps[0]):index for index,stamp in enumerate(stamps)}
    study.require(len(index_by_time)==len(samples) and np.all(np.diff(stamps)>0),'Invalid history times')
    rows={}; verified=0; control_error=0.; cache={}
    for label,weight in OFFSET_WEIGHTS.items():
        shadow=FootprintTrialPlanner('release_guarded',planner._forecast_tracker,planner._forecast_model)
        shadow._model,shadow._tiles=planner._model,planner._tiles
        qp=make_qp(shadow._model,profiled_tracking=True,w_l=weight)
        shadow._family_planners={'release_guarded':SimpleNamespace(m=shadow._model,qp=qp)}
        for call in planner.probe_calls:
            elapsed=round(call.time*1e6); archived=baseline[elapsed]; bank=archived['families']['release_guarded']; old=bank['attempts']
            shadow._ref,shadow._sgn,shadow._kappa=call.frame; ego,observation=call.current.history.current_state
            nominal=Window(**archived['nominal']); attempts=[]; focal=None; context=None; states=None
            for fraction,offset,lon,lat in shadow._candidates(call.view,call.lon,call.lat,call.time,call.homotopy,family='release_guarded',
                                                             attempts=attempts,options=call.options):
                slot=(fraction,offset); solution=np.column_stack((lon,lat))
                if label=='control':
                    error=float(np.max(np.abs(solution-call.states[slot]))); study.require(error<=1e-8,'Private control trajectory mismatch')
                    control_error=max(control_error,error); verified+=1
                if slot==PROBE_SLOT: states=solution
            attrs=('fraction','offset','solved','status') if label=='control' else ('fraction','offset')
            study.require([[item[key] for key in attrs] for item in attempts]==[[item[key] for key in attrs] for item in old],
                          'Unmatched candidate order or control solves')
            entries=[(item,older) for item,older in zip(attempts,old) if (item['fraction'],item['offset'])==PROBE_SLOT]
            if label=='control': rows[elapsed]=dict(elapsed_us=elapsed,scheduled=PROBE_SLOT in call.options,attempted=bool(entries))
            row=rows[elapsed]; study.require(len(entries)<=1 and (not entries or row['scheduled']),'Unregistered probe slot')
            if not entries:
                if label=='earlier': row['choice']=choice_transition(bank,None)[0]
                continue
            attempt,original=entries[0]; focal=dict(status=attempt['status'],solved=bool(attempt['solved']),available=False,eligible=False)
            study.require(focal['solved']==(states is not None),'Missing focal QP states')
            traffic=TrafficWindow(observation.tracked_objects,TURN_HORIZONS)
            if focal['solved']:
                evaluated,context=candidate(shadow,call,states,nominal,traffic); focal.update(evaluated)
                if label=='control': check_window(original,dict(**focal['window'],available=focal['available'],eligible=focal['eligible']))
                if focal['eligible']:
                    focal['geometry']=forecast_padding(context,shadow._tiles,cache)
                    study.require(all(path['covered'] for path in focal['geometry'].values()),'Eligible proposal failed native padded geometry')
            row[label]=focal
            if label=='control': continue
            before=tuple((item['fraction'],item['offset']) for item in old)[bank['recommended']] if bank['recommended'] is not None else None
            after=replacement_winner(old,focal)
            difference=knot_difference(shadow,ego,call.states[PROBE_SLOT],states) if before==after==PROBE_SLOT else None
            category,before,after=choice_transition(bank,focal,difference)
            row.update(choice=category,original_slot=before,revised_slot=after,retained_command_difference=difference)
            if category not in CHANGED: continue
            chosen={}; revised_context=None
            for role,slot in [('original',before),('revised',after)]:
                if slot==PROBE_SLOT:
                    picked=row['control' if role=='original' else 'earlier']; geom=picked['geometry']
                    selection=picked['window']
                    if role=='revised': revised_context=context
                else:
                    option=call.nominal_states if slot is None else call.states[slot]
                    assessed,ctx=candidate(shadow,call,option,nominal,traffic); selection=assessed['window']
                    expected=archived['nominal'] if slot is None else next(item for item in old if (item['fraction'],item['offset'])==slot)
                    check_window({key:expected[key] for key in Window.__dataclass_fields__},selection)
                    geom=forecast_padding(ctx,shadow._tiles,cache)
                    if role=='revised': revised_context=ctx
                chosen[role]=dict(progress_m=selection['progress'],geometry=geom)
            delta=chosen['revised']['progress_m']-chosen['original']['progress_m']
            original_states=call.nominal_states if before is None else call.states[before]
            revised_states=states if after==PROBE_SLOT else call.nominal_states if after is None else call.states[after]
            issued_from_bank=shadow._to_trajectory(ego,original_states[:,:3],original_states[:,3:])
            command_error(issued_from_bank,samples[index_by_time[elapsed]].trajectory)
            actual_difference=difference if difference is not None else knot_difference(shadow,ego,original_states,revised_states)
            realized=original_motion(samples,stamps,index_by_time[elapsed],revised_context,shadow,cache)
            row['comparison']=dict(**chosen,forecast_delta_m=delta,original_realized_2s=realized,command_knot_max_difference=actual_difference,
                                   shortlist=category=='gained' and delta>1e-8 and precision_pass(chosen['revised']['geometry']))
    study.require(len(rows)==len(baseline) and all(row['choice'] in CHOICES for row in rows.values()),'Incomplete warning accounting')
    return list(rows.values()),dict(solved=verified,max_error=control_error)


def counts(rows):
    counts_by_choice=Counter(row['choice'] for row in rows)
    result=dict(warnings=len(rows),scheduled=sum(row['scheduled'] for row in rows),attempted=sum(row['attempted'] for row in rows),
                **{name:counts_by_choice[name] for name in CHOICES})
    offered=[row for row in rows if row['attempted']]
    for label in OFFSET_WEIGHTS:
        for key in ('solved','available','eligible'):
            result[label+'_'+key]=sum(row[label][key] for row in offered)
        eligible=[row[label]['geometry'] for row in offered if row[label]['eligible']]
        result[label+'_eligible_mm_clear']=sum(precision_pass(geometry) for geometry in eligible)
        result[label+'_eligible_mm_grid_rejections']=sum(any(path['grids']['millimetre'] is False for path in geom.values()) for geom in eligible)
    result['eligibility_gained']=sum(not row['control']['eligible'] and row['earlier']['eligible'] for row in offered)
    result['eligibility_lost']=sum(row['control']['eligible'] and not row['earlier']['eligible'] for row in offered)
    result['control_winners']=result['lost']+result['retained_changed']+result['retained_same']
    result['earlier_winners']=result['gained']+result['retained_changed']+result['retained_same']
    compared=[row for row in rows if 'comparison' in row]; elected=[row['comparison'] for row in compared if row['choice']=='gained']
    result.update(winner_slot_changes=result['gained']+result['lost'],command_changes=sum(row['comparison']['command_knot_max_difference']>1e-8 for row in compared),
                  gained_with_more_forecast_advance=sum(item['forecast_delta_m']>1e-8 for item in elected),
                  gained_mm_clear=sum(precision_pass(item['revised']['geometry']) for item in elected),
                  shortlist=sum(item['shortlist'] for item in elected),
                  complete_original_windows=sum(row['comparison']['original_realized_2s'] is not None for row in compared))
    study.require(sum(result[key] for key in CHOICES)==len(rows) and result['attempted']+result['not_offered']==len(rows)
                  and result['attempted']<=result['scheduled']<=len(rows) and result['earlier_eligible']-result['control_eligible']==
                  result['eligibility_gained']-result['eligibility_lost'] and len(compared)==sum(result[key] for key in CHANGED),'Bad denominators')
    return result


def run_case(root, mode, token, manifest_hash):
    manifest=study.read(root/'manifest.json'); parent=Path(manifest['parent']); case=manifest['cases'][token]; ticket=manifest['tickets'][mode][token]
    study.require(file_hash(root/'manifest.json')==manifest_hash and study.SIM==root/'source/sim','Run only the frozen module and manifest')
    path=parent/ticket['path']; study.require(path.resolve().is_relative_to(parent/'exp'/f'development_{mode}_release_guarded') and
                                            file_hash(path)==ticket['sha256'],'Wrong or changed history')
    scene=SimulationLog.load_data(path); scenario=scene.scenario
    study.require(scenario.scenario_name==token and scenario.log_name==case['log'] and scenario.scenario_type==case['type'] and
                  Path(scenario._log_file_load_path).resolve()==(study.db_folder(parent)/(case['log']+'.db')).resolve() and
                  case['split']=='development' and case['drive']!=manifest['excluded_parent'] and scene.planner.name()=='FootprintTrialPlanner[release_guarded]',
                  'Unexpected drive, DB or archived planner')
    planner,baseline,neutral=replay_baseline(scene,ticket); rows,private=screen_calls(scene,planner,baseline); total=counts(rows)
    study.require(total['warnings']==neutral['warnings'] and neutral['errors']==0,'Incomplete screen')
    output=dict(token=token,mode=mode,drive=case['drive'],scenario_type=case['type'],manifest_sha256=manifest_hash,
                source_sha256=manifest['source_sha256'],history_sha256=ticket['sha256'],neutral=neutral,private_control=private,
                counts=total,warnings=rows,alternative_commands_issued=0)
    study.save(root/mode/(token+'.json'),output)
    return token,total


def load_case(root, mode, token, manifest, manifest_hash):
    path=root/mode/(token+'.json'); case=study.read(path); ticket=manifest['tickets'][mode][token]
    study.require(case['manifest_sha256']==manifest_hash and case['source_sha256']==manifest['source_sha256'] and
                  case['token']==token and case['mode']==mode and case['drive']==manifest['cases'][token]['drive'] and
                  case['history_sha256']==ticket['sha256'] and case['alternative_commands_issued']==0 and
                  case['counts']==counts(case['warnings']) and case['neutral']['frames']==ticket['frames'] and
                  all(case['neutral'][key]==value for key,value in ticket['stats'].items()) and
                  max(case['neutral']['max_command_error'],case['neutral']['max_window_error'],case['private_control']['max_error'])<=1e-8,
                  'Invalid screen receipt: '+str(path))
    return case


def verify_root(root):
    manifest=study.read(root/'manifest.json'); parent=Path(manifest['parent']); cohort=study.read(parent/'cohort.json')
    study.require(study.source_digest(root/'source/sim')==manifest['source_sha256'] and study.source_digest(parent/'source/sim')==manifest['base_sha256'] and
                  file_hash(parent/'cohort.json')==manifest['cohort_sha256'] and manifest['cases']==remaining_drives(cohort['cases'],manifest['excluded_token'])
                  and len(manifest['cases'])==27 and all(set(group)==set(manifest['cases']) for group in manifest['tickets'].values()) and
                  not study.reserve_record(parent).exists() and not list((parent/'exp').glob('reserve*')),'Changed snapshot, cohort, or reserve')
    return manifest,file_hash(root/'manifest.json')


def run_mode(root, mode, workers):
    manifest,manifest_hash=verify_root(root); study.require(study.SIM==root/'source/sim' and 1<=workers<=4,'Use frozen source and at most four workers')
    pending=[]
    for token in manifest['cases']:
        if (root/mode/(token+'.json')).exists(): load_case(root,mode,token,manifest,manifest_hash)
        else: pending.append(token)
    print('Screening',mode,len(pending),'remaining histories',flush=True)
    failed=[]
    if pending:
        with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:
            futures={pool.submit(run_case,root,mode,token,manifest_hash):token for token in pending}
            for future in as_completed(futures):
                token=futures[future]
                try:
                    _,total=future.result(); print(mode,token,'warnings',total['warnings'],'slot attempts',total['attempted'],'new/lost',total['gained'],total['lost'],flush=True)
                except Exception as error:
                    failed.append((token,repr(error))); print('FAILED',mode,token,repr(error),flush=True)
    study.require(not failed,f'Unverified development histories: {failed}')
    study.require({path.stem for path in (root/mode).glob('*.json')}==set(manifest['cases']),'Incomplete mode; do not aggregate')


def describe(values):
    return dict(n=len(values),min=float(np.min(values)) if values else None,median=float(np.median(values)) if values else None,
                max=float(np.max(values)) if values else None,mean=float(np.mean(values)) if values else None)


def diagnostics(receipts):
    warnings=[row for case in receipts for row in case['warnings'] if row['attempted']]
    blocks={}
    for label in OFFSET_WEIGHTS:
        excluded=[row[label] for row in warnings if row[label]['solved'] and not row[label]['eligible']]
        blocks[label]=dict(solved_ineligible=len(excluded),padded_road=sum(not option['window']['map_ok'] for option in excluded),
                           corner_floor=sum(option['window']['road']<MIN_CLEARANCE_M for option in excluded),
                           traffic=sum(option['window']['traffic']<=0. for option in excluded),
                           immediate_step=sum(not option['window']['step_ok'] for option in excluded),
                           progress=sum('progress' in option['failed'] for option in excluded),
                           clearance_gain=sum('gain' in option['failed'] for option in excluded))
    retained=[row['comparison'] for row in warnings if row['choice']=='retained_changed']
    differences=[item['forecast_delta_m'] for item in retained]
    margins={role:[] for role in ('original','revised')}; pairs=[]
    for item in retained:
        original,revised=(item[role]['geometry']['actuator']['min_mm'] for role in margins)
        if original is not None: margins['original'].append(original)
        if revised is not None: margins['revised'].append(revised)
        if original is not None and revised is not None: pairs.append(revised-original)
    uncovered={}
    for case in receipts:
        stamps=[row['elapsed_us'] for row in case['warnings'] if 'comparison' in row and row['comparison']['original_realized_2s'] is not None
                and row['comparison']['original_realized_2s']['padded']['crop_resolved'] and not row['comparison']['original_realized_2s']['padded']['covered']]
        if stamps: uncovered[case['token']]=dict(drive=case['drive'],scenario_type=case['scenario_type'],issue_times_us=stamps)
    return dict(overlapping_rejections=blocks,retained_forecasts=dict(route_advance_delta_m=describe(differences),
                max_absolute_advance_delta_m=max(map(abs,differences),default=None),tracked_native_clearance_mm={key:describe(values) for key,values in margins.items()},
                paired_tracked_clearance_change_mm=describe(pairs)),observed_original_uncovered_by_drive=uncovered)


def export_screen(root, destination):
    study.require(not destination.exists() and not destination.resolve().is_relative_to(root),'Publish a new result outside the run')
    manifest,manifest_hash=verify_root(root)
    result={key:manifest[key] for key in ('base_sha256','source_sha256','cohort_sha256','fork_sha256','approach_sha256','replay_sha256','excluded_parent',
                                          'excluded_token','reserve_parents_excluded','weights','slot','grid_m','design','endpoints','shortlist')}
    result.update(archive=root.name,manifest_sha256=manifest_hash,reporter_sha256=file_hash(Path(__file__)),unique_drives=len(manifest['cases']),new_scored_simulations=0,
                  alternative_commands_issued=0,modes={})
    for mode in study.MODES:
        study.require({path.stem for path in (root/mode).glob('*.json')}==set(manifest['cases']),'Missing or unexpected drive receipts')
        cases={}; totals=Counter(); drive_counts=Counter(); observations=[]; neutral=Counter(); errors=Counter(); receipts=[]
        for token in manifest['cases']:
            raw=load_case(root,mode,token,manifest,manifest_hash); tally=raw['counts']; totals.update(tally)
            receipts.append(raw)
            drive_counts.update({key:int(value>0) for key,value in tally.items()})
            neutral.update({key:raw['neutral'][key] for key in ('frames','replans','checked','warnings','adopted','errors','advisory_skips')})
            neutral['private_solutions']+=raw['private_control']['solved']
            for label,value in [('issued',raw['neutral']['max_command_error']),('forecast',raw['neutral']['max_window_error']),('private',raw['private_control']['max_error'])]:
                errors[label]=max(errors[label],value)
            changed=[row for row in raw['warnings'] if 'comparison' in row]; observations.extend(changed)
            cases[token]=dict(drive=raw['drive'],scenario_type=raw['scenario_type'],receipt_sha256=file_hash(root/mode/(token+'.json')),
                             history_sha256=raw['history_sha256'],counts=tally,neutral=raw['neutral'],private_control=raw['private_control'],
                             choice_changes=[{key:row[key] for key in ('elapsed_us','choice','original_slot','revised_slot','comparison')} for row in changed])
        gained=[row['comparison'] for row in observations if row['choice']=='gained']
        completed=[row['comparison']['original_realized_2s'] for row in observations if row['comparison']['original_realized_2s'] is not None]
        result['modes'][mode]=dict(counts=dict(totals),drives_with=dict(drive_counts),control_totals=dict(neutral),max_parity_error=dict(errors),diagnostics=diagnostics(receipts),
            gained_forecast_delta_m=describe([comp['forecast_delta_m'] for comp in gained]),
            gained_new_tracked_clearance_mm=describe([comp['revised']['geometry']['actuator']['min_mm'] for comp in gained
                                                      if comp['revised']['geometry']['actuator']['min_mm'] is not None]),
            actual_original_windows=dict(complete=len(completed),native_covered=sum(item['padded']['covered'] for item in completed),
                                         mm_grid_covered=sum(item['padded']['grids']['millimetre'] is True for item in completed)),cases=cases)
    result['shortlisted_distinct_parents']=sorted({case['drive'] for data in result['modes'].values() for case in data['cases'].values() if case['counts']['shortlist']})
    study.save(destination,result)
    for mode,data in result['modes'].items():
        print(mode,data['counts'],'shortlisted drives',data['drives_with']['shortlist'],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',required=True,type=Path)
    commands=parser.add_subparsers(dest='operation',required=True)
    prep=commands.add_parser('freeze'); prep.add_argument('--parent',required=True,type=Path); prep.add_argument('--prior-fork',required=True,type=Path)
    run=commands.add_parser('run'); run.add_argument('mode',choices=study.MODES);run.add_argument('--workers',type=int,default=4)
    publish=commands.add_parser('export'); publish.add_argument('destination',type=Path)
    args=parser.parse_args(); root=args.root.resolve()
    if args.operation=='freeze': freeze(root,args.parent,args.prior_fork)
    elif args.operation=='run': run_mode(root,args.mode,args.workers)
    else: export_screen(root,args.destination)


if __name__=='__main__':
    main()