"""Development-only closed-loop fork at the one eligible site in the offset-approach probe."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shapely
import yaml
from nuplan.planning.simulation.simulation_log import SimulationLog

from nuplan_official import proposal_study as study
from nuplan_official.footprint_trial_planner import FootprintTrialPlanner
from nuplan_official.release_sweep_audit import OFFSET_WEIGHTS, PROBE_SLOT, check_window, file_hash


ARMS = ('sham','fork')


def state_key(ego):
    dynamics = ego.dynamic_car_state
    values = np.asarray([*ego.rear_axle,*dynamics.rear_axle_velocity_2d.array,*dynamics.rear_axle_acceleration_2d.array,
                         ego.tire_steering_angle,dynamics.tire_steering_rate,dynamics.angular_velocity,dynamics.angular_acceleration],dtype='<f8')
    study.require(np.isfinite(values).all(),'Nonfinite ego state')
    values = np.round(values,9); values[values==0.] = 0.
    return hashlib.sha256(values.tobytes()).hexdigest()


class OneCommandFork(FootprintTrialPlanner):
    def __init__(self, mode, tracker, motion_model, fork_manifest, traffic_mode, arm):
        super().__init__(mode,tracker,motion_model)
        study.require(arm in ARMS and mode=='release_guarded' and traffic_mode in study.MODES,'Unsupported development fork')
        self._arm = arm
        self._ticket = study.read(Path(fork_manifest))['tickets'][traffic_mode]

    def name(self):
        return f'OneCommandFork[{self._arm}]'

    def __getstate__(self):
        return {**super().__getstate__(),'_arm':self._arm,'_ticket':self._ticket}

    def initialize(self, initialization):
        from coupled_planner import make_qp
        super().initialize(initialization)
        self._shadow = FootprintTrialPlanner('release_guarded',self._forecast_tracker,self._forecast_model)
        self._shadow._model = self._model
        self._shadow._family_planners = {'release_guarded':SimpleNamespace(m=self._model,
            qp=make_qp(self._model,profiled_tracking=True,w_l=OFFSET_WEIGHTS['earlier']))}
        self._at_issue = False
        self._issue_reference = None
        self.stats['one_command_fork'] = dict(substitutions=0,issue=None,stations=[])

    def _candidates(self, view, X_lon, X_lat, t_now, homotopy, *, family=None, attempts=None, options=None):
        elapsed = round(t_now*1e6)
        args = (view,X_lon,X_lat,t_now,homotopy)
        alternative = None
        if elapsed<=self._ticket['elapsed_us']:
            for fraction,offset,lon,lat in self._shadow._candidates(*args,family=family,attempts=[],options=options):
                if (fraction,offset)==PROBE_SLOT:
                    alternative = (lon,lat)
        for fraction,offset,lon,lat in super()._candidates(*args,family=family,attempts=attempts,options=options):
            if self._arm=='fork' and elapsed==self._ticket['elapsed_us'] and (fraction,offset)==PROBE_SLOT:
                record = self.stats['one_command_fork']
                study.require(self._at_issue and record['substitutions']==0 and alternative is not None,'Unauthorized or missing fork slot')
                lon,lat = alternative
                record['substitutions'] += 1
            yield fraction,offset,lon,lat

    def _matched_select(self, current, view, X_lon, X_lat, t_now, lon, lat, info):
        if round(t_now*1e6)!=self._ticket['elapsed_us']:
            return super()._matched_select(current,view,X_lon,X_lat,t_now,lon,lat,info)
        ticket = self._ticket; record = self.stats['one_command_fork']; ego,_ = current.history.current_state
        study.require(record['issue'] is None and ego.time_us==ticket['absolute_us']==current.iteration.time_point.time_us and
                      state_key(ego)==ticket['entry_key'] and info['status']=='optimal' and info['escape_level']==0 and
                      not (info.get('brake_intent') or info.get('aeb') or self._planner.l1_active),'Wrong fork state, time or authority')
        np.testing.assert_allclose(np.r_[X_lon,X_lat],ticket['entry_frenet'],atol=1e-8,rtol=0.)
        self._at_issue = True
        try:
            chosen = super()._matched_select(current,view,X_lon,X_lat,t_now,lon,lat,info)
        finally:
            self._at_issue = False
        decision = self.stats['footprint_trial']['decisions'][-1]; family = decision['families']['release_guarded']
        study.require(round(decision['t']*1e6)==ticket['elapsed_us'] and decision['selected'],'No guarded choice at fork')
        check_window(ticket['nominal'],decision['nominal'])
        attempts = family['attempts']; expected = ticket['attempts']
        study.require(len(attempts)==len(expected) and bool(record['substitutions'])==(self._arm=='fork'),'Unexpected fork attempt count')
        for actual,prior in zip(attempts,expected):
            study.require(all(actual[key]==prior[key] for key in ('fraction','offset','solved','status')),'Candidate bank changed')
            if actual['solved']:
                required = ticket['replacement'] if self._arm=='fork' and (actual['fraction'],actual['offset'])==PROBE_SLOT else prior
                check_window(required,actual)
        winner = attempts[family['recommended']]
        slot = (winner['fraction'],winner['offset'])
        study.require(winner['eligible'] and slot==(PROBE_SLOT if self._arm=='fork' else tuple(ticket['incumbent'])),
                      'Live guards or ranking do not reproduce the prespecified winner')
        self._issue_reference = self._ref
        reference_key = hashlib.sha256(b''.join(np.asarray(value,dtype='<f8').tobytes() for value in
                                                 (self._ref.P,self._ref.T,self._ref.s))).hexdigest()
        record['issue'] = dict(absolute_us=ego.time_us,index=current.iteration.index,slot=list(slot),reference_key=reference_key,
                               forecast_progress_m=winner['progress'],entry_key=state_key(ego))
        return chosen

    def compute_planner_trajectory(self, current_input):
        plan = super().compute_planner_trajectory(current_input)
        if self._issue_reference is not None:
            ego,_ = current_input.history.current_state
            station,_,_ = self._issue_reference.project(np.array([[ego.center.x,ego.center.y]]))
            self.stats['one_command_fork']['stations'].append([ego.time_us,float(station[0])])
        return plan


def freeze(root, parent, approach):
    root,parent,approach = (path.resolve() for path in (root,parent,approach))
    study.require(not root.is_relative_to(parent) and not parent.is_relative_to(root) and
                  (not root.exists() or not any(root.iterdir())),'Use a new empty run outside the previous study')
    evidence = study.read(approach); manifest = study.read(parent/'manifest.json'); cohort = study.read(parent/'cohort.json')
    base = parent/'source/sim'; local = Path(__file__).resolve().parent
    study.require(manifest['phase']=='release' and evidence['archive']==parent.name and
                  evidence['source_sha256']==manifest['source_sha256']==study.source_digest(base) and
                  evidence['cohort_sha256']==manifest['cohort_sha256']==file_hash(parent/'cohort.json') and
                  evidence['audit_script_sha256']==file_hash(local/'release_sweep_audit.py') and
                  evidence['contrast']['lateral_weights']==OFFSET_WEIGHTS and tuple(evidence['contrast']['slot'])==PROBE_SLOT,
                  'Unverified source, cohort or one-command probe')
    tickets = {}; target_token = None
    for mode in study.MODES:
        eligible = [(token,case,issue) for token,case in evidence['modes'][mode].items() for issue in case['approach']['issues']
                    if issue['earlier']['selected_in_original_bank']]
        study.require(len(eligible)==1,'Expected exactly one prespecified winning opportunity per mode')
        token,case,issue = eligible[0]; elapsed = issue['elapsed_us']; changed = issue['earlier']; incumbent = issue['incumbent']
        study.require(cohort['cases'][token]['split']=='development' and (target_token is None or token==target_token) and
                      changed['eligible'] and all(changed['gates'].values()) and not issue['control']['eligible'] and
                      incumbent['eligible'] and incumbent['fraction']<1. and case['approach']['private_control_max_state_error']==0.,
                      'Opportunity is not the verified development-only contrast')
        target_token = token
        archived = study.read(parent/f'development_{mode}_release_guarded.json'); directory=(parent/archived['report']).parent
        path, = (directory/'simulation_log').glob(f'*/*/*/{token}/*.msgpack.xz')
        study.require(file_hash(path)==case['history_sha256'] and archived['source_sha256']==manifest['source_sha256'],'Wrong reference history')
        scene = SimulationLog.load_data(path); history=scene.simulation_history.data; origin=history[0].ego_state.time_us
        study.require(scene.scenario.scenario_name==token and scene.scenario.log_name==cohort['cases'][token]['log'] and
                      scene.planner.name()=='FootprintTrialPlanner[release_guarded]','Wrong archived planner or drive')
        when = origin+elapsed
        sample, = [item for item in history if item.ego_state.time_us==when]
        trace, = [item for item in scene.planner.stats['trace'] if round(item['t']*1e6)==elapsed]
        decision, = [item for item in scene.planner.stats['footprint_trial']['decisions'] if round(item['t']*1e6)==elapsed]
        bank = decision['families']['release_guarded']
        study.require(sample.trajectory.start_time.time_us==when and trace['status']=='optimal' and trace['level']==0 and
                      decision['selected'] and bank['attempts'][bank['recommended']]==incumbent,'Not a nominal replanning event')
        tickets[mode] = dict(elapsed_us=elapsed,absolute_us=when,entry_key=state_key(sample.ego_state),entry_frenet=trace['X_lon']+trace['X_lat'],
                             nominal=decision['nominal'],attempts=bank['attempts'],incumbent=[incumbent['fraction'],incumbent['offset']],
                             replacement=dict(**changed['window'],available=True,eligible=True),archive_history=str(path.relative_to(parent)),
                             history_sha256=case['history_sha256'],archive_report=archived['report'],original_metrics=archived['cases'][token])
    study.require(len({(ticket['elapsed_us'],ticket['absolute_us'],ticket['entry_key']) for ticket in tickets.values()})==1,
                  'Traffic modes disagree on intervention state')
    scenario = cohort['cases'][target_token]; data = study.db_folder(root); data.mkdir(parents=True,exist_ok=False)
    db = (study.db_folder(parent)/(scenario['log']+'.db')).resolve(strict=True)
    (data/db.name).symlink_to(db)
    dest = root/'source/sim'
    shutil.copytree(base,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    study.require(study.source_digest(dest)==manifest['source_sha256'],'Base snapshot copy mismatch')
    for name in ('one_command_fork.py','release_sweep_audit.py','release_replay.py'):
        target = dest/'nuplan_official'/name
        study.require(not target.exists(),'Refusing to overwrite an original planner file')
        shutil.copy2(local/name,target)
    frozen = dict(scope='One post-hoc Singapore development drive, not Val14, reserve or evidence of population performance.',
                  design='One full-speed, -0.35 m slot only at the offset probe winner. Both arms prewarm the private weight-8 QP; only fork substitutes the slot, subject to all live guards and original ranking. Use the original release_guarded planner at every subsequent replan, including emergencies.',
                  endpoints='Realized station advance on the shared issue-time reference at next replan, +1 s, +2 s, and scenario end; post-issue road coverage and full-scenario official CLS, road, fault, TTC, progress, comfort, speed, direction. No inference from two traffic modes on one drive.',
                  parent=str(parent),base_sha256=manifest['source_sha256'],cohort_sha256=manifest['cohort_sha256'],
                  approach_sha256=file_hash(approach),source_sha256=study.source_digest(dest),db_sha256=file_hash(db),
                  token=target_token,log=scenario['log'],scenario_type=scenario['type'],arms=ARMS,tickets=tickets)
    study.save(root/'manifest.json',frozen)
    print('Frozen one-drive experiment',target_token,tickets['nr']['elapsed_us'],frozen['source_sha256'],flush=True)


def history_and_scores(root, mode, arm, manifest):
    name = f'{mode}_{arm}'; token=manifest['token']; ticket=manifest['tickets'][mode]; parent=Path(manifest['parent'])
    report, = (root/'exp'/name/study.MODES[mode]).glob('*/runner_report.parquet'); directory=report.parent
    cfg=yaml.safe_load((directory/'code/hydra/config.yaml').read_text()); old=yaml.safe_load(((parent/ticket['archive_report']).parent/'code/hydra/config.yaml').read_text())
    for key in (*study.MATCH,'ego_controller','simulation_history_buffer_duration'):
        ignored = {'scenario_filter':{'scenario_tokens','log_names'},'scenario_builder':{'db_files','data_root'}}.get(key,set())
        if ignored:
            study.require({k:v for k,v in cfg[key].items() if k not in ignored}=={k:v for k,v in old[key].items() if k not in ignored},f'Unmatched {key}')
        else:
            study.require(cfg[key]==old[key],f'Unmatched {key}')
    planner=cfg['planner']['footprint_trial_planner']; original=old['planner']['footprint_trial_planner']
    study.require(planner['_target_']=='nuplan_official.one_command_fork.OneCommandFork' and planner['arm']==arm and planner['traffic_mode']==mode
                  and Path(planner['fork_manifest'])==root/'manifest.json' and all(planner[key]==value for key,value in original.items() if key!='_target_')
                  and cfg['scenario_builder']['db_files']==str(study.db_folder(root)) and cfg['scenario_filter']['scenario_tokens']==[token]
                  and cfg['scenario_filter']['log_names']==[manifest['log']],'Different planner, controls or scenario')
    identity=f'OneCommandFork[{arm}]'; runners=pd.read_parquet(report); agg,=(directory/'aggregator_metric').glob('*.parquet')
    data=pd.read_parquet(agg); scored=data[data.log_name.notna()]; counts=pd.read_parquet(directory/'metrics/no_ego_at_fault_collisions.parquet')
    study.require(runners.scenario_name.tolist()==counts.scenario_name.tolist()==scored.scenario.tolist()==[token] and
                  runners.succeeded.tolist()==[True] and all(frame.planner_name.tolist()==[identity] and frame.log_name.tolist()==[manifest['log']]
                  for frame in (runners,scored,counts)) and scored.scenario_type.tolist()==[manifest['scenario_type']],'Wrong or failed official score row')
    metrics={key:float(scored[column].iloc[0]) for key,column in study.METRICS.items()}
    faults=float(counts.number_of_all_at_fault_collisions_stat_value.iloc[0]); total,=data[data.scenario=='final_score'].itertuples()
    study.require(np.isfinite(list(metrics.values())).all() and faults.is_integer() and faults>=0 and total.num_scenarios==1
                  and total.planner_name==identity and abs(total.score-metrics['score'])<1e-10,'Invalid official metrics')
    metrics['faults']=int(faults)
    path,=(directory/'simulation_log').glob('*/*/*/*/*.msgpack.xz'); scene=SimulationLog.load_data(path)
    study.require(scene.planner.name()==identity and scene.scenario.scenario_name==token and scene.scenario.log_name==manifest['log'] and
                  not scene.planner.stats.get('failures',0) and scene.planner.stats['footprint_trial']['errors']==0,'Incomplete intervention history')
    diagnostic=scene.planner.stats['one_command_fork']; issued=diagnostic['issue']
    study.require(issued and issued['absolute_us']==ticket['absolute_us'] and diagnostic['substitutions']==int(arm=='fork') and
                  issued['slot']==(list(PROBE_SLOT) if arm=='fork' else ticket['incumbent']),'Incorrect one-command execution')
    return scene,metrics,path


def run_arm(root, mode, arm):
    manifest=study.read(root/'manifest.json'); token=manifest['token']; name=f'{mode}_{arm}'
    study.require(study.SIM==root/'source/sim' and study.source_digest(study.SIM)==manifest['source_sha256'],'Run the frozen module')
    files=list(study.db_folder(root).glob('*.db'))
    study.require(len(files)==1 and files[0].stem==manifest['log'] and file_hash(files[0])==manifest['db_sha256'],'Wrong staged development database')
    if arm=='fork':
        sham=study.read(root/f'{mode}_sham.json'); study.require(sham['archive_parity'] and sham['source_sha256']==manifest['source_sha256'],
                                                                 'Run and verify the mode-matched sham first')
    log=root/(name+'.log'); study.require(not (root/'exp'/name).exists() and not log.exists(),'Use a new arm output')
    env=dict(os.environ,NUPLAN_PY=sys.executable,NUPLAN_EXP_ROOT=str(root),NUPLAN_DATA_ROOT=str(root/'data'),
             PROPOSAL_TRAIN_DBS=str(study.db_folder(root)),SPLIT='proposal_train',MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'mpl'),
             PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',HYDRA_FULL_ERROR='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             VECLIB_MAXIMUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1')
    planner='planner.footprint_trial_planner.'
    command=[str(study.SIM/'nuplan_official/run_official.sh'),'footprint_trial_planner',study.MODES[mode],name,'seed=0',
             'worker=single_machine_thread_pool','worker.use_process_pool=true','worker.max_workers=4','~main_callback.metric_summary_callback',
             'scenario_filter.scenario_tokens='+json.dumps([token]),'scenario_filter.scenario_types='+json.dumps(study.TYPES),
             'scenario_filter.log_names='+json.dumps([manifest['log']]),'scenario_filter.remove_invalid_goals=true','scenario_filter.timestamp_threshold_s=15',
             planner+'mode=release_guarded',planner+'_target_=nuplan_official.one_command_fork.OneCommandFork',
             '+'+planner+'fork_manifest='+str(root/'manifest.json'),'+'+planner+'traffic_mode='+mode,'+'+planner+'arm='+arm]
    print('START',name,token,flush=True)
    with log.open('x') as stream:
        code=subprocess.run(command,cwd=study.SIM.parent,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT).returncode
    text=log.read_text(errors='replace'); study.require(code==0,text[-4000:])
    study.require(re.findall(r'Number of successful simulations:\s*(\d+)',text)==['1'] and
                  re.findall(r'Number of failed simulations:\s*(\d+)',text)==['0'],'Wrong official run totals: '+text[-1800:])
    scene,metrics,path=history_and_scores(root,mode,arm,manifest); ticket=manifest['tickets'][mode]
    if arm=='sham':
        archived=Path(manifest['parent'])/ticket['archive_history']
        study.require(file_hash(archived)==ticket['history_sha256'] and study.command_digest(scene)==study.command_digest(SimulationLog.load_data(archived)),
                      'Sham differs from the original full closed-loop command or state history')
        np.testing.assert_allclose([metrics[key] for key in ticket['original_metrics']],list(ticket['original_metrics'].values()),rtol=0.,atol=1e-10)
    receipt=dict(mode=mode,arm=arm,source_sha256=manifest['source_sha256'],history_sha256=file_hash(path),metrics=metrics,
                 archive_parity=True if arm=='sham' else None,frames=len(scene.simulation_history.data),issue=scene.planner.stats['one_command_fork']['issue'])
    study.save(root/(name+'.json'),receipt)
    print('VERIFIED',name,receipt['frames'],receipt['issue'],metrics,flush=True)


def measured_advances(clocks, stations, centers, next_replan_us):
    clocks = np.asarray(clocks,dtype=np.int64); stations=np.asarray(stations,float); centers=np.asarray(centers,float)
    study.require(clocks.ndim==1 and len(clocks)>2 and np.all(np.diff(clocks)>0) and stations.shape==clocks.shape
                  and centers.shape==(len(clocks),2) and np.isfinite(centers).all() and np.isfinite(stations).all(),'Invalid measured path or clock')
    times=clocks-clocks[0]; travel=np.r_[0.,np.linalg.norm(np.diff(centers,axis=0),axis=1).cumsum()]
    study.require(next_replan_us in times and 0<next_replan_us<1_000_000 and times[-1]>=2_000_000,'Missing post-issue samples')
    offsets=dict(next_replan=int(next_replan_us),one_second=1_000_000,two_seconds=2_000_000,scenario_end=int(times[-1]))
    return {label:dict(elapsed_us=offset,route_advance_m=float(np.interp(offset,times,stations-stations[0])),
                       center_travel_m=float(np.interp(offset,times,travel))) for label,offset in offsets.items()}


def coverage_summary(hulls, surface, offsets):
    study.require(len(hulls)>0 and len(offsets)==len(hulls)+1 and np.all(np.diff(offsets)>0),'Invalid coverage intervals')
    passed=shapely.covers(surface,hulls); failures=np.flatnonzero(~passed); distances=shapely.distance(hulls,surface.boundary)
    study.require(np.isfinite(distances).all(),'Invalid mapped boundary')
    nearest=int(np.argmin(distances))
    return dict(covered=bool(passed.all()),failed_interval_ends_us=[int(offsets[index+1]) for index in failures],
                min_clearance_m=float(distances[nearest]) if passed.all() else None,
                closest_interval_us=[int(offsets[nearest]),int(offsets[nearest+1])] if passed.all() else None)


def road_window(scene, index, expected_clearance):
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from nuplan_official.front_corner_warning import MapTiles, forecasts_at_callback
    from nuplan_official.footprint_trial_planner import TURN_HORIZONS
    from nuplan_official.release_sweep_audit import locate_sweeps, path_intervals
    from nuplan_official.static_bypass import swept_footprints
    samples=scene.simulation_history.data; current=samples[index]; ego=current.ego_state; origin=ego.time_us
    forecast=forecasts_at_callback(current,scene.planner._forecast_model,tracker=scene.planner._forecast_tracker,
                                   horizons=TURN_HORIZONS,fit_once=True)
    corners=np.array([tuple(point) for stamp in TURN_HORIZONS for kind in ('plan','actuator')
                      for point in forecast[stamp][kind].car_footprint.all_corners()])
    key=tuple(np.floor((corners.min(axis=0)+corners.max(axis=0))/128.).astype(int))
    bounds,surface=MapTiles(scene.scenario.map_api).tile(key)
    held=locate_sweeps(ego,forecast,TURN_HORIZONS,surface,bounds=bounds,measure_clearance=True)
    study.require(held['map_ok'],'Issued plan did not pass the forecast road guard')
    clearance=held['paths']['actuator']['padded_clearance']
    np.testing.assert_allclose(clearance['min_m'],expected_clearance['min_m'],atol=1e-8,rtol=0.)
    study.require(clearance['interval_us']==expected_clearance['interval_us'],'Unexpected forecast minimum')
    states=[sample.ego_state for sample in samples[index:]]; stamps=[state.time_us for state in states]; finish=origin+2_000_000
    stop=int(np.searchsorted(stamps,finish)); study.require(0<stop<len(states),'Incomplete road window')
    clipped=states[:stop+1]
    if stamps[stop]!=finish:
        clipped[-1]=InterpolatedTrajectory(states[stop-1:stop+1]).get_state_at_time(TimePoint(finish))
    offsets=[state.time_us-origin for state in clipped]
    measured=path_intervals(clipped,offsets,surface,bounds,measure_clearance=True)
    poses=np.asarray([list(state.center) for state in clipped]); body=ego.car_footprint
    padded=swept_footprints(poses[:,:2],headings=poses[:,2],length=body.length,width=body.width)
    boxes=np.asarray([state.car_footprint.geometry for state in clipped]); bare=shapely.convex_hull(shapely.union(boxes[:-1],boxes[1:]))
    physical=coverage_summary(bare,surface,offsets)
    study.require(physical['failed_interval_ends_us']==measured['physical_hull_failure_ends_us'],'Physical hull checks disagree')
    precision={label:coverage_summary(shapely.set_precision(padded,grid),shapely.set_precision(surface,grid),offsets)
               for label,grid in [('one_micrometre',1e-6),('one_millimetre',.001)]}
    return dict(map_tile=[int(value) for value in key],forecast_padded_clearance=clearance,realized=measured,
                unpadded_physical_hull=physical,padded_grid_sensitivity=precision)


def traffic_difference(histories, issue_index):
    def poses(sample):
        objects=list(sample.observation.tracked_objects)
        table={(obj.tracked_object_type.name,obj.track_token):np.array([obj.center.x,obj.center.y,obj.center.heading]) for obj in objects}
        study.require(len(table)==len(objects) and all(np.isfinite(value).all() for value in table.values()),'Invalid traffic identities or poses')
        return table
    first=None; counts=0; max_position=0.; issue=histories[0][issue_index].ego_state.time_us
    for index,(left,right) in enumerate(zip(*histories)):
        before,after=poses(left),poses(right); shared=before.keys() & after.keys()
        shift=max((float(np.linalg.norm(before[key][:2]-after[key][:2])) for key in shared),default=0.)
        yaw=max((abs(np.arctan2(np.sin(before[key][2]-after[key][2]),np.cos(before[key][2]-after[key][2]))) for key in shared),default=0.)
        different=before.keys()!=after.keys() or shift>1e-7 or yaw>1e-7
        study.require(index>issue_index or not different,'Traffic already differed before intervention')
        if different:
            if first is None: first=left.ego_state.time_us-issue
            counts+=1
        max_position=max(max_position,shift)
    return dict(first_difference_after_issue_us=first,different_frames=counts,max_paired_position_difference_m=max_position)


def compare(root, approach, destination):
    from nuplan_official.release_replay import action_table, first_command, crossed_tick
    study.require(not destination.exists() and not destination.resolve().is_relative_to(root),'Publish a new result outside the frozen run')
    manifest=study.read(root/'manifest.json'); parent=Path(manifest['parent']); probe=study.read(approach)
    study.require(file_hash(approach)==manifest['approach_sha256'] and study.source_digest(root/'source/sim')==manifest['source_sha256']
                  and study.source_digest(parent/'source/sim')==manifest['base_sha256'] and file_hash(parent/'cohort.json')==manifest['cohort_sha256'],
                  'Frozen run or original experiment changed')
    output=dict(archive=root.name,manifest_sha256=file_hash(root/'manifest.json'),source_sha256=manifest['source_sha256'],
                analysis_sha256=file_hash(Path(__file__)),geometry_engine=dict(shapely=shapely.__version__,geos=shapely.geos_version_string),
                base_sha256=manifest['base_sha256'],approach_sha256=manifest['approach_sha256'],cohort_sha256=manifest['cohort_sha256'],
                scope=manifest['scope'],design=manifest['design'],endpoints=manifest['endpoints'],token=manifest['token'],log=manifest['log'],
                scenario_type=manifest['scenario_type'],unique_drives=1,scored_simulations=4,
                interpretation='Descriptive intervention on a selected development case. Station advance (metres) on the shared issue-time center reference differs from whole-scenario official normalized expert-route progress. No default, reserve or Val14 decision follows.',modes={})
    for mode in study.MODES:
        ticket=manifest['tickets'][mode]; token=manifest['token']; old=probe['modes'][mode][token]
        previous,=[item for item in old['approach']['issues'] if item['elapsed_us']==ticket['elapsed_us']]
        scenes=[]; arms={}; reference_keys=[]; common_index=None
        for arm in ARMS:
            receipt=study.read(root/f'{mode}_{arm}.json'); scene,metrics,path=history_and_scores(root,mode,arm,manifest); scenes.append(scene)
            study.require(receipt['history_sha256']==file_hash(path) and receipt['metrics']==metrics and receipt['source_sha256']==manifest['source_sha256'],
                          'Unverified official run')
            diag=scene.planner.stats['one_command_fork']; issued=diag['issue']; index=issued['index']; samples=scene.simulation_history.data
            study.require(common_index in (None,index) and issued['entry_key']==ticket['entry_key'] and index>0,'Different branch position')
            common_index=index; reference_keys.append(issued['reference_key']); start=issued['absolute_us']; after=samples[index:]
            times=[sample.ego_state.time_us for sample in after]; stations=diag['stations']
            study.require([pair[0] for pair in stations]==times and times[0]==start and after[0].trajectory.start_time.time_us==start,'Bad station series')
            next_index=next(offset for offset,sample in enumerate(after[1:],1) if sample.trajectory.start_time.time_us==sample.ego_state.time_us)
            study.require(next_index==2 and all(sample.trajectory.start_time.time_us==start for sample in after[:next_index]),'Unexpected command lifetime')
            next_us=times[next_index];actions=action_table(scene);next_action=actions[next_us]
            motion=measured_advances(times,[pair[1] for pair in stations],[(sample.ego_state.center.x,sample.ego_state.center.y) for sample in after],next_us-start)
            expected_clearance=(previous['incumbent_padded_clearance']['actuator'] if arm=='sham' else previous['earlier']['sweep']['paths']['actuator']['padded_clearance'])
            directory=next((root/'exp'/f'{mode}_{arm}').glob('*/*/runner_report.parquet')).parent
            corners=pd.read_parquet(directory/'metrics/corners_in_drivable_area.parquet'); study.require(corners.scenario_name.tolist()==[token],'Wrong official corner history')
            flags=np.asarray(corners.time_series_values.iloc[0]); clocks=np.asarray(corners.time_series_timestamps.iloc[0]);
            study.require(np.array_equal(clocks,[sample.ego_state.time_us for sample in samples]) and flags.shape==clocks.shape and np.isin(flags,[0,1]).all(),'Invalid official corners')
            progress=pd.read_parquet(directory/'metrics/ego_progress_along_expert_route.parquet')
            study.require(progress.scenario_name.tolist()==[token] and progress.planner_name.tolist()==[scene.planner.name()],'Wrong official expert-route row')
            raw_progress=dict(ego_m=float(progress.ego_total_progress_along_route_stat_value.iloc[0]),
                              expert_m=float(progress.expert_total_progress_along_route_stat_value.iloc[0]),
                              normalized=float(progress.ego_expert_progress_along_route_ratio_stat_value.iloc[0]))
            study.require(np.isfinite(list(raw_progress.values())).all() and raw_progress['normalized']==metrics['progress'],'Expert-route metrics disagree')
            if arm=='sham':
                source=parent/ticket['archive_history']; study.require(receipt['archive_parity'] and file_hash(source)==ticket['history_sha256'] and
                    study.command_digest(scene)==study.command_digest(SimulationLog.load_data(source)),'Sham parity failed')
                for key in metrics: study.require(abs(metrics[key]-ticket['original_metrics'][key])<=1e-10,'Sham score differs')
            arms[arm]=dict(metrics=metrics,score_100=100*metrics['score'],history_sha256=receipt['history_sha256'],issue=issued,
                           external_substitutions=diag['substitutions'],frames=len(samples),next_replan_us=next_us-start,
                           next_ordinary_choice={key:next_action[key] for key in ('kind','fraction','offset_m','brake')},
                           later_adoptions=sum(action['kind']=='proposal' for stamp,action in actions.items() if stamp>start),
                           motion=motion,road_first_2s=road_window(scene,index,expected_clearance),
                           official_expert_route=raw_progress,official_corner_outside_frames=int(np.count_nonzero(flags[index:]==0)),
                           sham_matches_archived=receipt['archive_parity'])
        study.require(len(set(reference_keys))==1,'Arms measured station on different references')
        histories=[scene.simulation_history.data for scene in scenes]; first,coarser,prefix_error=first_command(histories)
        study.require(first==coarser==common_index and prefix_error<=1e-8,'Histories diverged before or after registered treatment')
        at_issue=crossed_tick([history[first] for history in histories],[history[first+1] for history in histories],
                              scenes[0].planner._forecast_tracker,scenes[0].planner._forecast_model)
        sham,fork=(arms[arm] for arm in ARMS)
        study.require(sham['next_replan_us']==fork['next_replan_us'] and sham['road_first_2s']['map_tile']==fork['road_first_2s']['map_tile'],
                      'Different replan clocks or local map crops')
        forecast=fork['issue']['forecast_progress_m']-sham['issue']['forecast_progress_m']
        differences={label:{key:fork['motion'][label][key]-sham['motion'][label][key] for key in ('route_advance_m','center_travel_m')} for label in sham['motion']}
        traffic=traffic_difference(histories,first)
        study.require(mode!='nr' or traffic['different_frames']==0,'Non-reactive observations unexpectedly changed')
        output['modes'][mode]=dict(arms=arms,frame=first,prefix_max_error=prefix_error,issued_tick=at_issue,
                                   traffic_change=traffic,delta=dict(forecast_advance_m=forecast,motion=differences,
                                   realized_fraction_of_forecast=differences['two_seconds']['route_advance_m']/forecast,
                                   official_ego_expert_route_m=fork['official_expert_route']['ego_m']-sham['official_expert_route']['ego_m'],
                                   score_points=fork['score_100']-sham['score_100'],official_normalized_progress=fork['metrics']['progress']-sham['metrics']['progress']))
        print(mode,'measured motion changes',differences,'score change',output['modes'][mode]['delta']['score_points'],flush=True)
    study.save(destination,output)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',required=True,type=Path)
    commands=parser.add_subparsers(dest='operation',required=True)
    prep=commands.add_parser('freeze'); prep.add_argument('--parent',required=True,type=Path); prep.add_argument('--approach',required=True,type=Path)
    run=commands.add_parser('run'); run.add_argument('mode',choices=study.MODES); run.add_argument('arms',choices=ARMS,nargs='+')
    analyze=commands.add_parser('compare'); analyze.add_argument('--approach',required=True,type=Path); analyze.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(); root=args.root.resolve()
    if args.operation=='freeze':
        freeze(root,args.parent,args.approach)
    elif args.operation=='compare':
        compare(root,args.approach,args.out)
    else:
        for arm in args.arms:
            run_arm(root,args.mode,arm)


if __name__=='__main__':
    main()