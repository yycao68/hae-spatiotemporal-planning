"""Paired path, speed and joint proposal study on fresh nuPlan training drives."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db
from nuplan.planning.simulation.simulation_log import SimulationLog

from nuplan_official.footprint_trial_planner import (
    COMPACT_ROAD, COMPACT_TRAFFIC, MATCHED_PROPOSALS, MIN_CLEARANCE_M, MIN_GAIN_M, MIN_PROGRESS_RATIO,
    RETURN_SPAN_M, guarded_proposals)
from nuplan_official.proposal_window import Window


SIM = Path(__file__).resolve().parents[1]
TYPES = ('waiting_for_pedestrian_to_cross', 'changing_lane', 'starting_right_turn', 'starting_left_turn',
         'high_lateral_acceleration', 'near_multiple_vehicles', 'starting_straight_traffic_light_intersection_traversal')
MODES = {'nr': 'closed_loop_nonreactive_agents', 'r': 'closed_loop_reactive_agents'}
ARMS = {'control': 'hae_planner', 'pdm': 'pdm_closed_planner', 'proposal_shadow': 'footprint_trial_planner',
        **dict.fromkeys(MATCHED_PROPOSALS, 'footprint_trial_planner')}
FOLLOWUP_ARMS = {'control': 'hae_planner', 'pdm': 'pdm_closed_planner',
         **dict.fromkeys(('guarded_shadow','joint_cached','compact_guarded'), 'footprint_trial_planner')}
RETURN_ARMS = {'control':'hae_planner','pdm':'pdm_closed_planner',
               'return_shadow':'footprint_trial_planner','return_guarded':'footprint_trial_planner'}
RELEASE_ARMS = {'control':'hae_planner','pdm':'pdm_closed_planner',
                **dict.fromkeys(('release_shadow','return_guarded','release_guarded'),'footprint_trial_planner')}
PLANNERS = {**ARMS, **FOLLOWUP_ARMS, **RETURN_ARMS, **RELEASE_ARMS}
SHADOWS = ('proposal_shadow','guarded_shadow','return_shadow','release_shadow')
METRICS = {'score':'score', 'road':'drivable_area_compliance', 'progress':'ego_progress_along_expert_route',
           'making':'ego_is_making_progress', 'ttc':'time_to_collision_within_bound', 'comfort':'ego_is_comfortable',
           'speed':'speed_limit_compliance', 'direction':'driving_direction_compliance'}
MATCH = ('job_name','seed','worker','observation','scenario_filter','scenario_builder','simulation_metric',
         'metric_aggregator','simulation_time_controller')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def save(path, record):
    encoded = json.dumps(record, indent=2, allow_nan=False) + '\n'
    with path.open('x') as stream:
        stream.write(encoded)


def order(value):
    return hashlib.sha256(('sg-proposals-v1:'+value).encode()).hexdigest()


def drive(log):
    match = re.fullmatch(r'(.+_veh-\d+)_\d+_\d+', log)
    require(match is not None, 'Unknown segmented log name: '+log)
    return match[1]


def previous_drives(cohorts):
    excluded = set()
    for path in cohorts:
        cohort = read(path)
        cases = cohort['cases']
        require(cases and all(case['drive'] == drive(case['log']) for case in cases.values()),
                'Invalid parent drive in prior cohort')
        excluded.update(case['drive'] for case in cases.values())
        excluded.update(cohort['excluded_drives'])
    return excluded


def db_folder(root):
    return root/'data/nuplan-v1.1/trainval'


def reserve_record(root):
    return db_folder(root).resolve().parents[2]/'reserve_authorization.json'


def claim_reserve(root, manifest, winner):
    marker = reserve_record(root)
    claim = dict(study=root.resolve().name,cohort_sha256=manifest['cohort_sha256'],
                 source_sha256=manifest['source_sha256'],selected_on_development=winner)
    try:
        save(marker,claim)
    except FileExistsError:
        require(read(marker)==claim,'Reserve already assigned to a different frozen policy or run')


def prepare(args):
    root = args.root
    require(not root.exists() or not any(root.iterdir()), 'Use a new empty run directory')
    require(args.archive.name=='nuplan-v1.1_train_singapore.zip', 'Expected the Singapore training archive')
    splits = yaml.safe_load(args.splitter.read_text())['log_splits']
    val, previous = (read(path)['cases'] for path in (args.val14,args.previous))
    require(len(val)==1118 and len(previous)==55, 'Missing Val14 or previous pilot manifest')
    mini = {item.stem for item in args.mini.glob('*.db')}
    interplan = {item.stem for item in args.interplan.glob('*.db')}
    require(len(mini)>=64 and len(interplan)>=8, 'Missing prior mini or interPlan logs')
    excluded = {item['log'] for item in (*val.values(),*previous.values())} | mini | interplan
    forbidden = {drive(name) for name in excluded} | previous_drives(args.exclude_cohort)
    train = set(splits['train']) - set(splits['val']) - set(splits['test'])
    cases, used, counts = {}, set(), Counter()
    folder = db_folder(root); folder.mkdir(parents=True,exist_ok=False)
    with ZipFile(args.archive) as archive, tempfile.TemporaryDirectory(dir=root) as scratch:
        files = [item for item in archive.infolist() if item.filename.endswith('.db') and
                 Path(item.filename).stem in train and drive(Path(item.filename).stem) not in forbidden]
        inspected = 0
        for member in sorted(files,key=lambda item:order(Path(item.filename).stem)):
            name = Path(member.filename).stem
            if drive(name) in used:
                continue
            require(shutil.disk_usage(root).free > member.file_size + 8*2**30, 'Insufficient space to stage next DB')
            temporary = Path(scratch)/'selection.db'; inspected += 1
            with archive.open(member) as source, temporary.open('wb') as target:
                shutil.copyfileobj(source,target,1024*1024)
            require(temporary.stat().st_size==member.file_size, 'Partial database')
            with sqlite3.connect(temporary.as_uri()+'?mode=ro', uri=True) as db:
                require(db.execute('SELECT logfile, map_version FROM log').fetchall()==[(name,'sg-one-north')], 'Wrong DB identity')
                start,end = db.execute('SELECT min(timestamp), max(timestamp) FROM lidar_pc').fetchone()
                routes = {row[0] for row in db.execute('SELECT p.token FROM lidar_pc p JOIN scene s ON p.scene_token=s.token WHERE length(trim(s.roadblock_ids))>0')}
            rows = [row for row in get_scenarios_from_db(str(temporary),None,list(TYPES),['sg-one-north'],False)
                    if start+10_000_000 <= row['timestamp'] <= end-22_000_000 and row['token'] in routes
                    and counts[row['scenario_type']]<6 and row['token'].hex() not in val and row['token'].hex() not in previous]
            if not rows:
                continue
            row = min(rows,key=lambda item:(counts[item['scenario_type']], TYPES.index(item['scenario_type']), order(item['token'].hex())))
            token, kind = row['token'].hex(),row['scenario_type']
            require(token not in cases, 'Duplicate scenario token')
            with sqlite3.connect(temporary.as_uri()+'?mode=ro',uri=True) as db:
                require(db.execute('PRAGMA quick_check').fetchall()==[('ok',)],'Database integrity check failed')
            cases[token] = dict(log=name, drive=drive(name), type=kind, split='development' if counts[kind]<4 else 'reserve',
                                timestamp=row['timestamp'], crc32=member.CRC, bytes=member.file_size)
            temporary.replace(folder/(name+'.db')); used.add(drive(name)); counts[kind]+=1
            if len(cases)%7==0:
                print('Selected',len(cases),'distinct drives after inspecting',inspected,'DBs',flush=True)
            if len(cases)==6*len(TYPES):
                break
    require(used.isdisjoint(forbidden) and (counts==Counter(dict.fromkeys(TYPES,6)) or (args.allow_short and min(counts.values())>=4)),
            f'Incomplete or overlapping cohort: {counts}')
    save(root/'cohort.json', dict(cases=dict(sorted(cases.items())), source_archive=args.archive.name, scenario_types=TYPES,
         selection='Label only, sg-proposals-v1 SHA256 log/token order, least filled type first; one case per parent drive, first four per type development, next two reserve. Official train membership, valid goals/routes and history/future padding.',
         scanned=inspected, excluded_drives=sorted(forbidden), digest_splitter=hashlib.sha256(args.splitter.read_bytes()).hexdigest(),
         excluded_cohort_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in args.exclude_cohort],
         gates='In both modes: positive mean CLS, >=1 road rescue or fewer at-fault cases, no newly failing road or making-progress cases, no case with increased at-fault events, no mean progress loss (1e-10 numerical tolerance), no internal errors. Flag and reject p99 above max(200 ms, control p99). Common-state shadow must be neutral and all candidates accounted for. Choose highest mean two-mode gain among passing arms; test once on reserve, never reselect.'))
    print('Frozen label-only cohort:',counts,'; Val14, mini, prior pilot and interPlan parent-drive overlap: 0',flush=True)


def sources(directory):
    return sorted(item for item in directory.rglob('*') if item.is_file() and item.suffix in ('.py','.sh','.yaml','.yml'))


def source_digest(directory):
    digest = hashlib.sha256()
    for path in sources(directory):
        digest.update(path.relative_to(directory).as_posix().encode()+b'\0'+path.read_bytes())
    return digest.hexdigest()


def followup_cohort(root, prior):
    prior = prior.resolve()
    require(root != prior and (not root.exists() or not any(root.iterdir())), 'Use a fresh follow-up directory')
    require(not reserve_record(prior).exists(), 'Reserve already used in this cohort; select new drives')
    manifest = read(prior/'manifest.json'); result = read(prior/'development_comparison.json')
    require(result['decision']=='keep_default_reserve_locked' and result['winner'] is None and
            manifest['source_sha256']==result['source_sha256']==source_digest(prior/'source/sim') and
            hashlib.sha256((prior/'cohort.json').read_bytes()).hexdigest()==result['cohort_sha256']==manifest['cohort_sha256']
            and not list((prior/'exp').glob('reserve*')), 'Prior study or reserve gate mismatch')
    db_folder(root).parent.mkdir(parents=True,exist_ok=False)
    db_folder(root).symlink_to(db_folder(prior).resolve(),target_is_directory=True)
    shutil.copyfile(prior/'cohort.json',root/'cohort.json')
    return str(prior)


def freeze(root, *, prior=None, return_room=False, release=False):
    require(not return_room or (prior is not None and read(prior/'manifest.json').get('phase') in ('compact',None)
            and 'compact_guarded' in read(prior/'manifest.json')['arms']), 'Return screen requires a completed compact study')
    phase = 'return' if return_room else ('compact' if prior is not None else 'matched')
    predecessor = followup_cohort(root, prior) if prior is not None else None
    cohort=read(root/'cohort.json'); cases=cohort['cases']; target=root/'source/sim'
    if release:
        require(not prior and not return_room and cohort.get('excluded_cohort_sha256') and not reserve_record(root).exists(),
                'Release study requires a fresh cohort with prior parent drives excluded')
        phase = 'release'
    require(len({case['drive'] for case in cases.values()})==len(cases)==42 and not
            ({case['drive'] for case in cases.values()} & set(cohort['excluded_drives'])), 'Overlapping drives')
    for subset,quota in [('development',4),('reserve',2)]:
        require(Counter(entry['type'] for entry in cases.values() if entry['split']==subset)==Counter(dict.fromkeys(TYPES,quota)), 'Wrong quotas')
    require({path.stem for path in db_folder(root).glob('*.db')}=={case['log'] for case in cases.values()},'Wrong staged DB set')
    target.mkdir(parents=True,exist_ok=False)
    for source in sources(SIM):
        dest=target/source.relative_to(SIM); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dest)
    source_hash=source_digest(target); require(source_hash==source_digest(SIM),'Snapshot mismatch')
    parent=subprocess.check_output(['git','-C',str(SIM.parent),'rev-parse','HEAD'],text=True).strip()
    save(root/'manifest.json',dict(parent_commit=parent,source_sha256=source_hash,workers=4,seed=0,
         cohort_sha256=hashlib.sha256((root/'cohort.json').read_bytes()).hexdigest(),families=MATCHED_PROPOSALS,
         shadow='On baseline states with no actuation; one solver per family, identical horizon and forecast checks.',
         budget='Four proposal slots per warning, identical solver limits and forecast horizon; actual solve times need not be equal.',
         arms=list(RELEASE_ARMS if release else RETURN_ARMS if return_room else (FOLLOWUP_ARMS if predecessor else ARMS)),gates=cohort['gates'], prior_study=predecessor,
         phase=phase,return_span_m=RETURN_SPAN_M if return_room or release else None,
         compact_options={'road':COMPACT_ROAD,'traffic':COMPACT_TRAFFIC} if predecessor or release else None,
         followup_design=('Only release_guarded is eligible for reserve. Same two-second forecast, offsets, four slots, '
                          'eligibility and constraints as return_guarded. After 2 s at the original reduced target, linearly '
                          'restore nominal by 4 s. In addition to all default-control gates, on development require no lower '
                          'CLS or progress, no new road/no-progress or increased fault events versus return_guarded in both '
                          'modes, and strictly higher mean reactive progress. Descriptive only: two-second measured travel '
                          'after the comparator first transitions from a selected reduced target to an unmodified nominal plan.' if release else
                         'Exploratory follow-up to compact_guarded: with insufficient nominal projected forward span for a '
                          '0.35 m heading-neutral displacement and return, offer four zero-offset speed proposals only. '
                          'All prior gates and the same preselected reserve stay fixed.' if return_room else
                         ('Same development cases and untouched reserve, exploratory after prior outcomes. '
                          'Fit once per trajectory; joint_cached must match prior joint actions and scores. '
                          'compact_guarded compares smaller offsets and optional slowing for road risk, '
                          'same-corridor yielding for traffic conflict, no diversion for a positive traffic-only advisory.')
                         if predecessor else None)))
    print('Frozen experiment:',parent[:8],source_hash,flush=True)


def experiment_ids(root, group):
    cases=read(root/'cohort.json')['cases']; subset='development' if group=='smoke' else group
    ids=sorted(token for token,entry in cases.items() if entry['split']==subset)
    if group=='smoke':
        ids=sorted(next(token for token in ids if cases[token]['type']==kind) for kind in (TYPES[0],TYPES[2],TYPES[-1]))
    return ids


def run_arm(root, group, mode, arm):
    manifest=read(root/'manifest.json'); cases=read(root/'cohort.json')['cases']; ids=experiment_ids(root,group)
    require(SIM==root/'source/sim' and source_digest(SIM)==manifest['source_sha256'],'Run the frozen module, not a changing worktree')
    require(hashlib.sha256((root/'cohort.json').read_bytes()).hexdigest()==manifest['cohort_sha256'],'Cohort changed')
    require(arm in manifest['arms'], 'Arm not registered in this study')
    shadow = next(name for name in manifest['arms'] if name in SHADOWS)
    if group=='reserve':
        comparison=read(root/'development_comparison.json'); winner=comparison['winner']
        require(winner and comparison['decision']=='evaluate_locked_reserve' and comparison['source_sha256']==manifest['source_sha256']
                and arm in ('control','pdm',winner),'Reserve locked: no qualifying winner or incorrect arm')
        claim_reserve(root,manifest,winner)
    elif group=='development':
        smoke=read(root/f'smoke_nr_{shadow}.json')
        require(smoke['source_sha256']==manifest['source_sha256'] and smoke['totals']['checked']>0 and smoke['totals']['errors']==0,'Missing clean smoke')
    else:
        require(arm==shadow and mode=='nr','Unknown smoke arm')
    name=f'{group}_{mode}_{arm}'; log=root/(name+'.log')
    require(not (root/'exp'/name).exists() and shutil.disk_usage(root).free>6*2**30, 'Existing experiment or insufficient space')
    env=dict(os.environ,NUPLAN_PY=sys.executable,NUPLAN_EXP_ROOT=str(root),NUPLAN_DATA_ROOT=str(root/'data'),
             PROPOSAL_TRAIN_DBS=str(db_folder(root)),SPLIT='proposal_train',MPLBACKEND='Agg',MPLCONFIGDIR=str(root/'mpl'),
             PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',HYDRA_FULL_ERROR='1',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    command=[str(SIM/'nuplan_official/run_official.sh'),PLANNERS[arm],MODES[mode],name,'seed=0','worker=single_machine_thread_pool',
             'worker.use_process_pool=true','worker.max_workers=4','~main_callback.metric_summary_callback',
             'scenario_filter.scenario_tokens='+json.dumps(ids),'scenario_filter.scenario_types='+json.dumps(TYPES),
             'scenario_filter.log_names='+json.dumps(sorted(cases[token]['log'] for token in ids)),
             'scenario_filter.remove_invalid_goals=true','scenario_filter.timestamp_threshold_s=15']
    if arm not in ('control','pdm'):
        command.append('planner.footprint_trial_planner.mode='+arm)
    if arm=='pdm':
        command.append('~callback.simulation_log_callback')
    print('START',name,len(ids),flush=True)
    with log.open('x') as stream:
        code=subprocess.run(command,cwd=SIM.parent,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT).returncode
    text=log.read_text(errors='replace'); require(code==0,text[-3500:]); require(re.findall(r'Number of successful simulations:\s*(\d+)',text)==[str(len(ids))]
            and re.findall(r'Number of failed simulations:\s*(\d+)',text)==['0'], 'Wrong runner totals: '+name)
    result=collect(root,name,mode,arm,ids,cases); result.update(source_sha256=manifest['source_sha256'])
    save(root/(name+'.json'),result); print('VERIFIED',name,result['totals'],flush=True)


def proposal_counts(stats, arm):
    trial=stats.get('footprint_trial',{}); counters=Counter(); by_family={}; masks=Counter()
    if arm=='control':
        require(not trial,'Unexpected trial in control'); return counters,by_family,masks
    require(trial.get('mode')==arm and trial['warnings']==len(trial['decisions'])<=trial['checked']<=stats['cycles'], 'Invalid trial diagnostics')
    require(not trial['errors'],f"Forecast/selector error: {trial.get('first_error')}")
    counters.update({key:trial[key] for key in ('checked','warnings','adopted','errors')})
    counters['advisory_skips']=int(trial.get('advisory_skips',0))
    require(0<=counters['advisory_skips']<=counters['checked']-counters['warnings'], 'Invalid advisory count')
    scope = {'proposal_shadow':set(MATCHED_PROPOSALS), 'guarded_shadow':{'compact_guarded'}, 'release_shadow':{'return_guarded','release_guarded'},
             'return_shadow':{'return_guarded'}, 'joint_cached':{'proposal_joint'}}.get(arm,{arm})
    trace={step['t']:step for step in stats['trace']}; selected_count=0
    for decision in trial['decisions']:
        families=decision['families']; nominal=Window(**decision['nominal']); require(nominal.headroom<.30 and
            set(families)==scope, 'Incorrect warning or family scope')
        step=trace[decision['t']]; require(step['level']==0 and step['status']=='optimal' and not step['brake_intent'],'Non-nominal intervention')
        available_families=[]; any_rec=False
        for family,entry in families.items():
            totals=by_family.setdefault(family,Counter()); attempts=entry['attempts']
            expected=guarded_proposals(nominal,return_room=family!='compact_guarded') if family in ('compact_guarded','return_guarded','release_guarded') else MATCHED_PROPOSALS[family]
            require(expected and (not attempts or tuple((item['fraction'],item['offset']) for item in attempts)==expected), 'Budget or proposal identity mismatch')
            if family in ('return_guarded','release_guarded') and expected==MATCHED_PROPOSALS['proposal_speed']:
                totals['short_span_windows']+=1
            totals.update(windows=1,attempted=len(attempts),missing_corridor=int(not attempts)); available=[]; eligible=[]
            for idx,item in enumerate(attempts):
                if not item['solved']:
                    continue
                totals['solved']+=1; window=Window(**{key:item[key] for key in Window.__dataclass_fields__})
                require(np.isfinite([window.road,window.traffic,window.progress]).all() and item['status']=='optimal','Invalid candidate')
                usable=window.available(nominal,MIN_CLEARANCE_M,MIN_PROGRESS_RATIO)
                gains=usable and window.headroom >= nominal.headroom+MIN_GAIN_M
                require(usable==item['available'] and gains==item['eligible'],'Misreported availability')
                totals['road_rejects']+=int(not window.map_ok or window.road<MIN_CLEARANCE_M)
                totals['traffic_rejects']+=int(window.traffic<=0.)
                totals['step_rejects']+=int(not window.step_ok)
                totals['progress_rejects']+=int(window.progress<MIN_PROGRESS_RATIO*max(0.,nominal.progress))
                if usable: available.append(idx)
                if gains: eligible.append((idx,window))
            winner=max(eligible,key=lambda pair:(pair[1].progress,pair[1].headroom))[0] if eligible else None
            require(entry['recommended']==winner,'Selector did not choose the highest-progress eligible candidate')
            totals.update(available_candidates=len(available),available_windows=int(bool(available)),recommended_windows=int(winner is not None))
            if available: available_families.append(family)
            any_rec |= winner is not None
        selected=arm not in SHADOWS and any_rec; require(decision['selected']==selected,'Shadow actuation or missed adoption')
        masks['+'.join(sorted(available_families)) or 'none']+=1; selected_count+=int(selected)
    require(selected_count==trial['adopted'],'Adoption count differs from trace')
    return counters,by_family,masks


def command_digest(scene):
    digest=hashlib.sha256()
    for sample in scene.simulation_history.data:
        target=sample.trajectory
        states=[sample.ego_state,*target.get_sampled_trajectory()]
        digest.update(np.asarray([state.time_us for state in states],dtype='<i8').tobytes())
        values=np.asarray([[*state.rear_axle,state.dynamic_car_state.rear_axle_velocity_2d.x,
            state.dynamic_car_state.rear_axle_velocity_2d.y,state.dynamic_car_state.rear_axle_acceleration_2d.x,
            state.dynamic_car_state.rear_axle_acceleration_2d.y,state.tire_steering_angle] for state in states],dtype='<f8')
        require(np.isfinite(values).all(),'Nonfinite scored states')
        rounded=np.round(values,8); rounded[rounded==0.]=0.
        digest.update(rounded.tobytes()); digest.update(str(getattr(target,'brake_intent',None)).encode()+b'\0')
    return digest.hexdigest()


def release_motion(stats, history):
    samples = history.data
    clocks = np.array([sample.ego_state.time_us for sample in samples],dtype=np.int64)
    times = (clocks-clocks[0])*1e-6
    points = np.array([(sample.ego_state.center.x,sample.ego_state.center.y) for sample in samples])
    require(len(times)>1 and np.all(np.diff(times)>0.) and np.isfinite(points).all(),'Invalid measured release history')
    distance = np.r_[0.,np.linalg.norm(np.diff(points,axis=0),axis=1).cumsum()]
    decisions = {step['t']:step for step in stats['footprint_trial']['decisions'] if step['selected']}
    was_yield = False; released_at = None
    for step in stats['trace']:
        decision = decisions.get(step['t'])
        if (was_yield and decision is None and step['status']=='optimal' and step['level']==0 and not step['brake_intent']
                and step['t']+2. <= times[-1]):
            released_at = step['t']; break
        was_yield = False
        if decision:
            entry, = decision['families'].values()
            was_yield = entry['attempts'][entry['recommended']]['fraction'] < 1.
    return dict(times=times.tolist(),distance=distance.tolist(),released_at=released_at)


def release_comparison(old, new, old_totals, new_totals, mode, old_traces, new_traces):
    effect = paired_effect(old,new,old_totals,new_totals)
    checks = dict(nondecreasing_score=effect['delta_points']>=-1e-8,
                  progress=effect['progress_delta']>1e-10 if mode=='r' else effect['progress_delta']>=-1e-10,
                  no_new_road=not effect['new_road'],no_new_no_progress=not effect['new_no_progress'],
                  no_increased_fault_events=not effect['increased_fault_events'])
    windows = {}
    for token in old.index:
        before, after = (traces[token]['motion'] for traces in (old_traces,new_traces))
        stamp = before['released_at']
        if stamp is None:
            continue
        travel = []
        for series in (before,after):
            require(series['times'][0]<=stamp and stamp+2.<=series['times'][-1],'Unavailable paired time window')
            start,end = np.interp([stamp,stamp+2.],series['times'],series['distance'])
            travel.append(float(end-start))
        windows[token] = dict(t=stamp,return_m=travel[0],release_m=travel[1])
    return dict(delta_points=effect['delta_points'],paired_95=effect['paired_95'],progress_delta=effect['progress_delta'],
                gates=checks,qualifies=all(checks.values()),windows=windows,
                mean_travel_delta_m=float(np.mean([row['release_m']-row['return_m'] for row in windows.values()])) if windows else None)


def collect(root, name, mode, arm, ids, cases):
    report,=(root/'exp'/name).glob('*/*/runner_report.parquet'); directory=report.parent
    cfg=yaml.safe_load((directory/'code/hydra/config.yaml').read_text()); identity={'control':'HAENuPlanPlanner[hae]','pdm':'PDMClosedPlanner'}.get(arm,f'FootprintTrialPlanner[{arm}]')
    require(cfg['job_name']==MODES[mode] and set(cfg['planner'])=={PLANNERS[arm]} and cfg['seed']==0 and
            cfg['scenario_builder']['db_files']==str(db_folder(root)) and sorted(cfg['scenario_filter']['scenario_tokens'])==ids and
            sorted(cfg['scenario_filter']['log_names'])==sorted(cases[token]['log'] for token in ids) and cfg['worker']['max_workers']==4
            and cfg['worker']['use_process_pool'] is True and cfg['scenario_filter']['remove_invalid_goals'] and not cfg['scenario_filter']['shuffle'], 'Misconfigured arm')
    if arm not in ('control','pdm'): require(cfg['planner'][PLANNERS[arm]]['mode']==arm,'Wrong planner mode')
    tracker=cfg['ego_controller']['tracker']['_target_']; require(tracker==('nuplan.planning.simulation.controller.tracker.lqr.LQRTracker'
            if arm=='pdm' else 'nuplan_official.brake_intent.AEBReleaseTracker'), 'Wrong ego controller')
    runners=pd.read_parquet(report).set_index('scenario_name',verify_integrity=True).sort_index(); agg,=(directory/'aggregator_metric').glob('*.parquet'); data=pd.read_parquet(agg)
    scored=data[data.log_name.notna()].set_index('scenario',verify_integrity=True).sort_index(); counts=pd.read_parquet(directory/'metrics/no_ego_at_fault_collisions.parquet').set_index('scenario_name',verify_integrity=True).sort_index()
    require(list(runners.index)==list(scored.index)==list(counts.index)==ids and runners.succeeded.eq(True).fillna(False).all() and
            set(runners.planner_name)==set(scored.planner_name)==set(counts.planner_name)=={identity} and runners.log_name.equals(scored.log_name)
            and counts.log_name.equals(scored.log_name) and all((scored.at[token,'scenario_type'],scored.at[token,'log_name'])==
            (cases[token]['type'],cases[token]['log']) for token in ids),'Wrong, missing, failed or mismatched scenario')
    rows=scored[list(METRICS.values())].rename(columns={value:key for key,value in METRICS.items()}).copy()
    rows['faults']=counts.number_of_all_at_fault_collisions_stat_value; final,=data[data.scenario=='final_score'].itertuples()
    require(final.num_scenarios==len(ids) and final.planner_name==identity and abs(final.score-rows.score.mean())<1e-10
            and np.isfinite(rows.to_numpy(float)).all() and rows.road.isin([0,1]).all() and rows.making.isin([0,1]).all()
            and (rows.faults>=0).all() and (rows.faults%1==0).all(),'Invalid aggregate')
    tracing={}; times=[]; global_families={}; global_masks=Counter()
    for path in (directory/'simulation_log').glob('*/*/*/*/*.msgpack.xz'):
        scene=SimulationLog.load_data(path); token=scene.scenario.scenario_name
        require(arm!='pdm' and token in ids and token not in tracing and scene.planner.name()==identity
                and scene.scenario.log_name==cases[token]['log'], 'Wrong serialized planner or scenario')
        stats=scene.planner.stats; require(stats['cycles']==len(stats['trace'])==len(stats['callback_replan_ms']) and not stats.get('failures',0),'Planner failure or incomplete trace')
        counters,families,masks=proposal_counts(stats,arm); global_masks.update(masks)
        for family,values in families.items(): global_families.setdefault(family,Counter()).update(values)
        times.extend(stats['callback_replan_ms'])
        tracing[token]=dict(**{key:counters[key] for key in ('checked','warnings','adopted','errors','advisory_skips')},families=families,masks=masks)
        if arm in ('return_guarded','release_guarded') and read(root/'manifest.json').get('phase')=='release':
            tracing[token]['motion']=release_motion(stats,scene.simulation_history)
        if arm in ('control','joint_cached',*SHADOWS): tracing[token]['command_sha256']=command_digest(scene)
    require((not tracing if arm=='pdm' else set(tracing)==set(ids)), 'Missing/extra histories')
    if times: require(np.isfinite(times).all() and min(times)>=0,'Invalid callback times')
    totals=dict(n=len(ids),score_100=float(final.score)*100,road=int(rows.road.eq(0).sum()),fault_cases=int(rows.faults.gt(0).sum()),
        fault_events=int(rows.faults.sum()),progress=float(rows.progress.mean()),no_progress=int(rows.making.eq(0).sum()),
        ttc=float(rows.ttc.mean()),comfort=float(rows.comfort.mean()),callback_ms=np.percentile(times,[50,99]).tolist() if times else None,
        **{key:sum(item[key] for item in tracing.values()) for key in ('checked','warnings','adopted','errors','advisory_skips')})
    return dict(report=str(report.relative_to(root)),cases=rows.to_dict('index'),tracing=tracing,totals=totals,
                families=global_families,availability_masks=global_masks)


def paired_effect(base, new, baseline_totals, trial_totals):
    delta=100*(new.score-base.score)
    bootstrap=np.random.default_rng(20261202).integers(len(delta),size=(5000,len(delta)))
    ci=np.percentile(delta.to_numpy()[bootstrap].mean(axis=1),[2.5,97.5]).tolist()
    def tokens(mask):
        return base.index[mask].tolist()
    rescues=tokens(new.road>base.road); new_road=tokens(new.road<base.road)
    more_faults=tokens(new.faults>base.faults); new_stop=tokens(new.making<base.making)
    progress=float((new.progress-base.progress).mean()); gain=float(delta.mean())
    threshold=max(200.,baseline_totals['callback_ms'][1])
    checks=dict(positive_cls=gain>1e-8,road_or_fault_benefit=bool(rescues) or trial_totals['fault_cases']<baseline_totals['fault_cases'],
                no_new_road=not new_road,no_increased_fault_events=not more_faults,no_new_no_progress=not new_stop,
                nondecreasing_mean_progress=progress>=-1e-10,clean=baseline_totals['errors']==trial_totals['errors']==0,
                callback_budget=trial_totals['callback_ms'][1]<=threshold)
    return dict(delta_points=gain,paired_95=ci,progress_delta=progress,rescued_road=rescues,new_road=new_road,
                increased_fault_events=more_faults,new_no_progress=new_stop,wins_ties_losses=[len(tokens(delta>1e-7)),
                len(tokens(delta.abs()<=1e-7)),len(tokens(delta< -1e-7))],callback_limit_ms=threshold,gates=checks,
                qualifies=all(checks.values()))


def cache_parity(prior, mode, cached, control, ids):
    previous=read(prior/f'development_{mode}_proposal_joint.json'); base=read(prior/f'development_{mode}_control.json')
    require(previous['source_sha256']==base['source_sha256']==read(prior/'manifest.json')['source_sha256'], 'Predecessor source mismatch')
    require(previous['cases']==cached['cases'] and base['cases']==control['cases'], 'Follow-up differs from old scored trajectories')
    require(all(base['tracing'][token]['command_sha256']==control['tracing'][token]['command_sha256'] for token in ids), 'Baseline commands changed')
    directory=(prior/previous['report']).parent/'simulation_log'; checked=set()
    for path in directory.glob('*/*/*/*/*.msgpack.xz'):
        scene=SimulationLog.load_data(path); token=scene.scenario.scenario_name
        require(token in cached['tracing'] and token not in checked and scene.planner.name()=='FootprintTrialPlanner[proposal_joint]' and
                command_digest(scene)==cached['tracing'][token]['command_sha256'], 'Cache changed an issued trajectory: '+token)
        checked.add(token)
    require(checked==set(ids), 'Incomplete cache-only command check')
    return dict(paired_commands=len(checked),prior_joint_callback_ms=previous['totals']['callback_ms'],
                cached_joint_callback_ms=cached['totals']['callback_ms'])


def compare_group(root, group):
    manifest=read(root/'manifest.json'); cohort=read(root/'cohort.json'); ids=experiment_ids(root,group)
    require(len({cohort['cases'][token]['drive'] for token in ids})==len(ids),'Bootstrap unit must be one case per drive')
    require(source_digest(root/'source/sim')==manifest['source_sha256'] and
            hashlib.sha256((root/'cohort.json').read_bytes()).hexdigest()==manifest['cohort_sha256'],'Frozen inputs changed')
    winner=read(root/'development_comparison.json')['winner'] if group=='reserve' else None
    prior=manifest.get('prior_study'); shadow_name=next(name for name in manifest['arms'] if name in SHADOWS)
    active=tuple(name for name in manifest['arms'] if name not in ('control','pdm',shadow_name))
    require(group=='development' or winner in active,'No qualifying arm for reserve')
    labels=manifest['arms'] if group=='development' else ['control','pdm',winner]
    records={}; qualifying_scores=Counter(); qualifying=set(active) if group=='development' else {winner}
    for mode in MODES:
        raw={arm:read(root/f'{group}_{mode}_{arm}.json') for arm in labels}; frames={}; configs={}
        for arm,result in raw.items():
            name=f'{group}_{mode}_{arm}'
            require(result['source_sha256']==manifest['source_sha256'] and result['totals']['n']==len(ids) and
                    result['totals']['errors']==0 and sorted(result['cases'])==ids,f'{name}: invalid record')
            report=root/result['report']; directory=report.parent
            require(directory.parent.parent==root/'exp'/name and directory.parent.name==MODES[mode], 'Different trial directory')
            cfg=yaml.safe_load((directory/'code/hydra/config.yaml').read_text()); configs[arm]=cfg
            runners=pd.read_parquet(report).set_index('scenario_name',verify_integrity=True).sort_index()
            agg,=(directory/'aggregator_metric').glob('*.parquet'); data=pd.read_parquet(agg); scored=data[data.log_name.notna()].set_index('scenario',verify_integrity=True).sort_index()
            frame=pd.DataFrame.from_dict(result['cases'],orient='index').sort_index(); frames[arm]=frame
            require(runners.index.tolist()==scored.index.tolist()==ids and runners.succeeded.eq(True).fillna(False).all() and
                    runners.log_name.equals(scored.log_name),'Invalid scored/runner pairing')
            np.testing.assert_allclose(frame[list(METRICS)].to_numpy(),scored[list(METRICS.values())].to_numpy(),atol=1e-12,rtol=0)
            final,=data[data.scenario=='final_score'].itertuples()
            np.testing.assert_allclose([100*frame.score.mean(),100*final.score],result['totals']['score_100'],atol=1e-9,rtol=0)
            require(all(cfg[key]==configs['control'][key] for key in MATCH) and (arm=='pdm' or cfg['ego_controller']==configs['control']['ego_controller']), 'Unmatched experimental settings')
        base=frames['control']; totals={arm:result['totals'] for arm,result in raw.items()}; contrasts={}
        shadow_info={}
        if group=='development':
            shadow=raw[shadow_name]; require(frames[shadow_name].equals(base) and totals[shadow_name]['adopted']==0,'Non-neutral shadow scores')
            require(all(raw['control']['tracing'][token]['command_sha256']==shadow['tracing'][token]['command_sha256'] for token in ids), 'Shadow commands differed from control')
            masks=shadow['availability_masks']; warnings=shadow['totals']['warnings']; require(sum(masks.values())==warnings,'Missing shadow observations')
            families=shadow['families']; budgets=[(family.get('attempted',0),family.get('missing_corridor',0)) for family in families.values()]
            expected_families={'guarded_shadow':{'compact_guarded'},'return_shadow':{'return_guarded'},'proposal_shadow':set(MATCHED_PROPOSALS),
                               'release_shadow':{'return_guarded','release_guarded'}}[shadow_name]
            require(set(families)==expected_families and len(set(budgets))==1 and budgets[0][0]+4*budgets[0][1]==4*warnings, 'Unmatched shadow budgets')
            for name,counts in families.items():
                require(counts.get('available_windows',0)==sum(count for mask,count in masks.items() if name in mask.split('+')) and
                    0<=counts.get('recommended_windows',0)<=counts.get('available_windows',0)<=warnings,'Availability accounting mismatch')
            shadow_info=dict(paired_command_digests=len(ids),active_checks=totals[shadow_name]['checked'],warnings=warnings,
                             availability_masks=masks,families=families,overlapping_rejection_counts=True)
            if prior and 'joint_cached' in labels:
                shadow_info['cache_control']=cache_parity(Path(prior),mode,raw['joint_cached'],raw['control'],ids)
            elif prior:
                prior_base=read(Path(prior)/f'development_{mode}_control.json')
                require(prior_base['cases']==raw['control']['cases'] and all(prior_base['tracing'][token]['command_sha256']==
                        raw['control']['tracing'][token]['command_sha256'] for token in ids), 'Development control changed')
        for arm in labels:
            if arm not in active:
                continue
            frame=frames[arm]; contrast=paired_effect(base,frame,totals['control'],totals[arm]); contrasts[arm]=contrast
            require(all(raw[arm]['tracing'][token]['adopted']>0 for token in base.index[(frame.score-base.score).abs()>1e-7]), 'Unattributed score change')
            if not contrast['qualifies']: qualifying.discard(arm)
            qualifying_scores[arm]+=contrast['delta_points']/len(MODES)
        records[mode]=dict(arms=totals,contrasts=contrasts,common_state_shadow=shadow_info,
            cases={token:dict(type=cohort['cases'][token]['type'], drive=cohort['cases'][token]['drive'],
                              scores_100={arm:float(100*frame.at[token,'score']) for arm,frame in frames.items()}) for token in ids})
        if group=='development' and manifest.get('phase')=='release':
            comparison=release_comparison(frames['return_guarded'],frames['release_guarded'],totals['return_guarded'],totals['release_guarded'],
                                          mode,raw['return_guarded']['tracing'],raw['release_guarded']['tracing'])
            records[mode]['release_vs_return']=comparison
            qualifying.discard('return_guarded')
            if not comparison['qualifies']:
                qualifying.discard('release_guarded')
    chosen=max(sorted(qualifying),key=qualifying_scores.get) if qualifying else None
    output=dict(scope='Singapore training; one scenario per drive; case types deliberately balanced. Not Val14 or representative performance.',
                group=group,matching_previous_checkpoint=manifest['parent_commit'],source_sha256=manifest['source_sha256'],
                cohort_sha256=manifest['cohort_sha256'],selection=cohort['selection'],gates=cohort['gates'],n=len(ids),
                scored_simulations=len(ids)*len(labels)*len(MODES),smoke_excluded=3,paired_95='5000 paired drive resamples, seed 20261202; descriptive for this development sample.',
                outcomes=records,winner=chosen,decision=('keep_default_reserve_locked' if not chosen else 'evaluate_locked_reserve')
                if group=='development' else ('hold_for_external_validation' if chosen else 'keep_default'))
    save(root/(group+'_comparison.json'),output)
    for mode,result in records.items():
        for arm,effect in result['contrasts'].items():
            print(mode,arm,'gain',round(effect['delta_points'],4),'interval',np.round(effect['paired_95'],2).tolist(),
                  'new road/fault/no-progress',effect['new_road'],effect['increased_fault_events'],effect['new_no_progress'],
                  'failed gates',[name for name,passed in effect['gates'].items() if not passed])
    print(output['decision'],chosen,flush=True)


def export_followup(root, destination):
    manifest=read(root/'manifest.json'); previous=Path(manifest['prior_study']); first=read(previous/'manifest.json')
    require(manifest.get('phase')=='return' and 'compact_guarded' in first['arms'] and
        manifest['cohort_sha256']==first['cohort_sha256'],'Incorrect follow-up lineage')
    phases={}; smoke=0
    inputs = [('compact_development',previous,'development',first), ('return_development',root,'development',manifest),
              ('return_reserve',root,'reserve',manifest)]
    for label,folder,group,design in inputs:
        record=read(folder/(group+'_comparison.json'))
        source_ok=record['source_sha256']==design['source_sha256']==source_digest(folder/'source/sim')
        cohort_ok=record['cohort_sha256']==design['cohort_sha256']==hashlib.sha256((folder/'cohort.json').read_bytes()).hexdigest()
        require(source_ok and cohort_ok,'Archive differs from its frozen inputs')
        ids=set(experiment_ids(folder,group))
        require(record['n']==len(ids) and all(set(per_mode['cases'])==ids for per_mode in record['outcomes'].values()),'Incomplete archived comparisons')
        if group=='development':
            smoke+=len(experiment_ids(folder,'smoke'))
        phases[label]=dict(run=folder.name,source_sha256=record['source_sha256'],drives=len(ids),scored_simulations=record['scored_simulations'],
                           decision=record['decision'],winner=record['winner'],outcomes=record['outcomes'])
    selected=phases['return_development']['winner']
    require(selected=='return_guarded' and phases['return_development']['decision']=='evaluate_locked_reserve' and
        all(set(per_mode['arms'])=={'control','pdm',selected} for per_mode in phases['return_reserve']['outcomes'].values()),
        'Reserve was not restricted to the development winner and its controls')
    require(set(experiment_ids(root,'development')).isdisjoint(experiment_ids(root,'reserve')),'Data leakage')
    claim_reserve(root,manifest,selected)
    save(destination,dict(scope='Singapore training, seven balanced types. Two adaptively designed policies on the same 28 development drives; one frozen winner evaluated once on 14 separate reserve drives. Not a Val14 rerun.',
     checkpoint=manifest['parent_commit'],cohort_sha256=manifest['cohort_sha256'],gates=manifest['gates'],return_span_m=manifest['return_span_m'],
     comparison='All changes vs default HAE-Sync within traffic mode and cohort. Percentile intervals from 5000 paired drive resamples; exploratory with few drives.',
     scored_simulations=sum(phase['scored_simulations'] for phase in phases.values()),smoke_excluded=smoke,
     selected_on_development=selected,decision=phases['return_reserve']['decision'],reserve_consumed=True,stages=phases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    commands=parser.add_subparsers(dest='operation',required=True)
    prep=commands.add_parser('prepare')
    for argument in ('archive','splitter','val14','previous','mini','interplan'):
        prep.add_argument('--'+argument,type=Path,required=True)
    prep.add_argument('--allow-short',action='store_true',help='accept a type with 4 or 5 unused drives instead of 6 when the archive runs out')
    prep.add_argument('--exclude-cohort',type=Path,action='append',default=[],help='exclude every prior parent drive, including its reserve and inherited exclusions')
    freezing=commands.add_parser('freeze'); freezing.add_argument('--reuse-development',type=Path,metavar='PREVIOUS_RUN')
    freezing.add_argument('--return-room',action='store_true',help='register just the short-span guarded policy after the compact study')
    freezing.add_argument('--release',action='store_true',help='compare bounded yield targets on new independently selected drivers')
    simulate=commands.add_parser('run'); simulate.add_argument('group',choices=('development','reserve','smoke'))
    simulate.add_argument('mode',choices=MODES); simulate.add_argument('arms',choices=PLANNERS,nargs='+')
    compare=commands.add_parser('compare'); compare.add_argument('group',choices=('development','reserve'))
    publish=commands.add_parser('export-followup'); publish.add_argument('destination',type=Path)
    args=parser.parse_args(); args.root=args.root.resolve()
    if args.operation=='prepare':
        prepare(args)
    elif args.operation=='freeze':
        freeze(args.root,prior=args.reuse_development,return_room=args.return_room,release=args.release)
    elif args.operation=='run':
        for arm in args.arms:
            run_arm(args.root,args.group,args.mode,arm)
    elif args.operation=='compare':
        compare_group(args.root,args.group)
    elif args.operation=='export-followup':
        export_followup(args.root,args.destination)


if __name__=='__main__':
    main()