"""Non-actuating, measured-entry fit to the preceding guarded lane-change trajectory."""

import argparse
from copy import copy
import hashlib
from pathlib import Path
import shutil
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.simulation_log import SimulationLog
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from coupled_planner import (CoupledQP, DirectCoupledOSQP, ROLLOUT_TOL, STEER_MAX, STEER_RATE_MAX, corridor_satisfied,
                             first_step_steering_ok, make_qp, reach_max, set_centripetal, solve_footprint_consistent)
from scenarios import homotopy_builders
from nuplan_official import lane_change_replan_audit as lane_audit
from nuplan_official import offset_shadow_screen as screen
from nuplan_official.footprint_trial_planner import FootprintTrialPlanner, TURN_HORIZONS, yield_speed_profile
from nuplan_official.front_corner_warning import TICK_US, fixed_plan_tracker, forecasts_at_callback
from nuplan_official.proposal_study import MODES, read, require, save, source_digest
from nuplan_official.proposal_window import Window
from nuplan_official.release_sweep_audit import check_window, command_error, file_hash, path_intervals


def shifted_targets(model, entry, prior, age_us):
    step_us=round(model.dt*1e6); end_us=model.N*step_us
    require(step_us>0 and abs(model.dt-step_us*1e-6)<1e-12 and isinstance(age_us,(int,np.integer)) and
            0<age_us<end_us,'Invalid predecessor age or planning clock')
    entry=np.asarray(entry,float); prior=np.asarray(prior,float)
    require(entry.shape==(6,) and prior.shape==(model.N,6) and np.isfinite(entry).all() and np.isfinite(prior).all(),
            'Invalid predecessor knot states')
    knots=np.vstack([entry,prior]); controls=np.diff(knots[:,[2,5]],axis=0)/model.dt
    for axis,offset in enumerate((0,3)):
        expected=knots[:-1,offset:offset+3]@model.A.T+controls[:,axis,None]*model.B.reshape(1,3)
        require(np.max(np.abs(expected-knots[1:,offset:offset+3]))<=1e-7,'Predecessor does not obey the recorded jerk dynamics')
    times=age_us+np.arange(model.N+1,dtype=np.int64)*step_us
    indices=np.minimum(times//step_us,model.N); delta=(times-indices*step_us)*1e-6
    reference=knots[indices].copy(); jerks=np.vstack([controls,np.zeros(2)])[indices]
    for axis,offset in enumerate((0,3)):
        speed=knots[indices,offset+1]; accel=knots[indices,offset+2]; jerk=jerks[:,axis]
        reference[:,offset]+=speed*delta+.5*accel*delta**2+jerk*delta**3/6.
        reference[:,offset+1]+=accel*delta+.5*jerk*delta**2
        reference[:,offset+2]+=jerk*delta
    return reference,np.diff(reference[:,[2,5]],axis=0)/model.dt,int(np.count_nonzero(times[1:]>end_us))


class PathFitQP(CoupledQP):
    """Stock constrained QP with only the linear tracking terms shifted to the prior path."""

    def __init__(self, model, lane_target, speed_cap, reference, jerks):
        super().__init__(model,profiled_tracking=True)
        self.speed_cap=np.array(speed_cap,dtype=float,copy=True); self.lane_target=float(lane_target)
        reference=np.asarray(reference,float); jerks=np.asarray(jerks,float)
        require(reference.shape==(model.N+1,6) and jerks.shape==(model.N,2) and self.speed_cap.shape==(model.N,) and
                np.isfinite(reference).all() and np.isfinite(jerks).all() and np.isfinite(self.speed_cap).all() and
                min(self.speed_cap)>=0. and np.isfinite(self.lane_target),'Invalid fit objective')
        self.fit_speed=np.clip(reference[1:,1],0.,self.speed_cap)
        lateral=reference[1:,3]; jerk_weight=.1
        correction=self._w_v*((self.fit_speed-self.speed_cap)@self.X[1,1:])+self._w_l*((lateral-self.lane_target)@self.X[3,1:])
        correction+=jerk_weight*cp.sum(cp.multiply(jerks.T,self.U))
        objective=cp.Minimize(self.prob.objective.expr-2.*correction)
        self.prob=cp.Problem(objective,self.prob.constraints); self.prob_exact=cp.Problem(objective,self.prob_exact.constraints)
        self.constant_change=float(self._w_v*np.sum(self.fit_speed**2-self.speed_cap**2)+self._w_l*np.sum(lateral**2-self.lane_target**2)
                                   +jerk_weight*np.sum(jerks**2))
        require(self.prob.is_dpp(),'Fit must preserve the parameterized QP')

    def _obj_const(self):
        return super()._obj_const()+self.constant_change

    def solve(self, x0_6, s_lb, s_ub, l_target, ref_v, *args, **kwargs):
        require(l_target==self.lane_target and np.array_equal(kwargs.get('speed_profile'),self.speed_cap),
                'Do not change the frozen fit targets')
        return super().solve(x0_6,s_lb,s_ub,l_target,ref_v,*args,**kwargs)


def freeze(root, screen_root, diagnosis):
    root,screen_root,diagnosis=(path.resolve() for path in (root,screen_root,diagnosis))
    manifest,source_hash=screen.verify_root(screen_root); parent=Path(manifest['parent']); audit=read(diagnosis); local=Path(__file__).parent
    require(not any(root.is_relative_to(path) or path.is_relative_to(root) for path in (screen_root,parent)) and
            (not root.exists() or not any(root.iterdir())),'Use a new empty run outside the archives')
    require(audit['token']==lane_audit.TARGET and audit['screen_manifest_sha256']==source_hash and
            audit['analysis_sha256']==file_hash(local/'lane_change_replan_audit.py') and audit['screen_source_sha256']==manifest['source_sha256'] and
            audit['cohort_sha256']==manifest['cohort_sha256'] and audit['base_sha256']==manifest['base_sha256'] and
            audit['alternative_commands_issued']==audit['new_scored_simulations']==0,'Wrong previous diagnosis')
    token=audit['token']; meta=manifest['cases'][token];require(meta['split']=='development' and meta['drive']==audit['drive'],'Wrong development drive')
    sites={}
    for mode in MODES:
        record=audit['modes'][mode]; groups=record['summary']['groups']; ticket=manifest['tickets'][mode][token]
        require(len(groups)==2 and record['history_sha256']==ticket['sha256'] and record['summary']['max_replay_error']==0.,'Wrong groups or history')
        sites[mode]=[]
        for label,group in zip(('early','late'),groups):
            loss,=group['first_losses']; event=record['coverage_switches'][str(loss['issue_us'])]; action=event['new_action']; last=event['previous_action']
            require(action['outcome']=='new_nominal_no_eligible_alternative' and action['status']=='optimal' and action['level']==0 and
                    not action['brake'] and action['eligible']==0 and action['solved']==len(action['attempts'])==4 and
                    last['kind']=='proposal' and not last['brake'] and last['level']==0 and
                    bool(event['previous_from_same_state']['map_ok'])==(label=='early'),'Unregistered continuation site')
            sites[mode].append(dict(label=label,elapsed_us=loss['issue_us'],previous_us=event['previous_elapsed_us'],
                                   fraction=last['fraction'],offset_m=last['offset_m'],original_held=event['previous_from_same_state'],
                                   original_nominal=event['new_from_same_state'],windows=group['windows']))
        require(len({site['elapsed_us'] for site in sites[mode]})==2,'Repeated site')
    require(sites['nr'][0]['elapsed_us']==sites['r'][0]['elapsed_us'] and sites['nr'][1]['elapsed_us']!=sites['r'][1]['elapsed_us'],
            'Expected one common early site and two distinct late sites')
    dest=root/'source/sim';shutil.copytree(screen_root/'source/sim',dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    require(source_digest(dest)==manifest['source_sha256'],'Incorrect frozen screen source')
    for name in ('lane_change_replan_audit.py','continuation_shadow.py'):
        target=dest/'nuplan_official'/name; require(not target.exists(),'Cannot replace frozen source');shutil.copy2(local/name,target)
    save(root/'manifest.json',dict(scope='One development lane change. Four mode/site comparisons, three distinct switch times, no actuation or new scores.',
         screen_root=str(screen_root),source_sha256=source_digest(dest),parent_screen_source_sha256=manifest['source_sha256'],
         screen_manifest_sha256=source_hash,cohort_sha256=manifest['cohort_sha256'],diagnosis_sha256=file_hash(diagnosis),token=token,case=meta,
         design='Fix the six-state initial knot to the measured Frenet state, not the stitched entry. Regenerate the current observation/signal view and rebuild the current topology and footprint corridor. Fit the previous selected Frenet trajectory on the new clock: lateral position, speed clipped to the current fraction/speed schedule, and predecessor jerk. Last state extended with zero jerk only as a soft target. Retain the stock jerk, speed, lateral and slack weights and every stock constraint. Fresh stock-objective control at the identical measured entry. No tuning or substitution.',
         decision='Record stock status, hard-corridor and first-step steering checks, exact measured world entry, all six original 2 s eligibility gates, and both rounded-map sensitivities. Separately screen measured-state LQR commanded steer rate, delivered tire angle and steer rate over 2 s against project limits. Candidate for further study only if stock acceptance, all original gates, actuator screen and both rounded map checks pass; no promotion or reserve authorization.',
         objective_weights=dict(speed=5.,lateral=4.,jerk=.1,soft_corridor=2000.),sites=sites))
    print('Frozen continuation contrast:',[(mode,[site['elapsed_us'] for site in rows]) for mode,rows in sites.items()],flush=True)


def view_from_entry(planner, call, previous, sample, past, entry):
    history=SimpleNamespace(ego_states=[row.ego_state for row in past],observations=[row.observation for row in past])
    current=SimpleNamespace(iteration=sample.iteration,history=history,traffic_light_data=sample.traffic_light_status)
    view=copy(call.view);view.ego_s,view.ego_v=map(float,entry[:2])
    view.agents=planner._agents(current,call.time,entry[0]); view.stops=planner._red_stops(current,entry[0])
    view.desired_speed=planner._v_des(sample.ego_state,current,entry[0]);view.allow_lane_change=planner._allow_lc(entry[0],view.desired_speed)
    view.home_lane,view.home_since=previous.view.home_lane,previous.view.home_since
    return view.view(entry[0],entry[3],call.time)


def corridor_for(view, entry, stamp, model, name):
    choices=[(lane,build) for lane,build in homotopy_builders(view,entry[0],stamp,model,ego_l=entry[3],rear=(entry[3],reach_max(entry[:3],model)))
             if build(None).name==name]
    require(len(choices)==1,'Current topology is absent or ambiguous')
    return choices[0]


def corridor_digest(homo):
    digest=hashlib.sha256(homo.name.encode())
    for key in ('s_lb','s_ub','s_lb_hard'):
        values=getattr(homo,key,None); digest.update(key.encode()+b'\0'+(b'none' if values is None else np.asarray(values,dtype='<f8').tobytes()))
    return digest.hexdigest()


def actuator_checks(sample, plan, tracker, model):
    preview=fixed_plan_tracker(tracker,plan); state=sample.ego_state; step=TimePoint(TICK_US)
    angles=[state.tire_steering_angle]; rates=[]; accel=[]
    for index,_ in enumerate(TURN_HORIZONS):
        current=SimulationIteration(state.time_point,sample.iteration.index+index)
        following=SimulationIteration(TimePoint(state.time_us+TICK_US),current.index+1)
        command=preview.track_trajectory(current,following,state,plan); rates.append(float(command.tire_steering_rate))
        accel.append(float(command.rear_axle_acceleration_2d.x));state=model.propagate_state(state,command,step); angles.append(float(state.tire_steering_angle))
    angle=float(np.max(np.abs(angles)));requested=float(np.max(np.abs(rates)));delivered=float(np.max(np.abs(np.diff(angles)))/(TICK_US*1e-6))
    require(np.isfinite([angle,requested,delivered,*accel]).all(),'Nonfinite controller request')
    return dict(angle_limit_rad=STEER_MAX,rate_limit_radps=STEER_RATE_MAX,max_angle_rad=angle,max_requested_rate_radps=requested,
                max_delivered_rate_radps=delivered,first_acceleration_request_mps2=accel[0],first_rate_request_radps=rates[0],
                passes=bool(angle<=STEER_MAX+1e-8 and max(requested,delivered)<=STEER_RATE_MAX+1e-8))


def solve_shadow(label, planner, view, call, site, sample, entry, target, builder, reference, jerks, cap, nominal, tracker, vehicle, tiles, cache, *, inspect_body=False):
    model=planner._model
    qp=PathFitQP(model,target,cap,reference,jerks) if label=='continuation' else CoupledQP(model,profiled_tracking=True)
    set_centripetal(SimpleNamespace(m=model,qp=qp),view,entry[:3]); age=site['elapsed_us']-site['previous_us']
    require(0<age<model.dt*2e6 and view.desired_speed>0. and cap[0]==site['fraction']*view.desired_speed,'Unexpected speed reference')
    _,states,status=solve_footprint_consistent(qp,builder,entry,target,float(cap[0]),speed_profile=cap)
    result=dict(status=str(status),solved=states is not None,stock_status_accepted=status=='optimal',native_eligible=False,screen_pass=False)
    if states is None: return result
    require(np.isfinite(states).all(),'Nonfinite accepted solve'); controls=qp.U.value
    residual=float(np.max(np.abs(states[:,1:]-(qp.A@states[:,:-1]+qp.B@controls))))
    anchor=float(np.max(np.abs(states[:,0]-entry))); actual_corridor=builder(states[3,1:]); corridor_ok=corridor_satisfied(qp,states,actual_corridor)
    steer_ok=first_step_steering_ok(states[:3,0],states[3:,0],states[:3,1],states[3:,1],model.dt)
    qp._set_bounds(qp._bounds_true)
    try: violation=max(float(np.max(row.violation())) for row in qp.prob.constraints)
    finally: qp._set_bounds(qp._bounds_tight)
    require(corridor_ok and steer_ok and residual<=1e-8 and anchor<=1e-8 and violation<=ROLLOUT_TOL,'Constraint or anchor mismatch')
    lon,lat=states[:3,1:].T.copy(),states[3:,1:].T.copy(); plan=planner._to_trajectory(sample.ego_state,lon,lat)
    forecast=lane_audit.at_issue(sample,plan,tracker,vehicle,tiles,cache,call.frame[0],nominal)
    require(max(forecast['reference_entry_error'].values())<=1e-10,'World command did not start at measured pose')
    wheel=actuator_checks(sample,plan,tracker,vehicle); native=status=='optimal' and all(forecast['relative_gates'].values())
    grid=all(all(value is True for value in path['grids'].values()) and path['crop_resolved'] for path in forecast['geometry'].values())
    count=int(round(TURN_HORIZONS[-1]*1e-6/model.dt)); delta=states[:,1:count+1].T-reference[1:count+1]
    result.update(forecast=forecast,actuator=wheel,native_eligible=bool(native),rounded_maps_pass=grid,screen_pass=bool(native and grid and wheel['passes']),
                  measured_entry_max_error=anchor,dynamics_max_residual=residual,max_true_row_violation=violation,corridor_ok=bool(corridor_ok),
                  first_step_steering_ok=bool(steer_ok),final_corridor_sha256=corridor_digest(actual_corridor),
                  predicted_first_state=states[:,1].tolist(),fit_first_2s=dict(station_rmse_m=float(np.sqrt(np.mean(delta[:,0]**2))),
                  speed_rmse_mps=float(np.sqrt(np.mean(delta[:,1]**2))),lateral_rmse_m=float(np.sqrt(np.mean(delta[:,3]**2))),
                  jerk_rmse_mps3=np.sqrt(np.mean((controls[:,:count].T-jerks[:count])**2,axis=0)).tolist()),
                  max_longitudinal_jerk_mps3=float(np.abs(controls[0]).max()),max_lateral_jerk_mps3=float(np.abs(controls[1]).max()))
    if inspect_body:
        source=SimpleNamespace(iteration=sample.iteration,ego_state=sample.ego_state,trajectory=plan)
        tracked=forecasts_at_callback(source,vehicle,tracker=tracker,horizons=TURN_HORIZONS,fit_once=True)
        bounds,surface=tiles.tile(tuple(forecast['map_tile'])); sweeps={}
        for kind in ('plan','actuator'):
            states_for_path=[sample.ego_state,*(tracked[stamp][kind] for stamp in TURN_HORIZONS)]
            detail=path_intervals(states_for_path,[0,*TURN_HORIZONS],surface,bounds,measure_clearance=True)
            require(bool(detail['first'])!=forecast['geometry'][kind]['covered'],'Different road verdict in physical-hull inspection')
            sweeps[kind]=dict(first=detail['first'],physical_hull_failed_ends_us=detail['physical_hull_failure_ends_us'],
                              measurable_physical_ends_us=detail['physical_positive_area_ends_us'],
                              peak_padded_outside_m2=max(detail['outside_padded_areas_m2'],default=0.),
                              peak_physical_outside_m2=max(detail['outside_physical_hull_areas_m2'],default=0.))
        result['sweeps']=sweeps
    return result


def site_record(site, scene, planner, calls, decisions, capacity, tracker, vehicle, tiles, cache, *, inspect_body=False):
    seq=scene.simulation_history.data; origin=seq[0].ego_state.time_us; stamp=site['elapsed_us']; old_stamp=site['previous_us']
    index,=[idx for idx,row in enumerate(seq) if row.ego_state.time_us==origin+stamp]
    sample=seq[index];past=seq[max(0,index+1-capacity):index+1];require(len(past)==capacity,'Need complete observed history before issue')
    before=[row for row in seq[:index] if row.trajectory.start_time.time_us==row.ego_state.time_us][-1]
    require(before.ego_state.time_us==origin+old_stamp and sample.trajectory.start_time.time_us==origin+stamp,'Not adjacent fresh commands')
    current,prior=calls[stamp],calls[old_stamp];slot=(site['fraction'],site['offset_m']);current_decision=decisions[stamp];prior_decision=decisions[old_stamp]
    bank=current_decision['families']['release_guarded'];previous_bank=prior_decision['families']['release_guarded']; winner=previous_bank['attempts'][previous_bank['recommended']]
    require((winner['fraction'],winner['offset'])==slot and slot in current.options and not current_decision['selected'] and bank['recommended'] is None
            and all(item['solved'] and not item['map_ok'] for item in bank['attempts']),'Unexpected precursor, authority or fallback')
    require(prior.frame[1]==current.frame[1] and np.array_equal(prior.frame[0].P,current.frame[0].P) and
            np.array_equal(prior.frame[0].s,current.frame[0].s) and np.array_equal(prior.frame[0].T,current.frame[0].T) and
            np.array_equal(prior.frame[2],current.frame[2]),'Previous Frenet frame cannot be reused')
    planner._ref,planner._sgn,planner._kappa=current.frame
    previous_states=prior.states[slot]; previous_command=planner._to_trajectory(before.ego_state,previous_states[:,:3],previous_states[:,3:])
    prev_error=command_error(previous_command,before.trajectory)
    nominal_command=planner._to_trajectory(sample.ego_state,current.nominal_states[:,:3],current.nominal_states[:,3:])
    nominal_error=command_error(nominal_command,sample.trajectory); nominal=Window(**current_decision['nominal'])
    held=lane_audit.at_issue(sample,before.trajectory,tracker,vehicle,tiles,cache,current.frame[0],nominal)
    issued=lane_audit.at_issue(sample,sample.trajectory,tracker,vehicle,tiles,cache,current.frame[0],nominal)
    require(held==site['original_held'] and issued==site['original_nominal'],'Previous diagnostic does not reproduce')
    stitched=np.r_[current.lon,current.lat]; measured=np.concatenate(planner._ego_sl(sample.ego_state)); model=planner._model
    repeat=view_from_entry(planner,current,prior,sample,past,stitched); _,old_build=corridor_for(current.view,stitched,current.time,model,current.homotopy)
    _,repeat_build=corridor_for(repeat,stitched,current.time,model,current.homotopy)
    require(repeat.desired_speed==current.view.desired_speed and repeat.allow_lane_change==current.view.allow_lane_change and
            all(corridor_digest(old_build(path))==corridor_digest(repeat_build(path)) for path in (None,current.states[slot][:,3])),
            'Fresh observed view does not reconstruct the archived corridor')
    view=view_from_entry(planner,current,prior,sample,past,measured); lane,build=corridor_for(view,measured,current.time,model,current.homotopy)
    cap=yield_speed_profile(model,view.desired_speed,slot[0]); reference,jerks,tail=shifted_targets(model,np.r_[prior.lon,prior.lat],previous_states,stamp-old_stamp)
    arms={label:solve_shadow(label,planner,view,current,site,sample,measured,lane+slot[1],build,reference,jerks,cap,nominal,tracker,vehicle,tiles,cache,inspect_body=inspect_body)
          for label in ('measured_stock','continuation')}
    return dict(site=site['label'],elapsed_us=stamp,previous_us=old_stamp,age_us=stamp-old_stamp,history_samples=len(past),
                source_command_error=prev_error,nominal_command_error=nominal_error,measured_entry=measured.tolist(),stitched_entry=stitched.tolist(),
                shifted_seed_entry=reference[0].tolist(),reference_target_knots_after_old_end=tail,tail_duration_us=stamp-old_stamp,
                capped_speed_targets=int(np.count_nonzero((reference[1:,1]>cap)|(reference[1:,1]<0.))),horizon_steps=model.N,step_s=model.dt,
                slot=list(slot),homotopy=current.homotopy,lane_target_m=lane+slot[1],measured_desired_speed_mps=view.desired_speed,
                measured_map_lane_change_allowed=bool(view.allow_lane_change),measured_view_obstacles=len(view.obstacles),
                base_measured_corridor_sha256=corridor_digest(build(None)),archived_nominal=issued,stale_predecessor=held,arms=arms)


def run_mode(root, mode):
    manifest=read(root/'manifest.json'); screen_root=Path(manifest['screen_root']); screen_manifest,screen_hash=screen.verify_root(screen_root)
    require(screen.study.SIM==root/'source/sim' and source_digest(root/'source/sim')==manifest['source_sha256'] and
            screen_hash==manifest['screen_manifest_sha256'] and screen_manifest['cohort_sha256']==manifest['cohort_sha256'] and
            manifest['case']==screen_manifest['cases'][manifest['token']] and manifest['case']['split']=='development','Wrong snapshot or drive')
    ticket=screen_manifest['tickets'][mode][manifest['token']];path=Path(screen_manifest['parent'])/ticket['path']; require(file_hash(path)==ticket['sha256'],'History hash mismatch')
    scene=SimulationLog.load_data(path); require(scene.planner.name()=='FootprintTrialPlanner[release_guarded]' and scene.scenario.scenario_name==manifest['token']
                                                and scene.scenario.log_name==manifest['case']['log'],'Wrong planner or history identity')
    planner,decisions,neutral=screen.replay_baseline(scene,ticket); calls={round(call.time*1e6):call for call in planner.probe_calls}
    rows=[site_record(site,scene,planner,calls,decisions,neutral['history_samples'],scene.planner._forecast_tracker,scene.planner._forecast_model,
                      lane_audit.MapTiles(scene.scenario.map_api),{}) for site in manifest['sites'][mode]]
    save(root/(mode+'.json'),dict(mode=mode,history_sha256=ticket['sha256'],manifest_sha256=file_hash(root/'manifest.json'),neutral=neutral,
                                  token=manifest['token'],alternative_commands_issued=0,sites=rows))
    for row in rows:
        print(mode,row['site'],row['elapsed_us'],[(name,arm['status'],arm['native_eligible'],arm['screen_pass'],arm.get('forecast',{}).get('relative_gates'))
                                                  for name,arm in row['arms'].items()],flush=True)


def direct_control(site, record, scene, planner, calls, decisions, capacity, tracker, vehicle, tiles, cache):
    seq=scene.simulation_history.data; origin=seq[0].ego_state.time_us; stamp=site['elapsed_us']; before=calls[site['previous_us']]
    index,=[idx for idx,row in enumerate(seq) if row.ego_state.time_us==origin+stamp]; sample=seq[index];past=seq[index+1-capacity:index+1]
    nominal=Window(**decisions[stamp]['nominal']); slot=tuple(record['slot']); results={}
    for label in ('stitched','measured'):
        shadow=FootprintTrialPlanner('release_guarded',tracker,vehicle); shadow._model,shadow._tiles=planner._model,tiles
        qp=make_qp(planner._model,profiled_tracking=True); require(isinstance(qp,DirectCoupledOSQP),'Need original direct solver')
        shadow._family_planners={'release_guarded':SimpleNamespace(m=planner._model,qp=qp)}; verified=0; max_error=0.; focal=None
        for elapsed,call in sorted(calls.items()):
            if elapsed>stamp: break
            shadow._ref,shadow._sgn,shadow._kappa=call.frame; entry=np.r_[call.lon,call.lat];view=call.view; same=True
            if label=='measured' and elapsed==stamp:
                planner._ref,planner._sgn,planner._kappa=call.frame
                entry=np.concatenate(planner._ego_sl(sample.ego_state))
                np.testing.assert_array_equal(entry,record['measured_entry']);view=view_from_entry(planner,call,before,sample,past,entry);same=False
                _,build=corridor_for(view,entry,call.time,planner._model,call.homotopy)
                require(corridor_digest(build(None))==record['base_measured_corridor_sha256'],'Mismatched measured-entry control')
            attempts=[]
            for fraction,offset,lon,lat in shadow._candidates(view,entry[:3],entry[3:],call.time,call.homotopy,family='release_guarded',attempts=attempts,options=call.options):
                key=(fraction,offset)
                if same:
                    error=float(np.max(np.abs(np.column_stack((lon,lat))-call.states[key]))); require(error<=1e-8,'Direct control warm history differs')
                    max_error=max(max_error,error); verified+=1
                if elapsed==stamp and key==slot:
                    plan=shadow._to_trajectory(sample.ego_state,lon,lat)
                    forecast=lane_audit.at_issue(sample,plan,tracker,vehicle,tiles,cache,call.frame[0],nominal)
                    require(first_step_steering_ok(entry[:3],entry[3:],lon[0],lat[0],planner._model.dt),'Invalid direct first-step steering')
                    focal=dict(status=attempts[-1]['status'],forecast=forecast,actuator=actuator_checks(sample,plan,tracker,vehicle),
                               native_eligible=all(forecast['relative_gates'].values()))
                    if same:
                        scored,=[item for item in decisions[stamp]['families']['release_guarded']['attempts'] if (item['fraction'],item['offset'])==slot]
                        lane_audit.verify_forecast(forecast,scored)
            if same:
                attrs=('fraction','offset','solved','status'); archived=decisions[elapsed]['families']['release_guarded']['attempts']
                require([[item[name] for name in attrs] for item in attempts]==[[item[name] for name in attrs] for item in archived],
                        'Direct control changed solver history or order')
        require(focal is not None,'Missing registered direct control'); results[label]=dict(**focal,verified_original_solutions=verified,max_control_error=max_error)
    return results


def export_results(root, diagnosis, destination):
    manifest=read(root/'manifest.json'); screen_root=Path(manifest['screen_root']); screen_manifest,screen_hash=screen.verify_root(screen_root)
    parent=Path(screen_manifest['parent']); digest=file_hash(root/'manifest.json'); token=manifest['token']
    require(not destination.exists() and not any(destination.resolve().is_relative_to(archive) for archive in (root,screen_root,parent)),
            'Publish a new report outside all frozen archives')
    require(screen.study.SIM==root/'source/sim' and source_digest(root/'source/sim')==manifest['source_sha256'] and
            screen_hash==manifest['screen_manifest_sha256'] and file_hash(diagnosis)==manifest['diagnosis_sha256'] and
            manifest['case']==screen_manifest['cases'][token] and manifest['case']['split']=='development','Changed source, scope or diagnosis')
    result={key:manifest[key] for key in ('token','case','source_sha256','screen_manifest_sha256','cohort_sha256','diagnosis_sha256',
                                          'parent_screen_source_sha256','scope','design','decision','objective_weights')}
    result.update(archive=root.name,manifest_sha256=digest,analysis_sha256=file_hash(Path(__file__)),new_scored_simulations=0,
                  alternative_commands_issued=0,unique_drives=1,distinct_site_times=3,
                  direct_control_definition='Post-hoc implementation check, no extra candidate: use the frozen direct OSQP generator with the stock objective. Start private solvers from the same original candidate history; compare the stitched archive entry and the measured entry. Both use the current observation/corridor. This is separate from the frozen fit comparison.',modes={})
    for mode in MODES:
        receipt=root/(mode+'.json'); data=read(receipt); ticket=screen_manifest['tickets'][mode][token]; archive=parent/ticket['path']
        require(data['manifest_sha256']==digest and data['mode']==mode and data['token']==token and data['alternative_commands_issued']==0 and
                data['history_sha256']==ticket['sha256']==file_hash(archive) and len(data['sites'])==len(manifest['sites'][mode]),'Invalid mode receipt')
        scene=SimulationLog.load_data(archive);planner,decisions,neutral=screen.replay_baseline(scene,ticket); require(data['neutral']==neutral,'Command parity changed')
        calls={round(call.time*1e6):call for call in planner.probe_calls}; rows=[]; tracker=scene.planner._forecast_tracker;vehicle=scene.planner._forecast_model
        for site,original in zip(manifest['sites'][mode],data['sites']):
            tiles=lane_audit.MapTiles(scene.scenario.map_api); cache={}
            row=site_record(site,scene,planner,calls,decisions,neutral['history_samples'],tracker,vehicle,tiles,cache,inspect_body=True)
            require(all(row[key]==value for key,value in original.items() if key!='arms'),'Rebuilt site differs from receipt')
            for label,arm in original['arms'].items():
                require(all(row['arms'][label][key]==value for key,value in arm.items()),'Primary result changed while inspecting geometry')
            row['direct_stock_controls']=direct_control(site,row,scene,planner,calls,decisions,neutral['history_samples'],tracker,vehicle,tiles,cache)
            rows.append(row)
        result['modes'][mode]=dict(receipt_sha256=file_hash(receipt),history_sha256=ticket['sha256'],original_parity=neutral,sites=rows)
    result['summary']=dict(mode_sites=4,distinct_times=3,passes={label:sum(row['arms'][label]['screen_pass'] for mode in result['modes'].values() for row in mode['sites'])
                          for label in ('measured_stock','continuation')},
                          fit_only_sites=[(mode,row['elapsed_us']) for mode,data in result['modes'].items() for row in data['sites']
                                          if row['arms']['continuation']['screen_pass'] and not row['arms']['measured_stock']['screen_pass']])
    save(destination,result)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',required=True,type=Path)
    commands=parser.add_subparsers(dest='operation',required=True)
    prep=commands.add_parser('freeze');prep.add_argument('--screen-root',required=True,type=Path);prep.add_argument('--diagnosis',required=True,type=Path)
    run=commands.add_parser('run');run.add_argument('mode',choices=MODES)
    publish=commands.add_parser('export'); publish.add_argument('--diagnosis',required=True,type=Path); publish.add_argument('--out',required=True,type=Path)
    args=parser.parse_args(); root=args.root.resolve()
    if args.operation=='freeze': freeze(root,args.screen_root,args.diagnosis)
    elif args.operation=='run': run_mode(root,args.mode)
    else: export_results(root,args.diagnosis,args.out)


if __name__=='__main__':
    main()