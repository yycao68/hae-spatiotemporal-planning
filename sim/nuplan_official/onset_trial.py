"""Matched positive-acceleration to slowdown trial, with a separate clear-road launch bench."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from planners import AEB_FIRST_JERK_MIN

from . import summarize
from .brake_intent import AEBReleaseTracker, BrakeIntentTrajectory, CREEP_V, forward_release_applicable, guarded_brake_request
from .front_corner_warning import ALIGN_TOL_US, controller_settings
from .hae_nuplan_planner import DT_PLAN
from .longitudinal_onset import (AEB_RELEASE_REQUEST, AIR_DENSITY, ARMS, CDA_M2, JERK, MASS_KG, MIN_ACCEL, MIN_SPEED,
    PREVIEW_US, ROLLING_COEFFICIENT, SPEED_DROP, TICK_US, WINDOW_US, SlowdownGate, bench_case,
    coast_request, command_at, longitudinal, onset_metrics, onset_request, plan_preview)
from .positive_comfort import MODES, compare, official_run, scored_outcomes, trial_inputs
from .road_departure_audit import read_history

TRACKER = 'nuplan_official.longitudinal_onset.OnsetTracker'
LQR = 'nuplan.planning.simulation.controller.tracker.lqr.LQRTracker'
AEB_TRACKER = f'{AEBReleaseTracker.__module__}.{AEBReleaseTracker.__name__}'
NAME = 'HAENuPlanPlanner[hae]'
END_TICK = WINDOW_US // TICK_US
MEASURES = ('time_or_window_s', 'peak_gain_mps', 'window_peak_gain_mps', 'peak_abs_jerk_mps3')


def historical_brake_intent(row):
    if 'brake_intent' in row:
        return row['brake_intent']
    if row['level'] == 4 and row['status'] == 'l4_minimum_risk_stop':
        return 'l4_stop'
    return 'aeb_active' if row['status'] == 'shared_budget_brake' else None


def controlled_grid():
    slowdown = [bench_case(speed, accel, target, arm) for speed in (5., 10., 20., 30.)
                for accel in (.5, 1., 2., 3.) for target in (None, AEB_RELEASE_REQUEST) for arm in ('ramp', 'direct')]
    launch = [bench_case(0., 0., target, arm, ticks=20) for target in (1., 2., 3.) for arm in ('ramp', 'direct')]
    return dict(slowdown=slowdown, launch=launch)


def first_onset(history):
    gate = SlowdownGate()
    for index, row in enumerate(history.data):
        state = row.ego_state
        speed, accel = longitudinal(state)
        preview = plan_preview(state, row.trajectory)
        onset, _ = gate.update(state.time_us, speed, accel, preview)
        if onset:
            return dict(frame=index, stamp_us=state.time_us, speed_mps=speed, accel_mps2=accel, preview_mps=preview,
                        rear_pose=list(state.rear_axle), steer_rad=state.tire_steering_angle)
    return None


def inspect_event(simulation, policy, setup):
    history = simulation.simulation_history
    entry = first_onset(history)
    if entry is None:
        return None
    start = entry['frame']
    rows = history.data[start:start + END_TICK + 1]
    states = [row.ego_state for row in rows]
    times = (np.array([state.time_us for state in states]) - states[0].time_us) * 1e-6
    if not np.all(np.abs(times * 1e6 - np.arange(len(times)) * TICK_US) <= ALIGN_TOL_US):
        raise ValueError('Unmatched follow-up times')
    vehicle = states[0].car_footprint.vehicle_parameters
    tracker = AEBReleaseTracker(vehicle=vehicle, **setup['tracker'])
    model = KinematicBicycleModel(vehicle, **setup['motion_model'])
    gate = SlowdownGate()
    gate.prior_slow = False
    commands, errors = [], []
    for row, following in zip(rows, rows[1:]):
        state = row.ego_state
        speed, accel = longitudinal(state)
        _, age = gate.update(state.time_us, speed, accel, plan_preview(state, row.trajectory))
        native = tracker.track_trajectory(row.iteration, following.iteration, state, row.trajectory)
        original = float(native.rear_axle_acceleration_2d.x)
        requested = onset_request(policy, original, speed, age)
        commands.append(dict(native=original, requested=requested, active=age is not None))
        tick = following.iteration.time_point - row.iteration.time_point
        predicted = model.propagate_state(state, command_at(state, requested, native.tire_steering_rate), tick)
        reference = following.ego_state
        errors.append(max(abs(value - expected) for value, expected in zip(
                          (*predicted.rear_axle, predicted.tire_steering_angle, *longitudinal(predicted)),
                          (*reference.rear_axle, reference.tire_steering_angle, *longitudinal(reference)))))
    if errors and (not np.isfinite(errors).all() or max(errors) > 1e-5):
        raise ValueError(f'Cannot reconstruct executed controller steps at {entry}: {max(errors)}')
    full_window = len(states) == END_TICK + 1
    metrics = onset_metrics(*zip(*(longitudinal(state) for state in states)), times=times) if full_window else None
    return dict(**entry, first_native_mps2=commands[0]['native'] if commands else None,
                commands=commands, changed_steps=sum(cmd['native'] - cmd['requested'] > 1e-8 for cmd in commands),
                max_replay_error=max(errors, default=0.), full_window=full_window, metrics=metrics)


def register(root, source_root, workers):
    records, emergencies, sources = {}, {}, {}
    inputs = None
    for mode in MODES:
        data, folder = summarize.load(f'corner_warn_{mode}', exp=source_root / 'exp')
        if data is None:
            raise ValueError('Need completed warning-only runs in both modes')
        run = Path(folder)
        cfg = yaml.safe_load((run / 'code/hydra/config.yaml').read_text())
        if cfg['planner']['corner_trial_planner']['mode'] != 'warn' or cfg['job_name'] != MODES[mode]:
            raise ValueError(f'{run}: not a matching unmodified warning-only arm')
        dataset = trial_inputs(run / 'runner_report.parquet')
        if inputs is not None and inputs != dataset:
            raise ValueError('Input cohorts or source versions differ')
        inputs = dataset
        scores = data[data.log_name.notna()].set_index('scenario', verify_integrity=True).sort_index()
        if scores.log_name.to_dict() != {key: meta['log'] for key, meta in dataset['scenarios'].items()}:
            raise ValueError('Scored cohort differs from registered log mapping')
        sources[mode], records[mode], emergencies[mode] = str(run.resolve()), {}, {}
        for index, (token, meta) in enumerate(scores.iterrows(), 1):
            sim = read_history(run, token, meta, NAME)
            if sim.planner.stats['corner_trial']['mode'] != 'warn' or sim.planner._qp_limits or sim.planner.stats.get('failures', 0):
                raise ValueError(f'{token}: unexpected source planner')
            emergency_replans = sum(bool(historical_brake_intent(row)) for row in sim.planner.stats['trace'])
            if emergency_replans:
                emergencies[mode][token] = dict(scenario_type=meta.scenario_type, brake_replans=emergency_replans)
            event = first_onset(sim.simulation_history)
            if event is not None:
                records[mode][token] = dict(**event, scenario_type=meta.scenario_type)
            if index % 20 == 0 or index == len(scores):
                print(f'SCREEN {mode}: {index}/{len(scores)}, {len(records[mode])} slowdowns, {len(emergencies[mode])} emergency cases', flush=True)
    design = dict(**inputs, source_root=str(source_root.resolve()), source_runs=sources, selected=records, workers=workers,
                  emergency_cases=emergencies, emergency_trackers={'stock': LQR, 'guard': AEB_TRACKER},
                  emergency_release_mps2=AEB_RELEASE_REQUEST, emergency_moving_speed_mps=CREEP_V,
                  emergency_rule='Fresh and cached callbacks follow the issued brake flag, not a velocity preview; retain stronger native '
                                 'braking. Outside the existing stop-hold region, while achieved acceleration is positive, cap the '
                                 'native command at -0.5. Once decelerating or near rest, cut positive drive only. Delegate reverse or '
                                 'imminent-stop control to the native tracker. Score all enrolled cases. Compare the first positive '
                                 'moving brake entry with a following sample only when paired entry timestamps and states agree.',
                  arms=list(ARMS), modes=MODES, onset=dict(preview_us=PREVIEW_US, drop_mps=SPEED_DROP,
                  min_speed_mps=MIN_SPEED, min_accel_mps2=MIN_ACCEL, window_us=WINDOW_US),
                  road_load=dict(mass_kg=MASS_KG, CdA_m2=CDA_M2, rho=AIR_DENSITY, Crr=ROLLING_COEFFICIENT, grade=0., wind=0.),
                  selection='First false-to-true slowdown on a newly issued plan; initially slowing does not count. '
                            'Case selection uses issue-time data, not subsequent response or collisions.',
                  response='Intervene only while entry acceleration remains positive, intent persists and age <1 s; '
                           'never weaken native braking. Peak gain to first nonpositive logged acceleration and over the full second; '
                           'report censoring, restricted onset time and max absolute executed jerk over the second. '
                           'Onset contrasts require identical onset timestamps, pose, velocity, acceleration, steering and preview '
                           'within 1e-4 of stock, a matching screening entry and ten follow-up ticks. All arms use the '
                           'same worker mode. Safety includes every selected scenario, even when onset data are not comparable.',
                  bench_command_jerk_mps3=JERK, bench_tick_us=TICK_US)
    root.mkdir(parents=True, exist_ok=False)
    (root / 'manifest.json').write_text(json.dumps(design, indent=1, allow_nan=False) + '\n')
    (root / 'bench.json').write_text(json.dumps(controlled_grid(), indent=1, allow_nan=False) + '\n')
    return design


def emergency_exposure(simulation, setup, guarded):
    samples = simulation.simulation_history.data
    origin = samples[0].ego_state.time_us
    trace = {origin + round(row['t'] * 1e6): row['brake_intent'] for row in simulation.planner.stats['trace']}
    vehicle = samples[0].ego_state.car_footprint.vehicle_parameters
    controller = LQRTracker(vehicle=vehicle, **setup['tracker'])
    model = KinematicBicycleModel(vehicle, **setup['motion_model'])
    ticks = []
    prior_active, first = False, None
    worst_error = 0.
    followup = []
    ordinary_steps = 0
    for index, (sample, following) in enumerate(zip(samples, samples[1:])):
        state, actual = sample.ego_state, following.ego_state
        plan = sample.trajectory
        issued = plan.start_time.time_us
        tag = plan.brake_intent if isinstance(plan, BrakeIntentTrajectory) else None
        if trace[issued] != tag or not issued <= state.time_us < actual.time_us <= plan.end_time.time_us:
            raise ValueError('Stale or inconsistent brake intent or callback time')
        tick = following.iteration.time_point - sample.iteration.time_point
        speed, accel = longitudinal(state)
        native = controller.track_trajectory(sample.iteration, following.iteration, state, plan)
        raw = float(native.rear_axle_acceleration_2d.x)
        requested = guarded_brake_request(raw, speed, accel, tick.time_s) if guarded and tag else raw
        forward_guard = forward_release_applicable(speed, accel, tick.time_s)
        if guarded and tag and ((forward_guard and requested > 0.) or requested > raw or (not forward_guard and requested != raw)):
            raise ValueError('Brake interlock requested propulsion or weakened native braking')
        predicted = model.propagate_state(state, command_at(state, requested, native.tire_steering_rate), tick)
        error = np.abs(np.array([*predicted.rear_axle, predicted.tire_steering_angle, *longitudinal(predicted)]) -
                       np.array([*actual.rear_axle, actual.tire_steering_angle, *longitudinal(actual)]))
        if not np.isfinite(error).all() or error.max() > 1e-5:
            raise ValueError(f'{simulation.scenario.token}: controller reconstruction failed at frame {index}: {error}')
        worst_error = max(worst_error, float(error.max()))
        if tag:
            delta_v = longitudinal(actual)[0] - speed
            ticks.append(dict(frame=index, stamp_us=state.time_us, tag=tag, fresh=issued == state.time_us,
                              forward_guard=forward_guard, speed=speed, accel=accel, native=raw, requested=requested, delta_v=delta_v))
            if not prior_active and speed > 0. and accel > 0. and first is None:
                first = dict(stamp_us=state.time_us, frame=index, speed_mps=speed, accel_mps2=accel, rear_pose=list(state.rear_axle),
                             steer_rad=state.tire_steering_angle, tag=tag, native=raw, requested=requested, first_gain_mps=delta_v)
                followup = [state]
            if first and index == first['frame'] + len(followup) - 1 and len(followup) <= END_TICK:
                followup.append(actual)
        else:
            ordinary_steps += 1
        prior_active = bool(tag)
    if first:
        times = (np.array([state.time_us for state in followup]) - first['stamp_us']) * 1e-6
        first['active_response'] = onset_metrics(*zip(*(longitudinal(state) for state in followup)), times=times)
    return dict(tagged=ticks, ordinary_steps=ordinary_steps, first_positive=first, max_replay_error=worst_error)


def emergency_summary(runs):
    stock, base = runs['stock']
    active, guard = runs['guard']
    result = dict(official=compare(stock, active), new_road=stock.index[stock.road.gt(active.road)].tolist(),
                  avoided_road=stock.index[stock.road.lt(active.road)].tolist())
    common = []
    for token in stock.index:
        left, right = base[token]['first_positive'], guard[token]['first_positive']
        if left is not None and right is not None and left['tag'] == right['tag'] and left['stamp_us'] == right['stamp_us']:
            fields = ('speed_mps', 'accel_mps2', 'steer_rad', 'native')
            if np.allclose([*(left[k] for k in fields), *left['rear_pose']], [*(right[k] for k in fields), *right['rear_pose']],
                           rtol=0., atol=1e-4):
                common.append(token)
    result['matched_positive_entries'] = common
    for arm, (score, events) in runs.items():
        ticks = [tick for event in events.values() for tick in event['tagged']]
        changed = [tick for tick in ticks if tick['native'] - tick['requested'] > 1e-8]
        paired = [events[token]['first_positive'] for token in common]
        result[arm] = dict(scenarios=len(score), with_tags=sum(bool(event['tagged']) for event in events.values()),
                           tagged_callbacks=len(ticks), cached_tagged=sum(not tick['fresh'] for tick in ticks),
                           untagged_callbacks=sum(event['ordinary_steps'] for event in events.values()),
                           forward_eligible=sum(tick['forward_guard'] for tick in ticks),
                           positive_native=sum(tick['forward_guard'] and tick['native'] > 0. for tick in ticks),
                           positive_sent=sum(tick['forward_guard'] and tick['requested'] > 0. for tick in ticks),
                           changed_callbacks=len(changed), changed_scenarios=sum(any(t['native'] - t['requested'] > 1e-8 for t in ev['tagged'])
                                                                               for ev in events.values()),
                           stronger_native=sum(tick['native'] < AEB_RELEASE_REQUEST for tick in ticks),
                           weakened_native=sum(tick['native'] < tick['requested'] for tick in ticks),
                           measured_rise_ticks=sum(tick['delta_v'] > 1e-6 for tick in ticks),
                           first_gain_mps=[row['first_gain_mps'] for row in paired],
                           at_fault_scenarios=int(score.fault.sum()), fault_events=int(score.fault_events.sum()),
                           road_failures=int(score.road.eq(0.).sum()), max_replay_error=max(ev['max_replay_error'] for ev in events.values()))
    return result


def run_emergency(root, design, mode, workers):
    cases = design['emergency_cases'][mode]
    if not cases:
        return dict(scenarios=0), {}
    cohort = {token: design['scenarios'][token] for token in cases}
    runs = {}
    source = yaml.safe_load((Path(design['source_runs'][mode]) / 'code/hydra/config.yaml').read_text())['ego_controller']
    for arm, target in design['emergency_trackers'].items():
        name = f'brake_{arm}_{mode}'
        # the guard arm sets the AEB tracker explicitly: run_official.sh uses it only with AEB_TRACKER=1
        overrides = [f'ego_controller.tracker._target_={LQR if arm == "stock" else AEB_TRACKER}']
        data, folder = official_run(root, name, 'hae_planner', mode, workers, overrides, sorted(cohort), progress_every=10)
        check_run_counts(root, name, len(cohort))
        cfg = yaml.safe_load((folder / 'code/hydra/config.yaml').read_text())
        planner, controller = cfg['planner']['hae_planner'], cfg['ego_controller']
        if (cfg['job_name'] != MODES[mode] or planner['variant'] != 'hae' or any(planner.get(k) is not None for k in
                ('comfort_a_max', 'comfort_a_min', 'comfort_j_max', 'comfort_ref_rise')) or controller['tracker']['_target_'] != target):
            raise ValueError(f'{name}: incorrect official brake configuration')
        check_worker(cfg, workers)
        setup = controller_settings(controller)
        controller['tracker']['_target_'] = source['tracker']['_target_']
        if controller != source:
            raise ValueError('The factory controller changed beyond the AEB interlock')
        scores = scored_outcomes(data, folder, cohort)
        meta = data[data.log_name.notna()].set_index('scenario', verify_integrity=True)
        events = {}
        for token in sorted(cohort):
            if meta.loc[token].scenario_type != cases[token]['scenario_type']:
                raise ValueError('Mismatched emergency scenario type')
            simulation = read_history(folder, token, meta.loc[token], NAME)
            events[token] = emergency_exposure(simulation, setup, arm == 'guard')
        runs[arm] = scores, events
        print(f'VERIFIED {name}: {len(events)} full emergency histories', flush=True)
    return emergency_summary(runs), {arm: dict(events=events, scores=scores.to_dict(orient='index')) for arm, (scores, events) in runs.items()}


def same_entry(left, right):
    if left is None or right is None or left['stamp_us'] != right['stamp_us']:
        return False
    keys = ('speed_mps', 'accel_mps2', 'preview_mps', 'steer_rad')
    return bool(np.allclose([*(left[key] for key in keys), *left['rear_pose']],
                            [*(right[key] for key in keys), *right['rear_pose']], rtol=0., atol=1e-4))


def check_worker(cfg, workers):
    worker = cfg['worker']
    if ((workers == 1 and 'sequential' not in worker['_target_'].lower()) or
            (workers > 1 and ('ray' not in worker['_target_'].lower() or worker['threads_per_node'] != workers))):
        raise ValueError('Worker layout differs from registration')


def check_run_counts(root, name, count):
    log = (root / f'{name}.log').read_text()
    for kind, expected in [('successful', count), ('failed', 0)]:
        if re.findall(rf'Number of {kind} simulations: (\d+)', log) != [str(expected)]:
            raise ValueError(f'{name}: failed or unverified simulation count')


def read_cell(data, folder, design, policy, mode):
    cfg = yaml.safe_load((folder / 'code/hydra/config.yaml').read_text())
    tracker = cfg['ego_controller']['tracker']
    planner = cfg['planner']['hae_planner']
    original = yaml.safe_load((Path(design['source_runs'][mode]) / 'code/hydra/config.yaml').read_text())['ego_controller']
    check_worker(cfg, design['workers'])
    if (cfg['job_name'] != MODES[mode] or tracker.get('onset_policy') != policy or tracker['_target_'] != TRACKER
            or planner['variant'] != 'hae' or any(planner[key] is not None for key in
            ('comfort_a_max', 'comfort_a_min', 'comfort_j_max', 'comfort_ref_rise'))):
        raise ValueError(f'{folder}: unexpected mode, policy or comfort parameters')
    del tracker['onset_policy']
    tracker['_target_'] = original['tracker']['_target_']
    if cfg['ego_controller'] != original:
        raise ValueError('The comparison controller differs from the original in more than the onset policy')
    setup = controller_settings(original)
    cohort = {token: design['scenarios'][token] for token in design['selected'][mode]}
    scores = scored_outcomes(data, folder, cohort)
    meta = data[data.log_name.notna()].set_index('scenario', verify_integrity=True)
    files = list(folder.glob('simulation_log/*/*/*/*/*.msgpack.xz'))
    if len(files) != len(cohort) or {file.parent.name for file in files} != set(cohort):
        raise ValueError('Saved simulation histories do not match selected cases')
    events = {}
    for token in scores.index:
        if meta.loc[token].scenario_type != design['selected'][mode][token]['scenario_type']:
            raise ValueError(f'{token}: scenario type mismatch')
        simulation = read_history(folder, token, meta.loc[token], NAME)
        if simulation.planner._qp_limits or simulation.planner.stats.get('failures', 0):
            raise ValueError(f'{token}: unexpected comfort limits or inner planner exception')
        events[token] = inspect_event(simulation, policy, setup)
    return scores, events


def paired_measure(control, active, groups):
    delta = np.asarray(active) - np.asarray(control)
    grouped = pd.Series(delta).groupby(groups, sort=True)
    sizes, sums = grouped.size().to_numpy(), grouped.sum().to_numpy()
    draws = np.random.default_rng(0).integers(len(sizes), size=(5000, len(sizes)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(mean_delta=float(delta.mean()), ci95=np.percentile(means, [2.5, 97.5]).tolist(),
                lower=int((delta < -1e-6).sum()), tied=int((np.abs(delta) <= 1e-6).sum()),
                higher=int((delta > 1e-6).sum()))


def summarize_mode(design, mode, runs):
    selection = design['selected'][mode]
    controlled, original = runs['stock']
    paired = [token for token, screen in selection.items() if same_entry(screen, original[token])
              and all(same_entry(original[token], events[token]) and events[token]['full_window'] for _, events in runs.values())]
    excluded = {token: {name: ('no onset' if events[token] is None else 'different entry' if not same_entry(screen, events[token])
                              else 'incomplete follow-up' if not events[token]['full_window'] else 'matched')
                        for name, (_, events) in runs.items()} for token, screen in selection.items() if token not in paired}
    groups = [design['scenarios'][token]['log'] for token in paired]
    first = [original[token]['first_native_mps2'] for token in paired]
    modes = dict(selected=len(selection), common_complete=len(paired), complete_logs=len(set(groups)),
                 common_ids=paired, excluded=excluded, native_positive=sum(value > 0. for value in first),
                 native_at_or_below_coast=sum(value <= coast_request(original[token]['speed_mps'])
                                              for token, value in zip(paired, first)), arms={})
    for name in ARMS:
        scores, events = runs[name]
        selected = [events[token] for token in paired]
        road_new = scores.index[controlled.road.eq(1.) & scores.road.eq(0.)]
        road_avoided = scores.index[controlled.road.eq(0.) & scores.road.eq(1.)]
        record = dict(official=compare(controlled, scores), new_road=road_new.tolist(), avoided_road=road_avoided.tolist(),
                      at_fault_events=int(scores.fault_events.sum()), changed_cases=sum(event['changed_steps'] > 0 for event in selected),
                      complete_noncrossings=sum(event['metrics']['nonpositive_s'] is None for event in selected),
                      median={}, paired_vs_stock={})
        for key in MEASURES:
            values = [event['metrics'][key] for event in selected]
            record['median'][key] = float(np.median(values)) if paired else None
            record['paired_vs_stock'][key] = paired_measure([original[token]['metrics'][key] for token in paired],
                                                           values, groups) if paired else None
        modes['arms'][name] = record
    return modes


def sharp_response(simulation, entry):
    samples = simulation.simulation_history.data[entry['frame']:entry['frame'] + END_TICK + 1]
    states = [sample.ego_state for sample in samples]
    if len(states) < 2 or states[0].time_us != entry['stamp_us']:
        raise ValueError('Missing fixed-time physical response')
    times = (np.array([state.time_us for state in states]) - states[0].time_us) * 1e-6
    speed, accel = zip(*(longitudinal(state) for state in states))
    plan = samples[0].trajectory
    return dict(entry=[speed[0], accel[0], *states[0].rear_axle, states[0].tire_steering_angle],
                tag=getattr(plan, 'brake_intent', None), first_gain=speed[1] - speed[0],
                ticks=len(states) - 1, metrics=onset_metrics(speed, accel, times=times))


def sharp_trial(root, source, workers, prepare_only):
    previous = json.loads((source / 'manifest.json').read_text())
    control = json.loads((source / 'onset.json').read_text())
    reference = trial_inputs(Path(previous['source_runs']['nr']) / 'runner_report.parquet')
    if (previous['source_sha256'] != control['source_sha256'] or previous['workers'] != workers
            or previous['scenarios'] != reference['scenarios'] or previous['emergency_trackers']['guard'] != AEB_TRACKER):
        raise ValueError('Incompatible frozen actuator-only control')
    selected = {}
    for mode in MODES:
        events = control['emergency_runs'][mode]['guard']['events']
        if (set(events) != set(previous['emergency_cases'][mode]) or
                any(tick['tag'] == 'aeb_qp' for event in events.values() for tick in event['tagged'])):
            raise ValueError('Control is incomplete or already uses sharp QPs')
        selected[mode] = sorted(token for token, event in events.items() if (entry := event['first_positive'])
                                and entry['speed_mps'] >= CREEP_V and entry['accel_mps2'] > 0.)
    spec = dict(study='sharp_qp', source_root=str(source), control_sha256=previous['source_sha256'],
                source_sha256=reference['source_sha256'], selected=selected, workers=workers,
                first_jerk_min=AEB_FIRST_JERK_MIN, planning_step_s=DT_PLAN,
                selection='Frozen guard: first positive-acceleration emergency entry, speed >= 0.5 m/s; no outcome filter.')
    if root.exists():
        if json.loads((root / 'manifest.json').read_text()) != spec:
            raise ValueError('Sharp trial source, workers or registered cohort changed')
    else:
        root.mkdir(parents=True)
        (root / 'manifest.json').write_text(json.dumps(spec, indent=1) + '\n')
    print('Registered moving AEB cases:', {mode: len(ids) for mode, ids in selected.items()}, flush=True)
    if prepare_only:
        return
    result = dict(source_sha256=spec['source_sha256'], control_sha256=spec['control_sha256'], modes={})
    for mode, tokens in selected.items():
        original_name, name = f'brake_guard_{mode}', f'sharp_qp_{mode}'
        check_run_counts(source, original_name, len(previous['emergency_cases'][mode]))
        base_data, base_folder = summarize.load(original_name, exp=source / 'exp')
        base_folder = Path(base_folder)
        base_scores = scored_outcomes(base_data, base_folder, {token: previous['scenarios'][token]
                                      for token in previous['emergency_cases'][mode]}).loc[tokens]
        data, folder = official_run(root, name, 'hae_planner', mode, workers, ['planner.hae_planner.sharp_aeb=true'], tokens, progress_every=10)
        check_run_counts(root, name, len(tokens))
        base_cfg, cfg = [yaml.safe_load((directory / 'code/hydra/config.yaml').read_text()) for directory in (base_folder, folder)]
        for config in (base_cfg, cfg):
            check_worker(config, workers)
        base_planner, active_planner = [dict(config['planner']['hae_planner']) for config in (base_cfg, cfg)]
        if (base_planner.pop('sharp_aeb', False) is not False or active_planner.pop('sharp_aeb') is not True
            or base_planner != active_planner or cfg['job_name'] != MODES[mode]
            or cfg['ego_controller']['tracker']['_target_'] != AEB_TRACKER
            or any(base_cfg[key] != cfg[key] for key in ('job_name', 'ego_controller'))):
            raise ValueError('Mismatch in official challenge, planner configuration or actuator')
        setup = controller_settings(cfg['ego_controller'])
        scores = scored_outcomes(data, folder, {token: previous['scenarios'][token] for token in tokens})
        cases = {}
        base_meta, meta = [frame[frame.log_name.notna()].set_index('scenario', verify_integrity=True) for frame in (base_data, data)]
        for token in tokens:
            if base_meta.loc[token].scenario_type != meta.loc[token].scenario_type:
                raise ValueError('Scenario type changed')
            first = control['emergency_runs'][mode]['guard']['events'][token]['first_positive']
            base = sharp_response(read_history(base_folder, token, base_meta.loc[token], NAME), first)
            if (not np.allclose(base['entry'], [first['speed_mps'], first['accel_mps2'], *first['rear_pose'], first['steer_rad']],
                                atol=1e-6, rtol=0.) or abs(base['first_gain'] - first['first_gain_mps']) > 1e-6):
                raise ValueError('Archived exposure differs from its original history')
            simulation = read_history(folder, token, meta.loc[token], NAME)
            if simulation.planner.stats.get('failures', 0):
                raise ValueError('Planner exception during sharp trial')
            active = sharp_response(simulation, first)
            if active['ticks'] != base['ticks']:
                raise ValueError('Mismatched follow-up length')
            exposure = emergency_exposure(simulation, setup, True)
            steps = []
            for row in simulation.planner.stats['trace']:
                if row['brake_intent'] != 'aeb_qp':
                    continue
                _, speed, accel = row['X_lon']
                next_speed, next_accel = row['qp_first_va']
                if (not row['sharp_braking'] or next_speed > speed + 1e-6 or next_accel > AEB_RELEASE_REQUEST + 1e-6
                    or (next_accel - accel) / DT_PLAN < AEB_FIRST_JERK_MIN - 1e-6
                    or abs(next_speed - speed - .5 * DT_PLAN * (accel + next_accel)) > 1e-6):
                    raise ValueError('Sharp QP first-step contract violated')
                steps.append(dict(t=row['t'], speed=speed, accel=accel, speed1=next_speed, accel1=next_accel))
            cases[token] = dict(base=base, active=active, matched=bool(np.allclose(base['entry'], active['entry'], rtol=0., atol=1e-4)),
                                steps=steps, sharp_ticks=[tick for tick in exposure['tagged'] if tick['tag'] == 'aeb_qp'])
        result['modes'][mode] = dict(official=compare(base_scores, scores), cases=cases,
            new_road=scores.index[scores.road < base_scores.road].tolist(), avoided_road=scores.index[scores.road > base_scores.road].tolist())
        print(f'VERIFIED {name}: {len(cases)} paired histories', flush=True)
    pending = root / 'sharp.tmp'
    pending.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    pending.replace(root / 'sharp.json')
    print(f'COMPLETE {root / "sharp.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True, help='Corner warning trial root, or frozen actuator-only onset matrix for --compare-sharp')
    parser.add_argument('--root', type=Path, required=True, help='New isolated onset study directory')
    parser.add_argument('--workers', type=int, default=9)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--compare-sharp', action='store_true', help='Compare sharp QPs to a frozen run with the identical AEB actuator')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    root, source = args.root.resolve(), args.source_root.resolve()
    if args.compare_sharp:
        return sharp_trial(root, source, args.workers, args.prepare_only)
    if root.exists():
        spec = root / 'manifest.json'
        if not spec.is_file():
            parser.error('Existing output directory lacks an onset manifest')
        design = json.loads(spec.read_text())
        reference = trial_inputs(Path(design['source_runs']['nr']) / 'runner_report.parquet')
        if (design['source_root'] != str(source) or design['source_sha256'] != reference['source_sha256'] or design['workers'] != args.workers
                or design['scenarios'] != reference['scenarios'] or design['arms'] != list(ARMS)):
            parser.error('Source, cohort or implementation differs from registered screening')
    else:
        design = register(root, source, args.workers)
    print('Registered qualifying cases:', {mode: len(cases) for mode, cases in design['selected'].items()}, flush=True)
    if args.prepare_only:
        return
    result = dict(source_sha256=design['source_sha256'], modes={}, events={}, selected_scores={}, emergency={}, emergency_runs={})
    for mode in MODES:
        result['emergency'][mode], result['emergency_runs'][mode] = run_emergency(root, design, mode, args.workers)
        ids = sorted(design['selected'][mode])
        if not ids:
            result['modes'][mode] = dict(selected=0, common_complete=0, arms={})
            continue
        runs = {}
        for arm in ARMS:
            name = f'onset_{arm}_{mode}'
            data, folder = official_run(root, name, 'hae_planner', mode, args.workers,
                        [f'ego_controller.tracker._target_={TRACKER}', f'+ego_controller.tracker.onset_policy={arm}'],
                        ids, progress_every=10)
            check_run_counts(root, name, len(ids))
            frame, events = read_cell(data, folder, design, arm, mode)
            runs[arm] = frame, events
            result['events'][f'{arm}/{mode}'] = events
            result['selected_scores'][f'{arm}/{mode}'] = frame.to_dict(orient='index')
            print(f'VERIFIED {name}: {len(frame)} cases', flush=True)
        result['modes'][mode] = summarize_mode(design, mode, runs)
    pending = root / 'onset.tmp'
    pending.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    pending.replace(root / 'onset.json')
    print(f'COMPLETE {root / "onset.json"}', flush=True)


if __name__ == '__main__':
    main()