"""Matched simulator-only road intervention: causal warnings versus one measured-entry reset."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import yaml
from nuplan.planning.simulation.simulation_log import SimulationLog

from .corner_reset_planner import THRESHOLD_M
from .front_corner_warning import ALIGN_TOL_US, LONG_HORIZONS_US, controller_settings
from .hae_nuplan_planner import DT_PLAN
from .positive_comfort import MODES, compare, official_run, scored_outcomes, trial_inputs

ARMS = ('warn', 'reset')
PLANNER = 'corner_trial_planner'
RULE = ('In each traffic mode require at least one avoided official road failure, no newly introduced road '
        'failure or at-fault scenario, no lower mean CLS or TTC, and no absolute comfort or progress loss '
        'greater than 0.01. Road/fault changes require a reset that changed an entry derivative and matched first eligibility. '
        'Evaluate on development first, then confirm the fixed rule on disjoint logs. Otherwise keep baseline.')


def manifest(cohort):
    return dict(**trial_inputs(cohort), arms=list(ARMS), modes=MODES, threshold_m=THRESHOLD_M,
                forecast_ms=[value // 1000 for value in LONG_HORIZONS_US],
                max_warning_age_us=round(DT_PLAN * 1e6) + ALIGN_TOL_US, decision_rule=RULE,
                planner='Factory synchronous HAE in each arm; no comfort override. Both forecast on every callback.',
                intervention='Use measured entry derivatives once at the next otherwise-stitched replan after a fresh warning.',
                bootstrap_log_draws=5000, seed=0)


def trial_telemetry(simulation, arm):
    planner = simulation.planner
    stats = planner.stats
    trial = stats['corner_trial']
    if (planner._variant != 'hae' or planner._qp_limits or planner._corner_mode != arm or trial['mode'] != arm
            or trial['callbacks'] != len(stats['callback_replan_ms']) + len(stats['callback_cached_ms'])
            or len(stats['trace']) != len(stats['callback_replan_ms']) or stats['cycles'] != len(stats['trace'])):
        raise ValueError('Planner configuration or callback accounting mismatch')
    origin = simulation.simulation_history.data[0].ego_state.time_us
    trace = {origin + round(row['t'] * 1e6): row for row in stats['trace']}
    warnings = [row['issue_us'] for row in trial['warnings']]
    if len(trace) != stats['cycles'] or warnings != sorted(set(warnings)):
        raise ValueError('Nonunique or unordered trigger history')
    for row in trial['warnings']:
        if len(row['masks']) != len(LONG_HORIZONS_US) or not any(row['masks']) or any(value not in range(4) for value in row['masks']):
            raise ValueError('Invalid warning-corner mask')
    replans = sorted(trace)
    pending = {}
    for stamp in warnings:
        following = int(np.searchsorted(replans, stamp, side='right'))
        if following < len(replans):
            pending[replans[following]] = stamp
    decisions = trial['decisions']
    if [(row['time_us'], row['warning_us']) for row in decisions] != sorted(pending.items()):
        raise ValueError('A warning was not consumed once at the next replan')
    eligible, applied, changed = [], [], 0
    for row in decisions:
        stamp = row['time_us']
        if (stamp - row['warning_us'] != row['age_us'] or row['reset'] != (arm == 'reset' and row['eligible'])
                or (row['eligible'] and not 0 < row['age_us'] <= round(DT_PLAN * 1e6) + ALIGN_TOL_US)
                or (row['eligible'] and trace[stamp]['stitched'] == row['reset'])
                or (row['different_derivatives'] and not row['eligible'])):
            raise ValueError('Causality, stitching or arm assignment mismatch')
        if row['eligible']:
            eligible.append(stamp)
        if row['reset']:
            applied.append(stamp)
            changed += int(row['different_derivatives'])
    return dict(callbacks=trial['callbacks'], warning_calls=len(warnings), eligible=len(eligible), applied=len(applied),
                changed=changed, first_eligible=eligible[0] - origin if eligible else -1, fallback_calls=stats.get('failures', 0))


def read_arm(data, run, arm, mode, scenarios):
    config = yaml.safe_load((run / 'code/hydra/config.yaml').read_text())
    registered = config['planner'][PLANNER]
    if (config['job_name'] != MODES[mode] or registered['mode'] != arm or
            registered['_target_'] != 'nuplan_official.corner_reset_planner.CornerResetPlanner' or
            registered['tracker'] != '${ego_controller.tracker}' or registered['motion_model'] != '${ego_controller.motion_model}'):
        raise ValueError(f'{run}: controller or experimental arm mismatch')
    controller_settings(config['ego_controller'])
    frame = scored_outcomes(data, run, scenarios)
    if not frame.road.isin([0., 1.]).all():
        raise ValueError(f'{run}: nonbinary official road metric')
    details = {}
    for file in sorted(run.glob('simulation_log/*/*/*/*/*.msgpack.xz')):
        token = file.parent.name
        if token not in scenarios or token in details:
            raise ValueError(f'{run}: unexpected or repeated trajectory: {token}')
        simulation = SimulationLog.load_data(file)
        if simulation.scenario.token != token or simulation.scenario.log_name != scenarios[token]['log']:
            raise ValueError(f'{token}: mismatched saved simulation')
        details[token] = trial_telemetry(simulation, arm)
        if len(details) % 100 == 0:
            print(f'{arm}/{mode}: validated {len(details)}/{len(scenarios)} histories', flush=True)
    if set(details) != set(scenarios):
        raise ValueError(f'{run}: incomplete trial telemetry')
    return frame.join(pd.DataFrame.from_dict(details, orient='index'), validate='one_to_one')


def comparison(warn, reset):
    row = compare(warn, reset)
    improved = warn.road.eq(0) & reset.road.eq(1)
    worsened = warn.road.eq(1) & reset.road.eq(0)
    row['avoided_road'] = warn.index[improved].tolist()
    row['new_road'] = warn.index[worsened].tolist()
    different_trigger = warn.first_eligible.ne(reset.first_eligible)
    row['unattributed_safety_changes'] = warn.index[(improved | worsened | warn.fault_events.ne(reset.fault_events))
                                                 & (reset.changed.eq(0) | different_trigger)].tolist()
    row['first_trigger_disagreements'] = warn.index[different_trigger].tolist()
    for name, frame in [('warn', warn), ('reset', reset)]:
        row[name] = dict(road_failures=int(frame.road.eq(0).sum()), at_fault=int(frame.fault.sum()),
                         at_fault_events=int(frame.fault_events.sum()), cls=float(frame.cls.mean()),
                         comfort=float(frame.comfort.mean()), ttc=float(frame.ttc.mean()), progress=float(frame.progress.mean()),
                         warned_scenarios=int(frame.warning_calls.gt(0).sum()), warning_calls=int(frame.warning_calls.sum()),
                         eligible_scenarios=int(frame.eligible.gt(0).sum()), eligible_replans=int(frame.eligible.sum()),
                         reset_scenarios=int(frame.applied.gt(0).sum()), resets=int(frame.applied.sum()),
                         changed_scenarios=int(frame.changed.gt(0).sum()), changed_entries=int(frame.changed.sum()),
                         fallback_calls=int(frame.fallback_calls.sum()))
    delta = row['delta']
    row['eligible'] = bool(row['avoided_road'] and not row['new_road'] and not row['new_faults']
                           and not row['unattributed_safety_changes'] and delta['cls'] >= -1e-12 and delta['ttc'] >= -1e-12
                           and delta['comfort'] >= -.01 - 1e-12 and delta['progress'] >= -.01 - 1e-12)
    return row


def report(design, runs):
    splits = {}
    for label in ('all', 'dev', 'holdout'):
        ids = sorted(token for token, meta in design['scenarios'].items() if label == 'all' or meta['split'] == label)
        splits[label] = {mode: comparison(runs['warn', mode].loc[ids], runs['reset', mode].loc[ids]) for mode in MODES}
    selected = all(row['eligible'] for row in splits['dev'].values())
    confirmed = selected and all(row['eligible'] for row in splits['holdout'].values())
    return dict(source_sha256=design['source_sha256'], selected_on_development='reset' if selected else 'warn',
                passes_holdout=confirmed, comparisons=splits,
                scenarios={f'{arm}/{mode}': frame.to_dict(orient='index') for (arm, mode), frame in runs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='New isolated result root, or this exact registered study')
    parser.add_argument('--cohort', type=Path, required=True, help='Canonical successful mini runner report (IDs and log names only)')
    parser.add_argument('--workers', type=int, default=9)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    root = args.root.resolve()
    design = manifest(args.cohort)
    spec = root / 'manifest.json'
    if root.exists():
        if not spec.is_file() or json.loads(spec.read_text()) != design:
            parser.error('Existing root lacks a matching source, split, configuration and decision rule')
    else:
        root.mkdir(parents=True)
        spec.write_text(json.dumps(design, indent=1) + '\n')
    print(f'Registered {len(design["scenarios"])} paired scenarios at {root}', flush=True)
    if args.prepare_only:
        return
    runs = {}
    for mode in MODES:
        for arm in ARMS:
            name = f'corner_{arm}_{mode}'
            data, run = official_run(root, name, PLANNER, mode, args.workers, [f'planner.{PLANNER}.mode={arm}'], progress_every=20)
            runner_log = (root / f'{name}.log').read_text()
            for kind, expected in [('successful', len(design['scenarios'])), ('failed', 0)]:
                if re.findall(rf'Number of {kind} simulations: (\d+)', runner_log) != [str(expected)]:
                    raise ValueError(f'{name}: missing or incorrect {kind} count')
            frame = read_arm(data, run, arm, mode, design['scenarios'])
            runs[arm, mode] = frame
            print(f'VERIFIED {name}: {len(frame)} cases, {int(frame.warning_calls.sum())} warning calls, '
                  f'{int(frame.applied.sum())} resets', flush=True)
    out = report(design, runs)
    pending = root / 'corner_reset.tmp'
    pending.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    pending.replace(root / 'corner_reset.json')
    print(f"COMPLETE: {root / 'corner_reset.json'}; development={out['selected_on_development']}, "
          f"passes_holdout={out['passes_holdout']}", flush=True)


if __name__ == '__main__':
    main()