"""Matched official-mini 2x2 trial of nominal positive acceleration and a rising speed reference."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import summarize

HERE = Path(__file__).resolve().parent
ARMS = {'default': {'comfort_a_max': 3.0}, 'accel_only': {'comfort_a_max': 2.4},
    'ramp_only': {'comfort_a_max': 3.0, 'comfort_ref_rise': 1.5},
        'both': {'comfort_a_max': 2.4, 'comfort_ref_rise': 1.5}}
MODES = {'nr': 'closed_loop_nonreactive_agents', 'r': 'closed_loop_reactive_agents'}
COLUMNS = {'cls': 'score', 'comfort': 'ego_is_comfortable', 'ttc': 'time_to_collision_within_bound',
           'progress': 'ego_progress_along_expert_route', 'road': 'drivable_area_compliance'}
RULE = ('Require higher mean CLS and comfort, no newly at-fault scenario, no lower mean TTC or road '
        'compliance and no more than 0.01 absolute progress loss in each mode. Choose the qualifying '
        'arm with the highest average NR/R CLS gain on development logs; otherwise retain default. '
        'Assess the frozen choice on held-out logs; do not select again.')


def split_key(name):
    return hashlib.sha256(('hae-positive-v1:' + name).encode()).digest()


def trial_inputs(cohort, pilot=False):
    source = pd.read_parquet(cohort, columns=['scenario_name', 'log_name', 'succeeded'])
    ids = json.loads(Path(summarize.REFERENCE).read_text())['runs']['hae_planner/nr']['scenario_scores'].keys()
    if (len(source) != 435 or source.scenario_name.duplicated().any() or set(source.scenario_name) != ids
            or source.log_name.isna().any() or not source.succeeded.eq(True).fillna(False).all()):
        raise ValueError('Need a successful runner report for exactly the 435 canonical mini scenario IDs')
    logs = sorted(source.log_name.unique(), key=split_key)
    if len(logs) != 51:
        raise ValueError('Expected 51 independent mini logs')
    holdout = set(logs[:len(logs) // 3])
    if pilot:
        pilot_logs = [name for name in logs if name not in holdout][:8]
        source = source[source.log_name.isin(pilot_logs)].copy()
        source['sort_key'] = source.scenario_name.map(split_key)
        source = source.sort_values('sort_key').drop_duplicates('log_name')
    cases = {row.scenario_name: {'log': row.log_name, 'split': 'holdout' if row.log_name in holdout else 'dev'}
             for row in source.sort_values('scenario_name').itertuples()}
    digest = hashlib.sha256()
    files = [*HERE.parent.glob('*.py'), *HERE.glob('*.py'), *HERE.rglob('*.yaml'), HERE / 'run_official.sh']
    for file in sorted(files):
        digest.update(str(file.relative_to(HERE.parent)).encode() + b'\0' + file.read_bytes())
    return dict(source_sha256=digest.hexdigest(), scenarios=cases)


def manifest(cohort, pilot):
    return dict(pilot=pilot, **trial_inputs(cohort, pilot), arms=ARMS, modes=['nr'] if pilot else list(MODES),
                control='Factory physical limits with a separate nominal/L1 QP in every arm',
                decision_rule=RULE, bootstrap_log_draws=5000, seed=0)


def official_run(root, name, planner, mode, workers, overrides, tokens=None, *, progress_every=0):
    exp = root / 'exp'
    completed = root / f'{name}.ok'
    if not completed.is_file():
        if (exp / name).exists() or (root / f'{name}.log').exists():
            raise ValueError(f'{name}: incomplete earlier attempt; use a fresh experiment root')
        cmd = [str(HERE / 'run_official.sh'), planner, MODES[mode], name, '~main_callback.metric_summary_callback']
        cmd += (['worker=sequential'] if workers == 1 else ['worker=ray_distributed', f'worker.threads_per_node={workers}'])
        cmd += overrides
        if tokens is not None:
            cmd.append('scenario_filter.scenario_tokens=' + json.dumps(list(tokens), separators=(',', ':')))
        env = dict(os.environ, NUPLAN_EXP_ROOT=str(root), NUPLAN_PY=sys.executable, SPLIT='mini',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
        print(f'START {name}', flush=True)
        with (root / f'{name}.log').open('x') as stream:
            if not progress_every:
                subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
            else:
                next_update = 0
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env) as process:
                    for line in process.stdout:
                        stream.write(line)
                        match = re.search(r'Ray objects:.*?\|\s*(\d+)/(\d+)\s*\[', line)
                        if match and int(match[1]) >= next_update:
                            print(f'{name}: devkit progress {match[1]}/{match[2]}', flush=True)
                            stream.flush()
                            next_update = int(match[1]) + progress_every
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, cmd)
        completed.touch(exist_ok=False)
    data, run = summarize.load(name, exp=exp)
    if data is None:
        raise ValueError(f'{name}: missing run')
    return data, Path(run)


def scored_outcomes(data, run, scenarios):
    scores = data[data.log_name.notna()].set_index('scenario').sort_index()
    if scores.log_name.to_dict() != {token: row['log'] for token, row in scenarios.items()}:
        raise ValueError(f'{run}: scenario IDs or logs differ from registered cohort')
    fault_count = 'number_of_all_at_fault_collisions_stat_value'
    counts = pd.read_parquet(Path(run) / 'metrics/no_ego_at_fault_collisions.parquet',
                             columns=['scenario_name', fault_count]).set_index('scenario_name')[fault_count].sort_index()
    if (not counts.index.equals(scores.index) or not np.isfinite(counts).all() or (counts < 0).any()
            or not counts.eq(np.floor(counts)).all()):
        raise ValueError(f'{run}: invalid at-fault collision counts')
    result = scores[list(COLUMNS.values())].copy()
    result.columns = list(COLUMNS)
    result['fault'] = counts.gt(0).astype(float)
    result['fault_events'] = counts.astype(int)
    result['log'] = scores.log_name
    return result


def run_cell(root, arm, mode, design, workers):
    name = f'positive_{arm}_{mode}'
    overrides = [f'planner.hae_planner.{key}={value}' for key, value in ARMS[arm].items()]
    data, run = official_run(root, name, 'hae_planner', mode, workers, overrides,
                             design['scenarios'] if design['pilot'] else None)
    config = yaml.safe_load((run / 'code/hydra/config.yaml').read_text())['planner']['hae_planner']
    if config['variant'] != 'hae' or any(config[key] != ARMS[arm].get(key) for key in
            ('comfort_a_max', 'comfort_ref_rise', 'comfort_a_min', 'comfort_j_max')):
        raise ValueError(f'{name}: effective planner configuration does not match registered arm')
    result = scored_outcomes(data, run, design['scenarios'])
    print(f'VERIFIED {name}: {len(result)} scenarios', flush=True)
    return result


def compare(control, arm):
    if not control.index.equals(arm.index) or not control.log.equals(arm.log):
        raise ValueError('Paired comparison requires identical scenarios and logs')
    metrics = [*COLUMNS, 'fault']
    difference = arm[metrics] - control[metrics]
    groups = difference.groupby(control.log, sort=True)
    sizes, sums = groups.size().to_numpy(), groups.sum().to_numpy()
    draws = np.random.default_rng(0).integers(len(sizes), size=(5000, len(sizes)))
    intervals = np.percentile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None], [2.5, 97.5], axis=0)
    return dict(n=len(arm), logs=len(sizes), means=arm[metrics].mean().to_dict(),
                delta=difference.mean().to_dict(), ci95=dict(zip(metrics, intervals.T.tolist())),
                at_fault_scenarios=int(arm.fault.sum()), new_faults=arm.index[difference.fault > 0].tolist(),
                resolved_faults=arm.index[difference.fault < 0].tolist())


def qualifies(row):
    delta = row['delta']
    return (not row['new_faults'] and delta['cls'] > 0. and delta['comfort'] > 0. and delta['ttc'] >= -1e-12
            and delta['road'] >= -1e-12 and delta['progress'] >= -.01 - 1e-12)


def report(design, runs):
    def comparisons(split):
        ids = sorted(token for token, row in design['scenarios'].items() if row['split'] == split)
        return {arm: {mode: compare(runs['default', mode].loc[ids], runs[arm, mode].loc[ids])
                      for mode in design['modes']} for arm in ARMS}

    dev = comparisons('dev')
    out = dict(pilot=design['pilot'], source_sha256=design['source_sha256'], development=dev)
    if not design['pilot']:
        eligible = [arm for arm in ARMS if arm != 'default' and all(qualifies(row) for row in dev[arm].values())]
        selected = max(eligible, key=lambda arm: sum(row['delta']['cls'] for row in dev[arm].values()), default='default')
        held = comparisons('holdout')
        out.update(selected_on_development=selected, holdout=held,
                   passes_holdout=selected != 'default' and all(qualifies(row) for row in held[selected].values()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='New isolated experiment directory')
    parser.add_argument('--cohort', type=Path, required=True, help='Runner report from a canonical mini matrix')
    parser.add_argument('--workers', type=int, default=9)
    parser.add_argument('--pilot', action='store_true', help='Eight development logs, one scenario each, NR only')
    parser.add_argument('--prepare-only', action='store_true', help='Freeze the design without running simulations')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    root = args.root.resolve()
    design = manifest(args.cohort, args.pilot)
    spec = root / 'manifest.json'
    if root.exists():
        if not spec.is_file() or json.loads(spec.read_text()) != design:
            parser.error('Existing root lacks a matching source, split and configuration manifest')
    else:
        root.mkdir(parents=True)
        spec.write_text(json.dumps(design, indent=1) + '\n')
    print(f'Registered {len(design["scenarios"])} scenarios at {root}', flush=True)
    if args.prepare_only:
        return
    runs = {(arm, mode): run_cell(root, arm, mode, design, args.workers) for mode in design['modes'] for arm in ARMS}
    result = report(design, runs)
    pending = root / 'positive_comfort.tmp'
    pending.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    pending.replace(root / 'positive_comfort.json')
    print(f'COMPLETE: {root / "positive_comfort.json"}', flush=True)


if __name__ == '__main__':
    main()