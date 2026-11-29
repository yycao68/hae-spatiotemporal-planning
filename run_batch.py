"""Full benchmark batch: nuPlan replays, analysis and every paper script, in the order used for the reported runs.

Run it from a frozen copy so the tracked results of the working tree are not overwritten:

    D=$(mktemp -d) && git archive HEAD | tar -x -C "$D" && cd "$D" && python run_batch.py

Environment: HAE_WORKERS (default 9, as in the reported runs) sets the replay and sweep workers; --dry-run prints the commands.
Timing-sensitive scripts run in the main lane while the single-process, untimed synchronous scripts
overlap with the replays in a side lane, as in the reported runs.
"""
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

WORKERS = os.environ.get('HAE_WORKERS', '9')
DRY_RUN = '--dry-run' in sys.argv

root = Path(__file__).resolve().parent
sim = root / 'sim'
logs = root / 'logs'
env = dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
print_lock = threading.Lock()

ALL5 = 'decoupled,no_hae,hae,async_hae,ssc'
ALL4 = 'no_hae,hae,async_hae,ssc'
# (output file, prediction, agents, d0, planners); the main setting first
REPLAYS = (
    ('cv_log_d01.66.json', 'cv', 'log', 1.662, ALL5),
    ('ca_log_d01.66.json', 'ca', 'log', 1.662, ALL5),
    ('cv_idm_d01.66.json', 'cv', 'idm', 1.662, ALL5),
    ('cv_log_d00.50.json', 'cv', 'log', 0.5, ALL4),
    ('cv_log_d01.00.json', 'cv', 'log', 1.0, ALL4),
    ('oracle_log_d01.66.json', 'oracle', 'log', 1.662, ALL5),
)
LAT_BUFFER = 0.2
ESCAPE_MS = 100.0

# Single-process, untimed, synchronous-planner scripts: overlap them with the replays.
SIDE_LANE = ('coupled_tables.py --n-mc 50 --n-per-level 10', 'l3_sweep.py --n-mc 12', 'ssc_compare.py')
# Timing-sensitive or parallel scripts run in the main lane.
MAIN_LANE = ('async_rerun.py', 'async_latency.py', 'adversarial.py',
             f'robustness_map.py --workers {WORKERS}',
             f'robustness_map.py --workers {WORKERS} --ssc-boxes 0.2 0.4 1.0',
             f'threshold_sensitivity.py --workers {WORKERS}',
             f'comfort_study.py --workers {WORKERS}',
             'bicycle_closed_loop.py', 'verify_skeleton.py', 'make_scenario_figs.py',
             'make_architecture_fig.py', 'l1_probe.py')


def status(message):
    with print_lock:
        print(datetime.now().astimezone().isoformat(timespec='seconds'), message, flush=True)


def run(label, *args):
    command = [sys.executable, '-u', *args]
    status(f'START {label} {command}')
    if DRY_RUN:
        return
    with (logs / f'{label}.log').open('x') as stream:
        result = subprocess.run(command, cwd=sim, env=env, stdout=stream, stderr=subprocess.STDOUT)
    status(f'EXIT {label} {result.returncode}')
    result.check_returncode()


def label_of(args):
    return 'ssc-boxes' if '--ssc-boxes' in args else Path(args[0]).stem


def revision():
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True)
        return out.stdout.strip() or 'unknown (not a git checkout; run from `git archive` output of a known commit)'
    except OSError:
        return 'unknown'


def side_lane(errors):
    try:
        for command in SIDE_LANE:
            args = command.split()
            run(label_of(args), *args)
    except BaseException as exc:
        errors.append(exc)


def replay(filename, prediction, agents, d0, planners):
    out = sim / 'nuplan_results' / filename
    run(filename[:-5], 'nuplan_replay.py', '--workers', WORKERS, '--pred', prediction,
        '--agents', agents, '--d0', str(d0), '--lat-buffer', str(LAT_BUFFER),
        '--planners', planners, '--out', str(out))
    if DRY_RUN:
        return
    import json
    summary = json.loads(out.read_text())
    config = summary['summary']['config']
    expected = dict(pred=prediction, agents=agents, d0=d0, lat_buffer=LAT_BUFFER, planners=planners.split(','))
    if not summary['windows'] or {k: v for k, v in config.items() if k != 'escape_ms'} != expected \
            or config.get('escape_ms') != ESCAPE_MS:
        raise ValueError(f'Empty replay or configuration mismatch: {filename}')


if __name__ == '__main__':
    logs.mkdir(exist_ok=True)
    status(f'REVISION {revision()} supervisor={os.getpid()}')
    run('batch-dynamics', '-c', 'from verify_results import check_batch_dynamics; '
        'result=check_batch_dynamics(); print(result); assert result["pass"]')
    run('reachability', 'reachability.py')
    status(f'CONFIG replay_workers={WORKERS} numerical_threads_per_worker=1 side_lane=1')
    errors = []
    side = threading.Thread(target=side_lane, args=(errors,), name='side-lane')
    side.start()
    for item in REPLAYS:
        replay(*item)
    run('nuplan-analysis', 'nuplan_analysis.py')
    run('nuplan-section6', 'nuplan_section6.py')
    run('factorization', 'nuplan_factorization.py', '--windows', '120')
    for command in MAIN_LANE:
        args = command.split()
        run(label_of(args), *args)
    run('bicycle-checks', '-c', 'from verify_results import run_bicycle_checks; '
        'result=run_bicycle_checks(); print(result); assert result["pass"]')
    side.join()
    if errors:
        raise errors[0]
    status('COMPLETE')
