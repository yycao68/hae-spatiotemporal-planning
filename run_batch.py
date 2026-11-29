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

from sim.nuplan_analysis import ADAPTED_PLANNERS, paper_replays, read_paper_replay

WORKERS = os.environ.get('HAE_WORKERS', '9')
DRY_RUN = '--dry-run' in sys.argv
DEVKIT_PY = os.path.expanduser(os.environ.get('NUPLAN_PY', '~/nuplan-env/bin/python'))

root = Path(__file__).resolve().parent
sim = root / 'sim'
logs = root / 'logs'
env = dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1')
print_lock = threading.Lock()

REPLAYS = dict(paper_replays())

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


def run(label, *args, interpreter=sys.executable):
    command = [interpreter, '-u', *args]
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


def replay(filename, config, cohort):
    out = sim / 'nuplan_results' / filename
    interpreter = DEVKIT_PY if tuple(config['planners']) == ADAPTED_PLANNERS else sys.executable
    run(filename[:-5], 'nuplan_replay.py', '--workers', WORKERS, '--pred', config['pred'],
        '--agents', config['agents'], '--d0', str(config['d0']), '--lat-buffer', str(config['lat_buffer']),
        '--escape-ms', str(config['escape_ms']), '--planners', ','.join(config['planners']), '--out', str(out),
        interpreter=interpreter)
    if DRY_RUN:
        return cohort
    return read_paper_replay(out, cohort)[1]


if __name__ == '__main__':
    if not DRY_RUN:
        if not os.access(DEVKIT_PY, os.X_OK):
            raise SystemExit(f'Set NUPLAN_PY to the devkit Python executable (not executable: {DEVKIT_PY})')
        logs.mkdir(exist_ok=True)
    status(f'REVISION {revision()} supervisor={os.getpid()}')
    run('devkit-preflight', '-c', 'from nuplan_official_baselines import _load_official_api; _load_official_api(); '
        'from nuplan_replay import make_planners; make_planners(["simple_planner", "idm_planner"])',
        interpreter=DEVKIT_PY)
    run('batch-dynamics', '-c', 'from verify_results import check_batch_dynamics; '
        'result=check_batch_dynamics(); print(result); assert result["pass"]')
    run('reachability', 'reachability.py')
    status(f'CONFIG replay_workers={WORKERS} numerical_threads_per_worker=1 side_lane=1')
    errors = []
    side = threading.Thread(target=side_lane, args=(errors,), name='side-lane')
    side.start()
    cohort = None
    for filename, config in REPLAYS.items():
        cohort = replay(filename, config, cohort)
    results = sim / 'nuplan_results'
    run('nuplan-analysis', 'nuplan_analysis.py', *(str(results / name) for name in REPLAYS),
        '--out', str(results / 'analysis.json'))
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
