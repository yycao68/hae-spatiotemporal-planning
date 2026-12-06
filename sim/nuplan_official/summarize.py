"""Summarize the official-protocol matrix (run_matrix.sh) into official_results.json.

For each planner and challenge (non-reactive 'nr', reactive 'r') it reads the
devkit's aggregated metric file of the latest run of experiment off_<planner>_<c>
and records: the number of scenarios, the final (CLS) score, the mean of every
metric over scenarios, the per-scenario-type scores, and the share of scenarios
zeroed by each multiplier metric. The scores are the official nuPlan closed-loop
scores, computed on the Val14 scenario types drawn from the nuPlan MINI logs
(not the Val14 split itself).

Run with the devkit environment:  ~/nuplan-env/bin/python sim/nuplan_official/summarize.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# the simulation logs pickle the planner as nuplan_official.hae_nuplan_planner (run_official.sh puts sim/ on
# PYTHONPATH); loading them needs the same path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from planner_variants import PlannerVariant, planner_label

EXP = os.path.join(os.environ.get("NUPLAN_EXP_ROOT", os.path.expanduser("~/data/nuplan/exp")), "exp")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "official_results.json")
REFERENCE = OUT
PLANNERS = ["pdm_closed_planner", "idm_planner", "log_future_planner", "hae_planner",
            "async_hae_planner", "no_hae_planner", "ssc_planner"]
TUNED = ("hae_planner", "async_hae_planner", "no_hae_planner")
BASELINES = ("pdm_closed_planner", "idm_planner", "log_future_planner")   # devkit / tuplan_garage planners
MULTIPLIERS = ["no_ego_at_fault_collisions", "drivable_area_compliance",
               "driving_direction_compliance", "ego_is_making_progress"]
METRICS = MULTIPLIERS + ["time_to_collision_within_bound", "ego_progress_along_expert_route",
                         "speed_limit_compliance", "ego_is_comfortable"]


ABLATION = re.compile(r"off_((?:no_)?hae_planner_c[\d.]+_[\d.]+(?:_m[\d.]+)?)_(nr|r)")   # c<a_max>_<j_max>[_m<|a_min|>]


def run_keys():
    """(planner, challenge) of every run to summarise: the matrix, then the comfort-limit
    ablation runs off_<planner>_c<a_max>_<j_max>_<nr|r> (run_official.sh overrides)."""
    keys = [(p, c) for p in PLANNERS for c in ("nr", "r")]
    found = (ABLATION.fullmatch(os.path.basename(d)) for d in glob.glob(os.path.join(EXP, "off_*_c*_*_*")))
    return keys + sorted(m.groups() for m in found if m)


def load(name, *, exp=None):
    """Read only the newest run; require complete and matching runner and metric reports."""
    runs = sorted(glob.glob(os.path.join(EXP if exp is None else exp, name, "*", "*", "")))
    if not runs:
        return None, None
    run = runs[-1]
    files = glob.glob(os.path.join(run, 'aggregator_metric', '*.parquet'))
    report_file = Path(run) / 'runner_report.parquet'
    if len(files) != 1 or not report_file.is_file():
        raise ValueError(f'{name}: incomplete latest run: {run}')
    report = pd.read_parquet(report_file)
    data = pd.read_parquet(files[0])
    planner_id, separator, suffix = name.removeprefix('off_').partition('_planner')
    if name.startswith('off_') and separator and (suffix in ('_nr', '_r') or ABLATION.fullmatch(name)):
        if planner_id in {variant.value for variant in PlannerVariant}:
            expected = PlannerVariant(planner_id).runner_name
            if any('planner_name' not in frame or not frame.planner_name.eq(expected).fillna(False).all()
                   for frame in (report, data)):
                raise ValueError(f'{name}: planner identity mismatch; expected {expected} in runner and metrics')
    scenarios = data[data.log_name.notna()]
    ids = scenarios.scenario
    if (ids.empty or ids.isna().any() or not ids.is_unique or not report.scenario_name.is_unique
            or not report.succeeded.eq(True).fillna(False).all() or set(report.scenario_name) != set(ids)
            or not np.isfinite(scenarios[['score', *METRICS]].to_numpy(dtype=float)).all()):
        raise ValueError(f'{name}: failed, duplicate, unmatched or nonfinite scenario results')
    final = data[data.scenario == 'final_score']
    if len(final) != 1 or final.iloc[0].num_scenarios != len(ids) or not np.isfinite(final.iloc[0].score):
        raise ValueError(f'{name}: invalid final score or scenario count')
    return data, run


def planner_stats(run, expected_ids, *, expected_runner=None):
    """Escape levels, plan latency and wrapper events of the project's planners,
    from the planner statistics stored in every scenario's simulation log."""
    import numpy as np
    from pathlib import Path
    from nuplan.planning.simulation.simulation_log import SimulationLog
    files = glob.glob(os.path.join(run, "simulation_log", "*", "*", "*", "*", "*.msgpack.xz"))
    if not files:                     # simulation logs disabled or removed
        return None
    if len(files) != len(expected_ids) or {Path(filename).parent.name for filename in files} != expected_ids:
        raise ValueError(f'{run}: partial or duplicate scenario timing logs')
    lat, call, cycles, any_level, levels, stitched, failures = [], [], 0, 0, {}, 0, 0
    replanned, cached = [], []
    for f in files:
        history = SimulationLog.load_data(Path(f))
        if expected_runner is not None and (history.planner.name() != expected_runner
                                            or history.scenario.scenario_name != Path(f).parent.name):
            raise ValueError(f'{f}: timing history does not match the scored planner and scenario')
        st = getattr(history.planner, "stats", None)
        if not st:
            return None
        lat += st["latency_ms"]
        call += st.get("call_ms", [])
        replanned += st.get('callback_replan_ms', [])
        cached += st.get('callback_cached_ms', [])
        cycles += st["cycles"]
        failures += st.get("failures", 0)
        lv = set(st["levels"]) - {0}
        any_level += bool(lv)
        for v in lv:
            levels[v] = levels.get(v, 0) + 1
        tr = st.get("trace", [])
        stitched += sum(r.get("stitched", False) for r in tr)
    lat = np.asarray(lat)
    pct = lambda x: dict(p50=float(np.percentile(x, 50)), p99=float(np.percentile(x, 99)), max=float(np.max(x)))
    # latency_ms: primary loop (for async HAE without the off-loop escape solve);
    # Historical call_ms covers view + inner plan, not the public devkit callback.
    if (call and len(call) != cycles) or (replanned and len(replanned) != cycles):
        raise ValueError(f'{run}: incomplete planner timing samples')
    def timing(samples):
        return dict(n=len(samples), **pct(samples)) if len(samples) else None
    return dict(scenarios=len(files), cycles=cycles, plan_failures=failures,
                latency_ms=pct(lat), call_ms=pct(call) if call else None,
                primary_inner_ms=timing(lat) if call else None, inner_including_escape_ms=timing(call or lat),
                callback_replan_ms=timing(replanned), callback_cached_ms=timing(cached),
                callback_all_ms=timing(replanned + cached),
                scenarios_with_escape=any_level / max(1, len(files)),
                scenarios_using_level={str(k): v / len(files) for k, v in sorted(levels.items())},
                stitched_cycle_frac=stitched / max(1, cycles))


def run_record(d, run, root, planner):
    sc = d[d.log_name.notna()]
    final = d[d.scenario == "final_score"].iloc[0]
    types = d[d.log_name.isna() & (d.scenario != "final_score")]
    record = dict(
        run=os.path.relpath(run, root), n=int(len(sc)), score=float(final.score),   # relative: no local paths in the archive
        mean_scenario_score=float(sc.score.mean()),
        metrics={m: float(sc[m].mean()) for m in METRICS},
        zeroed_by={m: float((sc[m] == 0).mean()) for m in MULTIPLIERS},
        per_type={r.scenario_type: dict(n=int(r.num_scenarios), score=float(r.score)) for r in types.itertuples()},
        scenario_scores={r.scenario: float(r.score) for r in sc.itertuples()})
    if not planner.startswith(BASELINES):
        record["planner"] = planner_stats(run, set(sc.scenario), expected_runner=sc.planner_name.iloc[0])
    return record


def add_tuned(destination, tuned_exp):
    """Add the tuned-default runs of HAE-Sync, HAE-Async and No HAE (key <planner>_tuned/<nr|r>) to the archive; the
    existing keys keep the untuned runs."""
    root = Path(tuned_exp).resolve() / "exp"
    out = json.loads(destination.read_text())
    for p in TUNED:
        for c in ("nr", "r"):
            d, run = load(f"off_{p}_{c}", exp=str(root))
            if d is None:
                raise ValueError(f"Missing tuned run: {p}/{c}")
            out["runs"][f"{p}_tuned/{c}"] = run_record(d, run, root, p)
    validate_runs(out["runs"], set(out["runs"]["pdm_closed_planner/nr"]["scenario_scores"]))
    out["paired"] = paired(out["runs"])
    write_report(destination, out)
    print(f"added the tuned runs to {destination}")


PAIRS = [("hae_planner", "pdm_closed_planner"), ("hae_planner", "idm_planner"),
         ("hae_planner", "no_hae_planner"), ("hae_planner", "ssc_planner"),
         ("async_hae_planner", "no_hae_planner"), ("async_hae_planner", "ssc_planner"),
         ("async_hae_planner", "hae_planner"),
         ("hae_planner_tuned", "pdm_closed_planner"), ("hae_planner_tuned", "hae_planner"),
         ("hae_planner_tuned", "no_hae_planner_tuned"), ("async_hae_planner_tuned", "hae_planner_tuned"),
         ("async_hae_planner_tuned", "no_hae_planner_tuned"), ("async_hae_planner_tuned", "async_hae_planner")]
N_BOOT, SEED = 5000, 0


def paired(runs):
    """Mean per-scenario score difference and 95 % bootstrap interval over the
    shared scenarios, for every pair in PAIRS and both challenges; each pair uses
    its own generator seeded with SEED, so every interval is reproducible."""
    import numpy as np
    out = {}
    for a, b in PAIRS:
        for c in ("nr", "r"):
            ra, rb = runs.get(f"{a}/{c}"), runs.get(f"{b}/{c}")
            if not ra or not rb:
                continue
            keys = sorted(ra['scenario_scores'])
            if not keys or set(keys) != set(rb['scenario_scores']):
                raise ValueError(f'{a}-{b}/{c}: different scenario IDs')
            x = np.array([ra["scenario_scores"][k] - rb["scenario_scores"][k] for k in keys])
            if not np.isfinite(x).all():
                raise ValueError(f'{a}-{b}/{c}: nonfinite paired scores')
            rng = np.random.default_rng(SEED)
            boot = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
            out[f"{a}-{b}/{c}"] = dict(n=len(x), mean=float(x.mean()), ci=[float(np.percentile(boot, 2.5)),
                                                                          float(np.percentile(boot, 97.5))])
    return out


def validate_runs(runs, expected):
    required = {f'{planner}/{mode}' for planner in PLANNERS if planner != 'log_future_planner' for mode in ('nr', 'r')}
    required.update(f'{key.rsplit("/", 1)[0]}/{mode}' for key in runs for mode in ('nr', 'r'))
    missing = required - runs.keys()
    if missing:
        raise ValueError(f'Missing official runs: {sorted(missing)}')
    if len(expected) != 435:
        raise ValueError('Expected the canonical 435 mini scenario IDs')
    for key, row in runs.items():
        scores = row['scenario_scores']
        if (row['n'] != len(expected) or set(scores) != expected or not np.isfinite(list(scores.values())).all()
                or not np.isfinite(row['score'])):
            raise ValueError(f'{key}: incorrect cohort or nonfinite scores')


def write_report(destination, out):
    if destination.exists():
        previous = json.loads(destination.read_text())['runs']
        missing = previous.keys() - out['runs'].keys()
        if missing:
            raise ValueError(f'Refusing to remove archived runs {sorted(missing)}; choose a new --out')
    encoded = json.dumps(out, indent=1, allow_nan=False)
    with tempfile.NamedTemporaryFile(mode='w', dir=destination.parent, delete=False) as pending:
        try:
            pending.write(encoded)
            pending.close()
            os.replace(pending.name, destination)
        finally:
            Path(pending.name).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(OUT))
    parser.add_argument('--paired-only', action='store_true')
    parser.add_argument('--add-tuned', metavar='DIR', help='directory holding exp/off_<planner>_<nr|r> of the tuned defaults')
    args = parser.parse_args(argv)
    if args.add_tuned:
        return add_tuned(args.out, args.add_tuned)
    expected = set(json.loads(Path(REFERENCE).read_text())['runs']['pdm_closed_planner/nr']['scenario_scores'])
    if args.paired_only:
        with args.out.open() as f:
            out = json.load(f)
        validate_runs(out['runs'], expected)
        out["paired"] = paired(out["runs"])
        write_report(args.out, out)
        for k, v in out["paired"].items():
            pair, mode = k.rsplit('/', 1)
            contrast = ' minus '.join(planner_label(key.removesuffix('_planner')) for key in pair.split('-'))
            print(f"{contrast} ({mode}): {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
        return
    out = {"note": "official nuPlan CLS on the Val14 scenario types of the nuPlan mini logs", "runs": {}}
    for p, c in run_keys():
        d, run = load(f"off_{p}_{c}")
        if d is None:
            if p != 'log_future_planner':
                raise ValueError(f'Missing official run: {p}/{c}')
            continue
        out["runs"][f"{p}/{c}"] = run_record(d, run, EXP, p)
    validate_runs(out['runs'], expected)
    out["paired"] = paired(out["runs"])
    write_report(args.out, out)
    rows = []
    for k, v in out["runs"].items():
        planner_id = k.partition('_planner')[0]
        rows.append(dict(planner=planner_label(planner_id), run=k, n=v["n"], score=round(v["score"], 4),
                         **{m[:14]: round(v["metrics"][m], 3) for m in METRICS}))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
