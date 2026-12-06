"""Paired comparison of two completed Val14 arms (official aggregator tables), pooled over whole logs.

  python -m nuplan_official.val14_paired --out val14_cutin_relax.json \
      --pair NAME=OLD_EXP_DIR:NEW_EXP_DIR [--pair ...] [--arm LABEL=EXP_DIR ...] [--source SOURCE.json]

An EXP_DIR is `<root>/exp/<run name>` of a verified run: it holds `<job>/<timestamp>/runner_report.parquet`, the
`aggregator_metric` table and `metrics/no_ego_at_fault_collisions.parquet`. For every pair the CLS change (points out of
100) has a 95 % interval from resampling whole logs (5000 draws, seed 0); the counts are scenarios that fail drivable-area
compliance, have at least one at-fault collision, or fail ego_is_making_progress, with the new and lost ones.

The same tables work for interPlan runs. `--bases TOK,TOK,...` (or a file with one token per line) keeps only the
scenarios of those interPlan base scenarios (names `<base token>-<modifier>`), for a development / hold-out split;
`--breakdown` adds, per arm, the failure counts by base scenario and by modifier code (traffic density, navigation
goal, other agents).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

LOG_RESAMPLES = 5000
# interPlan modifier codes: d{l,m,h} traffic density, g{l,r,s} navigation goal, o{a,c,m} other agents' behaviour
MODIFIER = re.compile(r"^d(?P<density>[lmh])g(?P<goal>[lrs])o(?P<agents>[acm])$")


def base_token(scenario) -> str:
    return str(scenario).split("-", 1)[0]


def restrict(arm: pd.DataFrame, bases) -> pd.DataFrame:
    """The rows of the interPlan base scenarios `bases` (scenario names `<base token>-<modifier>`)."""
    bases = set(bases)
    kept = arm.loc[[base_token(name) in bases for name in arm.index]]
    if kept.empty:
        raise ValueError("no scenario of the given base tokens in this run")
    return kept


def _counts(arm: pd.DataFrame) -> dict:
    return dict(n=int(len(arm)), cls=100. * float(arm.score.mean()),
                road_failures=int((arm.drivable_area_compliance == 0).sum()), at_fault_cases=int((arm.events > 0).sum()),
                no_progress=int((arm.ego_is_making_progress == 0).sum()))


def breakdown(arm: pd.DataFrame) -> dict:
    """Failure counts by interPlan base scenario and by each part of the modifier code ('other' if it does not parse)."""
    keys = {"base": [], "density": [], "goal": [], "agents": []}
    for name in arm.index:
        base, _, modifier = str(name).partition("-")
        match = MODIFIER.match(modifier)
        keys["base"].append(base)
        for part in ("density", "goal", "agents"):
            keys[part].append(match.group(part) if match else "other")
    return {part: {value: _counts(arm.loc[[v == value for v in values]]) for value in sorted(set(values))}
            for part, values in keys.items()}


def load_arm(exp_dir: str) -> pd.DataFrame:
    """Per-scenario table of one verified run: score, official metrics, log, type and at-fault event count."""
    reports = glob.glob(exp_dir + "/*/*/runner_report.parquet")
    if len(reports) != 1:
        raise FileNotFoundError(f"{exp_dir}: expected one runner_report.parquet, found {len(reports)}")
    base = reports[0].rsplit("/", 1)[0]
    aggregates = glob.glob(base + "/aggregator_metric/*.parquet")
    if len(aggregates) != 1:
        raise FileNotFoundError(f"{base}: expected one aggregator table, found {len(aggregates)}")
    data = pd.read_parquet(aggregates[0])
    rows = data.loc[data.log_name.notna()].set_index("scenario").sort_index()
    events = pd.read_parquet(base + "/metrics/no_ego_at_fault_collisions.parquet").set_index("scenario_name").sort_index()
    return rows.join(events.number_of_all_at_fault_collisions_stat_value.rename("events"))


def bootstrap(delta: np.ndarray, logs: np.ndarray, draws: int = LOG_RESAMPLES, seed: int = 0):
    rng = np.random.default_rng(seed)
    names = sorted(set(logs))
    groups = [delta[np.flatnonzero(logs == name)] for name in names]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(draws)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def summarize(arm: pd.DataFrame) -> dict:
    return dict(n=int(len(arm)), cls=100. * float(arm.score.mean()),
                road_failures=int((arm.drivable_area_compliance == 0).sum()), at_fault_cases=int((arm.events > 0).sum()),
                no_progress=int((arm.ego_is_making_progress == 0).sum()),
                comfort=float(arm.ego_is_comfortable.mean()), ttc=float(arm.time_to_collision_within_bound.mean()),
                progress=float(arm.ego_progress_along_expert_route.mean()))


def compare(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Paired change from `old` to `new` over the scenarios both runs scored."""
    common = old.index.intersection(new.index)
    if len(common) != len(old) or len(common) != len(new):
        raise ValueError("the two runs do not cover the same scenarios")
    old, new = old.loc[common], new.loc[common]
    delta = 100. * (new.score.values - old.score.values)
    low, high = bootstrap(delta, old.log_name.values)
    road0, road1 = old.drivable_area_compliance == 0, new.drivable_area_compliance == 0
    fault0, fault1 = old.events > 0, new.events > 0
    stuck0, stuck1 = old.ego_is_making_progress == 0, new.ego_is_making_progress == 0
    return dict(n=int(len(common)), delta_cls=float(delta.mean()), ci95=[low, high],
                changed=int((np.abs(delta) > 1e-9).sum()),
                road_failures=[int(road0.sum()), int(road1.sum())], new_road=int((road1 & ~road0).sum()),
                lost_road=int((road0 & ~road1).sum()),
                at_fault_cases=[int(fault0.sum()), int(fault1.sum())], new_at_fault=int((fault1 & ~fault0).sum()),
                lost_at_fault=int((fault0 & ~fault1).sum()),
                no_progress=[int(stuck0.sum()), int(stuck1.sum())], new_no_progress=int((stuck1 & ~stuck0).sum()),
                comfort=[float(old.ego_is_comfortable.mean()), float(new.ego_is_comfortable.mean())],
                ttc=[float(old.time_to_collision_within_bound.mean()), float(new.time_to_collision_within_bound.mean())],
                progress=[float(old.ego_progress_along_expert_route.mean()),
                          float(new.ego_progress_along_expert_route.mean())])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pair", action="append", default=[], metavar="NAME=OLD_EXP_DIR:NEW_EXP_DIR")
    parser.add_argument("--arm", action="append", default=[], metavar="LABEL=EXP_DIR")
    parser.add_argument("--bases", metavar="TOK,TOK,...|FILE",
                        help="interPlan only: keep the scenarios of these base tokens (comma list or a file, one per line)")
    parser.add_argument("--source", metavar="JSON_FILE",
                        help="a JSON object (run directory, source revision, settings, caveat) stored under 'source'")
    parser.add_argument("--breakdown", action="store_true",
                        help="interPlan only: failure counts per arm by base scenario and modifier code")
    args = parser.parse_args(argv)
    bases = None
    if args.bases:
        text = open(args.bases).read() if os.path.isfile(args.bases) else args.bases
        bases = sorted({tok.strip() for tok in re.split(r"[,\s]+", text) if tok.strip() and not tok.startswith("#")})

    def load(path):
        arm = load_arm(path)
        return restrict(arm, bases) if bases else arm

    arms, pairs = {}, {}
    for spec in args.arm:
        label, _, path = spec.partition("=")
        if not label or not path:
            parser.error(f"--arm expects LABEL=EXP_DIR, got {spec!r}")
        arms[label] = load(path)
    for spec in args.pair:
        name, _, rest = spec.partition("=")
        old, _, new = rest.partition(":")
        if not name or not old or not new:
            parser.error(f"--pair expects NAME=OLD_EXP_DIR:NEW_EXP_DIR, got {spec!r}")
        pairs[name] = compare(load(old), load(new))
    out = dict(arms={label: summarize(arm) for label, arm in arms.items()}, pairs=pairs)
    if args.source:
        with open(args.source) as handle:
            out = dict(source=json.load(handle), **out)
    if bases:
        out["bases"] = bases
    if args.breakdown:
        out["breakdown"] = {label: breakdown(arm) for label, arm in arms.items()}
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
