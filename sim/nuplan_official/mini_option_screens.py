"""Pooled paired comparison of option arms on the official-mini development splits.

Each study directory (written by the development runner) holds per-case results
`<split>_<mode>_<arm>.json` with `cases[token] = {score, road, faults, making, progress, comfort, ttc, log}`. For every arm
the script pairs its cases with the base arm's, pools the splits and reports the CLS change (log-cluster bootstrap, 5000
draws, seed 0), road failures, at-fault cases and no-progress scenarios (counts and new/lost), the change of mean route
progress and the comfort and TTC pass rates.

  python -m nuplan_official.mini_option_screens --out mini_option_screens.json --study NAME=DIR:BASE:ARM1,ARM2 ...

The three pooled views are pilot + pilotx (non-reactive), eval non-reactive and eval reactive; a view is skipped when a
study has no such files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Dict, List

import numpy as np

VIEWS = (("pilot_nr", ("pilot", "pilotx"), "nr"), ("eval_nr", ("eval",), "nr"), ("eval_r", ("eval",), "r"))
FIELDS = ("score", "road", "faults", "making", "progress", "comfort", "ttc", "log")


def bootstrap(delta: np.ndarray, logs: List[str], draws: int = 5000, seed: int = 0):
    """95% interval of the mean change, resampling whole logs."""
    rng = np.random.default_rng(seed)
    names = sorted(set(logs))
    groups = [delta[[i for i, log in enumerate(logs) if log == name]] for name in names]
    means = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(draws)]
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def load_cases(directory: str, split: str, mode: str, arm: str):
    path = os.path.join(directory, f"{split}_{mode}_{arm}.json")
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        cases = json.load(handle)["cases"]
    for token, case in cases.items():
        missing = [field for field in FIELDS if field not in case]
        if missing:
            raise ValueError(f"{path}: case {token} lacks {missing}")
    return cases


def pooled(directory: str, splits, mode: str, base: str, arm: str):
    """Paired, pooled cases of base and arm over `splits`, or None when a file is missing."""
    base_cases, arm_cases = {}, {}
    for split in splits:
        a, b = load_cases(directory, split, mode, base), load_cases(directory, split, mode, arm)
        if a is None or b is None:
            if a is None and b is None and split != splits[0]:
                continue
            return None
        if set(a) != set(b):
            raise ValueError(f"{directory}: {split}/{mode} {base} and {arm} cover different cases")
        for token in a:
            base_cases[f"{split}:{token}"], arm_cases[f"{split}:{token}"] = a[token], b[token]
    return (base_cases, arm_cases) if base_cases else None


def compare(base_cases: Dict[str, dict], arm_cases: Dict[str, dict]) -> dict:
    tokens = sorted(base_cases)
    column = lambda cases, key: np.array([cases[t][key] for t in tokens], float)
    delta = 100. * (column(arm_cases, "score") - column(base_cases, "score"))
    logs = [base_cases[t]["log"] for t in tokens]
    low, high = bootstrap(delta, logs)
    road0, road1 = column(base_cases, "road") == 0, column(arm_cases, "road") == 0
    fault0, fault1 = column(base_cases, "faults") > 0, column(arm_cases, "faults") > 0
    stuck0, stuck1 = column(base_cases, "making") == 0, column(arm_cases, "making") == 0
    return {"n": len(tokens), "logs": len(set(logs)), "delta_cls": float(delta.mean()), "ci95": [low, high],
            "changed_cases": int((np.abs(delta) > 1e-9).sum()),
            "road_failures": [int(road0.sum()), int(road1.sum())], "new_road": int((road1 & ~road0).sum()),
            "at_fault_cases": [int(fault0.sum()), int(fault1.sum())], "new_at_fault": int((fault1 & ~fault0).sum()),
            "lost_at_fault": int((fault0 & ~fault1).sum()),
            "no_progress": [int(stuck0.sum()), int(stuck1.sum())], "new_no_progress": int((stuck1 & ~stuck0).sum()),
            "progress_delta": float(column(arm_cases, "progress").mean() - column(base_cases, "progress").mean()),
            "comfort": [float(column(base_cases, "comfort").mean()), float(column(arm_cases, "comfort").mean())],
            "ttc": [float(column(base_cases, "ttc").mean()), float(column(arm_cases, "ttc").mean())]}


def study(name: str, directory: str, base: str, arms: List[str]) -> dict:
    manifest = os.path.join(directory, "manifest.json")
    digest = hashlib.sha256(open(manifest, "rb").read()).hexdigest() if os.path.exists(manifest) else None
    result = {"name": name, "source_run": os.path.basename(os.path.normpath(directory)), "manifest_sha256": digest,
              "base": base, "arms": {}}
    for arm in arms:
        views = {}
        for view, splits, mode in VIEWS:
            pair = pooled(directory, splits, mode, base, arm)
            if pair is not None:
                views[view] = compare(*pair)
        if not views:
            raise FileNotFoundError(f"{directory}: no result files for arm {arm} against {base}")
        result["arms"][arm] = views
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--study", action="append", required=True, metavar="NAME=DIR:BASE:ARM1,ARM2")
    args = parser.parse_args(argv)
    studies = []
    for spec in args.study:
        name, _, rest = spec.partition("=")
        parts = rest.split(":")
        if not name or len(parts) != 3 or not all(parts):
            parser.error(f"--study expects NAME=DIR:BASE:ARM1,ARM2, got {spec!r}")
        studies.append(study(name, parts[0], parts[1], parts[2].split(",")))
    with open(args.out, "w") as handle:
        json.dump({"design": "Pooled paired comparisons on Val14-disjoint official-mini development splits "
                             "(pilot + pilotx non-reactive, eval non-reactive, eval reactive); CLS in points out of 100; "
                             "intervals resample whole logs (5000 draws, seed 0).",
                   "studies": studies}, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
