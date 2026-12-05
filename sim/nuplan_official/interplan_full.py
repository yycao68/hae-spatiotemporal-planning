"""Archive of the full interPlan run (`benchmark_scenarios`, 335 scenarios from 14 base scenarios, default planners).

  python -m nuplan_official.interplan_full --root <run dir with summary.json and exp/> --out interplan_full.json

Reads the verified `summary.json` of the overnight run and, per arm, the official aggregator table and the at-fault
collision table. Reports the mean score (out of 100), the scenarios that fail drivable-area compliance, have an at-fault
collision or fail ego_is_making_progress, and paired score differences with 95 % intervals from resampling whole logs.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from nuplan_official.val14_paired import compare, load_arm, summarize

ARMS = {"hae": "HAE-Sync", "async_hae": "HAE-Async", "no_hae": "No HAE", "ssc": "SSC", "idm": "IDM",
        "pdm_closed": "PDM-Closed", "hae_bypass": "HAE-Sync, static bypass", "ssc_bypass": "SSC, static bypass"}
PAIRS = (("hae", "pdm_closed"), ("hae", "ssc"), ("hae", "no_hae"), ("hae", "async_hae"), ("hae_bypass", "hae"),
         ("ssc_bypass", "ssc"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summary = json.load(open(os.path.join(args.root, "summary.json")))
    if summary.get("status") != "complete" or summary["scenarios"] != 335:
        raise SystemExit("summary.json is not a complete 335-scenario run")
    tables, arms = {}, {}
    for key, label in ARMS.items():
        info = summary["arms"][key]
        if info["status"] != "verified" or info["scored"] != 335:
            raise SystemExit(f"arm {key} is not verified with 335 scores")
        table = load_arm(os.path.join(args.root, "exp", f"ip_{key}"))
        if len(table) != 335:
            raise SystemExit(f"arm {key}: {len(table)} scenarios in the aggregator table")
        if abs(100 * table.score.mean() - info["score_100"]) > 1e-6:
            raise SystemExit(f"arm {key}: table mean differs from summary.json")
        tables[key] = table
        arms[key] = {"label": label, **summarize(table)}
    base = tables["hae"]
    if any(not t.index.equals(base.index) for t in tables.values()):
        raise SystemExit("arms do not cover the same scenario IDs")
    pairs = {f"{a} minus {b}": compare(tables[b], tables[a]) for a, b in PAIRS}
    out = {"design": "interPlan `benchmark_scenarios`: 335 modified scenarios from 14 base scenarios (not 335 independent "
                     "drives), test logs, reactive agents, the default planner settings of the revision below "
                     "(the `*_baseline` settings), static bypass off except in the two `_bypass` arms. Intervals "
                     "resample whole logs (5000 draws, seed 0).",
           "revision": summary["revision"], "cohort": summary["cohort"], "arms": arms, "pairs": pairs}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
