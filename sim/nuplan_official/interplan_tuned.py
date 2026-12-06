"""Archive of the tuned interPlan runs: both cohorts, all arms, with the development / hold-out split.

  python -m nuplan_official.interplan_tuned --root <run dir> --out interplan_tuned.json

`<run dir>/<cohort>/summary.json` (verified by the driver) and `<run dir>/<cohort>/exp/ip_<arm>/` hold the runs of the
`interplan10` (80 scenarios) and `benchmark_scenarios` (335) cohorts. Per cohort: the mean score and failure counts of
every arm, paired differences with 95 % intervals from resampling whole logs, and, for the 335 scenarios, the same arms
on the development bases and on the hold-out bases (`interplan_dev_bases.txt`, `interplan_holdout_bases.txt`).
"""
from __future__ import annotations

import argparse
import json
import os
import re

from nuplan_official.val14_paired import breakdown, compare, load_arm, restrict, summarize

HERE = os.path.dirname(os.path.abspath(__file__))
COHORTS = {"interplan10": 80, "benchmark_scenarios": 335}
ARMS = {"hae": "HAE-Sync", "async_hae": "HAE-Async", "no_hae": "No HAE", "ssc": "SSC", "idm": "IDM",
        "pdm_closed": "PDM-Closed", "hae_bypass": "HAE-Sync, static bypass", "ssc_bypass": "SSC, static bypass"}
PAIRS = (("hae", "pdm_closed"), ("hae", "ssc"), ("hae", "idm"), ("hae", "no_hae"), ("hae", "async_hae"),
         ("hae_bypass", "hae"), ("ssc_bypass", "ssc"))


def bases(name):
    text = open(os.path.join(HERE, name)).read()
    return sorted({tok for tok in re.split(r"[,\s]+", text) if tok and not tok.startswith("#")})


def cohort_tables(root, cohort):
    out = os.path.join(root, cohort)
    summary = json.load(open(os.path.join(out, "summary.json")))
    if summary.get("status") != "complete" or summary["scenarios"] != COHORTS[cohort]:
        raise SystemExit(f"{cohort}: summary.json is not a complete {COHORTS[cohort]}-scenario run")
    tables = {}
    for key in ARMS:
        info = summary["arms"][key]
        if info["status"] != "verified" or info["scored"] != COHORTS[cohort]:
            raise SystemExit(f"{cohort}/{key}: not verified with {COHORTS[cohort]} scores")
        table = load_arm(os.path.join(out, "exp", f"ip_{key}"))
        if abs(100 * table.score.mean() - info["score_100"]) > 1e-6:
            raise SystemExit(f"{cohort}/{key}: table mean differs from summary.json")
        tables[key] = table
    index = tables["hae"].index
    if any(not t.index.equals(index) for t in tables.values()):
        raise SystemExit(f"{cohort}: arms do not cover the same scenario IDs")
    return summary, tables


def block(tables, subset=None):
    use = (lambda t: restrict(t, subset)) if subset else (lambda t: t)
    arms = {key: {"label": label, **summarize(use(tables[key]))} for key, label in ARMS.items()}
    pairs = {f"{a} minus {b}": compare(use(tables[b]), use(tables[a])) for a, b in PAIRS}
    return {"arms": arms, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    dev, hold = bases("interplan_dev_bases.txt"), bases("interplan_holdout_bases.txt")
    out = {"design": "interPlan runs of the tuned planner configurations (the defaults of `hae_planner`, "
                     "`async_hae_planner`, `no_hae_planner`), PDM-Closed, IDM and SSC, one run per arm, reactive agents, "
                     "official aggregator tables; the two `_bypass` arms switch on `static_bypass`. Intervals resample "
                     "whole logs (5000 draws, seed 0). The 335 scenarios come from 14 base scenarios, not 335 "
                     "independent drives.", "cohorts": {}}
    for cohort in COHORTS:
        summary, tables = cohort_tables(args.root, cohort)
        entry = {"scenarios": COHORTS[cohort], "revision": summary["revision"], **block(tables)}
        if cohort == "benchmark_scenarios":
            entry["development"] = {"bases": dev, **block(tables, dev)}
            entry["holdout"] = {"bases": hold, **block(tables, hold)}
            entry["breakdown"] = {key: breakdown(tables[key]) for key in ("hae", "pdm_closed")}
        out["cohorts"][cohort] = entry
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
