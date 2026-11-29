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

import glob
import json
import os
import re

import pandas as pd

EXP = os.path.join(os.environ.get("NUPLAN_EXP_ROOT", os.path.expanduser("~/data/nuplan/exp")), "exp")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "official_results.json")
PLANNERS = ["pdm_closed_planner", "idm_planner", "log_future_planner", "hae_planner",
            "async_hae_planner", "no_hae_planner", "ssc_planner"]
BASELINES = ("pdm_closed_planner", "idm_planner", "log_future_planner")   # devkit / tuplan_garage planners
MULTIPLIERS = ["no_ego_at_fault_collisions", "drivable_area_compliance",
               "driving_direction_compliance", "ego_is_making_progress"]
METRICS = MULTIPLIERS + ["time_to_collision_within_bound", "ego_progress_along_expert_route",
                         "speed_limit_compliance", "ego_is_comfortable"]


ABLATION = re.compile(r"off_((?:no_)?hae_planner_c[\d.]+_[\d.]+)_(nr|r)")


def run_keys():
    """(planner, challenge) of every run to summarise: the matrix, then the comfort-limit
    ablation runs off_<planner>_c<a_max>_<j_max>_<nr|r> (run_official.sh overrides)."""
    keys = [(p, c) for p in PLANNERS for c in ("nr", "r")]
    found = (ABLATION.fullmatch(os.path.basename(d)) for d in glob.glob(os.path.join(EXP, "off_*_c*_*_*")))
    return keys + sorted(m.groups() for m in found if m)


def load(name):
    """Aggregated metrics of the newest COMPLETE run of an experiment (one with an
    aggregator parquet). An incomplete newest run (failed, interrupted, running)
    used to drop the planner from the results silently; now the next older complete
    run is used, with a warning."""
    runs = sorted(glob.glob(os.path.join(EXP, name, "*", "*", "")))
    for i, run in enumerate(reversed(runs)):
        files = glob.glob(os.path.join(run, "aggregator_metric", "*.parquet"))
        if files:
            if i:
                print(f"warning: {name}: newest run {runs[-1]} has no aggregated metrics; using {run}")
            return pd.read_parquet(files[0]), run
    if runs:
        print(f"warning: {name}: no run with aggregated metrics")
    return None, runs[-1] if runs else None


def planner_stats(run):
    """Escape levels, plan latency and wrapper events of the project's planners,
    from the planner statistics stored in every scenario's simulation log."""
    import numpy as np
    from pathlib import Path
    from nuplan.planning.simulation.simulation_log import SimulationLog
    files = glob.glob(os.path.join(run, "simulation_log", "*", "*", "*", "*", "*.msgpack.xz"))
    if not files:                     # simulation logs disabled or removed
        return None
    lat, cycles, any_level, levels, stitched, failures = [], 0, 0, {}, 0, 0
    for f in files:
        st = getattr(SimulationLog.load_data(Path(f)).planner, "stats", None)
        if not st:
            return None
        lat += st["latency_ms"]
        cycles += st["cycles"]
        failures += st.get("failures", 0)
        lv = set(st["levels"]) - {0}
        any_level += bool(lv)
        for v in lv:
            levels[v] = levels.get(v, 0) + 1
        tr = st.get("trace", [])
        stitched += sum(r.get("stitched", False) for r in tr)
    lat = np.asarray(lat)
    return dict(scenarios=len(files), cycles=cycles, plan_failures=failures,
                latency_ms=dict(p50=float(np.percentile(lat, 50)), p99=float(np.percentile(lat, 99)),
                                max=float(lat.max())),
                scenarios_with_escape=any_level / max(1, len(files)),
                scenarios_using_level={str(k): v / len(files) for k, v in sorted(levels.items())},
                stitched_cycle_frac=stitched / max(1, cycles))


def main():
    out = {"note": "official nuPlan CLS on the Val14 scenario types of the nuPlan mini logs", "runs": {}}
    for p, c in run_keys():
        d, run = load(f"off_{p}_{c}")
        if d is None:
            continue
        sc = d[d.log_name.notna()]
        final = d[d.scenario == "final_score"].iloc[0]
        types = d[d.log_name.isna() & (d.scenario != "final_score")]
        out["runs"][f"{p}/{c}"] = dict(
            run=run, n=int(len(sc)), score=float(final.score),
            mean_scenario_score=float(sc.score.mean()),
            metrics={m: float(sc[m].mean()) for m in METRICS},
            zeroed_by={m: float((sc[m] == 0).mean()) for m in MULTIPLIERS},
            per_type={r.scenario_type: dict(n=int(r.num_scenarios), score=float(r.score))
                      for r in types.itertuples()},
            scenario_scores={r.scenario: float(r.score) for r in sc.itertuples()})
        if not p.startswith(BASELINES):
            out["runs"][f"{p}/{c}"]["planner"] = planner_stats(run)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    rows = []
    for k, v in out["runs"].items():
        rows.append(dict(run=k, n=v["n"], score=round(v["score"], 4),
                         **{m[:14]: round(v["metrics"][m], 3) for m in METRICS}))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
