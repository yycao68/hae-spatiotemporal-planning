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


ABLATION = re.compile(r"off_((?:no_)?hae_planner_c[\d.]+_[\d.]+(?:_m[\d.]+)?)_(nr|r)")   # c<a_max>_<j_max>[_m<|a_min|>]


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
    lat, call, cycles, any_level, levels, stitched, failures = [], [], 0, 0, {}, 0, 0
    for f in files:
        st = getattr(SimulationLog.load_data(Path(f)).planner, "stats", None)
        if not st:
            return None
        lat += st["latency_ms"]
        call += st.get("call_ms", [])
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
    # call_ms: the whole planner call. Runs before the 2026-11-29 wrapper fix have no
    # call_ms, and their latency_ms is the whole call (for async HAE: not a
    # primary-loop latency).
    return dict(scenarios=len(files), cycles=cycles, plan_failures=failures,
                latency_ms=pct(lat), call_ms=pct(call) if call else None,
                scenarios_with_escape=any_level / max(1, len(files)),
                scenarios_using_level={str(k): v / len(files) for k, v in sorted(levels.items())},
                stitched_cycle_frac=stitched / max(1, cycles))


PAIRS = [("hae_planner", "pdm_closed_planner"), ("hae_planner", "idm_planner"),
         ("hae_planner", "no_hae_planner"), ("hae_planner", "ssc_planner"),
         ("async_hae_planner", "no_hae_planner"), ("async_hae_planner", "ssc_planner"),
         ("async_hae_planner", "hae_planner")]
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
            keys = sorted(set(ra["scenario_scores"]) & set(rb["scenario_scores"]))
            x = np.array([ra["scenario_scores"][k] - rb["scenario_scores"][k] for k in keys])
            rng = np.random.default_rng(SEED)
            boot = x[rng.integers(0, len(x), size=(N_BOOT, len(x)))].mean(1)
            out[f"{a}-{b}/{c}"] = dict(n=len(x), mean=float(x.mean()), ci=[float(np.percentile(boot, 2.5)),
                                                                          float(np.percentile(boot, 97.5))])
    return out


def main():
    import sys
    if "--paired-only" in sys.argv:          # add the paired intervals to an existing file
        with open(OUT) as f:
            out = json.load(f)
        out["paired"] = paired(out["runs"])
        with open(OUT, "w") as f:
            json.dump(out, f, indent=1)
        for k, v in out["paired"].items():
            print(f"{k:45s} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
        return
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
    out["paired"] = paired(out["runs"])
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
