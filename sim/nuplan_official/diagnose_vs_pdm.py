"""Where a planner's official nuPlan score (CLS) falls short of a reference planner's
(PDM-Closed), scenario by scenario, from two completed devkit runs on the same scenarios.

    ~/nuplan-env/bin/python sim/nuplan_official/diagnose_vs_pdm.py <our_run_dir> <reference_run_dir> [--out x.json]

A run directory is the devkit's timestamped output folder (the one holding
aggregator_metric/ and metrics/). Reported:
* the CLS of both and the per-metric means;
* for each metric, the gain in our mean CLS if that metric alone took the reference
  planner's value in every scenario (the CLS recomputed from the metrics:
  multipliers no_ego_at_fault_collisions, drivable_area_compliance,
  driving_direction_compliance, ego_is_making_progress times the weighted average of
  time_to_collision_within_bound (5), ego_progress_along_expert_route (5),
  speed_limit_compliance (4), ego_is_comfortable (2));
* comfort failures by component (which bound was broken), ours and the reference's;
* the scenario types where each multiplier fails.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

MULTIPLIERS = ["no_ego_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
               "ego_is_making_progress"]
WEIGHTED = {"time_to_collision_within_bound": 5.0, "ego_progress_along_expert_route": 5.0,
            "speed_limit_compliance": 4.0, "ego_is_comfortable": 2.0}
COMFORT = ["ego_lon_acceleration", "ego_lat_acceleration", "ego_jerk", "ego_lon_jerk", "ego_yaw_acceleration",
           "ego_yaw_rate"]


def scenarios(run):
    files = glob.glob(os.path.join(run, "aggregator_metric", "*.parquet"))
    if len(files) != 1:
        raise SystemExit(f"{run}: expected one aggregator file, found {len(files)}")
    a = pd.read_parquet(files[0])
    return a[a.log_name.notna()].set_index("scenario")


def cls(df):
    mult = np.prod([df[m].astype(float).values for m in MULTIPLIERS], axis=0)
    wavg = sum(w * df[m].astype(float).values for m, w in WEIGHTED.items()) / sum(WEIGHTED.values())
    return mult * wavg


def comfort_failures(run):
    """scenario -> list of comfort components out of bounds."""
    out = {}
    for comp in COMFORT:
        path = os.path.join(run, "metrics", f"{comp}.parquet")
        if not os.path.exists(path):
            continue
        m = pd.read_parquet(path)
        cols = [c for c in m.columns if c.endswith("within_bounds_stat_value")]
        for _, row in m.iterrows():
            ok = all(bool(row[c]) for c in cols if row[c] is not None)
            if not ok:
                out.setdefault(row["scenario_name"], []).append(comp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("reference")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a, b = scenarios(args.ours), scenarios(args.reference)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    report = {"scenarios": int(len(common))}
    for name, df in (("ours", a), ("reference", b)):
        recomputed = cls(df)
        report[f"cls_{name}"] = float(df["score"].astype(float).mean())
        report[f"recompute_max_abs_diff_{name}"] = float(np.max(np.abs(recomputed - df["score"].astype(float).values)))
    print(f"scenarios {len(common)}; CLS ours {report['cls_ours']:.4f}, reference {report['cls_reference']:.4f}, "
          f"gap {report['cls_reference'] - report['cls_ours']:.4f} (recomputed CLS matches the devkit's to "
          f"{max(report['recompute_max_abs_diff_ours'], report['recompute_max_abs_diff_reference']):.1e})")

    print("\nmetric                              ours     ref   gain if ours took ref's value   scenarios worse / better")
    gains = {}
    base = cls(a).mean()
    for m in MULTIPLIERS + list(WEIGHTED):
        swapped = a.copy()
        swapped[m] = b[m]
        gain = cls(swapped).mean() - base
        worse = int((a[m].astype(float) < b[m].astype(float) - 1e-9).sum())
        better = int((a[m].astype(float) > b[m].astype(float) + 1e-9).sum())
        gains[m] = dict(ours=float(a[m].astype(float).mean()), reference=float(b[m].astype(float).mean()),
                        gain=float(gain), worse=worse, better=better)
        print(f"{m:34s} {gains[m]['ours']:6.3f}  {gains[m]['reference']:6.3f}   {gain:+.4f}"
              f"{'':24s}{worse:4d} / {better:<4d}")
    report["metrics"] = gains

    print("\nmultiplier failures (value < 1) by scenario type, ours / reference:")
    types = {}
    for m in MULTIPLIERS:
        fa = a[a[m].astype(float) < 1.0]
        fb = b[b[m].astype(float) < 1.0]
        ta, tb = fa.scenario_type.value_counts(), fb.scenario_type.value_counts()
        types[m] = {t: [int(ta.get(t, 0)), int(tb.get(t, 0))] for t in sorted(set(ta.index) | set(tb.index))}
        print(f"  {m}: {len(fa)} / {len(fb)}")
        for t, (x, y) in sorted(types[m].items(), key=lambda kv: -kv[1][0]):
            print(f"      {t:45s} {x:3d} / {y}")
    report["multiplier_failures_by_type"] = types

    ca, cb = comfort_failures(args.ours), comfort_failures(args.reference)
    ca = {k: v for k, v in ca.items() if k in common}
    cb = {k: v for k, v in cb.items() if k in common}
    comp = {c: [sum(c in v for v in ca.values()), sum(c in v for v in cb.values())] for c in COMFORT}
    print(f"\ncomfort failures: ours {len(ca)}, reference {len(cb)} scenarios; by component (ours / reference):")
    for c, (x, y) in comp.items():
        print(f"  {c:24s} {x:4d} / {y}")
    only = {}
    for v in ca.values():
        if len(v) == 1:
            only[v[0]] = only.get(v[0], 0) + 1
    print("  ours, scenarios failing on exactly one component: " + ", ".join(f"{k} {n}" for k, n in only.items()))
    report["comfort"] = dict(ours=len(ca), reference=len(cb), by_component=comp, single_component=only)
    report["drivable_area_failures"] = sorted(a.index[a["drivable_area_compliance"].astype(float) < 1.0].tolist())
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
