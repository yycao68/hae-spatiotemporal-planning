"""Where a planner loses CLS against a reference planner (e.g. PDM-Closed) on the same scenarios.

  python -m nuplan_official.gap_breakdown --run EXP_DIR --reference EXP_DIR [--exclude TOKENS_FILE] \
      [--bases BASES_FILE] [--logs] [--out gap.json]

An EXP_DIR is either `<root>/exp/<run name>` holding exactly one `<job>/<timestamp>/` run, or that timestamp directory
itself (for a run name with several). Both runs must cover the same scenarios (after --exclude, a file of scenario
tokens to leave out, e.g. the Val14 tokens for a Val14-disjoint mini set). For interPlan, --bases keeps only the
scenarios of those base scenarios (e.g. interplan_dev_bases.txt), so the hold-out bases are never looked at.

Reported, with points on the 100-point CLS scale:
* the gap and how it is spread: scenarios the reference wins by more than 50 points, by 5-50, and the run's own wins;
* per metric, the change in the run's CLS when that one metric takes the reference's value in every scenario (the
  multipliers zero a scenario; the weighted metrics are progress 5, TTC 5, speed limit 4, comfort 2 of 16). The shares
  overlap, so they do not add up to the gap exactly;
* the gap by scenario type, and the scenarios with each multiplier failure (and whether the reference fails there too);
* comfort: how many scenarios fail each comfort statistic in either run;
* with --logs (slow; needs the run's simulation logs and the map): for each comfort failure whether the planner was in
  recovery (an escape level above 0 or a brake intent in its trace) and, for each drivable-area failure, how far the
  footprint left the road, on which side, the ego's signed offset from the planner's reference line and its heading error
  there (the drivable surface is approximated by roadblocks, roadblock connectors and car parks).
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
WEIGHTS = {"ego_progress_along_expert_route": 5, "time_to_collision_within_bound": 5, "speed_limit_compliance": 4,
           "ego_is_comfortable": 2}
COMFORT = ["ego_lon_acceleration", "ego_lat_acceleration", "ego_jerk", "ego_lon_jerk", "ego_yaw_acceleration",
           "ego_yaw_rate"]
FAILURE = {"collision": "no_ego_at_fault_collisions", "road": "drivable_area_compliance",
           "no_progress": "ego_is_making_progress"}
ROAD_TOLERANCE = 0.3    # m, as the devkit's drivable-area metric


def read_bases(path: str) -> list:
    """Base-scenario tokens of a file: the first word of each line, '#' starts a comment."""
    tokens = []
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if line:
            tokens.append(line.split()[0])
    return tokens


def run_base(path: str) -> str:
    """The timestamp directory of a run (the one holding runner_report.parquet)."""
    if os.path.exists(os.path.join(path, "runner_report.parquet")):
        return path
    found = glob.glob(os.path.join(path, "*", "*", "runner_report.parquet"))
    if len(found) != 1:
        raise FileNotFoundError(f"{path}: expected one run, found {len(found)}; pass the timestamp directory")
    return os.path.dirname(found[0])


def load(base: str) -> pd.DataFrame:
    tables = glob.glob(os.path.join(base, "aggregator_metric", "*.parquet"))
    if len(tables) != 1:
        raise FileNotFoundError(f"{base}: expected one aggregator table, found {len(tables)}")
    data = pd.read_parquet(tables[0])
    return data.loc[data.log_name.notna()].set_index("scenario").sort_index()


def cls(arm: pd.DataFrame) -> pd.Series:
    product = np.prod([arm[m].astype(float) for m in MULTIPLIERS], axis=0)
    weighted = sum(w * arm[m].astype(float) for m, w in WEIGHTS.items()) / sum(WEIGHTS.values())
    return pd.Series(product * weighted, index=arm.index)


def metric_shares(run: pd.DataFrame, ref: pd.DataFrame) -> dict:
    base = cls(run).mean()
    out = {}
    for metric in MULTIPLIERS + list(WEIGHTS):
        swapped = run.copy()
        swapped[metric] = ref[metric]
        out[metric] = dict(share=100. * float(cls(swapped).mean() - base), run=float(run[metric].astype(float).mean()),
                           reference=float(ref[metric].astype(float).mean()),
                           run_zero=int((run[metric] == 0).sum()), reference_zero=int((ref[metric] == 0).sum()))
    return out


def comfort_counts(base: str) -> dict:
    out = {}
    for name in COMFORT:
        path = os.path.join(base, "metrics", f"{name}.parquet")
        if not os.path.exists(path):
            continue
        table = pd.read_parquet(path)
        column = next((c for c in table.columns if c.endswith("within_bounds_stat_value")), None)
        if column is not None:
            out[name] = int((~table[column].astype(bool)).sum())
    return out


def comfort_failures(base: str) -> pd.Series:
    """Per scenario, whether any comfort statistic fails (index: scenario token)."""
    failing = None
    for name in COMFORT:
        path = os.path.join(base, "metrics", f"{name}.parquet")
        if not os.path.exists(path):
            continue
        table = pd.read_parquet(path).set_index("scenario_name")
        column = next((c for c in table.columns if c.endswith("within_bounds_stat_value")), None)
        if column is None:
            continue
        bad = ~table[column].astype(bool)
        failing = bad if failing is None else (failing | bad.reindex(failing.index, fill_value=False))
    return failing if failing is not None else pd.Series(dtype=bool)


def log_details(base: str, run: pd.DataFrame) -> dict:
    """Recovery during comfort failures and the geometry of drivable-area failures, from the simulation logs."""
    import shapely
    from pathlib import Path
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer as Layer
    from nuplan.planning.simulation.simulation_log import SimulationLog

    comfort_bad = comfort_failures(base)
    comfort_bad = set(comfort_bad[comfort_bad].index)
    road_bad = set(run.index[run.drivable_area_compliance < 1])
    comfort, road = [], []
    for path in glob.glob(os.path.join(base, "simulation_log", "**", "*.msgpack.xz"), recursive=True):
        log = SimulationLog.load_data(Path(path))
        token = log.scenario.scenario_name          # the aggregator's key (interPlan: <base token>-<modifier>)
        if token not in run.index or token not in comfort_bad | road_bad:
            continue
        stats = getattr(log.planner, "stats", None) or {}
        trace = stats.get("trace") or []
        if token in comfort_bad:
            recovery = any((c.get("level") or 0) > 0 or c.get("brake_intent") for c in trace) if trace else None
            comfort.append(dict(scenario=token, recovery=recovery))
        if token in road_bad:
            ego = [s.ego_state for s in log.simulation_history.data]
            objects = log.scenario.map_api.get_proximal_map_objects(
                ego[len(ego) // 2].center.point, 150., [Layer.ROADBLOCK, Layer.ROADBLOCK_CONNECTOR, Layer.CARPARK_AREA])
            area = shapely.union_all([o.polygon for group in objects.values() for o in group])
            worst, index, corner = 0., 0, None
            for i, state in enumerate(ego):
                for point in state.car_footprint.all_corners():
                    distance = area.distance(shapely.Point(point.x, point.y))
                    if distance > worst:
                        worst, index, corner = distance, i, (point.x, point.y)
            state = ego[index]
            x, y, heading = state.center.x, state.center.y, state.center.heading
            row = dict(scenario=token, type=run.loc[token].scenario_type, out_m=round(worst, 2),
                       t_s=round(state.time_point.time_s - ego[0].time_point.time_s, 1),
                       speed=round(state.dynamic_car_state.speed, 1),
                       corner_side="left" if np.cos(heading) * (corner[1] - y) - np.sin(heading) * (corner[0] - x) > 0 else "right")
            reference = stats.get("ref_xy")
            if reference and len(reference) > 1:
                line = shapely.LineString(reference)
                s = line.project(shapely.Point(x, y))
                a, b, q = line.interpolate(max(s - 0.5, 0.)), line.interpolate(s + 0.5), line.interpolate(s)
                dx, dy = b.x - a.x, b.y - a.y
                side = np.sign(dx * (y - q.y) - dy * (x - q.x))
                row.update(offset_m=round(float(side * shapely.Point(x, y).distance(q)), 2),
                           heading_error=round(float((heading - np.arctan2(dy, dx) + np.pi) % (2 * np.pi) - np.pi), 2))
                row["toward_offset"] = bool(abs(row["offset_m"]) > 0.2 and (row["offset_m"] > 0) == (row["corner_side"] == "left"))
            if trace:
                t = row["t_s"]
                row["max_level_2s"] = max(((c.get("level") or 0) for c in trace if abs(c["t"] - t) <= 2.), default=0)
            road.append(row)
    return dict(comfort_failures=comfort, road_failures=road,
                comfort_with_recovery=sum(1 for c in comfort if c["recovery"]),
                road_toward_offset=sum(1 for r in road if r.get("toward_offset")),
                road_in_nominal_cycles=sum(1 for r in road if r.get("max_level_2s") == 0))


def breakdown(run_dir: str, ref_dir: str, exclude=(), logs=False, bases=None) -> dict:
    base, ref_base = run_base(run_dir), run_base(ref_dir)
    run, ref = load(base), load(ref_base)
    if bases:
        from .val14_paired import restrict
        run = restrict(run, bases)
    keep = run.index.difference(pd.Index(list(exclude)))
    if not keep.isin(ref.index).all():
        raise ValueError("the reference run does not cover the run's scenarios")
    run, ref = run.loc[keep], ref.loc[keep]
    delta = 100. * (ref.score - run.score)
    types = pd.DataFrame(dict(type=run.scenario_type, delta=delta)).groupby("type").delta.agg(["count", "sum"])
    out = dict(
        n=int(len(run)), run_cls=100. * float(run.score.mean()), reference_cls=100. * float(ref.score.mean()),
        gap=float(delta.mean()),
        spread=dict(reference_by_more_than_50=int((delta > 50).sum()), reference_by_5_to_50=int(((delta > 5) & (delta <= 50)).sum()),
                    run_by_more_than_5=int((delta < -5).sum()),
                    share_more_than_50=float(delta[delta > 50].sum() / delta.sum()) if delta.sum() else None),
        metrics=metric_shares(run, ref),
        by_type={t: dict(n=int(r["count"]), points=float(r["sum"]) / len(run)) for t, r in
                 types.sort_values("sum", ascending=False).iterrows()},
        failures={kind: [dict(scenario=s, type=run.loc[s].scenario_type, reference_fails=bool(ref.loc[s, column] < 1),
                              delta=round(float(delta[s]), 1))
                         for s in run.index[run[column] < 1]] for kind, column in FAILURE.items()},
        largest_losses=[dict(scenario=s, type=run.loc[s].scenario_type, run=round(100 * float(run.loc[s].score), 1),
                             reference=round(100 * float(ref.loc[s].score), 1),
                             run_fails=[k for k, c in FAILURE.items() if run.loc[s, c] < 1] or ["weighted"])
                        for s in delta[delta > 50].sort_values(ascending=False).index],
        comfort=dict(run=comfort_counts(base), reference=comfort_counts(ref_base)))
    if logs:
        out["logs"] = log_details(base, run)
    return out


def report(result: dict) -> str:
    lines = [f"n={result['n']}  run {result['run_cls']:.2f}  reference {result['reference_cls']:.2f}  gap {result['gap']:.2f}"]
    s = result["spread"]
    lines.append(f"reference wins by >50: {s['reference_by_more_than_50']} scenarios ({s['share_more_than_50']:.0%} of the gap); "
                 f"by 5-50: {s['reference_by_5_to_50']}; run wins by >5: {s['run_by_more_than_5']}")
    lines.append("metric (one at a time to the reference's value): share  run / reference  zeros")
    for m, v in result["metrics"].items():
        lines.append(f"  {m:34s} {v['share']:+6.2f}   {v['run']:.3f} / {v['reference']:.3f}   {v['run_zero']} / {v['reference_zero']}")
    lines.append("gap by scenario type (points of the overall CLS):")
    for t, v in list(result["by_type"].items())[:8]:
        lines.append(f"  {t:56s} n={v['n']:3d} {v['points']:+.2f}")
    for kind, rows in result["failures"].items():
        lines.append(f"{kind}: {len(rows)} (reference also fails in {sum(r['reference_fails'] for r in rows)})")
    lines.append(f"comfort failures run {result['comfort']['run']}  reference {result['comfort']['reference']}")
    if "logs" in result:
        g = result["logs"]
        lines.append(f"comfort failures with recovery: {g['comfort_with_recovery']} of {len(g['comfort_failures'])}")
        lines.append(f"road failures toward the ego's offset: {g['road_toward_offset']} of {len(g['road_failures'])}; "
                     f"in nominal cycles (no escape within 2 s): {g['road_in_nominal_cycles']}")
    return "\n".join(lines)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--exclude", help="file of scenario tokens to leave out (whitespace separated)")
    parser.add_argument("--bases", help="interPlan: file of base-scenario tokens to keep (e.g. interplan_dev_bases.txt)")
    parser.add_argument("--logs", action="store_true", help="also read the simulation logs (slow)")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    exclude = open(args.exclude).read().split() if args.exclude else ()
    bases = read_bases(args.bases) if args.bases else None
    result = breakdown(args.run, args.reference, exclude, args.logs, bases)
    if bases:
        result["bases"] = bases
    print(report(result))
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(result, handle, indent=1)
            handle.write("\n")


if __name__ == "__main__":
    main()
