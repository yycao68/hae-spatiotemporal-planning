"""
Summary statistics for the nuPlan runs in nuplan_results/*.json.

  * Rates with 95% cluster-bootstrap CIs, resampling LOGS (windows of one log are
    not independent; 64 logs).
  * HAE triggers against the no-HAE counterfactual (same window, same initial
    state, same agents, same prediction input), split by PURPOSE:
      - safety escapes (any L3 / L4, or an async brake-hold): classified as
        collision-critical   no-HAE has a genuine at-fault contact
        margin-critical      no-HAE has no contact but violates the safety margin
                             (bumper gap < GAP_MIN to an in-lane lead, or TTC < TTC_MIN)
        unnecessary          no-HAE meets both
        and, per class, whether HAE itself recovered;
      - progress escapes (only L1 / L2: stagnation, slow-leader topology): judged
        by the progress gained over no-HAE and the contacts they introduce.
  * Latency, backstop activation / duration and feasibility per planner, and
    latency against the number of obstacles handed to the planner.
Run:  python3 nuplan_analysis.py [files...] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from planner_variants import planner_label

HERE = os.path.dirname(os.path.abspath(__file__))
GAP_MIN, TTC_MIN = 1.0, 1.5
N_BOOT = 2000
# cycles that executed a certified plan; async "escape_brake" / "L4" / "hold_brake"
# are brakes and "hold_track" is a certified fast solve (2026-11-26)
FEASIBLE = {"optimal", "optimal_scs", "optimal_clarabel", "optimal_lateral_settle", "l2_topology", "l3_emergency", "escape_applied", "hold_track"}


ADAPTED_PLANNERS = ("simple_planner", "idm_planner")


def paper_replays():
    primary = ("no_hae", "hae", "async_hae", "ssc")
    for prediction, agents, margin in (("cv", "log", 1.662), ("ca", "log", 1.662), ("cv", "idm", 1.662),
                                       ("cv", "log", 0.5), ("cv", "log", 1.0), ("oracle", "log", 1.662)):
        project = ("decoupled", *primary) if margin == 1.662 else primary
        for prefix, planners in (("", project), ("official_baselines_", ADAPTED_PLANNERS)):
            name = f"{prefix}{prediction}_{agents}_d0{margin:.2f}.json"
            yield name, dict(pred=prediction, agents=agents, d0=margin, lat_buffer=0.2,
                             escape_ms=100., planners=list(planners))


def validate_paper_replay(name, data, reference=None):
    expected = dict(paper_replays())[name]
    config = data["summary"]["config"].copy()
    margin = config.pop("d0", float("nan"))
    if not math.isclose(margin, expected["d0"], rel_tol=0., abs_tol=1e-12) or config != {
            key: value for key, value in expected.items() if key != "d0"}:
        raise ValueError(f"{name}: replay configuration mismatch")
    windows = data["windows"]
    cohort = {(row["log"], row["t0"]) for row in windows}
    if len(cohort) != len(windows):
        raise ValueError(f"{name}: duplicate (log, t0) window")
    if len(cohort) != 1050 or len({log for log, _ in cohort}) != 64:
        raise ValueError(f"{name}: expected 1050 unique windows across 64 logs")
    if reference is not None and cohort != reference:
        raise ValueError(f"{name}: window IDs differ from the reference cohort")
    if any(not isinstance(row.get(planner), dict) for row in windows for planner in expected["planners"]):
        raise ValueError(f"{name}: missing planner result in a window")
    return cohort


def read_paper_replay(path, reference=None):
    with open(path) as source:
        data = json.load(source)
    return data, validate_paper_replay(os.path.basename(path), data, reference)


def cluster_ci(windows, fn, n_boot=N_BOOT, seed=0):
    """Point estimate and 95% CI of mean(fn(window)), resampling logs."""
    logs = sorted({w["log"] for w in windows})
    by = {lg: np.array([fn(w) for w in windows if w["log"] == lg], float) for lg in logs}
    sums = np.array([by[lg].sum() for lg in logs])
    cnts = np.array([len(by[lg]) for lg in logs])
    est = sums.sum() / cnts.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(logs), size=(n_boot, len(logs)))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(est), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def margin_violation(r):
    return r["min_gap"] < GAP_MIN or r["min_ttc"] < TTC_MIN


def fault_event_counts(rows):
    """Count distinct at-fault contacts, not windows; legacy rows lack event lists."""
    total, genuine = 0, 0
    for row in rows:
        events = row.get("fault_events")
        if events is None:
            return {"all": None, "genuine": None}
        total += len(events)
        genuine += sum(event["genuine"] for event in events)
    return {"all": total, "genuine": int(genuine)}


def planner_table(W, key):
    rs = [w[key] for w in W]
    lat = np.concatenate([r["lat_ms"] for r in rs])
    bk = np.concatenate([r["backstop"] for r in rs]).astype(bool)
    bkms = np.concatenate([r["backstop_ms"] for r in rs]) if any(r["backstop_ms"] for r in rs) else np.zeros(0)
    st = np.concatenate([r["statuses"] for r in rs])
    prog = [r["progress"] for r in rs if r["progress"] is not None]
    t = dict(
        genuine_at_fault=cluster_ci(W, lambda w: w[key]["genuine"]),
        any_at_fault=cluster_ci(W, lambda w: w[key]["collided"]),
        at_fault_events=fault_event_counts(rs),
        margin_violation=cluster_ci(W, lambda w: margin_violation(w[key])),
        rear_ended=cluster_ci(W, lambda w: w[key]["rear_ended"]),
        other_contact=cluster_ci(W, lambda w: w[key].get("other_contact", False)),
        # any intervention: an escape level, an async brake-hold, or a native
        # emergency brake (SSC fallback stop, decoupled AEB; aeb_cycles)
        escape_windows=cluster_ci(W, lambda w: bool(w[key]["levels"])
                                  or w[key].get("hold_brake_cycles", 0) > 0
                                  or w[key].get("aeb_cycles", 0) > 0),
        stop_violation=cluster_ci(W, lambda w: w[key].get("stop_violation", False)),
        fault_kinds={k: int(sum(r["genuine"] and (r["coll_info"] or {}).get("kind") == k
                                for r in rs)) for k in ("ahead", "mid_lc", "cut_in")},
        # hold_brake_cycles counts every cycle: the denominator is the replay's
        # cycle count (n_cycles; older rows: lat_ms dropped the first cycle for every
        # planner, so len + 1). Since 8d439b0 only compiling planners drop it, so
        # len(lat_ms) + 1 over-counted one cycle per window.
        hold_brake_cycle_frac=float(sum(r.get("hold_brake_cycles", 0) for r in rs)
                                    / max(1, sum(r.get("n_cycles", len(r["lat_ms"]) + 1) for r in rs))),
        level_windows={f"L{i}": int(sum(i in r["levels"] for r in rs)) for i in range(1, 5)},
        lane_changes=int(sum(r["lane_changed"] for r in rs)),
        progress_median=float(np.median(prog)) if prog else None,
        progress_p10=float(np.percentile(prog, 10)) if prog else None,
        max_jerk_median=float(np.median([r["max_jerk"] for r in rs])),
        latency={q: float(np.percentile(lat, q)) for q in (50, 95, 99)} | {"max": float(lat.max())},
        backstop_cycle_frac=float(bk.mean()),
        backstop_ms={q: float(np.percentile(bkms, q)) for q in (50, 95, 99)} if len(bkms) else None,
        feasible_cycle_frac=float(np.mean([s in FEASIBLE for s in st])) if len(st) else None,
        status_counts={s: int(c) for s, c in zip(*np.unique(st, return_counts=True))},
    )
    nobs = np.concatenate([r["n_obs"] for r in rs])
    bins = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 1000)]
    t["latency_by_obstacles"] = {
        f"{a}-{b - 1}": dict(n=int(((nobs >= a) & (nobs < b)).sum()),
                            p50=float(np.percentile(lat[(nobs >= a) & (nobs < b)], 50)),
                            p99=float(np.percentile(lat[(nobs >= a) & (nobs < b)], 99)))
        for a, b in bins if ((nobs >= a) & (nobs < b)).sum() > 20}
    if any(r["iters"] and max(r["iters"]) > 0 for r in rs):
        it = np.concatenate([r["iters"] for r in rs])
        t["iters"] = {q: float(np.percentile(it, q)) for q in (50, 95, 99)}
    return t


def _safety(r):
    return bool(set(r["levels"]) & {3, 4}) or r.get("hold_brake_cycles", 0) > 0


def _progress_only(r):
    return bool(r["levels"]) and not _safety(r)


def progress_escapes(W, hae_key, base_key="no_hae"):
    ws = [w for w in W if _progress_only(w[hae_key])]
    gain = [w[hae_key]["s_end"] - w[base_key]["s_end"] for w in ws]
    return dict(n=len(ws),
                by_level={f"L{i}": int(sum(i in w[hae_key]["levels"] for w in ws)) for i in (1, 2)},
                progress_gain_median=float(np.median(gain)) if ws else None,
                progress_gain_p10=float(np.percentile(gain, 10)) if ws else None,
                progress_gain_p90=float(np.percentile(gain, 90)) if ws else None,
                hae_collision=int(sum(w[hae_key]["genuine"] for w in ws)),
                base_collision=int(sum(w[base_key]["genuine"] for w in ws)),
                hae_stop_violation=int(sum(w[hae_key].get("stop_violation", False) for w in ws)))


def trigger_classes(W, hae_key, base_key="no_hae"):
    out = {"collision-critical": [], "margin-critical": [], "unnecessary": []}
    for w in W:
        h, b = w[hae_key], w[base_key]
        if not _safety(h):
            continue
        if b["genuine"]:
            c = "collision-critical"
        elif margin_violation(b):
            c = "margin-critical"
        else:
            c = "unnecessary"
        out[c].append(w)
    res = {}
    for c, ws in out.items():
        res[c] = dict(
            n=len(ws),
            hae_recovered=int(sum((not w[hae_key]["genuine"]) and not margin_violation(w[hae_key])
                                  for w in ws)),
            hae_collision=int(sum(w[hae_key]["genuine"] for w in ws)),
            progress_loss_median=float(np.median([w[base_key]["s_end"] - w[hae_key]["s_end"]
                                                  for w in ws])) if ws else None)
    # HAE did not trigger but no-HAE collided (missed) / HAE collided without escape
    res["no_trigger_but_base_collides"] = int(sum((not _safety(w[hae_key])) and w[base_key]["genuine"]
                                                  for w in W))
    return res


def by_tag(W, keys):
    groups = {"stationary/queue": ("stationary", "stationary_in_traffic"),
              "high speed": ("high_magnitude_speed", "near_high_speed_vehicle"),
              "intersection (straight)": ("traversing_intersection", "on_intersection",
                                          "traversing_traffic_light_intersection"),
              "pedestrian / crosswalk": ("near_pedestrian_on_crosswalk", "traversing_crosswalk"),
              "construction": ("near_construction_zone_sign",)}
    out = {}
    for g, tags in groups.items():
        ws = [w for w in W if set(w["tags"]) & set(tags)]
        out[g] = {"n": len(ws)} | {k: int(sum(w[k]["genuine"] for w in ws)) for k in keys}
    return out


def analyse(path):
    with open(path) as source:
        return analyse_data(json.load(source))


def analyse_data(d):
    W = d["windows"]
    keys = d["summary"]["config"]["planners"]
    res = dict(config=d["summary"]["config"], windows=len(W),
               logs=len({w["log"] for w in W}), skipped=d["summary"]["skipped"],
               lane_change_allowed=int(sum(w["allow_lc"] for w in W)),
               by_location=d["summary"]["by_location"])
    res["planners"] = {k: planner_table(W, k) for k in keys} if W else {}
    for hk in ("hae", "async_hae"):
        if hk in keys and "no_hae" in keys:
            res[f"triggers_{hk}"] = trigger_classes(W, hk)
            res[f"progress_escapes_{hk}"] = progress_escapes(W, hk)
    res["by_tag_genuine_at_fault"] = by_tag(W, keys)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--out", help="JSON destination (explicit inputs otherwise only print a summary)")
    args = parser.parse_args()
    directory = os.path.join(HERE, "nuplan_results")
    manifest = dict(paper_replays())
    files = args.files or [os.path.join(directory, name) for name in manifest]
    if len({os.path.basename(f) for f in files}) != len(files):
        parser.error("input basenames must be unique in the JSON report")
    archive = os.path.join(directory, "analysis.json")
    out = args.out or (None if args.files else archive)
    if out and any(os.path.realpath(out) == os.path.realpath(f) for f in files):
        parser.error("output must not replace an input replay")
    if not args.files or (out and os.path.realpath(out) == os.path.realpath(archive)):
        if {os.path.basename(f) for f in files} != set(manifest) or not all(os.path.isfile(f) for f in files):
            raise SystemExit("Canonical analysis needs all 12 paper replay files; output unchanged.")
        allres = {}
        cohort = None
        for filename in files:
            data, cohort = read_paper_replay(filename, cohort)
            allres[os.path.basename(filename)] = analyse_data(data)
    else:
        allres = {os.path.basename(f): analyse(f) for f in files}
    if out:
        with open(out, "w") as f:
            json.dump(allres, f, indent=1)
    for name, r in allres.items():
        print(f"\n=== {name}: {r['windows']} windows / {r['logs']} logs, skipped {r['skipped']}, "
              f"lane change allowed {r['lane_change_allowed']}")
        for k, t in r["planners"].items():
            g = t["genuine_at_fault"]; mv = t["margin_violation"]; e = t["escape_windows"]
            progress = '/'.join('n/a' if t[key] is None else f'{t[key]:.2f}'
                                for key in ('progress_median', 'progress_p10'))
            print(f"  {planner_label(k):10s} at-fault {100*g[0]:5.2f}% [{100*g[1]:.2f},{100*g[2]:.2f}]  "
                  f"margin-viol {100*mv[0]:5.1f}%  escape {100*e[0]:5.1f}%  "
                  f"prog p50/p10 {progress}  "
                  f"lat p50/p99/max {t['latency'][50]:.1f}/{t['latency'][99]:.0f}/{t['latency']['max']:.0f} ms  "
                  f"backstop {100*t['backstop_cycle_frac']:.1f}%  LC {t['lane_changes']}  "
                  f"stop-viol {100*t['stop_violation'][0]:.1f}%  kinds {t['fault_kinds']}")
        for hk in ("hae", "async_hae"):
            if f"triggers_{hk}" in r:
                print(f"  safety triggers {planner_label(hk)}: {r[f'triggers_{hk}']}")
                print(f"  progress escapes {planner_label(hk)}: {r[f'progress_escapes_{hk}']}")


if __name__ == "__main__":
    main()
