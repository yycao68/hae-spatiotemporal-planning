"""Section VI numbers that nuplan_analysis.py does not print: paired differences
between planners (log-clustered bootstrap of the per-window difference, the same
cluster_ci as the rates), all-contact counts, fault kinds, the margin violations
split by lane-change availability, and the main-setting jerk and progress.

Run:  python3 nuplan_section6.py   (reads nuplan_results/<setting>.json,
                                    writes nuplan_results/section6.json)
"""
from __future__ import annotations

import json
import os

import numpy as np

from nuplan_analysis import ADAPTED_PLANNERS, cluster_ci, fault_event_counts, margin_violation, read_paper_replay
from planner_variants import planner_label

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = ["cv_log_d01.66", "cv_log_d01.00", "cv_log_d00.50", "ca_log_d01.66", "cv_idm_d01.66",
            "oracle_log_d01.66"]
PAIRS = [("hae", "no_hae"), ("async_hae", "no_hae"), ("hae", "ssc"), ("async_hae", "ssc"),
         ("async_hae", "hae")]


def setting_report(W):
    ks = [k for k in ("decoupled", "no_hae", "hae", "async_hae", "ssc", "simple_planner", "idm_planner") if k in W[0]]
    out = dict(at_fault_windows={k: int(sum(w[k]["genuine"] for w in W)) for k in ks},
               contact_windows={k: int(sum(w[k]["collided"] for w in W)) for k in ks}, paired={},
               at_fault_events={k: fault_event_counts(w[k] for w in W) for k in ks}, fault_kinds={})
    for a, b in PAIRS:
        if a not in ks or b not in ks:
            continue
        out["paired"][f"{a}-{b}"] = dict(
            at_fault=cluster_ci(W, lambda w: float(w[a]["genuine"]) - float(w[b]["genuine"])),
            margin=cluster_ci(W, lambda w: float(margin_violation(w[a])) - float(margin_violation(w[b]))))
    for k in ks:
        kinds = [(w[k]["coll_info"] or {}).get("kind") for w in W if w[k]["genuine"]]
        out["fault_kinds"][k] = {x: kinds.count(x) for x in sorted(set(kinds), key=str)}
    allowed = [w for w in W if w["allow_lc"]]
    blocked = [w for w in W if not w["allow_lc"]]
    out["margin_violations"] = dict(
        lane_change_allowed=dict(windows=len(allowed), **{k: int(sum(margin_violation(w[k]) for w in allowed)) for k in ks}),
        lane_change_not_allowed=dict(windows=len(blocked), **{k: int(sum(margin_violation(w[k]) for w in blocked)) for k in ks}))
    out["own_lane_changes"] = {k: dict(n=int(sum(w[k]["lane_changed"] for w in W)),
                                       with_violation=int(sum(margin_violation(w[k]) for w in W if w[k]["lane_changed"])))
                               for k in ks}
    out["jerk_progress"] = {k: dict(jerk_p50=float(np.median([w[k]["max_jerk"] for w in W])),
                                    jerk_p99=float(np.percentile([w[k]["max_jerk"] for w in W], 99)),
                                    progress_p50=float(np.median([w[k]["progress"] for w in W if w[k]["progress"] is not None])),
                                    progress_p10=float(np.percentile([w[k]["progress"] for w in W if w[k]["progress"] is not None], 10)))
                            for k in ks}
    return out


def main():
    report = {}
    cohort = None
    directory = os.path.join(HERE, "nuplan_results")
    for s in SETTINGS:
        project, cohort = read_paper_replay(os.path.join(directory, f"{s}.json"), cohort)
        adapted, _ = read_paper_replay(os.path.join(directory, f"official_baselines_{s}.json"), cohort)
        by_window = {(row["log"], row["t0"]): row for row in adapted["windows"]}
        for row in project["windows"]:
            match = by_window[row["log"], row["t0"]]
            row.update({name: match[name] for name in ADAPTED_PLANNERS})
        report[s] = setting_report(project["windows"])
        r = report[s]
        for pair, v in r["paired"].items():
            fmt = lambda c: f"{100 * c[0]:+.2f} pp [{100 * c[1]:+.2f}, {100 * c[2]:+.2f}]"
            contrast = ' minus '.join(planner_label(key) for key in pair.split('-'))
            print(f"  {contrast:24s} at-fault {fmt(v['at_fault'])}  margin {fmt(v['margin'])}")
    with open(os.path.join(HERE, "nuplan_results", "section6.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("wrote nuplan_results/section6.json")


if __name__ == "__main__":
    main()
