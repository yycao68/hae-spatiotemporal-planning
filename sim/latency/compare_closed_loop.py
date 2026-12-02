"""Compare two planners of one nuPlan replay file window by window (closed loop), e.g.
HAE-async in Python (async_hae) against HAE-async with its primary loop in C++
(cpp_async_hae), and summarize the C++ loop's latency.

Usage (from the repository root):
    python3 sim/latency/compare_closed_loop.py <replay.json> [--a async_hae] [--b cpp_async_hae]

Every per-window result field is compared except timing (lat_ms, backstop_ms) and
the OSQP iteration count (iters), which the replay counts only on a Python QP.
Floats are compared with a relative tolerance of 1e-9.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

SKIP = {"lat_ms", "backstop_ms", "iters"}
# what the planner decided and what happened (compared exactly)
DECISIONS = {"statuses", "levels", "collided", "genuine", "fault_events", "rear_ended", "other_contact",
             "lane_changed", "stop_violation", "hold_brake_cycles", "standstill_l4_cycles", "aeb_cycles",
             "backstop", "n_cycles"}
# continuous outcome metrics (largest absolute difference reported)
CONTINUOUS = {"s_end", "s_err_end", "v_rmse", "avg_v", "max_jerk", "min_gap", "min_ttc", "progress"}


def same(x, y, tol=1e-9):
    if isinstance(x, float) or isinstance(y, float):
        if x is None or y is None:
            return x is y
        if math.isnan(x) and math.isnan(y):
            return True
        if math.isinf(x) or math.isinf(y):
            return x == y
        return abs(x - y) <= tol * max(1.0, abs(x), abs(y))
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(same(a, b, tol) for a, b in zip(x, y))
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k], tol) for k in x)
    return x == y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--a", default="async_hae")
    ap.add_argument("--b", default="cpp_async_hae")
    ap.add_argument("--ignore", default="", help="comma-separated fields to leave out, e.g. backstop (the replay "
                    "counts backstop calls only on a Python QP, so a planner with its ladder in C++ reports none)")
    args = ap.parse_args()
    SKIP.update(x for x in args.ignore.split(",") if x)
    d = json.load(open(args.replay))
    windows = d["windows"]
    fields, bad_windows, shown = {}, 0, 0
    decision_bad, cont = 0, {}
    for w in windows:
        a, b = w[args.a], w[args.b]
        bad = [k for k in a if k not in SKIP and not same(a[k], b.get(k))]
        for k in bad:
            fields[k] = fields.get(k, 0) + 1
            if k in CONTINUOUS and isinstance(a[k], (int, float)) and isinstance(b.get(k), (int, float)):
                cont[k] = max(cont.get(k, 0.0), abs(float(a[k]) - float(b[k])))
        if any(k in DECISIONS for k in bad):
            decision_bad += 1
        if bad:
            bad_windows += 1
            if shown < 10:
                shown += 1
                print(f"{w['log']} t0={w['t0']}: " + ", ".join(
                    f"{k}: {str(a[k])[:50]} | {str(b.get(k))[:50]}" for k in bad[:4]))
    print(f"windows {len(windows)}: identical (all non-timing fields, rel. 1e-9) {len(windows) - bad_windows}, "
          f"differing {bad_windows}" + (f"; fields {fields}" if fields else ""))
    print(f"decision fields ({', '.join(sorted(DECISIONS))}): identical in {len(windows) - decision_bad} of "
          f"{len(windows)} windows")
    if cont:
        print("largest difference of continuous metrics: " + ", ".join(f"{k} {v:.3g}" for k, v in sorted(cont.items())))
    for name in (args.a, args.b):
        lat = np.concatenate([np.asarray(w[name]["lat_ms"], float) for w in windows])
        print(f"{name}: {lat.size} cycles, primary-loop latency p50 {np.percentile(lat, 50):.2f} ms, "
              f"p95 {np.percentile(lat, 95):.2f} ms, p99 {np.percentile(lat, 99):.2f} ms, max {lat.max():.2f} ms")
    for key in ("collided", "genuine"):
        print(f"{key}: {args.a} {sum(bool(w[args.a][key]) for w in windows)}, "
              f"{args.b} {sum(bool(w[args.b][key]) for w in windows)}")


if __name__ == "__main__":
    main()
