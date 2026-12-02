"""Dump every corridor construction (scenarios.build_homotopy) the planners make while
replaying a recorded cycle corpus, with its inputs, its outputs and Python's time per
call, for the C++ parity test and benchmark (cpp/tests/corridor_parity.cpp).

Usage (from the repository root, after cycle_profile.py --record <corpus>):
    python3 sim/latency/dump_corridor_cases.py --corpus <corpus> --cycles 4000 --out <cases.txt>

Text format, numbers as Python repr (round-trips exactly):
    K ego_half_w obs_half_w lat_buffer lon_margin lon_half lane_width pred_lat_t v_cap N dt
    C ego_s t0 l_target current_lane merge_step(-1: none) big swept has_rear rear_l has_path has_ego_l ego_l python_ns
    R reach_1 .. reach_N            (if has_rear)
    P path_1 .. path_N              (if has_path)
    O M, then M lines: kind(0 predicted, 1 stop) s0 v0 a0 l0 ldot t_now sh half_w hold_length follows s
    LB s_lb_1 .. s_lb_N
    UB s_ub_1 .. s_ub_N
    H has_hard [s_lb_hard_1 .. s_lb_hard_N]
    G forward_gap0
"""
from __future__ import annotations

import argparse
import gzip
import importlib
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import nuplan_replay as R  # noqa: E402
from cycle_profile import RecordedScenario  # noqa: E402


def f(x):
    return repr(float(x))


def vec(xs, n):
    return " ".join(f(x) for x in np.asarray(xs, float)[:n])


def obstacle_line(ob):
    if isinstance(ob, R.HeldStop):
        return "1 0 0 0 0 0 0 0 0 0 1 " + f(ob.s)
    return " ".join([
        "0", f(ob.s0), f(ob.v0), f(ob.a0), f(ob.l0), f(ob.ldot), f(ob.t_now), f(ob.sh), f(ob.half_w),
        f(ob.hold_length), str(int(bool(getattr(ob, "follows", True)))), "0"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cycles", type=int, default=4000, help="cycles per planner")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R._init(dict(pred="cv", agents="log", d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
                 planners=["hae", "async_hae"], escape_ms=R.ESCAPE_MS_DEFAULT))
    import scenarios
    from common import TripleIntegrator, LANE_WIDTH
    model = TripleIntegrator(N=40, dt=0.2)
    original = scenarios.build_homotopy
    signature = inspect.signature(original)
    out = open(args.out, "w")
    out.write("K " + " ".join(f(v) for v in (
        scenarios.EGO_HALF_W, scenarios.OBS_HALF_W, scenarios.LAT_BUFFER, scenarios.LON_MARGIN,
        scenarios.LON_HALF, LANE_WIDTH, R.PRED_LAT_T, R.Predicted.V_CAP)) + f" {model.N} {f(model.dt)}\n")
    n_cases = [0]

    def recorded(*a, **k):
        start = time.perf_counter_ns()
        h = original(*a, **k)
        ns = time.perf_counter_ns() - start
        b = signature.bind(*a, **k)
        b.apply_defaults()
        p = b.arguments
        N = p["model"].N
        rear, path, ego_l = p["rear"], p["ego_l_path"], p["ego_l"]
        ms = -1 if p["merge_step"] is None else int(p["merge_step"])
        out.write(f"C {f(p['ego_s'])} {f(p['t0'])} {f(p['l_target'])} {f(p['current_lane'])} {ms} {f(p['big'])} "
                  f"{int(bool(p['swept']))} {int(rear is not None)} {f(rear[0]) if rear is not None else 0} "
                  f"{int(path is not None)} {int(ego_l is not None)} {f(ego_l) if ego_l is not None else 0} {ns}\n")
        if rear is not None:
            out.write("R " + vec(rear[1], N) + "\n")
        if path is not None:
            out.write("P " + vec(path, N) + "\n")
        obstacles = p["scn"].obstacles
        out.write(f"O {len(obstacles)}\n")
        for ob in obstacles:
            out.write(obstacle_line(ob) + "\n")
        out.write("LB " + vec(h.s_lb, N) + "\nUB " + vec(h.s_ub, N) + "\n")
        out.write("H 0\n" if h.s_lb_hard is None else "H 1 " + vec(h.s_lb_hard, N) + "\n")
        out.write(f"G {f(h.forward_gap0)}\n")
        n_cases[0] += 1
        return h

    for mod in ("scenarios", "coupled_planner", "async_coupled_planner"):
        m = importlib.import_module(mod)
        if getattr(m, "build_homotopy", None) is original:
            m.build_homotopy = recorded
    classes = R.make_planners(["hae", "async_hae"])
    for name in ("hae", "async_hae"):
        cycles = 0
        with gzip.open(os.path.join(args.corpus, f"{name}.jsonl.gz"), "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                if rec["type"] == "window":
                    if cycles >= args.cycles:
                        break
                    window, planner = rec, classes[name](model, v_des=rec["v_des"])
                    continue
                inp = rec["inputs"]
                planner.plan(RecordedScenario(window, inp), np.array(inp["X_lon"]), np.array(inp["X_lat"]), inp["t"])
                cycles += 1
        print(f"{name}: {cycles} cycles, {n_cases[0]} corridor calls so far", flush=True)
    out.close()


if __name__ == "__main__":
    main()
