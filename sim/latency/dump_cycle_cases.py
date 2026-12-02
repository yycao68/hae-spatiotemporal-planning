"""Dump HAE-async's complete planning cycles (CoupledAsyncHAE.plan) while replaying a
recorded cycle corpus: each window's curvature, each cycle's inputs, the escape level
the off-loop ladder returned when the loop launched one, Python's primary-loop latency
(info['latency_ms'], which excludes the off-loop escape) and the cycle's outputs, for
the end-to-end C++ test (cpp/tests/cycle_parity.cpp).

Usage (from the repository root, after cycle_profile.py --record <corpus>):
    python3 sim/latency/dump_cycle_cases.py --corpus <corpus> --cycles 100000 --out <cases.txt>

Text format, numbers as Python repr:
    KC <corridor constants> / KQ <QP constants>      (as dump_fast_solve_cases.py)
    KL stall_v clear_range clear_lat l2_ratio clear_cycles clear_cycles_l3 l4_relaunch cooldown escape_ms centripetal_max
       cycle_iters (0: no per-cycle iteration budget)
    W k_hard v_max a_max j_max jl_max w_v w_l w_j w_slack max_iter has_rise rise l1_lambda l1_vref sharp_aeb v_des n
    RS ref_s(n) / KA kappa(n)
    Y t X_lon(3) X_lat(3) allow_lane_change desired_speed latency_ns n_launch [level]
    O M + obstacle lines
    Z rows status escape_level hold_brake lon(rows x 3) lat(rows x 3)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import nuplan_replay as R  # noqa: E402
from cycle_profile import RecordedScenario  # noqa: E402
from dump_corridor_cases import obstacle_line  # noqa: E402


def f(x):
    return repr(float(x))


def vec(xs):
    return " ".join(f(x) for x in np.asarray(xs, float).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cycles", type=int, default=100000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cycle-iters", type=int, default=0, help="per-cycle OSQP iteration budget (0: off)")
    args = ap.parse_args()
    R._init(dict(pred="cv", agents="log", d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
                 planners=["async_hae"], escape_ms=R.ESCAPE_MS_DEFAULT, cycle_iters=args.cycle_iters))
    import scenarios
    import coupled_planner as C
    import planners as PL
    from async_coupled_planner import CoupledAsyncHAE as A
    from common import TripleIntegrator, LANE_WIDTH, A_BUDGET
    model = TripleIntegrator(N=40, dt=0.2)
    out = open(args.out, "w")
    out.write("KC " + " ".join(f(v) for v in (
        scenarios.EGO_HALF_W, scenarios.OBS_HALF_W, scenarios.LAT_BUFFER, scenarios.LON_MARGIN,
        scenarios.LON_HALF, LANE_WIDTH, R.PRED_LAT_T, R.Predicted.V_CAP)) + "\n")
    out.write("KQ " + f"{model.N} " + " ".join(f(v) for v in (
        model.dt, C.SOLVE_MARGIN, C.ROLLOUT_TOL, C.HEADING_TAN, C.LAT_ROAD_LO, C.LAT_ROAD_HI, C.ENTRY_LAT_SCALE,
        C.WHEELBASE, C.STEER_MAX, C.STEER_RATE_MAX, C.STEER_V_FLOOR, A_BUDGET, PL.AEB_RELEASE_REQUEST,
        PL.AEB_FIRST_JERK_MIN)) + "\n")
    H = C.CoupledSingleStageHAE
    out.write(f"KL {f(H.STALL_V)} {f(H.CLEAR_RANGE)} {f(H.CLEAR_LAT)} {f(H.L2_RATIO)} {A.CLEAR_CYCLES} "
              f"{A.CLEAR_CYCLES_L3} {A.L4_RELAUNCH} {A.COOLDOWN} {f(A.ESCAPE_MS)} {f(C.CENTRIPETAL_MAX)} "
              f"{int(A.CYCLE_ITERS or 0)}\n")
    planner_cls = R.make_planners(["async_hae"])["async_hae"]
    cycles = 0
    with gzip.open(os.path.join(args.corpus, "async_hae.jsonl.gz"), "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["type"] == "window":
                if cycles >= args.cycles:
                    break
                window = rec
                planner = planner_cls(model, v_des=rec["v_des"])
                launches = []
                orig = planner._oracle.plan

                def oracle_plan(*a, _orig=orig, _launches=launches, **k):
                    lon, lat, info = _orig(*a, **k)
                    _launches.append(int(info.get("escape_level", 4)))
                    return lon, lat, info
                planner._oracle.plan = oracle_plan
                kw, o = planner.qp._bk_kw, planner._oracle
                rise = kw.get("ref_rise")
                out.write(f"W {kw['k_hard']} {f(kw['v_max'])} {f(kw['a_max'])} {f(kw['j_max'])} {f(kw['jl_max'])} "
                          f"{f(kw['w_v'])} {f(kw['w_l'])} {f(kw['w_j'])} {f(kw['w_slack'])} "
                          f"{planner.qp.prob.settings.max_iter} {int(rise is not None)} "
                          f"{f(rise) if rise is not None else 0} {f(o.L1_LAMBDA)} {f(o.L1_VREF)} "
                          f"{int(bool(o.sharp_aeb))} {f(rec['v_des'])} {len(rec['ref_s'])}\n")
                out.write(f"RS {vec(rec['ref_s'])}\nKA {vec(rec['kappa'])}\n")
                continue
            inp = rec["inputs"]
            scn = RecordedScenario(window, inp)
            before = len(launches)
            lon, lat, info = planner.plan(scn, np.array(inp["X_lon"]), np.array(inp["X_lat"]), inp["t"])
            new = launches[before:]
            assert len(new) <= 1
            out.write(f"Y {f(inp['t'])} {vec(inp['X_lon'])} {vec(inp['X_lat'])} {int(inp['allow_lane_change'])} "
                      f"{f(inp['desired_speed'])} {int(round(info['latency_ms'] * 1e6))} {len(new)}"
                      + (f" {new[0]}" if new else "") + "\n")
            out.write(f"O {len(scn.obstacles)}\n")
            for ob in scn.obstacles:
                out.write(obstacle_line(ob) + "\n")
            lon, lat = np.asarray(lon, float), np.asarray(lat, float)
            out.write(f"Z {len(lon)} {info.get('status', '')} {int(info.get('escape_level', 0))} "
                      f"{int(bool(info.get('hold_brake', False)))} {vec(lon)} {vec(lat)}\n")
            cycles += 1
    print(f"async_hae: {cycles} cycles", flush=True)
    out.close()


if __name__ == "__main__":
    main()
