"""Dump every call HAE-async makes to its off-loop escape ladder (the oracle,
CoupledSingleStageHAE.plan) while replaying a recorded cycle corpus, with the
ladder's level, status, trajectory and time, for the C++ ladder test
(cpp/tests/ladder_parity.cpp). One ladder per window, as in the planner, so its QP
warm starts follow the same sequence.

Usage (from the repository root, after cycle_profile.py --record <corpus>):
    python3 sim/latency/dump_ladder_cases.py --corpus <corpus> --out <cases.txt>

Text format, numbers as Python repr:
    KC <corridor constants> / KQ <QP constants>      (as dump_fast_solve_cases.py)
    KD stall_ds stall_v clear_range clear_lat stall_count l2_ratio l2_gain max_escape_level centripetal_max
    W k_hard v_max a_max j_max jl_max w_v w_l w_j w_slack max_iter has_rise rise l1_lambda l1_vref sharp_aeb v_des n
    RS ref_s(n) / KA kappa(n)
    Y t X_lon(3) X_lat(3) allow_lane_change desired_speed python_ns
    O M + obstacle lines
    Z escape_level status rows lon(rows x 3) lat(rows x 3)
"""
from __future__ import annotations

import argparse
import gzip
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
from dump_corridor_cases import obstacle_line  # noqa: E402
from dump_fast_solve_cases import f, vec  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cycles", type=int, default=1000000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R._init(dict(pred="cv", agents="log", d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
                 planners=["async_hae"], escape_ms=R.ESCAPE_MS_DEFAULT))
    import scenarios
    import coupled_planner as C
    import planners as PL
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
    out.write(f"KD {f(H.STALL_DS)} {f(H.STALL_V)} {f(H.CLEAR_RANGE)} {f(H.CLEAR_LAT)} {H.STALL_COUNT} "
              f"{f(H.L2_RATIO)} {f(H.L2_GAIN)} 4 {f(C.CENTRIPETAL_MAX)}\n")
    planner_cls = R.make_planners(["async_hae"])["async_hae"]
    cycles = calls = 0
    with gzip.open(os.path.join(args.corpus, "async_hae.jsonl.gz"), "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["type"] == "window":
                if cycles >= args.cycles:
                    break
                planner = planner_cls(model, v_des=rec["v_des"])
                o = planner._oracle
                assert o.max_escape_level == 4
                kw = o.qp._bk_kw
                rise = kw.get("ref_rise")
                out.write(f"W {kw['k_hard']} {f(kw['v_max'])} {f(kw['a_max'])} {f(kw['j_max'])} {f(kw['jl_max'])} "
                          f"{f(kw['w_v'])} {f(kw['w_l'])} {f(kw['w_j'])} {f(kw['w_slack'])} "
                          f"{o.qp.prob.settings.max_iter} {int(rise is not None)} "
                          f"{f(rise) if rise is not None else 0} {f(o.L1_LAMBDA)} {f(o.L1_VREF)} "
                          f"{int(bool(o.sharp_aeb))} {f(rec['v_des'])} {len(rec['ref_s'])}\n")
                out.write(f"RS {vec(rec['ref_s'])}\nKA {vec(rec['kappa'])}\n")
                orig = o.plan

                def oracle_plan(scn, X0_lon, X0_lat, t0, _orig=orig, _v_des=rec["v_des"]):
                    start = time.perf_counter_ns()
                    lon, lat, info = _orig(scn, X0_lon, X0_lat, t0)
                    ns = time.perf_counter_ns() - start
                    out.write(f"Y {f(t0)} {vec(np.asarray(X0_lon)[:3])} {vec(np.asarray(X0_lat)[:3])} "
                              f"{int(bool(getattr(scn, 'allow_lane_change', False)))} "
                              f"{f(getattr(scn, 'desired_speed', _v_des))} {ns}\n")
                    out.write(f"O {len(scn.obstacles)}\n")
                    for ob in scn.obstacles:
                        out.write(obstacle_line(ob) + "\n")
                    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
                    out.write(f"Z {int(info.get('escape_level', 0))} {info.get('status', '')} {len(lon)} "
                              f"{vec(lon)} {vec(lat)}\n")
                    nonlocal_calls[0] += 1
                    return lon, lat, info
                o.plan = oracle_plan
                window = rec
                continue
            inp = rec["inputs"]
            planner.plan(RecordedScenario(window, inp), np.array(inp["X_lon"]), np.array(inp["X_lat"]), inp["t"])
            cycles += 1
    out.close()
    print(f"async_hae: {cycles} cycles, {nonlocal_calls[0]} ladder calls", flush=True)


nonlocal_calls = [0]

if __name__ == "__main__":
    main()
