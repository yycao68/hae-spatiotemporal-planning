"""Dump every HAE-async fast solve (async_coupled_planner.CoupledAsyncHAE._fast_solve,
the primary loop's compute: candidate corridors, footprint re-solves, merge topology,
the QP) while replaying a recorded cycle corpus, per planner in call order, for the
C++ parity test and benchmark (cpp/tests/fast_solve_parity.cpp).

Usage (from the repository root, after cycle_profile.py --record <corpus>):
    python3 sim/latency/dump_fast_solve_cases.py --corpus <corpus> --cycles 2000 --out <cases.txt>

Text format, numbers as Python repr:
    KC <corridor constants, as dump_corridor_cases.py's K line without N dt>
    KQ <QP constants, as dump_qp_cases.py's K line>
    P id k_hard v_max a_max j_max jl_max w_v w_l w_j w_slack max_iter has_rise rise l1_lambda l1_vref sharp_aeb
    F id mode v_des t0 x6(6) allow_lane_change python_ns
    OF alat_offset(N+1)
    O M, then M obstacle lines (dump_corridor_cases.py format)
    R has_X sharp brake [X .. 6(N+1), row-major]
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


def f(x):
    return repr(float(x))


def vec(xs):
    return " ".join(f(x) for x in np.asarray(xs, float).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cycles", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R._init(dict(pred="cv", agents="log", d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
                 planners=["async_hae"], escape_ms=R.ESCAPE_MS_DEFAULT))
    import scenarios
    import coupled_planner as C
    import planners as PL
    from async_coupled_planner import CoupledAsyncHAE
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
    original = CoupledAsyncHAE._fast_solve
    ids = {}
    calls = [0]

    def recording(self, scn, X0_lon, t0, x6, mode, v_des):
        if id(self) not in ids or ids[id(self)][0] is not self:
            ids[id(self)] = (self, len(ids) + 1)
            kw, o = self.qp._bk_kw, self._oracle
            rise = kw.get("ref_rise")
            out.write(f"P {ids[id(self)][1]} {kw['k_hard']} {f(kw['v_max'])} {f(kw['a_max'])} {f(kw['j_max'])} "
                      f"{f(kw['jl_max'])} {f(kw['w_v'])} {f(kw['w_l'])} {f(kw['w_j'])} {f(kw['w_slack'])} "
                      f"{self.qp.prob.settings.max_iter} {int(rise is not None)} {f(rise) if rise is not None else 0} "
                      f"{f(o.L1_LAMBDA)} {f(o.L1_VREF)} {int(bool(o.sharp_aeb))}\n")
        assert float(X0_lon[0]) == float(x6[0])
        self._sharp_solution = None
        start = time.perf_counter_ns()
        X, brake = original(self, scn, X0_lon, t0, x6, mode, v_des)
        ns = time.perf_counter_ns() - start
        sharp = X is not None and self._sharp_solution is X
        out.write(f"F {ids[id(self)][1]} {int(mode)} {f(v_des)} {f(t0)} {vec(x6)} "
                  f"{int(bool(getattr(scn, 'allow_lane_change', False)))} {ns}\n")
        out.write(f"OF {vec(self.qp.alat_offset)}\n")
        out.write(f"O {len(scn.obstacles)}\n")
        for ob in scn.obstacles:
            out.write(obstacle_line(ob) + "\n")
        out.write(f"R {int(X is not None)} {int(sharp)} {int(bool(brake))}"
                  + (" " + vec(np.asarray(X, float)) if X is not None else "") + "\n")
        calls[0] += 1
        return X, brake

    CoupledAsyncHAE._fast_solve = recording
    planner_cls = R.make_planners(["async_hae"])["async_hae"]
    cycles = 0
    with gzip.open(os.path.join(args.corpus, "async_hae.jsonl.gz"), "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["type"] == "window":
                if cycles >= args.cycles:
                    break
                window, planner = rec, planner_cls(model, v_des=rec["v_des"])
                continue
            inp = rec["inputs"]
            planner.plan(RecordedScenario(window, inp), np.array(inp["X_lon"]), np.array(inp["X_lat"]), inp["t"])
            cycles += 1
    print(f"async_hae: {cycles} cycles, {calls[0]} fast solves, {len(ids)} planners", flush=True)
    out.close()


if __name__ == "__main__":
    main()
