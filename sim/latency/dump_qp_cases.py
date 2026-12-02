"""Dump every fast-path QP attempt (coupled_planner.DirectCoupledOSQP._solve_once) the
planners make while replaying a recorded cycle corpus, per QP instance in call order,
for the C++ parity test and benchmark (cpp/tests/qp_parity.cpp).

Usage (from the repository root, after cycle_profile.py --record <corpus>):
    python3 sim/latency/dump_qp_cases.py --corpus <corpus> --cycles 2000 --out <cases.txt>

Text format, numbers as Python repr:
    K N dt solve_margin rollout_tol heading_tan lat_road_lo lat_road_hi entry_lat_scale wheelbase steer_max
      steer_rate_max steer_v_floor a_budget aeb_release_request aeb_first_jerk_min
    Q id k_hard v_max a_max j_max jl_max w_v w_l w_j w_slack max_iter has_rise rise     (a new QP instance)
    A m n nnz, then lines AP .., AI .., AX ..                                            (its matrix, first of a kind)
    S id backstop sharp fraction x0(6) l_target ref_v amin has_c has_hard python_ns      (one attempt)
    LB .. / UB .. / [C ..] / [H ..] / OF ..(N+1)
    X outcome(0 optimal, 1 infeasible_fast, 2 needs_backstop) prechecked osqp_status iter obj
      [steering_ok X .. 6(N+1), row-major]   (optimal only; steering_ok = first_step_steering_ok on this plan)
    B status has_X [X ..]                     (needs_backstop only: the exact backstop's status and plan)
"""
from __future__ import annotations

import argparse
import gzip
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


def vec(xs):
    return " ".join(f(x) for x in np.asarray(xs, float).ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cycles", type=int, default=2000, help="cycles per planner")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    R._init(dict(pred="cv", agents="log", d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
                 planners=["hae", "async_hae"], escape_ms=R.ESCAPE_MS_DEFAULT))
    import coupled_planner as C
    import planners as PL
    from common import TripleIntegrator, A_BUDGET
    model = TripleIntegrator(N=40, dt=0.2)
    out = open(args.out, "w")
    out.write("K " + f"{model.N} " + " ".join(f(v) for v in (
        model.dt, C.SOLVE_MARGIN, C.ROLLOUT_TOL, C.HEADING_TAN, C.LAT_ROAD_LO, C.LAT_ROAD_HI, C.ENTRY_LAT_SCALE,
        C.WHEELBASE, C.STEER_MAX, C.STEER_RATE_MAX, C.STEER_V_FLOOR, A_BUDGET, PL.AEB_RELEASE_REQUEST,
        PL.AEB_FIRST_JERK_MIN)) + "\n")

    solve_once = C.DirectCoupledOSQP.__dict__["_solve_once"]
    signature = inspect.signature(solve_once)
    ids, matrices = {}, set()
    counts = dict(attempts=0)

    def register(qp):
        if id(qp) in ids and ids[id(qp)][0] is qp:
            return ids[id(qp)][1]
        n = len(ids) + 1
        ids[id(qp)] = (qp, n)
        kw = qp._bk_kw
        rise = kw.get("ref_rise")
        out.write(f"Q {n} {kw['k_hard']} {f(kw['v_max'])} {f(kw['a_max'])} {f(kw['j_max'])} {f(kw['jl_max'])} "
                  f"{f(kw['w_v'])} {f(kw['w_l'])} {f(kw['w_j'])} {f(kw['w_slack'])} {qp.prob.settings.max_iter} "
                  f"{int(rise is not None)} {f(rise) if rise is not None else 0}\n")
        key = (kw["k_hard"], kw["v_max"], kw["a_max"], kw["j_max"], kw["jl_max"])
        if key not in matrices:
            matrices.add(key)
            A = qp.A.tocsc()
            A.sort_indices()
            out.write(f"A {A.shape[0]} {A.shape[1]} {A.nnz}\nAP {' '.join(map(str, A.indptr))}\n"
                      f"AI {' '.join(map(str, A.indices))}\nAX {vec(A.data)}\n")
        # OSQP status and iterations of the attempt
        orig = qp.prob.solve

        def solve(*a, **k):
            res = orig(*a, **k)
            qp._last_osqp = (int(res.info.status_val), int(res.info.iter))
            return res
        qp.prob.solve = solve
        return n

    def recording(self, *a, **k):
        n = register(self)
        b = signature.bind(self, *a, **k)
        b.apply_defaults()
        p = b.arguments
        self._last_osqp = None
        backstop_ns = [0, False]
        orig_backstop = self._backstop

        def backstop(*ba, **bk):
            start = time.perf_counter_ns()
            backstop_ns[1] = True
            try:
                return orig_backstop(*ba, **bk)
            finally:
                backstop_ns[0] += time.perf_counter_ns() - start
        self._backstop = backstop
        start = time.perf_counter_ns()
        try:
            states, status, elapsed = solve_once(*b.args, **b.kwargs)
        finally:
            ns = time.perf_counter_ns() - start - backstop_ns[0]
            del self._backstop
        x0 = np.asarray(p["x0_6"], float)
        c_hae, hard = p["c_hae"], p["s_lb_hard"]
        out.write(f"S {n} {int(bool(p['backstop']))} {int(bool(p['sharp_braking']))} "
                  f"{f(self._first_jlat_fraction)} {vec(x0)} {f(p['l_target'])} {f(p['ref_v'])} {f(p['amin'])} "
                  f"{int(c_hae is not None)} {int(hard is not None)} {ns}\n")
        out.write(f"LB {vec(p['s_lb'])}\nUB {vec(p['s_ub'])}\n")
        if c_hae is not None:
            out.write(f"C {vec(c_hae)}\n")
        if hard is not None:
            out.write(f"H {vec(hard)}\n")
        out.write(f"OF {vec(self.alat_offset)}\n")
        osqp = self._last_osqp or (0, 0)
        if backstop_ns[1]:
            outcome = 2
        elif status == "optimal" and states is not None:
            outcome = 0
        else:
            outcome = 1
        out.write(f"X {outcome} {int(self._last_osqp is None)} {osqp[0]} {osqp[1]} "
                  f"{f(self.obj_val) if outcome == 0 else 0}")
        if outcome == 0:
            S = np.asarray(states, float)
            ok = C.first_step_steering_ok(S[:3, 0], S[3:, 0], S[:3, 1], S[3:, 1], model.dt)
            out.write(f" {int(ok)} " + vec(S))
        out.write("\n")
        if outcome == 2:
            out.write(f"B {status} {int(states is not None)}"
                      + (" " + vec(np.asarray(states, float)) if states is not None else "") + "\n")
        counts["attempts"] += 1
        return states, status, elapsed

    C.DirectCoupledOSQP.solve = C.steering_checked(recording)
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
        print(f"{name}: {cycles} cycles, {counts['attempts']} QP attempts so far, {len(ids)} QP instances", flush=True)
    out.close()


if __name__ == "__main__":
    main()
