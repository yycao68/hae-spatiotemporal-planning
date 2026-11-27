"""Latency decomposition: where does the planning cycle time actually go?

The fixed-dynamics-skeleton claim is that the QP Hessian/prediction matrices are
constant, so a warm-started solve should be fast. This script separates:
  (a) the OSQP *core* solve time (what the fixed skeleton actually accelerates),
  (b) the per-call CVXPY parameter-update + canonicalization overhead, and
  (c) the full plan() cycle (homotopy enumeration -> several QP solves -> lateral).

It also counts QP solves per cycle, to see how many solves a single plan triggers.
"""

from __future__ import annotations

import time
import numpy as np

from common import TripleIntegrator
from planners import AxisQP, SingleStage, SingleStageHAE, cruise_reference
from scenarios import make_scenario_B, build_homotopy, EGO_LANE


def pct(a, p):
    return float(np.percentile(np.asarray(a), p))


def profile_single_qp(n=300):
    """One warm-started AxisQP solve in isolation: CVXPY-wall vs OSQP-core."""
    m = TripleIntegrator(N=40, dt=0.2)
    qp = AxisQP(m)
    scn = make_scenario_B()
    homo = build_homotopy(scn, 0.0, 0.0, EGO_LANE, m)
    X0 = np.array([0.0, 16.7, 0.0])
    pref, vref = cruise_reference(0.0, 16.7, m)
    # warm up (compile + warm start)
    for _ in range(10):
        qp.solve(X0, pref, vref, homo.s_lb, homo.s_ub)

    wall, core = [], []
    for _ in range(n):
        t = time.perf_counter()
        _, _, dt_solve = qp.solve(X0, pref, vref, homo.s_lb, homo.s_ub)
        wall.append((time.perf_counter() - t) * 1e3)         # full AxisQP.solve
        core.append(dt_solve * 1e3)                           # prob.solve() only
        # OSQP's own reported solver time, if exposed
    osqp_internal = []
    for _ in range(n):
        qp.solve(X0, pref, vref, homo.s_lb, homo.s_ub)
        info = qp.prob.solver_stats
        if info is not None and getattr(info, "solve_time", None) is not None:
            osqp_internal.append(info.solve_time * 1e3)
    return {
        "AxisQP.solve wall (ms)": (pct(wall, 50), pct(wall, 99)),
        "prob.solve() wall (ms)": (pct(core, 50), pct(core, 99)),
        "OSQP internal solve_time (ms)":
            (pct(osqp_internal, 50), pct(osqp_internal, 99)) if osqp_internal else None,
    }


def profile_plan(planner_cls, n=120):
    """Full plan() cycle latency and number of QP solves per cycle."""
    m = TripleIntegrator(N=40, dt=0.2)
    planner = planner_cls(m)
    scn = make_scenario_B()
    X0l = np.array([0.0, 16.7, 0.0])
    X0t = np.array([0.0, 0.0, 0.0])
    # count solves by wrapping every AxisQP.solve on this planner
    counters = {"n": 0, "axis_ms": 0.0}
    for qp in [planner.lon, planner.lat] + (
            [planner.emergency_lon] if hasattr(planner, "emergency_lon") else []):
        orig = qp.solve
        def wrapped(*a, _orig=orig, **k):
            traj, status, dts = _orig(*a, **k)
            counters["n"] += 1
            counters["axis_ms"] += dts * 1e3
            return traj, status, dts
        qp.solve = wrapped
    # warm up
    planner.plan(scn, X0l, X0t, 0.0)
    counters["n"] = 0; counters["axis_ms"] = 0.0

    full, nsolve, axis_times = [], [], []
    for i in range(n):
        counters["n"] = 0; counters["axis_ms"] = 0.0
        t = time.perf_counter()
        planner.plan(make_scenario_B(), X0l, X0t, 0.0)
        full.append((time.perf_counter() - t) * 1e3)
        nsolve.append(counters["n"])
        axis_times.append(counters["axis_ms"])
    return {
        "plan() wall (ms)": (pct(full, 50), pct(full, 99)),
        "QP solves / cycle": (pct(nsolve, 50), pct(nsolve, 99)),
        "summed AxisQP reported wall time / cycle (ms)": (pct(axis_times, 50), pct(axis_times, 99)),
    }


if __name__ == "__main__":
    np.seterr(all="ignore")
    print("=== one warm-started AxisQP solve (the fixed-skeleton core op) ===")
    for k, v in profile_single_qp().items():
        print(f"  {k:34s} {v}")
    print("\n=== full plan() cycle, Scenario B ===")
    for name, cls in [("SingleStage (no HAE)", SingleStage),
                      ("SingleStageHAE", SingleStageHAE)]:
        print(f"\n[{name}]")
        for k, v in profile_plan(cls).items():
            print(f"  {k:34s} p50={v[0]:.2f}  p99={v[1]:.2f}")
