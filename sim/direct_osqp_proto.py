"""Check the shipped direct-OSQP coupled QP (coupled_planner.DirectCoupledOSQP, one
factorization reused via osqp.update(q, l, u)) against the CVXPY build
(coupled_planner.CoupledQP), then measure per-cycle wall time of both paths.

Run:  python3 direct_osqp_proto.py
"""
from __future__ import annotations

import numpy as np
from functools import partial

from common import TripleIntegrator
from coupled_planner import CoupledQP


# The QP under study is the SHIPPED one: before 2026-11-26 this file carried its own
# copy of DirectCoupledOSQP, which had fallen behind (no heading rows, steering caps,
# accel floor / ceiling or budget relaxation), so its equivalence check said nothing
# about the code that produces the results.
from coupled_planner import DirectCoupledOSQP   # noqa: E402


def random_inputs(rng, N, s0):
    """A plausible cycle: leader ahead defining a corridor + cut-in noise."""
    ref_v = 16.7
    s_lb = np.full(N, -1e4)
    lead = s0 + 25.0 + np.arange(1, N + 1) * 0.2 * (ref_v - 4.0)
    s_ub = lead - 6.0 + rng.uniform(-1.0, 1.0)
    x0 = np.array([s0, ref_v + rng.uniform(-1, 1), 0., 0., 0., 0.])
    return x0, s_lb, s_ub, 0.0, ref_v


def main():
    np.seterr(all="ignore")
    m = TripleIntegrator(N=40, dt=0.2)
    cvx = CoupledQP(m)
    direct = DirectCoupledOSQP(m)
    fast_solve = partial(direct.solve, backstop=False)
    rng = np.random.default_rng(0)

    def objval(X, lt, rv, w_v=5.0, w_l=4.0):
        # tracking portion of the CoupledQP objective (dominant; jerk term tiny)
        N = X.shape[1] - 1
        return float(sum(w_v * (X[1, k] ** 2 - 2 * rv * X[1, k]) +
                         w_l * (X[3, k] ** 2 - 2 * lt * X[3, k]) for k in range(N)))

    # --- 1. equivalence check (near-horizon hard states must match; far-horizon
    #         soft region may be degenerate, so also compare objective values) ---
    print("=== equivalence (CVXPY vs direct-OSQP) ===")
    worst_all = worst_hard = worst_obj = 0.0
    compared = 0
    kh = 10
    for t in range(20):
        x0, s_lb, s_ub, lt, rv = random_inputs(rng, 40, s0=rng.uniform(0, 40))
        Xc, sc, _ = cvx.solve(x0, s_lb, s_ub, lt, rv)
        Xd, sd, _ = fast_solve(x0, s_lb, s_ub, lt, rv)
        if Xc is None or Xd is None:
            print(f"  trial {t}: cvx={sc} direct={sd} (skip)"); continue
        compared += 1
        worst_all = max(worst_all, float(np.max(np.abs(Xc - Xd))))
        worst_hard = max(worst_hard, float(np.max(np.abs(Xc[:, :kh + 1] - Xd[:, :kh + 1]))))
        oc, od = objval(Xc, lt, rv), objval(Xd, lt, rv)
        worst_obj = max(worst_obj, abs(oc - od) / (abs(oc) + 1e-6))
    print(f"  comparable trials: {compared}/20")
    if compared:
        print(f"  worst max|dX| all states   = {worst_all:.2e}")
        print(f"  worst max|dX| near-horizon = {worst_hard:.2e}  (hard-constrained, must match)")
        print(f"  worst relative objective gap = {worst_obj:.2e}  (same QP if ~0)")
    else:
        print("  equivalence inconclusive: no jointly solved trials")

    # --- 2. timing ---
    def bench(solve, label, n=300):
        ts = []
        rng2 = np.random.default_rng(1)
        for _ in range(n):
            x0, s_lb, s_ub, lt, rv = random_inputs(rng2, 40, s0=rng2.uniform(0, 40))
            X, st, dt = solve(x0, s_lb, s_ub, lt, rv)
            if X is not None:
                ts.append(dt * 1e3)
        print(f"  {label:24s} accepted={len(ts)}/{n} rejected={n - len(ts)}", end="  ")
        if not ts:
            print("no accepted timing samples")
            return None
        print(f"median={np.median(ts):6.2f} ms  p99={np.percentile(ts,99):6.2f} ms")
        return np.median(ts)

    print("\n=== per-solve wall time ===")
    mc = bench(cvx.solve, "CVXPY reference")
    md = bench(fast_solve, "direct OSQP.update")
    if mc is not None and md is not None:
        print(f"\nspeedup (median): {mc/md:.1f}x  ({mc:.2f} ms -> {md:.2f} ms per solve)")


if __name__ == "__main__":
    main()
