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
        oc, od = cvx.obj_val, direct.obj_val
        worst_obj = max(worst_obj, abs(oc - od) / (abs(oc) + 1e-6))
    print(f"  comparable trials: {compared}/20")
    if compared:
        print(f"  worst max|dX| all states   = {worst_all:.2e}")
        print(f"  worst max|dX| near-horizon = {worst_hard:.2e}  (hard-constrained, must match)")
        print(f"  worst relative full objective gap = {worst_obj:.2e}")
    else:
        print("  equivalence inconclusive: no jointly solved trials")

    # --- 2. timing, on the SAME instances: only those both paths accept ---
    # (before 2026-11-26 each path kept its own accepted set: the CVXPY reference
    # timed its slow SCS fallbacks on hard instances that the direct fast path
    # rejected and dropped, which biased the median speed-up upward)
    print("\n=== per-solve wall time (instances accepted by both paths) ===")
    rng2 = np.random.default_rng(1)
    pairs, n, accepted = [], 300, {"CVXPY reference": 0, "direct OSQP.update": 0}
    for _ in range(n):
        x0, s_lb, s_ub, lt, rv = random_inputs(rng2, 40, s0=rng2.uniform(0, 40))
        Xc, _, tc = cvx.solve(x0, s_lb, s_ub, lt, rv)
        Xd, _, td = fast_solve(x0, s_lb, s_ub, lt, rv)
        accepted["CVXPY reference"] += Xc is not None
        accepted["direct OSQP.update"] += Xd is not None
        if Xc is not None and Xd is not None:
            pairs.append((tc * 1e3, td * 1e3))
    for label, k in accepted.items():
        print(f"  {label:24s} accepted={k}/{n} rejected={n - k}")
    print(f"  jointly accepted {len(pairs)}/{n}")
    if not pairs:
        print("  no jointly accepted instances")
        return
    tc, td = np.array(pairs).T
    for label, ts in (("CVXPY reference", tc), ("direct OSQP.update", td)):
        print(f"  {label:24s} median={np.median(ts):6.2f} ms  p99={np.percentile(ts, 99):6.2f} ms")
    print(f"\nspeedup (median): {np.median(tc) / np.median(td):.1f}x  "
          f"({np.median(tc):.2f} ms -> {np.median(td):.2f} ms per solve)")

if __name__ == "__main__":
    main()
