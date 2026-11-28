"""Check the shipped direct-OSQP coupled QP (coupled_planner.DirectCoupledOSQP, one
factorization reused via osqp.update(q, l, u)) against the CVXPY build
(coupled_planner.CoupledQP), then measure per-cycle wall time of both paths.

Run:  python3 direct_osqp_proto.py
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp
from functools import partial

from common import TripleIntegrator
from coupled_planner import CoupledQP

EXACT_TOL = 1e-4          # direct OSQP's relative objective gap to the interior-point optimum


def exact_objective(qp):
    """Optimum of the problem currently loaded in a CoupledQP (interior point), or None."""
    if not hasattr(qp, "prob") or not hasattr(qp, "_obj_const"):
        return None
    # on the exact problem object: switching qp.prob to CLARABEL re-canonicalized
    # it, and the next timed CVXPY-OSQP sample paid the rebuild (~0.2 s), which
    # inflated the reference's tail in the speed-up section (fifteenth review)
    prob = getattr(qp, "prob_exact", qp.prob)
    try:
        prob.solve(solver=cp.CLARABEL)
        return float(prob.value) + qp._obj_const()
    except cp.error.SolverError:
        return None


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
    gap_cvx, gap_direct = [], []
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
        exact = exact_objective(cvx)
        if exact is not None:
            gap_cvx.append(abs(oc - exact) / abs(exact)); gap_direct.append(abs(od - exact) / abs(exact))
    print(f"  comparable trials: {compared}/20")
    if compared:
        print(f"  worst max|dX| all states   = {worst_all:.2e}")
        print(f"  worst max|dX| near-horizon = {worst_hard:.2e}  (difference of the two backends)")
        print(f"  worst relative full objective gap = {worst_obj:.2e}")
    else:
        print("  equivalence inconclusive: no jointly solved trials")
    status = 0
    if gap_direct:
        # both OSQP paths stop at the same tolerance, so their mutual gap says little about
        # either; the interior-point optimum decides
        print(f"  gap to the exact optimum (Clarabel): CVXPY-OSQP {max(gap_cvx):.2e}, direct OSQP {max(gap_direct):.2e}")
        if max(gap_direct) > EXACT_TOL:
            print(f"  FAIL: direct OSQP is farther than {EXACT_TOL:g} from the exact optimum")
            status = 1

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
        return status
    tc, td = np.array(pairs).T
    for label, ts in (("CVXPY reference", tc), ("direct OSQP.update", td)):
        print(f"  {label:24s} median={np.median(ts):6.2f} ms  p99={np.percentile(ts, 99):6.2f} ms")
    print(f"\nspeedup (median): {np.median(tc) / np.median(td):.1f}x  "
          f"({np.median(tc):.2f} ms -> {np.median(td):.2f} ms per solve)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
