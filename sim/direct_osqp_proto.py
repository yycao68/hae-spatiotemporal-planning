"""Prototype: drive the coupled QP through OSQP's C API directly (no CVXPY),
reusing one factorization via osqp.update(q, l, u). Verifies the solution matches
the CVXPY build, then measures per-cycle wall time vs the CVXPY/OSQP path.

Run:  python3 direct_osqp_proto.py
"""
from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sp
import osqp

from common import TripleIntegrator
from coupled_planner import CoupledQP, A_BUDGET
from scenarios import EGO_LANE, ADJ_LANE

INF = np.inf


class DirectCoupledOSQP:
    """Same coupled QP as CoupledQP, assembled once as sparse CSC; only q,l,u
    change per cycle through osqp.update (factorization reused)."""

    def __init__(self, model, k_hard=10, v_max=33.33, a_max=3.0,
                 j_max=5.0, jl_max=8.0, w_v=5.0, w_l=4.0, w_j=0.1, w_slack=2.0e3):
        N = model.N
        self.N, self.k_hard = N, k_hard
        self.w_v, self.w_l, self.w_slack = w_v, w_l, w_slack
        Ad = sp.block_diag([model.A, model.A]).toarray()   # 6x6
        Bd = sp.block_diag([model.B, model.B]).toarray()   # 6x2
        M = N - k_hard

        nz = 6 * (N + 1) + 2 * N + M
        self.nz, self.M = nz, M
        xi = lambda k: 6 * k
        ui = lambda k: 6 * (N + 1) + 2 * k
        si = lambda j: 6 * (N + 1) + 2 * N + j
        self.xi, self.ui, self.si = xi, ui, si
        # vectorized index arrays for the fast q/l/u fill
        kk = np.arange(N)
        self.iq_s = 6 * kk          # station (HAE linear cost)
        self.iq_v = 6 * kk + 1      # longitudinal speed (ref tracking)
        self.iq_l = 6 * kk + 3      # lateral offset (target tracking)
        self.iq_sig = si(0) + np.arange(M)

        # --- objective: 0.5 z'P z + q'z, P diagonal (square(v) -> 2*w on diag) ---
        Pd = np.zeros(nz)
        for k in range(N):
            Pd[xi(k) + 1] = 2 * w_v        # longitudinal speed
            Pd[xi(k) + 3] = 2 * w_l        # lateral offset
            Pd[ui(k) + 0] = 2 * w_j        # long jerk
            Pd[ui(k) + 1] = 2 * w_j        # lat jerk
        self.P = sp.diags(Pd).tocsc()
        self.q = np.zeros(nz)              # filled in solve()

        # --- constraints l <= A z <= u, assembled as triplets ---
        rows, cols, vals = [], [], []
        lo, up = [], []
        r = 0

        def add(coeffs, l, u):
            nonlocal r
            for c, v in coeffs:
                rows.append(r); cols.append(c); vals.append(v)
            lo.append(l); up.append(u); r += 1

        # initial state x_0 == x0 (param)
        self.r_init = r
        for d in range(6):
            add([(xi(0) + d, 1.0)], 0.0, 0.0)
        # dynamics x_{k+1} - Ad x_k - Bd u_k == 0
        for k in range(N):
            for d in range(6):
                coeffs = [(xi(k + 1) + d, 1.0)]
                for dd in range(6):
                    if Ad[d, dd] != 0:
                        coeffs.append((xi(k) + dd, -Ad[d, dd]))
                for dd in range(2):
                    if Bd[d, dd] != 0:
                        coeffs.append((ui(k) + dd, -Bd[d, dd]))
                add(coeffs, 0.0, 0.0)
        # per-step simple/coupled constraints
        self.r_accel = []      # rows whose lower bound = amin (param)
        for k in range(N):
            add([(xi(k) + 1, 1.0)], 0.0, v_max)                 # 0 <= vs <= vmax
            self.r_accel.append(r)
            add([(xi(k) + 2, 1.0)], -5.0, a_max)                # amin <= as <= amax (amin param)
            # |as| + |al| <= A_BUDGET  (4 linearizations)
            add([(xi(k) + 2, 1.0), (xi(k) + 5, 1.0)], -INF, A_BUDGET)
            add([(xi(k) + 2, 1.0), (xi(k) + 5, -1.0)], -INF, A_BUDGET)
            add([(xi(k) + 2, -1.0), (xi(k) + 5, 1.0)], -INF, A_BUDGET)
            add([(xi(k) + 2, -1.0), (xi(k) + 5, -1.0)], -INF, A_BUDGET)
            add([(ui(k) + 0, 1.0)], -j_max, j_max)              # long jerk
            add([(ui(k) + 1, 1.0)], -jl_max, jl_max)            # lat jerk
            add([(xi(k + 1) + 3, 1.0)], ADJ_LANE - 1.0, EGO_LANE + 1.0)  # lateral road
        # longitudinal corridor on x_{k+1}[0]
        self.r_corr_hard, self.r_corr_lo, self.r_corr_hi = [], [], []
        for k in range(N):
            if k < k_hard:
                self.r_corr_hard.append(r)
                add([(xi(k + 1) + 0, 1.0)], 0.0, 0.0)           # s_min[k] <= s <= s_max[k]
            else:
                j = k - k_hard
                self.r_corr_lo.append(r)
                add([(xi(k + 1) + 0, 1.0), (si(j), 1.0)], 0.0, INF)   # s + sig >= s_min[k]
                self.r_corr_hi.append(r)
                add([(xi(k + 1) + 0, 1.0), (si(j), -1.0)], -INF, 0.0)  # s - sig <= s_max[k]
        # sig >= 0
        for j in range(M):
            add([(si(j), 1.0)], 0.0, INF)

        self.A = sp.csc_matrix((vals, (rows, cols)), shape=(r, nz))
        self.l = np.array(lo); self.u = np.array(up)
        self.r_accel = np.array(self.r_accel)
        self.r_corr_hard = np.array(self.r_corr_hard, dtype=int)
        self.r_corr_lo = np.array(self.r_corr_lo, dtype=int)
        self.r_corr_hi = np.array(self.r_corr_hi, dtype=int)
        self.core_ms = 0.0
        self.prob = osqp.OSQP()
        self.prob.setup(self.P, self.q, self.A, self.l, self.u, verbose=False,
                        eps_abs=5e-4, eps_rel=5e-4, max_iter=6000, polish=True,
                        eps_prim_inf=1e-8, eps_dual_inf=1e-8, warm_start=True)

    def solve(self, x0_6, s_lb, s_ub, l_target, ref_v, amin=-5.0, c_hae=None):
        N, kh = self.N, self.k_hard
        x0_6 = np.asarray(x0_6, float)
        s_lb = np.maximum(np.asarray(s_lb, float), x0_6[0] - 80.0)
        s_ub = np.minimum(np.asarray(s_ub, float), x0_6[0] + 240.0)
        if np.any(s_lb[:kh] > s_ub[:kh]):
            self.core_ms = 0.0
            return None, "infeasible", 0.0
        c_hae = np.zeros(N) if c_hae is None else np.asarray(c_hae, float)
        ref_v = max(0.0, float(ref_v)); amin = min(0.0, float(amin))

        # q (vectorized)
        q = self.q; q.fill(0.0)
        q[self.iq_v] = -2 * self.w_v * ref_v
        q[self.iq_l] = -2 * self.w_l * float(l_target)
        q[self.iq_s] = c_hae
        q[self.iq_sig] = self.w_slack
        # l, u (vectorized)
        l, u = self.l, self.u
        l[self.r_init:self.r_init + 6] = x0_6
        u[self.r_init:self.r_init + 6] = x0_6
        l[self.r_accel] = amin
        l[self.r_corr_hard] = s_lb[:kh]; u[self.r_corr_hard] = s_ub[:kh]
        l[self.r_corr_lo] = s_lb[kh:N]
        u[self.r_corr_hi] = s_ub[kh:N]

        t0 = time.perf_counter()
        self.prob.update(q=q, l=l, u=u)
        res = self.prob.solve()
        dt = time.perf_counter() - t0
        self.core_ms = res.info.solve_time * 1e3
        if res.info.status_val not in (1, 2):   # solved / solved_inaccurate
            return None, res.info.status, dt
        X = res.x[:6 * (N + 1)].reshape(N + 1, 6).T
        return X, res.info.status, dt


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
        Xd, sd, _ = direct.solve(x0, s_lb, s_ub, lt, rv)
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
    def bench(solver, label, n=300, core=False):
        ts, cores = [], []
        rng2 = np.random.default_rng(1)
        for _ in range(n):
            x0, s_lb, s_ub, lt, rv = random_inputs(rng2, 40, s0=rng2.uniform(0, 40))
            X, st, dt = solver.solve(x0, s_lb, s_ub, lt, rv)
            if X is not None:
                ts.append(dt * 1e3)
                if core:
                    cores.append(solver.core_ms)
        ts = np.array(ts)
        extra = (f"   [OSQP core median={np.median(cores):.2f} ms]" if core else "")
        print(f"  {label:24s} n={len(ts):3d}  median={np.median(ts):6.2f} ms  "
              f"p99={np.percentile(ts,99):6.2f} ms{extra}")
        return np.median(ts)

    print("\n=== per-solve wall time ===")
    mc = bench(cvx, "CVXPY -> OSQP")
    md = bench(direct, "direct OSQP.update", core=True)
    print(f"\nspeedup (median): {mc/md:.1f}x  ({mc:.2f} ms -> {md:.2f} ms per solve)")


if __name__ == "__main__":
    main()
