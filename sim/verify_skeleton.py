"""
Verifier for the original single-stage spatiotemporal framework.

This rewrites the earlier sketch into a test that can actually *verify* (rather
than merely illustrate) the three structural claims, by fixing the two flaws of
the sketch:

  * it builds the QP **once** with cp.Parameter, so the Hessian P is factorized
    a single time and every cycle is a warm re-solve that only updates the
    vectors (q, l, u) -- this is the actual content of the "fixed dynamics
    skeleton" claim, and it lets us time a realistic per-cycle solve; and
  * it makes the optimization genuinely **single-stage / coupled**: longitudinal
    (s) and lateral (l) triple integrators share one decision vector and one
    Hessian, tied by a coupled acceleration-budget constraint (regular octagon
    inscribed in the friction circle, budget_norm(a_s, a_l) <= A_max)
    that a decoupled per-axis QP cannot express.

Claims checked:
  C1  Fixed skeleton  : P is built once; warm re-solve core time is sub-ms.
  C2  Linear-cost HAE : toggling the HAE term changes only q, leaving P
                        byte-identical and the warm-solve latency unchanged.
  C3  Stratification  : 0-2 s bounds are hard; 2-8 s bounds are soft (slack).
  C4  Single-stage    : the coupled cross-axis budget couples the two axes in
                        one QP (the problem is not separable).
  Cut-in              : tightening s_max to an empty hard-zone box returns
                        infeasible (a real cut-in, i.e. an upper-bound wall).

This is an independent structural prototype, not a regression test for the
production QP in coupled_planner.py. Its smaller TOY_BUDGET makes the coupling
demonstration bind; production solver contracts are tested separately.
"""

from __future__ import annotations

import time
import numpy as np
import cvxpy as cp
import scipy.sparse as sp

from common import OCT_T, budget_norm

# Toy kernel budget radius. The octagon leaves more room than the former diamond at the
# same radius (a_s = 3 admits |a_l| up to R_toy - 3 over 0.414), so 3.5 keeps the
# forced lane change of C4 binding (it was 4.0 for the diamond).
TOY_BUDGET = 3.5

class CoupledSpatiotemporalQP:
    def __init__(self, horizon_s=8.0, dt=0.2, ref_v=15.0):
        self.dt = dt
        self.N = int(horizon_s / dt)            # N = 40 nodes
        self.k_hard = int(2.0 / dt)             # 2 s hard/soft boundary
        self.ref_v = ref_v

        # --- fixed dynamics skeleton: constant per-axis triple integrator ---
        A1, B1 = self._triple_integrator(dt)
        self.A = sp.block_diag([A1, A1]).toarray()   # 6x6 (s-block, l-block)
        self.B = sp.block_diag([B1, B1]).toarray()   # 6x2

        self._build_problem()

    @staticmethod
    def _triple_integrator(dt):
        A = np.array([[1, dt, 0.5 * dt ** 2], [0, 1, dt], [0, 0, 1.0]])
        B = np.array([[dt ** 3 / 6.0], [dt ** 2 / 2.0], [dt]])
        return A, B

    def _build_problem(self):
        """Compile the QP ONCE. Only Parameters change between solves, so the
        canonical Hessian P is factorized a single time."""
        N = self.N
        # state indices: s,vs,as = 0,1,2 ; l,vl,al = 3,4,5
        self.X = cp.Variable((6, N + 1), name="X")
        self.U = cp.Variable((2, N), name="U")            # [j_s, j_l]
        self.sig = cp.Variable((2, N - self.k_hard), nonneg=True)  # s/l soft slack

        # Parameters (enter only q, l, u -- never P)
        self.x0 = cp.Parameter(6, name="x0")
        self.s_min = cp.Parameter(N, name="s_min")
        self.s_max = cp.Parameter(N, name="s_max")
        self.l_min = cp.Parameter(N, name="l_min")
        self.l_max = cp.Parameter(N, name="l_max")
        self.c_hae = cp.Parameter(N, name="c_hae")        # HAE linear-cost vector

        w_v, w_j, w_l, w_slack = 1.0, 0.1, 1.0, 1.0e3
        A_budget = TOY_BUDGET                             # coupled accel budget

        cost = 0
        cons = [self.X[:, 0] == self.x0]
        for k in range(N):
            # tracking on the predicted states X[:, 1..N], as the shipped coupled QP
            # (bf49421; the kernel penalized the fixed X[:, 0] and left X[:, N] free)
            cost += w_v * cp.square(self.X[1, k + 1] - self.ref_v)   # speed track
            cost += w_l * cp.square(self.X[3, k + 1])                # stay near lane center
            cost += w_j * cp.sum_squares(self.U[:, k])           # jerk
            cons += [self.X[:, k + 1] == self.A @ self.X[:, k] + self.B @ self.U[:, k]]
            # state limits on the predicted states X[:, 1..N], as the shipped QP
            # (they bound the fixed entry state and left X[:, N] free before)
            cons += [self.X[1, k + 1] >= 0.0, self.X[1, k + 1] <= 33.33]      # speed
            cons += [self.X[2, k + 1] >= -4.0, self.X[2, k + 1] <= 3.0]      # long accel
            # COUPLED single-stage constraint: shared acceleration budget (octagon).
            cons += [cp.abs(self.X[2, k + 1]) + OCT_T * cp.abs(self.X[5, k + 1]) <= A_budget,
                     OCT_T * cp.abs(self.X[2, k + 1]) + cp.abs(self.X[5, k + 1]) <= A_budget]
            if k < self.k_hard:                              # 0-2 s: HARD
                cons += [self.X[0, k + 1] >= self.s_min[k], self.X[0, k + 1] <= self.s_max[k]]
                cons += [self.X[3, k + 1] >= self.l_min[k], self.X[3, k + 1] <= self.l_max[k]]
            else:                                            # 2-8 s: SOFT
                j = k - self.k_hard
                cost += w_slack * cp.sum(self.sig[:, j])
                cons += [self.X[0, k + 1] >= self.s_min[k] - self.sig[0, j],
                         self.X[0, k + 1] <= self.s_max[k] + self.sig[0, j],
                         self.X[3, k + 1] >= self.l_min[k] - self.sig[1, j],
                         self.X[3, k + 1] <= self.l_max[k] + self.sig[1, j]]
        # HAE: pure first-order linear cost on longitudinal station (changes q only)
        cost += self.c_hae @ self.X[0, 1:N + 1]

        self.prob = cp.Problem(cp.Minimize(cost), cons)
        assert self.prob.is_dpp(), "problem must be DPP for parameterized reuse"

    # ----- parameter setters for one cycle -----
    def set_corridor(self, x0, s_lo, s_hi, l_lo, l_hi, c_hae=None):
        self.x0.value = np.asarray(x0, float)
        self.s_min.value = np.asarray(s_lo, float)
        self.s_max.value = np.asarray(s_hi, float)
        self.l_min.value = np.asarray(l_lo, float)
        self.l_max.value = np.asarray(l_hi, float)
        self.c_hae.value = (np.zeros(self.N) if c_hae is None
                            else np.asarray(c_hae, float))

    def solve(self):
        t = time.perf_counter()
        self.prob.solve(solver=cp.OSQP, warm_start=True,
                        eps_abs=5e-4, eps_rel=5e-4, max_iter=10000)
        wall = (time.perf_counter() - t) * 1e3
        stats = self.prob.solver_stats
        core = (stats.solve_time * 1e3) if stats and stats.solve_time else float("nan")
        return self.prob.status, wall, core

    def P_matrix(self):
        """Canonical OSQP Hessian for the current parameter values."""
        data, _, _ = self.prob.get_problem_data(cp.OSQP)
        return np.asarray(data["P"].todense())


def pctl(a, p):
    return float(np.percentile(np.asarray(a, float), p))


def nominal_corridor(p, ego_s=0.0, v=15.0):
    s = ego_s + v * (np.arange(p.N) + 1) * p.dt
    return s - 6.0, s + 6.0, np.full(p.N, -1.5), np.full(p.N, 1.5)


def main():
    np.seterr(all="ignore")
    p = CoupledSpatiotemporalQP()
    x0 = np.array([0.0, 15.0, 0.0, 0.0, 0.0, 0.0])  # s,vs,as, l,vl,al
    s_lo, s_hi, l_lo, l_hi = nominal_corridor(p)

    # warm up (first solve pays the one-time canonicalization/compile)
    p.set_corridor(x0, s_lo, s_hi, l_lo, l_hi)
    st0, wall0, _ = p.solve()
    print(f"first (cold) solve: status={st0}  wall={wall0:.1f} ms  "
          f"(one-time compile/canonicalization)")

    # ---- C1: fixed skeleton -> realistic receding-horizon warm re-solves ----
    # Advance the state along its own plan each cycle (state and corridor move
    # together), so the warm start stays good -- the genuine per-cycle cost.
    walls, cores = [], []
    x = x0.copy(); ego_s = 0.0
    for _ in range(250):
        s = ego_s + p.ref_v * (np.arange(p.N) + 1) * p.dt
        p.set_corridor(x, s - 6.0, s + 6.0, l_lo, l_hi)
        st, wall, core = p.solve()
        walls.append(wall); cores.append(core)
        if p.X.value is not None:
            x = p.X.value[:, 1].copy(); ego_s = float(x[0])   # roll forward one step
    print("\n[C1] Fixed dynamics skeleton (receding-horizon warm re-solves, P factorized once)")
    print(f"   OSQP core solve : p50={pctl(cores,50):.3f} ms  p99={pctl(cores,99):.3f} ms")
    print(f"   cvxpy wall solve: p50={pctl(walls,50):.3f} ms  p99={pctl(walls,99):.3f} ms")
    c1_pass = pctl(cores, 99) < 1.0

    # ---- C2: HAE is a pure linear-cost injection (P identical, latency unchanged) ----
    p.set_corridor(x0, s_lo, s_hi, l_lo, l_hi, c_hae=None)
    p.solve(); P_nom = p.P_matrix()
    p.set_corridor(x0, s_lo, s_hi, l_lo, l_hi, c_hae=np.full(p.N, 25.0))
    p.solve(); P_hae = p.P_matrix()
    dP = float(np.max(np.abs(P_nom - P_hae)))
    lat_nom = [p.set_corridor(x0, s_lo, s_hi, l_lo, l_hi, None) or p.solve()[2]
               for _ in range(60)]
    lat_hae = [p.set_corridor(x0, s_lo, s_hi, l_lo, l_hi, np.full(p.N, 25.0)) or p.solve()[2]
               for _ in range(60)]
    print("\n[C2] HAE level L1 = pure first-order linear-cost injection")
    print(f"   max|P_nominal - P_HAE| = {dP:.3e}  (0 => Hessian untouched)")
    print(f"   core latency  nominal p50={pctl(lat_nom,50):.3f} ms  "
          f"HAE p50={pctl(lat_hae,50):.3f} ms")
    c2_pass = (dP < 1e-12) and abs(pctl(lat_nom, 50) - pctl(lat_hae, 50)) < 0.5

    # ---- C3: temporal stratification (hard 0-2 s, soft 2-8 s) ----
    p.set_corridor(x0, s_lo, s_hi, l_lo, l_hi)
    st, _, _ = p.solve()
    X = p.X.value
    hard = slice(1, p.k_hard + 1)
    hard_viol = max(0., *(float(np.max(np.maximum(X[axis, hard] - upper[:p.k_hard],
                                                  lower[:p.k_hard] - X[axis, hard])))
                          for axis, lower, upper in ((0, s_lo, s_hi), (3, l_lo, l_hi)))) if X is not None else np.inf
    print("\n[C3] Temporal stratification")
    print(f"   max hard-zone (0-2 s) corridor violation = {hard_viol:.2e} m  "
          f"(should be <= solver tol)")
    c3_pass = hard_viol < 5e-3

    # ---- C4: genuinely coupled -- the shared accel budget binds the two axes ----
    # Wide position corridors (non-binding); the vehicle accelerates longitudinally
    # toward ref_v from a low start speed. With NO lateral demand the combined budget
    # stays slack (~a_s only). With a forced lane change the SINGLE octagon budget
    # constraint (budget_norm <= A_max) becomes active, and at the instant lateral grabs the budget the
    # longitudinal axis is squeezed -- a coupling a decoupled per-axis QP cannot express.
    A_max = TOY_BUDGET
    x_acc = np.array([0.0, 4.0, 0.0, 0.0, 0.0, 0.0])
    wide_lo = np.full(p.N, -100.0); wide_hi = np.full(p.N, 300.0)
    free_l_lo = np.full(p.N, -100.0); free_l_hi = np.full(p.N, 100.0)
    p.set_corridor(x_acc, wide_lo, wide_hi, free_l_lo, free_l_hi)   # lateral free
    p.solve(); Xs = p.X.value
    budget_solo = float(np.max(budget_norm(Xs[2], Xs[5]))) if Xs is not None else float("nan")
    # force a lane change (starts at the pinned l=0, then ramps)
    t_grid = (np.arange(p.N) + 1) * p.dt
    l_force = np.clip(0.875 * np.maximum(0.0, t_grid - 0.4), 0.0, 1.4)
    p.set_corridor(x_acc, wide_lo, wide_hi, l_force, free_l_hi)
    p.solve(); Xc = p.X.value
    if Xc is not None:
        budget_lat = float(np.max(budget_norm(Xc[2], Xc[5])))
        kstar = int(np.argmax(np.abs(Xc[5])))            # instant of peak lateral accel
        squeeze = (abs(Xc[2, kstar]), abs(Xc[5, kstar]))
    else:
        budget_lat, squeeze = float("nan"), (float("nan"), float("nan"))
    print(f"\n[C4] Single-stage coupling (shared octagon budget = {A_max})")
    print(f"   peak combined budget norm: no maneuver = {budget_solo:.3f}, "
          f"lane change = {budget_lat:.3f}  (binds at {A_max:.1f} only when coupled)")
    print(f"   at peak lateral accel: |a_s|={squeeze[0]:.3f}, |a_l|={squeeze[1]:.3f}  "
          f"(longitudinal squeezed to the octagon's room left by |a_l|)")
    c4_pass = (np.isfinite(budget_lat) and budget_lat > A_max - 0.05
               and budget_solo < A_max - 0.3)

    # ---- Cut-in: a real upper-bound wall that collapses the hard-zone box ----
    s_cut_hi = s_hi.copy()
    s_cut_hi[:p.k_hard] = 1.0          # wall 1 m ahead within the 0-2 s hard zone
    p.set_corridor(x0, s_lo, s_cut_hi, l_lo, l_hi)
    st_cut, _, _ = p.solve()
    print("\n[Cut-in] s_max wall at 1 m inside the hard zone (v0=15 m/s)")
    print(f"   status = {st_cut}  (expected infeasible: cannot stop within 2 s)")
    cut_pass = st_cut in ("infeasible", "infeasible_inaccurate")

    print("\n================ SUMMARY ================")
    for name, ok in [("C1 fixed-skeleton sub-ms core", c1_pass),
                     ("C2 HAE linear-cost (P untouched)", c2_pass),
                     ("C3 temporal stratification", c3_pass),
                     ("C4 single-stage coupling", c4_pass),
                     ("Cut-in -> infeasible", cut_pass)]:
        print(f"   {'PASS' if ok else 'FAIL'}  {name}")
    print("=========================================")
    return 0 if all((c1_pass, c2_pass, c3_pass, c4_pass, cut_pass)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
