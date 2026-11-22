"""Scenario C under variants of L1: which part restores progress, and is lambda insensitive?"""
import sys, numpy as np; np.seterr(all="ignore"); sys.path.insert(0, '.')
import coupled_planner as cpm
from common import TripleIntegrator
from benchmark import rollout
from scenarios import make_scenario_C


def main():
    m = TripleIntegrator(N=40, dt=0.2)
    src = open('coupled_planner.py').read()
    assert "c_hae = -12.0 * np.ones(self.m.N)" in src and "v_des = 5.0 if self.l1_active" in src
    class Variant(cpm.CoupledSingleStageHAE):
        LAM, REF = 12.0, 5.0
        def plan(self, scn, X0_lon, X0_lat, t0):
            # re-implementation of the L1 branch with configurable lambda / reference (same structure as plan())
            import time
            x6 = self._x6(X0_lon, X0_lat)
            v_des = self.REF if self.l1_active else getattr(scn, "desired_speed", self.v_des)
            res = self._solve_candidates(scn, X0_lon, t0, x6, v_des, c_hae=(-self.LAM * np.ones(self.m.N) if self.l1_active else None))
            feas = [r for r in res if r[1] is not None]
            X = min(feas, key=lambda r: r[3])[1] if feas else None
            ego_s = X0_lon[0]
            if self.last_s is not None and abs(ego_s - self.last_s) < 0.02: self.stagnation += 1
            else: self.stagnation = max(0, self.stagnation - 1)
            self.last_s = ego_s
            stall = X is not None and X[1, 9] < 0.5
            if X is not None and (self.stagnation >= 3 or stall) and not self.l1_active:
                r2 = self._solve_candidates(scn, X0_lon, t0, x6, self.REF, c_hae=-self.LAM * np.ones(self.m.N))
                f = [r for r in r2 if r[1] is not None]
                if f: X = min(f, key=lambda r: r[3])[1]; self.l1_active = True
            lon, lat = cpm._split(X)
            return lon, lat, {"latency_ms": 0.0, "escaped": self.l1_active, "escape_level": int(self.l1_active), "aeb": False, "status": "ok"}
    for lam in (0.0, 3.0, 6.0, 12.0, 24.0, 48.0):
        for ref in (0.0, 5.0):
            Variant.LAM, Variant.REF = lam, ref
            r = rollout(Variant(m), make_scenario_C())
            print(f"lambda {lam:5.1f}  ref {ref:3.1f}:  {'success' if r['success'] else 'FAIL'}  avg v {r['avg_speed']:.2f}  peak jerk {r['max_jerk']:.2f}", flush=True)
    # the shipped planner, for reference
    r = rollout(cpm.CoupledSingleStageHAE(m), make_scenario_C()); print("shipped HAE:", r['success'], round(r['avg_speed'],2))


if __name__ == "__main__":
    main()
