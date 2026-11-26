"""Scenario C under variants of L1: which part restores progress, and is lambda insensitive?

Runs the SHIPPED synchronous planner with its L1 constants overridden
(CoupledSingleStageHAE.L1_LAMBDA, .L1_VREF). Before 2026-11-26 this script asserted
source text that no longer exists and re-implemented the L1 branch, so it could
neither run nor be guaranteed to match the planner it describes."""
import sys, numpy as np; np.seterr(all="ignore"); sys.path.insert(0, '.')
import coupled_planner as cpm
from common import TripleIntegrator
from benchmark import rollout
from scenarios import make_scenario_C


def main():
    m = TripleIntegrator(N=40, dt=0.2)
    for lam in (0.0, 3.0, 6.0, 12.0, 24.0, 48.0):
        for ref in (0.0, 5.0):
            p = cpm.CoupledSingleStageHAE(m)
            p.L1_LAMBDA, p.L1_VREF = lam, ref
            r = rollout(p, make_scenario_C())
            print(f"lambda {lam:5.1f}  ref {ref:3.1f}:  {'success' if r['success'] else 'FAIL'}  "
                  f"avg v {r['avg_speed']:.2f}  peak jerk {r['max_jerk']:.2f}", flush=True)
    r = rollout(cpm.CoupledSingleStageHAE(m), make_scenario_C())
    print(f"shipped HAE (lambda {cpm.CoupledSingleStageHAE.L1_LAMBDA}, ref {cpm.CoupledSingleStageHAE.L1_VREF}):",
          r['success'], round(r['avg_speed'], 2))


if __name__ == "__main__":
    main()
