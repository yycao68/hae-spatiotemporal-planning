"""
Ablation: does slack on the near-term distance constraints, by itself, recover
the aggressive cut-in?  This isolates HAE's contribution from "just soften the
corridor".

Variants
  * SingleStage              -- hard 0-2 s distance constraints, freeze on
                                infeasible (the main-paper no-HAE baseline).
  * SingleStageSoftDist      -- near-term distance constraints SOFT (penalised
                                slack everywhere), but only comfort braking
                                (a_min = -5) in the QP.
  * SingleStageSoftEmerg     -- near-term distance SOFT *and* full emergency
                                braking authority (a_min = -8) inside the QP.
  * SingleStageHAE           -- proposed: comfort QP + HAE emergency escape.

Run:  python3 ablation.py
"""

from __future__ import annotations

import numpy as np

from common import TripleIntegrator
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E, enumerate_homotopies)
import planners
from planners import (SingleStage, SingleStageHAE, DecoupledBaseline,
                      AxisQP, cruise_reference)
from benchmark import aggregate


class SingleStageSoftDist(SingleStage):
    name = "Single-stage, SOFT near-term distance (comfort a_min=-5)"

    def _solve_homotopies(self, scn, X0_lon, t0):
        ego_s = X0_lon[0]
        p_ref, v_ref = cruise_reference(ego_s, scn.desired_speed, self.m)
        res = []
        for homo in enumerate_homotopies(scn, ego_s, t0, self.m, ego_l=getattr(self, "_ego_l", None),
                                         rear=planners._rear(self, X0_lon)):
            traj, status, _ = self.lon.solve(
                X0_lon, p_ref, v_ref, homo.s_lb, homo.s_ub,
                soft=True, allow_inner_slack=True)
            obj = self.lon.prob.value if traj is not None else np.inf
            res.append((homo, traj, status, obj))
        return res


class SingleStageSoftEmerg(SingleStageSoftDist):
    name = "Single-stage, SOFT distance + emergency a_min=-8 in QP"

    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des)
        # full braking authority folded into the nominal QP
        self.lon = AxisQP(model, a_min=-8.0, j_max=8.0)


VARIANTS = [DecoupledBaseline, SingleStage, SingleStageSoftDist,
            SingleStageSoftEmerg, SingleStageHAE]


class HAELevel1(SingleStageHAE):
    name = "HAE through L1"
    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des, max_escape_level=1)


class HAELevel2(SingleStageHAE):
    name = "HAE through L2"
    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des, max_escape_level=2)


class HAELevel3(SingleStageHAE):
    name = "HAE through L3"
    def __init__(self, model, v_des=16.7):
        super().__init__(model, v_des, max_escape_level=3)


LEVEL_VARIANTS = [SingleStage, HAELevel1, HAELevel2, HAELevel3, SingleStageHAE]


def main(n_mc=60):
    np.seterr(all="ignore")
    for sf, nm in [(make_scenario_B, "B: Moderate Cut-In"),
                   (make_scenario_A, "A: Parallel Blocking Trap"),
                   (make_scenario_C, "C: Stale-Intent Stagnation"),
                   (make_scenario_D, "D: Topology Reconstruction"),
                   (make_scenario_E, "E: Minimum-Risk Stop")]:
        print(f"\n=== Scenario {nm}  ({n_mc} MC runs) ===")
        print(f"  {'variant':52s} succ     p50    p99   jerk  isoLon")
        for cls in VARIANTS:
            r = aggregate(cls, sf, n_mc=n_mc)
            print("  %-52s %5.1f%% %5.2f %6.2f %5.2f %6.3f" % (
                cls.name[:52], r["success_rate"], r["p50"], r["p99"],
                r["max_jerk"], r["iso_lon"]))

    print("\n=== Escape-level ablation ===")
    for sf, nm in [(make_scenario_C, "C/L1"), (make_scenario_D, "D/L2"),
                   (make_scenario_B, "B/L3"), (make_scenario_E, "E/L4")]:
        print(f"\n  {nm}")
        for cls in LEVEL_VARIANTS:
            r = aggregate(cls, sf, n_mc=n_mc)
            print(f"  {cls.name:24s} success={r['success_rate']:5.1f}% "
                  f"levels={r['level_rates']}")


if __name__ == "__main__":
    main()
