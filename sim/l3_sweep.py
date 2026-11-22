"""L3 validation: a cut-in severity sweep showing the emergency-intent level has a
genuine niche for the coupled planner. For an intermediate initial gap the nominal
QP fails while the through-L3 configuration recovers without the full stop (L4).

Run:  python3 l3_sweep.py --n-mc 12
"""
from __future__ import annotations

import argparse
import numpy as np

from benchmark import rollout
from common import TripleIntegrator
from coupled_planner import (CoupledSingleStage, CoupledHAELevel3,
                             CoupledSingleStageHAE)
from scenarios import make_scenario_E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=12)
    ap.add_argument("--gaps", type=float, nargs="+",
                    default=[12.0, 14.0, 16.0, 18.0, 20.0, 22.0])
    args = ap.parse_args()
    np.seterr(all="ignore")
    m = TripleIntegrator(N=40, dt=0.2)

    def succ(cls, s0):
        ok = 0
        for i in range(args.n_mc):
            rng = np.random.default_rng(i)
            scn = make_scenario_E(rng=rng, noise=0.15)
            scn.obstacles[0].s0 = s0
            ok += int(rollout(cls(m), scn)["success"])
        return ok

    print(f"cut-in gap sweep (coupled): noHAE / through-L3 / full (success/{args.n_mc})")
    for s0 in args.gaps:
        n = succ(CoupledSingleStage, s0)
        l3 = succ(CoupledHAELevel3, s0)
        full = succ(CoupledSingleStageHAE, s0)
        tag = "  <- L3 niche" if (n < args.n_mc and l3 == args.n_mc) else ""
        print(f"  gap={s0:5.0f} m   noHAE={n:2d}   L3={l3:2d}   full={full:2d}{tag}")


if __name__ == "__main__":
    main()
