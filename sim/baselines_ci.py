"""Recovery-architecture comparison with confidence intervals.

Adds two recovery baselines -- a soft-constrained single QP and a single
emergency-stop fallback -- alongside the decoupled baseline, the nominal
time-aware QP, and full HAE. Reports per-scenario success with Wilson 95%
confidence intervals, plus the mixed-event success rate per planner.

Run:  python3 baselines_ci.py --n-mc 50 --n-per-level 10
Outputs: baselines_ci.json and baselines_ci.md
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os

import numpy as np

from benchmark import rollout
from common import TripleIntegrator
from planners import (DecoupledBaseline, SoftConstrained, SingleFallback,
                      SingleStage, SingleStageHAE)
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E)
from mixed_benchmark import sample_mixed_case, _episode_success

HERE = os.path.dirname(os.path.abspath(__file__))

PLANNERS = [DecoupledBaseline, SoftConstrained, SingleFallback,
            SingleStage, SingleStageHAE]
SHORT = ["Decoupled DP+PJ", "Soft-constrained QP", "Single fallback",
         "Time-aware, no HAE", "Full HAE"]

SCENARIOS = [
    (make_scenario_A, "A: parallel blocking"),
    (make_scenario_B, "B: moderate cut-in"),
    (make_scenario_C, "C: stale intent"),
    (make_scenario_D, "D: topology trap"),
    (make_scenario_E, "E: minimum-risk stop"),
]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion, in percent."""
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def scenario_success(planner_cls, scn_factory, n_mc=50, noise=0.20, seed0=0):
    """Count successes over n_mc deterministic-seeded episodes (matches the
    benchmark's seeding) and return rate, count, Wilson CI, and median jerk."""
    model = TripleIntegrator(N=40, dt=0.2)
    # warm-up compile (excluded from stats)
    planner_cls(model).plan(scn_factory(), np.array([0., 16.7, 0.]),
                            np.array([0., 0., 0.]), 0.0)
    succ = 0
    jerks = []
    for i in range(n_mc):
        rng = np.random.default_rng(seed0 + i)
        scn = scn_factory(rng=rng, noise=noise)
        planner = planner_cls(model)
        # Per-episode warm-up call, identical to benchmark.aggregate(), so that
        # the OSQP warm-start state going into the rollout matches the
        # established harness and reproduces the paper's per-scenario numbers.
        planner.plan(scn_factory(), np.array([0., 16.7, 0.]),
                     np.array([0., 0., 0.]), 0.0)
        r = rollout(planner, scn)
        succ += int(r["success"])
        jerks.append(r["max_jerk"])
    lo, hi = wilson(succ, n_mc)
    return dict(rate=100.0 * succ / n_mc, k=succ, n=n_mc, ci=(lo, hi),
                median_jerk=float(np.median(jerks)))


def mixed_success(planner_cls, n_per_level=10, seed=2026):
    """Overall success of one planner on the mixed-event set (same sampling and
    seed as mixed_benchmark)."""
    rng = np.random.default_rng(seed)
    model = TripleIntegrator(N=40, dt=0.2)
    succ = 0
    total = 0
    for family in range(5):
        for _ in range(n_per_level):
            scn = sample_mixed_case(family, rng)
            r = rollout(planner_cls(model), copy.deepcopy(scn))
            succ += int(_episode_success(scn, r))
            total += 1
    lo, hi = wilson(succ, total)
    return dict(rate=100.0 * succ / total, k=succ, n=total, ci=(lo, hi))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=50)
    ap.add_argument("--n-per-level", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    np.seterr(all="ignore")

    report = {"n_mc": args.n_mc, "n_per_level": args.n_per_level,
              "planners": [c.name for c in PLANNERS], "scenarios": {}, "mixed": {}}

    print(f"===== Per-scenario success (n_mc={args.n_mc}, Wilson 95% CI) =====")
    for scn_factory, sname in SCENARIOS:
        report["scenarios"][sname] = {}
        print(f"\n[{sname}]")
        for cls, short in zip(PLANNERS, SHORT):
            res = scenario_success(cls, scn_factory, n_mc=args.n_mc)
            report["scenarios"][sname][cls.name] = res
            print(f"  {short:22s} {res['rate']:5.1f}%  "
                  f"CI[{res['ci'][0]:5.1f},{res['ci'][1]:5.1f}]  "
                  f"jerk={res['median_jerk']:.2f}")

    print(f"\n===== Mixed-event success (n={5*args.n_per_level}, Wilson 95% CI) =====")
    for cls, short in zip(PLANNERS, SHORT):
        res = mixed_success(cls, n_per_level=args.n_per_level, seed=args.seed)
        report["mixed"][cls.name] = res
        print(f"  {short:22s} {res['rate']:5.1f}%  "
              f"CI[{res['ci'][0]:5.1f},{res['ci'][1]:5.1f}]  ({res['k']}/{res['n']})")

    with open(os.path.join(HERE, "baselines_ci.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {os.path.join(HERE, 'baselines_ci.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
