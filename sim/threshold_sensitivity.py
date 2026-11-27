"""One-at-a-time sensitivity of the HAE trigger thresholds and L1 parameters.

Each parameter of CoupledSingleStage (STALL_DS, STALL_COUNT, STALL_V, CLEAR_RANGE, CLEAR_LAT, L1_LAMBDA,
L1_VREF, L2_RATIO, L2_GAIN) is scaled by 0.5 / 0.7 / 1.3 / 1.5 (STALL_COUNT: 2 / 4 / 5 cycles) with all
others at their table values, and the synchronous coupled QP + HAE is re-run on exactly the paper's
evaluation:
    * Table II: scenarios A-E, 50 episodes each (seeds 0-49, noise 0.20), success and median peak jerk;
    * Table IV: the 50-episode mixed benchmark (seed 2026), success, and the oracle level selection
      (required level from the level-limited variants, run with the same perturbed parameters).
The level-limited variants inherit the class attributes, so one perturbation applies to the whole ladder.

Run:  python3 threshold_sensitivity.py [--workers 8]   -> threshold_sensitivity.json (~5 h with 9 workers)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCALES = [0.5, 0.7, 1.3, 1.5]
PARAMS = ["STALL_DS", "STALL_COUNT", "STALL_V", "CLEAR_RANGE", "CLEAR_LAT",
          "L1_LAMBDA", "L1_VREF", "L2_RATIO", "L2_GAIN"]


def configs():
    from coupled_planner import CoupledSingleStage as C
    out = [("default", None, None)]
    for p in PARAMS:
        base = getattr(C, p)
        vals = [2, 4, 5] if p == "STALL_COUNT" else [round(base * s, 6) for s in SCALES]
        out += [(f"{p}={v:g}", p, v) for v in vals]
    return out


def _evaluate(cfg):
    np.seterr(all="ignore")
    import warnings
    warnings.filterwarnings("ignore")
    from baselines_ci import scenario_success
    from benchmark import rollout
    from common import TripleIntegrator
    from coupled_planner import (CoupledSingleStage, CoupledHAELevel1, CoupledHAELevel2,
                                 CoupledHAELevel3, CoupledSingleStageHAE)
    from mixed_benchmark import sample_mixed_case, _episode_success, record_oracle_selection
    from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                           make_scenario_D, make_scenario_E)
    label, p, v = cfg
    if p is not None:
        setattr(CoupledSingleStage, p, type(getattr(CoupledSingleStage, p))(v))
    m = TripleIntegrator(N=40, dt=0.2)
    res = dict(label=label, param=p, value=v, table2={})
    for tag, fac in [("A", make_scenario_A), ("B", make_scenario_B), ("C", make_scenario_C),
                     ("D", make_scenario_D), ("E", make_scenario_E)]:
        r = scenario_success(CoupledSingleStageHAE, fac, n_mc=50)
        res["table2"][tag] = dict(rate=r["rate"], median_jerk=round(r["median_jerk"], 3))
    variants = [CoupledSingleStage, CoupledHAELevel1, CoupledHAELevel2, CoupledHAELevel3, CoupledSingleStageHAE]
    rng = np.random.default_rng(2026)
    conf = np.zeros((5, 5), int)
    ok_full = 0
    tot = 0
    for fam in range(5):
        for _ in range(10):
            scn = sample_mixed_case(fam, rng)
            rs = [rollout(c(m), copy.deepcopy(scn)) for c in variants]
            ok = [_episode_success(scn, r) for r in rs]
            ok_full += int(ok[-1])
            record_oracle_selection(conf, ok, int(rs[-1]["escape_level"]))
            tot += 1
    res["mixed"] = dict(rate=100.0 * ok_full / tot, confusion=conf.tolist(),
                        total_episodes=tot, unsolved=tot - int(conf.sum()),
                        exact=100.0 * np.trace(conf) / tot,
                        under=100.0 * sum(conf[i, :i].sum() for i in range(5)) / tot,
                        over=100.0 * sum(conf[i, i + 1:].sum() for i in range(5)) / tot)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    cfgs = configs()
    t0 = time.time()
    # maxtasksperchild=1: every configuration starts from a fresh process, so a perturbed class
    # attribute can never leak into the next configuration.
    with Pool(args.workers, maxtasksperchild=1) as pool:
        out = []
        for r in pool.imap_unordered(_evaluate, cfgs):
            out.append(r)
            t2 = " ".join(f"{k}:{d['rate']:.0f}" for k, d in r["table2"].items())
            print(f"  {r['label']:18s} {t2}  mixed {r['mixed']['rate']:.0f}%  oracle exact "
                  f"{r['mixed']['exact']:.0f}% under {r['mixed']['under']:.0f}%  ({time.time() - t0:.0f} s)",
                  flush=True)
    order = [c[0] for c in cfgs]
    out.sort(key=lambda r: order.index(r["label"]))
    with open(os.path.join(HERE, "threshold_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote threshold_sensitivity.json")


if __name__ == "__main__":
    main()
