"""SSC baseline (ssc_planner.py) on exactly the paper's evaluation:

  1. Table I scenarios A-E, 50 episodes each, seeds 0-49, noise 0.20
     (baselines_ci.scenario_success, the harness of the paper's Table I);
  2. the 50-episode mixed-event benchmark (seed 2026, 10 per family);
  3. the adversarial events F / G1 / G2 and the 24 randomized ghost reveals
     (adversarial.run with the planner swapped);
  4. box-length sensitivity (0.2 / 0.4 / 1.0 s) on the deterministic A-E.

Also records how often SSC needs its native fallback (keep previous plan, or the
emergency stop). Writes ssc_compare.json.
"""
from __future__ import annotations
import os

import collections
import copy
import json

import numpy as np

import adversarial
import ssc_planner
from baselines_ci import scenario_success, wilson
from benchmark import rollout
from common import TripleIntegrator
from mixed_benchmark import sample_mixed_case, _episode_success
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E)
from ssc_planner import SSCPlanner
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssc_compare.json")   # next to this script, whatever the cwd

np.seterr(all="ignore")
m = TripleIntegrator(N=40, dt=0.2)
SCN = [("A", make_scenario_A), ("B", make_scenario_B), ("C", make_scenario_C),
       ("D", make_scenario_D), ("E", make_scenario_E)]
INSTANCES = []                      # per-instance status lists of the current table cell


class CountingSSC(SSCPlanner):
    """Records the status of every cycle per instance (one instance per episode).
    scenario_success no longer warms up a throw-away instance (39e4743), so every
    instance is an episode and every cycle counts; the former single-call filter
    would now drop a genuine one-cycle episode (twelfth code review)."""
    def plan(self, *a, **k):
        lon, lat, info = super().plan(*a, **k)
        if not hasattr(self, "_statuses"):
            self._statuses = []
            INSTANCES.append(self._statuses)
        self._statuses.append(info["status"])
        return lon, lat, info


def episode_statuses():
    return collections.Counter(s for st in INSTANCES for s in st)


def main():
    out = {"box_s": ssc_planner.H_SEG}
    print(f"=== Table I, SSC (box {ssc_planner.H_SEG} s), 50 episodes ===", flush=True)
    t1 = {}
    for tag, fac in SCN:
        INSTANCES.clear()
        r = scenario_success(CountingSSC, fac, n_mc=50)
        status = episode_statuses()
        tot = sum(status.values())
        # 'previous' = every replay of the previous plan, incl. replays of the
        # fallback stop ('fallback_previous_stop' since b967e55, which fell into
        # neither bucket: B / E printed 0 % instead of 48 %; sixteenth review);
        # the replayed stops are also reported on their own
        r["fallback_previous_pct"] = 100.0 * (status["fallback_previous"] + status["fallback_previous_stop"]) / tot
        r["fallback_previous_stop_pct"] = 100.0 * status["fallback_previous_stop"] / tot
        r["fallback_stop_pct"] = 100.0 * status["fallback_stop"] / tot
        t1[tag] = r
        print(f"  {tag}: {r['rate']:5.1f}% [{r['ci'][0]:.0f}-{r['ci'][1]:.0f}] median peak jerk {r['median_jerk']:.2f}; "
              f"cycles on fallback: previous {r['fallback_previous_pct']:.0f}% (of which replayed stop "
              f"{r['fallback_previous_stop_pct']:.0f}%), stop {r['fallback_stop_pct']:.0f}%", flush=True)
    out["table1"] = t1

    print("=== mixed benchmark, SSC, 50 episodes (seed 2026) ===", flush=True)
    rng = np.random.default_rng(2026); per_fam = collections.defaultdict(int); ok = 0
    for fam in range(5):
        for _ in range(10):
            scn = sample_mixed_case(fam, rng)
            s = _episode_success(scn, rollout(SSCPlanner(m), copy.deepcopy(scn)))
            ok += int(s); per_fam[fam] += int(s)
    lo, hi = wilson(ok, 50)
    out["mixed"] = dict(rate=100.0 * ok / 50, ci=(lo, hi), per_family=dict(per_fam))
    print(f"  mixed: {100 * ok / 50:.0f}% [{lo:.0f}-{hi:.0f}], per family (of 10): {dict(per_fam)}", flush=True)

    print("=== adversarial events, SSC ===", flush=True)
    adv = {}
    for tag, scn, rev, ev in [("F", adversarial.make_F(), {}, 1.0),
                              ("G1", adversarial.make_G(29.0), {0: 0.4}, 0.4),
                              ("G2", adversarial.make_G(25.0), {0: 0.4}, 0.4)]:
        r = adversarial.run(scn, reveal=rev, event_t=ev, planner_cls=SSCPlanner)
        adv[tag] = dict(collided=r["collided"], min_gap=r["min_gap"], final_v=r["final_v"])
        print(f"  {tag}: {'COLLISION' if r['collided'] else 'no collision'}, min gap {r['min_gap']:.2f} m, "
              f"final v {r['final_v']:.1f} m/s", flush=True)
    rng = np.random.default_rng(7); rows = {True: [], False: []}
    draws = ([rng.uniform(28.0, 36.0) for _ in range(12)] + [rng.uniform(19.0, 26.0) for _ in range(12)])
    for s0 in draws:
        rev = rng.uniform(0.30, 0.50)
        r = adversarial.run(adversarial.make_G(s0), reveal={0: rev}, event_t=rev, planner_cls=SSCPlanner)
        eg, evv, accel = r["event"]
        rows[adversarial.certified_stop(eg, evv, accel)].append(r["collided"])
    adv["mc"] = {"inside": [len(rows[True]), int(sum(rows[True]))], "outside": [len(rows[False]), int(sum(rows[False]))]}
    print(f"  ghost MC: inside Gamma {sum(rows[True])}/{len(rows[True])} collide, "
          f"outside {sum(rows[False])}/{len(rows[False])} collide", flush=True)
    out["adversarial"] = adv

    print("=== box-length sensitivity, deterministic A-E ===", flush=True)
    sens = {}
    try:
        for h in (0.2, 0.4, 1.0):
            ssc_planner.H_SEG = h
            sens[h] = {tag: bool(rollout(SSCPlanner(m), fac())["success"]) for tag, fac in SCN}
            print(f"  box {h} s: {sens[h]}", flush=True)
    finally:
        ssc_planner.H_SEG = out["box_s"]
    out["box_sensitivity"] = {str(k): v for k, v in sens.items()}
    with open(OUT, "w") as output:
        json.dump(out, output, indent=2, default=float)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
