"""HAE-Async success/comfort on the same seeds as the HAE-Sync headline tables.
The separate async_tables.json does not replace the HAE-Sync results."""
import os
import numpy as np, copy, inspect, json; np.seterr(all="ignore")
from common import TripleIntegrator
from benchmark import rollout
from baselines_ci import wilson
from async_coupled_planner import CoupledAsyncHAE
from mixed_benchmark import sample_mixed_case, _episode_success
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "async_tables.json")   # next to this script, whatever the cwd


def main():
    m = TripleIntegrator(N=40, dt=0.2)
    NMC = 50                     # = the main tables (coupled_tables.py: 50 episodes, noise 0.20)
    scns = [("A",make_scenario_A),("B",make_scenario_B),("C",make_scenario_C),
            ("D",make_scenario_D),("E",make_scenario_E)]
    print("=== HAE-Async: main benchmark (n=50) ===", flush=True)
    t1 = {}
    for tag, fac in scns:
        ok = 0; episode_peaks = []
        for i in range(NMC):
            scn = fac(rng=np.random.default_rng(i), noise=0.2) if "rng" in inspect.signature(fac).parameters else fac()
            r = rollout(CoupledAsyncHAE(m), scn)
            ok += int(r["success"]); episode_peaks.append(float(r["max_jerk"]))
        jk = float(np.median(episode_peaks))
        lo, hi = wilson(ok, NMC)
        t1[tag] = dict(rate=100.0*ok/NMC, ci=(lo,hi), jerk=round(jk,2), episode_peak_jerks=episode_peaks)
        print(f"  {tag}: {100*ok/NMC:5.1f}% [{lo:.0f}-{hi:.0f}] jerk={jk:.2f}", flush=True)
    print("=== HAE-Async: mixed benchmark (50) ===", flush=True)
    rng = np.random.default_rng(2026); ok = 0
    for fam in range(5):
        for _ in range(10):
            scn = sample_mixed_case(fam, rng)
            ok += int(_episode_success(scn, rollout(CoupledAsyncHAE(m), copy.deepcopy(scn))))
    lo, hi = wilson(ok, 50)
    print(f"  mixed HAE-Async: {100*ok/50:.0f}% [{lo:.0f}-{hi:.0f}]", flush=True)
    with open(OUT, "w") as f:
        json.dump({"table1": t1, "mixed": dict(rate=100.0*ok/50, ci=(lo,hi))}, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
