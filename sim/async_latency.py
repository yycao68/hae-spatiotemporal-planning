"""Primary-loop latency of HAE-Async (not callback wall time): p99 / max per
scenario over the same 50 seeded episodes (NMC) as async_rerun.py. Writes
async_latency.json. Host wall-clock times: they vary a little between runs."""
import inspect
import os
import json

import numpy as np

from async_coupled_planner import CoupledAsyncHAE
from benchmark import rollout
from common import TripleIntegrator
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "async_latency.json")   # next to this script, whatever the cwd


def main():

    np.seterr(all="ignore")
    m = TripleIntegrator(N=40, dt=0.2)
    NMC = 50                     # = the main tables (coupled_tables.py: 50 episodes, noise 0.20)
    out = {}
    for tag, fac in [("A", make_scenario_A), ("B", make_scenario_B), ("C", make_scenario_C),
                     ("D", make_scenario_D), ("E", make_scenario_E)]:
        lat = []
        for i in range(NMC):
            scn = fac(rng=np.random.default_rng(i), noise=0.2) if "rng" in inspect.signature(fac).parameters else fac()
            lat += rollout(CoupledAsyncHAE(m), scn)["latencies"]
        lat = np.array(lat)
        out[tag] = dict(p99=float(np.percentile(lat, 99)), max=float(lat.max()), n=int(lat.size))
        print(f"  HAE-Async primary {tag}: p99 {out[tag]['p99']:.1f} ms, max {out[tag]['max']:.1f} ms ({lat.size} cycles)", flush=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
