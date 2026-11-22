"""Peak jerk with and without the 8 m/s^3 actuator rate limit of benchmark.rollout (10 seeds, noise 0.2)."""
import sys, numpy as np; np.seterr(all="ignore"); sys.path.insert(0, '.')
from common import TripleIntegrator
from benchmark import rollout, DT_EXEC
from planners import DecoupledBaseline
from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE, CoupledSoftConstrained, CoupledSingleFallback
from ssc_planner import SSCPlanner
from scenarios import *


def main():
    m = TripleIntegrator(N=40, dt=0.2)
    P = [("decoupled", DecoupledBaseline), ("soft", CoupledSoftConstrained), ("single_fb", CoupledSingleFallback),
         ("noHAE", CoupledSingleStage), ("SSC", SSCPlanner), ("HAE", CoupledSingleStageHAE)]
    print("scenario  planner    recorded(clipped)  true peak jerk  [median over 10 seeds]")
    for tag, fac in [("A",make_scenario_A),("B",make_scenario_B),("C",make_scenario_C),("D",make_scenario_D),("E",make_scenario_E)]:
        for name, cls in P:
            rec, raw = [], []
            for i in range(10):
                scn = fac(rng=np.random.default_rng(i), noise=0.2)
                pl = cls(m); acc = [0.0]
                orig = pl.plan
                def wrap(*a, **k):
                    lon, lat, info = orig(*a, **k); acc.append(float(lon[0][2]) if lon is not None else acc[-1]); return lon, lat, info
                pl.plan = wrap
                r = rollout(pl, scn)
                rec.append(r["max_jerk"]); raw.append(float(np.max(np.abs(np.diff(acc))) / DT_EXEC))
            print(f"  {tag}  {name:10s} {np.median(rec):6.2f}            {np.median(raw):6.2f}   (max true {max(raw):.1f})", flush=True)


if __name__ == "__main__":
    main()
