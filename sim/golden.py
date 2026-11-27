"""Golden regression: a fixed, deterministic set of closed-loop runs whose metrics
and invariant counts are saved, so every code change gets a before/after diff
that must be explained.

    python3 golden.py --out golden/current.json          # run the set
    python3 golden.py --out golden/new.json --compare golden/current.json

The set: synthetic A-E (seeds 0-1, noise 0.2) for the five planners, the
adversarial G1 / G2 reveals for async HAE and SSC, and --nuplan-logs nuPlan logs
(CV prediction, logged agents, default margin; 0 to skip). Async HAE runs with a
fixed escape time (ESCAPE_MS = 100) so the set is bit-repeatable. Each executed
step is checked by invariants.StepMonitor through a planner wrapper (no harness
is modified); the counts are part of the saved metrics.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
np.seterr(all="ignore")
warnings.filterwarnings("ignore")

from invariants import StepMonitor  # noqa: E402


class Watched:
    """Wraps a planner: the state handed to call k must be what call k-1 planned
    as its first row (the harnesses execute lon[0] / lat[0]); every step
    (previous input -> executed state) goes through the invariant monitor."""

    def __init__(self, planner, label):
        self.inner, self.monitor = planner, StepMonitor(label)
        self.prev = None            # (input lon, input lat, planned lon[0], planned lat[0], t)

    _OWN = ("inner", "monitor", "prev")

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        # the harnesses reset planner state between episodes (stagnation, last_s,
        # l1_active, aeb_latched): those writes must reach the wrapped planner, not
        # the wrapper (twelfth code review, finding 9)
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.inner, name, value)

    def reset(self):
        self.prev = None
        self.monitor.backward = 0.0          # reverse_drift is per episode
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    OFF_PLAN_TOL = 1e-6

    def plan(self, scn, X0_lon, X0_lat, t0):
        x_lon, x_lat = np.asarray(X0_lon, float), np.asarray(X0_lat, float)
        if self.prev is not None and t0 <= self.prev[4]:
            self.prev = None                 # a new episode / window on a reused planner
            self.monitor.backward = 0.0      # reverse_drift is per episode (13th review)
        if self.prev is not None:
            lon0, lat0, plan_lon, plan_lat, t_prev = self.prev
            self.monitor.check(lon0, lat0, x_lon, x_lat, t0 - t_prev, t0)
            # the executed state must be the previous plan's first row (it was
            # never compared before 2026-11-27; full code review finding 11)
            if plan_lon is not None and (
                    np.max(np.abs(x_lon[:3] - plan_lon[:3])) > self.OFF_PLAN_TOL
                    or np.max(np.abs(x_lat[:3] - plan_lat[:3])) > self.OFF_PLAN_TOL):
                self.monitor.counts["off_plan"] += 1
                self.monitor.first.setdefault("off_plan", round(float(t0), 3))
                if self.monitor.strict:
                    from invariants import InvariantViolation
                    raise InvariantViolation(f"{self.monitor.label} t={t0}: off_plan "
                                             f"{np.round(x_lon, 4)} vs planned {np.round(plan_lon, 4)}")
        lon, lat, info = self.inner.plan(scn, X0_lon, X0_lat, t0)
        rows = (None, None)
        if lon is not None and lat is not None and len(lon) and len(lat):
            rows = (np.asarray(lon[0], float).copy(), np.asarray(lat[0], float).copy())
        self.prev = (x_lon.copy(), x_lat.copy(), rows[0], rows[1], t0)
        return lon, lat, info


def _synthetic():
    from benchmark import rollout
    from common import TripleIntegrator
    from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE
    from async_coupled_planner import CoupledAsyncHAE
    from ssc_planner import SSCPlanner
    from planners import DecoupledBaseline
    import scenarios as S
    m = TripleIntegrator(N=40, dt=0.2)
    out = {}
    for tag, fac in (("A", S.make_scenario_A), ("B", S.make_scenario_B), ("C", S.make_scenario_C),
                     ("D", S.make_scenario_D), ("E", S.make_scenario_E)):
        for cls in (DecoupledBaseline, CoupledSingleStage, CoupledSingleStageHAE, CoupledAsyncHAE, SSCPlanner):
            for seed in (0, 1):
                w = Watched(cls(m), f"{tag}/{cls.__name__}/{seed}")
                r = rollout(w, fac(rng=np.random.default_rng(seed), noise=0.2))
                out[f"{tag}/{cls.__name__}/{seed}"] = dict(
                    success=bool(r["success"]), collided=bool(r["collided"]),
                    avg_speed=round(float(r["avg_speed"]), 6), max_jerk=round(float(r["max_jerk"]), 6),
                    escape_level=int(r["escape_level"]), invariants=w.monitor.summary()["counts"])
    return out


def _adversarial():
    import adversarial
    from async_coupled_planner import CoupledAsyncHAE
    from ssc_planner import SSCPlanner
    out = {}
    for cls in (CoupledAsyncHAE, SSCPlanner):
        for tag, s0 in (("G1", 29.0), ("G2", 25.0)):
            r = adversarial.run(adversarial.make_G(s0), {0: 0.4}, 0.4, planner_cls=cls)
            out[f"{tag}/{cls.__name__}"] = dict(collided=bool(r["collided"]),
                                                 min_gap=round(float(r["min_gap"]), 6),
                                                 final_v=round(float(r["final_v"]), 6))
    return out


def _nuplan(n_logs):
    import nuplan_replay as R
    dbs = sorted(glob.glob(os.path.join(R.DB_DIR, "*.db")))[:n_logs]
    if not dbs:
        return {}
    cfg = dict(pred="cv", agents="log", d0=R.DEFAULT_D0, lat_buffer=R.LAT_BUFFER,
               planners=["decoupled", "no_hae", "hae", "async_hae", "ssc"])
    R._init(cfg)
    monitors = {}
    original = R.make_planners

    def watched_planners(names):
        def watched(key, cls):                   # make_planners returns classes, run_log instantiates them
            def build(*args, **kw):
                planner = Watched(cls(*args, **kw), key)
                monitors.setdefault(key, []).append(planner.monitor)
                return planner
            return build
        return {key: watched(key, cls) for key, cls in original(names).items()}
    R.make_planners = watched_planners
    out = {}
    try:
        for db in dbs:
            rows = R.run_log(db)[0]
            for w in rows:
                for key in cfg["planners"]:
                    r = w[key]
                    out[f"{w['log']}/{w['t0']:.0f}/{key}"] = dict(
                        collided=bool(r["collided"]), genuine=bool(r["genuine"]),
                        min_gap=round(float(r["min_gap"]), 4) if np.isfinite(r["min_gap"]) else None,
                        s_end=round(float(r["s_end"]), 4), max_jerk=round(float(r["max_jerk"]), 4),
                        levels=list(r["levels"]))
    finally:
        R.make_planners = original
    out["_invariants"] = {key: _merge([mon.summary()["counts"] for mon in mons])
                          for key, mons in monitors.items()}
    return out


def _merge(counts):
    total = {}
    for c in counts:
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
    return total


def _diff(old, new, path=""):
    rows = []
    for key in sorted(set(old) | set(new)):
        a, b, p = old.get(key, "<missing>"), new.get(key, "<missing>"), f"{path}/{key}"
        if isinstance(a, dict) and isinstance(b, dict):
            rows += _diff(a, b, p)
        elif a != b:
            rows.append((p, a, b))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--nuplan-logs", type=int, default=2)
    args = ap.parse_args()
    import async_coupled_planner
    async_coupled_planner.CoupledAsyncHAE.ESCAPE_MS = 100.0      # deterministic escape timing
    report = dict(synthetic=_synthetic(), adversarial=_adversarial(), nuplan=_nuplan(args.nuplan_logs))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    violations = {k: v["invariants"] for k, v in report["synthetic"].items()
                  if any(n != "heading_info" for n in v["invariants"])}
    violations.update({f"nuplan/{k}": v for k, v in report["nuplan"].get("_invariants", {}).items()
                       if any(n != "heading_info" for n in v)})
    print(f"wrote {args.out}; runs with invariant violations: {len(violations)}")
    for k, v in sorted(violations.items()):
        print(f"  {k}: {v}")
    if args.compare:
        with open(args.compare) as f:
            old = json.load(f)
        rows = _diff(old, report)
        print(f"\n{len(rows)} differing fields vs {args.compare}")
        for p, a, b in rows[:200]:
            print(f"  {p}: {a} -> {b}")


if __name__ == "__main__":
    main()
