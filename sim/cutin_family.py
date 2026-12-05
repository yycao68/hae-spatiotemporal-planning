"""Cut-in family with FASTER cut-in vehicles: does the cut-in margin / lift-off rule reduce harsh braking?

robustness_map.py varies the cut-in speed only below the ego's (dv = ego - cut-in speed >= 0). Here dv runs from -6 (the
cut-in vehicle is 6 m/s faster) to +2, so the cut-in vehicle is mostly not closing. Each cell is run with the comfort-limit
HAE-Sync planner (a_max 2.2, j_max 3.8, a_min -3.8, jerk weight 0.6) and the opt-in cut-in options:

    plain    HAE-Sync with the default limits
    control  comfort limits, no cut-in option
    relax    cutin_relax = 0.5 (margin kept at the current gap, never below contact + 0.5 m)
    gain     cutin_relax = 0.5, cutin_gain = 1 s (margin LON_MARGIN - gain * relative speed)
    coast    relax + cutin_coast (no acceleration while a faster leader is inside the margin)
    all      gain + coast

cutin_anticipate needs the heading of a neighbouring-lane vehicle, which the synthetic cut-in obstacle only has after it
starts to slew, so it is not part of this family. Recorded per cell: collision, HAE level, peak deceleration, peak
acceleration, peak jerk (executed acceleration, common.peak_jerk), minimum gap, average speed. Comfort pass = peak
deceleration <= 4.05 m/s^2, peak acceleration <= 2.40 m/s^2 and peak jerk <= 4.13 m/s^3 (nuPlan limits).

Run from sim/ with the devkit Python:  python3 cutin_family.py --out nuplan_official/cutin_family.json [--workers 12]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

GAPS = [5.0, 5.5, 6.0, 6.5, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 28.0]   # centre gaps; contact at 4.5 m, margin 6.5 m
DVS = [-6.0, -4.0, -2.0, 0.0, 2.0]          # ego speed minus cut-in speed
TCUTS = [0.0, 0.4, 0.8]
VEGOS = [10.0, 13.9, 16.7, 20.0]
SIM_T = 8.0
LIMITS = {"a_max": 2.2, "j_max": 3.8, "a_min": -3.8, "w_j": 0.6}
ARMS = {"plain": None, "control": LIMITS, "relax": LIMITS, "gain": LIMITS, "coast": LIMITS, "all": LIMITS}
OPTIONS = {"plain": {}, "control": {}, "relax": dict(relax=0.5), "gain": dict(relax=0.5, gain=1.0),
           "coast": dict(relax=0.5, coast=True), "all": dict(relax=0.5, gain=1.0, coast=True)}
DECEL_LIMIT, ACCEL_LIMIT, JERK_LIMIT = 4.05, 2.40, 4.13

_STATE = {}


def make_cell(gap, dv, tc, ve):
    from scenarios import ADJ_LANE, EGO_LANE, Obstacle, Scenario
    return Scenario(name="B_grid", ego_s=0.0, ego_v=ve,
                    obstacles=[Obstacle(s0=gap, v=ve - dv, lane0=ADJ_LANE, t_cut=tc, lane1=EGO_LANE, a_after=0.0)],
                    allow_lane_change=False, sim_T=SIM_T, desired_speed=ve)


def arm_class(arm):
    from nuplan_official import hae_nuplan_planner as wrapper
    from coupled_planner import CoupledSingleStageHAE
    base = CoupledSingleStageHAE if ARMS[arm] is None else wrapper._planner_class("hae", ARMS[arm])
    opts = OPTIONS[arm]
    helper = wrapper.HAENuPlanPlanner(variant="hae", comfort_a_max=2.2, cutin_relax=0.5, cutin_coast=True)

    class Arm(base):
        def plan(self, scn, X_lon, X_lat, t0):
            scn.cutin_relax, scn.cutin_gain = opts.get("relax"), opts.get("gain")
            if opts.get("coast"):
                ego_l = float(X_lat[0])
                scn.accel_cap = lambda x, m: helper._accel_cap(x, m, scn, t0, ego_l)
            return super().plan(scn, X_lon, X_lat, t0)

    return Arm


def _init():
    import warnings
    warnings.filterwarnings("ignore")
    np.seterr(all="ignore")


def _run(cell):
    from benchmark import rollout
    from common import TripleIntegrator
    model = _STATE.setdefault("model", TripleIntegrator(N=40, dt=0.2))
    gap, dv, tc, ve = cell
    out = {}
    for arm in ARMS:
        cls = _STATE.setdefault(arm, arm_class(arm))
        r = rollout(cls(model), make_cell(gap, dv, tc, ve))
        a = np.asarray(r["a_hist"], float)
        out[arm] = dict(ok=bool(r["success"]), collided=bool(r["collided"]), level=int(r["escape_level"]),
                        decel=round(float(max(0., -a.min())), 3), accel=round(float(max(0., a.max())), 3),
                        jerk=round(float(r["max_jerk"]), 3),
                        min_gap=round(float(r["min_gap"]), 3) if np.isfinite(r["min_gap"]) else None,
                        avg_speed=round(float(r["avg_speed"]), 3))
    return dict(gap=gap, dv=dv, tc=tc, ve=ve, **out)


def comfortable(x):
    return x["decel"] <= DECEL_LIMIT and x["accel"] <= ACCEL_LIMIT and x["jerk"] <= JERK_LIMIT


def summarize(cells):
    """Per arm and cut-in speed class: collisions, comfort pass, peak deceleration / jerk and paired changes."""
    classes = {"faster (dv <= -2)": lambda c: c["dv"] <= -2.0, "equal (dv = 0)": lambda c: c["dv"] == 0.0,
               "slower (dv = 2)": lambda c: c["dv"] > 0.0, "all": lambda c: True}
    result = {}
    for label, pick in classes.items():
        sub = [c for c in cells if pick(c)]
        if not sub:
            continue
        rows = {}
        for arm in ARMS:
            xs = [c[arm] for c in sub]
            ctl = [c["control"] for c in sub]
            rows[arm] = dict(
                cells=len(xs), collisions=sum(x["collided"] for x in xs),
                comfort_pass=round(float(np.mean([comfortable(x) for x in xs])), 4),
                decel_mean=round(float(np.mean([x["decel"] for x in xs])), 3),
                decel_p95=round(float(np.percentile([x["decel"] for x in xs], 95)), 3),
                jerk_mean=round(float(np.mean([x["jerk"] for x in xs])), 3),
                avg_speed=round(float(np.mean([x["avg_speed"] for x in xs])), 3),
                harsher_than_control=sum(x["decel"] > c["decel"] + 0.05 for x, c in zip(xs, ctl)),
                gentler_than_control=sum(x["decel"] < c["decel"] - 0.05 for x, c in zip(xs, ctl)),
                new_collisions_vs_control=sum(x["collided"] and not c["collided"] for x, c in zip(xs, ctl)),
                fewer_collisions_vs_control=sum(c["collided"] and not x["collided"] for x, c in zip(xs, ctl)))
        result[label] = rows
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--quick", action="store_true", help="a few cells, for a smoke test")
    args = ap.parse_args(argv)
    cells = [(g, dv, tc, ve) for g in GAPS for dv in DVS for tc in TCUTS for ve in VEGOS if ve - dv >= 0.]
    if args.quick:
        cells = cells[:: max(1, len(cells) // 12)]
    started = time.time()
    with Pool(args.workers, initializer=_init) as pool:
        results = pool.map(_run, cells, chunksize=1)
    payload = dict(design=__doc__.split("\n\n")[0], grid=dict(gaps=GAPS, dvs=DVS, tcuts=TCUTS, vegos=VEGOS, sim_t=SIM_T),
                   limits=dict(decel=DECEL_LIMIT, accel=ACCEL_LIMIT, jerk=JERK_LIMIT), arms=OPTIONS, cells=results,
                   summary=summarize(results), seconds=round(time.time() - started, 1))
    with open(args.out, "w") as handle:
        json.dump(payload, handle, indent=1)
        handle.write("\n")
    print(f"{len(results)} cells in {payload['seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()
