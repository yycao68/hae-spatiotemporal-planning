"""Larger-sample, wider-perturbation benchmark with extended comfort metrics.

For every main-table planner (including HAE-Sync), plus HAE-Async and SSC, scenario A-E, and
perturbation level (+-20 % as in the paper, +-30 %), runs n episodes (default
100, seeds 0..n-1; seeds 0-49 at +-20 % are the main benchmark's episodes) and the
mixed-event benchmark with n_per_level episodes per family (default 20, seed
2026) including the post-hoc oracle.

Per-episode comfort metrics, all on the EXECUTED point-mass states:
  peak / RMS longitudinal jerk   (common.peak_jerk convention: the step in which
                                  the vehicle comes to rest is excluded)
  peak / RMS lateral jerk
  peak lateral acceleration
  peak road-wheel steering rate  (kinematic bicycle, wheelbase 2.8 m, curvature
                                  of the Frenet path in the locally straight
                                  approximation, only where the speed is above
                                  2 m/s at both ends of the step)
Cells report the median over episodes of each per-episode value.

Run:  python3 comfort_study.py --workers 10 [--n 100] [--n-per-level 20]
Writes comfort_study.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from planner_variants import planner_label

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "comfort_study.json")

DT = 0.2
WHEELBASE = 2.8
V_STEER_MIN = 2.0
NOISES = (0.20, 0.30)
SCN_TAGS = "ABCDE"


def _planners():
    from planners import DecoupledBaseline
    from coupled_planner import (CoupledSingleStage, CoupledSingleStageHAE,
                                 CoupledSoftConstrained, CoupledSingleFallback)
    from async_coupled_planner import CoupledAsyncHAE
    from ssc_planner import SSCPlanner
    from robustness_map import _MaxBrake
    return {
        "Decoupled DP+PJ (classical)": DecoupledBaseline,
        "Coupled soft-constrained QP": CoupledSoftConstrained,
        "Coupled single fallback": CoupledSingleFallback,
        "Coupled, no HAE": CoupledSingleStage,
        "SSC (reimplemented)": SSCPlanner,
        "Coupled + HAE": CoupledSingleStageHAE,
        "Coupled + async HAE": CoupledAsyncHAE,
        "Max-brake bound (reference)": _MaxBrake,
    }


def _factories():
    import scenarios as S
    return dict(A=S.make_scenario_A, B=S.make_scenario_B, C=S.make_scenario_C,
                D=S.make_scenario_D, E=S.make_scenario_E)


def _jerk_series(a, v=None):
    j = np.abs(np.diff(np.asarray(a, float))) / DT
    if v is not None:                      # same rest-step exclusion as common.peak_jerk
        v = np.asarray(v, float); a = np.asarray(a, float)
        j[(v[:-1] > 0.) & (v[1:] == 0.) & (a[1:] == 0.)] = 0.0
    return j


def comfort(r):
    a = np.r_[r["a0"], r["a_hist"]]
    jl = _jerk_series(a, np.r_[r["v0"], r["v_hist"]])
    al = np.asarray(r["alat_hist"], float)
    vl = np.asarray(r["vlat_hist"], float)
    jt = np.abs(np.diff(al)) / DT
    # curvature of the Frenet path, locally straight: kappa = (l'' s' - l' s'') / s'^3
    s_dot = np.asarray(r["v_hist"], float)
    k = np.full(len(s_dot), np.nan)
    ok = s_dot > V_STEER_MIN
    k[ok] = (al[1:][ok] * s_dot[ok] - vl[1:][ok] * np.asarray(r["a_hist"], float)[ok]) / s_dot[ok] ** 3
    delta = np.arctan(WHEELBASE * k)
    d_rate = np.abs(np.diff(delta)) / DT
    d_rate = d_rate[np.isfinite(d_rate)]
    return dict(
        peak_jerk_lon=float(jl.max()) if len(jl) else 0.0,
        rms_jerk_lon=float(np.sqrt(np.mean(jl ** 2))) if len(jl) else 0.0,
        peak_jerk_lat=float(jt.max()) if len(jt) else 0.0,
        rms_jerk_lat=float(np.sqrt(np.mean(jt ** 2))) if len(jt) else 0.0,
        peak_acc_lat=float(np.abs(al).max()),
        peak_steer_rate_deg=float(np.degrees(d_rate.max())) if len(d_rate) else 0.0,
    )


def _scenario_task(args):
    label, tag, noise, seed = args
    np.seterr(all="ignore")
    from benchmark import rollout
    from common import TripleIntegrator
    model = TripleIntegrator(N=40, dt=DT)
    scn = _factories()[tag](rng=np.random.default_rng(seed), noise=noise)
    r = rollout(_planners()[label](model), scn)
    out = dict(label=label, tag=tag, noise=noise, seed=seed, success=bool(r["success"]),
               collided=bool(r["collided"]), max_jerk=float(r["max_jerk"]),
               escape_level=int(r["escape_level"]))
    out.update(comfort(r))
    return out


def _mixed_case(fam, idx, n_per_level, seed=2026):
    """Replay the sequential sampler (family-major order) to the requested case."""
    from mixed_benchmark import sample_mixed_case
    rng = np.random.default_rng(seed)
    for f in range(5):
        for i in range(n_per_level):
            scn = sample_mixed_case(f, rng)
            if (f, i) == (fam, idx):
                return scn
    raise IndexError


def _mixed_task(args):
    fam, idx, n_per_level = args
    np.seterr(all="ignore")
    from benchmark import rollout
    from common import TripleIntegrator
    from mixed_benchmark import _episode_success
    from coupled_planner import (CoupledSingleStage, CoupledSingleStageHAE, CoupledHAELevel1,
                                 CoupledHAELevel2, CoupledHAELevel3)
    model = TripleIntegrator(N=40, dt=DT)
    scn = _mixed_case(fam, idx, n_per_level)
    per = {}
    for label, cls in _planners().items():
        if label.startswith("Max-brake"):
            continue
        per[label] = bool(_episode_success(scn, rollout(cls(model), copy.deepcopy(scn))))
    variants = [CoupledSingleStage, CoupledHAELevel1, CoupledHAELevel2, CoupledHAELevel3,
                CoupledSingleStageHAE]
    res = [rollout(c(model), copy.deepcopy(scn)) for c in variants]
    return dict(fam=fam, idx=idx, per=per, oracle_ok=[bool(_episode_success(scn, x)) for x in res],
                hae_level=int(res[-1]["escape_level"]))


def _summ(rows):
    from baselines_ci import wilson
    k = sum(r["success"] for r in rows); n = len(rows)
    lo, hi = wilson(k, n)
    keys = ("peak_jerk_lon", "rms_jerk_lon", "peak_jerk_lat", "rms_jerk_lat",
            "peak_acc_lat", "peak_steer_rate_deg")
    out = dict(rate=100.0 * k / n, k=k, n=n, ci=(lo, hi), median_max_jerk=float(np.median([r["max_jerk"] for r in rows])))
    for key in keys:
        vals = np.array([r[key] for r in rows])
        out[f"median_{key}"] = float(np.median(vals))
        out[f"p90_{key}"] = float(np.percentile(vals, 90))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-per-level", type=int, default=20)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    labels = list(_planners())
    tasks = [(lab, tag, nz, s) for nz in NOISES for tag in SCN_TAGS for lab in labels
             if not (lab.startswith("Max-brake") and tag not in "BE") for s in range(args.n)]
    mtasks = [(f, i, args.n_per_level) for f in range(5) for i in range(args.n_per_level)]
    t0 = time.time()
    with Pool(args.workers) as pool:
        rows = []
        for j, r in enumerate(pool.imap_unordered(_scenario_task, tasks, chunksize=4)):
            rows.append(r)
            if (j + 1) % 500 == 0:
                print(f"  scenario episodes {j + 1}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
        mrows = list(pool.imap_unordered(_mixed_task, mtasks))
    from mixed_benchmark import record_oracle_selection
    from baselines_ci import wilson
    report = dict(n=args.n, n_per_level=args.n_per_level, noises=list(NOISES),
                  wheelbase=WHEELBASE, v_steer_min=V_STEER_MIN, wall_s=time.time() - t0, table={})
    for nz in NOISES:
        key = f"{nz:.2f}"
        report["table"][key] = {}
        for tag in SCN_TAGS:
            report["table"][key][tag] = {}
            for lab in labels:
                sel = [r for r in rows if r["noise"] == nz and r["tag"] == tag and r["label"] == lab]
                if sel:
                    report["table"][key][tag][lab] = _summ(sel)
    mixed = {}
    for lab in labels:
        if lab.startswith("Max-brake"):
            continue
        k = sum(r["per"][lab] for r in mrows); n = len(mrows)
        mixed[lab] = dict(rate=100.0 * k / n, k=k, n=n, ci=wilson(k, n))
    conf = np.zeros((5, 5), int)
    for r in sorted(mrows, key=lambda r: (r["fam"], r["idx"])):
        record_oracle_selection(conf, r["oracle_ok"], r["hae_level"])
    total = len(mrows)
    report["mixed"] = mixed
    report["oracle"] = dict(confusion=conf.tolist(), total=total, unsolved=total - int(conf.sum()),
                            exact=100.0 * np.trace(conf) / total,
                            under=100.0 * sum(conf[i, :i].sum() for i in range(5)) / total,
                            over=100.0 * sum(conf[i, i + 1:].sum() for i in range(5)) / total)
    report["episodes"] = rows
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for key, per_scn in report["table"].items():
        print(f"=== noise +-{float(key):.0%}, n = {args.n} ===")
        for tag, per in per_scn.items():
            for lab, c in per.items():
                print(f"  {tag} {planner_label(lab):30s} {c['rate']:5.1f}% [{c['ci'][0]:.0f}-{c['ci'][1]:.0f}]  "
                      f"jlon {c['median_peak_jerk_lon']:.1f}/{c['median_rms_jerk_lon']:.2f}  "
                      f"jlat {c['median_peak_jerk_lat']:.1f}/{c['median_rms_jerk_lat']:.2f}  "
                      f"alat {c['median_peak_acc_lat']:.2f}  steer {c['median_peak_steer_rate_deg']:.1f} deg/s")
    print(f"=== mixed, {total} episodes ===")
    for lab, c in mixed.items():
        print(f"  {planner_label(lab):30s} {c['rate']:5.1f}% [{c['ci'][0]:.0f}-{c['ci'][1]:.0f}]")
    print(f"  oracle {report['oracle']}")
    print(f"wrote {args.out} in {report['wall_s']:.0f}s")


if __name__ == "__main__":
    main()
