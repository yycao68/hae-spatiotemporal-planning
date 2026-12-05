"""Multi-dimensional robustness map of the cut-in family (scenarios B / E generalized).

A deterministic full grid over
    initial gap         d0   = 8, 10, ..., 30 m        (cut-in vehicle ahead of the ego)
    relative speed      dv   = 0, 2, ..., 12 m/s       (ego speed minus cut-in vehicle speed)
    cut-in time         t_c  = 0, 0.4, 0.8, 1.2 s      (lateral slew starts; 0.6 s slew)
    ego speed           v_e  = 10, 13.9, 16.7, 20, 22.2 m/s (also the desired speed)
(cells with a negative cut-in speed are skipped), lane change not allowed, horizon 8 s.

Every cell is run with
    * a maximum-braking reference: the L4 law from t = 0 (a_min = -8 m/s^2, jerk
      8 m/s^3), executed by the same closed-loop rollout and collision check. This
      is one strategy, not an optimality or viability bound: another planner may
      avoid a cut-in by accelerating past it before it enters the ego lane;
    * the decoupled baseline, the coupled QP without HAE, SSC, and the coupled QP + HAE (synchronous, the
      configuration of Table II).
Success = no collision (as for B / E in the paper; a stop is an acceptable outcome). Also recorded per cell:
HAE's highest level, whether the ego came to a stop, peak jerk (of the executed acceleration, as in the tables; common.peak_jerk), minimum gap.

Run:  python3 robustness_map.py [--workers 8]   -> robustness_map.json, figs/robustness_map.png (~10 min)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GAPS = [8.0 + 2.0 * i for i in range(12)]
DVS = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
TCUTS = [0.0, 0.4, 0.8, 1.2]
VEGOS = [10.0, 13.9, 16.7, 20.0, 22.2]
SIM_T = 8.0
PLANNERS = ["max_brake", "decoupled", "coupled", "ssc", "hae"]
# the slices drawn in the figure: the nominal values of scenarios B / E (v_e 16.7, t_c 0.4, cut-in speed 8)
NOM = dict(dv=8.0, tc=0.4, ve=16.7)

_M = None


class _MaxBrake:
    """Reference strategy: apply the L4 maximum-braking law from the first cycle."""

    def __init__(self, model):
        self.m = model

    def plan(self, scn, X0_lon, X0_lat, t0):
        from coupled_planner import coupled_brake   # = brake_primitive at lateral rest
        lon, lat = coupled_brake(self.m, X0_lon, X0_lat)
        return lon, lat, {"latency_ms": 0.0}


def make_cell(gap, dv, tc, ve):
    from scenarios import ADJ_LANE, EGO_LANE, Obstacle, Scenario
    return Scenario(name="B_grid", ego_s=0.0, ego_v=ve,
                    obstacles=[Obstacle(s0=gap, v=ve - dv, lane0=ADJ_LANE, t_cut=tc,
                                        lane1=EGO_LANE, a_after=0.0)],
                    allow_lane_change=False, sim_T=SIM_T, desired_speed=ve)


def _planner(name):
    from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE
    from planners import DecoupledBaseline
    from ssc_planner import SSCPlanner
    return {"max_brake": _MaxBrake, "decoupled": DecoupledBaseline, "coupled": CoupledSingleStage,
            "ssc": SSCPlanner, "hae": CoupledSingleStageHAE}[name](_M)


def _run(cell):
    global _M
    np.seterr(all="ignore")
    import warnings
    warnings.filterwarnings("ignore")
    from benchmark import rollout
    from common import TripleIntegrator
    if _M is None:
        _M = TripleIntegrator(N=40, dt=0.2)
    gap, dv, tc, ve = cell
    out = {}
    for name in PLANNERS:
        r = rollout(_planner(name), make_cell(gap, dv, tc, ve))
        out[name] = dict(ok=bool(r["success"]), level=int(r["escape_level"]),
                         stop=bool(float(np.min(r["v_hist"])) < 0.5),
                         jerk=round(float(r["max_jerk"]), 3),
                         min_gap=round(float(r["min_gap"]), 3) if np.isfinite(r["min_gap"]) else None)
    return dict(gap=gap, dv=dv, tc=tc, ve=ve, **out)


def _max_brake_result(cell):
    """Read both current grids and legacy grids written with the ``bound`` key."""
    if "max_brake" in cell:
        return cell["max_brake"]
    return cell["bound"]


def _normalize_cells(cells):
    """Upgrade legacy saved grids to the explicit max_brake field."""
    for cell in cells:
        if "max_brake" not in cell and "bound" in cell:
            cell["max_brake"] = cell.pop("bound")
    return cells


def _run_ssc(args):
    """SSC alone with another box (segment) duration, for the box-length check."""
    global _M
    cell, box = args
    np.seterr(all="ignore")
    import warnings
    warnings.filterwarnings("ignore")
    import ssc_planner
    from benchmark import rollout
    from common import TripleIntegrator
    ssc_planner.H_SEG = box
    if _M is None:
        _M = TripleIntegrator(N=40, dt=0.2)
    r = rollout(ssc_planner.SSCPlanner(_M), make_cell(*cell))
    return cell, dict(ok=bool(r["success"]), stop=bool(float(np.min(r["v_hist"])) < 0.5),
                      jerk=round(float(r["max_jerk"]), 3))


def box_check(cells, boxes, workers):
    """Per box duration: on cells survived by the max-braking reference, SSC success, full stops, and where SSC
    stops and HAE does not."""
    out = {}
    key = lambda c: (c["gap"], c["dv"], c["tc"], c["ve"])  # noqa: E731
    from ssc_planner import segment_count
    for box in boxes:
        segment_count(40 * .2, box)
    safe = {key(c): c for c in cells if _max_brake_result(c)["ok"]}
    for box in boxes:
        with Pool(workers) as pool:
            res = dict(pool.map(_run_ssc, [(k, box) for k in safe], chunksize=8))
        out[str(box)] = dict(
            success=sum(r["ok"] for r in res.values()), n=len(res),
            stops=sum(r["ok"] and r["stop"] for r in res.values()),
            ssc_stops_hae_not=sum(r["ok"] and r["stop"] and safe[k]["hae"]["ok"] and not safe[k]["hae"]["stop"]
                                  for k, r in res.items()),
            hae_stops_ssc_not=sum(r["ok"] and not r["stop"] and safe[k]["hae"]["ok"] and safe[k]["hae"]["stop"]
                                  for k, r in res.items()),
            median_jerk=float(np.median([r["jerk"] for r in res.values()])) if res else None)
        print(f"  SSC box {box} s: {out[str(box)]}", flush=True)
    return out


def summarize(cells):
    safe = [c for c in cells if _max_brake_result(c)["ok"]]
    s = dict(n_cells=len(cells), n_max_brake_safe=len(safe))
    for p in PLANNERS[1:]:
        k = sum(c[p]["ok"] for c in safe)
        s[p] = dict(success_max_brake_safe=k,
                    rate_max_brake_safe=round(100.0 * k / len(safe), 1) if safe else None,
                    success_when_max_brake_fails=sum(c[p]["ok"] for c in cells
                                                     if not _max_brake_result(c)["ok"]))
    hae_ok = [c for c in safe if c["hae"]["ok"]]
    s["hae_levels_max_brake_safe"] = {f"L{i}": sum(c["hae"]["level"] == i for c in safe) for i in range(5)}
    s["hae_stops_when_ok"] = sum(c["hae"]["stop"] for c in hae_ok)
    s["hae_fail_max_brake_safe"] = [{k: c[k] for k in ("gap", "dv", "tc", "ve")}
                                    for c in safe if not c["hae"]["ok"]]
    for p in ("coupled", "ssc"):
        s[f"hae_ok_{p}_fail"] = sum(c["hae"]["ok"] and not c[p]["ok"] for c in safe)
        s[f"{p}_ok_hae_fail"] = sum(c[p]["ok"] and not c["hae"]["ok"] for c in safe)
    s["median_jerk_when_ok"] = {}
    for p in PLANNERS[1:]:
        jerks = [c[p]["jerk"] for c in safe if c[p]["ok"]]
        s["median_jerk_when_ok"][p] = float(np.median(jerks)) if jerks else None
    return s


def plot(cells, path):
    """(a) HAE's highest level over gap x relative speed at the B / E nominal (t_c 0.4 s, v_e 16.7 m/s), with
    the success boundaries of the other planners; (b) over all 20 (t_c, v_e) combinations, in how many
    the cell is survived by both SSC and HAE but SSC comes to a full stop and HAE does not."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    idx = {(c["gap"], c["dv"], c["tc"], c["ve"]): c for c in cells}
    cmap = ListedColormap(["#d6e6f8", "#7fb0e6", "#2a78d6", "#0b3c7a", "#d62728"])
    labels = ["nominal QP", "L1 / L2", "L3 (emergency intent)", "L4 (minimum-risk stop)", "HAE-Sync collides"]
    ext = [GAPS[0] - 1, GAPS[-1] + 1, -0.5, len(DVS) - 0.5]
    C = np.full((len(DVS), len(GAPS)), np.nan)
    OK = {p: np.full((len(DVS), len(GAPS)), np.nan) for p in PLANNERS}
    N = np.zeros((len(DVS), len(GAPS)))
    for i, dv in enumerate(DVS):
        for j, g in enumerate(GAPS):
            c = idx[(g, dv, NOM["tc"], NOM["ve"])]
            if _max_brake_result(c)["ok"]:
                lv = c["hae"]["level"]
                C[i, j] = 4 if not c["hae"]["ok"] else (0 if lv == 0 else 1 if lv in (1, 2) else 2 if lv == 3 else 3)
            for p in PLANNERS:
                row = _max_brake_result(c) if p == "max_brake" else c[p]
                OK[p][i, j] = float(row["ok"])
            for tc in TCUTS:
                for ve in VEGOS:
                    q = idx.get((g, dv, tc, ve))
                    N[i, j] += bool(q and q["hae"]["ok"] and q["ssc"]["ok"] and q["ssc"]["stop"] and not q["hae"]["stop"])
    BRAKE_COLLIDES = OK["max_brake"] == 0.0
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.5, 5.4), sharex=True)
    ax.imshow(C, origin="lower", aspect="auto", cmap=cmap, vmin=-0.5, vmax=4.5, extent=ext, interpolation="nearest")
    X, Y = np.meshgrid(GAPS, np.arange(len(DVS)))
    for p, ls in (("coupled", "--"), ("decoupled", "-.")):
        ax.contour(X, Y, OK[p], levels=[0.5], colors="#eb6834", linestyles=ls, linewidths=1.4)
    bx.imshow(N, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=20, extent=ext,
                   interpolation="nearest")
    for i in range(len(DVS)):
        for j, g in enumerate(GAPS):
            if BRAKE_COLLIDES[i, j]:
                ax.add_patch(plt.Rectangle((g - 1, i - 0.5), 2, 1, facecolor="#bdbdbd", hatch="////",
                                           edgecolor="white", lw=0))
            if N[i, j] > 0:
                bx.text(g, i, f"{int(N[i, j])}", ha="center", va="center", fontsize=6,
                        color="white" if N[i, j] > 10 else "#222222")
    for a_, t in ((ax, "(a) HAE-Sync level, $t_c=0.4$ s, $v_e=16.7$ m/s"),
                  (bx, "(b) SSC stops, HAE-Sync does not (valid combinations)")):
        a_.set_yticks(range(len(DVS)), [f"{v:g}" for v in DVS])
        a_.set_ylabel("relative speed $\\Delta v$ (m/s)", fontsize=8)
        if a_ is bx:
            a_.set_xlabel("initial gap $d_0$ (m)", fontsize=8)
        a_.set_title(t, fontsize=8)
        a_.tick_params(labelsize=7)
    # every non-zero cell of (b) carries its count, so no colour bar is needed
    handles = [Patch(facecolor=cmap(k), label=labels[k]) for k in range(len(labels)) if np.any(C == k)]
    handles.append(Patch(facecolor="#bdbdbd", hatch="////", edgecolor="white",
                         label="max-brake rollout collides (not a proof of unavoidability)"))
    handles += [Line2D([], [], color="#eb6834", ls=ls, lw=1.4, label=f"{n}: success boundary")
                for n, ls in (("No HAE", "--"), ("decoupled", "-."))]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.915), h_pad=0.6)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--ssc-boxes", type=float, nargs="*", default=None,
                    help="only re-run SSC with these box durations on the saved grid (e.g. 0.2 0.4 1.0)")
    args = ap.parse_args()
    out_json = os.path.join(HERE, "robustness_map.json")
    if args.ssc_boxes:
        # the box check classifies cells of the SAVED grid: run the plain command
        # first with the same code, or the check compares against a stale grid
        if not os.path.exists(out_json):
            raise SystemExit(f"{out_json} not found: run robustness_map.py without "
                             "--ssc-boxes first (the box check uses the saved grid)")
        print(f"  box check on the saved grid {out_json} (written "
              f"{time.ctime(os.path.getmtime(out_json))})", flush=True)
        with open(out_json) as source:
            rep = json.load(source)
        rep["cells"] = _normalize_cells(rep["cells"])
        rep["summary"] = summarize(rep["cells"])
        rep["ssc_box_check"] = box_check(rep["cells"], args.ssc_boxes, args.workers)
        with open(out_json, "w") as dest:
            json.dump(rep, dest, indent=1)
        return
    if args.plot_only:
        with open(out_json) as source:
            cells = _normalize_cells(json.load(source)["cells"])
    else:
        grid = [(g, dv, tc, ve) for g, dv, tc, ve in itertools.product(GAPS, DVS, TCUTS, VEGOS) if ve - dv >= 0.0]
        t0 = time.time()
        with Pool(args.workers) as pool:
            cells = []
            for k, c in enumerate(pool.imap_unordered(_run, grid, chunksize=4), 1):
                cells.append(c)
                if k % 100 == 0:
                    print(f"  {k}/{len(grid)} cells, {time.time() - t0:.0f} s", flush=True)
        cells.sort(key=lambda c: (c["gap"], c["dv"], c["tc"], c["ve"]))
        s = summarize(cells)
        with open(out_json, "w") as dest:
            json.dump(dict(grid=dict(gaps=GAPS, dvs=DVS, tcuts=TCUTS, vegos=VEGOS, sim_T=SIM_T),
                           summary=s, cells=cells), dest, indent=1)
        print(json.dumps(s, indent=1))
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    plot(cells, os.path.join(HERE, "figs", "robustness_map.png"))
    print("wrote figs/robustness_map.png")


if __name__ == "__main__":
    main()
