"""HAE-Sync headline evaluation: benchmark, level ablation and mixed-event tables on the coupled single-stage
planner (hardened solve, comfort jerk), with Wilson 95% CIs.

  Table I   - main benchmark: classical decoupled baseline + coupled recovery
              variants (soft-constrained, single-fallback, no-HAE, +HAE).
  Table II  - escape-level ablation on the coupled planner (Nominal..L4).
    Table III - mixed-event per-planner success + HAE-Sync oracle level selection.

Run:  python3 coupled_tables.py --n-mc 50 --n-per-level 10
Writes coupled_tables.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np

from baselines_ci import scenario_success, wilson
from benchmark import rollout
from common import TripleIntegrator
from planner_variants import planner_label
from planners import DecoupledBaseline
from coupled_planner import (CoupledSingleStage, CoupledSingleStageHAE,
                             CoupledSoftConstrained, CoupledSingleFallback,
                             CoupledHAELevel1, CoupledHAELevel2, CoupledHAELevel3)
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E)
from mixed_benchmark import sample_mixed_case, _episode_success, record_oracle_selection

HERE = os.path.dirname(os.path.abspath(__file__))

SCN = [("A: parallel blocking", make_scenario_A),
       ("B: moderate cut-in", make_scenario_B),
       ("C: stale intent", make_scenario_C),
       ("D: topology trap", make_scenario_D),
       ("E: minimum-risk stop", make_scenario_E)]

T1 = [("Decoupled DP+PJ (classical)", DecoupledBaseline),
      ("Coupled soft-constrained QP", CoupledSoftConstrained),
      ("Coupled single fallback", CoupledSingleFallback),
      ("Coupled, no HAE", CoupledSingleStage),
      ("Coupled + HAE", CoupledSingleStageHAE)]

LEVELS = [("Nominal", CoupledSingleStage), ("L1", CoupledHAELevel1),
          ("L2", CoupledHAELevel2), ("L3", CoupledHAELevel3),
          ("L4", CoupledSingleStageHAE)]
ABL_SCN = [("C: stale intent", make_scenario_C), ("D: topology trap", make_scenario_D),
           ("B: moderate cut-in", make_scenario_B), ("E: minimum-risk stop", make_scenario_E)]


def table1(n_mc):
    """Per scenario and planner. For the cut-in scenarios (B, E) the physical
    reference -- maximum braking from t = 0 (the L4 law), see robustness_map --
    is added: with the +-20% perturbation (2026-11-26) some E draws cannot be
    avoided by braking at all, which bounds every planner's success."""
    from robustness_map import _MaxBrake
    out = {}
    for sname, sf in SCN:
        out[sname] = {}
        rows = T1 + ([("Max-brake bound (reference)", _MaxBrake)]
                     if sname[0] in "BE" else [])
        for label, cls in rows:
            r = scenario_success(cls, sf, n_mc=n_mc)
            out[sname][label] = r
            print(f"  [T1] {sname.split(':')[0]:>2} {planner_label(label):30s} {r['rate']:5.1f}% jerk={r['median_jerk']:.2f}")
    return out


def table2(n_mc):
    out = {}
    for sname, sf in ABL_SCN:
        out[sname] = {}
        for label, cls in LEVELS:
            r = scenario_success(cls, sf, n_mc=n_mc)
            out[sname][label] = r["rate"]
            print(f"  [T2] {sname.split(':')[0]:>2} {label:8s} {r['rate']:5.1f}%")
    return out


def table3(n_per_level, seed=2026):
    """Per-planner mixed success + coupled HAE oracle level selection."""
    model = TripleIntegrator(N=40, dt=0.2)
    # per-planner success
    per = {}
    for label, cls in T1:
        rng = np.random.default_rng(seed)
        succ = tot = 0
        for fam in range(5):
            for _ in range(n_per_level):
                scn = sample_mixed_case(fam, rng)
                r = rollout(cls(model), copy.deepcopy(scn))
                succ += int(_episode_success(scn, r)); tot += 1
        lo, hi = wilson(succ, tot)
        per[label] = dict(rate=100.0 * succ / tot, k=succ, n=tot, ci=(lo, hi))
        print(f"  [T3] {planner_label(label):30s} {per[label]['rate']:5.1f}%  ({succ}/{tot})")
    # oracle level selection with coupled level variants
    rng = np.random.default_rng(seed)
    variants = [CoupledSingleStage, CoupledHAELevel1, CoupledHAELevel2,
                CoupledHAELevel3, CoupledSingleStageHAE]
    conf = np.zeros((5, 5), int)
    total = 5 * n_per_level
    for fam in range(5):
        for _ in range(n_per_level):
            scn = sample_mixed_case(fam, rng)
            res = [rollout(c(model), copy.deepcopy(scn)) for c in variants]
            ok = [_episode_success(scn, r) for r in res]
            record_oracle_selection(conf, ok, int(res[-1]["escape_level"]))
    exact = int(np.trace(conf))
    under = int(sum(conf[i, :i].sum() for i in range(5)))
    over = int(sum(conf[i, i + 1:].sum() for i in range(5)))
    oracle = dict(confusion=conf.tolist(), total_episodes=total, unsolved=total - int(conf.sum()),
                  exact=100.0 * exact / total, under=100.0 * under / total,
                  over=100.0 * over / total)
    print(f"  [T3] oracle exact={oracle['exact']:.0f}% under={oracle['under']:.0f}% over={oracle['over']:.0f}% unsolved={oracle['unsolved']}/{total}")
    plot_confusion(conf, os.path.join(HERE, "figs", "mixed_level_confusion.png"))
    return {"per_planner": per, "oracle": oracle}


def plot_confusion(conf, path):
    """Write the mixed-event oracle confusion figure used in the paper (Fig. 5)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = np.asarray(conf)
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(M, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(M[i, j]), ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black")
    ax.set_xticks(range(5), [f"L{i}" for i in range(5)])
    ax.set_yticks(range(5), [f"L{i}" for i in range(5)])
    ax.set_xlabel("maximum activated level")
    ax.set_ylabel("required level")
    ax.set_title("HAE-Sync mixed-event level selection")
    fig.colorbar(im, ax=ax, shrink=0.8, label="episodes")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"  [T3] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=50)      # the paper's 50 episodes
    ap.add_argument("--n-per-level", type=int, default=10)
    ap.add_argument("--tables", type=int, nargs="+", default=[1, 2, 3],
                    help="which tables to (re)run, e.g. --tables 3 for mixed+oracle only")
    args = ap.parse_args()
    np.seterr(all="ignore")
    out = os.path.join(HERE, "coupled_tables.json")
    # Load any existing results so a partial re-run (e.g. --tables 3) updates in place.
    rep = {}
    if os.path.exists(out):
        with open(out) as stream:
            rep = json.load(stream)
    counts = rep.setdefault("table_n_mc", {key: rep.get("n_mc") for key in ("table1", "table2") if key in rep})

    def save():  # incremental save so a long run is never lost mid-way
        if counts:
            values = set(counts.values())
            rep["n_mc"] = next(iter(values)) if len(values) == 1 else None
        with open(out, "w") as f:
            json.dump(rep, f, indent=2)

    if 1 in args.tables:
        print("=== Table I (main benchmark) ===")
        rep["table1"] = table1(args.n_mc)
        counts["table1"] = args.n_mc
        save()
    if 2 in args.tables:
        print("=== Table II (level ablation) ===")
        rep["table2"] = table2(args.n_mc)
        counts["table2"] = args.n_mc
        save()
    if 3 in args.tables:
        # Table III draws the L3 family from the validated intermediate-cut-in
        # band (mixed_benchmark.sample_mixed_case), so L3 is populated in the
        # oracle. This reproduces the paper's mixed table and confusion figure.
        print("=== Table III (mixed + oracle) ===")
        rep["table3"] = table3(args.n_per_level)
        rep["n_per_level"] = args.n_per_level
        save()
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
