"""Reproducibility checks and reader-facing verification plots.

NOTE (2026-11-21): only check_batch_dynamics() still bears on the current paper. The benchmark,
ablation and mixed-event parts exercise the earlier per-axis planners (planners.py); the paper's
tables now come from coupled_tables.py, ssc_compare.py, async_rerun.py, adversarial.py,
reachability.py, l3_sweep.py and bicycle_closed_loop.py.

This script checks the fixed-dynamics algebra, reruns the benchmark and
ablation, validates the bicycle-model stress test, and writes machine-readable
and Markdown reports.  Runtime-dependent latency values are reported but are
not used as pass/fail criteria.

Usage:
    python3 verify_results.py --n-mc 20
    python3 verify_results.py --n-mc 60 --strict
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ablation import (SingleStageSoftDist, SingleStageSoftEmerg,
                      HAELevel1, HAELevel2, HAELevel3)
from benchmark import aggregate
from bicycle import run_lane_change
from common import TripleIntegrator
from mixed_benchmark import run_mixed_benchmark
from planners import DecoupledBaseline, SingleStage, SingleStageHAE, brake_primitive
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E)


HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")


def check_batch_dynamics() -> dict:
    model = TripleIntegrator(N=40, dt=0.2)
    rng = np.random.default_rng(7)
    x0 = np.array([3.0, 12.0, -0.4])
    jerk = rng.uniform(-3.0, 3.0, model.N)
    batch = model.propagate(x0, jerk)

    x = x0.copy()
    recursive = []
    for u in jerk:
        x = model.A @ x + model.B[:, 0] * u
        recursive.append(x.copy())
    recursive = np.asarray(recursive)
    err = float(np.max(np.abs(batch - recursive)))
    return {"max_abs_error": err, "pass": err < 1e-10}


def run_benchmarks(n_mc: int) -> dict:
    output = {}
    for scenario_name, factory in [
        ("A_parallel_blocking", make_scenario_A),
        ("B_aggressive_cut_in", make_scenario_B),
        ("C_stale_intent", make_scenario_C),
        ("D_topology", make_scenario_D),
        ("E_minimum_risk", make_scenario_E),
    ]:
        output[scenario_name] = {}
        for planner in [DecoupledBaseline, SingleStage, SingleStageHAE]:
            output[scenario_name][planner.__name__] = aggregate(
                planner, factory, n_mc=n_mc
            )
    return output


def run_ablation(n_mc: int) -> dict:
    output = {}
    for planner in [SingleStage, SingleStageSoftDist,
                    SingleStageSoftEmerg, SingleStageHAE]:
        output[planner.__name__] = {
            "A": aggregate(planner, make_scenario_A, n_mc=n_mc),
            "B": aggregate(planner, make_scenario_B, n_mc=n_mc),
        }
    return output


def run_level_ablation(n_mc: int) -> dict:
    output = {}
    for name, factory in [("C_L1", make_scenario_C), ("D_L2", make_scenario_D),
                          ("B_L3", make_scenario_B), ("E_L4", make_scenario_E)]:
        output[name] = {}
        for planner in [SingleStage, HAELevel1, HAELevel2,
                        HAELevel3, SingleStageHAE]:
            output[name][planner.__name__] = aggregate(
                planner, factory, n_mc=n_mc)
    return output


def check_brake_primitive() -> dict:
    model = TripleIntegrator(N=40, dt=0.2)
    x0 = np.array([0.0, 16.7, 0.0])
    traj = brake_primitive(model, x0, a_target=-8.0, j_limit=8.0)
    monotone = bool(np.all(np.diff(traj[:, 0]) >= -1e-10)
                    and np.all(traj[:, 1] >= -1e-10))
    stopped = bool(traj[-1, 1] < 1e-8)
    return {"stop_position": float(traj[-1, 0]),
            "monotone_no_reverse": monotone, "stopped": stopped,
            "pass": monotone and stopped}


def run_bicycle_checks() -> dict:
    aggressive = run_lane_change(25.0, 1.5)
    capped = run_lane_change(25.0, 1.5, lat_acc_limit=3.5)
    return {
        "aggressive": aggressive,
        "speed_aware_cap": capped,
        # the bicycle proxy saturates curvature at the tire limit, so utilization
        # is clipped at 1.00: "> 1.0" could never hold (2026-11-26); test saturation
        "pass": aggressive["peak_friction"] >= 1.0 - 1e-6
                and capped["peak_friction"] < 1.0,
    }


def evaluate_claims(batch: dict, brake: dict, benchmark: dict,
                    level_ablation: dict, mixed: dict, bicycle: dict) -> dict:
    a = benchmark["A_parallel_blocking"]
    b = benchmark["B_aggressive_cut_in"]
    c = benchmark["C_stale_intent"]
    d = benchmark["D_topology"]
    e = benchmark["E_minimum_risk"]
    claims = {
        "batch_dynamics_matches_recursive_rollout": batch["pass"],
        "minimum_risk_stop_is_consistent_and_no_reverse": brake["pass"],
        "hae_recovers_cut_in": (
            b["SingleStageHAE"]["success_rate"] >= 90.0
            and b["SingleStageHAE"]["success_rate"]
            > b["SingleStage"]["success_rate"]
        ),
        "time_aware_planner_reduces_scenario_A_jerk": (
            a["SingleStageHAE"]["max_jerk"]
            <= a["DecoupledBaseline"]["max_jerk"]
        ),
        "hae_activates_in_cut_in": b["SingleStageHAE"]["escape_rate"] > 0.0,
        "l1_recovers_stale_intent": (
            c["SingleStageHAE"]["success_rate"] > c["SingleStage"]["success_rate"]
            and c["SingleStageHAE"]["level_rates"]["L1"] > 0.0),
        "l2_reconstructs_topology": (
            d["SingleStageHAE"]["success_rate"] > d["SingleStage"]["success_rate"]
            and d["SingleStageHAE"]["level_rates"]["L2"] > 0.0),
        "l3_emergency_qp_recovers_moderate_cutin": (
            level_ablation["B_L3"]["HAELevel3"]["success_rate"]
            > level_ablation["B_L3"]["HAELevel2"]["success_rate"]),
        "l4_recovers_when_l3_is_insufficient": (
            e["SingleStageHAE"]["success_rate"] > e["HAELevel3"]["success_rate"]
            if "HAELevel3" in e else
            level_ablation["E_L4"]["SingleStageHAE"]["success_rate"]
            > level_ablation["E_L4"]["HAELevel3"]["success_rate"]),
        "mixed_events_are_safe_and_select_minimum_level": (
            mixed["full_hae_success_rate"] >= 95.0
            and mixed["exact_selection_rate"] >= 90.0
            and mixed["under_escalation_rate"] <= 5.0),
        "speed_aware_lateral_cap_avoids_saturation": bicycle["pass"],
    }
    claims["all_pass"] = all(claims.values())
    return claims


def plot_dashboard(benchmark: dict, bicycle: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    planners = ["DecoupledBaseline", "SingleStage", "SingleStageHAE"]
    labels = ["Decoupled", "Per-axis, no ladder", "Legacy per-axis HAE"]
    colors = ["#c94c4c", "#e59f3a", "#2f9d68"]
    a = benchmark["A_parallel_blocking"]
    b = benchmark["B_aggressive_cut_in"]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    x = np.arange(3)
    axes[0, 0].bar(x, [b[p]["success_rate"] for p in planners], color=colors)
    axes[0, 0].set_title("Aggressive cut-in success")
    axes[0, 0].set_ylabel("success rate (%)")
    axes[0, 0].set_ylim(0, 105)

    axes[0, 1].bar(x, [a[p]["max_jerk"] for p in planners], color=colors)
    axes[0, 1].set_title("Parallel-traffic comfort")
    axes[0, 1].set_ylabel("median peak jerk (m/s³)")

    axes[1, 0].bar(x, [b[p]["p99"] for p in planners], color=colors)
    axes[1, 0].set_title("Cut-in planning latency")
    axes[1, 0].set_ylabel("p99 latency (ms)")

    frictions = [
        bicycle["aggressive"]["peak_friction"],
        bicycle["speed_aware_cap"]["peak_friction"],
    ]
    axes[1, 1].bar([0, 1], frictions, color=["#c94c4c", "#2f9d68"])
    axes[1, 1].axhline(1.0, color="black", ls="--", lw=1, label="friction limit")
    axes[1, 1].set_title("Bicycle-model feasibility")
    axes[1, 1].set_ylabel("peak friction utilization")
    axes[1, 1].set_xticks([0, 1], ["1.5 s plan", "speed-aware cap"])
    axes[1, 1].legend(frameon=False, fontsize=8)

    for ax in axes.flat[:3]:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.25)
    axes[1, 1].grid(axis="y", alpha=0.25)
    fig.suptitle("Verification dashboard", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_markdown(report: dict, path: str) -> None:
    claims = report["claims"]
    b = report["benchmark"]["B_aggressive_cut_in"]
    a = report["benchmark"]["A_parallel_blocking"]
    c = report["benchmark"]["C_stale_intent"]
    d = report["benchmark"]["D_topology"]
    e = report["benchmark"]["E_minimum_risk"]
    lines = [
        "# Verification report",
        "",
        f"Monte Carlo runs per planner/scenario: **{report['n_mc']}**.",
        "",
        "## Claim checks",
        "",
    ]
    for name, passed in claims.items():
        if name == "all_pass":
            continue
        lines.append(f"- {'PASS' if passed else 'FAIL'} — {name.replace('_', ' ')}")
    lines.extend([
        "",
        "## Key reproduced results",
        "",
        "| Planner | Scenario A success | Scenario A jerk | Scenario B success | Scenario B p99 |",
        "|---|---:|---:|---:|---:|",
    ])
    for key, label in [
        ("DecoupledBaseline", "Decoupled"),
        ("SingleStage", "Per-axis, no ladder"),
        ("SingleStageHAE", "Legacy per-axis HAE"),
    ]:
        lines.append(
            f"| {label} | {a[key]['success_rate']:.1f}% | "
            f"{a[key]['max_jerk']:.2f} m/s³ | {b[key]['success_rate']:.1f}% | "
            f"{b[key]['p99']:.2f} ms |"
        )
    lines.extend([
        "",
        "Latency is machine- and load-dependent and is therefore reported, not asserted.",
        "",
        f"Overall status: **{'PASS' if claims['all_pass'] else 'FAIL'}**.",
        "",
        "## Escape-level scenarios",
        "",
        "| Scenario | Nominal success | Legacy per-axis HAE success | Activated level(s) |",
        "|---|---:|---:|---|",
        f"| C: stale intent | {c['SingleStage']['success_rate']:.1f}% | "
        f"{c['SingleStageHAE']['success_rate']:.1f}% | "
        f"{c['SingleStageHAE']['level_rates']} |",
        f"| D: topology reconstruction | {d['SingleStage']['success_rate']:.1f}% | "
        f"{d['SingleStageHAE']['success_rate']:.1f}% | "
        f"{d['SingleStageHAE']['level_rates']} |",
        f"| B: emergency QP | {b['SingleStage']['success_rate']:.1f}% | "
        f"{b['SingleStageHAE']['success_rate']:.1f}% | "
        f"{b['SingleStageHAE']['level_rates']} |",
        f"| E: minimum-risk stop | {e['SingleStage']['success_rate']:.1f}% | "
        f"{e['SingleStageHAE']['success_rate']:.1f}% | "
        f"{e['SingleStageHAE']['level_rates']} |",
    ])
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-mc", type=int, default=20)
    parser.add_argument("--strict", action="store_true",
                        help="Return a non-zero exit code if a claim check fails.")
    args = parser.parse_args()

    batch = check_batch_dynamics()
    benchmark = run_benchmarks(args.n_mc)
    ablation = run_ablation(args.n_mc)
    level_ablation = run_level_ablation(args.n_mc)
    mixed = run_mixed_benchmark(n_per_level=2, seed=2026)
    brake = check_brake_primitive()
    bicycle = run_bicycle_checks()
    claims = evaluate_claims(
        batch, brake, benchmark, level_ablation, mixed, bicycle)
    report = {
        "n_mc": args.n_mc,
        "batch_dynamics": batch,
        "brake_primitive": brake,
        "benchmark": benchmark,
        "ablation": ablation,
        "level_ablation": level_ablation,
        "mixed_benchmark_smoke": mixed,
        "bicycle": bicycle,
        "claims": claims,
    }

    json_path = os.path.join(HERE, "verification.json")
    md_path = os.path.join(HERE, "verification.md")
    fig_path = os.path.join(FIG_DIR, "verification_dashboard.png")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2,
                  default=lambda value: value.item()
                  if isinstance(value, np.generic) else str(value))
    write_markdown(report, md_path)
    plot_dashboard(benchmark, bicycle, fig_path)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {fig_path}")
    print("PASS" if claims["all_pass"] else "FAIL")
    return 1 if args.strict and not claims["all_pass"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
