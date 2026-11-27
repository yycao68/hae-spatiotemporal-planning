"""Randomized mixed-event benchmark for automatic HAE level selection.

Unlike the mechanism-isolation scenarios, each episode first samples an event
family (nominal/L0 or one of L1--L4) and then samples its continuous parameters.
The planner is not told the label. Evaluation reports safety/progress success,
the confusion matrix between required and observed maximum escape level, and
under/over-escalation rates.

Run:
    python3 mixed_benchmark.py --n-per-level 10
"""

from __future__ import annotations

import argparse
import copy
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import rollout
from ablation import HAELevel1, HAELevel2, HAELevel3
from common import TripleIntegrator
from planners import SingleStage, SingleStageHAE
from scenarios import (ADJ_LANE, EGO_LANE, Obstacle, Scenario,
                       make_scenario_B, make_scenario_C, make_scenario_D,
                       make_scenario_E)


HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")


def sample_mixed_case(required_level: int, rng: np.random.Generator) -> Scenario:
    """Sample one case whose lowest intended recovery class is L0--L4."""
    if required_level == 0:
        v0 = rng.uniform(8.0, 14.0)
        return Scenario(
            name="M0_nominal_clear",
            ego_s=0.0, ego_v=v0, obstacles=[],
            allow_lane_change=False, sim_T=4.0,
            desired_speed=rng.uniform(v0, min(16.7, v0 + 3.0)),
            min_avg_speed=3.0,
        )

    if required_level == 1:
        scn = make_scenario_C()
        scn.name = "M1_stale_intent"
        scn.ego_v = rng.uniform(0.0, 0.15)
        scn.sim_T = rng.uniform(3.8, 4.3)
        return scn

    if required_level == 2:
        scn = make_scenario_D()
        scn.name = "M2_topology"
        scn.ego_v = rng.uniform(11.5, 12.5)
        scn.desired_speed = scn.ego_v
        scn.obstacles[0].s0 = rng.uniform(19.7, 20.3)
        scn.obstacles[0].v = rng.uniform(4.8, 5.2)
        scn.min_avg_speed = 8.0
        return scn

    if required_level == 3:
        # Intermediate cut-in at the validated L3 niche (~18 m): the coupled
        # nominal QP fails but the emergency-intent QP recovers without a full
        # stop (see l3_sweep.py / Table III).
        scn = make_scenario_E()
        scn.name = "M3_emergency_intent"
        scn.obstacles[0].s0 = rng.uniform(17.8, 18.2)
        scn.obstacles[0].v = rng.uniform(7.9, 8.1)
        scn.obstacles[0].t_cut = rng.uniform(0.38, 0.42)
        return scn

    if required_level == 4:
        scn = make_scenario_E()
        scn.name = "M4_minimum_risk"
        scn.obstacles[0].s0 = rng.uniform(15.8, 16.2)
        scn.obstacles[0].v = rng.uniform(7.9, 8.1)
        scn.obstacles[0].t_cut = rng.uniform(0.38, 0.42)
        return scn

    raise ValueError(f"required_level must be in [0,4], got {required_level}")


_TASK = {"0": "A", "1": "C", "2": "D", "3": "E", "4": "E"}   # mixed family -> scenario rule


def _episode_success(scn: Scenario, result: dict) -> bool:
    """The rollout task definitions (benchmark.episode_success) for mixed-case
    names: M0 like A, M1 like C, M2 like D (min_avg_speed), M3/M4 like E. Before
    2026-11-26 this was a separate copy of the same rules."""
    from types import SimpleNamespace
    from benchmark import episode_success
    task = SimpleNamespace(name=_TASK[scn.name[1]], min_avg_speed=scn.min_avg_speed)
    return episode_success(task, result["collided"], result["deadlock"], result["avg_speed"])


def record_oracle_selection(confusion, successes, observed):
    required = next((level for level, success in enumerate(successes) if success), None)
    if required is not None:
        confusion[required, observed] += 1
    return required


def run_mixed_benchmark(n_per_level: int = 10, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    model = TripleIntegrator(N=40, dt=0.2)
    confusion = np.zeros((5, 5), dtype=int)
    full_success = np.zeros(5, dtype=int)
    nominal_success = np.zeros(5, dtype=int)
    records = []

    variants = [SingleStage, HAELevel1, HAELevel2, HAELevel3, SingleStageHAE]
    family_counts = np.zeros(5, dtype=int)
    for family in range(5):
        for _ in range(n_per_level):
            scn = sample_mixed_case(family, rng)
            family_counts[family] += 1
            variant_results = [
                rollout(cls(model), copy.deepcopy(scn)) for cls in variants
            ]
            successes = [_episode_success(scn, result)
                         for result in variant_results]
            full_result = variant_results[-1]
            observed = int(full_result["escape_level"])
            required = record_oracle_selection(confusion, successes, observed)
            nominal_ok = successes[0]
            full_ok = successes[-1]
            if required is not None:
                nominal_success[required] += int(nominal_ok)
                full_success[required] += int(full_ok)
            records.append({
                "sampled_family": family,
                "required_level": required,
                "observed_level": observed,
                "nominal_success": nominal_ok,
                "full_hae_success": full_ok,
                "levels_used": full_result["escape_levels_used"],
            })

    total = 5 * n_per_level
    exact = int(np.trace(confusion))
    under = int(sum(confusion[i, :i].sum() for i in range(5)))
    over = int(sum(confusion[i, i + 1:].sum() for i in range(5)))
    return {
        "n_per_level": n_per_level,
        "total_episodes": total,
        "unsolved": total - int(confusion.sum()),
        "seed": seed,
        "confusion": confusion.tolist(),
        "sampled_family_counts": {
            f"L{i}": int(family_counts[i]) for i in range(5)
        },
        "oracle_level_counts": {
            f"L{i}": int(confusion[i].sum()) for i in range(5)
        },
        "nominal_success_rate": float(100.0 * nominal_success.sum() / total),
        "full_hae_success_rate": float(100.0 * full_success.sum() / total),
        "per_level_nominal_success": {
            f"L{i}": (float(100.0 * nominal_success[i] / confusion[i].sum())
                      if confusion[i].sum() else None)
            for i in range(5)
        },
        "per_level_full_success": {
            f"L{i}": (float(100.0 * full_success[i] / confusion[i].sum())
                      if confusion[i].sum() else None)
            for i in range(5)
        },
        "exact_selection_rate": float(100.0 * exact / total),
        "under_escalation_rate": float(100.0 * under / total),
        "over_escalation_rate": float(100.0 * over / total),
        "records": records,
    }


def write_markdown(report: dict, path: str) -> None:
    lines = [
        "# Mixed-event benchmark",
        "",
        f"Episodes: **{report['total_episodes']}** "
        f"({report['n_per_level']} per sampled event family), seed {report['seed']}.",
        "The required level is the lowest enabled configuration that succeeds "
        "on that exact sampled episode.",
        f"Unsolved (no required level): {report['unsolved']}. Selection rates use all episodes.",
        "",
        f"- Nominal success: {report['nominal_success_rate']:.1f}%",
        f"- Full HAE success: {report['full_hae_success_rate']:.1f}%",
        f"- Exact level selection: {report['exact_selection_rate']:.1f}%",
        f"- Under-escalation: {report['under_escalation_rate']:.1f}%",
        f"- Over-escalation: {report['over_escalation_rate']:.1f}%",
        "",
        "| Required | Nominal success | Full HAE success |",
        "|---|---:|---:|",
    ]
    for level in range(5):
        nominal = report["per_level_nominal_success"][f"L{level}"]
        full = report["per_level_full_success"][f"L{level}"]
        lines.append(
            f"| L{level} | {'—' if nominal is None else f'{nominal:.1f}%'} | "
            f"{'—' if full is None else f'{full:.1f}%'} |")
    lines.extend([
        "",
        "## Selection confusion matrix",
        "",
        "Rows are required levels; columns are the maximum activated levels.",
        "",
        "| Required \\\\ Observed | L0 | L1 | L2 | L3 | L4 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for i, row in enumerate(report["confusion"]):
        lines.append(f"| L{i} | " + " | ".join(str(v) for v in row) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def plot_confusion(report: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    matrix = np.asarray(report["confusion"])
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    image = ax.imshow(matrix, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xticks(range(5), [f"L{i}" for i in range(5)])
    ax.set_yticks(range(5), [f"L{i}" for i in range(5)])
    ax.set_xlabel("maximum activated level")
    ax.set_ylabel("required level")
    ax.set_title("Mixed-event HAE level selection")
    fig.colorbar(image, ax=ax, shrink=0.8, label="episodes")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-level", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    report = run_mixed_benchmark(args.n_per_level, args.seed)
    json_path = os.path.join(HERE, "mixed_results.json")
    md_path = os.path.join(HERE, "mixed_results.md")
    fig_path = os.path.join(FIG_DIR, "legacy_mixed_level_confusion.png")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    write_markdown(report, md_path)
    plot_confusion(report, fig_path)
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    print(f"wrote {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
