"""Figures 4 and 5 of the paper (scenario D, scenario E) with the COUPLED planners the paper evaluates:
the classical decoupled pipeline, the coupled QP without HAE, and the coupled QP + HAE. One deterministic
episode per scenario: S-T diagram, speed, lateral offset.

(benchmark.plot_representative draws the same panels for the earlier per-axis planners of planners.py;
it is kept for the legacy benchmark only.)

Run:  python3 make_scenario_figs.py      -> figs/scenario_D.png, figs/scenario_E.png
"""
from __future__ import annotations

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from benchmark import DT_EXEC, rollout  # noqa: E402
from common import TripleIntegrator  # noqa: E402
from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE  # noqa: E402
from planners import DecoupledBaseline  # noqa: E402
from scenarios import EGO_LANE, ADJ_LANE, make_scenario_D, make_scenario_E  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
PLANNERS = [(DecoupledBaseline, "Decoupled (DP+PJ)", "tab:red"),
            (CoupledSingleStage, "Coupled QP (no HAE)", "tab:orange"),
            (CoupledSingleStageHAE, "Coupled QP + HAE", "tab:green")]


def main():
    np.seterr(all="ignore")
    model = TripleIntegrator(N=40, dt=0.2)
    os.makedirs(FIG, exist_ok=True)
    for factory, tag, title in [(make_scenario_D, "D", "Scenario D: Topology Reconstruction"),
                                (make_scenario_E, "E", "Scenario E: Minimum-Risk Stop")]:
        double_column = tag == "D"
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(7.0, 2.7) if double_column else (15, 4.2)
        )
        for cls, label, color in PLANNERS:
            r = rollout(cls(model), factory())
            ts = (np.arange(len(r["s_hist"])) + 1) * DT_EXEC
            ax1.plot(ts, r["s_hist"], color=color, lw=2, label=label)
            ax2.plot(ts, r["v_hist"], color=color, lw=2)
            ax3.plot(ts, r["l_hist"], color=color, lw=2)
            print(f"  {tag} {label:22s} success={r['success']} collided={r['collided']} "
                  f"avg v={r['avg_speed']:.1f} m/s")
        scn = factory()
        ts = (np.arange(int(scn.sim_T / DT_EXEC)) + 1) * DT_EXEC
        for ob in scn.obstacles:
            ax1.plot(ts, [ob.state(t)[0] for t in ts], "k--", lw=1, alpha=0.6)
        font = 8.5 if double_column else None
        title_font = 9 if double_column else None
        tick_font = 8 if double_column else None
        ax1.set_xlabel("t (s)", fontsize=font); ax1.set_ylabel("station s (m)", fontsize=font)
        ax1.set_title(f"{title}: S-T" if not double_column else "Scenario D: S-T",
                      fontsize=title_font)
        ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
        ax2.set_xlabel("t (s)", fontsize=font); ax2.set_ylabel("speed (m/s)", fontsize=font)
        ax2.set_title("Ego speed", fontsize=title_font); ax2.grid(alpha=0.3)
        ax3.set_xlabel("t (s)", fontsize=font); ax3.set_ylabel("lateral offset (m)", fontsize=font)
        ax3.set_title("Ego lateral position", fontsize=title_font)
        ax3.axhline(EGO_LANE, color="0.6", ls=":", lw=1); ax3.axhline(ADJ_LANE, color="0.6", ls=":", lw=1)
        ax3.grid(alpha=0.3)
        if double_column:
            for ax in (ax1, ax2, ax3):
                ax.tick_params(labelsize=tick_font)
            fig.tight_layout(pad=0.5, w_pad=0.9)
        else:
            fig.tight_layout()
        out = os.path.join(FIG, f"scenario_{tag}.png")
        fig.savefig(out, dpi=300 if double_column else 130); plt.close(fig)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
