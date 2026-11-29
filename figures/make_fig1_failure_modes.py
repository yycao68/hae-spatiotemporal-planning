"""Generate Figure 1 at its final double-column print size.

Run from the repository root:
    python3 figures/make_fig1_failure_modes.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


OUT = Path(__file__).with_name("fig1_failure_modes.png")


def main():
    style = {
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    }
    with plt.rc_context(style):
        fig, (swept, cut_in) = plt.subplots(
            1, 2, figsize=(7.0, 2.85), gridspec_kw={"width_ratios": [1, 1.08]}
        )

        swept.axhspan(0, 3.5, color="#eaf4fb", zorder=0)
        swept.axhspan(3.5, 7, color="#f4f4f4", zorder=0)
        for station in (0, 3.5, 7):
            swept.axhline(station, color="0.65", ls="--", lw=0.8)
        swept.add_patch(
            Rectangle((0.65, 3.45), 2.6, 3.15, facecolor="#ef7777", alpha=0.15,
                      edgecolor="#e05a5a", linestyle="--", linewidth=1.4)
        )
        swept.add_patch(
            Rectangle((1.4, 3.75), 1.1, 1.9, facecolor="#d84a3a",
                      edgecolor="#8d2d23", linewidth=1)
        )
        swept.add_patch(
            Rectangle((1.4, 1.8), 1.1, 1.5, facecolor="#00a8e8",
                      edgecolor="#005b91", linewidth=1)
        )
        swept.text(1.95, 4.65, "Leader", ha="center", va="center", color="white",
                   fontweight="bold")
        swept.text(1.95, 2.55, "Ego", ha="center", va="center", color="white",
                   fontweight="bold")
        swept.annotate(
            "moves forward", xy=(2.55, 6.8), xytext=(2.55, 5.85), ha="center",
            color="#218c36", arrowprops={"arrowstyle": "->", "color": "#218c36"}
        )
        swept.annotate(
            "time-blind\nswept wall", xy=(3.2, 5.5), xytext=(4.35, 4.7),
            ha="center", bbox={"boxstyle": "round,pad=0.25", "fc": "white"},
            arrowprops={"arrowstyle": "->", "color": "#b34c58"}
        )
        swept.set(xlim=(-1.5, 7.1), ylim=(-0.4, 7.7),
                  xlabel="Lateral offset l (m)", ylabel="Station s (m)")
        swept.set_title("(a) Time-blind swept projection")
        swept.grid(alpha=0.18)

        t_before = [0, 3.5]
        lower_before = [0.5, 2.25]
        upper_before = [3.5, 5.25]
        cut_in.fill_between(t_before, lower_before, upper_before,
                            color="#75aadb", alpha=0.35)
        cut_in.plot(t_before, lower_before, color="#2457c5", ls="--", lw=1.2)
        cut_in.plot(t_before, upper_before, color="#2457c5", ls="--", lw=1.2)

        t_after = [3.5 + i * (2.7 / 100) for i in range(101)]
        lower_after = [2.25 + 1.25 * (t - 3.5) for t in t_after]
        upper_after = [5.25 - 1.6 * (t - 3.5) for t in t_after]
        crossing_t = 3.5 + 3.0 / (1.25 + 1.6)
        feasible = [t <= crossing_t for t in t_after]
        cut_in.fill_between(t_after, lower_after, upper_after, where=feasible,
                            color="#f2b34a", alpha=0.45)
        cut_in.fill_between(t_after, upper_after, lower_after,
                            where=[not x for x in feasible],
                            color="#e65b55", alpha=0.45)
        cut_in.plot(t_after, lower_after, color="#2457c5", ls="--", lw=1.2)
        cut_in.plot(t_after, upper_after, color="#2457c5", ls="--", lw=1.2)
        cut_in.axvline(3.5, color="#e87912", lw=1.5)
        cut_in.annotate(
            "cut-in", xy=(3.5, 5.15), xytext=(3.5, 7.25), ha="center",
            color="#b95e0c", arrowprops={"arrowstyle": "->", "color": "#e87912"}
        )
        cut_in.text(1.1, 2.8, "nominal corridor", color="#174b92", ha="center")
        cut_in.text(3.95, 3.6, "narrowing", color="#805400", ha="center")
        cut_in.text(5.45, 2.55, "empty corridor\nQP infeasible", color="#a32020",
                    ha="center", fontweight="bold")
        cut_in.set(xlim=(0, 6.3), ylim=(-0.2, 7.8),
                   xlabel="Time t (s)", ylabel="Station s (m)")
        cut_in.set_title("(b) Cut-in empties the committed ST corridor")
        cut_in.grid(alpha=0.18)

        fig.tight_layout(pad=0.45, w_pad=1.15)
        fig.savefig(OUT, dpi=300, facecolor="white")
        plt.close(fig)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
