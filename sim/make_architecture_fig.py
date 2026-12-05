"""Generate the system-architecture figure: the joint-QP planning pipeline and the
four-level Hybrid Asynchronous Escape supervision (Fig. 2 in the paper).

Every escape level is its own box under the pipeline stage it changes, and a straight
arrow leaves the top of that box and ends on that stage."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, RED, PURPLE = "#3a5e8c", "#c87a2a", "#b3262b", "#6b4e9e"

fig, ax = plt.subplots(figsize=(7.6, 4.0))
ax.set_xlim(0, 13.3); ax.set_ylim(0, 7); ax.axis("off")


def box(x, y, w, h, text, fc="#eef3fb", ec=BLUE, fs=8.0, lw=1.3, color="black", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=color, weight=weight, linespacing=1.25)


def flow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", lw=1.4, color="#222",
                                 mutation_scale=12, shrinkA=0, shrinkB=0))


def link(x, y_from, y_to, color, label, side="right"):
    """Straight vertical arrow from the top edge of a level box (dot) to a pipeline stage."""
    ax.plot([x], [y_from], "o", ms=4.5, color=color, zorder=5)
    ax.add_patch(FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>", lw=1.8, color=color,
                                 mutation_scale=13, shrinkA=0, shrinkB=0, zorder=4))
    ax.text(x + (0.12 if side == "right" else -0.12), (y_from + y_to) / 2 + 0.1, label,
            ha="left" if side == "right" else "right", va="center", fontsize=7.2, color=color)


# --- planning pipeline (top row) ---
box(0.2, 5.0, 2.3, 1.3, "Perception\n& prediction\n$\\hat{s}_o(t)$")
box(3.0, 5.0, 2.6, 1.3, "Time-aware\nS–L–T corridor\n(per-time bounds)")
box(6.1, 4.8, 3.1, 1.7, "Joint coupled QP\nfrozen Hessian $H$\n$|a_s|{+}|a_l|\\leq A_{\\max}$\n$+\\,c^\\top U$ (HAE)",
    fc="#fdf1e3", ec=ORANGE)
box(9.7, 5.0, 2.1, 1.3, "Execute\nfirst control\n$u_0$")
flow(2.5, 5.65, 3.0, 5.65)
flow(5.6, 5.65, 6.1, 5.65)
flow(9.2, 5.65, 9.7, 5.65)

# --- HAE supervisor: frame with one box per level, ordered by the stage each level changes ---
box(2.8, 0.2, 9.0, 3.3, "", fc="#f3eefb", ec=PURPLE, lw=1.4)
ax.text(7.3, 0.55, "HAE supervisor  (monitors infeasibility / stagnation)",
        ha="center", va="center", fontsize=7.6, weight="bold", color="#4a2f7a")
levels = [(3.0, 2.6, "L2", "rebuild maneuver\ntopology", BLUE),
          (5.8, 1.7, "L1", "linear cost $c^\\top U$\n(Hessian frozen)", ORANGE),
          (7.7, 1.7, "L3", "emergency intent\n(bounds / refs)", ORANGE),
          (9.7, 2.1, "L4", "minimum-risk stop\n(replaces QP output)", RED)]
for x, w, tag, txt, c in levels:
    box(x, 0.95, w, 1.95, "", fc="white", ec=c, lw=1.6)
    ax.text(x + w / 2, 2.55, tag, ha="center", va="center", fontsize=9, weight="bold", color=c)
    ax.text(x + w / 2, 1.7, txt, ha="center", va="center", fontsize=7.0, linespacing=1.25)

# --- what each level acts on (start: top edge of its box, end: the stage it modifies) ---
link(4.3, 2.9, 5.0, BLUE, "rebuild corridor")
link(6.65, 2.9, 4.8, ORANGE, "inject $c$")
link(8.55, 2.9, 4.8, ORANGE, "set bounds, refs")
link(10.2, 2.9, 5.0, RED, "override", side="right")

# --- monitoring input: Execute -> supervisor ---
ax.add_patch(FancyArrowPatch((11.45, 5.0), (11.45, 3.5), arrowstyle="-|>", lw=1.8, color=PURPLE,
                             mutation_scale=13, shrinkA=0, shrinkB=0, zorder=4))
ax.plot([11.45], [5.0], "o", ms=4.5, color=PURPLE, zorder=5)
ax.text(11.57, 4.25, "state,\nfeasibility", ha="left", va="center", fontsize=7.2, color=PURPLE)

fig.tight_layout()
fig.savefig("figs/architecture.png", dpi=200, bbox_inches="tight")
print("wrote figs/architecture.png")
