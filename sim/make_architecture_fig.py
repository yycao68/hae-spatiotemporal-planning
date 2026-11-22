"""Generate the system-architecture figure: the joint-QP planning pipeline and the
four-level Hybrid Adaptive Escape supervision (Fig. 2 in the paper)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")


def box(x, y, w, h, text, fc="#eef3fb", ec="#3a5e8c", fs=8.4, lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2, style="-|>", color="#222", lw=1.4, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, lw=lw,
                                 color=color, mutation_scale=12, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


# --- top pipeline ---
box(0.2, 5.0, 2.3, 1.3, "Perception\n& prediction\n$\\hat{s}_o(t)$")
box(3.0, 5.0, 2.6, 1.3, "Time-aware\nS–L–T corridor\n(per-time bounds)")
box(6.1, 4.8, 3.1, 1.7, "Joint coupled QP\nfrozen Hessian $H$\n$|a_s|{+}|a_l|\\leq A_{\\max}$\n$+\\,c^\\top U$ (HAE)", fc="#fdf1e3", ec="#c87a2a")
box(9.7, 5.0, 2.1, 1.3, "Execute\nfirst control\n$u_0$")

arrow(2.5, 5.65, 3.0, 5.65)
arrow(5.6, 5.65, 6.1, 5.65)
arrow(9.2, 5.65, 9.7, 5.65)

# --- HAE supervisor ---
box(3.0, 0.4, 6.2, 3.0, "", fc="#f3eefb", ec="#6b4e9e", lw=1.4)
ax.text(6.1, 3.05, "HAE supervisor  (monitors infeasibility / stagnation)",
        ha="center", va="center", fontsize=8.6, weight="bold", color="#4a2f7a")
lev = [("L1  linear-cost $c^\\top U$  (Hessian frozen)", 2.45),
       ("L2  rebuild maneuver topology", 1.95),
       ("L3  emergency intent (bounds / refs)", 1.45),
       ("L4  minimum-risk stop (overrides QP)", 0.95)]
for t, y in lev:
    ax.text(3.35, y, t, ha="left", va="center", fontsize=8.0)

# monitor feedback (execute -> supervisor)
arrow(10.0, 5.0, 9.0, 3.4, ls="--", color="#6b4e9e", rad=-0.2)
ax.text(10.15, 4.1, "state,\nfeasibility", ha="left", va="center", fontsize=7.2, color="#6b4e9e")
# actions of each level
arrow(7.0, 2.55, 7.3, 4.8, ls="--", color="#c87a2a", rad=0.0)     # L1 -> QP (linear cost)
arrow(4.3, 3.0, 4.3, 5.0, ls="--", color="#3a5e8c", rad=0.0)      # L2 -> corridor
arrow(8.2, 1.55, 8.4, 4.8, ls="--", color="#c87a2a", rad=-0.15)   # L3 -> QP (params)
arrow(8.9, 0.95, 10.5, 5.0, ls="--", color="#a33", rad=-0.18)     # L4 -> execute (override)
ax.text(7.45, 3.7, "inject $c$", ha="left", va="center", fontsize=7.0, color="#c87a2a")
ax.text(4.4, 3.9, "rebuild", ha="left", va="center", fontsize=7.0, color="#3a5e8c")
ax.text(9.2, 2.5, "override", ha="left", va="center", fontsize=7.0, color="#a33")

fig.tight_layout()
fig.savefig("figs/architecture.png", dpi=200, bbox_inches="tight")
print("wrote figs/architecture.png")
