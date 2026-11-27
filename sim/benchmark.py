"""
Closed-loop Monte-Carlo benchmark comparing the decoupled production pipeline
against the single-stage spatiotemporal QP, with and without HAE.

Run:  python3 benchmark.py
Outputs: a printed comparison table, results.md, and figures under figs/.
"""

from __future__ import annotations

import os
import time
import numpy as np
from common import executed_samples, hold_acceleration
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import TripleIntegrator, collision, iso2631_weighted_rms
from scenarios import (make_scenario_A, make_scenario_B, make_scenario_C,
                       make_scenario_D, make_scenario_E, EGO_LANE, _in_lane)
from planners import DecoupledBaseline, SingleStage, SingleStageHAE

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

DT_EXEC = 0.2


def forward_gap(scn, ego_s, l_ego, t):
    g = np.inf
    for ob in scn.obstacles:
        s_o, l_o, _ = ob.state(t)
        if _in_lane(l_o, l_ego) and s_o >= ego_s:
            g = min(g, s_o - ego_s)
    return g


def episode_success(scn, collided, deadlock, avg_speed):
    """Scenario success (A/D: no collision, no deadlock, mean speed above the
    scenario's min_avg_speed; C: no collision and moving; else no collision).
    Shared by rollout and the bicycle replay (two copies before 2026-11-26)."""
    if scn.name.startswith(("A", "D")):
        return ((not collided) and (not deadlock)
                and (avg_speed > getattr(scn, "min_avg_speed", 3.0)))
    if scn.name.startswith("C"):
        return (not collided) and (avg_speed > 1.0)
    return not collided


def _nanmedian(values):
    finite = [v for v in values if np.isfinite(v)]
    return float(np.median(finite)) if finite else float("nan")


def executed_peak_jerk(a0, accel, at_rest_reset, dt):
    """Peak |da/dt| of the executed acceleration (starting from the entry a0). The
    step in which the vehicle comes to rest is excluded: the brake laws end a stop
    inside a step with a = 0 at standstill (the invariant checker exempts the same
    step), which is not a commanded jerk."""
    a = np.r_[float(a0), np.asarray(accel, float)]
    if len(a) < 2:
        return 0.0
    jerk = np.abs(np.diff(a)) / dt
    jerk[np.asarray(at_rest_reset, bool)] = 0.0
    return float(jerk.max())


def rollout(planner, scn):
    """One closed-loop episode. Returns metrics dict."""
    m = planner.m
    if hasattr(planner, "reset"):          # per-episode planner state (async HAE)
        planner.reset()
    planner.stagnation = 0
    planner.last_s = None
    if hasattr(planner, "l1_active"):
        planner.l1_active = False
    if hasattr(planner, "aeb_latched"):
        planner.aeb_latched = False
    X_lon = np.array([scn.ego_s, scn.ego_v, 0.0])
    X_lat = np.array([EGO_LANE, 0.0, 0.0])
    n_steps = int(scn.sim_T / DT_EXEC)

    lon_hist, lat_hist, v_hist, a_hist, alat_hist = [], [], [], [], []
    latencies = []
    collided = False
    min_gap = np.inf
    stopped_time = 0.0
    deadlock = False
    escaped_any = False
    max_escape_level = 0
    escape_levels_used = set()
    aeb_any = False
    # comfort metrics on the EXECUTED acceleration (user's choice 2026-11-27, full
    # code review finding 3). Before, the recorded acceleration was rate-limited
    # to J_ACT = 8, so the reported peak jerk could never exceed 8 and the ISO
    # input was a lagged signal the vehicle never had.
    a0 = float(X_lon[2])
    at_rest_reset = []   # step ends at rest after a stop inside it (a reset to 0 there)

    t = 0.0
    for step in range(n_steps):
        X_lon_prev = X_lon.copy()
        X_lat_prev = X_lat.copy()
        t_prev = t
        scn.__dict__.pop("_state_cache", None)      # within-cycle memo only (scenarios.ob_state)
        lon_traj, lat_traj, info = planner.plan(scn, X_lon, X_lat, t)
        latencies.append(info["latency_ms"])
        escaped_any |= info.get("escaped", False)
        max_escape_level = max(max_escape_level, info.get("escape_level", 0))
        if info.get("escape_level", 0) > 0:
            escape_levels_used.add(info["escape_level"])
        aeb_any |= info.get("aeb", False)

        if lon_traj is None:
            # no plan -> hold last control (the no-HAE failure mode)
            X_lon, X_lat = hold_acceleration(X_lon, X_lat, DT_EXEC)
        else:
            X_lon = lon_traj[0].copy()
            X_lat = lat_traj[0].copy()

        t += DT_EXEC
        # Continuous collision approximation over the executed interval. Cubic
        # Hermite interpolation uses endpoint position and velocity, avoiding the
        # endpoint-only tunneling error of the earlier implementation.
        for tau, s_exec, l_exec in executed_samples(X_lon_prev, X_lat_prev, X_lon, X_lat, DT_EXEC,
                               no_plan=lon_traj is None):
            for ob in scn.obstacles:
                s_o, l_o, _ = ob.state(t_prev + tau)
                if getattr(ob, 'all_lanes', False):
                    l_o = l_exec
                if _in_lane(l_o, l_exec) and s_o >= s_exec:
                    min_gap = min(min_gap, s_o - s_exec)
                if collision(s_exec, l_exec, s_o, l_o):
                    collided = True

        # deadlock: stopped while the road ahead is actually clear
        if X_lon[1] < 0.5 and forward_gap(scn, X_lon[0], X_lat[0], t) > 8.0:
            stopped_time += DT_EXEC
            if stopped_time >= 1.0:
                deadlock = True
        else:
            stopped_time = 0.0

        a_rec = float(X_lon[2])
        at_rest_reset.append(X_lon_prev[1] > 0. and X_lon[1] == 0. and a_rec == 0.)
        lon_hist.append(X_lon[0]); v_hist.append(X_lon[1]); a_hist.append(a_rec)
        lat_hist.append(X_lat[0]); alat_hist.append(X_lat[2])

    v_hist = np.array(v_hist); a_hist = np.array(a_hist); alat_hist = np.array(alat_hist)
    avg_speed = float(np.mean(v_hist))

    success = episode_success(scn, collided, deadlock, avg_speed)

    return dict(
        success=success, collided=collided, deadlock=deadlock,
        latencies=latencies, avg_speed=avg_speed,
        max_jerk=executed_peak_jerk(a0, a_hist, at_rest_reset, DT_EXEC),
        iso_lon=iso2631_weighted_rms(a_hist, DT_EXEC),
        iso_lat=iso2631_weighted_rms(alat_hist, DT_EXEC),
        escaped=escaped_any, escape_level=max_escape_level,
        escape_levels_used=sorted(escape_levels_used), aeb=aeb_any,
        min_gap=float(min_gap),
        s_hist=np.array(lon_hist), v_hist=v_hist, a_hist=a_hist,
        l_hist=np.array(lat_hist),
    )


def aggregate(planner_cls, scn_factory, n_mc=60, noise=0.20, seed0=0):
    model = TripleIntegrator(N=40, dt=0.2)
    # No warm-up on a throw-away instance (it compiled nothing the per-episode
    # planners use); instead each episode's first cycle, which pays the
    # per-instance compile / setup, is left out of the latency statistics (full
    # code review 2026-11-27, findings 1 / 17).

    succ = 0
    all_lat, jerks, iso_l, iso_t = [], [], [], []
    n_escape = n_aeb = 0
    level_counts = np.zeros(5, dtype=int)
    for i in range(n_mc):
        rng = np.random.default_rng(seed0 + i)
        scn = scn_factory(rng=rng, noise=noise)
        # fresh planner state per episode
        planner = planner_cls(model)
        r = rollout(planner, scn)
        succ += int(r["success"])
        lat = list(r["latencies"])
        all_lat.extend(lat[1:] or lat)              # first cycle: per-instance setup
        jerks.append(r["max_jerk"]); iso_l.append(r["iso_lon"]); iso_t.append(r["iso_lat"])
        n_escape += int(r["escaped"]); n_aeb += int(r["aeb"])
        for level in r["escape_levels_used"]:
            level_counts[level] += 1

    all_lat = np.array(all_lat)
    return dict(
        success_rate=100.0 * succ / n_mc,
        p50=float(np.percentile(all_lat, 50)),
        p99=float(np.percentile(all_lat, 99)),
        max_jerk=float(np.median(jerks)),
        # an episode too short for the ISO filter reports nan; it must not turn the
        # whole cell into nan (np.median before 2026-11-26)
        iso_lon=_nanmedian(iso_l),
        iso_lat=_nanmedian(iso_t),
        escape_rate=100.0 * n_escape / n_mc,
        aeb_rate=100.0 * n_aeb / n_mc,
        level_rates={f"L{i}": 100.0 * level_counts[i] / n_mc for i in range(1, 5)},
    )


PLANNERS = [DecoupledBaseline, SingleStage, SingleStageHAE]
SHORT = ["Decoupled\n(DP+PJ)", "Single-stage\n(no HAE)", "Proposed\n(SS+HAE)"]


def run_table(n_mc=60):
    rows = {}
    for scn_factory, sname in [(make_scenario_A, "A: Parallel Blocking Trap"),
                               (make_scenario_B, "B: Moderate Cut-In"),
                               (make_scenario_C, "C: Stale-Intent Stagnation"),
                               (make_scenario_D, "D: Topology Reconstruction"),
                               (make_scenario_E, "E: Minimum-Risk Stop")]:
        rows[sname] = {}
        for cls in PLANNERS:
            t0 = time.time()
            res = aggregate(cls, scn_factory, n_mc=n_mc)
            res["wall"] = time.time() - t0
            rows[sname][cls.name] = res
            print(f"[{sname}] {cls.name:48s} "
                  f"succ={res['success_rate']:5.1f}%  "
                  f"p50={res['p50']:5.2f}ms p99={res['p99']:6.2f}ms  "
                  f"jerk={res['max_jerk']:4.2f}  ({res['wall']:.1f}s)")
    return rows


def write_markdown(rows, path):
    lines = ["# Benchmark results (auto-generated by benchmark.py)\n"]
    for sname, per in rows.items():
        lines.append(f"\n## Scenario {sname}\n")
        lines.append("| Metric | Decoupled (DP+PJ) | Single-stage (no HAE) | Proposed (SS+HAE) |")
        lines.append("|---|---|---|---|")
        names = [c.name for c in PLANNERS]
        def row(label, key, fmt):
            vals = " | ".join(fmt(per[n][key]) for n in names)
            lines.append(f"| {label} | {vals} |")
        row("Success rate", "success_rate", lambda x: f"{x:.1f}%")
        row("Latency p50 (ms)", "p50", lambda x: f"{x:.2f}")
        row("Latency p99 (ms)", "p99", lambda x: f"{x:.2f}")
        row("Median peak jerk (m/s^3)", "max_jerk", lambda x: f"{x:.2f}")
        row("ISO-2631 wRMS lon (m/s^2)", "iso_lon", lambda x: f"{x:.3f}")
        row("HAE escape rate", "escape_rate", lambda x: f"{x:.0f}%")
        row("AEB fallback rate", "aeb_rate", lambda x: f"{x:.0f}%")
        for level in ("L1", "L2", "L3", "L4"):
            vals = " | ".join(
                f"{per[n]['level_rates'][level]:.0f}%" for n in names)
            lines.append(f"| {level} activation rate | {vals} |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {path}")


def plot_representative():
    """One deterministic episode per scenario: ST diagram + speed profile."""
    model = TripleIntegrator(N=40, dt=0.2)
    for scn_factory, tag, title in [
            (make_scenario_A, "A", "Scenario A: Parallel Blocking Trap"),
            (make_scenario_B, "B", "Scenario B: Moderate Cut-In"),
            (make_scenario_C, "C", "Scenario C: Stale-Intent Stagnation"),
            (make_scenario_D, "D", "Scenario D: Topology Reconstruction"),
            (make_scenario_E, "E", "Scenario E: Minimum-Risk Stop")]:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.2))
        colors = {"Decoupled (DP + PJ-Path + PJ-Speed)": "tab:red",
                  "Single-stage spatiotemporal QP (no HAE)": "tab:orange",
                  "Proposed: Single-stage QP + HAE": "tab:green"}
        display = {"Decoupled (DP + PJ-Path + PJ-Speed)": "Decoupled (DP+PJ)",
                   "Single-stage spatiotemporal QP (no HAE)": "Spatiotemporal QP (no HAE)",
                   "Proposed: Single-stage QP + HAE": "Proposed (+HAE)"}
        for cls in PLANNERS:
            planner = cls(model)
            r = rollout(planner, scn_factory())
            ts = (np.arange(len(r["s_hist"])) + 1) * DT_EXEC
            ax1.plot(ts, r["s_hist"], color=colors[cls.name], lw=2, label=display[cls.name])
            ax2.plot(ts, r["v_hist"], color=colors[cls.name], lw=2)
            ax3.plot(ts, r["l_hist"], color=colors[cls.name], lw=2)
        # obstacle station traces
        scn = scn_factory()
        ts = (np.arange(int(scn.sim_T / DT_EXEC)) + 1) * DT_EXEC
        for ob in scn.obstacles:
            so = [ob.state(t)[0] for t in ts]
            ax1.plot(ts, so, "k--", lw=1, alpha=0.6)
        ax1.set_xlabel("t (s)"); ax1.set_ylabel("station s (m)"); ax1.set_title(f"{title}: S-T")
        ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
        ax2.set_xlabel("t (s)"); ax2.set_ylabel("speed (m/s)"); ax2.set_title("Ego speed")
        ax2.grid(alpha=0.3)
        ax3.set_xlabel("t (s)"); ax3.set_ylabel("lateral offset (m)")
        ax3.set_title("Ego lateral position")
        ax3.axhline(EGO_LANE, color="0.6", ls=":", lw=1)
        ax3.axhline(-3.5, color="0.6", ls=":", lw=1)
        ax3.grid(alpha=0.3)
        fig.tight_layout()
        out = os.path.join(FIG, f"legacy_scenario_{tag}.png")
        fig.savefig(out, dpi=130); plt.close(fig)
        print(f"wrote {out}")


def plot_summary(rows):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    scn_names = list(rows.keys())
    names = [c.name for c in PLANNERS]
    x = np.arange(len(scn_names)); w = 0.25
    cols = ["tab:red", "tab:orange", "tab:green"]
    # success
    for i, n in enumerate(names):
        axes[0].bar(x + (i - 1) * w, [rows[s][n]["success_rate"] for s in scn_names],
                    w, color=cols[i], label=SHORT[i].replace("\n", " "))
    labels = [s.split(":")[0] for s in scn_names]
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels); axes[0].set_ylabel("%")
    axes[0].set_title("Scenario success rate"); axes[0].legend(fontsize=8); axes[0].set_ylim(0, 105)
    # p99 latency
    for i, n in enumerate(names):
        axes[1].bar(x + (i - 1) * w, [rows[s][n]["p99"] for s in scn_names],
                    w, color=cols[i])
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels); axes[1].set_ylabel("ms")
    axes[1].set_title("Solver latency p99")
    # jerk
    for i, n in enumerate(names):
        axes[2].bar(x + (i - 1) * w, [rows[s][n]["max_jerk"] for s in scn_names],
                    w, color=cols[i])
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels); axes[2].set_ylabel("m/s^3")
    axes[2].set_title("Median peak longitudinal jerk")
    fig.tight_layout()
    out = os.path.join(FIG, "summary.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    print("====== Spatiotemporal planner benchmark ======\n")
    rows = run_table(n_mc=60)
    write_markdown(rows, os.path.join(HERE, "results.md"))
    plot_representative()
    plot_summary(rows)
    print("\n====== done ======")
