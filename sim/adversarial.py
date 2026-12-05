"""Adversarial closed-loop stress of HAE-Async by default (SSC may be supplied separately).
Measure recovery, modeled hold duration and primary-loop time; the single-process
experiment does not establish a real-time deadline.

Two deliberately hostile, non-deterministic events (existing point-mass closed
loop, single-process emulation -- not CARLA):
  F  sudden corridor collapse : a normally-moving lead slams to a stop mid-episode
                                (dropped-cargo / hard-stop) -> forces L2/L4.
  G  blind-spot ghost obstacle: a stationary blocker is revealed at close range
                                with the adjacent lane unavailable -> forces L4.

For each event we measure, from the real run:
  * t_esc            escape (off-loop) solve wall-clock              [ms]
  * hold window      primary cycles spent on safe hold, from the planner's escape-
                     delay model (ceil(ESCAPE_MS/dt)); t_esc is the measured time
  * primary latency  max main-loop solve time during the hold       [ms]   (<= bound?)
  * Gamma            is the trigger state inside the control-invariant safe set
                     of Theorem 1 (gap >= g*(v,a))?  -> safe stop guaranteed or min-risk
  * outcome          collision? recovered level, min gap.
"""
from __future__ import annotations
import numpy as np
np.seterr(all="ignore")

from common import TripleIntegrator, collision, executed_samples, hold_acceleration
from scenarios import Scenario, Obstacle, EGO_LANE, _in_lane
from async_coupled_planner import CoupledAsyncHAE
from reachability import certified_stop, g_star
from benchmark import forward_gap

DT = 0.2


def make_F():
    """Sudden corridor collapse: a matched-speed lead (stable following) slams to
    a stop at t=1.0 s (dropped cargo / emergency stop), collapsing the corridor."""
    return Scenario(
        name="F_sudden_corridor_collapse", ego_s=0.0, ego_v=16.7,
        obstacles=[Obstacle(s0=32.0, v=16.7, lane0=EGO_LANE,
                            t_cut=1.0, lane1=EGO_LANE, a_after=-9.0)],
        allow_lane_change=True, sim_T=6.0, desired_speed=16.7, min_avg_speed=5.0)


def make_G(s0=32.0):
    """Blind-spot ghost: a stationary blocker revealed at close range, no lane
    change. s0 sets whether the reveal lands inside or outside the safe set."""
    return Scenario(
        name=f"G_blindspot_ghost_{int(s0)}m", ego_s=0.0, ego_v=12.0,
        obstacles=[Obstacle(s0=s0, v=0.0, lane0=EGO_LANE)],
        allow_lane_change=False, sim_T=6.0, desired_speed=12.0)


def observed_scn(scn, t, reveal):
    """Myopic, honest prediction: the planner sees each visible obstacle's CURRENT
    state extrapolated at CONSTANT velocity (no foreknowledge of the slam), and a
    ghost only after its reveal time. The slam/ghost is therefore a genuine
    surprise the planner must react to, not something it foresaw."""
    obs = []
    for i, ob in enumerate(scn.obstacles):
        if t < reveal.get(i, 0.0):
            continue                                  # not yet revealed (ghost)
        s_o, l_o, v_o = ob.state(t)
        # back-project s0 so a constant-v model passes through the current state
        obs.append(Obstacle(s0=s_o - v_o * t, v=v_o, lane0=l_o))
    return Scenario(name=scn.name, ego_s=0.0, ego_v=scn.ego_v, obstacles=obs,
                    allow_lane_change=scn.allow_lane_change, sim_T=scn.sim_T,
                    desired_speed=scn.desired_speed, min_avg_speed=scn.min_avg_speed)


lead_gap = forward_gap               # in-lane gap ahead, the synthetic harness's (benchmark.forward_gap)


def run(scn, reveal=None, event_t=0.0, *, planner_cls=None):
    reveal = reveal or {}
    m = TripleIntegrator(N=40, dt=0.2)
    pl = (CoupledAsyncHAE if planner_cls is None else planner_cls)(m)
    X_lon = np.array([scn.ego_s, scn.ego_v, 0.0])
    X_lat = np.array([EGO_LANE, 0.0, 0.0])
    n = int(scn.sim_T / DT)
    event = None                       # (gap, v, a) when the threat first appears
    collided = False
    min_gap = np.inf
    trig = None                       # (step, t_esc_ms, gap, v) at escape launch
    launch_action = None
    hold_cycles = 0
    hold_lat = []
    adopt_step = None
    adopt_level = 0
    max_lat = 0.0
    t = 0.0
    for step in range(n):
        Xp, Lp, tp = X_lon.copy(), X_lat.copy(), t
        if event is None and t >= event_t:     # state when the threat appears
            event = (lead_gap(scn, X_lon[0], X_lat[0], t), X_lon[1], X_lon[2])
        lon, lat, info = pl.plan(observed_scn(scn, t, reveal), X_lon, X_lat, t)
        max_lat = max(max_lat, info["latency_ms"])
        # escape launch cycle: report the MEASURED off-loop solve time (oracle_ms);
        # escape_ms is the delay model that sets the hold (fixed 100 ms by default),
        # so reporting it made the t_esc column a constant
        if info.get("escape_ms", 0.0) > 0.0 and trig is None:
            gap = lead_gap(scn, X_lon[0], X_lat[0], t)
            # (step, measured t_esc, gap, v, hold window the planner applies: the
            # escape-delay model, ceil(escape_ms / dt) cycles, >= 1)
            hold = int(info["hold_cycles"])        # the hold the planner applied (launch cycle)
            trig = (step, info.get("oracle_ms", info["escape_ms"]), gap, X_lon[1], hold)
            launch_action = info.get("status")
        st = info.get("status", "")
        if st.startswith("hold"):
            hold_cycles += 1
            hold_lat.append(info["latency_ms"])
        if st in ("escape_applied", "escape_brake") and adopt_step is None:
            adopt_step = step
            adopt_level = info.get("escape_level", 0)
        if lon is None:
            X_lon, X_lat = hold_acceleration(X_lon, X_lat, DT)
        else:
            X_lon = lon[0].copy(); X_lat = lat[0].copy()
        t += DT
        for tau, s_ex, l_ex in executed_samples(Xp, Lp, X_lon, X_lat, DT, no_plan=lon is None):
            for ob in scn.obstacles:
                s_o, l_o, _ = ob.state(tp + tau)
                if _in_lane(l_o, l_ex) and s_o >= s_ex:
                    min_gap = min(min_gap, s_o - s_ex)
                if collision(s_ex, l_ex, s_o, l_o):
                    collided = True
    return dict(collided=collided, min_gap=float(min_gap), trig=trig, event=event, launch_action=launch_action,
                hold_cycles=hold_cycles, hold_lat=hold_lat, max_lat=max_lat,
                adopt_step=adopt_step, adopt_level=adopt_level,
                final_v=float(X_lon[1]))


LVL = {0: "nominal", 1: "L1", 2: "L2", 3: "L3", 4: "L4"}


def report(tag, scn, r):
    print(f"\n=== {tag}: {scn.name} ===")
    if r["event"] is not None:
        eg, ev, accel = r["event"]; gs = g_star(ev, accel)
        print(f"  threat appears: gap={eg:.1f} m  v={ev:.1f} m/s  a={accel:.1f} m/s^2   "
              f"Theorem 1: g*(v,a)={gs:.1f} m -> "
              f"{'INSIDE Gamma (safe stop certified)' if certified_stop(eg, ev, accel) else 'OUTSIDE Gamma (min-risk; stop may be unavoidable)'}")
    if r["trig"] is None:
        print("  (handled on the primary loop; no off-loop escape needed)")
    else:
        step, tesc, gap, v, win = r["trig"]          # win: the hold the planner applied
        if r["adopt_step"] is None:     # primary became feasible again during the hold
            rec = "primary recovered during the hold (escape result not adopted)"
        else:
            rec = (f"recovered {LVL.get(r['adopt_level'],'-')}"
                   f" at t={r['adopt_step']*DT:.1f}s")
        print(f"  off-loop solve t_esc = {tesc:6.1f} ms  ->  safe-hold window = "
              f"{win} cycle(s) ({win*DT*1e3:.0f} ms); launch action: {r['launch_action']};  {rec}")
        print(f"  primary-loop latency during hold: max = "
              f"{max(r['hold_lat']) if r['hold_lat'] else r['max_lat']:5.2f} ms  "
              f"(episode max {r['max_lat']:.2f} ms; measured, not a deadline)")
    print(f"  outcome: {'COLLISION' if r['collided'] else 'no collision'}  "
          f"min gap={r['min_gap']:.2f} m  final v={r['final_v']:.1f} m/s")


def monte_carlo(n=24, seed=7):
    """Randomized ghost reveals: sample the blocker range and reveal time, classify
    each episode by Gamma membership at the moment the threat appears, and report
    the collision rate inside vs outside Gamma plus the async timing envelope."""
    rng = np.random.default_rng(seed)
    rows = {True: [], False: []}        # inside / outside Gamma
    tescs, holds, plats = [], [], []
    # two intended bands (inside / outside Gamma); classified by the actual
    # event-time membership so the report is by Theorem 1, not by intent.
    draws = ([("in", rng.uniform(28.0, 36.0)) for _ in range(n // 2)] +
             [("out", rng.uniform(19.0, 26.0)) for _ in range(n - n // 2)])
    for _, s0 in draws:
        rev = rng.uniform(0.30, 0.50)
        r = run(make_G(s0), reveal={0: rev}, event_t=rev)
        eg, ev, accel = r["event"]
        inside = certified_stop(eg, ev, accel)
        rows[inside].append(r["collided"])
        if r["trig"] is not None:
            tescs.append(r["trig"][1]); holds.append(r["trig"][4])     # applied hold, not ceil(measured)
            plats.append(max(r["hold_lat"]) if r["hold_lat"] else r["max_lat"])
    print("\n=== Monte-Carlo ghost reveals (n=%d), classified by Theorem 1 ===" % n)
    for inside, label in ((True, "inside  Gamma"), (False, "outside Gamma")):
        outcomes = rows[inside]
        ncol = sum(outcomes)
        rate = f'{100*ncol/len(outcomes):.0f}%' if outcomes else 'not observed'
        print(f"  {label}: {len(outcomes):2d} episodes, collisions = {ncol:2d}  ({rate})")
    if tescs:
        print(f"  HAE-Async (escapes): t_esc {min(tescs):.0f}-{max(tescs):.0f} ms, "
              f"hold {min(holds)}-{max(holds)} cyc, primary max {max(plats):.2f} ms")


if __name__ == "__main__":
    # F : lead always visible but slam is a surprise (constant-v prediction).
    # G1: ghost revealed at t=0.4 s with enough room -> inside Gamma (safe stop).
    # G2: same ghost revealed too close -> outside Gamma. Gamma uses the PLANNING
    # margin L = 6.5 (2 m bumper gap); contact needs gap < D_wc + LON_HALF (4.5),
    # so "outside Gamma" is not "collision unavoidable" for gaps in
    # [D_wc + 4.5, D_wc + 6.5) (reachability.contact_unavoidable; review 2026-11-27).
    cases = [("F",  make_F(),     {},       1.0),   # slam event at t_cut=1.0 s
             ("G1", make_G(29.0), {0: 0.4}, 0.4),   # ghost revealed at 0.4 s, inside Gamma
             ("G2", make_G(25.0), {0: 0.4}, 0.4)]   # ghost revealed at 0.4 s, outside Gamma
    for tag, scn, rev, ev in cases:
        report(tag, scn, run(scn, reveal=rev, event_t=ev))
    monte_carlo()
