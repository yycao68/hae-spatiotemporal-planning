"""Closed-loop nonlinear bicycle replay of the coupled HAE planner.

The main benchmark uses the point-mass Frenet execution model.  This script
replays the same planner against a rear-axle kinematic bicycle plant with
steering-angle, steering-rate, and friction-circle limits active in the plant.
It is a validation layer, not a replacement for the QP model.

Run:
    python3 bicycle_closed_loop.py --n-mc 20

Writes:
    bicycle_closed_loop.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os

import numpy as np

from bicycle import BicyclePlant, LateralTracker, DELTA_MAX, A_FRICTION
from benchmark import episode_success, forward_gap
from common import TripleIntegrator, collision, peak_jerk, stopping_ramp
from coupled_planner import CoupledSingleStageHAE
from scenarios import (EGO_LANE, _in_lane, make_scenario_A, make_scenario_B,
                       make_scenario_C, make_scenario_D, make_scenario_E)

HERE = os.path.dirname(os.path.abspath(__file__))
DT_EXEC = 0.2


SCENARIOS = [
    ("A: parallel blocking", make_scenario_A),
    ("B: moderate cut-in", make_scenario_B),
    ("C: stale intent", make_scenario_C),
    ("D: topology trap", make_scenario_D),
    ("E: minimum-risk stop", make_scenario_E),
]


def _road_velocity(plant: BicyclePlant):
    return plant.v * np.array([np.cos(plant.theta), np.sin(plant.theta)])


def _road_acceleration(plant: BicyclePlant, a_lon: float):
    """Rotate the endpoint tangential and realized tire accelerations into the road frame."""
    c, s = np.cos(plant.theta), np.sin(plant.theta)
    remaining = np.sqrt(max(0., A_FRICTION ** 2 - a_lon ** 2))
    lateral = np.clip(plant.lateral_acceleration, -remaining, remaining)
    return a_lon * np.array([c, s]) + lateral * np.array([-s, c])


_success = episode_success          # the synthetic harness's rule (benchmark.episode_success)


def rollout_bicycle(planner, scn, dt=DT_EXEC):
    """Execute one scenario on the nonlinear bicycle plant."""
    plant = BicyclePlant(x=scn.ego_s, y=EGO_LANE, theta=0.0, v=scn.ego_v)
    # Low-gain tracking avoids turning the validation controller itself into the
    # limiting factor. The planned lateral acceleration is already constrained;
    # the tracker should follow it without injecting aggressive corrective steer.
    tracker = LateralTracker(kp=0.2, kd=0.8, v_min=5.0)
    n_steps = int(scn.sim_T / dt)

    t = 0.0
    velocity = _road_velocity(plant)
    acceleration = np.zeros(2)
    collided = False
    deadlock = False
    stopped_time = 0.0
    min_gap = np.inf
    escape_level = 0

    s_hist, l_hist, v_hist, a_hist = [], [], [], []
    util_hist, steer_hist, lat_err_hist = [], [], []

    for _ in range(n_steps):
        X_lon = np.array([plant.x, velocity[0], acceleration[0]])
        X_lat = np.array([plant.y, velocity[1], acceleration[1]])
        scn.__dict__.pop("_state_cache", None)      # within-cycle memo only (scenarios.ob_state)
        lon_traj, lat_traj, info = planner.plan(scn, X_lon, X_lat, t)
        escape_level = max(escape_level, info.get("escape_level", 0))

        l_ref, ld_ref, ldd_ref = map(float, lat_traj[0])
        delta_cmd = tracker.steer(plant, l_ref, ld_ref, ldd_ref)

        # The plan's accelerations ramp linearly over the step (constant jerk)
        # from the current values to lon_traj[0, 2] / lat_traj[0, 2] at t + dt;
        # the command follows that ramp at the substep midpoints. Before
        # 2026-11-26 the end-of-step value was held for the whole step, so the
        # plant braked / accelerated about half a step ahead of the plan.
        # Contacts are checked on fine substeps of the nonlinear plant.
        substeps = 20
        h = dt / substeps
        stop = stopping_ramp(X_lon, lon_traj[0], dt)
        for j in range(substeps):
            frac = (j + 0.5) / substeps
            a_s = X_lon[2] + frac * (lon_traj[0, 2] - X_lon[2])
            a_l = X_lat[2] + frac * (ldd_ref - X_lat[2])
            moving = h
            if stop is not None:
                duration, jerk = stop
                moving = float(np.clip(duration - j * h, 0., h))
                a_s = X_lon[2] + jerk * (j * h + moving / 2)
            a_cmd = a_s * np.cos(plant.theta) + a_l * np.sin(plant.theta)
            util = 0.
            if moving > 0.:
                _, _, util = plant.step(a_cmd, delta_cmd, moving, substeps=1)
            if moving < h:
                # after the planned stop: the brake is held (the plant does not
                # reverse), so a residual speed -- the plant tracks the road-frame
                # speed through cos(theta) -- is stopped instead of rolling on at
                # a = 0 (before 2026-11-26)
                _, _, hold_util = plant.step(-A_FRICTION, delta_cmd, h - moving, substeps=1)
                util = max(util, hold_util)
            tj = t + (j + 1) * h
            for ob in scn.obstacles:
                s_o, l_o, _ = ob.state(tj)
                if _in_lane(l_o, plant.y) and s_o >= plant.x:
                    min_gap = min(min_gap, s_o - plant.x)
                if collision(plant.x, plant.y, s_o, l_o):
                    collided = True
            util_hist.append(float(util))
            steer_hist.append(float(abs(plant.delta)))

        t += dt
        next_velocity = _road_velocity(plant)
        # end-of-step acceleration (the planner's next initial state and the
        # recorded comfort signal); the step mean dv/dt lags the ramp by half a
        # step (2026-11-26, with the ramped command)
        a_end = (lon_traj[0, 2] * np.cos(plant.theta) + ldd_ref * np.sin(plant.theta))
        a_end = float(np.clip(a_end, -A_FRICTION, A_FRICTION))       # as BicyclePlant.step
        acceleration = _road_acceleration(plant, a_end if plant.v > 0. else 0.)
        velocity = next_velocity

        s_hist.append(float(plant.x))
        l_hist.append(float(plant.y))
        v_hist.append(float(velocity[0]))
        a_hist.append(float(acceleration[0]))
        lat_err_hist.append(float(plant.y - l_ref))

        if velocity[0] < 0.5 and forward_gap(scn, plant.x, plant.y, t) > 8.0:
            stopped_time += dt
            if stopped_time >= 1.0:
                deadlock = True
        else:
            stopped_time = 0.0

    v_hist = np.asarray(v_hist)
    a_hist = np.asarray(a_hist)
    lat_err_hist = np.asarray(lat_err_hist)
    success = _success(scn, collided, deadlock, float(np.mean(v_hist)))
    return {
        "success": bool(success),
        "collided": bool(collided),
        "deadlock": bool(deadlock),
        "avg_speed": float(np.mean(v_hist)),
        "escape_level": int(escape_level),
        "max_jerk": float(peak_jerk(np.r_[0.0, a_hist], dt, speed=np.r_[scn.ego_v, v_hist])),
        "max_abs_lat_err": float(np.max(np.abs(lat_err_hist))) if len(lat_err_hist) else 0.0,
        "rms_lat_err": float(np.sqrt(np.mean(lat_err_hist ** 2))) if len(lat_err_hist) else 0.0,
        "peak_friction": float(np.max(util_hist)) if util_hist else 0.0,
        "peak_steer_deg": float(np.degrees(np.max(steer_hist))) if steer_hist else 0.0,
        "steer_saturated": bool(np.max(steer_hist) >= DELTA_MAX - 1e-6) if steer_hist else False,
        "friction_saturated": bool(np.max(util_hist) >= 1.0 - 1e-6) if util_hist else False,
        "min_gap": float(min_gap),
    }


def aggregate(sf, n_mc, noise=0.20, seed0=7300):
    model = TripleIntegrator(N=40, dt=DT_EXEC)
    out = []
    for i in range(n_mc):
        rng = np.random.default_rng(seed0 + i)
        scn = sf(rng=rng, noise=noise)
        planner = CoupledSingleStageHAE(model)
        out.append(rollout_bicycle(planner, copy.deepcopy(scn)))
    succ = sum(r["success"] for r in out)
    return {
        "success_rate": 100.0 * succ / n_mc,
        "success_count": int(succ),
        "n": int(n_mc),
        "collisions": int(sum(r["collided"] for r in out)),
        "deadlocks": int(sum(r["deadlock"] for r in out)),
        "median_peak_jerk": float(np.median([r["max_jerk"] for r in out])),
        "max_peak_friction": float(np.max([r["peak_friction"] for r in out])),
        "median_peak_friction": float(np.median([r["peak_friction"] for r in out])),
        "max_steer_deg": float(np.max([r["peak_steer_deg"] for r in out])),
        "max_abs_lat_err": float(np.max([r["max_abs_lat_err"] for r in out])),
        "median_rms_lat_err": float(np.median([r["rms_lat_err"] for r in out])),
        "steer_saturation_episodes": int(sum(r["steer_saturated"] for r in out)),
        "friction_saturation_episodes": int(sum(r["friction_saturated"] for r in out)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--only", nargs="+", choices=[label[0] for label, _ in SCENARIOS],
                    help="optional scenario letters to run, e.g. --only A D")
    args = ap.parse_args()

    report = {"n_mc": args.n_mc, "noise": args.noise, "scenarios": {}}
    for label, sf in SCENARIOS:
        if args.only and label[0] not in set(args.only):
            continue
        r = aggregate(sf, args.n_mc, noise=args.noise)
        report["scenarios"][label] = r
        print(f"{label:24s} success={r['success_rate']:5.1f}% "
              f"coll={r['collisions']:2d} util_max={r['max_peak_friction']:.2f} "
              f"steer_max={r['max_steer_deg']:.1f}deg "
              f"lat_err_max={r['max_abs_lat_err']:.2f}m")

    suffix = "_" + "".join(sorted(set(args.only))) if args.only else ""
    out = os.path.join(HERE, f"bicycle_closed_loop{suffix}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
