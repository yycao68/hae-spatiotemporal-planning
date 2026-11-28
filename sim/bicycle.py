"""
Kinematic bicycle plant + curvature tracker.

The planners in this study plan in the point-mass Frenet frame (independent
longitudinal / lateral integrators).  To check that the planned *lateral* motion
is physically realizable, we execute it on a true kinematic bicycle whose
controls are acceleration and steering, subject to:

  * steering-angle limit            |delta|     <= delta_max
  * steering-rate limit             |d delta/dt| <= delta_rate_max
  * friction circle                 sqrt(a_lon^2 + a_lat^2) <= mu g

The bicycle couples speed and steering through  a_lat = v^2 tan(delta) / L , so a
lane change that is trivial at 5 m/s can saturate the tyres at 25 m/s.  This is
precisely the coupling the point-mass model omits, and the plant exposes it.
"""

from __future__ import annotations

import numpy as np

# vehicle / tyre parameters
L_WB = 2.8                 # wheelbase (m)
DELTA_MAX = 0.52           # ~30 deg
DELTA_RATE_MAX = 0.6       # rad/s
MU = 0.85
G = 9.81
A_FRICTION = MU * G        # ~8.34 m/s^2 total acceleration budget


class BicyclePlant:
    """Rear-axle kinematic bicycle integrated with RK4 sub-steps."""

    def __init__(self, x=0.0, y=0.0, theta=0.0, v=0.0, L=L_WB):
        self.x, self.y, self.theta, self.v = x, y, theta, v
        self.L = L
        self.lateral_acceleration = 0.0
        self.delta = 0.0       # current steering angle (rate-limited state)

    def _deriv(self, s, a, delta):
        x, y, theta, v = s
        return np.array([v * np.cos(theta),
                         v * np.sin(theta),
                         v * np.tan(delta) / self.L,
                         a])

    def step(self, a_cmd, delta_cmd, dt, substeps=10):
        """Advance dt with rate-limited steering, friction-clamped accel.

        Returns realized (a_lon, a_lat, friction_util)."""
        # Steering follows a rate-limited ramp over the step, rather than jumping
        # to its endpoint before the vehicle motion is integrated.
        delta_start = self.delta
        ddelta = np.clip(delta_cmd - delta_start, -DELTA_RATE_MAX * dt, DELTA_RATE_MAX * dt)
        self.delta = float(np.clip(delta_start + ddelta, -DELTA_MAX, DELTA_MAX))
        delta_rate = (self.delta - delta_start) / dt if dt > 0.0 else 0.0

        # Friction circle: longitudinal and lateral tire forces share one budget.
        # If steering asks for more lateral force than the tire can provide, use
        # an effective slip-limited steering angle for the motion. The steering
        # state itself remains rate/angle limited above; saturation appears as
        # tracking error rather than impossible lateral acceleration.
        a_lon = float(np.clip(a_cmd, -A_FRICTION, A_FRICTION))
        if self.v <= 0.0:
            a_lon = max(a_lon, 0.0)          # a held brake at rest applies no deceleration
        peak_speed = self.v + max(0.0, a_lon) * dt
        a_lat_allow = np.sqrt(max(0.0, A_FRICTION ** 2 - a_lon ** 2))
        if peak_speed > 0.0:
            delta_cap = float(np.arctan(a_lat_allow * self.L / peak_speed ** 2))
        else:
            delta_cap = DELTA_MAX

        def steering_at(time):
            requested = delta_start + delta_rate * time
            return float(np.clip(requested, -delta_cap, delta_cap))

        moving_time = min(dt, self.v / -a_lon) if a_lon < 0.0 else dt
        h = moving_time / substeps
        s = np.array([self.x, self.y, self.theta, self.v])
        elapsed = 0.0
        peak_lat = 0.0

        def deriv(state, time):
            nonlocal peak_lat
            delta = steering_at(time)
            peak_lat = max(peak_lat, abs(state[3] ** 2 * np.tan(delta) / self.L))
            return self._deriv(state, a_lon, delta)

        for _ in range(substeps):
            k1 = deriv(s, elapsed)
            k2 = deriv(s + 0.5 * h * k1, elapsed + 0.5 * h)
            k3 = deriv(s + 0.5 * h * k2, elapsed + 0.5 * h)
            k4 = deriv(s + h * k3, elapsed + h)
            s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            s[3] = max(0.0, s[3])            # no reverse
            elapsed += h
        self.x, self.y, self.theta, self.v = s
        if a_lon < 0.0 and moving_time < dt:
            self.v = 0.0
        delta_end = steering_at(moving_time)
        a_lat_real = self.v ** 2 * np.tan(delta_end) / self.L
        self.lateral_acceleration = a_lat_real
        # friction use of the braking actually applied while moving; the returned
        # longitudinal acceleration is the step mean (dv / dt). Before 2026-11-26 a
        # stop inside the step returned a_lon = 0 and an understated utilization.
        util = np.hypot(a_lon, peak_lat) / A_FRICTION
        return a_lon * moving_time / dt, a_lat_real, util


class LateralTracker:
    """Feedback-linearizing steering controller for a (near-)straight road.

    Maps a desired lateral acceleration  a_lat_des  into a steering angle via the
    bicycle relation  a_lat = v^2 tan(delta)/L , so the v^2 coupling and the steer
    saturation are made explicit."""

    def __init__(self, L=L_WB, kp=1.2, kd=2.2, v_min=1.0):
        self.L, self.kp, self.kd, self.v_min = L, kp, kd, v_min

    def steer(self, plant: BicyclePlant, l_ref, ldot_ref, lddot_ref):
        # cross-track and lateral-rate errors (road aligned with x; lateral = y)
        e = l_ref - plant.y
        edot = ldot_ref - plant.v * np.sin(plant.theta)
        a_lat_des = lddot_ref + self.kd * edot + self.kp * e
        v2 = max(self.v_min, plant.v) ** 2
        delta = np.arctan(self.L * a_lat_des / v2)
        return float(np.clip(delta, -DELTA_MAX, DELTA_MAX))


# --------------------------------------------------------------------------- #
#  Reference generators + validation
# --------------------------------------------------------------------------- #
def quintic_lane_change(width, T, dt):
    """Smooth quintic lateral profile 0 -> width over T seconds, sampled at dt."""
    n = int(np.ceil(T / dt)) + 1
    t = np.linspace(0, T, n)
    tau = np.clip(t / T, 0, 1)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5          # quintic smoothstep
    sd = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
    sdd = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / T ** 2
    return t, width * s, width * sd, width * sdd


def run_lane_change(v0, T_lc, width=3.5, dt=0.05, lat_acc_limit=None):
    """Execute a lane change on the bicycle plant at constant target speed.

    If ``lat_acc_limit`` is given, the lane-change duration is stretched so the
    *planned* peak lateral acceleration stays within it (a speed-aware planner)."""
    if lat_acc_limit is not None:
        # peak |lddot| of the quintic is 5.7735*width/T^2 ; solve for T
        peak_coeff = (10. / np.sqrt(3.)) * abs(width)
        T_need = np.sqrt(peak_coeff / lat_acc_limit)
        T_lc = max(T_lc, T_need)
    t, l, ld, ldd = quintic_lane_change(width, T_lc, dt)
    plant = BicyclePlant(x=0, y=0, theta=0, v=v0)
    tracker = LateralTracker()
    ys, deltas, alats, utils = [], [], [], []
    for k, interval in enumerate(np.diff(t)):
        delta = tracker.steer(plant, l[k], ld[k], ldd[k])
        _, a_lat, util = plant.step(0.0, delta, interval)
        ys.append(plant.y); deltas.append(plant.delta)
        alats.append(a_lat); utils.append(util)
    ys = np.array(ys)
    err = ys - l[1:]
    return dict(T_lc=T_lc, v0=v0,
                rms_err=float(np.sqrt(np.mean(err ** 2))),
                max_err=float(np.max(np.abs(err))),
                peak_steer_deg=float(np.degrees(np.max(np.abs(deltas)))),
                peak_alat=float(np.max(np.abs(alats))),
                peak_friction=float(np.max(utils)),
                planned_peak_alat=float(np.max(np.abs(ldd))))


if __name__ == "__main__":
    print("Kinematic-bicycle lane-change validation (3.5 m change)\n")
    print(f"{'case':38s} {'T_lc':>5s} {'plan_aLat':>9s} {'steer°':>7s} "
          f"{'realLat':>7s} {'frict':>6s} {'errRMS':>7s} {'errMax':>7s}")

    cases = [
        ("point-mass plan, 3 s @  5 m/s", 5.0, 3.0, None),
        ("point-mass plan, 3 s @ 15 m/s", 15.0, 3.0, None),
        ("point-mass plan, 3 s @ 25 m/s", 25.0, 3.0, None),
        ("aggressive 1.5 s @ 25 m/s", 25.0, 1.5, None),
        ("speed-aware limit 3.5 m/s² @ 25 m/s", 25.0, 1.5, 3.5),
    ]
    for name, v0, T, lim in cases:
        r = run_lane_change(v0, T, lat_acc_limit=lim)
        flag = "  <-- tyre saturation" if r["peak_friction"] > 1.0 else ""
        print(f"{name:38s} {r['T_lc']:5.2f} {r['planned_peak_alat']:9.2f} "
              f"{r['peak_steer_deg']:7.2f} {r['peak_alat']:7.2f} "
              f"{r['peak_friction']:6.2f} {r['rms_err']:7.3f} {r['max_err']:7.3f}{flag}")
