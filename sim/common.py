"""
Common building blocks for the spatiotemporal trajectory-optimization benchmark.

This module provides:
  * A discrete triple-integrator (Piecewise-Jerk) model with *offline* precomputed
    batch-propagation matrices  (state X = [p, v, a]^T,  control u = jerk).
  * Closed-loop world / collision utilities shared by every planner.
  * Ride-comfort metrics (peak jerk, ISO-2631 frequency-weighted RMS acceleration).

The same model object is shared by all three planners so that the *only* thing that
differs between them is the optimization architecture, not the vehicle dynamics.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


# --------------------------------------------------------------------------- #
#  Shared acceleration budget: regular octagon inscribed in the friction circle
# --------------------------------------------------------------------------- #
A_BUDGET = 8.0                  # radius R of the friction circle a_s^2 + a_l^2 <= R^2 [m/s^2]
# The budget is the regular octagon whose vertices lie on that circle (so it is inside
# it; worst-case loss 1 - cos(22.5 deg) = 7.6 %), as linear rows:
#     |a_s| + T |a_l| <= R   and   T |a_s| + |a_l| <= R,     T = tan(22.5 deg)
OCT_T = float(np.tan(np.pi / 8))


def budget_norm(a_s, a_l):
    """Octagonal norm of (a_s, a_l): the budget holds when it is <= A_BUDGET. Always
    between the Euclidean norm and the Euclidean norm / cos(22.5 deg)."""
    x, y = np.abs(a_s), np.abs(a_l)
    return np.maximum(x + OCT_T * y, OCT_T * x + y)


def budget_room(a_other, budget=A_BUDGET):
    """Largest |a| one axis may use when the other axis uses |a_other| (symmetric in
    the two axes). Negative when |a_other| alone exceeds the budget."""
    y = np.abs(a_other)
    return np.minimum(budget - OCT_T * y, (budget - y) / OCT_T)


# --------------------------------------------------------------------------- #
#  Triple-integrator (Piecewise-Jerk) model with precomputed batch matrices
# --------------------------------------------------------------------------- #
class TripleIntegrator:
    """
    Single-axis third-order integrator discretised at a fixed step ``dt``.

        X_{k+1} = A_d X_k + B_d u_k ,   X = [p, v, a]^T ,  u = jerk.

    Because the model is time-invariant, the batch matrices that map an initial
    state and a whole jerk sequence to the predicted position / velocity /
    acceleration trajectories are *constant* and are precomputed once here -- this
    mirrors the paper's "offline-frozen state-transition matrix" claim.
    """

    def __init__(self, N: int = 40, dt: float = 0.2):
        self.N = N
        self.dt = dt

        self.A = np.array([[1.0, dt, 0.5 * dt ** 2],
                           [0.0, 1.0, dt],
                           [0.0, 0.0, 1.0]])
        self.B = np.array([[dt ** 3 / 6.0],
                           [dt ** 2 / 2.0],
                           [dt]])

        # Free response  F[k] = A^(k+1)   (state at step k+1 from X0, no control)
        # Forced response Phi[k, i] = (A^(k-i) B)   for i <= k.
        self.F = np.zeros((N, 3, 3))
        self.Phi = np.zeros((N, N, 3))          # Phi[k, i, :] -> contribution of u_i
        Apow = [np.linalg.matrix_power(self.A, p) for p in range(N + 1)]
        for k in range(N):
            self.F[k] = Apow[k + 1]
            for i in range(k + 1):
                self.Phi[k, i] = (Apow[k - i] @ self.B).flatten()

        # Convenience: per-channel constant maps  state_channel = M_free @ X0 + M_u @ U
        self.Mp_free = self.F[:, 0, :]          # (N,3) position free response
        self.Mv_free = self.F[:, 1, :]
        self.Ma_free = self.F[:, 2, :]
        self.Mp_u = self.Phi[:, :, 0]           # (N,N) position vs jerk
        self.Mv_u = self.Phi[:, :, 1]
        self.Ma_u = self.Phi[:, :, 2]

    def propagate(self, X0: np.ndarray, U: np.ndarray) -> np.ndarray:
        """Return trajectory of shape (N, 3) given X0 (3,) and jerk seq U (N,)."""
        X0 = np.asarray(X0, float).reshape(3)
        U = np.asarray(U, float).reshape(self.N)
        p = self.Mp_free @ X0 + self.Mp_u @ U
        v = self.Mv_free @ X0 + self.Mv_u @ U
        a = self.Ma_free @ X0 + self.Ma_u @ U
        return np.stack([p, v, a], axis=1)

    def reach_envelope(self, x0, a_floor, a_ceil, j_max, *, first_jerk_min=None):
        """(N,) lowest and highest station at steps 1..N of any plan from x0 = (p, v, a)
        with |jerk| <= j_max (optional first-step lower bound), a_k within [a_floor_k, a_ceil_k] (N+1 entries, k = 0 the
        entry) and v >= 0 at the grid states. Both extremes are the greedy jerk
        sequences pushed through the frozen batch maps (two matvecs, no solve). The
        speed limit is ignored, so the upper envelope is a bound, not tight; after the
        braking plan stops, the lower envelope is the last pre-stop station less
        0.15 m (a grid-state plan may drift back slightly at standstill)."""
        x0 = np.asarray(x0, float).reshape(3)
        k = np.arange(self.N + 1)
        step = j_max * self.dt * k
        u_up = np.diff(np.minimum(x0[2] + step, a_ceil)) / self.dt
        down = step if first_jerk_min is None else np.r_[0., -first_jerk_min * self.dt + step[:-1]]
        u_dn = np.diff(np.maximum(x0[2] - down, a_floor)) / self.dt
        hi = self.Mp_free @ x0 + self.Mp_u @ u_up
        lo = self.Mp_free @ x0 + self.Mp_u @ u_dn
        stopped = np.flatnonzero(self.Mv_free @ x0 + self.Mv_u @ u_dn <= 0.0)
        if stopped.size:
            k0 = stopped[0]
            lo[k0:] = (lo[k0 - 1] if k0 else x0[0]) - 0.15
        return lo, hi


# --------------------------------------------------------------------------- #
#  Vehicle / world geometry
# --------------------------------------------------------------------------- #
LANE_WIDTH = 3.5
CAR_LEN = 4.5
CAR_WID = 2.0

# Longitudinal / lateral half-extents used for collision and corridor margins.
LON_HALF = CAR_LEN              # full car length as a conservative bumper-to-bumper gap
LAT_HALF = CAR_WID              # full car width

# Planning corridor keeps an extra comfort buffer beyond the hard collision box,
# so that tracking the corridor boundary is not itself a collision.
LON_MARGIN = LON_HALF + 2.0


def collision(s_e, l_e, s_o, l_o,
              lon=LON_HALF, lat=LAT_HALF) -> bool:
    """Axis-aligned box overlap test between ego and one obstacle."""
    return (abs(s_e - s_o) < lon) and (abs(l_e - l_o) < lat)


def hold_acceleration(lon_start, lat_start, dt):
    station, speed, accel = lon_start
    offset, lateral_speed, lateral_accel = lat_start
    moving = min(dt, max(0., speed) / -accel) if accel < 0. else dt
    lon = np.array([station + moving * (speed + .5 * moving * accel),
                    max(0., speed + moving * accel), 0. if moving < dt else accel])
    if moving < dt:
        # the vehicle stops inside the step: no lateral motion at rest (it slid
        # sideways at standstill before 2026-11-27; full code review finding 13).
        # Lateral integrates while moving, then holds.
        lat = np.array([offset + moving * (lateral_speed + .5 * moving * lateral_accel), 0., 0.])
    else:
        lat = np.array([offset + dt * (lateral_speed + .5 * dt * lateral_accel),
                        lateral_speed + dt * lateral_accel, lateral_accel])
    return lon, lat


def stopping_ramp(start, end, dt):
    """Recover moving duration and jerk before the reset to zero speed and acceleration."""
    distance = end[0] - start[0]
    speed, accel = start[1:]
    if speed <= 0 or distance <= 0 or end[1] != 0 or end[2] != 0:
        return None
    root = np.sqrt(max(0., 4 * speed**2 + 6 * accel * distance))
    duration = min(dt, 6 * distance / (2 * speed + root))
    jerk = -2 * (speed + accel * duration) / duration**2
    return duration, jerk


def executed_samples(lon_start, lat_start, lon_end, lat_end, dt, alphas=None, *, no_plan=False):
    """(elapsed, station, lateral) on the executed step: cubic Hermite in both axes
    from the end-point positions and velocities. alphas: sample fractions of the
    step (default 21 points 0..1; the nuPlan replay uses its own 10). A no-plan
    step follows hold_acceleration, including any stationary remainder."""
    stop = None if no_plan else stopping_ramp(lon_start, lon_end, dt)
    for alpha in (np.linspace(0.0, 1.0, 21) if alphas is None else alphas):
        if no_plan:
            elapsed = alpha * dt
            lon, lat = hold_acceleration(lon_start, lat_start, elapsed)
            yield elapsed, lon[0], lat[0]
            continue
        blend = alpha ** 2 * (3 - 2 * alpha)
        tangent = dt * alpha * (1 - alpha)
        def position(start, end):
            return ((1 - blend) * start[0] + blend * end[0]
                + tangent * ((1 - alpha) * start[1] - alpha * end[1]))
        elapsed = alpha * dt
        station = position(lon_start, lon_end)
        if stop is not None:
            duration, jerk = stop
            station = (lon_end[0] if elapsed >= duration else
                       min(lon_end[0], lon_start[0] + elapsed * (lon_start[1] + elapsed *
                           (.5 * lon_start[2] + elapsed * jerk / 6))))
        yield elapsed, station, position(lat_start, lat_end)


def hold_width(obstacle):
    from scenarios import EGO_HALF_W, OBS_HALF_W
    width = getattr(obstacle, 'half_w', None)
    return EGO_HALF_W + (OBS_HALF_W if width is None else width)


def held_step_collides(obstacles, t0, lon_start, lat_start, lon_end, lat_end, dt):
    previous = {}
    widths = {id(obstacle): hold_width(obstacle) for obstacle in obstacles}
    for elapsed, station, lateral in executed_samples(lon_start, lat_start, lon_end, lat_end, dt):
        for obstacle in obstacles:
            obs_s, obs_l, _ = obstacle.state(t0 + elapsed)
            offset = (obs_s + getattr(obstacle, 'sh', 0.) - station,
                      0.0 if getattr(obstacle, 'all_lanes', False) else obs_l - lateral)
            key = id(obstacle)
            if not np.isfinite(offset).all():
                previous.pop(key, None)
                continue
            width = widths[key]
            length = getattr(obstacle, 'hold_length', LON_HALF)
            if collision(0, 0, *offset, lon=length, lat=width) or (
                    key in previous and _segment_hits_box(previous[key], offset, width, length)):
                return True
            previous[key] = offset
    return False


def _segment_hits_box(start, end, width=LAT_HALF, length=LON_HALF):
    enter, leave = 0.0, 1.0
    for first, last, half in zip(start, end, (length, width)):
        delta = last - first
        if delta == 0.0:
            if abs(first) >= half:
                return False
            continue
        near, far = sorted(((-half - first) / delta, (half - first) / delta))
        enter, leave = max(enter, near), min(leave, far)
        if enter >= leave:
            return False
    return True


# --------------------------------------------------------------------------- #
#  Ride-comfort metrics
# --------------------------------------------------------------------------- #
def peak_jerk(accel: np.ndarray, dt: float, speed=None) -> float:
    """Max |d a / dt| of an executed acceleration series (m/s^3), the entry value
    first. With speed (same length: entry speed first), the step in which the
    vehicle comes to rest is excluded: the brake laws end a stop inside a step with
    a = 0 at standstill (the invariant checker exempts the same step), which is not
    a commanded jerk. The one comfort definition of every harness (synthetic,
    nuPlan, bicycle; full code review 2026-11-27)."""
    a = np.asarray(accel, float)
    if len(a) < 2:
        return 0.0
    jerk = np.abs(np.diff(a)) / dt
    if speed is not None:
        v = np.asarray(speed, float)
        jerk[(v[:-1] > 0.) & (v[1:] == 0.) & (a[1:] == 0.)] = 0.0
    return float(jerk.max())


def iso2631_weighted_rms(accel: np.ndarray, dt: float) -> float:
    """
    ISO-2631 style frequency-weighted RMS acceleration.

    A band-pass filter (~0.5-2 Hz, the band most associated with motion sickness
    and subjective panic) approximates the comfort weighting curve W_k.
    """
    accel = np.asarray(accel, float)
    fs = 1.0 / dt
    ny = fs / 2.0
    lo, hi = 0.5 / ny, min(2.0 / ny, 0.99)
    if lo >= hi:
        return float("nan")
    b, a = signal.butter(2, [lo, hi], btype="band")
    padlen = 3 * max(len(a), len(b))
    if len(accel) <= padlen:
        return float("nan")
    aw = signal.filtfilt(b, a, accel, padlen=padlen)
    return float(np.sqrt(np.mean(aw ** 2)))
