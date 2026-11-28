"""Runtime invariants of an executed closed-loop step (observation only).

Every harness step goes from the state (lon0, lat0) to the executed state
(lon1, lat1) = (s, v, a) per axis after dt. These checks catch the classes of
defects that several review rounds found only by reading code: a state that
jumps (lateral motion erased, an initial state rewritten), reversing, a budget
overrun, an acceleration step beyond the emergency jerk, a heading beyond the
kinematic bound. They do not change any planner behaviour.

Use:
    monitor = StepMonitor(planner_name)
    monitor.check(lon0, lat0, lon1, lat1, dt, t)       # each executed step
    result["invariants"] = monitor.summary()           # counts per violation

HAE_STRICT=1 in the environment raises InvariantViolation at the first violation
instead of counting it.
"""
from __future__ import annotations

import os
from collections import Counter

import numpy as np

V_TOL = 1e-6            # m/s, exact-stop test
# reversing: the plans are accepted to ROLLOUT_TOL on every hard row, incl. v >= 0
# (coupled_planner.ROLLOUT_TOL), so -1e-5 .. -3e-4 m/s at standstill is solver
# accuracy, not a reversing plan (it was flagged at 1e-6 on nuPlan, 2026-11-27)
# per step: the plans' acceptance tolerance (ROLLOUT_TOL) admits v >= -5e-3, and
# accepted 'optimal' plans reach -3e-3 at standstill on nuPlan (1e-3 flagged them);
# sustained creep is caught by the cumulative check (REVERSE_DRIFT) instead
REVERSE_TOL = 5e-3
REVERSE_DRIFT = 0.01    # m behind the farthest station reached in the episode
from coupled_planner import A_BUDGET as BUDGET, ROLLOUT_TOL as BUDGET_TOL  # noqa: E402 (single source)
from common import budget_norm  # noqa: E402   (the budget is the inscribed octagon)
JERK_MAX = 8.0          # emergency jerk authority (m/s^3)
JERK_TOL = 0.05         # m/s^2 per step
CONT_TOL_V = 0.05       # m/s: v1 - v0 vs the trapezoid of a0, a1 (exact for linear accel)
CONT_TOL_P = 0.05       # m:   p1 - p0 vs the trapezoid of v0, v1 (+ jerk term)
from coupled_planner import HEADING_TAN  # noqa: E402
HEADING_TOL = 1e-3
# (SSC's Bezier steps are not constant-jerk; the trapezoid tolerances above are
# far below the 0.2-0.4 jumps these checks are meant to catch.)


class InvariantViolation(AssertionError):
    pass


def _stopped_in_step(start, end, dt):
    """A step that ends at rest (the brake laws reset a to 0) and whose entry speed
    can be removed within dt at the largest deceleration in play."""
    return (end[1] == 0.0 and end[2] == 0.0
            and 0.0 <= start[1] <= max(BUDGET, abs(start[2])) * dt + V_TOL)


def step_violations(lon0, lat0, lon1, lat1, dt):
    """Names of the invariants violated by one executed step (empty if none);
    'heading' is reported separately, since SSC and the decoupled baseline have
    no heading bound by design."""
    lon0, lat0, lon1, lat1 = (np.asarray(x, float)[:3] for x in (lon0, lat0, lon1, lat1))
    out = []
    if not np.all(np.isfinite(np.r_[lon1, lat1])):
        return ["non_finite"]
    if lon1[1] < -REVERSE_TOL:
        out.append("reverse")
    if float(budget_norm(lon1[2], lat1[2])) > BUDGET + BUDGET_TOL:
        out.append("budget")
    for name, s, e in (("lon", lon0, lon1), ("lat", lat0, lat1)):
        if name == "lon" and _stopped_in_step(s, e, dt):
            # a stop inside the step: position advances by at most v0 * dt and
            # the velocity cannot have grown
            if not (-1e-9 <= e[0] - s[0] <= max(0.0, s[1]) * dt + 0.5 * max(0.0, s[2]) * dt ** 2 + CONT_TOL_P):
                out.append(f"{name}_position_jump")
            continue
        if abs(e[2] - s[2]) > JERK_MAX * dt + JERK_TOL:
            out.append(f"{name}_accel_jump")
        if abs(e[1] - s[1] - 0.5 * dt * (s[2] + e[2])) > CONT_TOL_V:
            out.append(f"{name}_velocity_jump")
        # constant jerk: p1 = p0 + dt (v0 + v1)/2 - dt^2 (a1 - a0)/12
        if abs(e[0] - s[0] - 0.5 * dt * (s[1] + e[1]) + dt ** 2 * (e[2] - s[2]) / 12.0) > CONT_TOL_P:
            out.append(f"{name}_position_jump")
    return out


def heading_exceeded(lon1, lat1):
    return abs(float(lat1[1])) > HEADING_TAN * max(float(lon1[1]), 0.0) + HEADING_TOL


class StepMonitor:
    """Counts invariant violations over an episode; raises under HAE_STRICT=1."""

    def __init__(self, label=""):
        self.label = label
        self.counts = Counter()
        self.first = {}
        self.strict = os.environ.get("HAE_STRICT", "") == "1"
        # farthest station reached: reverse_drift = rolled back more than
        # REVERSE_DRIFT behind it. Summing every backward step (1331b12) flagged a
        # +-2.5 mm standstill jitter with ~0 net motion (fifteenth gate check)
        self.s_peak = None

    def check(self, lon0, lat0, lon1, lat1, dt, t=None):
        bad = step_violations(lon0, lat0, lon1, lat1, dt)
        s0, s1 = float(np.asarray(lon0, float)[0]), float(np.asarray(lon1, float)[0])
        self.s_peak = max(s0, s1) if self.s_peak is None else max(self.s_peak, s0, s1)
        if self.s_peak - s1 > REVERSE_DRIFT and "reverse_drift" not in self.counts:
            bad = bad + ["reverse_drift"]
        for name in bad:
            self.counts[name] += 1
            self.first.setdefault(name, None if t is None else round(float(t), 3))
        if bad and self.strict:
            raise InvariantViolation(f"{self.label} t={t}: {bad} "
                                     f"lon {np.round(lon0, 4)} -> {np.round(lon1, 4)}, "
                                     f"lat {np.round(lat0, 4)} -> {np.round(lat1, 4)}")
        if heading_exceeded(lon1, lat1):
            self.counts["heading_info"] += 1         # informational, not a violation
        return bad

    def summary(self):
        return dict(counts=dict(self.counts), first_t=self.first)

    @property
    def violated(self):
        return any(k != "heading_info" for k in self.counts)
