"""
Closed-loop evaluation of the planners on nuPlan mini (real Las Vegas / Boston /
Pittsburgh / Singapore traffic, 64 logs).

Protocol
--------
Closed loop: the ego is driven by the planner under test (the executed state is
the plan's first step, as in benchmark.rollout). Other agents either

  * replay their logged motion            (--agents log : nuPlan "non-reactive";
                                           the main experiment), or
  * follow their logged path with an IDM speed profile that yields to the ego and
    to each other, never moving ahead of their logged progress
                                         (--agents idm : nuPlan-style "reactive";
    applied to vehicles that share the ego lane, all others replay the log;
    a robustness experiment -- IDM only models car following).

Prediction given to the planner (--pred):
  * cv      past observations only: speed and lateral rate are fitted to the
            agent's observed positions over the last 0.6 s (the logged box
            velocities are NOT used: nuPlan labels are produced offline and may be
            smoothed with future frames); constant-velocity extrapolation along s,
            lateral rate for at most PRED_LAT_T then held.
  * ca      as cv, plus acceleration from a quadratic fit over the last 1.0 s
            (clipped to [-6, 3] m/s^2; extrapolation stops at v = 0).
  Positions themselves are the offline labels, i.e. perception is idealised.
  * oracle  the agents' true future (upper bound: zero prediction error). In IDM
            mode the true future depends on the ego, so oracle uses the logged
            future.
Collisions are judged against the true (simulated) agent states with oriented
footprints in the world frame (separating-axis test every 20 ms); the S-L frame
is used only to attribute fault.

Geometry: the planner works on a straight S-L frame. The reference line is the
expert's (logged ego) path over the window; every agent is projected onto it.
Windows where the expert turns by more than MAX_TURN_DEG are skipped (outside the
planner's lane-following scope) and counted.

Map (nuplan_map_cache.py): the desired speed is the speed limit of the lane the
ego starts in (1.05 x the ego's speed over the preceding second where the map has
none); a lane change (L2 / adjacent-lane homotopy) is allowed only if a
same-direction lane centreline runs alongside the reference line
over the whole look-ahead distance (centre offset 3.0-4.0 m; frame mirrored if that lane is on the +l side,
because the planners model the adjacent lane at l = -LANE_WIDTH).

Stop intent: whenever the expert stops (red light, stop sign, queue), a static
virtual obstacle lets the ego reach the expert's stopping point (+0.5 m) until the
expert starts again (the role of a traffic-light / stop-line layer upstream).

Agents behind the ego in its current lane are not shown to the planner.

Followers are hidden only in the lane the ego last settled in; during a lane
change the target-lane followers are visible. Stop lines block every lane, and
running one is reported as stop_violation: the ego more than 0.5 m past the point
where the stop line ends the planner's corridor, which lies 0.5 m past the expert's
stopping point (so 1.0 m past it); "over" is measured from the corridor end.

Fault: a contact is at fault if the ego is closing on an agent ahead ("ahead"),
if the ego is between lanes (more than 0.5 m from the nearest lane centre,
"mid_lc"), or if a follower hits it within CUT_IN_T = 3 s of the ego entering
that lane ("cut_in"). Any other rear contact is "rear_ended" (non-reactive
followers do not brake) and reported separately. "Genuine"
excludes contacts the same test also flags on the logged expert (projection /
label artefacts) and contacts while the ego is stopped.

Run:  python3 nuplan_replay.py --pred cv --agents idm [--d0 1.66] [--planners ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sqlite3
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

import common
from common import TripleIntegrator, CAR_LEN, LANE_WIDTH, peak_jerk, executed_samples, stopping_ramp
from scenarios import Scenario

HERE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.expanduser("~/data/nuplan/data/cache/mini")
MAP_DIR = os.path.expanduser("~/data/nuplan/derived")

DT_EXEC = 0.2
SIM_T = 8.0              # closed-loop duration per window (s)
HORIZON_T = 8.0          # planner horizon (N=40, dt=0.2)
WINDOW_STRIDE = 20.0     # start a window every 20 s of log
MAX_TURN_DEG = 30.0
EGO_L, EGO_W = 5.176, 2.297   # nuPlan ego (Chrysler Pacifica)
REAR_AXLE_TO_CENTER = EGO_L / 2 - 1.127
PRED_LAT_T = 1.0         # lateral-velocity extrapolation horizon (s)
ADJ_LO, ADJ_HI = 3.0, 4.0     # accepted adjacent-lane centre offset (m)
STATIC_SPAN = 1.0        # an agent moving less than this over the window is static (m)
STATIC_V = 0.3           # ... or slower than this on average (m/s)
# categories that are static by nature: their boxes are still predicted at v = 0
# and held at the last frame after the track ends. A traffic cone whose label
# slid 7.2 m in 1.95 s at a labelled speed of ~0 was predicted (CV fit on its
# positions) at 4.9 m/s ahead, but held still by the collision check after its
# track ended, so HAE drove into it after changing lanes (2026-11-27)
STATIC_CATS = frozenset({"traffic_cone", "barrier", "czone_sign"})
ALPHAS = np.linspace(0.1, 1.0, 10)   # contact-test samples per executed step
TTC_CLOSING_MIN = 0.1    # min_ttc counts a lead only while the ego closes on it faster than this (m/s)
from coupled_planner import HEADING_TAN as _HEADING_TAN  # noqa: E402
HEADING_MAX = float(np.arctan(_HEADING_TAN))
CUT_IN_T = 3.0           # rear contact within this time of entering a lane = cut-in (s)
FOLLOW_V = 0.5           # a follower behind (sets a lower bound) moves faster than this (m/s)
FOLLOW_DPSI = np.radians(30.0)   # ... and is within this heading of the ego lane
LAT_BUFFER = 0.2         # lateral buffer of the planners' lane-membership test (m)
# IDM (nuPlan IDM-agent defaults)
IDM_A, IDM_B, IDM_T, IDM_S0 = 1.0, 2.0, 1.5, 1.0
DEFAULT_D0 = common.LON_MARGIN - 0.5 * (EGO_L + CAR_LEN)   # 1.66 m bumper gap


def lon_margin():
    import scenarios
    return scenarios.LON_MARGIN


def set_margin(d0):
    """Planner longitudinal margin (centre distance) = half-lengths + d0."""
    import scenarios, coupled_planner, ssc_planner
    m = 0.5 * (EGO_L + CAR_LEN) + d0
    for mod in (common, scenarios, coupled_planner, ssc_planner):
        mod.LON_MARGIN = m
    return m


# --------------------------------------------------------------------------- #
#  Log + map loading
# --------------------------------------------------------------------------- #
def log_duration(path):
    """t[-1] of load_log(path) -- the ego time axis length -- from the timestamp
    range alone (window enumeration does not need the agents or the map)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    lo, hi = con.execute(
        "select min(lp.timestamp), max(lp.timestamp) "
        "from lidar_pc lp join ego_pose ep on lp.ego_pose_token = ep.token").fetchone()
    con.close()
    return (float(hi) - float(lo)) * 1e-6


def load_log(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    ego = np.array(con.execute(
        "select lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy "
        "from lidar_pc lp join ego_pose ep on lp.ego_pose_token = ep.token "
        "order by lp.timestamp").fetchall(), dtype=float)
    rows = con.execute(
        "select lp.timestamp, lb.track_token, lb.x, lb.y, lb.vx, lb.vy, lb.yaw, "
        "c.name, t.length, t.width "
        "from lidar_box lb join lidar_pc lp on lb.lidar_pc_token = lp.token "
        "join track t on lb.track_token = t.token "
        "join category c on t.category_token = c.token").fetchall()
    tags = np.array(con.execute(
        "select lp.timestamp, st.type from scenario_tag st "
        "join lidar_pc lp on st.lidar_pc_token = lp.token").fetchall(), dtype=object)
    location, map_name = con.execute("select location, map_version from log").fetchone()
    con.close()
    t_ego = (ego[:, 0] - ego[0, 0]) * 1e-6
    qw, qx, qy, qz = ego[:, 3], ego[:, 4], ego[:, 5], ego[:, 6]
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    speed = np.hypot(ego[:, 7], ego[:, 8])
    tracks = {}
    for ts, tok, x, y, vx, vy, yw, cat, L, W in rows:
        tracks.setdefault(tok, {"cat": cat, "L": L, "W": W, "r": []})["r"].append(
            ((ts - ego[0, 0]) * 1e-6, x, y, vx, vy, yw))
    for tr in tracks.values():
        r = np.array(sorted(tr["r"]))
        tr["t"], tr["xy"], tr["vxy"], tr["yaw"] = r[:, 0], r[:, 1:3], r[:, 3:5], np.unwrap(r[:, 5])
        del tr["r"]
    tag_t = (tags[:, 0].astype(float) - ego[0, 0]) * 1e-6 if len(tags) else np.zeros(0)
    centers = ego[:, 1:3] + REAR_AXLE_TO_CENTER * np.column_stack((np.cos(yaw), np.sin(yaw)))
    return dict(t=t_ego, xy=centers, yaw=yaw, v=speed, tracks=tracks,
                tag_t=tag_t, tag_type=tags[:, 1] if len(tags) else np.zeros(0),
                location=location, map=map_name, name=os.path.basename(path))


class LaneMap:
    def __init__(self, name):
        d = np.load(os.path.join(MAP_DIR, f"{name}.npz"))
        pts, off = d["pts"], d["off"]
        tan = np.zeros_like(pts)
        lane_id = np.zeros(len(pts), int)
        for i in range(len(off) - 1):
            a, b = off[i], off[i + 1]
            seg = pts[a:b]
            if len(seg) >= 2:
                g = np.gradient(seg, axis=0)
                tan[a:b] = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            lane_id[a:b] = i
        self.pts, self.tan, self.lane_id = pts, tan, lane_id
        self.vlim, self.is_conn = d["vlim"], d["is_conn"]
        self.tree = cKDTree(pts)

    def aligned_near(self, p, t, r):
        idx = np.array(self.tree.query_ball_point(p, r), int)
        if len(idx) == 0:
            return idx
        return idx[self.tan[idx] @ t > 0.9]

    def speed_limit(self, p, t):
        idx = self.aligned_near(p, t, 3.0)
        if len(idx) == 0:
            return np.nan
        d = np.linalg.norm(self.pts[idx] - p, axis=1)
        return float(self.vlim[self.lane_id[idx[np.argmin(d)]]])

    def adjacent_coverage(self, ref, s_need, s_start=0.0):
        """Fraction of [s_start, s_start + s_need] along the reference line that has a
        same-direction lane centreline at |l| in [ADJ_LO, ADJ_HI] (left/right).
        The planners put the adjacent lane at exactly LANE_WIDTH = 3.5 m, so the
        band is kept within +-0.5 m of that (it was 2.6-4.4 m before 2026-11-22,
        which let the ego drive 0.9 m off the real lane centre)."""
        ss = s_start + np.arange(0.0, s_need, 2.0)
        cov = {+1: 0, -1: 0}
        on_centre = 0
        for s in ss:
            i = int(np.searchsorted(ref.s, s))
            i = min(i, len(ref.s) - 1)
            p, t = ref.P[i], ref.T[i]
            idx = self.aligned_near(p, t, 5.0)
            if len(idx) == 0:
                continue
            d = self.pts[idx] - p
            l = t[0] * d[:, 1] - t[1] * d[:, 0]
            if np.any(np.abs(l) < 1.2):
                on_centre += 1
            for side in (+1, -1):
                if np.any((side * l > ADJ_LO) & (side * l < ADJ_HI)):
                    cov[side] += 1
        n = max(1, len(ss))
        return {k: v / n for k, v in cov.items()}, on_centre / n


# --------------------------------------------------------------------------- #
#  Reference line (expert path) and S-L projection
# --------------------------------------------------------------------------- #
class RefLine:
    def __init__(self, xy, yaw0, yaw_end, back=60.0, fwd_min=250.0, ds=0.5):
        pts = [xy[0]]
        for p in xy[1:]:
            if np.linalg.norm(p - pts[-1]) > 0.5:
                pts.append(p)
        pts = np.array(pts)
        h0 = np.array([np.cos(yaw0), np.sin(yaw0)])
        if len(pts) >= 2:
            d = pts[-1] - pts[-2]
            h1 = d / np.linalg.norm(d)
        else:
            h1 = np.array([np.cos(yaw_end), np.sin(yaw_end)])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1) if len(pts) > 1 else np.zeros(0)
        ext = max(0.0, fwd_min - seg.sum())
        back_pts = pts[0] - np.outer(np.arange(back, 0, -ds), h0)
        fwd_pts = pts[-1] + np.outer(np.arange(ds, ext + ds, ds), h1)
        P = np.vstack([back_pts, pts, fwd_pts])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        su = np.arange(0, s[-1], ds)
        self.P = np.stack([np.interp(su, s, P[:, 0]), np.interp(su, s, P[:, 1])], 1)
        self.s = su - back                         # s = 0 at the ego start
        T = np.gradient(self.P, axis=0)
        weak = np.flatnonzero(np.linalg.norm(T, axis=1) < 1e-9)
        for index in weak:
            segment = min(index, len(self.P) - 2)
            T[index] = self.P[segment + 1] - self.P[segment]
            if np.linalg.norm(T[index]) < 1e-9:
                T[index] = h0
        self.T = T / np.linalg.norm(T, axis=1, keepdims=True)
        self.tree = cKDTree(self.P)

    def project(self, xy):
        xy = np.atleast_2d(xy)
        _, i = self.tree.query(xy)
        d = xy - self.P[i]
        t = self.T[i]
        s = self.s[i] + np.einsum("ij,ij->i", d, t)
        l = t[:, 0] * d[:, 1] - t[:, 1] * d[:, 0]
        return s, l, t


# --------------------------------------------------------------------------- #
#  Agents
# --------------------------------------------------------------------------- #
def ref_curvature(ref, half_window=5):
    """Signed curvature of a RefLine (left turns > 0) per grid point, from the
    tangent angle, lightly smoothed (moving average over 2 * half_window + 1 points).
    The planners take it in their own lateral convention (multiplied by sgn)."""
    psi = np.unwrap(np.arctan2(ref.T[:, 1], ref.T[:, 0]))
    kappa = np.gradient(psi, ref.s)
    w = half_window
    return np.convolve(np.pad(kappa, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), "valid")


def curvature_function(ref, sgn):
    """Station -> curvature in the planner frame, for coupled_planner.centripetal_offsets."""
    kappa = sgn * ref_curvature(ref)
    return lambda s: np.interp(np.asarray(s, float), ref.s, kappa)


def sl_extent(L, W, dpsi):
    """Half extents (along s, along l) of an L x W box rotated by dpsi relative
    to the reference line. A turning or angled long vehicle reaches much further
    sideways than W/2 (diagnosed 2026-11-22: a bus two lanes over, 3.1 m off the
    ego's lane centre, hit the ego while the planner modelled it as 1 m wide)."""
    c, s = abs(np.cos(dpsi)), abs(np.sin(dpsi))
    return 0.5 * (L * c + W * s), 0.5 * (L * s + W * c)


def _shift(L, ahead=True):
    # The planner models every obstacle as a CAR_LEN box (margin LON_MARGIN on its
    # centre). Shift the reported centre so that the end facing the ego sits where
    # that model expects it: the rear end of an obstacle ahead, the front end of
    # one behind. Before 2026-11-22 this was max(0, (L - CAR_LEN) / 2) for both:
    # short objects (pedestrians) got a car-length margin and long vehicles behind
    # were shifted the wrong way.
    d = (L - CAR_LEN) / 2
    return d if ahead else -d


class Agent:
    """Logged S-L track; optionally IDM-reactive (see module docstring)."""

    def __init__(self, t, s, l, v, L, W, cat, *, xy, yaw, final_vxy, ref, sgn):
        self.t, self.s, self.l, self.v = t, s, l, v
        self.L, self.W, self.cat = L, W, cat
        self.xy, self.yaw = xy, yaw
        self.final_vxy, self.ref, self.sgn = final_vxy, ref, sgn
        self.observed_yaw = yaw
        self.reactive = False
        self.sim = None                      # (s, v) of the IDM state
        self.hist = []                       # observed (t, s, l) up to now
        # observations before the window start (prediction history)
        self.prefill = list(zip(t[t < 0], s[t < 0], l[t < 0]))

    def log_pose(self, t):
        """Logged world-frame centre and heading (for the footprint test)."""
        if t < self.t[0] - 1e-9:
            return None
        if t <= self.t[-1]:
            return (np.array([np.interp(t, self.t, self.xy[:, 0]),
                              np.interp(t, self.t, self.xy[:, 1])]),
                    float(np.interp(t, self.t, self.yaw)))
        return self.xy[-1] + self.final_vxy * (t - self.t[-1]), float(self.yaw[-1])

    # ---- logged motion ----
    def log_state(self, t):
        if t < self.t[0] - 1e-9:
            return None
        if t <= self.t[-1]:
            return (float(np.interp(t, self.t, self.s)), float(np.interp(t, self.t, self.l)),
                    float(np.interp(t, self.t, self.v)))
        position, _ = self.log_pose(t)
        station, lateral, tangent = self.ref.project(position)
        return float(station[0]), float(self.sgn * lateral[0]), float(self.final_vxy @ tangent[0])

    # ---- true (simulated) state at the current simulation time ----
    def true_now(self, t):
        r = self.log_state(t)
        if r is None or not self.reactive or self.sim is None:
            return r
        return self.sim[0], r[1], self.sim[1]

    def idm_init(self, t):
        end = self.t.searchsorted(t, side='right')
        if end:
            begin = self.t.searchsorted(self.t[end - 1] - .6)
            history = list(zip(self.t[begin:end], self.s[begin:end], self.l[begin:end]))
            station, speed, _, _, _ = estimate(history, self.t[end - 1], 1)
            self.sim = (station, max(0., speed))

    def idm_step(self, t, dt, lead_gap, lead_v):
        r = self.log_state(t)
        if r is None:
            return
        if self.sim is None:
            self.idm_init(t)
            if self.sim is None:
                return
        s, v = self.sim
        v0 = max(self.v0, 1.0)
        free = 1.0 - (v / v0) ** 4
        inter = 0.0
        if lead_gap is not None:
            s_star = IDM_S0 + v * IDM_T + v * (v - lead_v) / (2 * np.sqrt(IDM_A * IDM_B))
            inter = (max(s_star, 0.0) / max(lead_gap, 0.1)) ** 2
        a = float(np.clip(IDM_A * (free - inter), -8.0, IDM_A))
        v_new = max(0.0, v + a * dt)
        s_new = s + 0.5 * (v + v_new) * dt
        r1 = self.log_state(t + dt)
        if r1 is not None and s_new > r1[0]:  # never ahead of the logged progress
            s_new = max(s, r1[0])
            v_new = min(v_new, max(0., r1[2])) if s_new > s else 0.
        self.sim = (s_new, v_new)


def axial_median(yaw, directed=False):
    """Axial (mod pi) median of a yaw series: robust to single-frame 180 deg label
    jumps. directed=True resolves the pi ambiguity by the MAJORITY of the frames
    (median cos(yaw - axis)), not by the latest frame, which a single flipped
    label would otherwise turn by pi (a moving
    follower became a non-follower)."""
    yaw = np.asarray(yaw, float)
    axis = np.angle(np.median(np.cos(2 * yaw)) + 1j * np.median(np.sin(2 * yaw))) / 2
    if directed and np.median(np.cos(yaw - axis)) < 0:
        axis += np.pi
    return float(axis)


def estimate(hist, t_now, order):
    """Past-only state estimate from observed positions (no logged velocity:
    nuPlan box velocities are produced offline and may use future frames).
    order 1: s, v, l, ldot from a linear fit over the last 0.6 s;
    order 2: also a from a quadratic fit over the last 1.0 s."""
    h = np.array([x for x in hist if x[0] >= t_now - (1.0 if order == 2 else 0.6) - 1e-6])
    s_now, l_now = h[-1, 1], h[-1, 2]
    if len(h) < 2:
        return s_now, 0.0, 0.0, l_now, 0.0
    tt = h[:, 0] - t_now
    if order == 2 and len(h) >= 4:
        c = np.polyfit(tt, h[:, 1], 2)
        v, a = float(c[1]), float(np.clip(2 * c[0], -6.0, 3.0))
    else:
        v, a = float(np.polyfit(tt, h[:, 1], 1)[0]), 0.0
    ldot = float(np.polyfit(tt, h[:, 2], 1)[0])
    return s_now, v, a, l_now, ldot


class Predicted:
    """What the planner sees of one agent at planning time t_now: CV (a = 0) or
    CA extrapolation along s (CA stops at v = 0, speed capped at V_CAP); lateral
    velocity extrapolated for PRED_LAT_T then held."""
    V_CAP = 25.0

    def __init__(self, s, v, a, l, ldot, L, t_now, W=2.0, dpsi=0.0, ahead=True):
        self.s0, self.v0, self.a0, self.l0, self.ldot = s, v, a, l, ldot
        self.L, self.W = L, W
        self.dpsi = dpsi
        hl, self.half_w = sl_extent(L, W, dpsi)
        self.hold_length = EGO_L / 2 + hl
        self.sh = _shift(2 * hl, ahead)
        self.t_now = t_now

    def state(self, t):
        tau = max(0.0, t - self.t_now)
        l = self.l0 + self.ldot * min(tau, PRED_LAT_T)
        v0, a = self.v0, self.a0
        if v0 == 0 and a < 0:
            return self.s0 - self.sh, l, 0.0
        # in either direction of travel (an oncoming agent has v0 < 0): a CA agent
        # that decelerates through zero stops instead of reversing, and its speed
        # magnitude is capped at V_CAP. Before 2026-11-26 both rules covered only
        # v0 > 0, so an oncoming car braking (v0 < 0, a > 0) was predicted to turn
        # around and drive towards +s, and one accelerating had no speed cap.
        if v0 * a < 0 and tau > -v0 / a:                 # stops
            ts = -v0 / a
            return self.s0 + v0 * ts + 0.5 * a * ts ** 2 - self.sh, l, 0.0
        # the cap limits only the INCREASE: an agent already above V_CAP keeps its
        # observed speed (it was predicted at exactly 25 m/s from tau = 0 when its
        # fitted a had the sign of v0, but uncapped otherwise)
        vmax = max(self.V_CAP, abs(v0))
        cap = np.copysign(vmax, a) if a else 0.0
        if a and abs(v0 + a * tau) > vmax and (v0 + a * tau) * a > 0:
            tc = max(0.0, (cap - v0) / a)
            sc = v0 * tc + 0.5 * a * tc ** 2
            return self.s0 + sc + cap * (tau - tc) - self.sh, l, cap
        return self.s0 + v0 * tau + 0.5 * a * tau ** 2 - self.sh, l, v0 + a * tau


class OraclePred:
    """Logged path; reactive station advances at current IDM speed, capped by the log."""
    def __init__(self, agent, dpsi=0.0, ahead=True, t_now=0.0):
        self.a = agent
        self.t_now = t_now
        self.L, self.W = agent.L, agent.W
        self.dpsi = dpsi
        self.reactive_state = agent.sim if agent.reactive else None
        hl, self.half_w = sl_extent(agent.L, agent.W, dpsi)
        self.hold_length = EGO_L / 2 + hl
        self.sh = _shift(2 * hl, ahead)

    def state(self, t):
        r = self.a.log_state(t)
        if r is None:
            return -1e4, 1e3, 0.0
        if self.reactive_state is not None:
            station, speed = self.reactive_state
            projected = station + speed * max(0., t - self.t_now)
            if t <= self.t_now or projected <= r[0]:
                return projected - self.sh, r[1], speed
        return r[0] - self.sh, r[1], r[2]


class VirtualStop:
    """Stop line: constrains EVERY lane (all_lanes), so a lane change cannot
    bypass it (before 2026-11-22 it sat at l = 0 and only blocked the ego lane).
    Once released it moves far ahead (an upper bound that never binds)."""
    all_lanes = True

    def __init__(self, s, t_end):
        self.s, self.t_end = s, t_end

    def state(self, t):
        if t >= self.t_end:
            return 1e5, 0.0, 0.0
        return self.s, 0.0, 0.0


class HeldStop:
    """What the planner sees of a VirtualStop: a line that holds over its whole
    horizon. The release time t_end comes from the future log, so it is not shown;
    view() drops the line only once the expert has actually started (t >= t_end).
    Before 2026-11-26 the planner saw VirtualStop itself, i.e. the exact future
    green time at every horizon step."""
    all_lanes = True

    def __init__(self, s):
        self.s = s

    def state(self, t):
        return self.s, 0.0, 0.0


class ReplayScenario(Scenario):
    def __init__(self, agents, stops, pred, **kw):
        super().__init__(obstacles=[], **kw)
        self.agents, self.stops, self.pred = agents, stops, pred
        self.home_lane, self.home_since = 0.0, -np.inf

    def _rel_heading(self, a, s, t):
        """Observed heading of agent a relative to the reference line at its s."""
        sample = np.searchsorted(a.t, t, side="right") - 1
        if sample < 0 or a.observed_yaw is None or getattr(self, "ref", None) is None:
            return 0.0
        i = int(np.clip(np.searchsorted(self.ref.s, s), 0, len(self.ref.s) - 1))
        T = self.ref.T[i]
        # axial (mod pi) median of the yaw OBSERVED over the last HEADING_WIN s, so a
        # single-frame label jump (a parked van labelled at 45 deg for one frame)
        # does not rotate the planner's box into the ego lane; past frames only.
        # Before 2026-11-27 the raw per-frame yaw was used.
        first = int(np.searchsorted(a.t, a.t[sample] - HEADING_WIN - 1e-9))
        yaw = np.asarray(a.observed_yaw[first:sample + 1], float)
        heading = axial_median(yaw, directed=True)
        return float(np.angle(np.exp(1j * (heading - np.arctan2(T[1], T[0])))))

    def view(self, ego_s, ego_l, t):
        """Followers are hidden only in the lane the ego last SETTLED in (centre
        within 0.5 m); during a lane change the followers of the target lane stay
        visible (before 2026-11-22 every agent behind within 2.25 m of the ego's
        current l was hidden, which hid the target-lane follower mid-change). After
        entering a new lane its followers stay visible for CUT_IN_T, the window in
        which a rear contact counts as the ego's cut-in."""
        from scenarios import nearest_lane
        c = nearest_lane(ego_l)
        if abs(ego_l - c) < 0.5 and c != self.home_lane:
            self.home_lane, self.home_since = c, t
        obs = []
        for a in self.agents:
            if self.pred == 'oracle':
                truth = a.true_now(t)
                if truth is None:
                    continue
                s, l, v_seen = truth
            else:
                if t < getattr(a, 'first_in_range', -np.inf):
                    continue
                end = a.t.searchsorted(t, side='right')
                if not end:
                    continue
                stamp = a.t[end - 1]
                if a.reactive and a.sim is not None:
                    stamp = t
                    if not a.hist or a.hist[-1][0] < t:
                        a.hist.append((t, a.sim[0], a.l[end - 1]))
                    history = a.hist
                else:
                    begin = a.t.searchsorted(stamp - 1. - 1e-6)
                    history = list(zip(a.t[begin:end], a.s[begin:end], a.l[begin:end]))
                s0, v0, a0, l0, ld = estimate(history, stamp, 2 if self.pred == 'ca' else 1)
                if getattr(a, "static_cat", False):
                    # a static category is predicted to stay. Not the motion-based
                    # `static` flag: it is computed over the whole window incl. the
                    # future (a queued car that pulls away late would be predicted at
                    # rest while moving)
                    v0 = a0 = ld = 0.0
                dpsi = self._rel_heading(a, s0, t)
                p = Predicted(s0, v0, a0, l0, ld, a.L, stamp, a.W, dpsi)
                shifted, l, v_seen = p.state(t)
                s = shifted + p.sh
                if s < ego_s:
                    p.sh = -p.sh
            behind_in_lane = (s < ego_s and abs(l - self.home_lane) < 0.5 * LANE_WIDTH + 0.5
                              and t - self.home_since >= CUT_IN_T)
            if behind_in_lane:
                continue
            if self.pred == "oracle":
                dpsi = self._rel_heading(a, s, t)
                p = OraclePred(a, dpsi, s >= ego_s, t_now=t)
            # the facing-end shift (_shift) must not move an agent across the ego:
            # the planners re-decide ahead / behind from the SHIFTED station. Before
            # 2026-11-26 a 12 m bus with its centre 2 m ahead became a "follower"
            # at -1.75 m, and as a parked one (follows=False) set no bound at all, so
            # a merge into its side was planned. Ahead stays at or ahead of the ego,
            # behind stays behind it.
            if s >= ego_s and s - p.sh < ego_s + 1e-3:
                # 1 mm inside the ego's side, as the behind case: exactly ego_s
                # could round to just below it and flip the planners' s_o >= ego_s
                p.sh = s - ego_s - 1e-3
            elif s < ego_s and s - p.sh >= ego_s:
                p.sh = s - ego_s + 1e-3
            # only a moving same-direction vehicle behind is a follower that sets a
            # corridor lower bound (scenarios.build_homotopy); a pedestrian, cyclist,
            # parked car or cross traffic behind the ego does not
            p.follows = (a.cat == "vehicle" and v_seen > FOLLOW_V
                         and abs(dpsi) < FOLLOW_DPSI)
            obs.append(p)
        # a stop line the ego is already past would act as a lower bound
        obs += [HeldStop(st.s) for st in self.stops if st.t_end > t and st.s >= ego_s]
        self.obstacles = obs
        self.__dict__.pop("_state_cache", None)     # new predictions: drop scenarios.ob_state's cache
        return self


def lane_mate(a, tangent):
    """Forward-only IDM requires a same-direction vehicle on the reference lane."""
    alignment = tangent[:, 0] * np.cos(a.observed_yaw) + tangent[:, 1] * np.sin(a.observed_yaw)
    return (a.cat == "vehicle" and np.all(a.v >= -STATIC_V)
            and np.mean((np.abs(a.l) < 0.5 * LANE_WIDTH + 0.5) & (alignment > 0.)) >= 0.8)


def build_window(log, t0, lmap, agents_mode, pred):
    t = log["t"]
    i0 = int(np.searchsorted(t, t0))
    i1 = int(np.searchsorted(t, t0 + SIM_T + HORIZON_T))
    if i1 >= len(t) - 1:
        return None, "log end"
    xy = log["xy"][i0:i1]
    yaw = log["yaw"][i0:i1]
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (yaw - yaw[0])))).max())
    if turn > MAX_TURN_DEG:
        return None, "turn"
    ref = RefLine(xy, yaw[0], yaw[-1])
    te = t[i0:i1] - t0
    s_exp, l_exp, _ = ref.project(xy)
    v_exp = log["v"][i0:i1]

    # map: speed limit and adjacent same-direction lane
    vlim = lmap.speed_limit(xy[0], ref.T[int(np.searchsorted(ref.s, 0.0))])
    # without a map speed limit: the ego's own speed over the second before t0 (past only)
    recent = log["v"][np.searchsorted(t, t0 - 1.0):i0 + 1]
    v_des = float(np.clip(vlim if np.isfinite(vlim) else recent.max() * 1.05, 5.0, 22.0))
    s_need = max(40.0, v_des * HORIZON_T)
    cov, on_centre = lmap.adjacent_coverage(ref, s_need)
    side = max(cov, key=lambda k: (cov[k], -k))
    allow_lc = cov[side] >= 0.95 and on_centre >= 0.9
    mirror = allow_lc and side == +1            # planners model the adjacent lane at -l
    sgn = -1.0 if mirror else 1.0

    agents = []
    for tr in log["tracks"].values():
        m = (tr["t"] >= t0 - 1.0) & (tr["t"] <= t0 + SIM_T + HORIZON_T)
        if not m.any():
            continue
        s, l, tan = ref.project(tr["xy"][m])
        lateral_limit = 8.0 + 0.5 * np.hypot(tr["L"], tr["W"])
        if l.min() > lateral_limit or l.max() < -lateral_limit:
            continue
        v = np.einsum("ij,ij->i", tr["vxy"][m], tan)
        yaw_a = tr["yaw"][m]
        span = np.ptp(tr["xy"][m], axis=0).max()
        dur = max(float(np.ptp(tr["t"][m])), 1e-3)
        # near-static: moved less than STATIC_SPAN, or crawled below STATIC_V on
        # average. The speed test was added 2026-11-26: a parked 12.8 m bus that
        # drifted 1.5 m over 17 s (label jitter) kept its per-frame heading, which
        # jumped 159 -> 123 deg in one frame; the oriented-box test then swept it
        # into the ego lane and counted an at-fault contact for every planner.
        static = bool(span < STATIC_SPAN or span < STATIC_V * dur or tr["cat"] in STATIC_CATS)
        if static:
            # (near-)static object: nuPlan box headings of parked objects jump by up
            # to 180 deg between frames (seen 2026-11-22: a parked van labelled at
            # 177, -2 and 45 deg, whose 45 deg frame reached into the adjacent
            # lane). Use one axial (mod pi) median heading for the whole track.
            yaw_a = np.full_like(yaw_a, axial_median(yaw_a))
        a = Agent(tr["t"][m] - t0, s, sgn * l, v, tr["L"], tr["W"], tr["cat"],
                  xy=tr["xy"][m], yaw=yaw_a, ref=ref, sgn=sgn,
                  # a (near-)static object holds its last position past the end of
                  # its track: its last-frame velocity is label jitter, which made
                  # parked cars drift sideways into the ego lane (2026-11-26)
                  final_vxy=np.zeros(2) if static else tr["vxy"][m][-1])
        a.observed_yaw = tr["yaw"][m]
        in_range = np.flatnonzero(np.abs(l) <= lateral_limit)
        a.first_in_range = a.t[in_range[0]] if in_range.size else np.inf
        a.static = static              # whole-window test: truth side only (uses future frames)
        a.static_cat = tr["cat"] in STATIC_CATS        # known at observation time
        if agents_mode == "idm" and lane_mate(a, tan):
            a.reactive = True
            a.v0 = max(float(v.max()), v_des)
            a.idm_init(0.0)
        agents.append(a)

    stops = []
    k = 0
    while k < len(te):
        if v_exp[k] < 0.3:
            k_end = k
            while k_end < len(te) and v_exp[k_end] < 0.5:
                k_end += 1
            t_go = te[k_end] if k_end < len(te) else 1e9
            # 0.5 m stop-line tolerance: a hard bound exactly at the current
            # position of a stopped ego is a degenerate QP (OSQP runs to max_iter)
            # at the FURTHEST point the expert reached while held (it may creep
            # at 0.3-0.5 m/s in a queue); before 2026-11-26 the first point
            # below 0.3 m/s, which held the ego short of where the expert stopped
            s_stop = float(np.max(s_exp[k:max(k + 1, k_end)]))
            stops.append(VirtualStop(s_stop + lon_margin() + 0.5, t_go))
            k = k_end + 1
        else:
            k += 1

    tm = (log["tag_t"] >= t0) & (log["tag_t"] <= t0 + SIM_T)
    tags = sorted(set(log["tag_type"][tm].tolist())) if len(log["tag_t"]) else []
    scn = ReplayScenario(agents, stops, pred, name="N", ego_s=0.0, ego_v=float(v_exp[0]),
                         allow_lane_change=bool(allow_lc), sim_T=SIM_T, desired_speed=v_des,
                         min_avg_speed=8.0 if allow_lc else 0.0)
    scn.ref, scn.sgn = ref, sgn
    # centripetal term of the shared budget (coupled planners; reference-line curvature)
    scn.curvature = curvature_function(ref, sgn)
    tk = np.arange(1, int(SIM_T / DT_EXEC) + 1) * DT_EXEC
    yaw_u = np.unwrap(yaw)
    meta = dict(t0=t0, turn_deg=float(turn), n_agents=len(agents), virtual_stops=len(stops),
                expert_s=np.interp(tk, te, s_exp), expert_l=np.interp(tk, te, sgn * l_exp),
                expert_v=np.interp(tk, te, v_exp), v_des=v_des, speed_limit=vlim,
                allow_lc=bool(allow_lc), adj_cov=float(cov[side]), tags=tags,
                n_reactive=sum(a.reactive for a in agents),
                expert_t=te, expert_xy=xy.copy(), expert_yaw=yaw_u)
    return (scn, meta), "ok"


def obb_overlap(c1, h1, L1, W1, c2, h2, L2, W2):
    """Separating-axis test for two oriented rectangles (centre, heading, L, W)."""
    radius = 0.5 * (np.hypot(L1, W1) + np.hypot(L2, W2))
    delta = c1 - c2
    if delta @ delta > radius ** 2:
        return False
    def corners(c, h, L, W):
        u = np.array([np.cos(h), np.sin(h)]); v = np.array([-u[1], u[0]])
        return np.array([c + sx * 0.5 * L * u + sy * 0.5 * W * v
                         for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]), u, v
    A, u1, v1 = corners(c1, h1, L1, W1)
    B, u2, v2 = corners(c2, h2, L2, W2)
    for ax in (u1, v1, u2, v2):
        pa, pb = A @ ax, B @ ax
        if pa.max() < pb.min() or pb.max() < pa.min():
            return False
    return True


def ref_pose(ref, s, l_raw):
    i = int(np.clip(np.searchsorted(ref.s, s), 0, len(ref.s) - 1))
    T = ref.T[i]
    n = np.array([-T[1], T[0]])
    return ref.P[i] + (s - ref.s[i]) * T + l_raw * n, float(np.arctan2(T[1], T[0]))


def agent_pose(scn, a, t, s_sim=None):
    """True world-frame footprint pose of an agent at time t (a reactive agent
    at its simulated station s_sim, default its current IDM state)."""
    if a.reactive and a.sim is not None:
        r = a.log_state(t)
        lp = a.log_pose(t)
        if r is None or lp is None:
            return None
        c, _ = ref_pose(scn.ref, a.sim[0] if s_sim is None else s_sim, scn.sgn * r[1])
        return c, lp[1]
    return a.log_pose(t)


def expert_hits(a, meta, event_time):
    """Test the logged expert and agent at the unrounded planner contact time."""
    cycles = np.arange(len(meta["expert_s"]))
    stamps = meta.get("expert_t", (cycles + 1) * DT_EXEC)
    pose = a.log_pose(event_time)
    if pose is None:
        return False
    center = np.array([np.interp(event_time, stamps, axis) for axis in meta["expert_xy"].T])
    heading = np.interp(event_time, stamps, np.unwrap(meta["expert_yaw"]))
    return obb_overlap(center, heading, EGO_L, EGO_W, pose[0], pose[1], a.L, a.W)


def lead_clearance(ref, s_e, l_e, ego_heading, s_o, l_o, agent_heading, agent):
    """Bumper gap to a lead along the reference line, or infinity for a non-lead.

    Station / offset are Frenet coordinates (both in the planner frame), so the
    test follows a curved road; each box's extents are taken relative to the road
    direction at its own station (sl_extent), so a rotated vehicle (a bus across
    the lane) gets its true along-road length. Before 2026-11-26 (c215ecc) the
    offset was projected on the straight road tangent at the ego: on an R = 50 m
    turn a car 14 m ahead in the ego lane sat ~2 m off that tangent and was not
    counted as a lead."""
    along, across = s_o - s_e, l_o - l_e
    road_e = ref_pose(ref, s_e, 0.0)[1]
    road_o = ref_pose(ref, s_o, 0.0)[1]
    ego_long, ego_lat = sl_extent(EGO_L, EGO_W, ego_heading - road_e)
    obs_long, obs_lat = sl_extent(agent.L, agent.W, agent_heading - road_o)
    if along < 0 or abs(across) >= ego_lat + obs_lat:
        return np.inf
    return along - ego_long - obs_long


def initial_gap(scn):
    gap = np.inf
    _, heading = ref_pose(scn.ref, 0., 0.)
    for a in scn.agents:
        r, pose = a.true_now(0.), agent_pose(scn, a, 0.)
        if r is not None and pose is not None:
            gap = min(gap, lead_clearance(scn.ref, 0., 0., heading, r[0], r[1], pose[1], a))
    return float(gap)


# --------------------------------------------------------------------------- #
#  Closed loop
# --------------------------------------------------------------------------- #
def _idm_update(scn, t, ego_s, ego_l, ego_v):
    """Advance every reactive agent one step; its leader is the nearest object
    ahead in its lane (other agents or the ego)."""
    states = [(a, a.true_now(t)) for a in scn.agents]
    states = [(a, r) for a, r in states if r is not None]
    for a, r in states:
        if not a.reactive:
            continue
        s, l, v = r
        gap, lv = None, 0.0
        cands = [(ego_s, ego_l, ego_v, EGO_L)] + [
            (r2[0], r2[1], r2[2], b.L) for b, r2 in states if b is not a]
        for s2, l2, v2, L2 in cands:
            if s2 > s and abs(l2 - l) < 0.5 * LANE_WIDTH + 0.3:
                g = s2 - s - 0.5 * (a.L + L2)
                if gap is None or g < gap:
                    gap, lv = g, v2
        a.idm_step(t, DT_EXEC, gap, lv)


def replay(planner, scn, meta):
    from scenarios import nearest_lane
    scn.home_lane, scn.home_since = 0.0, -np.inf
    lane_now, t_enter = 0.0, -np.inf          # lane the ego centre is in, entry time
    stop_viol = None
    n_hold_brake = 0
    n_aeb = 0                  # moving cycles on a native emergency brake (SSC stop, decoupled AEB)
    n_standstill = 0
    for a in scn.agents:
        a.hist = list(a.prefill)
        a.sim = None
        if a.reactive:
            a.idm_init(0.0)
    X_lon = np.array([0.0, scn.ego_v, 0.0])
    X_lat = np.zeros(3)
    _, ego_h = ref_pose(scn.ref, X_lon[0], 0.)
    n = int(SIM_T / DT_EXEC)
    t = 0.0
    s_hist, v_hist, a_hist, l_hist, lat, n_obs, iters = [], [], [], [], [], [], []
    levels = set()
    faults, rear, other = [], None, None
    in_contact = set()          # agents overlapping the ego at the previous sample
    min_gap, min_ttc = np.inf, np.inf
    min_gap_event, min_ttc_event = None, None
    statuses, bk_ms = [], []
    qp = getattr(planner, "qp", None)
    n_bk = [0]
    # exact (backstop) solves: on the planner's QP, and for async HAE on its
    # off-loop oracle's QP (the primary never calls the backstop, so before
    # 2026-11-26 async_hae's backstop share was structurally 0). For async these
    # solves are off the control loop; iterations below count the primary only.
    oracle_qp = getattr(getattr(planner, "_oracle", None), "qp", None)
    for solver in (qp, oracle_qp):
        if solver is None or not hasattr(solver, "_backstop"):
            continue
        def counted(*a, _orig=solver._backstop, **k):
            n_bk[0] += 1
            tb = time.perf_counter()
            out = _orig(*a, **k)
            if cycle_index >= skip:
                bk_ms.append((time.perf_counter() - tb) * 1e3)
            return out
        solver._backstop = counted
    it_acc = [0]
    if qp is not None and hasattr(qp, "prob") and hasattr(qp.prob, "solve"):
        orig_solve = qp.prob.solve

        def counted_solve(*a, **k):
            res = orig_solve(*a, **k)
            # an OSQP result; with QP_BACKEND = 'cvxpy' prob is a cvxpy Problem
            # whose solve returns a float (AttributeError before)
            info = getattr(res, "info", None)
            it_acc[0] += int(getattr(info, "iter", 0)) if info is not None else 0
            return res
        qp.prob.solve = counted_solve
    bk_cycles = []
    # The first cycle is left out of the latency / backstop / iteration statistics
    # only for planners that compile on their first solve (FIRST_SOLVE_COMPILES:
    # the CVXPY AxisQP decoupled baseline). For the others it is a real, often the
    # hardest, cycle; dropping it for every planner biased their tails low
    # (d915a93 fixed only the synthetic harness).
    skip = 1 if getattr(planner, "FIRST_SOLVE_COMPILES", False) else 0
    for cycle_index in range(n):
        Xp, Lp = X_lon.copy(), X_lat.copy()
        before = n_bk[0]
        it_acc[0] = 0
        for agent in scn.agents:
            if agent.reactive and agent.sim is None:
                agent.idm_init(t)
        view = scn.view(X_lon[0], X_lat[0], t)
        n_obs.append(len(view.obstacles))
        lon, latr, info = planner.plan(view, X_lon, X_lat, t)
        lat.append(info["latency_ms"])
        # a planner without a Python QP (the C++ planners) reports its own count
        iters.append(it_acc[0] if qp is not None else int(info.get("osqp_iters", 0)))
        bk_cycles.append(n_bk[0] > before)
        statuses.append(str(info.get("status", "")))
        # a minimum-risk stop / brake-hold issued while the ego already stands
        # still is a hold, not an escape: it changes nothing (counted separately)
        moving = Xp[1] >= 0.5
        lvl = info.get("escape_level", 0)
        if lvl and (lvl != 4 or moving):
            levels.add(lvl)
        elif lvl == 4:
            n_standstill += 1
        n_hold_brake += bool(info.get("hold_brake", False)) and moving
        # SSC's fallback stop and the decoupled AEB report escape level 0 and no
        # hold_brake; recorded so that every planner's brake interventions count
        # (before 2026-11-26 they were invisible to the escape-window metrics)
        n_aeb += bool(info.get("aeb", False)) and moving
        X_lon, X_lat = lon[0].copy(), latr[0].copy()
        # reactive agents: keep the pre-step IDM state so that the contact test
        # interpolates them over the step like the ego and the logged agents
        # (before 2026-11-23 they sat at the end-of-step state for every sub-step)
        sim_prev = {id(a): a.sim for a in scn.agents if a.reactive}
        if sim_prev:
            _idm_update(scn, t, Xp[0], Lp[0], Xp[1])
        # ego path over the step: cubic Hermite in both axes, the same
        # interpolation as the synthetic harness (common.executed_samples); it was
        # linear here before 2026-11-26
        stop = stopping_ramp(Xp, X_lon, DT_EXEC)
        for alpha, (elapsed, s_e, l_e) in zip(ALPHAS, executed_samples(
                Xp, Lp, X_lon, X_lat, DT_EXEC, alphas=ALPHAS)):
            now_overlap = set()
            tau = t + alpha * DT_EXEC
            v_e = Xp[1] + alpha * (X_lon[1] - Xp[1])
            if stop is not None:
                duration, jerk = stop
                v_e = max(0., Xp[1] + elapsed * (Xp[2] + .5 * jerk * elapsed)) if elapsed < duration else 0.
            lateral_speed = Lp[1] + alpha * (X_lat[1] - Lp[1])
            ego_c, road_heading = ref_pose(scn.ref, s_e, scn.sgn * l_e)
            if np.hypot(v_e, lateral_speed) > 1e-8:
                # heading relative to the road, bounded by the planners' kinematic
                # heading limit |v_l| <= HEADING_TAN * v_s: near standstill a small
                # residual lateral speed (SSC and the decoupled baseline have no
                # heading bound) otherwise turned the ego box sideways, e.g. 68 deg
                # at v = 0.02, v_l = 0.05 m/s, into the adjacent lane (2026-11-26)
                rel = np.clip(np.arctan2(lateral_speed, v_e), -HEADING_MAX, HEADING_MAX)
                ego_h = road_heading + scn.sgn * rel
            c_e = nearest_lane(l_e)
            if c_e != lane_now:
                lane_now, t_enter = c_e, tau
            for st in scn.stops:                 # ran a stop line (expert stopped here)
                if tau < st.t_end and s_e > st.s - lon_margin() + 0.5 and stop_viol is None:
                    stop_viol = dict(t=round(tau, 2), over=round(s_e - (st.s - lon_margin()), 2),
                                     v_ego=round(float(v_e), 2), l_ego=round(l_e, 2))
            for a in scn.agents:
                r = a.true_now(tau)
                if r is None:
                    continue
                s_o, l_o, v_o = r
                s_sim = None
                if a.reactive and a.sim is not None and sim_prev.get(id(a)) is not None:
                    (s0p, v0p), (s1p, v1p) = sim_prev[id(a)], a.sim
                    s_o = s_sim = s0p + alpha * (s1p - s0p)
                    v_o = v0p + alpha * (v1p - v0p)
                pose = agent_pose(scn, a, tau, s_sim)
                if pose is None:
                    continue
                g = lead_clearance(scn.ref, s_e, l_e, ego_h, s_o, l_o, pose[1], a)
                if np.isfinite(g):
                    ttc = (g / (v_e - v_o)
                           if g > 0 and v_e - v_o > TTC_CLOSING_MIN else None)
                    new_gap_min = g >= 0.0 and g < min_gap
                    new_ttc_min = ttc is not None and ttc < min_ttc
                    event = None
                    if new_gap_min or new_ttc_min:
                        ego_lane, agent_lane = nearest_lane(l_e), nearest_lane(l_o)
                        event = dict(
                            t=round(tau, 2), gap=float(g),
                            ttc=None if ttc is None else float(ttc), category=a.cat,
                            ds=float(s_o - s_e), dl=float(l_o - l_e),
                            l_ego=float(l_e), l_agent=float(l_o),
                            ego_lane=float(ego_lane), agent_lane=float(agent_lane),
                            ego_between_lanes=bool(abs(l_e - ego_lane) > 0.5),
                            v_ego=float(v_e), v_agent=float(v_o))
                    # the margin metric is about a LEAD: a box that already overlaps
                    # the ego longitudinally (g < 0) is a contact, judged by the
                    # footprint test below. Before 2026-11-26 such overlaps --
                    # mostly non-reactive logged vehicles driving into a slower ego
                    # from behind or the side -- entered min_gap at about -5 m and
                    # made up most margin violations of the coupled planners.
                    if new_gap_min:
                        min_gap, min_gap_event = g, event.copy()
                    if new_ttc_min:
                        min_ttc, min_ttc_event = ttc, event.copy()
                # footprint test in the world frame (oriented boxes)
                if not obb_overlap(ego_c, ego_h, EGO_L, EGO_W,
                                                   pose[0], pose[1], a.L, a.W):
                    continue
                # A contact is classified once, at its FIRST overlapping sample.
                # Before 2026-11-26 every later sample of the same overlap was
                # classified again: a non-reactive follower that rear-ended a
                # slow ego and drove on through it was recorded as a rear contact
                # and then, once its centre passed the ego's while the ego was a
                # hair faster, as an at-fault "ahead" contact (both extra HAE
                # at-fault windows of the main setting, shared with no-HAE).
                now_overlap.add(id(a))
                if id(a) in in_contact:
                    continue
                # Fault (relative to the lane the ego is IN, not the original lane;
                # before 2026-11-22 |l| > 0.5 made every contact after a completed
                # lane change the ego's fault, incl. being rear-ended there by a
                # non-reactive follower hidden from the planner):
                #   ahead     ego closing on an agent ahead
                #   mid_lc    ego between lanes (|l - lane centre| > 0.5)
                #   cut_in    rear contact within CUT_IN_T of entering a new lane
                mid_lc = abs(l_e - c_e) > 0.5
                ahead_closing = s_o >= s_e and v_e - v_o > 0.0
                cut_in = (s_o < s_e and not mid_lc and np.isfinite(t_enter)
                          and tau - t_enter <= CUT_IN_T)
                kind = ("ahead" if ahead_closing else "mid_lc" if mid_lc
                        else "cut_in" if cut_in else None)
                info_c = dict(t=round(tau, 2), cat=a.cat, ds=round(s_o - s_e, 2),
                              l=round(l_o, 2), l_ego=round(l_e, 2), v_obs=round(v_o, 2),
                              v_ego=round(float(v_e), 2), lane_change=bool(abs(l_e) > 0.5),
                              kind=kind, reactive=a.reactive,
                              # past the end of the agent's logged track the replay
                              # extrapolates it straight at its last speed (log_pose);
                              # flagged so that such contacts can be audited
                              extrapolated=bool(tau > a.t[-1] + 1e-6))
                if kind is not None:
                    info_c["expert_hits"] = expert_hits(a, meta, tau)
                    info_c["genuine"] = not info_c["expert_hits"] and float(v_e) > 0.5
                    faults.append(info_c)
                elif s_o < s_e and kind is None and rear is None:
                    rear = info_c
                elif s_o >= s_e and kind is None and other is None:
                    # agent centre ahead but not closed on by the ego (a faster
                    # vehicle cutting across / driving through it): not the ego's
                    # fault and not a rear contact; recorded, not counted as fault
                    other = info_c
            in_contact = now_overlap
        t += DT_EXEC
        s_hist.append(X_lon[0]); v_hist.append(X_lon[1]); a_hist.append(X_lon[2])
        l_hist.append(X_lat[0])
    s_hist, v_hist = np.array(s_hist), np.array(v_hist)
    es, ev = meta["expert_s"], meta["expert_v"]
    genuine_fault = next((event for event in faults if event["genuine"]), None)
    return dict(collided=bool(faults), genuine=genuine_fault is not None,
                coll_info=genuine_fault or next(iter(faults), None), fault_events=faults,
                rear_ended=rear is not None, rear_info=rear,
                other_contact=other is not None, other_info=other, min_gap=float(min_gap),
                stop_violation=stop_viol is not None, stop_info=stop_viol,
                hold_brake_cycles=int(n_hold_brake), aeb_cycles=int(n_aeb), standstill_l4_cycles=int(n_standstill),
                min_ttc=float(min_ttc), margin_min_gap_event=min_gap_event,
                margin_min_ttc_event=min_ttc_event, statuses=statuses[skip:], backstop_ms=bk_ms,
                progress=float(s_hist[-1] / es[-1]) if es[-1] > 5.0 else None,
                s_end=float(s_hist[-1]), s_err_end=float(s_hist[-1] - es[-1]),
                v_rmse=float(np.sqrt(np.mean((v_hist - ev) ** 2))),
                avg_v=float(v_hist.mean()), max_jerk=float(peak_jerk(np.r_[0.0, a_hist], DT_EXEC, speed=np.r_[scn.ego_v, v_hist])),
                lane_changed=bool(np.max(np.abs(l_hist)) > 1.75),
                levels=sorted(levels), lat_ms=lat[skip:], backstop=bk_cycles[skip:], n_cycles=n,
                n_obs=n_obs[skip:], iters=iters[skip:])


def make_planners(names):
    from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE
    from async_coupled_planner import CoupledAsyncHAE
    from ssc_planner import SSCPlanner
    from planners import DecoupledBaseline
    from nuplan_official_baselines import IDMPlannerAdapter, SimplePlannerAdapter
    allp = {"decoupled": DecoupledBaseline, "no_hae": CoupledSingleStage,
            "hae": CoupledSingleStageHAE, "async_hae": CoupledAsyncHAE, "ssc": SSCPlanner,
            "simple_planner": SimplePlannerAdapter, "idm_planner": IDMPlannerAdapter}
    if any(n.startswith("cpp_") for n in names):
        # HAE-async with its primary loop (and, full, its ladder) in C++ (sim/latency;
        # build the hae_cpp module first)
        latency_dir = os.path.join(HERE, "latency")
        if latency_dir not in sys.path:
            sys.path.insert(0, latency_dir)
        from cpp_planner import CppAsyncHAE, CppFullAsyncHAE, CppFullAsyncHAEClarabel
        allp["cpp_async_hae"] = CppAsyncHAE
        allp["cpp_full_async_hae"] = CppFullAsyncHAE
        allp["cpp_full_async_hae_clarabel"] = CppFullAsyncHAEClarabel
    return {k: allp[k] for k in names}


_CFG = {}
ESCAPE_MS_DEFAULT = 100.0
HEADING_WIN = 0.5        # s: window of the observed-heading median (_rel_heading)


def _init(cfg):
    import warnings
    warnings.filterwarnings("ignore")
    _CFG.update(cfg)
    set_margin(cfg["d0"])
    import scenarios
    # lane membership uses the real ego / agent widths: an agent constrains a lane
    # if its footprint comes within LAT_BUFFER of an ego centred in that lane. The
    # synthetic default (0.5 m on 2 m cars) put real adjacent-lane traffic at
    # 2.4-3.0 m into the ego lane, i.e. phantom cut-ins that made the corridor
    # infeasible (diagnosed 2026-11-22); 0.2 m keeps them out.
    scenarios.EGO_HALF_W = 0.5 * EGO_W
    scenarios.LAT_BUFFER = cfg.get("lat_buffer", LAT_BUFFER)
    # async HAE's escape delay: a fixed model (default 100 ms) so that the safety
    # matrix does not depend on machine load (9 workers, the other machine, the
    # backstop solver); escape_ms = 0 restores the measured wall-clock time. The
    # reported latencies are wall-clock either way.
    from async_coupled_planner import CoupledAsyncHAE
    escape_ms = float(cfg.get("escape_ms", ESCAPE_MS_DEFAULT))
    CoupledAsyncHAE.ESCAPE_MS = escape_ms if escape_ms > 0 else None
    # opt-in per-cycle OSQP iteration budget of the async primary loop (0: off)
    cycle_iters = int(cfg.get("cycle_iters", 0))
    CoupledAsyncHAE.CYCLE_ITERS = cycle_iters if cycle_iters > 0 else None


def run_log(db):
    cfg = _CFG
    planners = make_planners(cfg["planners"])
    model = TripleIntegrator(N=40, dt=0.2)
    log = load_log(db)
    lmap = LaneMap(log["map"])
    results, skipped = [], {}
    for t0 in np.arange(1.0, log["t"][-1], WINDOW_STRIDE):
        w, why = build_window(log, t0, lmap, cfg["agents"], cfg["pred"])
        if w is None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        scn, meta = w
        row = dict(log=log["name"], location=log["location"], t0=float(t0),
                   **{k: meta[k] for k in ("turn_deg", "n_agents", "virtual_stops", "v_des",
                                           "allow_lc", "adj_cov", "tags", "n_reactive")},
                   expert_avg_v=float(meta["expert_v"].mean()),
                   expert_s_end=float(meta["expert_s"][-1]), gap0=initial_gap(scn))
        for key, cls in planners.items():
            p = cls(model, v_des=meta["v_des"])
            row[key] = replay(p, scn, meta)
        results.append(row)
    return results, skipped, log["name"], log["location"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=int, default=0, help="number of logs (0 = all)")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--pred", choices=["cv", "ca", "oracle"], default="cv")
    ap.add_argument("--agents", choices=["log", "idm"], default="log")
    ap.add_argument("--d0", type=float, default=DEFAULT_D0)
    ap.add_argument("--lat-buffer", type=float, default=LAT_BUFFER)
    ap.add_argument("--planners", default="decoupled,no_hae,hae,async_hae,ssc")
    ap.add_argument("--escape-ms", type=float, default=ESCAPE_MS_DEFAULT,
                    help="async HAE escape delay model in ms (0 = measured wall-clock time)")
    ap.add_argument("--cycle-iters", type=int, default=0,
                    help="opt-in OSQP iteration budget per cycle of the async primary loop (0 = off)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.logs < 0:
        ap.error("--logs must be nonnegative")
    if args.cycle_iters < 0:
        ap.error("--cycle-iters must be nonnegative (0: no budget)")
    if not args.out and (args.logs or args.planners != ap.get_default("planners")
                         or args.lat_buffer != LAT_BUFFER
                         or args.escape_ms != ESCAPE_MS_DEFAULT
                         or args.cycle_iters
                         # the default margin 1.6620000000000004 is canonical (file d01.66);
                         # before 2026-11-26 it failed this test, so every default run aborted
                         or (args.d0 != DEFAULT_D0 and (float(f"{args.d0:.2f}") != args.d0
                                                       or f"{args.d0:.2f}" == f"{DEFAULT_D0:.2f}"))):
        ap.error("specify --out for partial or noncanonical replay settings")
    cfg = dict(pred=args.pred, agents=args.agents, d0=args.d0, lat_buffer=args.lat_buffer,
               planners=args.planners.split(","), escape_ms=args.escape_ms)
    if args.cycle_iters:                     # only when set: default outputs are unchanged
        cfg["cycle_iters"] = args.cycle_iters
    out = args.out or os.path.join(
        HERE, "nuplan_results", f"{args.pred}_{args.agents}_d0{args.d0:.2f}.json")
    dbs = sorted(glob.glob(os.path.join(DB_DIR, "*.db")))
    if not dbs:
        raise SystemExit(f"No replay databases found in {DB_DIR}; output unchanged")
    if args.logs:
        dbs = dbs[:args.logs]
    import multiprocessing as mp
    results, skipped = [], {}
    t_start = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
        for j, (rows, skip, name, loc) in enumerate(pool.imap_unordered(run_log, dbs)):
            results.extend(rows)
            for k, v in skip.items():
                skipped[k] = skipped.get(k, 0) + v
            print(f"[{j + 1}/{len(dbs)}] {name} ({loc}): {len(results)} windows, "
                  f"{time.time() - t_start:.0f} s", flush=True)
    results.sort(key=lambda r: (r["log"], r["t0"]))
    if not results and os.path.exists(out):
        raise SystemExit(f"No replay windows; refusing to overwrite {out}")
    summary = summarize(results, cfg["planners"])
    summary.update(skipped=skipped, config=cfg)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(dict(summary=summary, windows=results), f)
    print(json.dumps(summary, indent=1))


def summarize(results, names):
    from nuplan_analysis import fault_event_counts
    out = {"windows": len(results),
           "by_location": {loc: sum(r["location"] == loc for r in results)
                           for loc in sorted({r["location"] for r in results})},
           "lane_change_allowed": sum(r["allow_lc"] for r in results),
           "windows_with_virtual_stop": sum(r["virtual_stops"] > 0 for r in results)}
    for key in names:
        rs = [r[key] for r in results]
        lat = np.concatenate([r["lat_ms"] for r in rs]) if rs else np.empty(0)
        bk = np.concatenate([r["backstop"] for r in rs]).astype(bool) if rs else np.empty(0, bool)
        prog = [r["progress"] for r in rs if r["progress"] is not None]
        out[key] = dict(
            at_fault=sum(r["collided"] for r in rs),
            genuine_at_fault=sum(r["genuine"] for r in rs),
            at_fault_events=fault_event_counts(rs),
            rear_ended=sum(r["rear_ended"] for r in rs),
            windows_any_escape=sum(bool(r["levels"]) or r.get("hold_brake_cycles", 0) > 0
                                   or r.get("aeb_cycles", 0) > 0 for r in rs),
            level_windows={f"L{i}": sum(i in r["levels"] for r in rs) for i in range(1, 5)},
            lane_changes=sum(r["lane_changed"] for r in rs),
            progress_median=float(np.median(prog)) if prog else None,
            progress_p10=float(np.percentile(prog, 10)) if prog else None,
            v_rmse_median=float(np.median([r["v_rmse"] for r in rs])) if rs else None,
            max_jerk_median=float(np.median([r["max_jerk"] for r in rs])) if rs else None,
            latency_p50=float(np.percentile(lat, 50)) if lat.size else None,
            latency_p95=float(np.percentile(lat, 95)) if lat.size else None,
            latency_p99=float(np.percentile(lat, 99)) if lat.size else None,
            latency_max=float(lat.max()) if lat.size else None,
            backstop_cycle_frac=float(bk.mean()) if bk.size else None,
        )
    return out


if __name__ == "__main__":
    main()
