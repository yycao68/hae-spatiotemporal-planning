"""Lateral road rows of the coupled QP from the map's drivable area.

The QP bounds the ego centre laterally by fixed rows (coupled_planner.LAT_ROAD_LO/HI, set
for 3.5 m lanes). Here each row comes from the footprint-covered part of the drivable
surface (lane, lane-connector and drivable-area polygons, as nuplan_official.road_departure_audit
builds it) around the reference line, evaluated at fixed stations and cached per reference.
The map only tightens: a row never goes beyond the fixed one, because the planner models no
traffic outside its own and the adjacent lane.
"""
import numpy as np
import shapely

from coupled_planner import LAT_ROAD_HI, LAT_ROAD_LO

STATION_STEP = 2.0        # m between evaluated stations
OFFSET_GRID = 0.1         # m between candidate centre offsets
BODY_MARGIN = 0.18        # m, as static_bypass
ROT_ALLOW = 0.04          # rad of heading error allowed on top of the reference heading
MIN_WIDTH = 0.3           # m: a narrower interval keeps the fixed row at that step
HORIZON_CAP = 120.0       # m of look-ahead evaluated
A_UP, A_DOWN, V_CAP = 3.0, 5.0, 33.33


def footprint_polygons(points, normals, headings, offsets, half_length, half_width):
    """(n, m) oriented rectangles centred at points[i] + offsets[j] * normals[i], body heading headings[i]."""
    centers = points[:, None, :] + offsets[None, :, None] * normals[:, None, :]
    forward = np.column_stack([np.cos(headings), np.sin(headings)])[:, None, :]
    left = np.column_stack([-np.sin(headings), np.cos(headings)])[:, None, :]
    corners = np.stack([centers + sa * half_length * forward + sb * half_width * left
                        for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))], axis=2)
    return shapely.polygons(corners)


def free_intervals(surface, points, normals, headings, offsets, half_length, half_width):
    """Per station the (lo, hi) of the contiguous offsets around 0 whose rectangle the surface covers;
    (nan, nan) where offset 0 itself is not covered (the reference leaves the map there)."""
    covered = shapely.covers(surface, footprint_polygons(points, normals, headings, offsets, half_length, half_width))
    zero = int(np.argmin(np.abs(offsets)))
    up = np.cumprod(covered[:, zero:], axis=1).sum(axis=1)
    down = np.cumprod(covered[:, zero::-1], axis=1).sum(axis=1)
    hi = offsets[np.minimum(zero + up - 1, len(offsets) - 1)]
    lo = offsets[np.maximum(zero - down + 1, 0)]
    unknown = ~covered[:, zero]
    return np.where(unknown, np.nan, lo), np.where(unknown, np.nan, hi)


def station_frames(ref, sgn, kappa, indices, rear_to_center):
    """Reference points, planner-side normals and body headings (tangent minus the rear-axle slip) of stations indices * STATION_STEP."""
    at = np.clip(np.searchsorted(ref.s, indices * STATION_STEP), 0, len(ref.s) - 1)
    points, tangents = ref.P[at], ref.T[at]
    normals = sgn * np.column_stack([-tangents[:, 1], tangents[:, 0]])
    slip = np.arcsin(np.clip(rear_to_center * kappa[at], -0.5, 0.5))
    return points, normals, np.arctan2(tangents[:, 1], tangents[:, 0]) - slip


def by_tile(tiles, points):
    """Yield (indices, surface) per 64 m map tile for the points that lie well inside the tile's known crop."""
    keys = np.floor(points / 64.).astype(int)
    for key in {tuple(k) for k in keys}:
        pick = np.flatnonzero((keys == key).all(axis=1))
        _, surface = tiles.tile(key)
        near = np.abs(points[pick] - np.array([64. * (key[0] + .5), 64. * (key[1] + .5)])).max(axis=1) < 50.
        if near.any():
            yield pick[near], surface


def reach_stations(s0, v0, dt, n):
    """(lo, hi) station the ego centre can occupy at predicted steps 1..n."""
    t = dt * np.arange(1, n + 1)
    v0 = max(0.0, float(v0))
    hi = s0 + np.minimum(v0 * t + 0.5 * A_UP * t ** 2, V_CAP * t)
    stop = v0 / A_DOWN
    lo = s0 + np.where(t < stop, v0 * t - 0.5 * A_DOWN * t ** 2, 0.5 * v0 * stop)
    return lo, hi


class DrivableRows:
    """Cached station intervals of one map; rows() gives the (lo, hi) lateral rows for a QP solve."""

    def __init__(self, tiles, *, length, width, rear_to_center, margin=None):
        self.tiles = tiles
        self.rear_to_center = rear_to_center
        pad = BODY_MARGIN + 0.5 * np.hypot(length, width) * ROT_ALLOW if margin is None else margin
        self.half_length, self.half_width = 0.5 * length + pad, 0.5 * width + pad
        self.offsets = np.round(np.arange(LAT_ROAD_LO - 0.3, LAT_ROAD_HI + 0.3 + 1e-9, OFFSET_GRID), 6)
        self.cache = {}
        self.cached_ref, self.cached_sgn = None, None

    def _compute(self, ref, sgn, kappa, indices):
        points, normals, headings = station_frames(ref, sgn, kappa, indices, self.rear_to_center)
        lo = np.full(len(indices), np.nan)
        hi = np.full(len(indices), np.nan)
        for pick, surface in by_tile(self.tiles, points):
            lo[pick], hi[pick] = free_intervals(surface, points[pick], normals[pick], headings[pick], self.offsets,
                                                self.half_length, self.half_width)
        return lo, hi

    def rows(self, ref, sgn, kappa, X0_lon, model):
        if ref is not self.cached_ref or sgn != self.cached_sgn:
            self.cache.clear()
            self.cached_ref, self.cached_sgn = ref, sgn
        s0, v0 = float(X0_lon[0]), float(X0_lon[1])
        lo_reach, hi_reach = reach_stations(s0, v0, model.dt, model.N)
        first = max(int(np.floor(lo_reach.min() / STATION_STEP)), int(np.ceil(ref.s[0] / STATION_STEP)))
        last = min(int(np.ceil(min(hi_reach.max(), s0 + HORIZON_CAP) / STATION_STEP)), int(np.floor(ref.s[-1] / STATION_STEP)))
        if last < first:
            return None
        need = [j for j in range(first, last + 1) if j not in self.cache]
        if need:
            lo, hi = self._compute(ref, sgn, kappa, np.array(need))
            self.cache.update({j: (a, b) for j, a, b in zip(need, lo, hi)})
        grid = np.arange(first, last + 1)
        lo_all = np.array([self.cache[j][0] for j in grid])
        hi_all = np.array([self.cache[j][1] for j in grid])
        lo_rows = np.full(model.N, LAT_ROAD_LO)
        hi_rows = np.full(model.N, LAT_ROAD_HI)
        for k in range(model.N):
            a = max(0, int(np.floor(lo_reach[k] / STATION_STEP)) - first)
            b = min(len(grid) - 1, int(np.ceil(hi_reach[k] / STATION_STEP)) - first)
            if b < a:
                continue
            lo_k, hi_k = lo_all[a:b + 1], hi_all[a:b + 1]
            if np.isnan(lo_k).any():                 # part of the reach is off the map: keep the fixed row
                continue
            lo_k, hi_k = max(LAT_ROAD_LO, lo_k.max()), min(LAT_ROAD_HI, hi_k.min())
            if hi_k - lo_k >= MIN_WIDTH:
                lo_rows[k], hi_rows[k] = lo_k, hi_k
        return lo_rows, hi_rows


SHIFT_MAX = 1.0           # m: largest shift of the own-lane target (PDM-Closed's lateral alternatives are +-1 m)
SHIFT_TRACKING = 0.25     # m of tracking error the shifted footprint must clear beyond the body margin
SHIFT_SMOOTH = 3.0        # m half-width of the moving average that spreads a shift along the route
HEADING_ZONE = 30.0       # m ahead of the ego over which a heading-error margin applies (the error is corrected within it)
HEADING_FALLBACK_CAP = 0.3  # m: most of the heading margin kept when the tracking allowance cannot fit (a larger one swerves the ego)
HEADING_BUCKET = 0.1      # m: extra margins are cached in buckets of this size


def nearest_covered(covered, offsets):
    """Per row the covered offset closest to 0 (the lane centre); 0 where offset 0 is covered or nothing is."""
    zero = int(np.argmin(np.abs(offsets)))
    distance = np.where(covered, np.abs(offsets)[None, :], np.inf)
    best = offsets[np.argmin(distance, axis=1)]
    return np.where(covered[:, zero] | ~covered.any(axis=1), 0.0, best)


class LateralShift:
    """Own-lane target offsets from the map: where the tracked footprint on the lane centre would come within the
    body margin plus a tracking allowance of the drivable-surface boundary, the target moves to the nearest offset (at most
    SHIFT_MAX) whose footprint is covered; if none clears the tracking allowance, the nearest that clears the body margin
    plus the heading margin `extra` (at most HEADING_FALLBACK_CAP; the tracking allowance is the part dropped first), and only
    then the body margin alone.
    Elsewhere the target stays on the centre line."""

    def __init__(self, tiles, *, length, width, rear_to_center, tracking=SHIFT_TRACKING):
        self.tiles, self.rear_to_center = tiles, rear_to_center
        body = BODY_MARGIN + 0.5 * np.hypot(length, width) * ROT_ALLOW
        self.length, self.width, self.body, self.tracking = length, width, body, tracking
        self.offsets = np.round(np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, OFFSET_GRID), 6)
        self.cache, self.cached_ref, self.cached_sgn = {}, None, None

    def _compute(self, ref, sgn, kappa, indices, extra=0.0):
        """Per station index the offset closest to the lane centre whose footprint (strict: body + tracking + extra margin;
        else body + min(extra, cap); else body only) the drivable surface covers."""
        points, normals, headings = station_frames(ref, sgn, kappa, indices, self.rear_to_center)
        half = [(0.5 * self.length + self.body + margin, 0.5 * self.width + self.body + margin) for margin in (self.tracking + extra, min(extra, HEADING_FALLBACK_CAP), 0.0)]
        covered = np.zeros((3, len(indices), len(self.offsets)), bool)
        for pick, surface in by_tile(self.tiles, points):
            for level, (half_length, half_width) in enumerate(half):
                covered[level, pick] = shapely.covers(surface, footprint_polygons(points[pick], normals[pick], headings[pick],
                                                                                  self.offsets, half_length, half_width))
        strict, heading, body = (nearest_covered(c, self.offsets) for c in covered)
        return np.where(covered[0].any(axis=1), strict, np.where(covered[1].any(axis=1), heading, body))

    def offsets_for(self, ref, sgn, kappa, X0_lon, model, extra=0.0):
        """(N,) target offsets at the constant-speed stations of predicted steps 1..N (planner convention). extra: further
        margin [m] kept clear within HEADING_ZONE of the ego (the body's lateral extent from its heading error)."""
        if ref is not self.cached_ref or sgn != self.cached_sgn:
            self.cache.clear()
            self.cached_ref, self.cached_sgn = ref, sgn
        s0, v0 = float(X0_lon[0]), max(0.0, float(X0_lon[1]))
        stations = s0 + v0 * model.dt * np.arange(1, model.N + 1)
        pad = int(np.ceil(SHIFT_SMOOTH / STATION_STEP)) + 1
        first = max(int(np.floor(s0 / STATION_STEP)) - pad, int(np.ceil(ref.s[0] / STATION_STEP)))
        last = min(int(np.ceil(min(stations[-1], s0 + HORIZON_CAP) / STATION_STEP)) + pad, int(np.floor(ref.s[-1] / STATION_STEP)))
        if last < first:
            return np.zeros(model.N)
        grid = np.arange(first, last + 1)
        bucket = round(max(0.0, float(extra)) / HEADING_BUCKET) * HEADING_BUCKET
        keys = [(int(j), bucket if j * STATION_STEP <= s0 + HEADING_ZONE else 0.0) for j in grid]
        for margin in {k[1] for k in keys if k not in self.cache}:
            need = [k[0] for k in keys if k[1] == margin and k not in self.cache]
            self.cache.update(zip(((j, margin) for j in need), self._compute(ref, sgn, kappa, np.array(need), margin)))
        values = np.array([self.cache[k] for k in keys])
        width = int(np.ceil(SHIFT_SMOOTH / STATION_STEP))
        smooth = np.convolve(np.pad(values, width, mode='edge'), np.ones(2 * width + 1) / (2 * width + 1), 'valid')
        return np.interp(stations, grid * STATION_STEP, smooth)
