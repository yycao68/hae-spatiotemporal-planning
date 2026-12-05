"""Simulation-only A/B: warn, or suppress stitching once after a front-corner warning."""

from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .front_corner_warning import ALIGN_TOL_US, LONG_HORIZONS_US, MapTiles, forecasts_at_callback, front_xy
from .hae_nuplan_planner import DT_PLAN, HAENuPlanPlanner
from planner_variants import PlannerVariant

THRESHOLD_M = .30


class CornerResetPlanner(HAENuPlanPlanner):
    def __init__(self, mode, tracker, motion_model):
        if mode not in ('warn', 'reset'):
            raise ValueError(f'Unsupported corner intervention: {mode}')
        super().__init__(variant=PlannerVariant.HAE_SYNC)
        self._corner_mode = mode
        self._forecast_tracker = tracker
        self._forecast_model = motion_model

    def __getstate__(self):
        return {**super().__getstate__(), '_corner_mode': self._corner_mode,
                '_forecast_tracker': self._forecast_tracker, '_forecast_model': self._forecast_model}

    def initialize(self, initialization):
        super().initialize(initialization)
        self._tiles = MapTiles(self._map_api)
        self._last_warning_us = None
        self.stats['corner_trial'] = dict(mode=self._corner_mode, callbacks=0, warnings=[], decisions=[])

    def _warning_masks(self, ego, trajectory, iteration):
        forecast = forecasts_at_callback(SimpleNamespace(ego_state=ego, trajectory=trajectory, iteration=iteration),
                                         self._forecast_model, tracker=self._forecast_tracker)
        corners = np.array([front_xy(forecast[horizon]['actuator']) for horizon in LONG_HORIZONS_US])
        tile = (int(ego.center.x // 64.), int(ego.center.y // 64.))
        return self._tiles.masks(tile, corners, THRESHOLD_M)

    def compute_planner_trajectory(self, current_input):
        started = perf_counter()
        previous_cycles = self.stats['cycles']
        trajectory = super().compute_planner_trajectory(current_input)
        ego, _ = current_input.history.current_state
        masks = self._warning_masks(ego, trajectory, current_input.iteration)
        trial = self.stats['corner_trial']
        trial['callbacks'] += 1
        if np.any(masks):
            self._last_warning_us = ego.time_us
            trial['warnings'].append(dict(issue_us=ego.time_us, masks=masks.tolist()))
        key = 'callback_replan_ms' if self.stats['cycles'] != previous_cycles else 'callback_cached_ms'
        self.stats[key][-1] = (perf_counter() - started) * 1e3
        return trajectory

    def _stitch(self, t_now, X_lon, X_lat):
        lon, lat, stitched = super()._stitch(t_now, X_lon, X_lat)
        warning_us, self._last_warning_us = self._last_warning_us, None
        if warning_us is None:
            return lon, lat, stitched
        stamp = self._t0_us + round(t_now * 1e6)
        age_us = stamp - warning_us
        eligible = bool(stitched and 0 < age_us <= round(DT_PLAN * 1e6) + ALIGN_TOL_US)
        reset = eligible and self._corner_mode == 'reset'
        different = eligible and (not np.allclose(lon[1:], X_lon[1:], rtol=0., atol=1e-8)
                      or not np.allclose(lat[1:], X_lat[1:], rtol=0., atol=1e-8))
        self.stats['corner_trial']['decisions'].append(dict(time_us=stamp, warning_us=warning_us,
                age_us=age_us, eligible=eligible, reset=reset, different_derivatives=different))
        return (X_lon, X_lat, False) if reset else (lon, lat, stitched)