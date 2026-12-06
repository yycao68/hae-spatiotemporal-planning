"""PDM-Closed with HAE-Sync as an extra proposal and recovery layer (opt-in planner `hybrid_pdm_hae_planner`).

PDM-Closed (tuPlan Garage) proposes 15 trajectories each cycle (the route centreline and two lateral offsets, each with
five IDM speed targets), forward-simulates them through an LQR tracker and a kinematic bicycle model, scores them with a
replica of the nuPlan metrics and executes the best one. This planner adds the trajectory of a tuned HAE-Sync planner
(`HAENuPlanPlanner`, run in full every cycle: its own corridor, QP and four-level recovery ladder) to that proposal set
and scores it with the same scorer:

* PDM-Closed's best proposal is the default, executed exactly as PDM-Closed executes it (with its emergency brake);
* HAE-Sync's trajectory replaces it only if it ranks strictly higher on (product of the hard multipliers -- at-fault
  collision, drivable area, driving direction --, then the TTC metric), i.e. if it removes a problem that PDM-Closed's
  best proposal has; it is then executed as HAE-Sync's own trajectory, and HAE-Sync's ladder governs any braking.

On the mini development set, picking the better of the two planners per scenario would score about 2 points above
PDM-Closed (docs/nuplan.md); this planner is a cycle-by-cycle approximation of that choice by the scorer.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.pdm_closed_planner import PDMClosedPlanner
from tuplan_garage.planning.simulation.planner.pdm_planner.proposal.batch_idm_policy import BatchIDMPolicy
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex, WeightedMetricIndex

from .hae_nuplan_planner import HAENuPlanPlanner


def trajectory_state_array(ego, trajectory, sampling: TrajectorySampling) -> np.ndarray:
    """A trajectory as PDM's proposal state array: the current ego state, then `sampling.num_poses` states at
    `sampling.interval_length`, linearly interpolated from the trajectory's own samples (headings unwrapped; times
    past its end clamped to it), as InterpolatedTrajectory.get_state_at_time does."""
    samples = trajectory.get_sampled_trajectory()
    times = np.array([s.time_point.time_us for s in samples], float)
    rows = ego_states_to_state_array(samples)
    rows[:, StateIndex.HEADING] = np.unwrap(rows[:, StateIndex.HEADING])
    start, step = ego.time_point.time_us, sampling.interval_length * 1e6
    query = np.clip(start + step * np.arange(1, sampling.num_poses + 1), times[0], times[-1])
    out = np.empty((sampling.num_poses + 1, rows.shape[1]))
    out[0] = ego_states_to_state_array([ego])[0]
    for column in range(rows.shape[1]):
        out[1:, column] = np.interp(query, times, rows[:, column])
    heading = out[1:, StateIndex.HEADING]
    out[1:, StateIndex.HEADING] = np.arctan2(np.sin(heading), np.cos(heading))
    return out


def _rank(hard: np.ndarray, ttc: np.ndarray, index: int):
    return round(float(hard[index]), 6), round(float(ttc[index]), 6)


def prefer_hae(hard: np.ndarray, ttc: np.ndarray, pdm_best: int, hae: int) -> bool:
    """Whether HAE-Sync's proposal removes a problem of PDM-Closed's best: strictly higher (hard product, TTC)."""
    return _rank(hard, ttc, hae) > _rank(hard, ttc, pdm_best)


def hae_switch(hard: np.ndarray, ttc: np.ndarray, pdm_best: int, hae: int, streak: int, following: bool,
               persistence: int = 1, commit: bool = False):
    """(use HAE-Sync's trajectory, new streak). Persistence: strictly better on this many consecutive cycles before
    the first switch; commit: once followed, HAE-Sync's trajectory is kept while it ranks at least as high.
    The defaults are `prefer_hae` cycle by cycle."""
    a, b = _rank(hard, ttc, hae), _rank(hard, ttc, pdm_best)
    if commit and following:
        use = a >= b
        return use, (streak if use else 0)
    streak = streak + 1 if a > b else 0
    return streak >= persistence, streak


class HybridPDMHAEPlanner(PDMClosedPlanner):
    def __init__(self, trajectory_sampling: TrajectorySampling, proposal_sampling: TrajectorySampling,
                 idm_policies: BatchIDMPolicy, lateral_offsets: Optional[List[float]], map_radius: float,
                 hae: Optional[Dict[str, Any]] = None, hae_persistence: int = 1, hae_commit: bool = False):
        super().__init__(trajectory_sampling, proposal_sampling, idm_policies, lateral_offsets, map_radius)
        if isinstance(hae_persistence, bool) or not isinstance(hae_persistence, int) or hae_persistence < 1:
            raise ValueError('hae_persistence must be an integer >= 1')
        if not isinstance(hae_commit, bool):
            raise ValueError('hae_commit must be boolean')
        self._persistence, self._commit = hae_persistence, hae_commit
        self._streak, self._following = 0, False
        self._hae_config = dict(hae or {})
        self._hae = HAENuPlanPlanner(**self._hae_config)
        self.stats: Dict[str, Any] = {}

    def name(self) -> str:
        return 'HybridPDMHAEPlanner'

    def initialize(self, initialization: PlannerInitialization) -> None:
        super().initialize(initialization)
        self._hae.initialize(initialization)
        self._streak, self._following = 0, False
        self.stats = dict(cycles=0, hae_chosen=0, hae_errors=0, emergency_brakes=0, ms=[], hae_times=[])

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        started = time.perf_counter()
        try:
            self._hae_trajectory = self._hae.compute_planner_trajectory(current_input)
        except Exception as error:            # PDM-Closed alone this cycle
            self._hae_trajectory = None
            self.stats['hae_errors'] += 1
            self.stats.setdefault('first_hae_error', f'{type(error).__name__}: {error}')
        trajectory = super().compute_planner_trajectory(current_input)
        self.stats['cycles'] += 1
        self.stats['ms'].append((time.perf_counter() - started) * 1e3)
        return trajectory

    def _get_closed_loop_trajectory(self, current_input: PlannerInput):
        ego_state, observation = current_input.history.current_state
        self._observation.update(ego_state, observation, current_input.traffic_light_data, self._route_lane_dict)
        self._update_proposal_manager(ego_state)
        proposals = self._generator.generate_proposals(ego_state, self._observation, self._proposal_manager)
        n_pdm = len(proposals)
        if self._hae_trajectory is not None:
            # PDM's proposal arrays span its full trajectory sampling (the simulator reads the first proposal_sampling poses)
            hae_states = trajectory_state_array(ego_state, self._hae_trajectory,
                                                TrajectorySampling(num_poses=proposals.shape[1] - 1,
                                                                   interval_length=self._proposal_sampling.interval_length))
            proposals = np.concatenate([proposals, hae_states[None]], axis=0)
        simulated = self._simulator.simulate_proposals(proposals, ego_state)
        scores = self._scorer.score_proposals(simulated, ego_state, self._observation, self._centerline,
                                              self._route_lane_dict, self._drivable_area_map, self._map_api)
        pdm_best = int(np.argmax(scores[:n_pdm]))
        if len(proposals) > n_pdm:
            hard = self._scorer._multi_metrics.prod(axis=0)
            ttc = self._scorer._weighted_metrics[WeightedMetricIndex.TTC]
            use, self._streak = hae_switch(hard, ttc, pdm_best, n_pdm, self._streak, self._following,
                                           self._persistence, self._commit)
            self._following = use
            if use:
                self.stats['hae_chosen'] += 1
                self.stats['hae_times'].append(round(float(ego_state.time_point.time_s), 2))
                return self._hae_trajectory
        else:
            self._streak, self._following = 0, False
        # PDM-Closed's choice, with its emergency brake judged on that proposal
        chosen = np.full_like(scores, -np.inf)
        chosen[pdm_best] = scores[pdm_best]
        trajectory = self._emergency_brake.brake_if_emergency(ego_state, chosen, self._scorer)
        if trajectory is not None:
            self.stats['emergency_brakes'] += 1
            return trajectory
        return self._generator.generate_trajectory(pdm_best)
