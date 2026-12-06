"""HAE-Sync with metric-aware candidate selection (opt-in planner `scored_hae_planner`).

HAE plans in a point-mass S-L frame; the devkit then tracks the plan with an LQR controller on a kinematic bicycle, and
the official metrics judge the tracked vehicle. PDM-Closed chooses among its own candidates by simulating each one
through that tracker and scoring it with a replica of the metrics. This planner keeps HAE as the generator and the
recovery layer and adds that selection step:

* only in nominal cycles (QP status optimal, escape level 0, no AEB or brake intent, L1 inactive, ego speed >= 1 m/s);
* check: HAE's plan is converted to a devkit trajectory, forward-simulated with tuPlan Garage's PDMSimulator (LQR +
  kinematic bicycle, 4 s at 0.1 s) and scored with its PDMScorer. If it passes the hard multipliers (no at-fault
  collision, drivable area, driving direction) and has no TTC infraction, it is kept -- the cheap path of most cycles;
* search, only when the check flags a problem: alternatives of the same lane topology -- the nominal QP re-solved on a
  private solver with the lateral target shifted by `offsets` and the desired speed scaled by `fractions`, without the
  exact backstop and with HAE-Async's 500-iteration cap, so an alternative that does not converge is skipped -- are
  simulated and scored together with HAE's plan, and the best alternative replaces it only if it removes the problem:
  ranked by the product of the hard multipliers, then the TTC metric, then the total score (progress is normalized
  among the candidates scored together); HAE's plan wins every tie;
* persistence: the search starts only after HAE's plan has been flagged on `persistence` consecutive checks (default 2:
  a single flag from the 4 s constant-velocity forecast is often a false alarm), unless an alternative is already
  being followed;
* fast path: while an alternative is being followed and still removes the problem completely, it alone is solved and
  kept (the full search would keep it, see commitment);
* commitment (`commit`): among candidates that remove the problem equally well, the alternative chosen on the previous
  cycle is kept, so the plan does not hop between alternatives; a cycle whose HAE plan is not flagged, or a recovery
  cycle, ends the commitment;
* every recovery cycle (escape levels, AEB, brake hold, L1) is left exactly as HAE decides, and a failure in the
  selection step keeps HAE's plan.

The private solver never touches HAE's warm starts or ladder state. The planner's own map, centerline and observation
forecast are separate from the adapter's, so the base planner behaves as before.
"""
from __future__ import annotations

from time import perf_counter

import numpy as np
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from tuplan_garage.planning.simulation.planner.pdm_planner.observation.pdm_observation_utils import get_drivable_area_map
from tuplan_garage.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from tuplan_garage.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex, WeightedMetricIndex
from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath

from planner_variants import PlannerVariant
from .hae_nuplan_planner import HAENuPlanPlanner

PROPOSAL_SAMPLING = TrajectorySampling(num_poses=40, interval_length=0.1)   # PDM-Closed's proposal horizon
OFFSETS = (-0.75, -0.35, 0.35, 0.75)        # [m] lateral target shifts of the alternatives
FRACTIONS = (1.0, 0.8, 0.6)                 # desired-speed scales of the alternatives
SCORE_TIE = 1e-6
ALT_ITERS = 500                             # OSQP iteration cap of the alternatives (as HAE-Async's primary)
MIN_SPEED = 1.0                             # [m/s] below this HAE's plan is kept (as in the footprint trials)


def nominal_cycle(info, l1_active, speed):
    """Whether HAE's plan of this cycle is a nominal plan that the selection step may replace."""
    return (info.get('status') == 'optimal' and int(info.get('escape_level', 0)) == 0 and not info.get('aeb')
            and not info.get('brake_intent') and not l1_active and speed >= MIN_SPEED)


def flagged(hard, ttc):
    """Whether the scorer predicts a problem with a plan: a hard multiplier below 1 or a TTC infraction."""
    return hard < 1. - SCORE_TIE or ttc < 1. - SCORE_TIE


def choose(hard, ttc, scores, preferred=None):
    """Index of the candidate to execute. Candidates are ranked by (hard-multiplier product, TTC metric, score); an
    alternative replaces HAE's plan (index 0) only if it ranks higher on the first two, i.e. removes a problem, not
    merely scores a little higher. `preferred` (the alternative followed on the previous cycle) wins among candidates
    equal on the first two."""
    hard, ttc, scores = (np.asarray(x, float) for x in (hard, ttc, scores))
    if not (np.all(np.isfinite(hard)) and np.all(np.isfinite(ttc)) and np.all(np.isfinite(scores))):
        raise ValueError('non-finite candidate metric')
    rank = [(round(h, 6), round(t, 6), int(i == preferred), round(v, 6))
            for i, (h, t, v) in enumerate(zip(hard, ttc, scores))]
    best = max(range(len(rank)), key=lambda i: (rank[i], -i))
    return best if rank[best][:2] > rank[0][:2] else 0


class ScoredHAEPlanner(HAENuPlanPlanner):
    def __init__(self, offsets=OFFSETS, fractions=FRACTIONS, persistence=2, commit=True, **kwargs):
        variant = kwargs.setdefault('variant', PlannerVariant.HAE_SYNC.value)
        if PlannerVariant(variant) is not PlannerVariant.HAE_SYNC:
            raise ValueError('candidate scoring is implemented for HAE-Sync only')
        super().__init__(**kwargs)
        offsets, fractions = tuple(float(o) for o in offsets), tuple(float(f) for f in fractions)
        if not all(np.isfinite(o) and abs(o) <= 1.5 for o in offsets):
            raise ValueError(f'offsets must be finite and within 1.5 m, got {offsets}')
        if not fractions or not all(np.isfinite(f) and 0. < f <= 1. for f in fractions):
            raise ValueError(f'fractions must lie in (0, 1], got {fractions}')
        self._offsets, self._fractions = offsets, fractions
        if int(persistence) != persistence or not 1 <= int(persistence) <= 10 or not isinstance(commit, bool):
            raise ValueError('persistence is a number of checks in [1, 10] and commit is boolean')
        self._persistence, self._commit = int(persistence), commit

    def name(self) -> str:
        return 'ScoredHAEPlanner[hae]'

    def __getstate__(self):
        return {**super().__getstate__(), '_offsets': self._offsets, '_fractions': self._fractions,
                '_persistence': self._persistence, '_commit': self._commit}

    def initialize(self, initialization):
        super().initialize(initialization)
        self._score_observation = PDMObservation(PROPOSAL_SAMPLING, PROPOSAL_SAMPLING, self._map_radius)
        self._score_simulator = PDMSimulator(PROPOSAL_SAMPLING)
        self._scorer = PDMScorer(PROPOSAL_SAMPLING)
        self._score_centerline = None
        self._alternative = None
        self.stats['scoring'] = dict(checked=0, flagged=0, waited=0, switched=0, candidates=0, errors=0, ms=[], switches=[])
        self._flag_run, self._following = 0, None     # consecutive flagged checks; (fraction, offset) being followed

    def _build_frame(self, ego, current_input):
        super()._build_frame(ego, current_input)
        # the progress metric's centerline, from the starting lane as PDM-Closed builds it at the first iteration
        # (built at the first scored cycle instead, it would follow whatever lane the ego had reached by then)
        self._score_centerline = PDMPath(self._get_discrete_centerline(self._get_starting_lane(ego)))

    # ------------------------------------------------------------------ selection
    def _plan_view(self, current_input, view, X_lon, X_lat, t_now):
        lon, lat, info = super()._plan_view(current_input, view, X_lon, X_lat, t_now)
        if lon is None or not nominal_cycle(info, self._planner.l1_active, float(X_lon[1])):
            self._flag_run, self._following = 0, None      # HAE's recovery has taken over
            return lon, lat, info
        started = perf_counter()
        scoring = self.stats['scoring']
        try:
            lon, lat = self._select(current_input, view, X_lon, X_lat, t_now, lon, lat, info)
        except Exception as error:          # keep HAE's plan
            scoring['errors'] += 1
            scoring.setdefault('first_error', f'{type(error).__name__}: {error}')
        elapsed = (perf_counter() - started) * 1e3
        scoring['ms'].append(elapsed)
        info['latency_ms'] = info.get('latency_ms', 0.) + elapsed
        return lon, lat, info

    def _select(self, current_input, view, X_lon, X_lat, t_now, lon, lat, info):
        ego, observation = current_input.history.current_state
        self._score_observation.update(ego, observation, current_input.traffic_light_data, self._route_lane_dict)
        area = get_drivable_area_map(self._map_api, ego, self._map_radius)
        scoring = self.stats['scoring']
        scoring['checked'] += 1
        plans = [(None, None, lon, lat)]
        hard, ttc, scores = self._score(ego, plans, area)
        if not flagged(hard[0], ttc[0]):
            self._flag_run, self._following = 0, None
            return lon, lat
        scoring['flagged'] += 1
        self._flag_run += 1
        if self._flag_run < self._persistence and self._following is None:
            scoring['waited'] += 1
            return lon, lat
        if self._commit and self._following is not None:
            # fast path: the alternative being followed alone. If it removes the problem completely (no hard failure,
            # no TTC infraction), no candidate can rank strictly higher on those two criteria, so the full search
            # would keep it (commitment): skip the other alternatives. The hard and TTC metrics are per candidate.
            following = self._following
            kept = plans + list(self._candidates(view, X_lon, X_lat, t_now, info.get('homotopy'),
                                                 only=lambda f, o: (f, o) == following))
            if len(kept) == 2:
                k_hard, k_ttc, _ = self._score(ego, kept, area)
                if not flagged(k_hard[1], k_ttc[1]):
                    scoring['kept'] = scoring.get('kept', 0) + 1
                    return self._switch(kept, 1, k_hard, k_ttc, t_now)
            # otherwise the full search below solves it again (from another warm start); kept that way in the frozen
            # setting of the pre-registered test, since reusing this solution can change the plan slightly
        tic = perf_counter()
        plans += list(self._candidates(view, X_lon, X_lat, t_now, info.get('homotopy')))
        scoring.setdefault('solve_ms', []).append((perf_counter() - tic) * 1e3)
        if len(plans) == 1:
            self._following = None
            return lon, lat
        scoring['candidates'] += len(plans) - 1
        hard, ttc, scores = self._score(ego, plans, area)
        preferred = next((i for i, (f, o, _, _) in enumerate(plans) if i and (f, o) == self._following), None) \
            if self._commit else None
        best = choose(hard, ttc, scores, preferred)
        if best == 0:
            self._following = None
            return lon, lat
        return self._switch(plans, best, hard, ttc, t_now)

    def _switch(self, plans, best, hard, ttc, t_now):
        fraction, offset, best_lon, best_lat = plans[best]
        self._following = (fraction, offset)
        scoring = self.stats['scoring']
        scoring['switched'] += 1
        scoring['switches'].append(dict(t=float(t_now), fraction=fraction, offset_m=offset,
                                        hard=float(hard[best]), ttc=float(ttc[best]),
                                        hae_hard=float(hard[0]), hae_ttc=float(ttc[0])))
        return best_lon, best_lat

    def _score(self, ego, plans, area):
        """(hard-multiplier product, TTC metric, total score) of each plan, from one PDMScorer call."""
        tic = perf_counter()
        states = np.stack([self._state_array(ego, p_lon, p_lat) for _, _, p_lon, p_lat in plans])
        toc = perf_counter()
        simulated = self._score_simulator.simulate_proposals(states, ego)
        tac = perf_counter()
        scores = self._scorer.score_proposals(simulated, ego, self._score_observation, self._score_centerline,
                                              self._route_lane_dict, area, self._map_api)
        timing = self.stats['scoring'].setdefault('score_ms', {})
        timing.setdefault(len(plans), []).append(((toc - tic) * 1e3, (tac - toc) * 1e3, (perf_counter() - tac) * 1e3))
        hard = self._scorer._multi_metrics.prod(axis=0)
        ttc = self._scorer._weighted_metrics[WeightedMetricIndex.TTC]
        return np.asarray(hard, float), np.asarray(ttc, float), np.asarray(scores, float)

    def _candidates(self, view, X_lon, X_lat, t_now, homotopy, only=None):
        """Alternatives of HAE's lane topology from the nominal QP on a private solver: (fraction, offset, lon, lat).

        The private planner is the adapter's own nominal class with the same limits (`_planner_class`), so the
        alternatives see the same comfort bounds, braking bound and per-cycle caps (turn limit, lateral shift, road
        and safe rows: `set_centripetal` puts them on its comfort QP) as HAE's nominal plan."""
        from coupled_planner import set_centripetal, solve_footprint_consistent
        from scenarios import homotopy_builders, reach_max
        from .hae_nuplan_planner import _planner_class
        if homotopy is None:
            return
        if self._alternative is None:
            self._alternative = _planner_class(PlannerVariant.NO_HAE.value, self._qp_limits)(self._model)
            nominal = getattr(self._alternative, 'qp_comfort', self._alternative.qp)
            if hasattr(nominal, 'set_max_iter'):  # private solver: an alternative that does not converge is skipped
                nominal.set_max_iter(ALT_ITERS)   # direct OSQP backend
            else:
                nominal.osqp_max_iter = ALT_ITERS  # CVXPY backend (as HAE-Async's primary)
        set_centripetal(self._alternative, view, X_lon)
        qp = getattr(self._alternative, 'qp_comfort', self._alternative.qp)
        a_min = (self._qp_limits or {}).get('a_min')
        floor = {} if a_min is None else {'amin': a_min}
        entry = np.r_[X_lon, X_lat]
        for lane, build in homotopy_builders(view, X_lon[0], t_now, self._model, ego_l=X_lat[0],
                                             rear=(X_lat[0], reach_max(X_lon, self._model))):
            if build(None).name != homotopy:
                continue
            for fraction in self._fractions:
                for offset in (0.,) + self._offsets:
                    if fraction == 1. and offset == 0.:
                        continue                    # HAE's own plan is candidate 0
                    if only is not None and not only(fraction, offset):
                        continue
                    _, states, status = solve_footprint_consistent(qp, build, entry, lane + offset,
                                                                   fraction * view.desired_speed, backstop=False, **floor)
                    if states is not None and status == 'optimal' and np.isfinite(states).all():
                        yield fraction, offset, states[:3, 1:].T.copy(), states[3:, 1:].T.copy()
            return

    def _state_array(self, ego, lon, lat):
        """A plan as PDM's state array over the proposal horizon, starting at the current ego state.

        The trajectory's own samples are converted once and every column is interpolated linearly to the 0.1 s
        proposal times (headings unwrapped first), as InterpolatedTrajectory does sample by sample; this replaces 40
        get_state_at_time calls per plan (`_state_array_reference`, kept for the test)."""
        trajectory = self._to_trajectory(ego, lon, lat)
        samples = trajectory.get_sampled_trajectory()
        times = np.array([state.time_point.time_us for state in samples], float)
        rows = ego_states_to_state_array(samples)
        rows[:, StateIndex.HEADING] = np.unwrap(rows[:, StateIndex.HEADING])
        start, step = ego.time_point.time_us, PROPOSAL_SAMPLING.interval_length * 1e6
        query = np.minimum(start + step * np.arange(1, PROPOSAL_SAMPLING.num_poses + 1), times[-1])
        out = np.empty((PROPOSAL_SAMPLING.num_poses + 1, rows.shape[1]))
        out[0] = ego_states_to_state_array([ego])[0]
        for column in range(rows.shape[1]):
            out[1:, column] = np.interp(query, times, rows[:, column])
        heading = out[1:, StateIndex.HEADING]
        out[1:, StateIndex.HEADING] = np.arctan2(np.sin(heading), np.cos(heading))
        return out

    def _state_array_reference(self, ego, lon, lat):
        """The direct form of `_state_array`: get_state_at_time at every proposal time."""
        trajectory = self._to_trajectory(ego, lon, lat)
        start, end = ego.time_point.time_us, trajectory.end_time.time_us
        step = int(PROPOSAL_SAMPLING.interval_length * 1e6)
        states = [ego] + [trajectory.get_state_at_time(TimePoint(min(start + k * step, end)))
                          for k in range(1, PROPOSAL_SAMPLING.num_poses + 1)]
        return ego_states_to_state_array(states)
