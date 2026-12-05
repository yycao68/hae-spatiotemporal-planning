"""Unit tests of the core building blocks that the contract / regression suites do
not exercise directly: lane geometry, scenario perturbation, corridor bounds, the
shared-budget brake and its pieces, the async triggers and hysteresis, the SSC
corridor, the QP backends' agreement, reachability and the replay helpers.

Run:  python3 -m unittest test_units
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import common
import scenarios as S
from common import TripleIntegrator, collision, LON_MARGIN, LAT_HALF, budget_norm, budget_room
from scenarios import (EGO_LANE, ADJ_LANE, Obstacle, Scenario, build_homotopy, corridor_lane,
                       lane_clear_dist, lateral_overlap, nearest_lane, reach_max, _in_lane, _pert)

np.seterr(all="ignore")
MODEL = TripleIntegrator(N=40, dt=0.2)


def preserve_replay_globals(test):
    """nuplan_replay._init / set_margin rescale module globals (the margin in four
    modules, the ego half-width and lane buffer, the async escape model); restore
    them after the test so later tests do not run with nuPlan geometry (the
    combined run was order-dependent)."""
    import common, scenarios, coupled_planner, ssc_planner
    from async_coupled_planner import CoupledAsyncHAE
    saved = [(m, "LON_MARGIN", m.LON_MARGIN) for m in (common, scenarios, coupled_planner, ssc_planner)]
    saved += [(scenarios, "EGO_HALF_W", scenarios.EGO_HALF_W), (scenarios, "LAT_BUFFER", scenarios.LAT_BUFFER),
              (CoupledAsyncHAE, "ESCAPE_MS", CoupledAsyncHAE.ESCAPE_MS)]
    test.addCleanup(lambda: [setattr(obj, name, value) for obj, name, value in saved])


def scene(obstacles, allow_lc=False, v=16.7):
    return Scenario("unit", 0.0, v, list(obstacles), allow_lc)


class LaneGeometry(unittest.TestCase):
    def test_nearest_lane_and_midpoint_tie(self):
        self.assertEqual(nearest_lane(0.4), EGO_LANE)
        self.assertEqual(nearest_lane(-3.0), ADJ_LANE)
        self.assertEqual(nearest_lane(ADJ_LANE / 2), EGO_LANE)       # tie -> ego lane

    def test_in_lane_threshold_equals_lane_clear_dist(self):
        d = lane_clear_dist()
        self.assertTrue(_in_lane(d - 1e-6, 0.0))
        self.assertFalse(_in_lane(d + 1e-6, 0.0))
        self.assertAlmostEqual(lane_clear_dist(0.5), S.EGO_HALF_W + 0.5 + S.LAT_BUFFER)

    def test_corridor_lane_keeps_left_lane_only_while_overlapping(self):
        self.assertEqual(corridor_lane(-0.5, ADJ_LANE), EGO_LANE)     # still overlaps ego lane
        self.assertEqual(corridor_lane(ADJ_LANE, ADJ_LANE), ADJ_LANE)  # fully across
        self.assertEqual(corridor_lane(0.0, EGO_LANE), ADJ_LANE if abs(ADJ_LANE) < lane_clear_dist()
                         else EGO_LANE)

    def test_lateral_overlap_uses_true_widths_without_buffer(self):
        ob = SimpleNamespace()
        self.assertTrue(lateral_overlap(ob, 1.99, 0.0))
        self.assertFalse(lateral_overlap(ob, 2.0, 0.0))
        self.assertTrue(lateral_overlap(SimpleNamespace(half_w=2.0), 2.9, 0.0))

    def test_hold_width_matches_synthetic_collision_box(self):
        self.assertEqual(common.hold_width(SimpleNamespace()), LAT_HALF)
        self.assertEqual(common.hold_width(SimpleNamespace(half_w=0.5)), S.EGO_HALF_W + 0.5)

    def test_collision_is_symmetric_and_strict(self):
        self.assertTrue(collision(0., 0., 4.49, 1.99))
        self.assertFalse(collision(0., 0., 4.5, 0.))
        self.assertFalse(collision(0., 0., 0., 2.0))
        self.assertEqual(collision(1., 2., 3., 2.5), collision(3., 2.5, 1., 2.))


class ScenarioPerturbation(unittest.TestCase):
    def test_pert_is_multiplicative_within_bounds(self):
        rng = np.random.default_rng(0)
        f = _pert(rng, 0.2)
        draws = np.array([f() for _ in range(2000)])
        self.assertTrue(np.all((draws >= 0.8) & (draws <= 1.2)))
        self.assertGreater(draws.std(), 0.05)
        self.assertEqual(_pert(None, 0.2)(), 1.0)
        self.assertEqual(_pert(np.random.default_rng(0), 0.0)(), 1.0)

    def test_scenario_b_parameters_stay_within_twenty_percent(self):
        nominal = S.make_scenario_B().obstacles[0]
        for seed in range(20):
            ob = S.make_scenario_B(rng=np.random.default_rng(seed), noise=0.2).obstacles[0]
            for name in ("s0", "v", "t_cut"):
                ratio = getattr(ob, name) / getattr(nominal, name)
                self.assertTrue(0.8 - 1e-12 <= ratio <= 1.2 + 1e-12, (seed, name, ratio))


class CorridorBounds(unittest.TestCase):
    def test_leader_sets_upper_bound_with_margin(self):
        lead = Obstacle(s0=30., v=10., lane0=EGO_LANE)
        h = build_homotopy(scene([lead]), 0., 0., EGO_LANE, MODEL)
        for k in range(MODEL.N):
            s_o = lead.state((k + 1) * MODEL.dt)[0]
            self.assertAlmostEqual(h.s_ub[k], s_o - LON_MARGIN)
        self.assertTrue(np.all(h.s_lb < -1e3))

    def test_other_lane_obstacle_does_not_bound_stay_candidate(self):
        h = build_homotopy(scene([Obstacle(s0=10., v=5., lane0=ADJ_LANE)]), 0., 0., EGO_LANE, MODEL,
                           current_lane=EGO_LANE, ego_l=0.)
        self.assertTrue(np.all(h.s_ub > 1e3))

    def test_follower_sets_lower_bound_capped_by_reachability(self):
        follower = Obstacle(s0=-20., v=25., lane0=EGO_LANE)
        x_lon = np.array([0., 16.7, 0.])
        rear = (0.0, reach_max(x_lon, MODEL))
        h = build_homotopy(scene([follower]), 0., 0., EGO_LANE, MODEL, rear=rear, ego_l=0.)
        lb_raw = np.array([follower.state((k + 1) * MODEL.dt)[0] + LON_MARGIN for k in range(MODEL.N)])
        np.testing.assert_allclose(h.s_lb, np.minimum(lb_raw, rear[1]))

    def test_swept_corridor_is_a_static_wall(self):
        lead = Obstacle(s0=30., v=10., lane0=EGO_LANE)
        h = build_homotopy(scene([lead]), 0., 0., EGO_LANE, MODEL, swept=True)
        self.assertTrue(np.allclose(h.s_ub, h.s_ub[0]))
        self.assertAlmostEqual(h.s_ub[0], lead.state(MODEL.dt)[0] - LON_MARGIN)   # step 1 = t 0.2 s

    def test_swept_follower_stays_behind_the_ego(self):
        follower = Obstacle(s0=-10., v=15., lane0=EGO_LANE)
        h = build_homotopy(scene([follower]), 0., 0., EGO_LANE, MODEL, swept=True)
        self.assertTrue(np.allclose(h.s_lb, h.s_lb[0]))
        self.assertLess(h.s_lb[0], 0.)                                 # not a wall ahead
        self.assertAlmostEqual(h.s_lb[0], follower.state(MODEL.dt)[0] + LON_MARGIN)

    def test_alongside_uses_the_true_vehicle_lengths(self):
        import nuplan_replay as replay
        car = replay.Predicted(4.7, 10., 0., -2.4, 0., 4.5, 0., W=2.)     # 4.7 m ahead, beside
        self.assertTrue(S.alongside_at(car, 0., 0., 0.))                  # overlaps the 5.18 m ego
        far = replay.Predicted(5.0, 10., 0., -2.4, 0., 4.5, 0., W=2.)
        self.assertFalse(S.alongside_at(far, 0., 0., 0.))                 # clear of it (> 4.84 m)
        synthetic = Obstacle(s0=4.6, v=10., lane0=-2.2)
        self.assertFalse(S.alongside_at(synthetic, 0., 0., 0.))           # synthetic 4.5 m unchanged

    def test_alongside_rule_is_symmetric_about_the_ego(self):
        x_lon = np.array([0., 10., 0.])
        rear = (0., reach_max(x_lon, MODEL))
        for s0 in (.5, -.5):                                              # just ahead / just behind
            beside = Obstacle(s0=s0, v=10., lane0=-2.2)                   # in the buffer, no overlap
            h = build_homotopy(scene([beside], v=10.), 0., 0., EGO_LANE, MODEL, ego_l=0., rear=rear)
            self.assertTrue(np.all(h.s_ub > 1e3), s0)
            self.assertTrue(np.all(h.s_lb < -1e3), s0)                    # no full-throttle bound
        from ssc_planner import SSCPlanner
        lo, hi, _, _ = SSCPlanner(MODEL)._corridor(scene([Obstacle(s0=-.5, v=10., lane0=-2.2)], v=10.),
                                                   x_lon, 0., 0., EGO_LANE)
        self.assertLess(max(lo), 0.)

    def test_alongside_obstacle_does_not_bound_but_merging_one_does(self):
        alongside = Obstacle(s0=1., v=16.7, lane0=-2.2)                  # beside, inside the buffer
        h = build_homotopy(scene([alongside]), 0., 0., EGO_LANE, MODEL, ego_l=0.)
        self.assertTrue(np.all(h.s_ub > 1e3))
        merging = Obstacle(s0=1., v=16.7, lane0=-2.2, t_cut=0.4, lane1=EGO_LANE)
        h = build_homotopy(scene([merging]), 0., 0., EGO_LANE, MODEL, ego_l=0.)
        self.assertLess(h.s_ub.min(), 1e3)

    def test_reach_max_is_an_upper_bound_of_feasible_motion(self):
        # upper bound of the motions within the TIGHTENED envelope reach_max models
        # (ceiling 3 - SOLVE_MARGIN, budget less the steering cap)
        from coupled_planner import SOLVE_MARGIN, A_BUDGET, steering_caps
        a_cap = min(3.0 - SOLVE_MARGIN, float(budget_room(steering_caps(np.zeros(6), 0., 8.)[0], A_BUDGET - SOLVE_MARGIN)))
        x = np.array([0., 10., -2.])
        reach = reach_max(x, MODEL, backoff=0.0)
        for jerks in (np.full(40, 5.), np.zeros(40), np.full(40, -5.)):
            traj = MODEL.propagate(x, jerks)
            inside = np.maximum.accumulate(traj[:, 2]) <= a_cap
            self.assertTrue(np.all(traj[inside, 0] <= reach[inside] + 1e-9))


class BrakeComponents(unittest.TestCase):
    def test_every_planner_shares_one_emergency_authority(self):
        import coupled_planner, planners
        self.assertIs(coupled_planner.A_EMERGENCY, planners.A_EMERGENCY)
        self.assertEqual(planners.A_EMERGENCY, -8.)
        self.assertEqual(planners.brake_primitive.__defaults__[0], -8.)    # the decoupled AEB's default

    def test_budget_brake_keeps_budget_and_never_reverses(self):
        from coupled_planner import _budget_brake
        a_lat = np.r_[np.linspace(-1.6, -3., 4), np.linspace(-3., 0., 4), np.zeros(32)]
        lon = _budget_brake(MODEL, np.array([0., 12., 0.]), a_lat)
        self.assertTrue(np.all(budget_norm(lon[:, 2], a_lat) <= 8. + 1e-9))
        self.assertTrue(np.all(np.diff(lon[:, 0]) >= -1e-12))
        self.assertTrue(np.all(lon[:, 1] >= 0.))
        self.assertEqual(lon[-1, 1], 0.)
        moving = np.r_[True, lon[:-1, 1] > 0.] & (lon[:, 1] > 0.)    # the stop step resets a to 0
        steps = np.abs(np.diff(np.r_[0., lon[:, 2]]))[moving]
        self.assertTrue(np.all(steps <= 8. * MODEL.dt + 1e-9))

    def test_budget_brake_rejects_entry_over_budget(self):
        from coupled_planner import _budget_brake
        # entry -8 with a_l = -4.5: one step of jerk (1.6) cannot bring the pair inside the octagon
        self.assertIsNone(_budget_brake(MODEL, np.array([0., 12., -8.]), np.full(40, -4.5)))

    def test_lateral_stop_ramps_end_at_rest_within_limits(self):
        from planners import lateral_stop_ramps
        initial = np.array([1., 1.2, 0.5])
        ramps = list(lateral_stop_ramps(MODEL, initial, 3.0, 8.0))
        self.assertTrue(ramps)
        first = ramps[0]
        self.assertEqual(first[-1, 1], 0.); self.assertEqual(first[-1, 2], 0.)
        jerks = np.diff(np.r_[initial[2], first[:, 2]]) / MODEL.dt
        self.assertLessEqual(np.abs(jerks).max(), 8. + 1e-9)
        self.assertLessEqual(np.abs(first[:, 2]).max(), 3. + 1e-9)
        stop = int(np.argmax(first[:, 1] == 0.))
        np.testing.assert_allclose(first[:stop + 1], MODEL.propagate(initial, jerks)[:stop + 1], atol=1e-9)

    def test_coast_holds_the_last_acceleration(self):
        from planners import coast_trajectory
        traj = coast_trajectory(MODEL, np.array([0., 10., -5.]))
        self.assertAlmostEqual(traj[0, 1], 9.)                           # still braking
        self.assertAlmostEqual(traj[0, 2], -5.)
        self.assertEqual(traj[-1, 1], 0.)                                 # stops, no reversal
        self.assertTrue(np.all(np.diff(traj[:, 0]) >= -1e-12))
        np.testing.assert_allclose(coast_trajectory(MODEL, np.array([0., 8., 0.]))[:, 1], 8.)

    def test_settle_or_brake_respects_budget_against_coast(self):
        from planners import settle_or_brake, coast_trajectory
        lon0, lat0 = np.array([0., 10., 0.]), np.array([1., 1., 0.])
        lon, lat = settle_or_brake(MODEL, lon0, lat0, coast_trajectory(MODEL, lon0))
        self.assertTrue(np.all(budget_norm(lon[:, 2], lat[:, 2]) <= 8. + 1e-9))
        self.assertEqual(lat[-1, 1], 0.)

    def test_brake_beyond_heading_bound_keeps_lateral_velocity_continuous(self):
        from coupled_planner import coupled_brake
        for lon0, lat0 in ((np.array([0., 2., 0.]), np.array([-1., 1., 0.])),
                           (np.array([0., 0., 0.]), np.array([-1., .5, 0.]))):
            lon, lat = coupled_brake(MODEL, lon0, lat0)
            jerks = np.diff(np.r_[lat0[2], lat[:, 2]]) / MODEL.dt
            stop = int(np.argmax(lat[:, 1] == 0.)) if (lat[:, 1] == 0.).any() else MODEL.N - 1
            np.testing.assert_allclose(lat[:stop + 1], MODEL.propagate(lat0, jerks)[:stop + 1], atol=1e-9)
            self.assertGreater(lat[0, 1], 0.)                            # not reset to 0 / to 0.3 v_s
            self.assertLessEqual(float(np.max(budget_norm(lon[:, 2], lat[:, 2]))), 8. + 1e-9)

    def test_l4_lateral_law_uses_the_low_speed_steering_caps(self):
        from coupled_planner import coupled_brake
        lon, lat = coupled_brake(MODEL, np.array([0., 16.7, 0.]), np.array([-1., 1.2, 0.]))
        jerks = np.abs(np.diff(np.r_[0., lat[:, 2]])) / MODEL.dt
        self.assertLessEqual(jerks.max(), 5.36 + 1e-2)                  # realizable at 5 m/s too
        self.assertLessEqual(np.abs(lat[:, 2]).max(), 3. + 1e-9)

    def test_low_speed_l4_jointly_relaxes_braking_for_steering_feasibility(self):
        from coupled_planner import STEER_MAX, STEER_RATE_MAX, WHEELBASE, coupled_brake
        lon0 = np.array([0., 3., 0.])
        lat0 = np.array([0., .8, 0.])
        lon, lat = coupled_brake(MODEL, lon0, lat0)
        self.assertEqual(lon[-1, 1], 0.)
        self.assertEqual(lat[-1, 1], 0.)
        self.assertLess(lon[-1, 0], 7.)

        lon_start = np.vstack((lon0, lon[:-1]))
        lat_start = np.vstack((lat0, lat[:-1]))
        samples = np.linspace(0., MODEL.dt, 21)
        for k in range(MODEL.N):
            if max(np.max(np.abs(lat_start[k, 1:])), np.max(np.abs(lat[k, 1:]))) < 1e-8:
                continue
            j_lon = (lon[k, 2] - lon_start[k, 2]) / MODEL.dt
            j_lat = (lat[k, 2] - lat_start[k, 2]) / MODEL.dt
            speed = (lon_start[k, 1] + lon_start[k, 2] * samples
                     + .5 * j_lon * samples ** 2)
            a_lon = lon_start[k, 2] + j_lon * samples
            a_lat = lat_start[k, 2] + j_lat * samples
            self.assertTrue(np.all(speed > 1e-8))
            ratio = WHEELBASE * a_lat / speed ** 2
            delta = np.arctan(ratio)
            delta_rate = (WHEELBASE * (j_lat / speed ** 2
                                       - 2. * a_lat * a_lon / speed ** 3)
                          / (1. + ratio ** 2))
            self.assertLessEqual(np.max(np.abs(delta)), STEER_MAX + 1e-8)
            self.assertLessEqual(np.max(np.abs(delta_rate)), STEER_RATE_MAX + 1e-8)

        from bicycle import BicyclePlant, DELTA_MAX, DELTA_RATE_MAX, LateralTracker
        plant = BicyclePlant(v=float(np.hypot(lon0[1], lat0[1])),
                             theta=float(np.arctan2(lat0[1], lon0[1])))
        tracker = LateralTracker()
        a_lon, a_lat = lon0[2], lat0[2]
        substeps = 20
        h = MODEL.dt / substeps
        peak_rate = peak_friction = 0.
        lateral_errors = []
        for k in range(MODEL.N):
            delta_cmd = tracker.steer(plant, lat[k, 0], lat[k, 1], lat[k, 2])
            self.assertLessEqual(abs(delta_cmd), DELTA_MAX + 1e-8)
            for j in range(substeps):
                delta_start = plant.delta
                fraction = (j + .5) / substeps
                a_s = a_lon + fraction * (lon[k, 2] - a_lon)
                a_l = a_lat + fraction * (lat[k, 2] - a_lat)
                a_cmd = a_s * np.cos(plant.theta) + a_l * np.sin(plant.theta)
                _, _, friction = plant.step(a_cmd, delta_cmd, h, substeps=1)
                peak_rate = max(peak_rate, abs(plant.delta - delta_start) / h)
                peak_friction = max(peak_friction, friction)
            a_lon, a_lat = lon[k, 2], lat[k, 2]
            lateral_errors.append(plant.y - lat[k, 0])
        self.assertLessEqual(peak_rate, DELTA_RATE_MAX + 1e-8)
        self.assertLessEqual(peak_friction, 1. + 1e-8)
        self.assertLess(np.max(np.abs(lateral_errors)), .15)

    def test_baseline_failure_keeps_its_longitudinal_model(self):
        from planners import settle_or_brake, coast_trajectory
        lon0, lat0 = np.array([0., 2., -5.]), np.array([-1., .5, 0.])
        coast = coast_trajectory(MODEL, lon0)
        lon, lat = settle_or_brake(MODEL, lon0, lat0, coast)
        np.testing.assert_array_equal(lon, coast)                        # held -5, not a -6.4 brake
        self.assertTrue(np.all(budget_norm(lon[:, 2], lat[:, 2]) <= 8. + 1e-9))

    def test_brake_state_is_the_coupled_brake(self):
        from coupled_planner import _brake_state, coupled_brake
        x6 = np.array([5., 14., -1., 0.8, 0.6, 0.])
        X6 = _brake_state(MODEL, x6[:3], x6)
        lon, lat = coupled_brake(MODEL, x6[:3], x6[3:])
        np.testing.assert_array_equal(X6[:, 0], x6)
        np.testing.assert_array_equal(X6[0:3, 1:].T, lon)
        np.testing.assert_array_equal(X6[3:6, 1:].T, lat)


class DecoupledAxis(unittest.TestCase):
    def test_axis_qp_recovers_from_aeb_deceleration(self):
        from planners import AxisQP, cruise_reference
        qp = AxisQP(MODEL)
        p_ref, v_ref = cruise_reference(0., 10., MODEL)
        for accel in (-5.5, -6.5, -7.0):
            traj, status, _ = qp.solve(np.array([0., 10., accel]), p_ref, v_ref,
                                       np.full(40, -1e4), np.full(40, 1e4))
            self.assertIsNotNone(traj, accel)
            self.assertGreaterEqual(traj[0, 2], accel + 5. * MODEL.dt - 1e-3)   # jerk-limited release


class PredictionCache(unittest.TestCase):
    def test_cache_never_returns_another_objects_state(self):
        holder = SimpleNamespace(obstacles=[])
        first = SimpleNamespace(state=lambda t: (1., 0., 0.))
        self.assertEqual(S.ob_state(holder, first, 1.)[0], 1.)
        key = next(iter(holder._state_cache))
        second = SimpleNamespace(state=lambda t: (2., 0., 0.))
        holder._state_cache[(id(second), key[1])] = holder._state_cache.pop(key)   # simulate id reuse
        self.assertEqual(S.ob_state(holder, second, 1.)[0], 2.)

    def test_replay_view_clears_the_cache(self):
        from test_async_regressions import ReplayRegressionTests
        helper = ReplayRegressionTests()
        scene, _ = helper.window({'car': helper.track(30., 0., 4.5, 2., 0., 'vehicle')})
        view = scene.view(0., 0., 0.)
        S.ob_state(view, view.obstacles[0], .2)
        self.assertTrue(view._state_cache)
        self.assertFalse(scene.view(0., 0., .2).__dict__.get("_state_cache"))


class LegacySingleStage(unittest.TestCase):
    def test_candidates_use_the_ego_offset(self):
        import planners
        from planners import SingleStage
        planner = SingleStage(MODEL)
        with patch('planners.enumerate_homotopies', wraps=planners.enumerate_homotopies) as enum:
            planner.plan(scene([], allow_lc=True), np.array([0., 10., 0.]), np.array([ADJ_LANE, 0., 0.]), 0.)
        self.assertEqual(enum.call_args.kwargs.get('ego_l'), ADJ_LANE)

    def test_l1_raises_but_never_caps_the_intent(self):
        import planners
        from planners import SingleStage
        planner = SingleStage(MODEL); planner.l1_active = True
        with patch('planners.cruise_reference', wraps=planners.cruise_reference) as ref:
            planner._ego_l = 0.
            planner._solve_homotopies(scene([]), np.array([0., 10., 0.]), 0.)
        self.assertEqual(ref.call_args.args[1], 16.7)

    def test_trigger_look_aheads_match_the_coupled_planner(self):
        import planners
        self.assertAlmostEqual((planners.K_L2 + 1) * MODEL.dt, 2.8)        # (N, 3) row k = (k+1) dt
        self.assertAlmostEqual((planners.K_STALL + 1) * MODEL.dt, 1.8)

    def test_iso_median_ignores_short_episodes(self):
        from benchmark import _nanmedian
        self.assertEqual(_nanmedian([1., float("nan"), 3.]), 2.)
        self.assertTrue(np.isnan(_nanmedian([float("nan")])))

    def test_l2_trigger_ignores_the_success_threshold(self):
        from planners import SingleStageHAE
        planner = SingleStageHAE(MODEL)
        slow_leader = Scenario("slow", 0., 10., [Obstacle(s0=15., v=3., lane0=EGO_LANE)], True)
        self.assertEqual(slow_leader.min_avg_speed, 3.0)                 # not the D label (8)
        with patch.object(planner, '_hae_topology', return_value=(None, None, "infeasible")) as l2:
            planner.plan(slow_leader, np.array([0., 10., 0.]), np.zeros(3), 0.)
        l2.assert_called()

    def test_l2_merge_step_is_where_the_plan_stays_clear(self):
        import planners
        from planners import SingleStageHAE
        planner = SingleStageHAE(MODEL)
        dip = np.zeros((MODEL.N, 3)); dip[:, 0] = -3.5
        dip[:3, 0] = [-1.0, -2.9, -1.2]                                   # clears, then dips back
        seen = []
        real_build = planners.build_homotopy
        def build(*a, **k):
            seen.append(k.get("merge_step")); return real_build(*a, **k)
        with patch.object(planner.lat, 'solve', return_value=(dip, None, None)), \
                patch('planners.build_homotopy', side_effect=build):
            planner._hae_topology(scene([], allow_lc=True), np.array([0., 10., 0.]), np.array([0., 0., 0.]), 0.)
        self.assertIn(3, seen)                                            # not 1 (first clear step)

    def test_l2_mid_change_keeps_the_lane_change(self):
        from benchmark import rollout
        from planners import SingleStageHAE
        result = rollout(SingleStageHAE(MODEL), S.make_scenario_D(rng=np.random.default_rng(3), noise=0.2))
        self.assertTrue(result['success'])

    def test_l1_activation_preserves_intent(self):
        import planners
        planner = planners.SingleStageHAE(MODEL)
        scenario = scene([])
        corridor = build_homotopy(scenario, 0., 0., EGO_LANE, MODEL)
        with patch.object(planners, 'cruise_reference', wraps=planners.cruise_reference) as ref:
            planner._hae_perturb(scenario, np.zeros(3), 0., corridor)
        self.assertEqual(ref.call_args.args[1], scenario.desired_speed)

    def test_l2_rejects_missing_lateral_plan(self):
        from planners import SingleStageHAE
        planner = SingleStageHAE(MODEL)
        scenario = scene([Obstacle(s0=10., v=0., lane0=EGO_LANE)], allow_lc=True)
        with patch.object(planner.lat, 'solve', return_value=(None, 'infeasible', None)), patch.object(planner.lon, 'solve') as longitudinal:
            result = planner._hae_topology(scenario, np.array([0., 10., 0.]), np.zeros(3), 0.)
        longitudinal.assert_not_called()
        self.assertEqual(result, (None, None, 'infeasible'))

    def test_single_fallback_stop_is_reported_as_l4(self):
        from planners import SingleFallback
        from coupled_planner import CoupledSingleFallback
        blocked = scene([Obstacle(s0=10., v=0., lane0=EGO_LANE)])
        lon0, lat0 = np.array([0., 10., 0.]), np.zeros(3)
        *_, level = SingleFallback(MODEL)._hae_escape(blocked, lon0, lat0, 0., [])
        *_, joint_level = CoupledSingleFallback(MODEL)._escape(blocked, lon0, lat0, 0., np.r_[lon0, lat0])
        self.assertEqual((level, joint_level), (4, 4))

    def test_stop_targets_occupied_lane_and_bounds_its_leader(self):
        from planners import SingleFallback, SingleStageHAE
        scenario = scene([Obstacle(s0=10., v=0., lane0=ADJ_LANE)])
        for planner in (SingleFallback(MODEL), SingleStageHAE(MODEL)):
            for offset in (ADJ_LANE, -1.6):
                with self.subTest(planner=planner.name, offset=offset):
                    corridor, *_ = planner._hae_escape(scenario, np.array([0., 10., 0.]), np.array([offset, 0., 0.]), 0., [])
                    self.assertEqual(corridor.l_target, nearest_lane(offset))
                    self.assertLess(corridor.s_ub[0], 10.)


class QPBackends(unittest.TestCase):
    def test_confirmed_sharp_brake_only_relaxes_first_negative_jerk(self):
        from coupled_planner import CoupledQP, DirectCoupledOSQP
        model = TripleIntegrator()
        entry = np.array([0., 10., 2., 0., 0., 0.])
        free = np.full(model.N, 190.)
        wall = free.copy()
        wall[0] = 2.012
        for backend in (DirectCoupledOSQP, CoupledQP):
            with self.subTest(backend=backend.__name__):
                qp = backend(model)
                def solve(upper, sharp=False):
                    return qp.solve(entry, -free, upper, 0., 0., amin=-8., sharp_braking=sharp)[0]
                self.assertIsNone(solve(wall))
                states = solve(wall, True)
                self.assertIsNotNone(states)
                np.testing.assert_array_equal(states[:, 0], entry)
                jerk = np.diff(states[2]) / model.dt
                self.assertGreaterEqual(jerk[0], -1000. - 1e-6)
                self.assertLess(jerk[0], -5.)
                self.assertTrue(np.all(np.abs(jerk[1:]) <= 5. + 1e-6))
                self.assertTrue(np.all(np.abs(np.diff(states[5]) / model.dt) <= qp.jl_nominal + 1e-6))
                self.assertLessEqual(states[2, 1], -.5 + 1e-6)
                self.assertLessEqual(states[1, 1], entry[1] + 1e-6)
                self.assertGreaterEqual(states[2].min(), -8. - .005)
                self.assertIsNone(solve(wall))
                ordinary = solve(free)
                self.assertIsNotNone(ordinary)
                self.assertAlmostEqual(ordinary[1, 1], 10.3, places=3)

    def test_sharp_backstop_keeps_budget_and_rejects_an_unreachable_stop(self):
        from types import SimpleNamespace
        from common import budget_norm
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL)
        qp.alat_offset[:] = 3.
        free = np.full(MODEL.N, 190.)
        wall = free.copy()
        wall[0] = 2.012
        missing = SimpleNamespace(info=SimpleNamespace(status_val=3), x=None, y=None)
        with patch.object(qp.prob, 'solve', return_value=missing):
            states, status, _ = qp.solve(np.array([0., 10., 2., 0., 0., 0.]), -free, wall, 0., 0.,
                                         amin=-8., sharp_braking=True)
            self.assertIsNotNone(states, status)
            self.assertLessEqual(states[1, 1], 10.)
            self.assertLess(states[2, 1], -2.)
            self.assertTrue(np.all(budget_norm(states[2], states[5] + qp.alat_offset) <= 8.005))
            states, _, _ = qp.solve(np.array([0., .01, -3., 0., 0., 0.]), -free, free, 0., 0.,
                                    amin=-8., sharp_braking=True)
            self.assertIsNone(states)

    def test_front_gate_is_withdrawn_when_the_actual_footprint_clears(self):
        from types import SimpleNamespace
        from coupled_planner import DirectCoupledOSQP, solve_footprint_consistent
        qp = DirectCoupledOSQP(MODEL)
        free = np.full(MODEL.N, 190.)
        upper = free.copy()
        upper[0] = 2.012
        wall = SimpleNamespace(s_lb=-free, s_ub=upper)
        clear = SimpleNamespace(s_lb=-free, s_ub=free)
        with patch.object(qp, 'solve', wraps=qp.solve) as solve:
            _, states, status = solve_footprint_consistent(qp, lambda path: wall if path is None else clear,
                np.array([0., 10., 2., 0., 0., 0.]), 0., 0., -8., check_forward_aeb=True)
        self.assertEqual([call.kwargs.get('sharp_braking', False) for call in solve.call_args_list], [True, False])
        self.assertNotEqual(status, 'aeb_qp')
        self.assertAlmostEqual(states[1, 1], 10.3, places=3)

    def test_only_issued_forward_aeb_cut_in_uses_sharp_qp(self):
        from async_coupled_planner import CoupledAsyncHAE
        from coupled_planner import CoupledSingleStageHAE
        from scenarios import Scenario, make_scenario_B
        entry = np.array([0., 16.7, 2.])
        for backend in (CoupledSingleStageHAE, CoupledAsyncHAE):
            with self.subTest(planner=backend.__name__):
                default = backend(MODEL)
                lon, _, info = default.plan(make_scenario_B(), entry, np.zeros(3), 0.)
                self.assertFalse(info['sharp_braking'])
                self.assertEqual(info['brake_intent'], 'l4_stop')
                self.assertAlmostEqual(lon[0, 1], 16.94, places=3)
                planner = backend(MODEL, sharp_aeb=True)
                if isinstance(planner, CoupledAsyncHAE):
                    planner.mode = 3
                lon, _, info = planner.plan(make_scenario_B(), entry, np.zeros(3), 0.)
                self.assertEqual((info['escape_level'], info['sharp_braking'], info['brake_intent']), (3, True, 'aeb_qp'))
                self.assertLess(lon[0, 1], entry[1])
                self.assertLessEqual(lon[0, 2], -.5)
                clear = Scenario('open', 0., 16.7, [], False, 2., 0.)
                lon, _, info = planner.plan(clear, entry, np.zeros(3), .2)
                self.assertFalse(info['sharp_braking'])
                self.assertNotIn('brake_intent', info)
                self.assertAlmostEqual(lon[0, 1], 17., places=3)

    def test_lateral_entry_rows_unchanged_for_admissible_entry(self):
        from coupled_planner import lateral_entry_rows, LAT_ROAD_LO, LAT_ROAD_HI
        lo, hi, ex = lateral_entry_rows(np.array([0., 10., 0., 0.2, 0.5, 0.]), np.full(41, 5.), 8., 0.2, 40)
        np.testing.assert_array_equal(lo, np.full(40, LAT_ROAD_LO))
        np.testing.assert_array_equal(hi, np.full(40, LAT_ROAD_HI))
        np.testing.assert_array_equal(ex, np.zeros(40))

    def test_lateral_entry_rows_relax_outward_entry_and_decay(self):
        from coupled_planner import lateral_entry_rows, LAT_ROAD_HI
        # a tracker overshoot at a turn exit (official nuPlan simulation): moving
        # out at 1.18 m/s 0.28 m from the road row
        lo, hi, ex = lateral_entry_rows(np.array([0., 6.8, 3.1, 0.72, 1.18, 0.]), np.full(41, 5.), 8., 0.2, 40)
        self.assertGreater(hi.max(), LAT_ROAD_HI)
        self.assertEqual(hi[-1], LAT_ROAD_HI)                       # back to the road row
        lo, hi, ex = lateral_entry_rows(np.array([0., 3.2, 0., 0.36, -1.23, 0.]), np.full(41, 5.), 8., 0.2, 40)
        self.assertGreater(ex[0], 0.)                               # heading outside the cone at entry
        self.assertEqual(ex[-1], 0.)

    def test_entry_outside_lateral_rows_is_feasible_on_both_backends(self):
        from coupled_planner import CoupledQP, DirectCoupledOSQP
        big = np.full(40, 1e4)
        # the last two: a braking entry (a0 = -4 at 3 m/s) with lateral speed outside
        # and just inside the heading cone; infeasible while the heading allowance was
        # taken against the entry speed instead of the lowest reachable one
        for x0 in ([16.6, 6.8, 3.1, 0.72, 1.18, 0.], [0.1, 3.2, -0.5, 0.36, -1.23, 0.78],
                   [0., 3.0, -4.0, 0.3, 1.0, 0.], [0., 3.0, -4.0, 0.3, 0.85, 0.]):
            plans = []
            for cls in (DirectCoupledOSQP, CoupledQP):
                with self.subTest(x0=x0, backend=cls.__name__):
                    X, status, _ = cls(MODEL).solve(np.array(x0), -big, big, 0., 8.9)
                    self.assertIsNotNone(X, status)                 # infeasible before the relaxation
                    self.assertLess(abs(X[3, -1]), 0.05)            # and it returns to the target lane
                    plans.append(X)
            np.testing.assert_allclose(plans[0][3], plans[1][3], atol=0.05)

    def test_centripetal_offset_shifts_bounds_only_and_binds_the_budget(self):
        from types import SimpleNamespace
        from coupled_planner import CoupledQP, DirectCoupledOSQP, centripetal_offsets, A_BUDGET, CENTRIPETAL_MAX
        from common import budget_norm
        x0 = np.array([0., 15., 0., 0., 0., 0.])
        self.assertTrue(np.all(centripetal_offsets(SimpleNamespace(), x0[:3], MODEL) == 0.))
        scn = SimpleNamespace(curvature=lambda s: np.full_like(s, 0.03))       # 33 m radius
        c = centripetal_offsets(scn, x0[:3], MODEL)
        self.assertEqual(c[0], CENTRIPETAL_MAX)                               # 6.75 capped at 6
        # a corridor that forces hard braking: the budget binds on a_s together with c
        ub = np.full(40, 1e4); ub[:10] = 24.0                                 # just feasible from 15 m/s
        lb = np.full(40, -1e4)
        plans = []
        for cls in (DirectCoupledOSQP, CoupledQP):
            with self.subTest(backend=cls.__name__):
                qp = cls(MODEL)
                X0, _, _ = qp.solve(x0, lb, ub, 0., 15., amin=-8.)
                self.assertGreater(np.max(budget_norm(X0[2], X0[5] + c)), A_BUDGET + 0.05)   # old rows: violated
                matrix = qp.A.copy() if isinstance(qp, DirectCoupledOSQP) else None
                qp.alat_offset = c
                X, status, _ = qp.solve(x0, lb, ub, 0., 15., amin=-8.)
                self.assertIsNotNone(X, status)
                if matrix is not None:                                         # only vectors change
                    self.assertEqual((qp.A != matrix).nnz, 0)
                self.assertTrue(np.all(budget_norm(X[2], X[5] + c) <= A_BUDGET + 5e-3))
                plans.append(X)
        np.testing.assert_allclose(plans[0][0], plans[1][0], atol=0.1)

    def test_accel_floor_relaxes_only_below_comfort(self):
        from coupled_planner import accel_floor
        np.testing.assert_array_equal(accel_floor(-2., -5., 5., 0.2, 4), np.full(4, -5.))
        np.testing.assert_allclose(accel_floor(-8., -5., 5., 0.2, 5), [-8., -7., -6., -5., -5.])

    def test_steering_caps_never_bind_current_lateral_accel(self):
        from coupled_planner import steering_caps
        cap, jcap = steering_caps(np.array([0., 2., 0., 0., 0., 4.9]), 0., 8.)
        self.assertGreaterEqual(cap, 4.9)
        self.assertLessEqual(jcap, 8.)
        # floor-speed caps for every solve (the plan may slow within the horizon):
        # no growth with the entry speed
        slow, _ = steering_caps(np.array([0., 1., 0., 0., 0., 0.]), 0., 8.)
        fast, fast_j = steering_caps(np.array([0., 20., 0., 0., 0., 0.]), 20., 8.)
        self.assertEqual(slow, fast)
        self.assertLessEqual(fast, 5.2)
        self.assertLessEqual(fast_j, 5.36 + 1e-6)

    def test_low_speed_qp_respects_bicycle_steering_limits(self):
        from coupled_planner import (CoupledQP, DirectCoupledOSQP, STEER_MAX,
                                     STEER_RATE_MAX, WHEELBASE)
        model = TripleIntegrator(N=10, dt=.2)
        x0 = np.array([0., 1., 0., 0., 0., 0.])
        bounds = np.full(model.N, 1e4)
        for backend in (DirectCoupledOSQP, CoupledQP):
            with self.subTest(backend=backend.__name__):
                qp = (backend(model, prepare_backstop=False) if backend is DirectCoupledOSQP
                      else backend(model))
                X, status, _ = qp.solve(x0, -bounds, bounds, -3.5, 1., backstop=False)
                self.assertIsNotNone(X, status)
                lateral_limit = X[1, 1:] ** 2 * np.tan(STEER_MAX) / WHEELBASE
                self.assertTrue(np.all(np.abs(X[5, 1:]) <= lateral_limit + 5e-3))
                jerk = np.diff(np.r_[x0[5], X[5, 1:]]) / model.dt
                interval_speed = np.minimum(X[1, :-1], X[1, 1:])
                jerk_limit = interval_speed ** 2 * STEER_RATE_MAX / WHEELBASE
                self.assertTrue(np.all(np.abs(jerk) <= jerk_limit + 5e-3))

    def test_direct_osqp_matches_the_reference_formulation(self):
        # the hand-built OSQP problem must be the CVXPY formulation: compare with
        # that formulation solved to high accuracy (interior point), and the
        # objectives (incl. the dropped tracking constants) of both backends
        import cvxpy as cp
        from coupled_planner import DirectCoupledOSQP, CoupledQP
        lead = Obstacle(s0=40., v=8., lane0=EGO_LANE)
        h = build_homotopy(scene([lead]), 0., 0., EGO_LANE, MODEL)
        x6 = np.array([0., 14., 0., 0., 0., 0.])
        direct = DirectCoupledOSQP(MODEL)
        Xd, _, _ = direct.solve(x6, h.s_lb, h.s_ub, EGO_LANE, 14., backstop=False)
        ref = CoupledQP(MODEL)
        Xr, _, _ = ref.solve(x6, h.s_lb, h.s_ub, EGO_LANE, 14.)
        self.assertIsNotNone(Xd); self.assertIsNotNone(Xr)
        self.assertGreaterEqual(ref.obj_val, direct.obj_val - 1e-6)   # fast path is not worse
        ref.prob.solve(solver=cp.CLARABEL)
        exact = float(ref.prob.value) + ref._obj_const()
        self.assertAlmostEqual(direct.obj_val, exact, delta=1e-5 * abs(exact))
        np.testing.assert_allclose(Xd, np.array(ref.X.value), atol=2e-3)

    def test_rolled_out_plan_that_reverses_is_rejected(self):
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL)
        x0 = np.array([0., .05, 0., 0., 0., 0.])
        wide_lb, wide_ub = np.full(40, -1e4), np.full(40, 1e4)
        qp.solve(x0, wide_lb, wide_ub, EGO_LANE, 0., backstop=False)      # sets this cycle's bounds
        iterate = np.zeros(qp.A.shape[1])
        iterate[6 * 41], iterate[6 * 41 + 2] = -5., 5.                   # brake, then hold a = 0
        plan = qp._rollout(iterate, x0, wide_lb, wide_ub)
        speeds = plan[1:6 * 41:6]
        self.assertAlmostEqual(speeds[-1], -0.15)                        # reversing at 0.15 m/s,
        self.assertLess(speeds.min(), -0.1)                              # inside the old 0.2 tolerance
        X = plan[:6 * 41].reshape(41, 6).T
        self.assertFalse(qp._residual_ok(X, wide_lb, wide_ub, plan))

    def test_reference_backend_executes_a_dynamically_consistent_plan(self):
        from coupled_planner import CoupledQP
        ref = CoupledQP(MODEL)
        lead = Obstacle(s0=40., v=8., lane0=EGO_LANE)
        h = build_homotopy(scene([lead]), 0., 0., EGO_LANE, MODEL)
        x0 = np.array([0., 14., -1., .4, .3, 0.])
        X, _, _ = ref.solve(x0, h.s_lb, h.s_ub, EGO_LANE, 14.)
        self.assertIsNotNone(X)
        np.testing.assert_array_equal(X[:, 0], x0)
        U = np.asarray(ref.U.value)
        for k in range(MODEL.N):
            np.testing.assert_allclose(X[:, k + 1], ref.A @ X[:, k] + ref.B @ U[:, k], atol=1e-12)

    def test_entry_state_above_accel_cap_or_budget_is_feasible(self):
        from coupled_planner import DirectCoupledOSQP, CoupledQP
        lb, ub = np.full(40, -1e4), np.full(40, 1e4)
        for x0 in (np.array([0., 12., 3.4, 0., 0., 0.]),               # a_s above a_max = 3
                   np.array([0., 12., -6., -.2, .5, -2.6])):            # |a_s| + |a_l| = 8.6
            Xd, _, _ = DirectCoupledOSQP(MODEL).solve(x0, lb, ub, EGO_LANE, 12., backstop=False)
            Xc, _, _ = CoupledQP(MODEL).solve(x0, lb, ub, EGO_LANE, 12.)
            self.assertIsNotNone(Xd, x0)
            self.assertIsNotNone(Xc, x0)
            self.assertLessEqual(Xd[2, 1:].max(), max(3., x0[2]) + 1e-3)

    def test_backstop_never_reuses_a_previous_solution_after_solver_error(self):
        import cvxpy as cp
        from coupled_planner import CoupledQP
        ref = CoupledQP(MODEL)
        lb, ub = np.full(40, -1e4), np.full(40, 1e4)
        X, _, _ = ref.solve(np.array([0., 14., 0., 0., 0., 0.]), lb, ub, EGO_LANE, 14.)
        self.assertIsNotNone(X)                                       # leaves values behind
        with patch.object(ref.prob, 'solve', side_effect=cp.error.SolverError("x")), \
                patch.object(ref.prob_exact, 'solve', side_effect=cp.error.SolverError("x")):
            X2, status, _ = ref.solve(np.array([5., 14., 0., 0., 0., 0.]), lb, ub, EGO_LANE, 14.)
        self.assertIsNone(X2)

    def test_release_from_a_held_stop_does_not_fire_l1(self):
        from coupled_planner import CoupledSingleStageHAE
        planner = CoupledSingleStageHAE(MODEL)
        line = SimpleNamespace(all_lanes=True, state=lambda t: (6.5 + .1, 0., 0.), follows=False)
        held = Scenario("A_held", 0., 0., [line], False, desired_speed=10.)
        for k in range(15):                                              # waiting at the line, 3 s
            planner.plan(held, np.array([0., 0., 0.]), np.zeros(3), .2 * k)
        self.assertEqual(planner.stagnation, 0)
        _, _, info = planner.plan(Scenario("A_free", 0., 0., [], False, desired_speed=10.),
                                  np.array([0., 0., 0.]), np.zeros(3), 3.)
        self.assertEqual(info["escape_level"], 0)

    def test_pull_away_at_the_accel_limit_is_accepted(self):
        from coupled_planner import DirectCoupledOSQP, CoupledQP
        lb, ub = np.full(40, -1e4), np.full(40, 1e4)
        Xd, _, _ = DirectCoupledOSQP(MODEL).solve(np.array([.058, .401, 1., 0., 0., 0.]), lb, ub, EGO_LANE, 10.,
                                                  backstop=False)
        Xc, _, _ = CoupledQP(MODEL).solve(np.array([0., 5., 2., 0., 0., 0.]), lb, ub, EGO_LANE, 10.)
        for X in (Xd, Xc):
            self.assertIsNotNone(X)
            self.assertLessEqual(X[2].max(), 3. + 5e-3)                 # within the TRUE limit

    def test_hae_does_not_escalate_on_an_empty_road_pull_away(self):
        from benchmark import rollout
        from coupled_planner import CoupledSingleStageHAE
        result = rollout(CoupledSingleStageHAE(MODEL), Scenario("A_empty", 0., 2., [], False, sim_T=6., desired_speed=15.))
        self.assertEqual(result["escape_levels_used"], [])
        self.assertGreater(result["avg_speed"], 9.)

    def test_inverted_corridor_skips_the_backstop(self):
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL)
        lb, ub = np.full(40, -1e4), np.full(40, 1e4)
        lb[3], ub[3] = 30., 20.                                          # inverted inside k_hard
        with patch.object(qp, '_backstop') as backstop:
            X, status, _ = qp.solve(np.array([0., 14., 0., 0., 0., 0.]), lb, ub, EGO_LANE, 14.)
        self.assertIsNone(X)
        backstop.assert_not_called()

    def test_footprint_consistent_plan_satisfies_its_own_corridor(self):
        from coupled_planner import make_qp, solve_footprint_consistent, corridor_satisfied
        qp = make_qp(MODEL)
        lead = Obstacle(s0=25., v=6., lane0=EGO_LANE)
        scn = scene([lead])
        x6 = np.array([0., 12., 0., 0., 0., 0.])
        build = lambda path: build_homotopy(scn, 0., 0., EGO_LANE, MODEL, ego_l_path=path, ego_l=0.)
        homo, X, _ = solve_footprint_consistent(qp, build, x6, EGO_LANE, 12.)
        self.assertIsNotNone(X)
        self.assertTrue(corridor_satisfied(qp, X, build(X[3, 1:])))


class AsyncTriggers(unittest.TestCase):
    def setUp(self):
        from async_coupled_planner import CoupledAsyncHAE
        self.p = CoupledAsyncHAE(MODEL)

    def _plan(self, v):
        X = np.zeros((6, MODEL.N + 1)); X[1] = v
        return X

    def test_stall_trigger_needs_clear_road(self):
        clear = scene([])
        self.assertTrue(self.p._stalled(clear, [0., 0., 0.], [0., 0., 0.], 0., self._plan(0.1)))
        self.assertFalse(self.p._stalled(clear, [0., 0., 0.], [0., 0., 0.], 0., self._plan(5.)))
        blocked = scene([Obstacle(s0=10., v=0., lane0=EGO_LANE)])
        self.assertFalse(self.p._stalled(blocked, [0., 0., 0.], [0., 0., 0.], 0., self._plan(0.1)))

    def test_slow_progress_trigger_needs_lane_change(self):
        ratio = self.p._oracle.L2_RATIO
        slow = self._plan(0.9 * ratio * 16.7)
        self.assertTrue(self.p._slow_progress(scene([], allow_lc=True), slow, 16.7))
        self.assertFalse(self.p._slow_progress(scene([], allow_lc=False), slow, 16.7))
        self.assertFalse(self.p._slow_progress(scene([], allow_lc=True), self._plan(16.7), 16.7))

    def test_deescalation_needs_five_clear_cycles(self):
        self.p.mode = 2
        good = (self._plan(16.7), False)
        with patch.object(self.p, '_fast_solve', return_value=good), \
                patch.object(self.p, '_stalled', return_value=False), \
                patch.object(self.p, '_slow_progress', return_value=False):
            modes = []
            for _ in range(5):
                self.p.plan(scene([], allow_lc=True), np.array([0., 16.7, 0.]), np.zeros(3), 0.)
                modes.append(self.p.mode)
        self.assertEqual(modes, [2, 2, 2, 2, 0])

    def test_l4_relaunches_escape_and_adopts_later_level(self):
        self.p.mode, self.p.ESCAPE_MS = 4, 1.
        def fast(scn, x_lon, t0, x6, mode, v_des):
            if mode == 4:
                return None, True
            return (self._plan(12.), False) if mode == 2 else (None, False)
        with patch.object(self.p, '_fast_solve', side_effect=fast), \
                patch.object(self.p, '_prev_still_safe', return_value=None), \
                patch.object(self.p._oracle, 'plan', return_value=(None, None, {'escape_level': 2})) as oracle:
            _, _, first = self.p.plan(scene([], allow_lc=True), np.array([0., 10., -8.]), np.zeros(3), 0.)
            _, _, second = self.p.plan(scene([], allow_lc=True), np.array([2., 8.4, -8.]), np.zeros(3), .2)
        self.assertEqual(oracle.call_count, 1)
        self.assertEqual(first['status'], 'hold_brake')
        self.assertEqual(second['status'], 'escape_applied')
        self.assertEqual(self.p.mode, 2)

    def test_l4_nominal_recovery_cancels_pending_escape(self):
        self.p.mode, self.p.ESCAPE_MS = 4, 1.
        scenario = scene([], allow_lc=True)
        def fast(scn, x_lon, t0, x6, mode, v_des):
            if mode == 4:
                return None, True
            return (self._plan(16.7), False) if t0 == .2 else (None, False)
        with patch.object(self.p, '_fast_solve', side_effect=fast), \
                patch.object(self.p, '_prev_still_safe', return_value=None), \
                patch.object(self.p._oracle, 'plan', return_value=(None, None, {'escape_level': 2})) as oracle:
            def cycle(time):
                return self.p.plan(scenario, np.array([0., 10., 0.]), np.zeros(3), time)[2]['status']
            self.assertEqual(cycle(0.), 'hold_brake')
            self.assertEqual(cycle(.2), 'optimal')
            self.assertEqual((self.p.pending_mode, self.p.escape_left), (None, 0))
            self.assertEqual(cycle(.4), 'hold_brake')
        self.assertEqual(oracle.call_count, 2)

    def test_l3_is_left_behind_a_slow_leader(self):
        self.p.mode = 3
        with patch.object(self.p, '_fast_solve', return_value=(self._plan(6.), False)), \
                patch.object(self.p, '_stalled', return_value=False), \
                patch.object(self.p, '_slow_progress', return_value=True):
            for _ in range(5):
                self.p.plan(scene([], allow_lc=True), np.array([0., 6., 0.]), np.zeros(3), 0.)
        self.assertEqual(self.p.mode, 0)

    def test_l2_is_kept_while_nominal_is_slow(self):
        self.p.mode = 2
        with patch.object(self.p, '_fast_solve', return_value=(self._plan(6.), False)), \
                patch.object(self.p, '_stalled', return_value=False), \
                patch.object(self.p, '_slow_progress', return_value=True):
            for _ in range(6):
                self.p.plan(scene([], allow_lc=True), np.array([0., 6., 0.]), np.zeros(3), 0.)
        self.assertEqual(self.p.mode, 2)

    def test_cooldown_suppresses_progress_relaunch(self):
        self.p.cooldown = 3
        with patch.object(self.p, '_fast_solve', return_value=(self._plan(1.), False)), \
                patch.object(self.p, '_slow_progress', return_value=True), \
                patch.object(self.p._oracle, 'plan') as oracle:
            _, _, info = self.p.plan(scene([], allow_lc=True), np.array([0., 16.7, 0.]), np.zeros(3), 0.)
        oracle.assert_not_called()
        self.assertEqual(info['status'], 'optimal')


class HoldAlongside(unittest.TestCase):
    """The previous plan is kept next to a car alongside that the corridor's
    alongside rule ignores (both async HAE and SSC)."""
    def _check(self, planner):
        alongside = Obstacle(s0=1., v=12., lane0=-2.2)                   # beside, inside the buffer
        lon = np.column_stack((12. * 0.2 * np.arange(MODEL.N), np.full(MODEL.N, 12.), np.zeros(MODEL.N)))
        lat = np.zeros((MODEL.N, 3))
        planner.last_lon, planner.last_lat = lon, lat
        planner.prev = (lon, lat)
        kept = planner._prev_still_safe(scene([alongside]), 0., lon[0], lat[0])
        self.assertIsNotNone(kept)

    def test_async_hold_keeps_plan_next_to_alongside_car(self):
        from async_coupled_planner import CoupledAsyncHAE
        self._check(CoupledAsyncHAE(MODEL))

    def test_ssc_hold_keeps_plan_next_to_alongside_car(self):
        from ssc_planner import SSCPlanner
        self._check(SSCPlanner(MODEL))


class HoldLaneChange(unittest.TestCase):
    def test_held_lane_change_gets_no_alongside_exemption(self):
        # beside the ego, faster: the margin binds only on the approach rows, while
        # the plan does not overlap it laterally; it is far ahead when the plan merges
        beside = Obstacle(s0=1., v=20., lane0=-2.4)
        lon = np.column_stack((12. * .2 * np.arange(MODEL.N), np.full(MODEL.N, 12.), np.zeros(MODEL.N)))
        lat = np.zeros((MODEL.N, 3))
        lat[7:, 0] = np.linspace(0., ADJ_LANE, MODEL.N - 7)               # then a lane change into it
        kept = S.shifted_plan_if_safe(scene([beside]), 0., lon[0], lat[0], lon, lat, MODEL.dt, MODEL.N - 1)
        self.assertIsNone(kept)
        stay = np.zeros((MODEL.N, 3))
        kept = S.shifted_plan_if_safe(scene([beside]), 0., lon[0], stay[0], lon, stay, MODEL.dt, MODEL.N - 1)
        self.assertIsNotNone(kept)                                       # staying: exempt as before


class SSCCorridor(unittest.TestCase):
    def test_boxes_exclude_obstacle_over_each_segment(self):
        from ssc_planner import SSCPlanner, H_SEG
        p = SSCPlanner(MODEL)
        lead = Obstacle(s0=30., v=8., lane0=EGO_LANE)
        s_lo, s_hi, l_lo, l_hi = p._corridor(scene([lead]), np.array([0., 14., 0.]), 0., 0., EGO_LANE)
        for i, hi in enumerate(s_hi):
            s_min = min(lead.state(t)[0] for t in np.linspace(i * H_SEG, (i + 1) * H_SEG, 9))
            self.assertLessEqual(hi, s_min - LON_MARGIN + 1e-9)

    def test_lane_change_boxes_span_both_lanes_then_target(self):
        from ssc_planner import SSCPlanner
        p = SSCPlanner(MODEL)
        _, _, l_lo, l_hi = p._corridor(scene([], allow_lc=True), np.array([0., 14., 0.]), 0., 0., ADJ_LANE)
        self.assertLessEqual(l_lo[0], ADJ_LANE); self.assertGreaterEqual(l_hi[0], EGO_LANE)
        self.assertLess(l_hi[-1], EGO_LANE)                     # only the target lane at the end


    def test_boundary_samples_start_the_next_segment(self):
        from ssc_planner import _AxisBezierQP, H_SEG, DEG
        qp = _AxisBezierQP(int(round(8.0 / H_SEG)), H_SEG, MODEL.dt, MODEL.N, ("v", 5.0), 0.1,
                           v_box=(0., 33.33), a_box=(-5., 3.), j_box=(-5., 5.))
        nc = DEG + 1
        for k in range(MODEL.N - 1):
            t = (k + 1) * MODEL.dt
            if abs(t / H_SEG - round(t / H_SEG)) < 1e-6:                # on a boundary
                row = qp.S[0][k]
                first = int(round(t / H_SEG)) * nc
                self.assertAlmostEqual(row[first], 1.0, msg=t)          # tau = 0 of the next segment

    def test_narrow_corridor_feasibility_is_station_origin_invariant(self):
        from ssc_planner import _AxisBezierQP, H_SEG
        n_seg = int(round(8.0 / H_SEG))
        qp = _AxisBezierQP(n_seg, H_SEG, MODEL.dt, MODEL.N, ("v", 5.0), 0.1,
                           v_box=(0., 33.33), a_box=(-5., 3.), j_box=(-5., 5.))
        for origin in (0.0, 10000.0):
            with self.subTest(origin=origin):
                initial = np.array([origin, 0.0, 0.0])
                lo = np.full(n_seg, origin)
                hi = np.full(n_seg, origin + 0.05)
                controls = qp.solve(initial, lo, hi, 0.0)
                self.assertIsNotNone(controls)

    def test_faster_own_lane_follower_does_not_force_a_stop(self):
        from ssc_planner import SSCPlanner
        follower = Obstacle(s0=-7., v=10., lane0=EGO_LANE)
        lone = Scenario("f", 0., 8., [follower], False, desired_speed=10.)
        lon, _, info = SSCPlanner(MODEL).plan(lone, np.array([0., 8., 0.]), np.zeros(3), 0.)
        self.assertEqual(info["status"], "optimal")
        self.assertGreater(lon[-1, 1], 8.)                               # pulls away, as coupled

    def test_return_to_lane_keeps_the_lane_still_overlapped(self):
        from ssc_planner import SSCPlanner
        p = SSCPlanner(MODEL)
        adjacent = Obstacle(s0=12., v=10., lane0=ADJ_LANE)                # ahead in the lane it leaves
        _, s_hi, _, _ = p._corridor(scene([adjacent], allow_lc=True), np.array([0., 14., 0.]), -1.6, 0., EGO_LANE)
        self.assertLess(s_hi[0], 12. - LON_MARGIN + 2.1)


class SSCCompareCounting(unittest.TestCase):
    def test_every_episode_cycle_is_counted_but_not_the_warm_up(self):
        import ssc_compare
        from baselines_ci import scenario_success
        ssc_compare.INSTANCES.clear()
        scenario_success(ssc_compare.CountingSSC, S.make_scenario_B, n_mc=2)
        counted = sum(ssc_compare.episode_statuses().values())
        cycles = 2 * int(S.make_scenario_B().sim_T / 0.2)
        self.assertEqual(counted, cycles)


class FactorizationProxy(unittest.TestCase):
    def test_fresh_warm_start_keeps_only_converged_iterates(self):
        import nuplan_factorization as F
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL, solver=F._RecordingOSQP())
        proxy = F._Proxy(qp.prob, "fresh_warm_xy")
        proxy.update(q=np.zeros(1), l=np.zeros(1), u=np.zeros(1))
        for status, kept in ((2, False), (1, True)):
            result = SimpleNamespace(info=SimpleNamespace(status_val=status), x=np.ones(3), y=np.ones(2))
            fresh = SimpleNamespace(setup=lambda *a, **k: None, warm_start=lambda **k: None,
                                    solve=lambda: result)
            proxy.prev = None
            with patch('nuplan_factorization.osqp.OSQP', return_value=fresh):
                proxy.solve()
            self.assertEqual(proxy.prev is not None, kept, status)


class BicycleReplay(unittest.TestCase):
    def test_in_step_emergency_stop_executes_braking_before_hold(self):
        from bicycle_closed_loop import rollout_bicycle
        from coupled_planner import coupled_brake
        states, targets = [], []
        def brake(scene, lon, lat, now):
            states.append(lon.copy())
            path, lateral = coupled_brake(MODEL, lon, lat)
            targets.append(path[0].copy())
            return path, lateral, {}
        scene = Scenario('stop', 0., .1, [], False, sim_T=.61)
        result = rollout_bicycle(SimpleNamespace(plan=brake), scene)
        self.assertGreater(result['peak_friction'], 0.)
        for state in states[1:]:
            np.testing.assert_allclose(state, targets[0], atol=2e-5, rtol=0.)

    def test_command_follows_the_planned_acceleration_ramp(self):
        import bicycle_closed_loop as B
        commands = []
        original = B.BicyclePlant.step
        def record(plant, a_cmd, delta, h, substeps=4):
            commands.append(a_cmd); return original(plant, a_cmd, delta, h, substeps=substeps)
        plan_lon = np.tile([0., 10., -1.6], (MODEL.N, 1))
        planner = SimpleNamespace(plan=lambda *a: (plan_lon, np.zeros((MODEL.N, 3)), {}))
        scn = Scenario("ramp", 0., 10., [], False, sim_T=0.2)
        with patch.object(B.BicyclePlant, 'step', record):
            B.rollout_bicycle(planner, scn)
        self.assertAlmostEqual(np.mean(commands[:20]), -0.8, places=6)     # ramp 0 -> -1.6
        self.assertLess(abs(commands[0]), 0.1)


class PrototypeTiming(unittest.TestCase):
    def test_direct_solver_is_judged_against_the_exact_optimum(self):
        import io, contextlib
        import direct_osqp_proto as study
        X = np.zeros((6, 41))
        def solved(*args, **kwargs):
            return X, "optimal", .001
        for direct_objective, expected in ((100. + 1e-6, 0), (105., 1)):
            with patch.object(study, "CoupledQP", return_value=SimpleNamespace(solve=solved, obj_val=110.)), \
                    patch.object(study, "DirectCoupledOSQP", return_value=SimpleNamespace(solve=solved, obj_val=direct_objective)), \
                    patch.object(study, "exact_objective", return_value=100.), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(study.main(), expected)
        self.assertIn("gap to the exact optimum", out.getvalue())

    def test_speedup_uses_only_jointly_accepted_instances(self):
        import io, contextlib
        import direct_osqp_proto as study
        X = np.zeros((6, 41))
        reference = iter([(X, "optimal", .002)] * 20 + [(X, "optimal_scs", .5) if i % 2 else (X, "optimal", .002)
                                                         for i in range(300)])
        fast = iter([(X, "optimal", .001)] * 20 + [(None, "infeasible_fast", .001) if i % 2 else (X, "optimal", .001)
                                                    for i in range(300)])
        cvx = SimpleNamespace(solve=lambda *a: next(reference), obj_val=1.)
        direct = SimpleNamespace(solve=lambda *a, **k: next(fast), obj_val=1.)
        out = io.StringIO()
        with patch.object(study, 'CoupledQP', return_value=cvx), \
                patch.object(study, 'DirectCoupledOSQP', return_value=direct), contextlib.redirect_stdout(out):
            study.main()
        self.assertIn("speedup (median): 2.0x", out.getvalue())          # the slow SCS solves excluded


class BicycleStopHold(unittest.TestCase):
    def test_held_brake_at_rest_applies_no_deceleration(self):
        import bicycle_closed_loop as B
        from bicycle import A_FRICTION
        from coupled_planner import coupled_brake
        plant = B.BicyclePlant(v=0.)
        self.assertEqual(plant.step(-A_FRICTION, 0., .1, substeps=1), (0., 0., 0.))
        planner = SimpleNamespace(plan=lambda scn, lon, lat, t: (*coupled_brake(MODEL, lon, lat), {}))
        result = B.rollout_bicycle(planner, Scenario("stop", 0., 3., [], False, sim_T=3.))
        self.assertLess(result["peak_friction"], 1.)                      # 8 m/s^2 < the 8.34 tyre budget
        self.assertFalse(result["friction_saturated"])

    def test_planned_stop_holds_the_brake(self):
        import bicycle_closed_loop as B
        from planners import brake_primitive
        def plan(scn, lon, lat, t):                                    # L4 stop from the current state
            return brake_primitive(MODEL, lon, -8., 8.), np.tile([lat[0], 0., 0.], (MODEL.N, 1)), {}
        scn = Scenario("E_stop", 0., 3., [], False, sim_T=3.0)
        original, plants, xs = B.BicyclePlant.__init__, [], []
        def tilted(plant, *a, **k):
            original(plant, *a, **k); plant.theta = 0.2                  # road speed is v * cos(theta)
            plants.append(plant)
        step = B.BicyclePlant.step
        def record(plant, *a, **k):
            out = step(plant, *a, **k); xs.append(plant.x); return out
        with patch.object(B.BicyclePlant, '__init__', tilted), patch.object(B.BicyclePlant, 'step', record):
            B.rollout_bicycle(SimpleNamespace(plan=plan), scn)
        self.assertEqual(plants[0].v, 0.)                                # held at rest
        self.assertLess(xs[-1] - xs[len(xs) // 2], 1e-6)                 # no creep in the second half


class LaneChangeFollower(unittest.TestCase):
    """A lane change in front of a faster follower must keep the follower's bound
    over the whole horizon, not only the QP's hard window (nuPlan 2026-11-27)."""

    def check(self, qp):
        from coupled_planner import merge_topology
        follower = Obstacle(-20., 10., ADJ_LANE)
        scn = Scenario("lc_follower", 0., 5., [Obstacle(25., 0., EGO_LANE), follower], True, sim_T=8.)
        homo, X = merge_topology(qp, scn, 0., 0., np.array([0., 5., 0., 0., 0., 0.]), ADJ_LANE, MODEL, 5.)
        if X is None:
            return                                                       # rejected: fine
        bound = np.array([follower.state((k + 1) * MODEL.dt)[0] + LON_MARGIN for k in range(MODEL.N)])
        entered = X[3, 1:] < ADJ_LANE / 2
        self.assertTrue(np.all(X[0, 1:][entered] >= bound[entered] - 1e-2))

    def test_direct_backend(self):
        from coupled_planner import DirectCoupledOSQP
        self.check(DirectCoupledOSQP(MODEL))

    def test_cvxpy_backend(self):
        from coupled_planner import CoupledQP
        self.check(CoupledQP(MODEL))

    def test_no_lane_change_in_front_of_a_follower_before_a_stop_line(self):
        # nuPlan 2026-11-27: a stop line across all lanes 23-26 m ahead, a faster
        # follower in the target lane; the old soft tail accepted the merge and the
        # ego stopped for the line in front of the follower
        from coupled_planner import merge_topology, DirectCoupledOSQP
        stop = SimpleNamespace(all_lanes=True, follows=False, state=lambda t: (25., 0., 0.))
        follower = Obstacle(-20., 10., ADJ_LANE)
        scn = Scenario("squeeze", 0., 5., [stop, follower], True, sim_T=8.)
        _, X = merge_topology(DirectCoupledOSQP(MODEL), scn, 0., 0.,
                              np.array([0., 5., 0., 0., 0., 0.]), ADJ_LANE, MODEL, 5.)
        if X is not None:
            bound = np.array([follower.state((k + 1) * MODEL.dt)[0] + LON_MARGIN for k in range(MODEL.N)])
            entered = X[3, 1:] < ADJ_LANE / 2
            self.assertTrue(np.all(X[0, 1:][entered] >= bound[entered] - 1e-2), "merged and was overrun")
            self.assertTrue(np.all(X[0, 1:] <= 25. - LON_MARGIN + 1e-2), "drove through the stop line")

    def test_staying_candidate_has_no_whole_horizon_bound(self):
        scn = Scenario("stay", 0., 5., [Obstacle(-20., 10., ADJ_LANE), Obstacle(-20., 10., EGO_LANE)], True)
        self.assertIsNone(build_homotopy(scn, 0., 0., EGO_LANE, MODEL, ego_l=0.).s_lb_hard)
        self.assertIsNotNone(build_homotopy(scn, 0., 0., ADJ_LANE, MODEL, ego_l=0.,
                                            current_lane=corridor_lane(0., ADJ_LANE)).s_lb_hard)


class ReviewSmallFixes(unittest.TestCase):
    def test_hold_model_does_not_slide_sideways_at_rest(self):
        from common import hold_acceleration
        lon, lat = hold_acceleration(np.array([0., .1, -5.]), np.array([0., .5, 1.]), .2)
        self.assertEqual(lon[1], 0.)
        self.assertEqual((lat[1], lat[2]), (0., 0.))
        self.assertLess(abs(lat[0]), .5 * .2)                          # moved only while moving

    def test_decoupled_shared_budget_plan_counts_as_feasible(self):
        import nuplan_analysis
        self.assertIn("optimal_lateral_settle", nuplan_analysis.FEASIBLE)
        self.assertNotIn("shared_budget_brake", nuplan_analysis.FEASIBLE)

    def test_decoupled_brake_through_settle_or_brake_is_an_intervention(self):
        # a coupled_brake stop after a feasible speed QP was labelled
        # 'optimal_shared_budget' (feasible) with aeb = False
        from planners import DecoupledBaseline
        p = DecoupledBaseline(MODEL)
        scn = Scenario("open", 0., 14., [], False)
        def failing(*a, **k):
            return None, "infeasible", 0.
        strong = np.zeros((MODEL.N, 3)); strong[:, 2] = -7.9            # leaves no lateral budget
        strong[:, 1] = np.maximum(0., 14. - 7.9 * MODEL.dt * np.arange(1, MODEL.N + 1))
        with patch.object(p.lat, "solve", side_effect=failing), \
                patch.object(p.lon, "solve", return_value=(strong, "optimal", 0.)):
            lon, lat, info = p.plan(scn, np.array([0., 14., -6.5]), np.array([0., -3.5, -2.5]), 0.)
        self.assertEqual(info["status"], "shared_budget_brake")
        self.assertTrue(info["aeb"])
        with patch.object(p.lat, "solve", side_effect=failing):
            _, _, info = p.plan(scn, np.array([0., 14., -4.]), np.array([0., -3.5, -2.5]), 0.)
        self.assertEqual(info["status"], "optimal_lateral_settle")
        self.assertFalse(info["aeb"])

    def test_single_fallback_stop_is_labelled_with_the_lane_the_ego_is_in(self):
        from coupled_planner import CoupledSingleFallback
        p = CoupledSingleFallback(MODEL)
        homo, _, _, _ = p._escape(Scenario("x", 0., 10., [], True), np.array([0., 10., 0.]),
                                  np.array([ADJ_LANE, 0., 0.]), 0., np.array([0., 10., 0., ADJ_LANE, 0., 0.]))
        self.assertEqual(homo.l_target, ADJ_LANE)

    def test_study_outputs_do_not_depend_on_the_cwd(self):
        import async_latency, async_rerun, ssc_compare
        here = os.path.dirname(os.path.abspath(async_latency.__file__))
        for module, name in ((async_latency, "async_latency.json"), (async_rerun, "async_tables.json"),
                             (ssc_compare, "ssc_compare.json")):
            self.assertEqual(module.OUT, os.path.join(here, name))


class FifteenthReviewFixes(unittest.TestCase):
    def test_async_brake_replay_counts_as_brake_hold(self):
        from async_coupled_planner import CoupledAsyncHAE
        p = CoupledAsyncHAE(MODEL)
        plans = iter([({"status": "hold_brake", "hold_brake": True}), ({"status": "hold_prev"}), ({"status": "hold_prev"})])
        def fake(scn, lon, lat, t):
            info = dict(next(plans))
            if info["status"] == "hold_brake":
                p._brake(np.array([0., 5., 0.]), np.zeros(3))        # a cycle that brakes
            return np.zeros((MODEL.N, 3)), np.zeros((MODEL.N, 3)), info
        with patch.object(p, "_plan", side_effect=fake):
            statuses = [p.plan(None, np.zeros(3), np.zeros(3), k * .2)[2] for k in range(3)]
        self.assertEqual([i["status"] for i in statuses], ["hold_brake", "hold_prev_brake", "hold_prev_brake"])
        self.assertTrue(all(i.get("hold_brake") for i in statuses))

    def test_ssc_brake_replay_is_a_native_emergency_brake(self):
        from ssc_planner import SSCPlanner
        p = SSCPlanner(MODEL)
        scn = Scenario("open", 0., 10., [], False)                    # the shifted stop stays safe
        with patch.object(p, "_candidate", return_value=None):
            _, _, first = p.plan(scn, np.array([0., 10., 0.]), np.zeros(3), 0.)
            _, _, second = p.plan(scn, p.prev[0][0], p.prev[1][0], .2)
        self.assertEqual(first["status"], "fallback_stop")
        self.assertEqual(second["status"], "fallback_previous_stop")    # unconditional
        self.assertTrue(second["aeb"])

    def test_standing_l4_relaunches_the_oracle_only_every_few_cycles(self):
        from async_coupled_planner import CoupledAsyncHAE
        p = CoupledAsyncHAE(MODEL)
        p.mode = 4
        calls = []
        orig = p._oracle.plan
        def counting(*a, **k):
            calls.append(1); return orig(*a, **k)
        wall = Obstacle(3., 0., EGO_LANE)
        scn = Scenario("wall", 0., 0., [wall], False)
        with patch.object(p._oracle, "plan", side_effect=counting):
            for k in range(10):
                p.plan(scn, np.array([0., 0., 0.]), np.zeros(3), k * .2)
        self.assertLessEqual(len(calls), 3)                              # was every other cycle

    def test_soft_constrained_builds_only_its_all_soft_qp(self):
        from coupled_planner import CoupledSoftConstrained
        self.assertEqual(CoupledSoftConstrained(MODEL).qp.k_hard, 0)

    def test_async_cvxpy_backend_first_cycle_is_flagged(self):
        import coupled_planner
        from async_coupled_planner import CoupledAsyncHAE
        with patch.object(coupled_planner, "QP_BACKEND", "cvxpy"):
            self.assertTrue(CoupledAsyncHAE(MODEL).FIRST_SOLVE_COMPILES)
        self.assertFalse(CoupledAsyncHAE(MODEL).FIRST_SOLVE_COMPILES)


class SixteenthReviewFixes(unittest.TestCase):
    def test_ssc_compare_counts_replayed_stops_as_previous(self):
        import ssc_compare
        with patch.object(ssc_compare, "INSTANCES", [["fallback_stop", "fallback_previous_stop", "optimal", "optimal"]]):
            status = ssc_compare.episode_statuses()
        self.assertEqual(status["fallback_previous_stop"], 1)
        import inspect
        self.assertIn('status["fallback_previous"] + status["fallback_previous_stop"]', inspect.getsource(ssc_compare.main))

    def test_ca_speed_cap_limits_only_the_increase(self):
        import nuplan_replay as R
        for a in (.01, -.01):
            p = R.Predicted(0., 28., a, 0., 0., 4.5, 0.)
            self.assertGreater(p.state(8.)[0], 28. * 8. - 1.)            # ~28 m/s either sign

    def test_standing_l4_takes_a_feasible_fast_escape_between_relaunches(self):
        from async_coupled_planner import CoupledAsyncHAE
        p = CoupledAsyncHAE(MODEL)
        p.mode, p.l4_wait = 4, 3
        feasible = np.zeros((6, MODEL.N + 1))
        def fast(scn, lon, t0, x6, mode, v):
            return (feasible, False) if mode == 3 else (None, mode == 4)
        with patch.object(p, "_fast_solve", side_effect=fast):
            _, _, info = p._plan(Scenario("x", 0., 0., [], False), np.zeros(3), np.zeros(3), 0.)
        self.assertEqual((info["status"], p.mode), ("escape_applied", 3))


class FourteenthReviewFixes(unittest.TestCase):
    def test_slightly_negative_entry_speed_is_not_infeasible_by_construction(self):
        from coupled_planner import DirectCoupledOSQP, CoupledQP
        stop = np.full(MODEL.N, .5)
        for qp in (DirectCoupledOSQP(MODEL), CoupledQP(MODEL)):
            X, status, _ = qp.solve(np.array([0., -.003, 0., 0., 0., 0.]), np.full(MODEL.N, -1e4), stop, 0., 0.,
                                    **({"backstop": False} if isinstance(qp, DirectCoupledOSQP) else {"backstop": False}))
            self.assertIsNotNone(X, (type(qp).__name__, status))

    def test_ssc_accepts_a_slightly_negative_entry_speed(self):
        from ssc_planner import SSCPlanner
        p = SSCPlanner(MODEL)
        scn = Scenario("stop", 0., 0., [Obstacle(8., 0., EGO_LANE)], False)
        _, _, info = p.plan(scn, np.array([0., -.003, 0.]), np.zeros(3), 0.)
        self.assertEqual(info["status"], "optimal")

    def test_backstop_goes_straight_to_the_exact_solver_on_its_own_problem(self):
        from coupled_planner import DirectCoupledOSQP, BACKSTOP_SOLVER
        qp = DirectCoupledOSQP(MODEL)
        x = np.array([0., 10., 0., 0., 0., 0.])
        _, status, _ = qp._backstop(x, np.full(40, -1e4), np.full(40, 1e4), 0., 10., -5., None, 0.)
        self.assertEqual(status, f"optimal_{BACKSTOP_SOLVER}")
        self.assertIsNot(qp._bk.prob, qp._bk.prob_exact)

    def test_async_primary_does_not_prepare_a_backstop(self):
        from async_coupled_planner import CoupledAsyncHAE
        import coupled_planner
        with patch.object(coupled_planner.DirectCoupledOSQP, "_backstop_problem") as build:
            CoupledAsyncHAE(MODEL)
        # the oracle's QP prepares one; the primary's must not (vacuous before:
        # _bk stays None after construction either way)
        self.assertEqual(build.call_count, 1)


class ThirteenthReviewFixes(unittest.TestCase):
    def test_coupled_failed_cycle_brake_is_labelled(self):
        from coupled_planner import CoupledSingleStage
        p = CoupledSingleStage(MODEL)
        wall = Obstacle(3., 0., EGO_LANE)                                  # nothing feasible
        scn = Scenario("wall", 0., 14., [wall, Obstacle(3., 0., ADJ_LANE)], True)
        lon, lat, info = p.plan(scn, np.array([0., 14., -7.]), np.array([-1., -2.5, -2.]), 0.)
        if lon[0, 2] != -7.:                                                 # not the held coast
            self.assertTrue(info["aeb"])
            self.assertEqual(info["status"], "shared_budget_brake")

    def test_async_exit_cycle_executes_the_nominal_plan(self):
        from async_coupled_planner import CoupledAsyncHAE
        p = CoupledAsyncHAE(MODEL)
        p.mode, p.clear_cycles = 3, 0
        nominal = np.zeros((6, MODEL.N + 1)); nominal[1] = 10.
        escape = np.zeros((6, MODEL.N + 1)); escape[1] = 3.
        def fast(scn, lon, t0, x6, mode, v):
            return (nominal if mode == 0 else escape), False
        with patch.object(p, "_fast_solve", side_effect=fast), \
                patch.object(p, "_stalled", return_value=False), patch.object(p, "_slow_progress", return_value=False):
            lon, lat, info = p._plan(Scenario("x", 0., 10., [], False), np.array([0., 10., 0.]), np.zeros(3), 0.)
        self.assertEqual(p.mode, 0)
        self.assertEqual(lon[0, 1], 10.)                                     # nominal, not the L3 plan

    def test_cooldown_suppresses_the_documented_number_of_cycles(self):
        import inspect
        from async_coupled_planner import CoupledAsyncHAE
        self.assertIn("self.cooldown = self.COOLDOWN + 1", inspect.getsource(CoupledAsyncHAE))

    def test_async_topology_runs_on_the_cvxpy_backend(self):
        import coupled_planner
        from async_coupled_planner import CoupledAsyncHAE
        with patch.object(coupled_planner, "QP_BACKEND", "cvxpy"):
            p = CoupledAsyncHAE(MODEL)
        p._fast_topology(Scenario("open", 0., 10., [], True), 0., 0., np.array([0., 10., 0., 0., 0., 0.]), 10.)


class SweptFollowerBound(unittest.TestCase):
    def test_follower_leaving_the_lane_test_later_keeps_its_bound(self):
        # follower in the ego lane that drifts out of the lane test after 2 s
        follower = Obstacle(-15., 10., EGO_LANE, t_cut=2., lane1=ADJ_LANE)
        scn = Scenario("swept", 0., 10., [follower], False)
        h = build_homotopy(scn, 0., 0., EGO_LANE, MODEL, swept=True, current_lane=EGO_LANE)
        self.assertGreater(h.s_lb[0], -100.)                               # the follower's bound

    def test_follower_entering_the_lane_late_is_frozen_at_its_t0_station(self):
        # a faster adjacent follower entering the ego-lane test at
        # a late step became a wall ~60 m ahead of the ego from step 0
        follower = Obstacle(-10., 20., ADJ_LANE, t_cut=5., lane1=EGO_LANE)
        scn = Scenario("swept", 0., 10., [follower], False)
        h = build_homotopy(scn, 0., 0., EGO_LANE, MODEL, swept=True, current_lane=EGO_LANE)
        self.assertAlmostEqual(h.s_lb[0], follower.state(MODEL.dt)[0] + LON_MARGIN)
        self.assertLess(h.s_lb[0], 5.)                                     # not a wall far ahead
        self.assertTrue(np.all(h.s_lb == h.s_lb[0]))


class ReachMaxFeasible(unittest.TestCase):
    def test_capped_bound_is_reachable_by_the_tightened_qp(self):
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL)
        for v0, al0 in ((33., 0.), (32.5, 0.)):
            x6 = np.array([0., v0, 0., 0., 0., al0])
            lb = S.reach_max(x6[:3], MODEL)
            X, status, _ = qp.solve(x6, lb, np.full(MODEL.N, 1e4), 0., 33.)
            self.assertIsNotNone(X, (v0, al0, status))


class SSCCandidateCost(unittest.TestCase):
    def test_candidate_ranking_includes_the_jerk_term(self):
        from ssc_planner import SSCPlanner
        p = SSCPlanner(MODEL)
        scn = Scenario("open", 0., 10., [], True)
        x_lon, x_lat = np.array([0., 10., 0.]), np.array([0., 0., 0.])
        cost, lon, lat = p._candidate(scn, x_lon, x_lat, 0., ADJ_LANE, 10.)
        dt = MODEL.dt
        tracking = 5. * np.sum((lon[:, 1] - 10.) ** 2) + 4. * np.sum((lat[:, 0] - ADJ_LANE) ** 2)
        jerk = 0.1 * (np.sum((np.diff(np.r_[0., lon[:, 2]]) / dt) ** 2) + np.sum((np.diff(np.r_[0., lat[:, 2]]) / dt) ** 2))
        self.assertGreater(jerk, 0.)
        self.assertAlmostEqual(cost, tracking + jerk, places=6)


class AsyncL3Exit(unittest.TestCase):
    def test_async_leaves_l3_without_hysteresis_and_does_not_stall(self):
        # scenario A seed 2: with a 5-cycle hysteresis for L3 the ego braked to a
        # standstill behind a moving leader (deadlock); synchronous HAE succeeds
        from benchmark import rollout
        from async_coupled_planner import CoupledAsyncHAE
        r = rollout(CoupledAsyncHAE(MODEL), S.make_scenario_A(rng=np.random.default_rng(2), noise=.2))
        self.assertFalse(r["deadlock"])
        self.assertTrue(r["success"])
        self.assertEqual((CoupledAsyncHAE.CLEAR_CYCLES_L3, CoupledAsyncHAE.CLEAR_CYCLES), (1, 5))


class TwelfthReviewFixes(unittest.TestCase):
    def test_entry_lateral_accel_decays_back_to_the_steering_cap(self):
        from coupled_planner import dynamic_bounds, steering_caps
        x0 = np.array([0., 10., 0., 0., 0., 7.])
        cap, jcap = steering_caps(x0, 10., 8.)
        lat = dynamic_bounds(x0, -5., 3., 5., cap, jcap, MODEL.dt, MODEL.N + 1)[3]
        self.assertGreaterEqual(lat[0], 7.)                               # entry admitted
        self.assertAlmostEqual(lat[-1], cap)                              # not the whole horizon
        self.assertLess(cap, 5.2)

    def test_one_flipped_latest_yaw_does_not_turn_the_heading(self):
        from nuplan_replay import axial_median
        yaw = np.r_[np.zeros(5), np.pi]
        self.assertAlmostEqual(axial_median(yaw, directed=True), 0., places=9)

    def test_async_primary_runs_on_the_cvxpy_backend(self):
        import coupled_planner
        from async_coupled_planner import CoupledAsyncHAE
        with patch.object(coupled_planner, "QP_BACKEND", "cvxpy"):
            p = CoupledAsyncHAE(MODEL)
        scn = Scenario("open", 0., 10., [], False)
        lon, lat, info = p.plan(scn, np.array([0., 10., 0.]), np.zeros(3), 0.)
        self.assertEqual(lon.shape, (MODEL.N, 3))

    def test_async_escape_delay_is_fixed_by_default(self):
        from async_coupled_planner import CoupledAsyncHAE
        self.assertEqual(CoupledAsyncHAE.ESCAPE_MS, 100.)


class GoldenWrapperWrites(unittest.TestCase):
    def test_resets_reach_the_wrapped_planner_and_strict_raises_off_plan(self):
        import golden
        from invariants import InvariantViolation
        inner = SimpleNamespace(stagnation=5, plan=lambda *a: (np.array([[2., 10., 0.]] * 40), np.zeros((40, 3)), {}))
        w = golden.Watched(inner, "probe")
        w.stagnation = 0
        self.assertEqual(inner.stagnation, 0)
        with patch.dict("os.environ", {"HAE_STRICT": "1"}):
            w = golden.Watched(inner, "probe")
            w.plan(None, [0., 10., 0.], np.zeros(3), 0.)
            with self.assertRaises(InvariantViolation):
                w.plan(None, [2.3, 10., 0.], np.zeros(3), .2)


class GammaVsContact(unittest.TestCase):
    def test_outside_gamma_is_not_necessarily_a_contact(self):
        from reachability import (certified_stop, contact_unavoidable, worst_stop_distance,
                                  nominal_stop_distance, best_stop_distance)
        from common import LON_HALF
        gap = worst_stop_distance(10.) + LON_HALF + 1.            # between the two boundaries
        self.assertFalse(certified_stop(gap, 10.))
        self.assertFalse(contact_unavoidable(gap, 10.))
        # a gap the NOMINAL stop clears is not "unavoidable" (3b8feea used D_wc)
        self.assertFalse(contact_unavoidable(nominal_stop_distance(10.) + LON_HALF + .1, 10.))
        self.assertTrue(contact_unavoidable(best_stop_distance(10.) + LON_HALF - .1, 10.))
        self.assertAlmostEqual(best_stop_distance(.1), -.2)
        self.assertFalse(contact_unavoidable(4.4, .1))


class LatencyWarmup(unittest.TestCase):
    def test_first_cycle_of_each_episode_is_left_out_of_latency(self):
        import benchmark
        def fake(planner, scn):
            return dict(success=True, latencies=[100., 1., 1., 1.], max_jerk=0., iso_lon=0., iso_lat=0.,
                        escaped=False, aeb=False, escape_levels_used=[])
        with patch.object(benchmark, "rollout", side_effect=fake):
            r = benchmark.aggregate(lambda m: SimpleNamespace(plan=lambda *a: None, FIRST_SOLVE_COMPILES=True),
                                    S.make_scenario_A, n_mc=3)
            kept = benchmark.aggregate(lambda m: SimpleNamespace(plan=lambda *a: None), S.make_scenario_A, n_mc=3)
        self.assertEqual(r["p99"], 1.)                                      # compile cycle excluded
        self.assertGreater(kept["p99"], 1.)                                 # no compile: every cycle counts

    def test_rollout_clears_the_prediction_memo_each_cycle(self):
        from benchmark import rollout
        sizes = []
        def plan(scn, lon, lat, t):
            sizes.append(len(scn.__dict__.get("_state_cache", {})))
            S.ob_state(scn, scn.obstacles[0], t + .2)
            return (np.tile([lon[0] + 2., 10., 0.], (MODEL.N, 1)), np.tile([lat[0], 0., 0.], (MODEL.N, 1)),
                    {"latency_ms": 0.})
        scn = Scenario("memo", 0., 10., [Obstacle(200., 10., EGO_LANE)], False, sim_T=1.)
        rollout(SimpleNamespace(plan=plan, m=MODEL), scn)
        self.assertEqual(set(sizes), {0})


class ExecutedJerkMetric(unittest.TestCase):
    def test_peak_jerk_is_not_capped_by_a_rate_limit(self):
        # the recorded acceleration was
        # rate-limited to 8, so an executed -5 step read as jerk 8
        from benchmark import rollout
        def plan(scn, lon, lat, t):
            a = -5. if t > .5 else 0.
            v = max(0., lon[1] + a * .2)
            row = np.array([lon[0] + .2 * (lon[1] + v) / 2, v, a if v > 0 else 0.])
            return np.tile(row, (MODEL.N, 1)), np.tile([lat[0], 0., 0.], (MODEL.N, 1)), {"latency_ms": 0.}
        scn = Scenario("jerk", 0., 10., [], False, sim_T=2.)
        r = rollout(SimpleNamespace(plan=plan, m=MODEL), scn)
        self.assertAlmostEqual(r["max_jerk"], 25., places=6)

    def test_the_at_rest_reset_is_not_counted(self):
        from common import peak_jerk
        self.assertEqual(peak_jerk([0., -1., -2., 0.], .2, speed=[1., .8, .4, 0.]), 5.)
        self.assertEqual(peak_jerk([0., -1., -2., 0.], .2), 10.)              # without speed: counted

    def test_nuplan_and_bicycle_use_the_same_jerk_definition(self):
        import inspect, nuplan_replay, bicycle_closed_loop
        for module in (nuplan_replay, bicycle_closed_loop):
            self.assertIn("peak_jerk(np.r_[0.0, a_hist]", inspect.getsource(module))
            self.assertIn("speed=np.r_[scn.ego_v, v_hist]", inspect.getsource(module))


class NuplanEscapeTiming(unittest.TestCase):
    def test_safety_matrix_uses_a_fixed_escape_delay(self):
        preserve_replay_globals(self)
        import nuplan_replay as R
        from async_coupled_planner import CoupledAsyncHAE
        saved = CoupledAsyncHAE.ESCAPE_MS
        try:
            R._init(dict(d0=R.DEFAULT_D0))
            self.assertEqual(CoupledAsyncHAE.ESCAPE_MS, 100.)
            R._init(dict(d0=R.DEFAULT_D0, escape_ms=0.))
            self.assertIsNone(CoupledAsyncHAE.ESCAPE_MS)               # wall clock on request
        finally:
            CoupledAsyncHAE.ESCAPE_MS = saved


class CoupledCostIndexing(unittest.TestCase):
    """Tracking / HAE costs on the predicted states X[:, 1..N], like the corridor
    rows (X[:, 0] was penalized and X[:, N] untracked)."""

    def test_direct_backend_tracks_the_predicted_states(self):
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL)
        N = MODEL.N
        self.assertIn(6 * N + 1, qp.iq_v)                    # terminal speed tracked
        self.assertNotIn(1, qp.iq_v)                         # fixed initial state not
        self.assertEqual(qp.Pd[1], 0.)
        self.assertGreater(qp.Pd[6 * N + 1], 0.)

    def test_cvxpy_backend_objective_depends_on_the_terminal_state(self):
        from coupled_planner import CoupledQP
        qp = CoupledQP(MODEL)
        X, _, _ = qp.solve(np.array([0., 10., 0., 0., 0., 0.]), np.full(MODEL.N, -1e4),
                           np.full(MODEL.N, 1e4), 0., 15.)
        self.assertIsNotNone(X)
        base = float(qp.prob.objective.value)
        Xv = qp.X.value.copy(); Xv[1, -1] += 1.; qp.X.value = Xv
        self.assertNotAlmostEqual(float(qp.prob.objective.value), base, places=3)
        Xv[1, -1] -= 1.; Xv[1, 0] += 1.; qp.X.value = Xv
        self.assertAlmostEqual(float(qp.prob.objective.value), base, places=6)


class CoupledBrakeStoppingDistance(unittest.TestCase):
    """L4 never gives up stopping distance for the heading bound or lateral
    continuity (a reduced-braking variant stopped up to
    48 m later, or not at all within the horizon, and was reverted)."""

    def test_random_entries_stop_close_to_the_straight_line_stop(self):
        from coupled_planner import coupled_brake, brake_primitive
        rng = np.random.default_rng(0)
        for _ in range(300):
            vs = rng.uniform(.5, 20.)
            lon0 = np.array([0., vs, rng.uniform(-8., 3.)])
            lat0 = np.array([0., rng.uniform(-1., 1.) * .3 * vs, rng.uniform(-3., 3.)])
            lon, lat = coupled_brake(MODEL, lon0, lat0)
            straight = brake_primitive(MODEL, lon0, -8., 8.)[-1, 0]
            self.assertEqual(lon[-1, 1], 0.)
            self.assertLessEqual(lon[-1, 0], 1.4 * straight + .5, (lon0, lat0))
            self.assertTrue(np.all(budget_norm(lon[:, 2], lat[:, 2]) <= 8. + 1e-9))

    def test_review_case_stops_promptly(self):
        from coupled_planner import coupled_brake
        lon, lat = coupled_brake(MODEL, np.array([0., 18.47, -1.69]), np.array([-1.06, -3.86, -2.18]))
        self.assertEqual(lon[-1, 1], 0.)
        self.assertLess(lon[-1, 0], 30.)                                        # max braking ~21 m

    def test_feasible_case_still_brakes_at_the_maximum(self):
        from coupled_planner import coupled_brake
        lon, lat = coupled_brake(MODEL, np.array([0., 16.7, 0.]), np.array([0., .1, 0.]))
        self.assertLess(lon[-1, 0], 26.)                                         # ~25.45 m


class OctagonBudget(unittest.TestCase):
    """The shared acceleration budget is the regular octagon inscribed in the friction
    circle a_s^2 + a_l^2 <= 8^2 (rows |a_s| + T|a_l| <= 8 and T|a_s| + |a_l| <= 8)."""

    def test_octagon_is_inscribed_with_vertices_on_the_circle(self):
        rng = np.random.default_rng(0)
        pts = rng.uniform(-8., 8., (20000, 2))
        inside = budget_norm(pts[:, 0], pts[:, 1]) <= 8.
        self.assertTrue(inside.any() and (~inside).any())
        self.assertTrue(np.all(np.hypot(pts[inside, 0], pts[inside, 1]) <= 8. + 1e-12))   # inside the circle
        for k in range(8):                                                # vertices at 0, 45, ... deg
            angle = k * np.pi / 4
            self.assertAlmostEqual(float(budget_norm(8. * np.cos(angle), 8. * np.sin(angle))), 8.)
        # edge midpoints (22.5 deg + k 45 deg) sit at 8 cos 22.5 deg: at most 7.6 % conservative
        mid = 8. * np.cos(np.pi / 8)
        self.assertAlmostEqual(float(budget_norm(mid * np.cos(np.pi / 8), mid * np.sin(np.pi / 8))), 8.)
        self.assertAlmostEqual(1. - mid / 8., 0.0761, places=3)

    def test_budget_room_is_the_boundary_of_the_octagon(self):
        for y in np.linspace(-8., 8., 33):
            self.assertAlmostEqual(float(budget_norm(budget_room(y), y)), 8.)
        self.assertAlmostEqual(float(budget_room(3.)), 8. - 3. * np.tan(np.pi / 8))   # 6.757, the diamond gave 5
        self.assertLess(float(budget_room(8.5)), 0.)                                  # no room at all

    def test_direct_osqp_rows_are_the_octagon(self):
        from coupled_planner import DirectCoupledOSQP, A_BUDGET
        qp = DirectCoupledOSQP(MODEL)
        rows = qp.r_budget[:8]                                            # the eight rows of state k = 0
        coeffs = qp.A[rows][:, [2, 5]].toarray()                          # (a_s, a_l) columns of x_0
        self.assertTrue(np.all(qp.u[rows] == A_BUDGET))
        rng = np.random.default_rng(1)
        for a_s, a_l in rng.uniform(-9., 9., (4000, 2)):
            self.assertEqual(bool(np.all(coeffs @ np.array([a_s, a_l]) <= A_BUDGET)),
                             float(budget_norm(a_s, a_l)) <= A_BUDGET)

    def test_budget_cap_relaxes_by_the_entry_octagonal_norm(self):
        from coupled_planner import budget_cap
        cap = budget_cap(-8., 3., 5., 5.36, MODEL.dt, 6)
        self.assertAlmostEqual(cap[0], 8. + 3. * np.tan(np.pi / 8))       # entry norm 9.24
        self.assertEqual(cap[-1], 8.)                                     # decays to the budget
        self.assertTrue(np.all(np.diff(cap) <= 0.))
        np.testing.assert_array_equal(budget_cap(-5., 3., 5., 5.36, MODEL.dt, 3), np.full(3, 8.))

    def test_both_qp_backends_hold_the_binding_budget(self):
        # a stopped lead 30 m ahead at 15 m/s with the adjacent lane as target: the
        # emergency QP (amin = -8) brakes and steers, and the budget binds (7.95 = 8 - margin)
        from coupled_planner import DirectCoupledOSQP, CoupledQP
        h = build_homotopy(scene([Obstacle(s0=30., v=0., lane0=EGO_LANE)]), 0., 0., ADJ_LANE, MODEL)
        x6 = np.array([0., 15., 0., 0., 0., 0.])
        Xd, _, _ = DirectCoupledOSQP(MODEL).solve(x6, h.s_lb, h.s_ub, ADJ_LANE, 0., amin=-8., backstop=False)
        Xr, _, _ = CoupledQP(MODEL).solve(x6, h.s_lb, h.s_ub, ADJ_LANE, 0., amin=-8.)
        for X in (Xd, Xr):
            self.assertIsNotNone(X)
            norm = budget_norm(X[2], X[5])
            self.assertLessEqual(float(norm.max()), 8. + 5e-3)
            self.assertGreater(float(norm.max()), 7.9)                    # binding, not slack
            self.assertGreater(float(np.abs(X[5]).max()), 1.)             # with a lateral demand


class DecoupledBudget(unittest.TestCase):
    def test_aeb_keeps_the_shared_budget(self):
        # golden set 2026-11-27: AEB at -8 with the lateral plan still at up to 4
        from planners import DecoupledBaseline
        p = DecoupledBaseline(MODEL)
        p.aeb_latched = True
        wall = Obstacle(8., 0., EGO_LANE)                                  # speed stage infeasible
        scn = Scenario("aeb", 0., 14., [wall, Obstacle(8., 0., ADJ_LANE)], True)
        lon, lat, info = p.plan(scn, np.array([0., 14., 0.]), np.array([-1., -2., -1.5]), 0.)
        self.assertTrue(info["aeb"])
        self.assertLessEqual(float(np.max(budget_norm(lon[:, 2], lat[:, 2]))), 8. + 1e-9)

    def test_budget_check_tolerates_solver_residue(self):
        from planners import within_budget
        lon, lat = np.zeros((MODEL.N, 3)), np.zeros((MODEL.N, 3))
        # on the octagon's boundary (a_l = 3 leaves 6.757) plus OSQP residue
        lon[:, 2], lat[:, 2] = -(float(budget_room(3.)) + 4e-4), 3.0003
        self.assertTrue(within_budget(lon, lat))
        lat[:, 2] = 3.1
        self.assertFalse(within_budget(lon, lat))

    def test_backstop_status_names_the_solver_and_counts_as_feasible(self):
        import coupled_planner, nuplan_analysis
        self.assertIn(f"optimal_{coupled_planner.BACKSTOP_SOLVER}", nuplan_analysis.FEASIBLE)

    def test_lateral_box_leaves_the_longitudinal_floor(self):
        from planners import DecoupledBaseline
        p = DecoupledBaseline(MODEL)
        self.assertLessEqual(float(budget_norm(5.0, p.lat.a_max)), 8.0 + 1e-12)

    def test_axis_baselines_share_the_lateral_box_of_the_coupled_qp(self):
        from coupled_planner import axis_lateral_box, steering_caps
        import ssc_planner
        from planners import DecoupledBaseline
        box = axis_lateral_box()
        self.assertAlmostEqual(box, steering_caps(np.zeros(6), 0., 8.)[0])      # the steering cap, 5.11
        self.assertLess(box, float(budget_room(5.0)))                           # octagon corner 5.93 is looser
        self.assertEqual(ssc_planner.A_LAT_MAX, box)
        p = DecoupledBaseline(MODEL)
        self.assertEqual((p.lat.a_min, p.lat.a_max), (-box, box))
        for a_s in (-5., 3.):                                                   # box corners stay in the octagon
            self.assertLessEqual(float(budget_norm(a_s, box)), 8.0)


class Invariants(unittest.TestCase):
    def test_valid_steps_pass(self):
        from invariants import step_violations
        from common import hold_acceleration
        from planners import brake_primitive
        x = np.array([0., 10., 1.])
        self.assertEqual(step_violations(x, np.zeros(3), MODEL.propagate(x, np.full(40, -3.))[0], np.zeros(3), .2), [])
        stop = brake_primitive(MODEL, np.array([0., 1., -2.]), -8., 8.)[0]
        self.assertEqual(step_violations([0., 1., -2.], np.zeros(3), stop, np.zeros(3), .2), [])
        lon, lat = hold_acceleration(np.array([0., 10., -5.]), np.array([1., .5, 0.]), .2)
        self.assertEqual(step_violations([0., 10., -5.], [1., .5, 0.], lon, lat, .2), [])

    def test_known_defect_classes_are_caught(self):
        from invariants import step_violations
        self.assertIn("lat_velocity_jump", step_violations([0, 10, 0], [1, 1, 0], [2, 10, 0], [1, 0, 0], .2))
        self.assertIn("reverse", step_violations([0, .05, 0], [0, 0, 0], [0, -.15, -1], [0, 0, 0], .2))
        self.assertIn("lon_position_jump", step_violations([0, 10, 0], [0, 0, 0], [2.2, 10, 0], [0, 0, 0], .2))
        self.assertIn("budget", step_violations([0, 10, -7], [0, 0, -1], [2, 8.6, -7.5], [0, -.2, -2.], .2))

    def test_reverse_tolerance_matches_plan_acceptance(self):
        from invariants import step_violations
        self.assertNotIn("reverse", step_violations([0, 1e-4, -5e-4], [0, 0, 0], [1e-5, -3e-4, -2e-3], [0, 0, 0], .2))
        self.assertIn("reverse", step_violations([0, .01, -.1], [0, 0, 0], [0, -.01, -.1], [0, 0, 0], .2))
        # an accepted plan's -3 mm/s at standstill is within the acceptance tolerance
        self.assertNotIn("reverse", step_violations([0, 0., 0], [0, 0, 0], [-3e-4, -3e-3, 0], [0, 0, 0], .2))
        # sustained slow creep backwards (-4 mm/s) is caught by the cumulative check
        from invariants import StepMonitor
        monitor = StepMonitor("creep")
        x = 0.
        for k in range(20):
            monitor.check([x, -4e-3, 0], [0, 0, 0], [x - 8e-4, -4e-3, 0], [0, 0, 0], .2, k * .2)
            x -= 8e-4
        self.assertEqual(monitor.counts["reverse_drift"], 1)
        # a standstill jitter of +-2.5 mm (net ~0) is not a drift
        jitter = StepMonitor("jitter")
        for k in range(40):
            a, b = (.005, .0025) if k % 2 == 0 else (.0025, .005)
            jitter.check([a, 0., 0], [0, 0, 0], [b, 0., 0], [0, 0, 0], .2, k * .2)
        self.assertNotIn("reverse_drift", jitter.counts)

    def test_strict_mode_raises(self):
        from invariants import StepMonitor, InvariantViolation
        with patch.dict("os.environ", {"HAE_STRICT": "1"}):
            monitor = StepMonitor("probe")
            with self.assertRaises(InvariantViolation):
                monitor.check([0, 10, 0], [1, 1, 0], [2, 10, 0], [1, 0, 0], .2, 0.)

    def test_stop_inside_a_step_must_be_physically_reachable(self):
        from invariants import step_violations
        z = np.zeros(3)
        self.assertTrue(step_violations([0, 10, 0], z, [2., 0, 0], z, .2))        # 10 m/s -> rest in 0.2 s
        self.assertTrue(step_violations([0, 16.7, 0], z, [1.67, 0, 0], z, .2))
        self.assertEqual(step_violations([0, 1.4, -8], z, [.14, 0, 0], z, .2), [])

    def test_golden_nuplan_wraps_planner_instances_not_classes(self):
        import golden
        import nuplan_replay as R
        built = []
        def run_log(db):
            built.append(R.make_planners(["no_hae"])["no_hae"](MODEL, v_des=10.))
            return [], {}, "log", "place"
        with patch("glob.glob", return_value=["x.db"]), patch.object(R, "_init"), \
                patch.object(R, "run_log", side_effect=run_log):
            result = golden._nuplan(1)
        self.assertIsInstance(built[0], golden.Watched)
        self.assertIn("no_hae", result["_invariants"])

    def test_golden_wrapper_flags_a_state_off_the_previous_plan(self):
        import golden
        row = np.array([[2., 10., 0.]] * 40)
        inner = SimpleNamespace(plan=lambda *a: (row, np.zeros((40, 3)), {}))
        w = golden.Watched(inner, "probe")
        w.plan(None, [0., 10., 0.], np.zeros(3), 0.)
        w.plan(None, [2., 10., 0.], np.zeros(3), .2)                       # = planned row: fine
        self.assertNotIn("off_plan", w.monitor.counts)
        w.plan(None, [2.3, 10., 0.], np.zeros(3), .4)                      # substituted state
        self.assertEqual(w.monitor.counts["off_plan"], 1)

    def test_golden_wrapper_resets_between_windows(self):
        import golden
        inner = SimpleNamespace(plan=lambda *a: (np.zeros((40, 3)), np.zeros((40, 3)), {}))
        w = golden.Watched(inner, "probe")
        w.plan(None, [5., 1., 0.], np.zeros(3), 3.)
        w.plan(None, [0., 1., 0.], np.zeros(3), 0.)                         # next window from t = 0
        self.assertFalse(w.monitor.violated)


class Reachability(unittest.TestCase):
    def test_closed_form_stop_distance_matches_numeric(self):
        import reachability as R
        for v in (5., 16.7, 25.):
            closed = R.l4_profile(v, 0., 0.)[1]
            numeric = R.numeric_stop_distance(v, 0., 0.)
            self.assertAlmostEqual(closed, numeric, delta=0.02)

    def test_boundary_grows_with_speed_and_exceeds_nominal(self):
        import reachability as R
        g = [R.g_star(v) for v in (5., 10., 16.7, 25.)]
        self.assertTrue(np.all(np.diff(g) > 0))
        self.assertGreater(R.worst_stop_distance(16.7), R.nominal_stop_distance(16.7))
        self.assertAlmostEqual(R.nominal_stop_distance(16.7), 25.45, delta=0.01)


class ReachEnvelope(unittest.TestCase):
    """TripleIntegrator.reach_envelope and the solve-time pre-check built on it."""

    def test_envelope_brackets_every_feasible_plan(self):
        from coupled_planner import accel_floor, accel_ceiling
        rng = np.random.default_rng(0)
        dt, N, J = MODEL.dt, MODEL.N, 5.0
        checked = 0
        for _ in range(300):
            x0 = np.array([0., rng.uniform(0., 25.), rng.uniform(-6., 3.)])
            amin = rng.choice([-5., -8.])
            floor, ceil = accel_floor(x0[2], amin, J, dt, N + 1), accel_ceiling(x0[2], 3., J, dt, N + 1)
            lo, hi = MODEL.reach_envelope(x0, floor, ceil, J)
            for _ in range(20):
                a, v, U = x0[2], x0[1], np.empty(N)
                ok = True
                for k in range(N):
                    a_next = float(np.clip(a + rng.uniform(-J, J) * dt, floor[k + 1], ceil[k + 1]))
                    U[k] = (a_next - a) / dt
                    v += a * dt + 0.5 * U[k] * dt ** 2
                    ok &= v >= 0.0
                    a = a_next
                if ok:
                    p = MODEL.propagate(x0, U)[:, 0]
                    self.assertTrue(np.all(p >= lo - 1e-9) and np.all(p <= hi + 1e-9))
                    checked += 1
        self.assertGreater(checked, 500)

    def test_unreachable_corridor_skips_the_solver(self):
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL, prepare_backstop=False)
        x6 = np.array([0., 15., 0., 0., 0., 0.])
        free = np.full(MODEL.N, 1e4)
        ub = free.copy(); ub[:qp.k_hard] = 5.0          # a wall 5 m ahead at 15 m/s: no braking law stops in time
        with patch.object(qp.prob, "solve", side_effect=AssertionError("solver must not run")):
            X, status, _ = qp.solve(x6, -free, ub, 0., 15., backstop=False)
        self.assertIsNone(X)
        self.assertEqual(status, "infeasible_fast")
        self.assertEqual(qp.obj_val, np.inf)

    def test_reachable_corridor_still_solves(self):
        from coupled_planner import DirectCoupledOSQP
        qp = DirectCoupledOSQP(MODEL, prepare_backstop=False)
        x6 = np.array([0., 15., 0., 0., 0., 0.])
        free = np.full(MODEL.N, 1e4)
        ub = free.copy(); ub[:qp.k_hard] = 60.0         # 60 m ahead: stoppable (nominal stop ~ 22 m)
        X, status, _ = qp.solve(x6, -free, ub, 0., 10., backstop=False)
        self.assertIsNotNone(X)
        self.assertEqual(status, "optimal")


class ReplayHelpers(unittest.TestCase):
    def test_official_nuplan_baselines_are_selectable(self):
        import nuplan_replay as replay
        from nuplan_official_baselines import IDMPlannerAdapter, SimplePlannerAdapter
        planners = replay.make_planners(["simple_planner", "idm_planner"])
        self.assertIs(planners["simple_planner"], SimplePlannerAdapter)
        self.assertIs(planners["idm_planner"], IDMPlannerAdapter)

    def test_official_baseline_adapters_follow_custom_replay_contract(self):
        import nuplan_replay as replay
        from nuplan_official_baselines import (
            IDMPlannerAdapter, SimplePlannerAdapter, _load_official_api,
        )
        try:
            _load_official_api()
        except RuntimeError as exc:
            self.skipTest(str(exc))

        ref = replay.RefLine(np.array([[0., 0.], [10., 0.], [300., 0.]]), 0., 0.)
        def replay_scene(obstacles):
            result = Scenario("official-planner-test", 0., 10., obstacles, False,
                              sim_T=8., desired_speed=15.)
            result.ref, result.sgn = ref, 1.
            return result

        lon0, lat0 = np.array([0., 10., 0.]), np.zeros(3)
        simple = SimplePlannerAdapter(MODEL, v_des=15.).plan(replay_scene([]), lon0, lat0, 0.)
        free = IDMPlannerAdapter(MODEL, v_des=15.).plan(replay_scene([]), lon0, lat0, 0.)
        lead = replay.Predicted(25., 0., 0., 0., 0., 4.5, 0., W=2., dpsi=0.)
        following = IDMPlannerAdapter(MODEL, v_des=15.).plan(replay_scene([lead]), lon0, lat0, 0.)

        for lon, lat, info in (simple, free, following):
            self.assertEqual(lon.shape, (MODEL.N, 3))
            self.assertEqual(lat.shape, (MODEL.N, 3))
            self.assertTrue(np.all(np.isfinite(lon)))
            self.assertTrue(np.all(np.isfinite(lat)))
            self.assertIn("latency_ms", info)
        self.assertLess(following[0][0, 1], free[0][0, 1])

    def test_noncanonical_replay_requires_output(self):
        from unittest.mock import patch
        import nuplan_replay as replay
        for option in (['--logs', '1'], ['--planners', 'hae'], ['--lat-buffer', '0.31'],
                   ['--d0', '1.001'], ['--d0', '1.66']):
            with self.subTest(option=option), patch('sys.argv', ['replay', *option]), self.assertRaises(SystemExit) as error:
                replay.main()
            self.assertEqual(error.exception.code, 2)

    def test_partial_analysis_preserves_archive(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import nuplan_analysis as analysis
        summary = dict(windows=1, logs=1, skipped=0, lane_change_allowed=0, planners={})
        with tempfile.TemporaryDirectory() as root:
            results = Path(root, 'nuplan_results')
            results.mkdir()
            archive = results / 'analysis.json'
            archive.write_text('original')
            with patch.object(analysis, 'HERE', root), patch.object(analysis, 'analyse', return_value=summary), patch('sys.argv', ['analysis', 'subset.json']):
                analysis.main()
            self.assertEqual(archive.read_text(), 'original')

    def test_shift_places_facing_end(self):
        import nuplan_replay as replay
        self.assertAlmostEqual(replay._shift(12.8, True), (12.8 - common.CAR_LEN) / 2)
        self.assertAlmostEqual(replay._shift(12.8, False), -replay._shift(12.8, True))
        self.assertLess(replay._shift(0.8, True), 0.)           # short object: no car-length margin

    def test_cv_estimate_recovers_constant_velocity(self):
        import nuplan_replay as replay
        t = np.arange(-1.0, 0.01, 0.05)
        hist = list(zip(t, 3. + 7. * t, 0.5 - 0.2 * t))
        s, v, a, l, ld = replay.estimate(hist, 0., 1)
        self.assertAlmostEqual(v, 7.); self.assertAlmostEqual(ld, -0.2); self.assertEqual(a, 0.)
        _, v2, a2, _, _ = replay.estimate([(tt, tt ** 2, 0.) for tt in t], 0., 2)
        self.assertAlmostEqual(a2, 2.); self.assertAlmostEqual(v2, 0., places=6)

    def test_prediction_stops_without_reversing(self):
        import nuplan_replay as replay
        p = replay.Predicted(10., 4., -2., 0., 0., 4.5, 0.)
        s = [p.state(t)[0] for t in np.linspace(0., 6., 61)]
        self.assertTrue(np.all(np.diff(s) >= -1e-12))
        self.assertAlmostEqual(s[-1] - s[0], 4.0, places=6)      # v^2 / (2|a|)

    def test_hold_brake_fraction_counts_every_cycle(self):
        import nuplan_analysis as A
        row = dict(collided=False, genuine=False, coll_info=None, rear_ended=False, min_gap=9., min_ttc=9.,
                   levels=[], lane_changed=False, progress=1., max_jerk=1., statuses=["optimal"] * 4,
                   lat_ms=[1.] * 4, backstop=[False] * 4, backstop_ms=[], hold_brake_cycles=2,
                   stop_violation=False, n_obs=[1] * 4, iters=[10] * 4)
        W = [dict(log="a", **{"hae": row})]
        self.assertAlmostEqual(A.planner_table(W, "hae")["hold_brake_cycle_frac"], 2 / 5)   # 5 cycles

    def test_oncoming_prediction_stops_and_is_capped(self):
        import nuplan_replay as replay
        braking = replay.Predicted(50., -4., 2., 0., 0., 4.5, 0.)      # oncoming, slowing down
        s = [braking.state(t)[0] for t in np.linspace(0., 6., 61)]
        self.assertTrue(np.all(np.diff(s) <= 1e-12))                    # never turns around
        self.assertAlmostEqual(s[-1] - s[0], -4.0, places=6)            # v^2 / (2a)
        speeding = replay.Predicted(50., -20., -3., 0., 0., 4.5, 0.)
        self.assertAlmostEqual(speeding.state(8.)[2], -replay.Predicted.V_CAP)
        same_way = replay.Predicted(0., 20., 3., 0., 0., 4.5, 0.)
        self.assertAlmostEqual(same_way.state(8.)[2], replay.Predicted.V_CAP)

    def test_native_emergency_brake_counts_as_intervention(self):
        import nuplan_analysis as A
        def row(aeb):
            return dict(collided=False, genuine=False, coll_info=None, rear_ended=False, min_gap=9., min_ttc=9.,
                        levels=[], lane_changed=False, progress=1., max_jerk=1., statuses=["fallback_stop"],
                        lat_ms=[1.], backstop=[False], backstop_ms=[], hold_brake_cycles=0, aeb_cycles=aeb,
                        stop_violation=False, n_obs=[1], iters=[1])
        W = [dict(log="a", ssc=row(3)), dict(log="b", ssc=row(0))]
        self.assertAlmostEqual(A.planner_table(W, "ssc")["escape_windows"][0], 0.5)

    def test_default_replay_settings_are_canonical(self):
        import nuplan_replay as replay
        with patch('sys.argv', ['nuplan_replay.py', '--pred', 'cv', '--agents', 'log']), \
                patch('nuplan_replay.glob.glob', return_value=[]):
            with self.assertRaises(SystemExit) as stop:
                replay.main()
        self.assertIn("No replay databases", str(stop.exception))     # got past the argument guard

    def test_long_vehicle_beside_the_ego_is_not_seen_behind_it(self):
        preserve_replay_globals(self)
        from test_async_regressions import ReplayRegressionTests
        helper = ReplayRegressionTests()
        import nuplan_replay as replay
        replay._init(dict(d0=replay.DEFAULT_D0))
        bus = helper.track(2. + 2., -3.5, 12., 2.5, 0., 'bus')          # adjacent lane, centre 2 m ahead
        scene, _ = helper.window({'bus': bus})
        view = scene.view(0., 0., 0.)
        self.assertGreaterEqual(view.obstacles[0].state(0.)[0], 0.)      # was -1.75 (a "follower")
        merge = build_homotopy(view, 0., 0., ADJ_LANE, MODEL, ego_l=0.)
        self.assertLess(merge.s_ub.min(), 0.)                             # no merge into its side

    def test_virtual_stop_sits_where_the_creeping_expert_stopped(self):
        preserve_replay_globals(self)
        import nuplan_replay as replay
        replay._init(dict(d0=replay.DEFAULT_D0))
        times = np.arange(0., 21., .1)
        speed = np.where(times < 3., 5., np.where(times < 3.5, .2, np.where(times < 8., .4, 5.)))
        x = np.concatenate([[0.], np.cumsum(speed[:-1] * .1)])
        log = dict(t=times, xy=np.column_stack((x, 0 * x)), yaw=0 * times, v=speed,
                   tracks={}, tag_t=np.array([]), tag_type=np.array([]))
        road = SimpleNamespace(speed_limit=lambda *a: 10., adjacent_coverage=lambda *a: ({-1: 0., 1: 0.}, 1.))
        scn, _ = replay.build_window(log, 1., road, 'log', 'cv')[0]
        held = (times >= 3.) & (times < 8.)                                 # v < 0.5 m/s
        furthest = x[held].max() - x[np.isclose(times, 1.)][0]             # window frame: s = 0 at t0
        self.assertAlmostEqual(scn.stops[0].s - replay.lon_margin() - .5, furthest, delta=0.05)

    def test_async_backstop_solves_are_counted(self):
        import nuplan_replay as replay
        from async_coupled_planner import CoupledAsyncHAE
        from test_async_regressions import ReplayRegressionTests
        helper = ReplayRegressionTests()
        scene, meta = helper.window({})
        planner = CoupledAsyncHAE(MODEL)
        calls = []
        def fake_backstop(*a, **k):
            calls.append(1); return None, "infeasible", 0.
        planner._oracle.qp._backstop = fake_backstop
        def plan(view, lon, lat, now):
            planner._oracle.qp._backstop(None)                         # an off-loop exact solve
            return (np.array([[lon[0] + 2 * .2, 2., 0.]]), np.zeros((1, 3)), {'latency_ms': 0.})
        planner.plan = plan
        result = replay.replay(planner, scene, meta)
        self.assertTrue(any(result["backstop"]))

    def test_log_duration_matches_the_loaded_time_axis(self):
        import glob, os
        import nuplan_replay as replay
        dbs = sorted(glob.glob(os.path.join(replay.DB_DIR, "*.db")))
        if not dbs:
            self.skipTest("no nuPlan databases")
        self.assertAlmostEqual(replay.log_duration(dbs[0]), replay.load_log(dbs[0])["t"][-1], places=9)

    def test_planner_does_not_see_the_stop_release_time(self):
        from test_async_regressions import ReplayRegressionTests
        import nuplan_replay as replay
        helper = ReplayRegressionTests()
        scene, _ = helper.window({})
        scene.stops = [replay.VirtualStop(20., t_end=3.)]
        line = [ob for ob in scene.view(0., 0., 0.).obstacles if getattr(ob, "all_lanes", False)][0]
        self.assertEqual(line.state(5.)[0], 20.)                          # still a wall beyond t_end
        self.assertFalse([ob for ob in scene.view(0., 0., 3.).obstacles if getattr(ob, "all_lanes", False)])

    def test_clamped_long_vehicle_stays_ahead_despite_rounding(self):
        from test_async_regressions import ReplayRegressionTests
        helper = ReplayRegressionTests()
        rng = np.random.default_rng(0)
        for _ in range(40):
            ahead = rng.uniform(.5, 3.)                                 # true centre ahead of ego_s
            scene, _ = helper.window({'bus': helper.track(2. + ahead, -3.5, 12., 2.5, 0., 'bus')})
            for ego_s in rng.uniform(-.4, .4, 3):
                bus = scene.view(ego_s, 0., 0.).obstacles[0]
                self.assertGreater(bus.state(0.)[0], ego_s, (ahead, ego_s))

    def test_margin_violation_thresholds(self):
        from nuplan_analysis import margin_violation, GAP_MIN, TTC_MIN
        self.assertFalse(margin_violation(dict(min_gap=GAP_MIN, min_ttc=TTC_MIN)))
        self.assertTrue(margin_violation(dict(min_gap=GAP_MIN - 1e-3, min_ttc=np.inf)))
        self.assertTrue(margin_violation(dict(min_gap=np.inf, min_ttc=TTC_MIN - 1e-3)))


class MiniOptionScreens(unittest.TestCase):
    """nuplan_official.mini_option_screens: paired pooled comparison of two arms."""

    @staticmethod
    def write(directory, split, arm, scores, road):
        import json
        cases = {f"t{i}": dict(score=sc, road=rd, faults=0, making=1, progress=0.9, comfort=1, ttc=1, log=f"log{i % 2}")
                 for i, (sc, rd) in enumerate(zip(scores, road))}
        with open(os.path.join(directory, f"{split}_nr_{arm}.json"), "w") as handle:
            json.dump(dict(cases=cases), handle)

    def test_delta_and_new_road_failure(self):
        import json
        from tempfile import TemporaryDirectory
        from nuplan_official import mini_option_screens as M
        with TemporaryDirectory() as directory:
            self.write(directory, "pilot", "base", [0.5, 0.5, 0.5, 0.5], [1, 1, 0, 1])
            self.write(directory, "pilot", "arm", [0.7, 0.5, 0.5, 0.3], [1, 1, 1, 0])
            result = M.study("demo", directory, "base", ["arm"])
            x = result["arms"]["arm"]["pilot_nr"]
            self.assertEqual(x["n"], 4)
            self.assertAlmostEqual(x["delta_cls"], 0.0)
            self.assertEqual(x["road_failures"], [1, 1])
            self.assertEqual((x["new_road"], x["changed_cases"]), (1, 2))
            self.assertNotIn("eval_nr", result["arms"]["arm"])
            json.dumps(result)

    def test_missing_arm_and_mismatched_cases_raise(self):
        from tempfile import TemporaryDirectory
        from nuplan_official import mini_option_screens as M
        with TemporaryDirectory() as directory:
            self.write(directory, "pilot", "base", [0.5, 0.5], [1, 1])
            with self.assertRaises(FileNotFoundError):
                M.study("demo", directory, "base", ["absent"])
            self.write(directory, "pilot", "arm", [0.5, 0.5, 0.5], [1, 1, 1])
            with self.assertRaises(ValueError):
                M.study("demo", directory, "base", ["arm"])


class CutInFamilySummary(unittest.TestCase):
    def test_summary_counts_cells_by_speed_class_and_compares_with_control(self):
        import cutin_family as F

        def arm(decel, collided=False):
            return dict(ok=not collided, collided=collided, level=0, decel=decel, accel=0.5, jerk=1.0, min_gap=6.0,
                        avg_speed=10.0)

        cells = [dict(gap=6., dv=-2., tc=0., ve=10., **{a: arm(0.) for a in F.ARMS}),
                 dict(gap=6., dv=0., tc=0., ve=10., **{**{a: arm(5.) for a in F.ARMS}, "relax": arm(0.)}),
                 dict(gap=6., dv=2., tc=0., ve=10., **{a: arm(5., collided=True) for a in F.ARMS})]
        summary = F.summarize(cells)
        self.assertEqual(summary["all"]["control"]["cells"], 3)
        self.assertEqual(summary["all"]["control"]["collisions"], 1)
        self.assertAlmostEqual(summary["equal (dv = 0)"]["control"]["comfort_pass"], 0.)
        self.assertAlmostEqual(summary["equal (dv = 0)"]["relax"]["comfort_pass"], 1.)
        self.assertEqual(summary["equal (dv = 0)"]["relax"]["gentler_than_control"], 1)
        self.assertEqual(summary["slower (dv = 2)"]["relax"]["new_collisions_vs_control"], 0)


@unittest.skipUnless(__import__("importlib").util.find_spec("pandas"), "needs pandas")
class Val14Paired(unittest.TestCase):
    @staticmethod
    def arm(scores, road, events, making, logs):
        import pandas as pd
        names = [f"s{i}" for i in range(len(scores))]
        return pd.DataFrame(dict(score=scores, drivable_area_compliance=road, events=events, ego_is_making_progress=making,
                                 log_name=logs, ego_is_comfortable=1., time_to_collision_within_bound=1.,
                                 ego_progress_along_expert_route=1.), index=names)

    def test_compare_counts_new_and_lost_cases_and_the_interval_brackets_the_mean(self):
        from nuplan_official import val14_paired as V
        old = self.arm([0.5, 0.5, 0.0, 0.5], [1, 0, 1, 1], [0, 0, 1, 0], [1, 1, 1, 1], ["a", "a", "b", "b"])
        new = self.arm([0.6, 0.5, 0.5, 0.0], [1, 1, 1, 0], [0, 0, 0, 1], [1, 1, 1, 0], ["a", "a", "b", "b"])
        r = V.compare(old, new)
        self.assertAlmostEqual(r["delta_cls"], 2.5)
        self.assertEqual((r["road_failures"], r["new_road"], r["lost_road"]), ([1, 1], 1, 1))
        self.assertEqual((r["at_fault_cases"], r["new_at_fault"], r["lost_at_fault"]), ([1, 1], 1, 1))
        self.assertEqual((r["no_progress"], r["new_no_progress"], r["changed"]), ([0, 1], 1, 3))
        self.assertLessEqual(r["ci95"][0], r["delta_cls"])
        self.assertGreaterEqual(r["ci95"][1], r["delta_cls"])

    def test_runs_must_cover_the_same_scenarios(self):
        from nuplan_official import val14_paired as V
        old = self.arm([0.5, 0.5], [1, 1], [0, 0], [1, 1], ["a", "b"])
        with self.assertRaises(ValueError):
            V.compare(old, old.iloc[:1])

    def interplan_arm(self):
        arm = self.arm([1.0, 0.0, 0.5, 0.2], [1, 0, 1, 0], [0, 0, 1, 0], [1, 1, 1, 0], ["a", "a", "b", "c"])
        arm.index = ["aaaaaaaaaaaaaaaa-dlgloa", "aaaaaaaaaaaaaaaa-dhgroc", "bbbbbbbbbbbbbbbb-dlgsom", "cccccccccccccccc-s1"]
        return arm

    def test_restrict_keeps_the_scenarios_of_the_given_interplan_bases(self):
        from nuplan_official import val14_paired as V
        arm = self.interplan_arm()
        kept = V.restrict(arm, ["aaaaaaaaaaaaaaaa", "cccccccccccccccc"])
        self.assertEqual(list(kept.index), ["aaaaaaaaaaaaaaaa-dlgloa", "aaaaaaaaaaaaaaaa-dhgroc", "cccccccccccccccc-s1"])
        with self.assertRaises(ValueError):
            V.restrict(arm, ["dddddddddddddddd"])

    def test_breakdown_counts_failures_by_base_and_modifier_code(self):
        from nuplan_official import val14_paired as V
        b = V.breakdown(self.interplan_arm())
        self.assertEqual(b["base"]["aaaaaaaaaaaaaaaa"]["road_failures"], 1)
        self.assertEqual(b["base"]["aaaaaaaaaaaaaaaa"]["n"], 2)
        self.assertEqual(b["density"]["h"]["road_failures"], 1)
        self.assertEqual(b["goal"]["s"]["at_fault_cases"], 1)
        self.assertEqual(b["agents"]["other"]["no_progress"], 1)   # 's1' has no density/goal/agents code
        self.assertAlmostEqual(b["base"]["bbbbbbbbbbbbbbbb"]["cls"], 50.0)


if __name__ == "__main__":
    unittest.main()
