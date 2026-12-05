import collections
import unittest
import sqlite3
import runpy
import importlib.util
import json
import os
import warnings
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import common
import bicycle
import coupled_planner as coupled
import reachability as reach
import scenarios
import ssc_planner as ssc
import adversarial
import baselines_ci
import benchmark
import mixed_benchmark
import nuplan_analysis as analysis
import nuplan_replay as replay
import planners
import robustness_map
import bicycle_closed_loop
import coupled_tables
import threshold_sensitivity
import osqp
from async_coupled_planner import CoupledAsyncHAE


class PlannerIdentityContracts(unittest.TestCase):
    def test_synthetic_archive_keys_and_coupled_display_labels(self):
        from comfort_study import _planners
        from planner_variants import PlannerVariant, planner_label
        registry = _planners()
        for key, variant in [('Coupled + HAE', PlannerVariant.HAE_SYNC), ('Coupled + async HAE', PlannerVariant.HAE_ASYNC),
                             ('Coupled, no HAE', PlannerVariant.NO_HAE)]:
            with self.subTest(key=key):
                self.assertIs(registry[key], variant.planner_class())
                self.assertEqual(planner_label(key), registry[key].name)
                self.assertEqual(planner_label(str(variant)), variant.label)
                self.assertEqual(json.loads(json.dumps(variant)), variant.value)
        self.assertIs(dict(coupled_tables.T1)['Coupled + HAE'], coupled.CoupledSingleStageHAE)
        self.assertNotIn(planners.SingleStageHAE, [variant.planner_class() for variant in PlannerVariant])
        self.assertEqual(planner_label('idm_planner'), 'idm_planner')


class DynamicsContracts(unittest.TestCase):
    def test_braking_turn_checks_steering_rate_on_executed_step(self):
        model = common.TripleIntegrator()
        entry = np.array([0., 6.4, -4., 0., .35, -2.])
        lon = model.propagate(entry[:3], np.full(model.N, 5.))[0]
        lat = model.propagate(entry[3:], np.full(model.N, -5.357142857))[0]
        self.assertFalse(coupled.first_step_steering_ok(entry[:3], entry[3:], lon, lat, model.dt))
        free = np.full(model.N, 200.)
        for backend in (coupled.DirectCoupledOSQP, coupled.CoupledQP):
            with self.subTest(backend=backend.__name__):
                states, _, _ = backend(model).solve(entry, -free, free, -3.5, 8.)
                self.assertIsNotNone(states)
                self.assertTrue(coupled.first_step_steering_ok(entry[:3], entry[3:], states[:3, 1], states[3:, 1], model.dt))

    def test_octagon_entry_recovery_is_jerk_reachable(self):
        model = common.TripleIntegrator()
        entry = np.array([0., 15., -8., 0., 0., 0.])
        free = np.full(model.N, 150.)
        for backend in (coupled.DirectCoupledOSQP, coupled.CoupledQP):
            qp = backend(model)
            for offsets in (np.full(model.N + 1, 6.), np.linspace(6., 0., model.N + 1)):
                with self.subTest(backend=backend.__name__, second_offset=offsets[1]):
                    qp.alat_offset = offsets
                    states, status, _ = qp.solve(entry, -free, free, 0., 15., amin=-8.)
                    self.assertIsNotNone(states, status)
                    _, jerk = coupled.steering_caps(entry, 15., 8., amin=-8., j_max=5., dt=model.dt)
                    caps = coupled.budget_cap(-8., 0., 5., jerk, model.dt, len(offsets), offsets=offsets)
                    self.assertAlmostEqual(caps[1], common.budget_norm(7., offsets[1] - model.dt * jerk))
                    self.assertTrue(np.all(common.budget_norm(states[2], states[5] + offsets) <= caps + coupled.ROLLOUT_TOL))
                    np.testing.assert_array_equal(caps[2:], common.A_BUDGET)

    def test_straight_brake_switches_at_exact_saturation(self):
        model = common.TripleIntegrator()
        times = model.dt * np.arange(1, model.N + 1)
        for speed, accel in [(10., -7.96), (.1, -7.96), (.01, -7.96),
                             (16.7, 0.), (10., 2.37), (10., -8.), (0., 0.)]:
            with self.subTest(speed=speed, accel=accel):
                lon, _ = coupled.coupled_brake(model, [3., speed, accel], [0., 0., 0.])
                if speed == 10. and accel == -7.96:
                    self.assertAlmostEqual(lon[0, 1], 8.4001, places=11)
                stop, distance, _ = reach.l4_profile(speed, accel)
                np.testing.assert_allclose(lon[:, 0], 3. + reach.l4_position(speed, accel, 0., times),
                                           rtol=0., atol=1e-11)
                np.testing.assert_allclose(lon[times >= stop, 0], 3. + distance, rtol=0., atol=1e-11)
                np.testing.assert_array_equal(lon[times >= stop, 1:], 0.)

    def test_planned_stop_holds_station_before_wall(self):
        start, lateral = np.array([0., .2, -8.]), np.zeros(3)
        end = planners.brake_primitive(common.TripleIntegrator(), start, j_limit=8.)[0]
        stations = [station for _, station, _ in common.executed_samples(start, lateral, end, lateral, .2)]
        self.assertTrue(np.all(np.diff(stations) >= 0.))
        self.assertEqual(stations[-2:], [end[0], end[0]])
        wall = SimpleNamespace(state=lambda time: (common.LON_HALF + .005, 0., 0.))
        self.assertFalse(common.held_step_collides([wall], 0., start, lateral, end, lateral, .2))

    def test_terminal_speed_and_solved_iterate_validation(self):
        model = common.TripleIntegrator(1, .2)
        args = ([0., 9.9, 1., 0., 0., 0.], [-80.], [240.], 0., 16.7)
        for backend in (coupled.CoupledQP, coupled.DirectCoupledOSQP):
            solver = backend(model, k_hard=1, v_max=10.)
            states, _, _ = solver.solve(*args)
            self.assertIsNotNone(states)
            self.assertLessEqual(states[1, -1], 10. + coupled.ROLLOUT_TOL)
        raw = solver.prob.solve()
        self.assertEqual(raw.info.status_val, 1)
        raw.x[6 * (model.N + 1)] = 0.
        with patch.object(solver.prob, 'solve', return_value=raw):
            self.assertIsNone(solver.solve(*args, backstop=False)[0])
        # the backstop goes straight to the exact solver
        _, status, _ = solver._backstop(*args, -5., None, 0.)
        self.assertEqual((status, solver._bk.prob_exact.solver_stats.solver_name),
                         (f'optimal_{coupled.BACKSTOP_SOLVER}', coupled.BACKSTOP_SOLVER.upper()))
        with patch.object(solver._bk, '_residual_ok', return_value=False):
            states, status, _ = solver._bk.solve(*args)
        self.assertIsNone(states)
        self.assertEqual(status, 'residual_violation')

    def test_box_preflight_checks_all_durations_before_pool(self):
        self.assertEqual([ssc.segment_count(8., size) for size in (.2, .4, 1.)], [40, 20, 8])
        with patch.object(robustness_map, 'Pool') as pool:
            for invalid in (.6, 0., -1., np.nan, np.inf):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    robustness_map.box_check([], [.4, invalid], 1)
            pool.assert_not_called()

    def test_batch_propagation_matches_constant_jerk_steps(self):
        model = common.TripleIntegrator(7, .3)
        initial = np.array([3., -2., .4])
        controls = np.array([2., -1., 0., 3., -4., .5, 0.])
        state = initial.copy()
        for jerk, predicted in zip(controls, model.propagate(initial, controls), strict=True):
            pos, vel, acc = state
            dt = model.dt
            state = [pos + vel*dt + acc*dt**2/2 + jerk*dt**3/6,
                     vel + acc*dt + jerk*dt**2/2, acc + jerk*dt]
            np.testing.assert_allclose(predicted, state)

    def test_strict_box_and_swept_intersection(self):
        self.assertTrue(common.collision(0, 0, -4.49, 1.99))
        self.assertFalse(common.collision(0, 0, 4.5, 0))
        self.assertTrue(common._segment_hits_box((-8, 0), (8, 0)))
        self.assertFalse(common._segment_hits_box((-8, 2), (8, 2)))
        self.assertFalse(common._segment_hits_box((-8, 4), (0, 8)))

    def test_comfort_metrics_have_physical_units_and_frequency_response(self):
        self.assertEqual(common.peak_jerk(np.array([1., 0., 3.]), .2), 15.)
        self.assertEqual(common.peak_jerk([], .2), 0.)
        times = np.arange(500) * .05
        band = common.iso2631_weighted_rms(np.sin(2*np.pi*times), .05)
        slow = common.iso2631_weighted_rms(np.sin(.1*np.pi*times), .05)
        self.assertGreater(band, .6)
        self.assertLess(slow, .1 * band)

    def test_executed_samples_match_accelerated_station(self):
        initial = np.array([3., 2., -.5])
        final = common.TripleIntegrator(1, .2).propagate(initial, [2.])[0]
        samples = list(common.executed_samples(initial, initial, final, final, .2))
        self.assertEqual((samples[0][0], samples[-1][0]), (0., .2))
        for time, station, _ in samples:
            self.assertAlmostEqual(station, 3 + 2*time - .25*time**2 + time**3/3)

    def test_hold_detects_interior_lateral_excursion(self):
        obstacle = SimpleNamespace(state=lambda time: (0., 2.005, 0.))
        stopped = np.zeros(3)
        # Constant lateral acceleration: y(.1) = .01 m, y(0) = y(.2) = 0.
        self.assertTrue(common.held_step_collides([obstacle], 0., stopped, [0., .2, -2.],
                                                  stopped, [0., -.2, -2.], .2))


class VehicleContracts(unittest.TestCase):
    def test_saturated_turn_feedback_matches_realized_tire_force(self):
        plant = bicycle.BicyclePlant(v=25.)
        plant.delta = .3
        tangential, lateral, _ = plant.step(2., .3, .01)
        feedback = bicycle_closed_loop._road_acceleration(plant, tangential)
        normal = np.array([-np.sin(plant.theta), np.cos(plant.theta)])
        self.assertAlmostEqual(feedback @ normal, lateral)
        self.assertLessEqual(np.linalg.norm(feedback), bicycle.A_FRICTION + 1e-10)

    def test_braking_at_rest_holds_position(self):
        plant = bicycle.BicyclePlant(x=3., y=0., theta=0., v=0.)
        plant.step(-8., 0., .2)
        self.assertEqual(plant.v, 0.)
        self.assertAlmostEqual(plant.x, 3.)

    def test_accelerating_turn_respects_friction_circle(self):
        plant = bicycle.BicyclePlant(x=0., y=0., theta=0., v=16.)
        _, _, utilization = plant.step(4., bicycle.DELTA_MAX, .2)
        self.assertLessEqual(abs(plant.delta), bicycle.DELTA_RATE_MAX * .2)
        self.assertLessEqual(utilization, 1. + 1e-9)

    def test_steering_rate_is_integrated_over_the_step(self):
        plant = bicycle.BicyclePlant(v=10.)
        dt = .2
        plant.step(0., .5, dt)
        delta_end = bicycle.DELTA_RATE_MAX * dt
        expected_yaw = (10. / (plant.L * bicycle.DELTA_RATE_MAX)
                        * -np.log(np.cos(delta_end)))
        self.assertAlmostEqual(plant.theta, expected_yaw, places=8)

    def test_tracker_and_lane_change_boundary_conditions(self):
        plant = bicycle.BicyclePlant(x=0., y=0., theta=0., v=5.)
        tracker = bicycle.LateralTracker()
        self.assertEqual(tracker.steer(plant, 0., 0., 0.), 0.)
        self.assertEqual(tracker.steer(plant, -100., 0., 0.), -bicycle.DELTA_MAX)
        _, positions, speeds, accels = bicycle.quintic_lane_change(-3.5, 3., .1)
        np.testing.assert_allclose(positions[[0, -1]], [0., -3.5])
        np.testing.assert_allclose([speeds[[0, -1]], accels[[0, -1]]], 0.)

    def test_l4_ramp_hold_and_uncertainty_envelope(self):
        for speed, accel in [(0., 0.), (.2, 0.), (12., -8.), (20., 1.)]:
            for disturbance in [-reach.DELTA, 0., reach.DELTA]:
                stop, distance, _ = reach.l4_profile(speed, accel, disturbance)
                self.assertAlmostEqual(distance, reach.numeric_stop_distance(speed, accel, disturbance, .013))
                positions = reach.l4_position(speed, accel, disturbance, [0., stop, stop + 1.])
                np.testing.assert_allclose(positions, [0., distance, distance])
            self.assertGreater(reach.worst_stop_distance(speed, accel), reach.nominal_stop_distance(speed, accel))
        bounds = reach.gamma_boundary([1., 10., 20.])
        self.assertTrue(np.all(np.diff(bounds) > 0.))
        self.assertEqual(bounds[1], reach.worst_stop_distance(10.) + reach.L_MARG + reach.EPS)

    def test_lemma1_envelope_holds_for_switching_disturbances(self):
        # Lemma 1 against bang-bang disturbances (the extremes are constant ones),
        # from every corner of the entry uncertainty box (equation audit 2026-11-29)
        def run(s, v, a, dist, dt=5e-3, horizon=6.):
            out, t = [], 0.
            while t < horizon:
                s, v, a, h = reach._step(s, v, a, dist(t), dt)
                t += h
                out.append(s)
            return np.array(out)
        d = reach.DELTA
        for v0, a0 in [(8., -2.), (16.7, 0.), (20., 3.)]:
            upper = run(reach.E_S, v0 + reach.E_V, a0, lambda t: d)
            lower = run(-reach.E_S, v0 - reach.E_V, a0, lambda t: -d)
            for switch in (0.3, 1.0, 2.0):
                for sign in (1., -1.):
                    for es in (-reach.E_S, reach.E_S):
                        for ev in (-reach.E_V, reach.E_V):
                            x = run(es, v0 + ev, a0, lambda t: sign * d if t < switch else -sign * d)
                            n = min(len(x), len(upper), len(lower))
                            self.assertLessEqual(np.max(x[:n] - upper[:n]), 1e-9)
                            self.assertLessEqual(np.max(lower[:n] - x[:n]), 1e-9)

    def test_lemma2_monotone_and_corollary_window_bound(self):
        grid = np.array([[reach.worst_stop_distance(v, a) for a in np.linspace(reach.A_MIN, 3., 12)]
                         for v in np.linspace(0., 30., 16)])
        self.assertTrue(np.all(np.diff(grid, axis=0) >= -1e-12) and np.all(np.diff(grid, axis=1) >= -1e-12))
        a_max, d = 3., reach.DELTA
        for window in (0.2, 1.0):
            for v0 in np.linspace(0., 30., 7):
                v_bar = v0 + reach.E_V + (a_max + d) * window
                realised = (reach.E_S + (v0 + reach.E_V) * window + 0.5 * (a_max + d) * window ** 2
                            + reach.l4_profile(v_bar, a_max, d)[1])
                self.assertLessEqual(realised, v_bar * window + reach.worst_stop_distance(v_bar, a_max) + 1e-9)


class PlanningContracts(unittest.TestCase):
    def test_invalid_cohort_leaves_paper_archive_unchanged(self):
        with TemporaryDirectory() as root:
            directory = Path(root, 'nuplan_results')
            directory.mkdir()
            archive = directory / 'analysis.json'
            archive.write_text('published')
            for name, config in analysis.paper_replays():
                (directory / name).write_text(json.dumps(dict(summary=dict(config=config), windows=[])))
            with patch.object(analysis, 'HERE', root), patch('sys.argv', ['analysis']), self.assertRaises(ValueError):
                analysis.main()
            self.assertEqual(archive.read_text(), 'published')

    def test_paper_replay_requires_identical_complete_cohorts(self):
        configs = dict(analysis.paper_replays())
        self.assertEqual(len(configs), 12)
        baseline = 'official_baselines_cv_log_d01.66.json'
        config = configs[baseline]
        self.assertEqual(config['planners'], ['simple_planner', 'idm_planner'])
        rows = [dict(log=str(index % 64), t0=1. + 20 * (index // 64), simple_planner={}, idm_planner={})
                for index in range(1050)]
        data = dict(summary=dict(config=config), windows=rows)
        cohort = analysis.validate_paper_replay(baseline, data)
        self.assertEqual(cohort, analysis.validate_paper_replay(baseline, dict(data, windows=rows[::-1]), cohort))
        for changed in (rows[:-1], [rows[1], *rows[1:]], [dict(rows[0], t0=2.), *rows[1:]],
                        [dict(rows[0], idm_planner=None), *rows[1:]], [dict(row, log='one') for row in rows]):
            with self.assertRaises(ValueError):
                analysis.validate_paper_replay(baseline, dict(data, windows=changed), cohort)
        with self.assertRaisesRegex(ValueError, 'configuration'):
            analysis.validate_paper_replay(baseline, dict(data, summary=dict(config=dict(config, d0=1.66))))

    def test_previous_plan_expires_after_its_last_real_row(self):
        model = common.TripleIntegrator()
        scene = scenarios.Scenario('empty', 0., 5., [], False)
        lon = model.propagate([0., 5., 0.], np.zeros(model.N))
        lat = model.propagate([0., .1, 0.], np.zeros(model.N))
        for cycle in range(1, model.N):
            previous = lat[0, 0]
            lon, lat = scenarios.shifted_plan_if_safe(scene, cycle * model.dt, lon[0], lat[0],
                                                      lon, lat, model.dt, model.N - 1)
            self.assertAlmostEqual(lat[0, 0], previous + .1 * model.dt)
        self.assertIsNone(scenarios.shifted_plan_if_safe(scene, model.N * model.dt, lon[0], lat[0],
                                                         lon, lat, model.dt, model.N - 1))

    def test_free_corridor_translates_with_route_origin(self):
        model = common.TripleIntegrator()
        scene = scenarios.Scenario('empty', 0., 10., [], False)
        origin, translated = [scenarios.build_homotopy(scene, station, 0., 0., model)
                              for station in (0., 10500.)]
        np.testing.assert_allclose(translated.s_ub - origin.s_ub, 10500.)
        np.testing.assert_allclose(translated.s_lb - origin.s_lb, 10500.)

    def test_acceleration_limited_lane_change_is_symmetric_in_direction(self):
        with np.errstate(invalid='ignore'):
            positive = bicycle.run_lane_change(10., 1., width=3.5, lat_acc_limit=1.)
            negative = bicycle.run_lane_change(10., 1., width=-3.5, lat_acc_limit=1.)
        self.assertAlmostEqual(negative['T_lc'], positive['T_lc'])

    def test_lane_change_validation_integrates_only_the_reference_duration(self):
        durations = []
        original = bicycle.BicyclePlant.step
        def measure(plant, accel, steering, dt):
            durations.append(dt)
            return original(plant, accel, steering, dt)
        with patch.object(bicycle.BicyclePlant, 'step', measure):
            result = bicycle.run_lane_change(8., 1., dt=.05)
        self.assertAlmostEqual(sum(durations), result['T_lc'])

    def test_shifted_plans_keep_margin_in_partly_occupied_lane(self):
        model = common.TripleIntegrator()
        leader = scenarios.Obstacle(s0=5.5, v=5., lane0=scenarios.ADJ_LANE)
        scene = scenarios.Scenario('overlap', 0., 5., [leader], True)
        lon = np.column_stack([np.arange(model.N) * model.dt * 5., np.full(model.N, 5.), np.zeros(model.N)])
        lat = np.tile([-1.6, 0., 0.], (model.N, 1))
        self.assertTrue(scenarios.lateral_overlap(leader, scenarios.ADJ_LANE, lat[0, 0]))
        self.assertLess(common.LON_HALF, 5.5)
        self.assertGreater(common.LON_MARGIN, 5.5)
        asynchronous = CoupledAsyncHAE(model)
        asynchronous.last_lon, asynchronous.last_lat = lon, lat
        corridor = ssc.SSCPlanner(model)
        corridor.prev = lon, lat
        for planner in (asynchronous, corridor):
            with self.subTest(planner=type(planner).__name__):
                retained = planner._prev_still_safe(scene, 0., lon[0], lat[0])
                self.assertTrue(retained is None, 'shifted plan violates the occupied-lane margin')

    def test_direct_qp_station_origin_does_not_change_first_control(self):
        model = common.TripleIntegrator()
        for station in (0., 10000.):
            solver = coupled.DirectCoupledOSQP(model)
            initial = np.array([station, 10., 0., 0., 0., 0.])
            solution, status, _ = solver.solve(initial, np.full(model.N, station - 80.),
                                                np.full(model.N, station + 240.), 0., 10., backstop=False)
            self.assertIsNotNone(solution, status)
            np.testing.assert_allclose(solution[:, 1] - initial, [10.*model.dt, 0., 0., 0., 0., 0.], atol=.005, rtol=0.)

    def test_brake_release_from_below_target_respects_entry_jerk(self):
        model = common.TripleIntegrator(N=4, dt=.1)
        start = np.array([0., 10., -8.])
        plan = planners.brake_primitive(model, start, a_target=-7., j_limit=5.)
        jerk = np.diff(np.r_[start[2], plan[:, 2]]) / model.dt
        self.assertLessEqual(np.max(np.abs(jerk)), 5. + 1e-9)

    def test_recovery_does_not_accelerate_while_reporting_emergency_stop(self):
        model = common.TripleIntegrator()
        planner = planners.SingleStageHAE(model)
        scenario = scenarios.Scenario('open road', 0., 1., [], False, 1., 16.7)
        corridor = scenarios.build_homotopy(scenario, 0., 0., scenarios.EGO_LANE, model)
        with patch.object(planner, '_solve_homotopies', return_value=[(corridor, None, 'infeasible', np.inf)]):
            lon, _, info = planner.plan(scenario, np.array([0., 1., 0.]), np.zeros(3), 0.)
        self.assertEqual(info['escape_level'], 3)
        self.assertLessEqual(lon[0, 1], 1., info['status'])

    def test_benchmark_episodes_start_without_warmup_watchdog_state(self):
        entered = []
        def observe(planner, scenario):
            entered.append(planner.last_s)
            return dict(success=True, latencies=[1.], max_jerk=0., iso_lon=0., iso_lat=0.,
                        escaped=False, aeb=False, escape_levels_used=[])
        with patch.object(benchmark, 'rollout', side_effect=observe):
            benchmark.aggregate(planners.SingleStageHAE, scenarios.make_scenario_C, n_mc=2)
        self.assertEqual(entered, [None, None])

    def test_solver_failure_or_nonfinite_control_cannot_be_executed(self):
        solver = coupled.DirectCoupledOSQP(common.TripleIntegrator())
        initial = np.zeros(6)
        lower, upper = np.full(40, -10.), np.full(40, 10.)
        for status_code in (3, 5, 7):
            with self.subTest(status=status_code):
                vector = np.zeros_like(solver.q)
                if status_code == 7:
                    vector[6 * 41] = np.nan
                result = SimpleNamespace(info=SimpleNamespace(status_val=status_code), x=vector, y=None)
                with patch.object(solver.prob, 'solve', return_value=result):
                    trajectory, status, _ = solver.solve(initial, lower, upper, 0., 0., backstop=False)
                self.assertIsNone(trajectory)
                self.assertEqual(status, 'infeasible_fast')

    def test_soft_only_baseline_passes_scenario_reference_and_enables_inner_slack(self):
        planner = planners.SoftConstrained(common.TripleIntegrator())
        scene = scenarios.make_scenario_C()
        with patch.object(planner.lon, 'solve', wraps=planner.lon.solve) as solve:
            results = planner._solve_homotopies(scene, np.zeros(3), 0.)
        self.assertTrue(results)
        for call in solve.call_args_list:
            np.testing.assert_allclose(call.args[2], scene.desired_speed)
            self.assertTrue(call.kwargs['allow_inner_slack'])
        self.assertTrue(any(result[1] is not None for result in results))

    def test_recovery_l1_l2_and_single_stop_dispatch(self):
        model = common.TripleIntegrator()
        stopped = np.zeros(3)
        legacy = planners.SingleStageHAE(model)
        lon, _, info = legacy.plan(scenarios.make_scenario_C(), stopped, stopped, 0.)
        self.assertEqual(info['escape_level'], 1)
        self.assertGreater(lon[-1,1], 1.)
        scene = scenarios.Scenario('test', 0., 8., [], True, 1., 8.)
        moving = np.array([0.,8.,0.]); state = np.r_[moving, stopped]
        _, lon, status, level = legacy._hae_escape(scene, moving, stopped, 0., [])
        self.assertEqual((status, level), ('l2_topology', 2))
        self.assertTrue(np.all(lon[:,1] > 0.))
        _, trajectory, _ = coupled.CoupledSingleStageHAE(model)._topology(scene, moving, 0., state, 8.)
        asynchronous = CoupledAsyncHAE(model)._fast_topology(scene, 0., 0., state, 8.)
        for solution in [trajectory, asynchronous]:
            np.testing.assert_allclose(solution[:,0], state, atol=.005)
            self.assertGreater(solution[1,-1], 7.)
        _, brake, status, _ = planners.SingleFallback(model)._hae_escape(scene, moving, stopped, 0., [])
        _, joint, joint_status, _ = coupled.CoupledSingleFallback(model)._escape(scene, moving, stopped, 0., state)
        self.assertEqual(status, joint_status)
        self.assertEqual(brake[-1,1], 0.)
        self.assertAlmostEqual(joint[1,-1], 0.)
        np.testing.assert_allclose(planners.coast_trajectory(model, moving)[:,1], 8.)

    def test_scenario_factories_and_robustness_grid_use_specified_kinematics(self):
        for factory in [scenarios.make_scenario_A, scenarios.make_scenario_B]:
            self.assertEqual(factory(np.random.default_rng(42), .2), factory(np.random.default_rng(42), .2))
            self.assertNotEqual(factory(np.random.default_rng(42), .2), factory())
        braking = adversarial.make_F().obstacles[0]
        self.assertLess(braking.state(1.2)[2], braking.state(1.)[2])
        cell = robustness_map.make_cell(20., 3., .8, 10.)
        np.testing.assert_allclose(cell.obstacles[0].state(0.), [20., scenarios.ADJ_LANE, 7.])
        with patch.object(robustness_map, '_M', common.TripleIntegrator()), warnings.catch_warnings(), np.errstate(all='ignore'):
            result = robustness_map._run((100., 0., 1., 8.))
        for key in robustness_map.PLANNERS:
            self.assertTrue(result[key]['ok'], key)
        self.assertTrue(result['max_brake']['stop'])

    def test_reference_qp_corridor_is_indexed_at_next_state(self):
        import verify_skeleton as skeleton
        solver = skeleton.CoupledSpatiotemporalQP(horizon_s=3., ref_v=8.)
        lower, upper, left, right = skeleton.nominal_corridor(solver, v=8.)
        station = (lower + upper) / 2
        solver.set_corridor([0.,8.,0.,0.,0.,0.], station-.01, station+.01, left, right)
        hessian = solver.P_matrix()
        status, _, _ = solver.solve()
        self.assertIn(status, ('optimal', 'optimal_inaccurate'))
        np.testing.assert_allclose(solver.X.value[0,1:], station, atol=.02)
        np.testing.assert_array_equal(solver.P_matrix(), hessian)

    def test_prototype_rejects_inverted_hard_bound_after_good_solve(self):
        import direct_osqp_proto as proto
        model = common.TripleIntegrator()
        solver = proto.DirectCoupledOSQP(model)
        state, lower, upper, target, speed = proto.random_inputs(np.random.default_rng(3), model.N, 0.)
        good, status, _ = solver.solve(state, lower, upper, target, speed)
        self.assertIsNotNone(good, status)
        lower[0] = upper[0]+1.
        invalid, status, _ = solver.solve(state, lower, upper, target, speed)
        self.assertIsNone(invalid, status)

    def test_paper_checks_validate_dynamics_stopping_and_steering(self):
        import verify_results as checks
        self.assertLess(checks.check_batch_dynamics()['max_abs_error'], 1e-10)
        self.assertAlmostEqual(checks.check_brake_primitive()['stop_position'], reach.nominal_stop_distance(16.7), places=6)
        comparison = checks.run_bicycle_checks()
        self.assertTrue(comparison['pass'])
        self.assertLess(comparison['speed_aware_cap']['peak_friction'], comparison['aggressive']['peak_friction'])

    def test_cut_in_obstacle_slews_and_stops(self):
        obstacle = scenarios.Obstacle(10., 4., -3.5, t_cut=1., lane1=0., a_after=-2.)
        np.testing.assert_allclose(obstacle.state(.5), [12., -3.5, 4.])
        self.assertAlmostEqual(obstacle.state(1.3)[1], -1.75)
        np.testing.assert_allclose(obstacle.state(8.), [18., 0., 0.])

    def test_qp_initial_state_relaxation_and_tracking_constant(self):
        np.testing.assert_allclose(coupled.accel_floor(-8., -5., 5., .2, 5), [-8., -7., -6., -5., -5.])
        lateral, jerk = coupled.steering_caps([0., 0., 0., 0., 0., -3.], 0., 8.)
        self.assertGreaterEqual(lateral, 3.)
        self.assertGreater(jerk, 0.)
        self.assertLessEqual(jerk, 8.)
        self.assertEqual(coupled.obj_constant(2, 3., 4., 5., -2.), 182.)

    def test_watchdog_only_blocks_ahead_and_checks_stop_lines(self):
        obstacle = SimpleNamespace(state=lambda time: (10., 9., 0.))
        scene = SimpleNamespace(obstacles=[obstacle])
        self.assertTrue(coupled.road_clear(scene, 0., 0., 0., 2., 10.))
        obstacle.all_lanes = True
        self.assertFalse(coupled.road_clear(scene, 0., 0., 0., 2., 10.))
        self.assertTrue(coupled.road_clear(scene, 0., 11., 0., 2., 10.))

    def test_bezier_basis_partition_and_derivatives(self):
        for tau in (.1, .5, .9):
            self.assertAlmostEqual(sum(ssc._bern(5, index, tau) for index in range(6)), 1.)
            for index in range(6):
                slope = (ssc._bern(5, index, tau+1e-5) - ssc._bern(5, index, tau-1e-5)) / 2e-5
                self.assertAlmostEqual(ssc._bern_deriv(5, index, tau, 1), slope, places=6)

    def test_direct_and_reference_qps_hold_unobstructed_cruise(self):
        model = common.TripleIntegrator(16, .2)
        initial = [3., 6., 0., 0., 0., 0.]
        station, speed = planners.cruise_reference(3., 6., model)
        bounds = SimpleNamespace(s_lb=station-10., s_ub=station+10.)
        for backend in (coupled.DirectCoupledOSQP, coupled.CoupledQP):
            with self.subTest(backend=backend.__name__):
                solver = backend(model)
                _, solution, status = coupled.solve_footprint_consistent(
                    solver, lambda lateral: bounds, initial, 0., 6.)
                self.assertIsNotNone(solution, status)
                self.assertTrue(coupled.corridor_satisfied(solver, solution, bounds))
                np.testing.assert_allclose(solution[0, 1:], station, atol=.015)
                np.testing.assert_allclose(solution[1, 1:], speed, atol=.015)
                np.testing.assert_allclose(solution[3:, 1:], 0., atol=.005)

    def test_reveal_and_forward_gap_do_not_anticipate_obstacle(self):
        scene = adversarial.make_G(22.)
        hidden = adversarial.observed_scn(scene, .9, {0: 1.})
        visible = adversarial.observed_scn(scene, 1., {0: 1.})
        self.assertEqual(benchmark.forward_gap(hidden, 5., 0., .9), np.inf)
        self.assertEqual(adversarial.lead_gap(visible, 5., 0., 1.), 17.)
        self.assertEqual(adversarial.g_star(12.), reach.g_star(12.))

    def test_event_certificate_uses_acceleration_at_reveal(self):
        scenario = adversarial.make_G(40.)
        scenario.sim_T = 2 * adversarial.DT
        planner = SimpleNamespace(plan=lambda *args: (
            np.array([[3., 16.7, 2.]]), np.zeros((1, 3)), {'latency_ms': 0.}))
        result = adversarial.run(scenario, event_t=adversarial.DT, planner_cls=lambda model: planner)
        self.assertEqual(result['event'], (37., 16.7, 2.))
        self.assertLess(reach.g_star(16.7, 0.), 37.)
        self.assertGreater(reach.g_star(16.7, 2.), 37.)
        with redirect_stdout(StringIO()) as output:
            adversarial.report('test', scenario, result)
        self.assertIn('OUTSIDE Gamma', output.getvalue())


class ReplayContracts(unittest.TestCase):
    def test_empty_analysis_keeps_skip_counts_without_planner_rates(self):
        with TemporaryDirectory() as directory:
            raw = Path(directory) / 'empty.json'
            summary = replay.summarize([], ['hae'])
            summary.update(config={'planners': ['hae']}, skipped={'log end': 2})
            raw.write_text(json.dumps(dict(windows=[], summary=summary)))
            report = analysis.analyse(raw)
        self.assertEqual((report['windows'], report['skipped'], report['planners']),
                         (0, {'log end': 2}, {}))

    def test_stationary_ca_prediction_does_not_reverse_under_braking(self):
        obstacle = replay.Predicted(20., 0., -2., 0., 0., 4., 0.)
        station, _, speed = obstacle.state(2.)
        self.assertEqual((station + obstacle.sh, speed), (20., 0.))

    def test_newly_visible_idm_agent_advances_on_initialization_step(self):
        agent = SimpleNamespace(sim=None, v0=5., log_state=lambda time: (10. + 5. * time, 0., 5.))
        def initialize(time):
            agent.sim = (10. + 5. * time, 5.)
        agent.idm_init = initialize
        replay.Agent.idm_step(agent, 1., .2, None, 0.)
        np.testing.assert_allclose(agent.sim, [16., 5.])

    def test_no_databases_does_not_replace_existing_replay_archive(self):
        import sys
        from unittest.mock import MagicMock
        with TemporaryDirectory() as directory, patch.object(replay, 'DB_DIR', directory):
            archive = Path(directory)/'prior.json'
            prior = '{"summary":{"windows":1},"windows":[{"log":"prior"}]}'
            archive.write_text(prior)
            with patch.object(sys, 'argv', ['replay', '--out', str(archive), '--workers', '1']), \
                    patch('multiprocessing.Pool', return_value=MagicMock()), redirect_stdout(StringIO()):
                try:
                    replay.main()
                except (SystemExit, FileNotFoundError):
                    pass
            self.assertEqual(archive.read_text(), prior)

    @unittest.skipUnless(importlib.util.find_spec('shapely') and importlib.util.find_spec('pyproj'),
                         'optional GeoPackage preprocessing dependencies not installed')
    def test_map_cache_preserves_lane_and_connector_in_utm(self):
        import nuplan_map_cache as cache
        from contextlib import closing
        from shapely.geometry import LineString
        with TemporaryDirectory() as directory:
            root = Path(directory)
            database = root/'city'/'v1'/'map.gpkg'
            database.parent.mkdir(parents=True)
            coords = [(-117., 0.), (-117., .001)]
            blob = b'GP\x00\x01' + bytes(4) + LineString(coords).wkb
            with closing(sqlite3.connect(database)) as connection, connection:
                connection.executescript('''CREATE TABLE lanes_polygons(lane_fid, speed_limit_mps);
                    CREATE TABLE lane_connectors(fid, speed_limit_mps);
                    CREATE TABLE baseline_paths(geom, lane_fid, lane_connector_fid);
                    INSERT INTO lanes_polygons VALUES (1, 8.); INSERT INTO lane_connectors VALUES (2, 5.);''')
                connection.executemany('INSERT INTO baseline_paths VALUES (?, ?, ?)', [(blob, 1, None), (blob, None, 2)])
            with patch.object(cache, 'MAPS', root), patch.object(cache, 'OUT', root), \
                    patch.object(cache, 'EPSG', {'city':32611}), redirect_stdout(StringIO()):
                cache.main()
            with np.load(root/'city.npz') as result:
                np.testing.assert_array_equal(result['off'], [0, 2, 4])
                np.testing.assert_array_equal(result['is_conn'], [False, True])
                np.testing.assert_array_equal(result['vlim'], [8., 5.])
                np.testing.assert_allclose(result['pts'][:2], [[500000., 0.], [500000., 110.53]], atol=.02, rtol=0.)

    def test_reference_turnaround_preserves_cross_track_distance(self):
        reference = replay.RefLine(np.array([[0., 0.], [5., 0.], [0., 0.]]), 0., np.pi)
        _, lateral, _ = reference.project([[5., 2.]])
        self.assertAlmostEqual(abs(lateral[0]), 2.)

    def test_lane_mate_requires_vehicle_and_eighty_percent_occupancy(self):
        agent = SimpleNamespace(cat='vehicle', l=np.array([0., 0., 0., 0., 3.5]),
                    v=np.ones(5), observed_yaw=np.zeros(5))
        tangent = np.tile([1., 0.], (5, 1))
        self.assertTrue(replay.lane_mate(agent, tangent))
        self.assertFalse(replay.lane_mate(agent, -tangent))
        agent.cat = 'pedestrian'
        self.assertFalse(replay.lane_mate(agent, tangent))
        agent.cat, agent.l[0] = 'vehicle', 3.5
        self.assertFalse(replay.lane_mate(agent, tangent))

    @unittest.skipUnless(importlib.util.find_spec('shapely') and importlib.util.find_spec('pyproj'),
                         'optional GeoPackage preprocessing dependencies not installed')
    def test_gpkg_geometry_skips_header_and_envelope(self):
        from shapely.geometry import LineString
        from nuplan_map_cache import gpkg_geom
        line = LineString([(1., 2.), (4., 6.)])
        for code, size in enumerate((0, 32, 48, 48, 64)):
            blob = b'GP\x00' + bytes([1 | code << 1]) + bytes(4 + size) + line.wkb
            self.assertTrue(gpkg_geom(blob).equals_exact(line, 0.))

    def test_synthetic_log_worker_and_analysis_preserve_rows_and_skips(self):
        from contextlib import ExitStack
        times = np.arange(0., 25., .1)
        log = dict(name='one', location='city', map='roads', t=times, xy=np.column_stack([5*times,0*times]),
                   yaw=0*times, v=np.full_like(times,5.), tracks={}, tag_t=np.array([]), tag_type=np.array([]))
        road = SimpleNamespace(speed_limit=lambda *args: 5., adjacent_coverage=lambda *args: ({-1:0.,1:0.},1.))
        cfg = dict(d0=2., pred='cv', agents='idm', planners=['hae'])
        with ExitStack() as stack:
            for module in (common, scenarios, coupled, ssc):
                stack.enter_context(patch.object(module, 'LON_MARGIN', module.LON_MARGIN))
            for name in ('LAT_BUFFER','EGO_HALF_W'):
                stack.enter_context(patch.object(scenarios, name, getattr(scenarios, name)))
            stack.enter_context(warnings.catch_warnings())
            stack.enter_context(patch.dict(replay._CFG, clear=True))
            stack.enter_context(patch.object(replay, 'load_log', return_value=log))
            stack.enter_context(patch.object(replay, 'log_duration', return_value=float(log['t'][-1])))
            stack.enter_context(patch.object(replay, 'LaneMap', return_value=road))
            replay._init(cfg)
            self.assertEqual(replay.lon_margin(), (replay.EGO_L + common.CAR_LEN)/2 + cfg['d0'])
            rows, skipped, name, location = replay.run_log('synthetic')
            self.assertEqual((len(rows), skipped, name, location), (1, {'log end':1}, 'one', 'city'))
            self.assertFalse(rows[0]['hae']['genuine'])
            summary = replay.summarize(rows, cfg['planners'])
            summary.update(config=cfg, skipped=skipped)
            with TemporaryDirectory() as directory:
                raw = Path(directory)/'window.json'
                raw.write_text(json.dumps(dict(windows=rows, summary=summary)))
                report = analysis.analyse(raw)
            self.assertEqual((report['windows'], report['logs'], report['by_location']), (1, 1, {'city':1}))
            stack.enter_context(patch.object(osqp.OSQP, 'setup', osqp.OSQP.setup))
            recording = runpy.run_path(str(Path(replay.__file__).with_name('nuplan_factorization.py')))
            with patch('glob.glob', return_value=['synthetic']):
                sequences = recording['record'](2)
            self.assertEqual(len(sequences), 1)
            self.assertGreaterEqual(len(sequences[0]), int(replay.SIM_T/replay.DT_EXEC))
            np.testing.assert_allclose(sequences[0][0][0], [0.,5.,0.,0.,0.,0.])

    def test_sqlite_log_ingestion_orders_frames_and_converts_time(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / 'synthetic.db'
            connection = sqlite3.connect(database)
            try:
                connection.executescript('''
                    CREATE TABLE lidar_pc(token, timestamp, ego_pose_token);
                    CREATE TABLE ego_pose(token, x,y,qw,qx,qy,qz,vx,vy);
                    CREATE TABLE lidar_box(lidar_pc_token,track_token,x,y,vx,vy,yaw);
                    CREATE TABLE track(token,category_token,length,width);
                    CREATE TABLE category(token,name);
                    CREATE TABLE scenario_tag(lidar_pc_token,type);
                    CREATE TABLE log(location,map_version);
                    INSERT INTO log VALUES ('city','map');
                    INSERT INTO ego_pose VALUES (1,1,0,1,0,0,0,3,4);
                    INSERT INTO ego_pose VALUES (2,1,0,0.7071067811865476,0,0,0.7071067811865476,3,4);
                    INSERT INTO lidar_pc VALUES (2,1200000,2),(1,1000000,1);
                    INSERT INTO category VALUES (1,'vehicle');
                    INSERT INTO track VALUES (1,1,5,2);
                    INSERT INTO lidar_box VALUES (2,1,4,0,5,0,0),(1,1,3,0,5,0,0);
                    INSERT INTO scenario_tag VALUES (2,'stationary');
                ''')
            finally:
                connection.close()
            log = replay.load_log(database)
        np.testing.assert_allclose(log['t'], [0., .2])
        np.testing.assert_allclose(log['xy'], [[2.461, 0.], [1., 1.461]])
        for center, heading, front, rear in zip(log['xy'], log['yaw'], [[4.5, 0.], [1., 3.5]],
                                                 [[-1., 0.], [1., -2.]], strict=True):
            self.assertTrue(replay.obb_overlap(center, heading, replay.EGO_L, replay.EGO_W, front, 0., .2, .2))
            self.assertFalse(replay.obb_overlap(center, heading, replay.EGO_L, replay.EGO_W, rear, 0., .2, .2))
        np.testing.assert_allclose(log['tracks'][1]['xy'][:, 0], [3., 4.])
        np.testing.assert_allclose(log['v'], [5., 5.])
        np.testing.assert_allclose(log['tag_t'], [.2])

    def test_map_rejects_opposing_adjacent_lane(self):
        axis = np.arange(20.)
        points = np.vstack([np.column_stack([stations, np.full(20, offset)])
                            for stations, offset in [(axis, 0.), (axis, 3.5), (axis[::-1], -3.5)]])
        with TemporaryDirectory() as directory, patch.object(replay, 'MAP_DIR', directory):
            np.savez(Path(directory) / 'lanes.npz', pts=points, off=[0,20,40,60],
                     vlim=[10., 15., 20.], is_conn=[False]*3)
            lanes = replay.LaneMap('lanes')
            line = replay.RefLine(points[:20], 0., 0.)
            coverage, center = lanes.adjacent_coverage(line, 16.)
            self.assertEqual((coverage[1], coverage[-1], center), (1., 0., 1.))
            self.assertEqual(lanes.speed_limit(np.array([4., .1]), np.array([1., 0.])), 10.)

    def test_reactive_follower_brakes_without_passing_log(self):
        times = np.arange(-1., 1.1, .1)
        xy = np.column_stack([6.*times, np.zeros_like(times)])
        line = replay.RefLine(xy, 0., 0.)
        agent = replay.Agent(times, xy[:,0], xy[:,1], np.full_like(times, 6.), 4., 2., 'vehicle',
                             xy=xy, yaw=xy[:,1], final_vxy=np.array([6.,0.]), ref=line, sgn=1.)
        agent.reactive, agent.v0 = True, 10.
        agent.idm_init(0.)
        self.assertAlmostEqual(agent.sim[1], 6.)
        agent.idm_step(0., .2, 1., 0.)
        station, _, speed = agent.true_now(.2)
        self.assertLess(speed, 6.)
        self.assertLess(station, agent.log_state(.2)[0])

    def test_reference_frame_roundtrip(self):
        line = replay.RefLine(np.array([[2., 3.], [2., 20.]]), np.pi/2, np.pi/2)
        for station, lateral in [(-5., 2.), (6.25, -1.), (90., 4.)]:
            point, heading = replay.ref_pose(line, station, lateral)
            np.testing.assert_allclose(point, [2.-lateral, 3.+station], atol=1e-12)
            self.assertAlmostEqual(heading, np.pi/2)
            projected, offset, _ = line.project(point)
            np.testing.assert_allclose([projected[0], offset[0]], [station, lateral])

    def test_oriented_extents_and_contact_are_symmetric(self):
        np.testing.assert_allclose(replay.sl_extent(10., 2., np.pi/2), [1., 5.])
        ego = (np.zeros(2), 0., 4., 2.)
        for offset, expected in [(4., True), (7., False)]:
            other = (np.array([0., offset]), np.pi/2, 10., 2.)
            self.assertEqual(replay.obb_overlap(*ego, *other), expected)
            self.assertEqual(replay.obb_overlap(*other, *ego), expected)

    def test_cv_and_ca_recover_signed_derivatives(self):
        times = np.linspace(-1., 0., 11)
        linear = [(time, 8.-2*time, 1.+time) for time in times]
        quadratic = [(time, station-time**2, offset) for time, station, offset in linear]
        np.testing.assert_allclose(replay.estimate(linear, 0., 1), [8., -2., 0., 1., 1.])
        np.testing.assert_allclose(replay.estimate(quadratic, 0., 2), [8., -2., -2., 1., 1.])


class ReportingContracts(unittest.TestCase):
    def test_loading_factorization_study_leaves_osqp_setup_unchanged(self):
        original = osqp.OSQP.setup
        with patch.object(osqp.OSQP, 'setup', original):
            runpy.run_path(str(Path(replay.__file__).with_name('nuplan_factorization.py')))
            self.assertIs(osqp.OSQP.setup, original)

    def test_safety_report_does_not_certify_zero_clearance(self):
        speed = 16.7
        result = dict(event=(reach.worst_stop_distance(speed) + reach.L_MARG, speed, 0.),
                      trig=None, collided=False, min_gap=reach.L_MARG, final_v=0.)
        with redirect_stdout(StringIO()) as output:
            adversarial.report('boundary', SimpleNamespace(name='exact contact'), result)
        self.assertNotIn('safe stop certified', output.getvalue())

    def test_empty_safety_set_bin_does_not_claim_all_safe_stops(self):
        result = dict(event=(1., 16.7, 0.), collided=True, trig=None)
        with patch.object(adversarial, 'run', return_value=result), redirect_stdout(StringIO()) as output:
            adversarial.monte_carlo(n=1)
        empty_bin = next(line for line in output.getvalue().splitlines() if 'inside  Gamma:' in line)
        self.assertNotIn('all safe stops', empty_bin)

    def test_summary_and_architecture_figures_render(self):
        from contextlib import chdir
        import matplotlib.pyplot as plt
        source = Path(benchmark.__file__).with_name('make_architecture_fig.py')
        rows = {'A': {cls.name: dict(success_rate=80., p99=2., max_jerk=1.) for cls in benchmark.PLANNERS}}
        with TemporaryDirectory() as directory, chdir(directory), patch.object(benchmark, 'FIG', directory), redirect_stdout(StringIO()):
            Path('figs').mkdir()
            figure = runpy.run_path(str(source))
            self.addCleanup(plt.close, figure['fig'])
            benchmark.plot_summary(rows)
            for name in ('summary.png', 'figs/architecture.png'):
                image = plt.imread(name)
                self.assertGreater(image[:, :, :3].std(), .01)

    def test_reachability_figure_and_numeric_crosscheck(self):
        import matplotlib.pyplot as plt
        initial = set(plt.get_fignums())
        with TemporaryDirectory() as directory, patch.object(reach, 'FIGS', directory), redirect_stdout(StringIO()) as output:
            try:
                reach.main()
                self.assertTrue((Path(directory) / 'reach_combined.png').is_file())
                discrepancy = next(line for line in output.getvalue().splitlines() if 'max |difference|' in line)
                self.assertLess(float(discrepancy.split('=')[-1].split()[0]), .001)
            finally:
                for number in set(plt.get_fignums()) - initial:
                    plt.close(number)

    def test_robustness_plot_only_preserves_input_grid(self):
        import robustness_map as study
        import matplotlib.pyplot as plt
        import sys
        cells = [dict(gap=gap, dv=dv, tc=study.NOM['tc'], ve=study.NOM['ve'],
                      **{name: dict(ok=gap > 8., stop=name == 'ssc', level=3) for name in study.PLANNERS})
                 for gap in [8., 10.] for dv in [0., 2.]]
        alternate = {name: dict(ok=True, stop=name == 'ssc', level=1) for name in study.PLANNERS}
        cells.append(dict(cells[0], tc=0., **alternate))
        with TemporaryDirectory() as directory, patch.object(study, 'HERE', directory), \
                patch.object(study, 'GAPS', [8., 10.]), patch.object(study, 'DVS', [0., 2.]), \
                patch.object(sys, 'argv', ['robustness', '--plot-only']), redirect_stdout(StringIO()):
            archive = Path(directory) / 'robustness_map.json'
            archive.write_text(json.dumps(dict(cells=cells)))
            before = archive.read_bytes()
            with patch.object(plt, 'close'):
                study.main()
            figure = plt.gcf()
            self.addCleanup(plt.close, figure)
            self.assertEqual(figure.axes[1].images[0].get_array()[0, 0], 1.)
            self.assertEqual(archive.read_bytes(), before)
            self.assertTrue((Path(directory) / 'figs' / 'robustness_map.png').is_file())

    def test_ablation_evaluates_every_variant_on_its_scenarios(self):
        import ablation
        row = dict(success_rate=80., p50=1., p99=2., max_jerk=3., iso_lon=.2, level_rates={})
        with patch.object(ablation, 'aggregate', return_value=row) as aggregate, redirect_stdout(StringIO()):
            ablation.main(n_mc=3)
        self.assertEqual(aggregate.call_count, 5 * len(ablation.VARIANTS) + 4 * len(ablation.LEVEL_VARIANTS))
        self.assertTrue(all(call.kwargs == {'n_mc': 3} for call in aggregate.call_args_list))

    def test_baseline_cli_records_mixed_seed(self):
        import sys
        row = dict(rate=80., ci=[60., 95.], median_jerk=1., k=4, n=5)
        with TemporaryDirectory() as directory, patch.object(baselines_ci, 'HERE', directory), \
                patch.object(baselines_ci, 'scenario_success', return_value=row), \
                patch.object(baselines_ci, 'mixed_success', return_value=row) as mixed, \
                patch.object(sys, 'argv', ['baselines_ci', '--seed', '13']), redirect_stdout(StringIO()):
            self.assertEqual(baselines_ci.main(), 0)
            report = json.loads((Path(directory) / 'baselines_ci.json').read_text())
            self.assertTrue(all(call.kwargs['seed'] == 13 for call in mixed.call_args_list))
            self.assertEqual(report.get('seed'), 13)

    def test_threshold_driver_restores_configuration_order(self):
        import sys
        import threshold_sensitivity as study
        from unittest.mock import MagicMock
        configs = [('first', {}), ('second', {})]
        results = [dict(label=label, table2={}, mixed=dict(rate=100., exact=100., under=0.)) for label, _ in configs]
        pool = MagicMock()
        pool.return_value.__enter__.return_value.imap_unordered.return_value = reversed(results)
        with TemporaryDirectory() as directory, patch.object(study, 'HERE', directory), patch.object(study, 'Pool', pool), \
                patch.object(study, 'configs', return_value=configs), patch.object(sys, 'argv', ['sweep', '--workers', '2']), redirect_stdout(StringIO()):
            study.main()
            self.assertEqual(json.loads((Path(directory) / 'threshold_sensitivity.json').read_text()), results)
            pool.assert_called_once_with(2, maxtasksperchild=1)

    def test_legacy_mixed_run_preserves_coupled_confusion_figure(self):
        import coupled_tables
        import sys
        counts = {f'L{level}': None for level in range(5)}
        report = dict(total_episodes=5, n_per_level=1, seed=13, unsolved=5, nominal_success_rate=0.,
                      full_hae_success_rate=0., exact_selection_rate=0., under_escalation_rate=0.,
                      over_escalation_rate=0., per_level_nominal_success=counts, per_level_full_success=counts,
                      confusion=np.zeros((5, 5), dtype=int).tolist())
        with TemporaryDirectory() as directory, patch.object(mixed_benchmark, 'HERE', directory), \
                patch.object(mixed_benchmark, 'FIG_DIR', directory), patch.object(mixed_benchmark, 'run_mixed_benchmark', return_value=report) as run, \
                patch.object(sys, 'argv', ['mixed', '--seed', '13', '--n-per-level', '1']), redirect_stdout(StringIO()):
            target = Path(directory) / 'mixed_level_confusion.png'
            coupled_tables.plot_confusion(np.eye(5, dtype=int), target)
            coupled_png = target.read_bytes()
            self.assertEqual(mixed_benchmark.main(), 0)
            run.assert_called_once_with(1, 13)
            self.assertEqual(json.loads((Path(directory) / 'mixed_results.json').read_text()), report)
            self.assertTrue(target.read_bytes() == coupled_png, 'legacy plot replaced the coupled confusion matrix')
            self.assertTrue((Path(directory) / 'legacy_mixed_level_confusion.png').is_file())

    def test_solver_equivalence_is_not_zero_when_all_pairs_are_skipped(self):
        import direct_osqp_proto as study
        trajectory = np.zeros((6, 41))
        from unittest.mock import Mock
        fast = Mock(return_value=(None, 'infeasible_fast', .001))
        solver = SimpleNamespace(solve=fast)
        comparison = Mock(side_effect=[(None, 'infeasible', .001)] * 20 + [(trajectory, 'solved', .001)] * 300)
        with patch.object(study, 'CoupledQP', return_value=SimpleNamespace(solve=comparison)), \
                patch.object(study, 'DirectCoupledOSQP', return_value=solver), redirect_stdout(StringIO()) as output:
            study.main()
        self.assertEqual(output.getvalue().count('(skip)'), 20)
        self.assertEqual(fast.call_count, 320)
        self.assertTrue(all(call.kwargs == {'backstop': False} for call in fast.call_args_list))
        self.assertIn('accepted=0/300 rejected=300', output.getvalue())
        self.assertNotIn('speedup (median)', output.getvalue())
        self.assertIn('equivalence inconclusive', output.getvalue())
        self.assertNotIn('worst relative objective gap = 0.00e+00', output.getvalue())

    def test_equivalence_reports_costs_not_just_equal_tracking_states(self):
        import direct_osqp_proto as study
        trajectory = np.zeros((6, 41))
        def solved(*args, **kwargs):
            return trajectory, 'optimal', .001
        with patch.object(study, 'CoupledQP', return_value=SimpleNamespace(solve=solved, obj_val=100.)), \
                patch.object(study, 'DirectCoupledOSQP', return_value=SimpleNamespace(solve=solved, obj_val=105.)), \
                redirect_stdout(StringIO()) as output:
            study.main()
        self.assertIn('worst relative full objective gap = 5.00e-02', output.getvalue())

    def test_scored_hold_does_not_pass_the_stop_position(self):
        start = np.array([0., .2, -8.])
        lateral = np.zeros(3)
        end, lat_end = common.hold_acceleration(start, lateral, .2)
        samples = list(common.executed_samples(start, lateral, end, lat_end, .2, no_plan=True))
        for elapsed, station, _ in samples:
            moving = min(elapsed, .025)
            self.assertAlmostEqual(station, .2 * moving - 4. * moving**2, places=9)

    def test_partial_coupled_tables_preserve_sample_counts(self):
        import coupled_tables as study
        import sys
        with TemporaryDirectory() as directory:
            archive = Path(directory) / 'coupled_tables.json'
            archive.write_text(json.dumps(dict(n_mc=50, table1={'A': 1}, table2={'B': 2})))
            with patch.object(study, 'HERE', directory), patch.object(study, 'table3', return_value={}), \
                    patch.object(sys, 'argv', ['tables', '--tables', '3']), redirect_stdout(StringIO()):
                study.main()
            self.assertEqual(json.loads(archive.read_text())['n_mc'], 50)
            with patch.object(study, 'HERE', directory), patch.object(study, 'table1', return_value={}), \
                    patch.object(sys, 'argv', ['tables', '--tables', '1', '--n-mc', '7']), redirect_stdout(StringIO()):
                study.main()
            report = json.loads(archive.read_text())
            self.assertEqual(report['table_n_mc'], {'table1': 7, 'table2': 50})
            self.assertIsNone(report['n_mc'])

    def test_legacy_figures_do_not_replace_coupled_paper_figures(self):
        import make_scenario_figs as paper
        history = dict(s_hist=[1., 2.], v_hist=[5., 5.], l_hist=[0., 0.], success=True,
                       collided=False, avg_speed=5.)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), \
                patch.object(paper, 'FIG', directory), patch.object(benchmark, 'FIG', directory), \
                patch.object(paper, 'rollout', return_value=history), patch.object(benchmark, 'rollout', return_value=history):
            paper.main()
            before = {path: path.read_bytes() for path in Path(directory).glob('scenario_*.png')}
            self.assertEqual({path.stem for path in before}, {'scenario_D', 'scenario_E'})
            benchmark.plot_representative()
            self.assertEqual([path.name for path, data in before.items() if path.read_bytes() != data], [])
            self.assertEqual(len(list(Path(directory).glob('legacy_scenario_*.png'))), 5)

    def test_filtered_bicycle_run_preserves_full_report(self):
        import bicycle_closed_loop as study
        import sys
        partial = dict(success_rate=100., collisions=0, max_peak_friction=.5,
                       max_steer_deg=1., max_abs_lat_err=.01)
        with TemporaryDirectory() as directory:
            archive = Path(directory) / 'bicycle_closed_loop.json'
            archive.write_text('{"scenarios":{"complete":true}}')
            with patch.object(study, 'HERE', directory), patch.object(study, 'aggregate', return_value=partial), \
                    patch.object(sys, 'argv', ['bicycle_closed_loop', '--only', 'A']), redirect_stdout(StringIO()):
                study.main()
            self.assertIn('complete', json.loads(archive.read_text())['scenarios'])
            filtered = json.loads((Path(directory) / 'bicycle_closed_loop_A.json').read_text())
            self.assertEqual(list(filtered['scenarios'].values()), [partial])

    def test_ssc_comparison_restores_planner_and_box_defaults(self):
        import ssc_compare as study
        from contextlib import chdir
        original, box_size = adversarial.CoupledAsyncHAE, ssc.H_SEG
        event = dict(collided=False, min_gap=30., final_v=3., event=(30., 3., 0.))
        with TemporaryDirectory() as directory, chdir(directory), redirect_stdout(StringIO()), \
                patch.object(study, 'SCN', []), patch.object(study, 'SSCPlanner', return_value=None), \
                patch.object(adversarial, 'run', return_value=event), patch.object(study, 'rollout'), \
                patch.object(study, '_episode_success', return_value=True), \
                patch.object(adversarial, 'CoupledAsyncHAE', original), patch.object(ssc, 'H_SEG', box_size), \
                patch.object(study, 'OUT', os.path.join(directory, 'ssc_compare.json')):
            study.main()
            self.assertEqual((adversarial.CoupledAsyncHAE, ssc.H_SEG), (original, box_size))

    def test_l3_sweep_applies_requested_gap_to_every_comparator(self):
        import l3_sweep
        import sys
        seen = []
        def measure(planner, scenario):
            seen.append((type(planner), scenario.obstacles[0].s0))
            return dict(success=isinstance(planner, coupled.CoupledSingleStageHAE))
        with patch.object(sys, 'argv', ['sweep', '--gaps', '21', '--n-mc', '2']), \
                patch.object(l3_sweep, 'rollout', side_effect=measure), redirect_stdout(StringIO()), np.errstate():
            l3_sweep.main()
        self.assertEqual(seen, [(cls, 21.) for cls in (coupled.CoupledSingleStage, coupled.CoupledHAELevel3,
                                                       coupled.CoupledSingleStageHAE) for _ in range(2)])

    def test_strict_verification_emits_consistent_artifacts_on_failed_claim(self):
        import sys
        import verify_results as checks
        row = dict(success_rate=0., max_jerk=1., p99=2., escape_rate=0., level_rates={})
        mixed = dict(full_hae_success_rate=0., exact_selection_rate=0., under_escalation_rate=100.)
        with TemporaryDirectory() as directory, patch.object(checks, 'HERE', directory), \
                patch.object(checks, 'FIG_DIR', directory), patch.object(checks, 'aggregate', return_value=row), \
                patch.object(checks, 'run_mixed_benchmark', return_value=mixed), \
                patch.object(sys, 'argv', ['verify', '--n-mc', '1', '--strict']), redirect_stdout(StringIO()):
            self.assertEqual(checks.main(), 1)
            self.assertFalse(json.loads((Path(directory)/'verification.json').read_text())['claims']['all_pass'])
            self.assertIn('Overall status: **FAIL**', (Path(directory)/'verification.md').read_text())
            self.assertGreater((Path(directory)/'verification_dashboard.png').stat().st_size, 1000)

    def test_skeleton_verifier_scores_the_future_hard_states(self):
        import verify_skeleton as skeleton
        from unittest.mock import Mock
        fixture = Mock(N=4, dt=.2, k_hard=2, ref_v=15.)
        states = np.zeros((6, 5)); states[0] = np.arange(5)*3.; states[1] = 15.
        fixture.X.value = states
        fixture.set_corridor.return_value = None
        fixture.solve.return_value = ('optimal', 2.1, 2.)
        fixture.P_matrix.return_value = np.eye(1)
        corridor = (states[0, 1:]-.01, states[0, 1:]+.01, np.full(4, -1.), np.ones(4))
        with patch.object(skeleton, 'CoupledSpatiotemporalQP', return_value=fixture), \
                patch.object(skeleton, 'nominal_corridor', return_value=corridor), \
                redirect_stdout(StringIO()) as output, np.errstate():
            self.assertEqual(skeleton.main(), 1)
        self.assertIn('FAIL  C1 fixed-skeleton sub-ms core', output.getvalue())
        self.assertIn('PASS  C3 temporal stratification', output.getvalue())

    def test_empty_box_study_is_strict_json(self):
        from multiprocessing.dummy import Pool
        with patch.object(robustness_map, 'Pool', Pool), redirect_stdout(StringIO()):
            stats = robustness_map.box_check([], [.4], 1)['0.4']
        self.assertEqual(stats['n'], 0)
        self.assertIsNone(stats['median_jerk'])
        json.dumps(stats, allow_nan=False)

    def test_factorization_fresh_solver_receives_updated_settings_and_warm_start(self):
        from unittest.mock import Mock
        with patch.object(osqp.OSQP, 'setup', osqp.OSQP.setup):
            definitions = runpy.run_path(str(Path(replay.__file__).with_name('nuplan_factorization.py')))
            proxy_cls = definitions['_Proxy']
            original = Mock(_cap=(np.eye(1), np.eye(1), {'max_iter':1000}))
            proxy = proxy_cls(original, 'fresh_warm_xy')
            proxy.update_settings(max_iter=75)
            vector = np.ones(1)
            proxy.update(vector, vector, vector)
            proxy.warm_start(x=vector, y=vector)
            fresh = Mock(); fresh.solve.return_value.info.status_val = 3
            with patch.object(osqp, 'OSQP', return_value=fresh):
                proxy.solve()
            fresh.warm_start.assert_called_once_with(x=vector, y=vector)
            self.assertEqual(fresh.setup.call_args.kwargs['max_iter'], 75)

    def test_l1_probe_sweeps_shipped_planner_parameters(self):
        import l1_probe
        seen = []
        def measure(planner, scene):
            seen.append((planner.L1_LAMBDA, planner.L1_VREF))
            return dict(success=True, avg_speed=5., max_jerk=0.)
        with patch.object(l1_probe, 'rollout', side_effect=measure), redirect_stdout(StringIO()):
            l1_probe.main()
        self.assertEqual(seen[:-1], [(weight, speed) for weight in (0., 3., 6., 12., 24., 48.) for speed in (0., 5.)])
        self.assertEqual(seen[-1], (coupled.CoupledSingleStageHAE.L1_LAMBDA, coupled.CoupledSingleStageHAE.L1_VREF))

    def test_async_studies_pool_cycles_but_take_median_of_episode_peaks(self):
        import async_latency
        import async_rerun
        from contextlib import chdir
        samples = [dict(success=index % 2 == 0, max_jerk=index, latencies=[1., 3.]) for index in range(50)]
        with TemporaryDirectory() as directory, chdir(directory), redirect_stdout(StringIO()), np.errstate(), \
                patch.object(async_latency, 'OUT', os.path.join(directory, 'async_latency.json')), \
                patch.object(async_rerun, 'OUT', os.path.join(directory, 'async_tables.json')):
            with patch.object(async_latency, 'CoupledAsyncHAE', return_value=None), \
                    patch.object(async_latency, 'rollout', side_effect=samples*5):
                async_latency.main()
            with patch.object(async_rerun, 'CoupledAsyncHAE', return_value=None), \
                    patch.object(async_rerun, '_episode_success', side_effect=lambda scene, result: result['success']), \
                    patch.object(async_rerun, 'rollout', side_effect=samples*6):
                async_rerun.main()
            latency = json.loads(Path('async_latency.json').read_text())
            results = json.loads(Path('async_tables.json').read_text())
        self.assertEqual(set(latency), set('ABCDE'))
        self.assertEqual(set(results['table1']), set(latency))
        for tag, stats in latency.items():
            self.assertEqual(stats, dict(n=100, p99=3., max=3.))
            row = results['table1'][tag]
            self.assertEqual((row['rate'], row['jerk'], row['episode_peak_jerks']), (50., 24.5, list(range(50))))
        self.assertEqual(results['mixed']['rate'], 50.)

    def test_factorization_ignores_old_cache_and_preserves_output_on_empty_input(self):
        import sys
        with patch.object(osqp.OSQP, 'setup', osqp.OSQP.setup), TemporaryDirectory() as directory:
            entry = runpy.run_path(str(Path(replay.__file__).with_name('nuplan_factorization.py')))['main']
            (Path(directory)/'qp_instances_1.pkl').write_bytes(b'stale cache')
            output = Path(directory)/'out.json'
            output.write_text('previous result')
            with patch.dict(entry.__globals__, record=lambda count: []), \
                    patch.object(sys, 'argv', ['factorization', '--windows', '1', '--out', str(Path(directory)/'out.json')]), \
                    warnings.catch_warnings(), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(SystemExit, 'No QP solves recorded'):
                    entry()
            self.assertEqual(output.read_text(), 'previous result')

    def test_l3_claim_requires_improvement_over_l2(self):
        import verify_results as checks
        row = dict(success_rate=100., max_jerk=1., escape_rate=100., level_rates={'L1':100., 'L2':100.})
        with patch.object(checks, 'aggregate', side_effect=lambda *args, **kwargs: row.copy()):
            tables = checks.run_benchmarks(1)
            levels = checks.run_level_ablation(1)
        levels['B_L3']['SingleStage']['success_rate'] = 0.
        mixed = dict(full_hae_success_rate=100., exact_selection_rate=100., under_escalation_rate=0.)
        claims = checks.evaluate_claims({'pass':True}, {'pass':True}, tables, levels, mixed, {'pass':True})
        self.assertFalse(claims['l3_emergency_qp_recovers_moderate_cutin'])

    def test_latency_profile_counts_actual_solves(self):
        import profile_latency
        import ssc_compare
        single = profile_latency.profile_single_qp(2)
        plan = profile_latency.profile_plan(planners.SingleStage, 2)
        self.assertIn('summed AxisQP reported wall time / cycle (ms)', plan)
        self.assertGreaterEqual(plan['QP solves / cycle'][0], 2)
        for value in single.values():
            if value is not None:
                self.assertGreaterEqual(value[0], 0.)
                self.assertGreaterEqual(value[1], value[0])
        # every cycle of every instance counts, a one-cycle episode too: there is no
        # warm-up instance any more (39e4743)
        with patch.object(ssc_compare, 'INSTANCES', []):
            planner = ssc_compare.CountingSSC(common.TripleIntegrator())
            scene = scenarios.make_scenario_A()
            statuses = []
            for cycle in range(2):
                _, _, info = planner.plan(scene, [0.,scene.ego_v,0.], np.zeros(3), cycle*.2)
                statuses.append(info['status'])
            _, _, info = ssc_compare.CountingSSC(common.TripleIntegrator()).plan(scene, [0.,scene.ego_v,0.], np.zeros(3), 0.)
            statuses.append(info['status'])
            self.assertEqual(ssc_compare.episode_statuses(), collections.Counter(statuses))

    def test_paper_table_dispatch_and_claim_gate(self):
        import verify_results as checks
        def measured(cls, factory, n_mc):
            success = 100. if cls in (planners.SingleStageHAE, checks.HAELevel3) else 0.
            return dict(success_rate=success, max_jerk=1., escape_rate=100., level_rates=dict(L1=100., L2=100.))
        with patch.object(checks, 'aggregate', side_effect=measured):
            tables = checks.run_benchmarks(1)
            ablated = checks.run_ablation(1)
            levels = checks.run_level_ablation(1)
        self.assertEqual(len(tables), 5)
        self.assertTrue(all(set(row) == {'A','B'} for row in ablated.values()))
        levels['E_L4']['HAELevel3']['success_rate'] = 0.
        passed = {'pass': True}
        mixed = dict(full_hae_success_rate=100., exact_selection_rate=90., under_escalation_rate=5.)
        self.assertTrue(checks.evaluate_claims(passed, passed, tables, levels, mixed, passed)['all_pass'])
        mixed['exact_selection_rate'] = 89.9
        self.assertFalse(checks.evaluate_claims(passed, passed, tables, levels, mixed, passed)['all_pass'])

    def test_level_tables_and_mixed_success_denominators(self):
        with patch.object(coupled_tables, 'scenario_success', return_value=dict(rate=50., median_jerk=1.)), redirect_stdout(StringIO()):
            primary = coupled_tables.table1(2)
            levels = coupled_tables.table2(2)
        for scenario, row in primary.items():
            self.assertEqual('Max-brake bound (reference)' in row, scenario[0] in 'BE')
        for row in levels.values():
            self.assertEqual(set(row), {name for name, cls in coupled_tables.LEVELS})
        with patch.object(baselines_ci, 'rollout', return_value=dict(collided=False, deadlock=False, avg_speed=0.)):
            mixed = baselines_ci.mixed_success(lambda model: None, n_per_level=1)
        self.assertEqual((mixed['k'], mixed['n'], mixed['rate']), (2, 5, 40.))
        configs = threshold_sensitivity.configs()
        self.assertEqual(configs[0], ('default', None, None))
        self.assertEqual(len({label for label, _, _ in configs}), len(configs))

    def test_sweep_and_coupled_table_keep_unsolved_cases(self):
        failed = dict(collided=True, avg_speed=0., deadlock=True, escape_level=4)
        with patch.object(coupled_tables, 'rollout', return_value=failed), \
                patch.object(coupled_tables, 'plot_confusion'), redirect_stdout(StringIO()):
            table = coupled_tables.table3(1)['oracle']
        with patch.object(benchmark, 'rollout', return_value=failed), \
                patch.object(baselines_ci, 'scenario_success', return_value=dict(rate=0., median_jerk=0.)), \
                warnings.catch_warnings(), np.errstate(all='ignore'):
            sweep = threshold_sensitivity._evaluate(('default', None, None))['mixed']
        for report, count in [(table, 5), (sweep, 50)]:
            self.assertEqual((report['unsolved'], report['total_episodes']), (count, count))
            self.assertEqual((report['exact'], report['over'], report['under']), (0., 0., 0.))
            self.assertEqual(np.sum(report['confusion']), 0)

    def test_factorization_modes_preserve_accepted_trajectory(self):
        with patch.object(osqp.OSQP, 'setup', osqp.OSQP.setup):
            import nuplan_factorization as experiment
            arguments = (np.array([0., 8., 0., 0., 0., 0.]), np.full(40, -50.), np.full(40, 100.), 0., 8.)
            solver = coupled.DirectCoupledOSQP(common.TripleIntegrator())
            attempts = []
            experiment.record_attempts(solver, attempts)
            for offset in (.4, -.7):
                solver.alat_offset[:] = offset
                solver.solve(*arguments)
            self.assertEqual([attempt.offsets[0] for attempt in attempts], [.4, -.7])
            reference = None
            for mode in ('reuse', 'numeric', 'fresh_cold', 'fresh_warm_x', 'fresh_warm_xy'):
                with self.subTest(mode=mode):
                    rows = experiment.replay_mode([attempts], mode)
                    self.assertEqual(len(rows), 2)
                    for row in rows:
                        self.assertTrue(row['ok'])
                        if reference is None:
                            reference = row['X']
                        np.testing.assert_allclose(row['X'], reference, atol=.01)
            attempts[0].offsets[:] = 0.
            with self.assertRaisesRegex(ValueError, 'vectors differ'):
                experiment.replay_mode([attempts], 'reuse')

    def test_seeded_scenario_aggregators_agree_on_clear_road(self):
        def factory(rng=None, noise=0.):
            return scenarios.Scenario('A', 0., 8., [], False, 3.2, 8.)
        table = baselines_ci.scenario_success(coupled.CoupledSingleStageHAE, factory, n_mc=1)
        comparison = benchmark.aggregate(coupled.CoupledSingleStageHAE, factory, n_mc=1)
        bicycle_result = bicycle_closed_loop.aggregate(factory, n_mc=1)
        self.assertEqual((table['k'], table['n'], table['rate']), (1, 1, 100.))
        self.assertEqual(comparison['success_rate'], table['rate'])
        self.assertEqual(comparison['max_jerk'], table['median_jerk'])
        self.assertEqual(bicycle_result['success_rate'], 100.)

    def test_mixed_report_uses_all_episode_denominator(self):
        failed = dict(collided=True, avg_speed=0., deadlock=True, escape_level=4, escape_levels_used=[4])
        passed = dict(failed, collided=False, avg_speed=15., deadlock=False)
        outcomes = [failed]*20 + [failed]*4 + [passed]
        with patch.object(mixed_benchmark, 'rollout', side_effect=outcomes):
            report = mixed_benchmark.run_mixed_benchmark(1)
        self.assertEqual((report['unsolved'], report['exact_selection_rate']), (4, 20.))
        self.assertEqual([row['required_level'] for row in report['records']], [None]*4+[4])
        with TemporaryDirectory() as directory:
            destination = Path(directory) / 'mixed.md'
            mixed_benchmark.write_markdown(report, destination)
            text = destination.read_text()
        self.assertIn('Unsolved (no required level): 4', text)
        self.assertIn('Exact level selection: 20.0%', text)

    def test_box_length_comparison_uses_max_brake_safe_cells(self):
        from multiprocessing.dummy import Pool
        base = dict(gap=100., dv=0., tc=1., ve=8., hae=dict(ok=True,stop=False))
        cells = [dict(base, max_brake=dict(ok=True)), dict(base, gap=0., max_brake=dict(ok=False))]
        with patch.object(robustness_map, 'Pool', Pool), patch.object(robustness_map, '_M', None), \
                patch.object(ssc, 'H_SEG', ssc.H_SEG), warnings.catch_warnings(), redirect_stdout(StringIO()):
            sweep = robustness_map.box_check(cells, [.4], 1)['0.4']
        self.assertEqual((sweep['n'], sweep['success'], sweep['stops']), (1, 1, 0))
        self.assertEqual(sweep['ssc_stops_hae_not'], 0)

    def test_benchmark_markdown_preserves_denominators_and_units(self):
        stats = dict(success_rate=80., p50=1., p99=2., max_jerk=3., iso_lon=.4, escape_rate=20.,
                     aeb_rate=0., level_rates={f'L{level}':0. for level in range(1,5)})
        with patch.object(benchmark, 'aggregate', side_effect=lambda *args, **kwargs: stats.copy()), \
                TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            rows = benchmark.run_table(5)
            destination = Path(directory)/'table.md'
            benchmark.write_markdown(rows, destination)
            text = destination.read_text()
        self.assertEqual(text.count('| Success rate | 80.0% | 80.0% | 80.0% |'), 5)
        self.assertEqual(text.count('| Median peak jerk (m/s^3) | 3.00 | 3.00 | 3.00 |'), 5)

    def test_confidence_intervals_and_cluster_weighting(self):
        low, high = baselines_ci.wilson(5, 10)
        np.testing.assert_allclose([low, high], [23.66, 76.34], atol=.01)
        windows = [dict(log=log, event=event) for log, event in [('a', 0), ('a', 0), ('b', 1)]]
        np.testing.assert_allclose(analysis.cluster_ci(windows, lambda row: row['event']), [1/3, 0., 1.])

    def test_trigger_categories_exclude_progress_only_escape(self):
        safe = dict(levels=[], genuine=False, min_gap=20., min_ttc=10., s_end=12.)
        windows = [dict(hae=dict(safe, levels=[level], s_end=15.), no_hae=dict(safe, **changes), tags=[])
                   for level, changes in [(1, {}), (3, {'genuine': True}), (4, {'min_gap': 0.}), (3, {})]]
        windows[1]['tags'] = ['stationary']
        triggers = analysis.trigger_classes(windows, 'hae')
        for kind in ('collision-critical', 'margin-critical', 'unnecessary'):
            self.assertEqual(triggers[kind]['n'], 1)
            self.assertEqual(triggers[kind]['hae_recovered'], 1)
        gain = analysis.progress_escapes(windows, 'hae')
        self.assertEqual((gain['n'], gain['progress_gain_median']), (1, 3.))
        self.assertEqual(analysis.by_tag(windows, ['no_hae'])['stationary/queue']['no_hae'], 1)

    def test_planner_table_keeps_safety_when_expert_progress_is_undefined(self):
        row = dict(lat_ms=[1.], backstop=[False], backstop_ms=[], statuses=['optimal'],
                   progress=None, max_jerk=0., genuine=False, collided=False, rear_ended=False,
                   levels=[], lane_changed=False, coll_info=None, min_gap=20., min_ttc=10., n_obs=[0], iters=[5])
        table = analysis.planner_table([dict(log='stationary', hae=row)], 'hae')
        self.assertEqual(table['genuine_at_fault'][0], 0.)
        self.assertIsNone(table['progress_p10'])

    def test_robustness_summary_handles_no_avoidable_cells(self):
        cell = {name: {'ok': False} for name in robustness_map.PLANNERS}
        summary = robustness_map.summarize([cell])
        self.assertEqual(summary['n_max_brake_safe'], 0)
        self.assertIsNone(summary['hae']['rate_max_brake_safe'])

    def test_max_brake_collision_is_not_reported_as_unavoidable(self):
        cells = []
        for max_brake_ok in (False, True):
            cell = {name: dict(ok=True, level=0, stop=False, jerk=0.)
                    for name in robustness_map.PLANNERS}
            cell['max_brake']['ok'] = max_brake_ok
            cells.append(cell)
        summary = robustness_map.summarize(cells)
        self.assertEqual(summary['coupled']['success_when_max_brake_fails'], 1)
        self.assertNotIn('success_unavoidable', summary['coupled'])

    def test_mixed_family_scoring_and_reproducibility(self):
        for level in range(5):
            scene = mixed_benchmark.sample_mixed_case(level, np.random.default_rng(111))
            self.assertEqual(scene, mixed_benchmark.sample_mixed_case(level, np.random.default_rng(111)))
            stopped = dict(collided=False, avg_speed=0., deadlock=True)
            self.assertEqual(mixed_benchmark._episode_success(scene, stopped), level >= 3)
            self.assertFalse(mixed_benchmark._episode_success(scene, dict(stopped, collided=True)))


class ClosedLoopContracts(unittest.TestCase):
    def test_baselines_never_fabricate_an_escape(self):
        model = common.TripleIntegrator()
        split = planners.SingleStage(model)
        joint = coupled.CoupledSingleStage(model)
        scene = scenarios.make_scenario_C()
        state = np.zeros(3)
        corridor = scenarios.build_homotopy(scene, 0., 0., 0., model)
        self.assertEqual(split._hae_escape(scene, state, state, 0., [(corridor,)]), (corridor, None, 'infeasible', 0))
        self.assertEqual(split._hae_perturb(scene, state, 0., corridor), (None, 'infeasible'))
        self.assertEqual(split._hae_topology(scene, state, state, 0.), (None, None, 'infeasible'))
        self.assertEqual(joint._escape(scene, state, state, 0., np.zeros(6)), (None, None, 'infeasible', 0))
        self.assertEqual(joint._topology(scene, state, 0., np.zeros(6), 0.), (None, None, 'infeasible'))

    def test_cached_plan_matching_uses_absolute_station_error(self):
        model = common.TripleIntegrator()
        scene = scenarios.make_scenario_A()
        scene.obstacles = []
        lon = np.tile([100000., 0., 0.], (model.N, 1))
        lat = np.zeros_like(lon)
        for cls in (CoupledAsyncHAE, ssc.SSCPlanner):
            with self.subTest(planner=cls.__name__):
                planner = cls(model)
                if isinstance(planner, ssc.SSCPlanner):
                    planner.prev = (lon, lat)
                else:
                    planner.last_lon, planner.last_lat = lon, lat
                held = planner._prev_still_safe(scene, 0., lon[0] + [.75, 0., 0.], lat[0])
                self.assertFalse(held is not None, 'accepted a plan from 0.75 m away')

    def test_no_plan_rollout_integrates_last_acceleration(self):
        model = common.TripleIntegrator()
        scene = scenarios.Scenario('A', 0., 5., [], False, .41, 5.)
        first = model.A @ [0., 5., 0.] + model.B[:, 0]*5.
        responses = [(first[None, :], np.zeros((1, 3)), {'latency_ms':0.}), (None, None, {'latency_ms':0.})]
        planner = SimpleNamespace(m=model, plan=lambda *args: responses.pop(0))
        result = benchmark.rollout(planner, scene)
        expected = model.A @ first
        np.testing.assert_allclose([result['s_hist'][-1], result['v_hist'][-1]], expected[:2])

    def test_failed_optional_l1_preserves_feasible_nominal_plan(self):
        model = common.TripleIntegrator()
        scene = scenarios.make_scenario_C()
        planner = planners.SingleStageHAE(model)
        with patch.object(planner, '_hae_perturb', return_value=(None, 'infeasible')) as attempted:
            lon, _, info = planner.plan(scene, np.zeros(3), np.zeros(3), 0.)
        attempted.assert_called_once()
        self.assertIsNotNone(lon)
        self.assertFalse(info['escaped'])

    def test_soft_distance_ablation_preserves_stale_intent(self):
        import ablation
        scene = scenarios.make_scenario_C()
        for cls in [ablation.SingleStageSoftDist, ablation.SingleStageSoftEmerg]:
            with self.subTest(planner=cls.__name__):
                with patch.object(ablation, 'cruise_reference', wraps=planners.cruise_reference) as reference:
                    cls(common.TripleIntegrator()).plan(scene, np.zeros(3), np.zeros(3), 0.)
                self.assertEqual(reference.call_args.args[1], scene.desired_speed)

    def test_adversarial_driver_detects_contact_between_lateral_endpoints(self):
        model = common.TripleIntegrator(1, adversarial.DT)
        scene = scenarios.Scenario('F', 0., 0., [scenarios.Obstacle(0., 0., 2.061)], False, .8, 0.)
        def command(view, lon, lat, time):
            return np.array([lon]), model.propagate(lat, [4. if time == 0. else -4.]), {'latency_ms': 0.}
        fourth_start = common.TripleIntegrator(3, model.dt).propagate(np.zeros(3), [4.,-4.,-4.])[-1]
        fourth_end = model.propagate(fourth_start, [-4.])[0]
        self.assertLess(max(fourth_start[0], fourth_end[0]), .061)
        self.assertGreater(common.TripleIntegrator(1,.08).propagate(fourth_start, [-4.])[0,0], .061)
        with patch.object(adversarial, 'CoupledAsyncHAE', return_value=SimpleNamespace(plan=command)):
            self.assertTrue(adversarial.run(scene)['collided'])

    def test_odd_monte_carlo_size_runs_requested_episode_count(self):
        result = dict(event=(15., 3., 0.), collided=False, trig=None)
        with patch.object(adversarial, 'run', return_value=result) as run, redirect_stdout(StringIO()):
            adversarial.monte_carlo(3, seed=8)
        self.assertEqual(run.call_count, 3)

    def test_initial_acceleration_counts_toward_episode_peak_jerk(self):
        model = common.TripleIntegrator(1, .2)
        scene = scenarios.Scenario('B', 0., 5., [], False, .4, 5.)
        def command(scene, lon, lat, time):
            return model.propagate(lon, [(1.-lon[2])/.2]), model.propagate(lat, [0.]), {'latency_ms': 0.}
        planner = SimpleNamespace(m=model, plan=command)
        for execute in [benchmark.rollout, bicycle_closed_loop.rollout_bicycle]:
            with self.subTest(driver=execute.__name__):
                self.assertAlmostEqual(execute(planner, scene)['max_jerk'], 5., places=6)

    def test_planner_families_follow_clear_lane(self):
        model = common.TripleIntegrator()
        scene = scenarios.Scenario('A', 0., 8., [], False, .8, 8.)
        families = (planners.DecoupledBaseline, planners.SingleStage, planners.SingleStageHAE,
                    coupled.CoupledSingleFallback, coupled.CoupledSoftConstrained, CoupledAsyncHAE)
        for planner_type in families:
            with self.subTest(planner=planner_type.__name__):
                result = benchmark.rollout(planner_type(model), scene)
                self.assertTrue(result['success'])
                self.assertFalse(result['aeb'])
                self.assertGreater(result['s_hist'][-1], 5.)
                np.testing.assert_allclose(result['l_hist'], 0., atol=.005)

    def test_merge_topology_tracks_selected_lane(self):
        model = common.TripleIntegrator()
        scene = scenarios.Scenario('D', 0., 10., [], True, 1., 10.)
        solver = coupled.DirectCoupledOSQP(model)
        homotopy, solution = coupled.merge_topology(solver, scene, 0., 0., [0.,10.,0.,0.,0.,0.],
                                                   scenarios.ADJ_LANE, model, 10.)
        self.assertIsNotNone(solution)
        self.assertTrue(coupled.corridor_satisfied(solver, solution, homotopy))
        self.assertAlmostEqual(solution[3,-1], scenarios.ADJ_LANE, delta=.2)