import unittest
import sqlite3
import runpy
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


class DynamicsContracts(unittest.TestCase):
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


class PlanningContracts(unittest.TestCase):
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


class ReplayContracts(unittest.TestCase):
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
                    INSERT INTO lidar_pc VALUES (2,1200000,1),(1,1000000,1);
                    INSERT INTO category VALUES (1,'vehicle');
                    INSERT INTO track VALUES (1,1,5,2);
                    INSERT INTO lidar_box VALUES (2,1,4,0,5,0,0),(1,1,3,0,5,0,0);
                    INSERT INTO scenario_tag VALUES (2,'stationary');
                ''')
            finally:
                connection.close()
            log = replay.load_log(database)
        np.testing.assert_allclose(log['t'], [0., .2])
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
            replay_mode = runpy.run_path(str(Path(replay.__file__).with_name('nuplan_factorization.py')))['replay_mode']
            arguments = (np.array([0., 8., 0., 0., 0., 0.]), np.full(40, -50.), np.full(40, 100.), 0., 8.)
            reference = None
            for mode in ('reuse', 'numeric', 'fresh_cold', 'fresh_warm_x', 'fresh_warm_xy'):
                with self.subTest(mode=mode):
                    rows = replay_mode([[arguments, arguments]], mode)
                    self.assertEqual(len(rows), 2)
                    for row in rows:
                        self.assertTrue(row['ok'])
                        if reference is None:
                            reference = row['X']
                        np.testing.assert_allclose(row['X'], reference, atol=.01)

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
        self.assertEqual(summary['n_avoidable'], 0)
        self.assertIsNone(summary['hae']['rate_avoidable'])

    def test_mixed_family_scoring_and_reproducibility(self):
        for level in range(5):
            scene = mixed_benchmark.sample_mixed_case(level, np.random.default_rng(111))
            self.assertEqual(scene, mixed_benchmark.sample_mixed_case(level, np.random.default_rng(111)))
            stopped = dict(collided=False, avg_speed=0., deadlock=True)
            self.assertEqual(mixed_benchmark._episode_success(scene, stopped), level >= 3)
            self.assertFalse(mixed_benchmark._episode_success(scene, dict(stopped, collided=True)))


class ClosedLoopContracts(unittest.TestCase):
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