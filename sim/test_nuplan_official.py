"""Tests of the devkit planner plug-in; skipped without the nuPlan devkit and tuplan_garage
(run with the devkit environment, ~/nuplan-env/bin/python)."""
import pickle
import json
import unittest
import unittest.mock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

try:
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan_official import hae_nuplan_planner as wrapper
    import nuplan_replay as nr
    from common import TripleIntegrator
    HAVE_DEVKIT = True
except ImportError:
    HAVE_DEVKIT = False


def ego(x=0., y=0., heading=0., v=10., t_us=0):
    return EgoState.build_from_center(
        center=StateSE2(x, y, heading), center_velocity_2d=StateVector2D(v, 0.),
        center_acceleration_2d=StateVector2D(0., 0.), tire_steering_angle=0.,
        time_point=TimePoint(t_us), vehicle_parameters=get_pacifica_parameters())


@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit and tuplan_garage")
class WrapperPlanner(unittest.TestCase):
    def planner(self, variant="hae", **kw):
        p = wrapper.HAENuPlanPlanner(variant=variant, **kw)
        p._model = TripleIntegrator(N=40, dt=wrapper.DT_PLAN)
        p._ref = nr.RefLine(np.array([[0., 0.], [300., 0.]]), 0., 0.)
        p._kappa = np.zeros(len(p._ref.s))
        p._sgn = 1.0
        return p

    def test_rejects_unknown_variant(self):
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant="oracle")

    def test_static_bypass_needs_room_for_the_whole_car_and_returns_to_route(self):
        from shapely.geometry import LineString, box
        from nuplan_official.static_bypass import find_bypass
        ref = self.planner()._ref
        parked = box(26., .45, 31., 2.45)
        wide = box(-10., -3.4, 100., 2.5)
        narrow = box(-10., -1.32, 100., 1.32)
        path = find_bypass(ref, 0., [parked], wide, length=5.2, width=2.3)
        self.assertIsNotNone(path)
        np.testing.assert_allclose(path[0], [0., 0.], atol=1e-6)
        self.assertGreater(path[-1, 0], 38.)
        self.assertAlmostEqual(path[-1, 1], 0., places=6)
        tube = LineString(path).buffer(1.15)
        self.assertTrue(wide.covers(tube))
        self.assertTrue(parked.disjoint(tube))
        self.assertIsNone(find_bypass(ref, 0., [parked], narrow, length=5.2, width=2.3))
        self.assertIsNone(find_bypass(ref, 0., [], wide, length=5.2, width=2.3))

    def test_static_bypass_can_take_opposite_sides_without_leaving_its_lane(self):
        import shapely
        from nuplan_official.static_bypass import find_bypass, swept_footprints
        parked = [shapely.box(20., .6, 24., 3.8), shapely.box(45., -3.8, 49., -.6)]
        permitted = shapely.box(-10., -3.4, 100., 3.4)
        route = shapely.box(-10., -1.9, 100., 1.9)
        path = find_bypass(self.planner()._ref, 0., parked, permitted, length=5.2, width=2.3, center_area=route)
        self.assertIsNotNone(path)
        self.assertLess(np.interp(22., path[:, 0], path[:, 1]), -1.)
        self.assertGreater(np.interp(47., path[:, 0], path[:, 1]), 1.)
        swept = swept_footprints(path, length=5.2, width=2.3)
        self.assertTrue(shapely.covers(permitted, swept).all())
        self.assertTrue(shapely.disjoint(shapely.union_all(parked).buffer(.30), swept).all())

    def test_bypass_observations_do_not_guess_a_parked_car_at_first_detection_or_in_a_queue(self):
        from types import SimpleNamespace
        import shapely
        from nuplan_official.static_bypass import observed_boxes
        ref = self.planner()._ref

        def traffic(side, speed, frames, category='VEHICLE'):
            actor = SimpleNamespace(center=StateSE2(22., side, 0.), velocity=StateVector2D(speed, 0.),
                box=SimpleNamespace(geometry=shapely.box(20., side-1., 24., side+1.)),
                track_token='test', tracked_object_type=SimpleNamespace(name=category))
            history = SimpleNamespace(ego_states=[ego(t_us=100_000*tick) for tick in range(frames)],
                observations=[SimpleNamespace(tracked_objects=[actor]) for _ in range(frames)])
            return tuple(map(len, observed_boxes(history, ref, 0., 2.3)))

        self.assertEqual(traffic(2., 0., 5), (1, 0))
        self.assertEqual(traffic(2., 0., 1), (0, 1))
        self.assertEqual(traffic(0., 0., 5), (0, 1))
        self.assertEqual(traffic(2., 2., 5), (0, 1))
        self.assertEqual(traffic(2., 0., 5, 'PEDESTRIAN'), (0, 1))

    def test_bypass_step_rechecks_crossing_actor_and_center_permission(self):
        from types import SimpleNamespace
        import shapely
        from nuplan_official.static_bypass import executable_step
        start, end = ego(v=2.), ego(x=.4, v=2., t_us=200000)
        road = shapely.box(-10., -4., 25., 4.)
        actor = SimpleNamespace(box=SimpleNamespace(geometry=shapely.box(-1., 4., 1., 5.)), velocity=StateVector2D(0., -18.))
        self.assertTrue(executable_step(start, end, road, []))
        self.assertFalse(executable_step(start, end, road, [actor]))
        self.assertFalse(executable_step(start, end, road, [], center_area=shapely.box(-10., -1., .2, 1.)))

    def test_bypass_frame_switch_discards_old_station_state_and_remaps_red_stop(self):
        import shapely
        from nuplan_official.static_bypass import find_bypass, splice_reference, reference_xy
        planner = self.planner(static_bypass=True)
        base = planner._base_ref = planner._ref
        planner._base_stops = {'signal': 95.}
        path = find_bypass(base, 0., [shapely.box(25., -.1, 32., 2.)], shapely.box(-10., -6., 120., 4.), length=5.2, width=2.3)
        detour, end = splice_reference(base, path)
        self.assertGreater(end, 32.)
        planner._prev_plan = ('old',)
        with unittest.mock.patch.object(planner, '_new_planner', side_effect=[object(), object()]):
            planner._set_reference(detour)
            first = planner._planner
            self.assertIsNone(planner._prev_plan)
            np.testing.assert_allclose(reference_xy(detour, [planner._connector_s['signal']]), reference_xy(base, [95.]), atol=.01)
            planner._set_reference(base)
            self.assertEqual(planner._connector_s, {'signal': 95.})
            self.assertIsNot(planner._planner, first)
        for variant in ('hae', 'ssc'):
            self.assertFalse(self.planner(variant)._static_bypass)
            self.assertTrue(pickle.loads(pickle.dumps(self.planner(variant, static_bypass=True)))._static_bypass)
        with self.assertRaises(ValueError):
            self.planner('no_hae', static_bypass=True)

    def test_brake_tag_survives_cache_and_pickle_and_never_weakens_native_command(self):
        from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
        from nuplan_official.brake_intent import AEBReleaseTracker, BrakeIntentTrajectory, command_at, guarded_brake_request
        from nuplan_official.longitudinal_onset import initial_state
        state = initial_state(10., 2.)
        lon = self.planner()._brake(np.array([0., 10., 2.]), np.zeros(3))[0]
        planner = self.planner()
        normal = planner._to_trajectory(state, lon, np.zeros_like(lon))
        brake = pickle.loads(pickle.dumps(planner._to_trajectory(state, lon, np.zeros_like(lon), brake_intent='l4_stop')))
        self.assertIsInstance(brake, BrakeIntentTrajectory)
        self.assertEqual(brake.brake_intent, 'l4_stop')
        sharp = pickle.loads(pickle.dumps(planner._to_trajectory(state, lon, np.zeros_like(lon), brake_intent='aeb_qp')))
        self.assertEqual(sharp.brake_intent, 'aeb_qp')
        tracker = object.__new__(AEBReleaseTracker)
        for callback in (0, 1):
            current, following = [SimulationIteration(TimePoint(100_000 * tick), tick) for tick in (callback, callback + 1)]
            for native, expected in ((2., -.5), (-.2, -.5), (-.5, -.5), (-6., -6.), (-8., -8.)):
                original = command_at(state, native, .31)
                with unittest.mock.patch.object(LQRTracker, 'track_trajectory', return_value=original):
                    result = tracker.track_trajectory(current, following, state, brake)
                    self.assertEqual((result.rear_axle_acceleration_2d.x, result.tire_steering_rate), (expected, .31))
                    self.assertIs(tracker.track_trajectory(current, following, state, normal), original)
        self.assertEqual(guarded_brake_request(1., 0., 0., .1), 0.)
        self.assertEqual(guarded_brake_request(1., .01, 2., .1), 0.)
        self.assertEqual(guarded_brake_request(-.2, .4, .3, .1), -.2)
        self.assertEqual(guarded_brake_request(-.2, 10., -.3, .1), -.2)
        self.assertEqual(guarded_brake_request(.2, 10., -.3, .1), 0.)
        self.assertEqual(guarded_brake_request(-.2, .5, .3, .1), -.5)
        self.assertEqual(guarded_brake_request(-3., .1, -3., .1), -3.)
        self.assertEqual(guarded_brake_request(.3, -.05, 0., .1), .3)
        self.assertEqual(guarded_brake_request(.3, .01, -.5, .1), .3)

    def test_onset_pairs_keep_lag_and_count_peak_before_first_nonpositive_tick(self):
        from nuplan_official.longitudinal_onset import bench_case, coast_request, onset_metrics
        ramp, direct = [bench_case(10., 2., -.5, arm) for arm in ('ramp', 'direct')]
        self.assertAlmostEqual(ramp['demands'][0], 1.5)
        self.assertAlmostEqual(direct['demands'][0], -.5)
        self.assertAlmostEqual(direct['accelerations'][1], 2. + (-.5 - 2.) / 3.)
        self.assertAlmostEqual(direct['metrics']['peak_gain_mps'], .20185185185)
        self.assertEqual(direct['metrics']['nonpositive_s'], .4)
        self.assertLess(direct['metrics']['peak_gain_mps'], ramp['metrics']['peak_gain_mps'])
        self.assertGreater(direct['metrics']['peak_abs_jerk_mps3'], ramp['metrics']['peak_abs_jerk_mps3'])
        self.assertIsNone(onset_metrics([5., 5.1], [1., .5])['nonpositive_s'])
        self.assertAlmostEqual(onset_metrics([5., 5.1, 5., 5.5], [1., .5, -.5, 5.])['peak_gain_mps'], .1)
        self.assertLess(bench_case(0., 0., 3., 'direct', ticks=20)['metrics']['time_to_90pct_target_s'],
                        bench_case(0., 0., 3., 'ramp', ticks=20)['metrics']['time_to_90pct_target_s'])

    def test_slowdown_gate_needs_new_intent_and_preserves_stronger_braking(self):
        from nuplan_official.longitudinal_onset import ARMS, SlowdownGate, coast_request, onset_request
        gate = SlowdownGate()
        self.assertEqual(gate.update(0, 10., 2., 8.), (False, None))
        self.assertEqual(gate.update(200_000, 10., 2., 12.), (False, None))
        self.assertEqual(gate.update(300_000, 10., 2., None), (False, None))
        self.assertEqual(gate.update(400_000, 10., 2., 9.5), (True, 0.))
        self.assertAlmostEqual(gate.update(500_000, 10., .3, None)[1], .1)
        self.assertEqual(gate.update(600_000, 10., .3, 10.), (False, None))
        self.assertEqual(gate.update(800_000, 10., .5, 9.), (False, None))
        for policy in ARMS:
            self.assertEqual(onset_request(policy, -6., 10., 0.), -6.)
            self.assertEqual(onset_request(policy, 1., 10., None), 1.)
        self.assertAlmostEqual(onset_request('lift', 1., 10., 0.), coast_request(10.))
        self.assertEqual(onset_request('step05', 1., 10., 0.), -.5)

    def test_corner_reset_is_opt_in_fresh_and_consumed_once(self):
        from nuplan_official.corner_reset_planner import CornerResetPlanner
        measured_lon, measured_lat = np.array([3., 9., -.5]), np.array([.1, .2, 0.])
        stitched_lon, stitched_lat = np.array([3., 9.2, 1.]), np.array([.1, -.1, .3])
        for mode, delay, eligible, reset in [('warn', 100_000, True, False), ('reset', 100_000, True, True),
                                              ('reset', 250_000, False, False), ('reset', 0, False, False)]:
            with self.subTest(mode=mode, delay=delay):
                planner = CornerResetPlanner(mode, None, None)
                planner._t0_us = 1_000_000
                planner._last_warning_us = 2_000_000 - delay
                planner.stats = {'corner_trial': {'decisions': []}}
                with unittest.mock.patch.object(wrapper.HAENuPlanPlanner, '_stitch', return_value=(stitched_lon, stitched_lat, True)):
                    lon, lat, used = planner._stitch(1., measured_lon, measured_lat)
                    self.assertIs(lon, measured_lon if reset else stitched_lon)
                    self.assertIs(lat, measured_lat if reset else stitched_lat)
                    self.assertEqual(used, not reset)
                    self.assertTrue(planner._stitch(1.2, measured_lon, measured_lat)[2])
                decision, = planner.stats['corner_trial']['decisions']
                self.assertEqual((decision['eligible'], decision['reset'], decision['age_us']), (eligible, reset, delay))
                self.assertEqual(decision['different_derivatives'], eligible)

    def test_corner_trial_rejects_offsetting_new_failures_and_unexposed_differences(self):
        from nuplan_official.corner_reset_trial import comparison
        import pandas as pd
        index = ['one', 'two', 'three', 'four']
        control = pd.DataFrame(dict(road=[0., 0., 1., 1.], fault=0., fault_events=0, cls=.8, ttc=.9, comfort=.7,
                                    progress=.9, log=index, eligible=1, first_eligible=100_000, warning_calls=1,
                                    applied=0, changed=0, fallback_calls=0), index=index)
        active = control.assign(road=[1., 1., 0., 1.], applied=1, changed=1)
        row = comparison(control, active)
        self.assertEqual((row['avoided_road'], row['new_road']), (['one', 'two'], ['three']))
        self.assertFalse(row['eligible'])
        active.loc['three', 'road'] = 1.
        self.assertTrue(comparison(control, active)['eligible'])
        active.loc['one', 'changed'] = 0
        active.loc['two', 'first_eligible'] += 100_000
        row = comparison(control, active)
        self.assertEqual(row['unattributed_safety_changes'], ['one', 'two'])
        self.assertFalse(row['eligible'])

    def test_corner_detector_survives_worker_transfer_without_solver_or_pending_warning(self):
        from nuplan_official.corner_reset_planner import CornerResetPlanner
        from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
        planner = CornerResetPlanner('warn', 'test-tracker', KinematicBicycleModel(get_pacifica_parameters()))
        planner._tiles, planner._last_warning_us = lambda: None, 123
        restored = pickle.loads(pickle.dumps(planner))
        self.assertEqual((restored._corner_mode, restored._forecast_tracker), ('warn', 'test-tracker'))
        self.assertIsInstance(restored._forecast_model, KinematicBicycleModel)
        self.assertFalse(hasattr(restored, '_tiles') or hasattr(restored, '_last_warning_us'))

    def test_departure_audit_uses_preceding_controller_plan_at_actual_time(self):
        from types import SimpleNamespace
        from nuplan_official.road_departure_audit import prior_plan
        first = unittest.mock.Mock(start_time=TimePoint(0), end_time=TimePoint(1_000_000))
        next_plan = unittest.mock.Mock(start_time=TimePoint(200_000), end_time=TimePoint(1_200_000))
        rows = [SimpleNamespace(ego_state=ego(t_us=stamp), trajectory=plan) for stamp, plan in
                ((0, first), (100_010, first), (200_000, next_plan), (299_990, next_plan))]
        self.assertIsNone(prior_plan(rows, 0))
        index, issued, _ = prior_plan(rows, 2)
        self.assertEqual(index, 1)
        self.assertIs(issued, first)
        first.get_state_at_time.assert_called_once_with(rows[2].ego_state.time_point)
        next_plan.get_state_at_time.assert_not_called()
        self.assertIs(prior_plan(rows, 3)[1], next_plan)
        self.assertIs(prior_plan(rows, 3, min_lead_us=200_000)[1], first)

    def test_shadow_forecast_uses_only_measured_state_and_current_command(self):
        from types import SimpleNamespace
        from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
        from nuplan_official.front_corner_warning import forecasts_at_callback
        vehicle = get_pacifica_parameters()
        model = KinematicBicycleModel(vehicle)
        plan = unittest.mock.Mock(start_time=TimePoint(0), end_time=TimePoint(8_000_000))
        for steer in (0., .15):
            measured = EgoState.build_from_rear_axle(rear_axle_pose=StateSE2(3., -2., 0.),
                rear_axle_velocity_2d=StateVector2D(9., 0.), rear_axle_acceleration_2d=StateVector2D(2., 0.),
                tire_steering_angle=steer, time_point=TimePoint(100_013), vehicle_parameters=vehicle)
            plan.reset_mock()
            result = forecasts_at_callback(SimpleNamespace(ego_state=measured, trajectory=plan), model)
            for horizon in (100_000, 200_000):
                state = result[horizon]['measured']
                self.assertEqual(state.time_us, 100_013 + horizon)
                self.assertAlmostEqual(state.dynamic_car_state.rear_axle_velocity_2d.x, 9.)
                self.assertAlmostEqual(state.rear_axle.heading, horizon * 1e-6 * 9. * np.tan(steer) / vehicle.wheel_base)
            self.assertAlmostEqual(result[100_000]['measured'].rear_axle.x, 3.9)
            self.assertEqual([call.args[0].time_us for call in plan.get_state_at_time.call_args_list], [200_013, 300_013])

    def test_actuator_forecast_keeps_current_plan_and_applies_both_lags(self):
        from types import SimpleNamespace
        from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
        from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
        from nuplan_official.front_corner_warning import forecasts_at_callback
        measured = ego(v=9., t_us=100_013)
        model = KinematicBicycleModel(get_pacifica_parameters(), accel_time_constant=.2, steering_angle_time_constant=.05)
        command = DynamicCarState.build_from_rear_axle(measured.car_footprint.rear_axle_to_center_dist,
            measured.dynamic_car_state.rear_axle_velocity_2d, StateVector2D(-3., 0.), tire_steering_rate=.4)
        tracker = unittest.mock.Mock()
        tracker.track_trajectory.return_value = command
        plan = unittest.mock.Mock(start_time=TimePoint(0), end_time=TimePoint(8_000_000))
        sample = SimpleNamespace(ego_state=measured, trajectory=plan, iteration=SimpleNamespace(index=7))
        predicted = forecasts_at_callback(sample, model, tracker=tracker)
        calls = tracker.track_trajectory.call_args_list
        self.assertEqual(list(predicted), [300_000, 400_000, 500_000])
        self.assertEqual(len(calls), 5)
        self.assertIs(calls[0].args[2], measured)
        self.assertTrue(all(call.args[3] is plan for call in calls))
        self.assertEqual([(call.args[0].index, call.args[1].time_point.time_us) for call in calls],
                         [(7 + step, 200_013 + step * 100_000) for step in range(5)])
        after_tick = calls[1].args[2]
        self.assertAlmostEqual(after_tick.dynamic_car_state.rear_axle_acceleration_2d.x, -1.)
        self.assertAlmostEqual(after_tick.tire_steering_angle, .04 * .1 / .15)
        self.assertLess(predicted[500_000]['actuator'].dynamic_car_state.rear_axle_velocity_2d.x, 9.)
        self.assertGreater(predicted[500_000]['actuator'].rear_axle.heading, 0.)
        self.assertEqual(predicted[500_000]['measured'].tire_steering_angle, 0.)

    def test_long_shadow_counts_real_lead_and_unique_scenarios(self):
        from nuplan_official.front_corner_warning import ACTUATOR_METHODS, LONG_HORIZONS_US, score_horizon, aggregate
        stamps = np.arange(9) * 100_000
        stamps[2], stamps[4] = 199_995, 400_020
        fresh = np.arange(9) % 2 == 0
        cases = []
        for passed in (False, True):
            case = dict(log=str(passed), compliant=passed, frames=9, group='compliant' if passed else 'hae_only',
                        offending=[] if passed else ['FR'], observed_geometric_breach_frames=0,
                        controller_replay_max_error={'position_m': 0.}, horizons={})
            inside = np.ones(9, dtype=bool) if passed else np.arange(9) < 4
            for horizon in LONG_HORIZONS_US:
                masks = {(method, horizon): np.zeros(9, dtype=np.uint8) for method in ACTUATOR_METHODS}
                origin = 0 if passed else 7 - horizon // 100_000
                masks['actuator', horizon][origin] = 2
                masks['measured', horizon][origin] = 1
                case['horizons'][str(horizon // 1000)] = score_horizon(stamps, inside, masks, horizon,
                                                    None if passed else 7, 0 if passed else 2, fresh, ACTUATOR_METHODS)
            cases.append(case)
        report = aggregate(cases, actuator=True)
        self.assertEqual(report['horizons']['300']['actuator']['hits_before_any_exit'], 0)
        self.assertEqual(report['horizons']['400']['actuator']['hits_two_ticks_early'], 0)
        combined = report['across_horizons']['actuator']
        self.assertEqual((combined['hits'], combined['before_first_exit'], combined['two_ticks_early'],
                          combined['two_ticks_early_on_replan'], combined['false_alert_scenarios']), (1, 1, 1, 1, 1))
        self.assertAlmostEqual(combined['earliest_positive_raw_lead_ms']['median'], 200.025)
        self.assertEqual(report['across_horizons']['measured']['hits'], 0)

    def test_shadow_hit_requires_correct_corner_and_aligned_preceding_callback(self):
        from nuplan_official.front_corner_warning import score_horizon
        stamps = np.array([0, 100_000, 198_000, 330_000, 430_100])
        inside = np.array([True, False, False, False, False])
        fresh = np.array([True, False, True, False, True])
        masks = {('measured', 100_000): np.array([0, 1, 2, 2, 0]),
                 ('plan', 100_000): np.array([0, 2, 0, 0, 0])}
        result = score_horizon(stamps, inside, masks, 100_000, 2, 2, fresh)
        self.assertEqual((result['valid_callbacks'], result['misaligned'], result['event_source']), (3, 1, 1))
        self.assertFalse(result['measured']['hit'])
        self.assertTrue(result['plan']['hit'])
        self.assertFalse(result['before_first_raw_exit'])
        self.assertEqual(result['measured']['alert_frames'], 2)
        for event in (0, 3):
            missing = score_horizon(stamps, inside, masks, 100_000, event, 2, fresh)
            self.assertIsNone(missing['event_source'])
            self.assertIsNone(missing['measured']['hit'])

    def test_shadow_front_bitmask_includes_threshold_but_not_raw_boundary(self):
        from shapely.geometry import box
        from nuplan_official.front_corner_warning import MapTiles
        tiles = MapTiles(None)
        coordinates = np.array([[[1., 0.], [1.5, 0.]], [[-1.6, 0.], [1.49, 0.]]])
        with unittest.mock.patch.object(tiles, 'tile', return_value=((-5., -5., 5., 5.), box(-1., -1., 1., 1.))):
            np.testing.assert_array_equal(tiles.masks((0, 0), coordinates, .5), [2, 1])
            with self.assertRaisesRegex(ValueError, 'map crop'):
                tiles.masks((0, 0), coordinates + 5., .5)

    def test_departure_audit_signed_margin_and_geometric_split(self):
        from shapely.geometry import box
        from nuplan_official.road_departure_audit import RoadSurface, footprint_class, margin_split
        surface = RoadSurface.__new__(RoadSurface)
        surface.window = box(-50., -50., 50., 50.)
        surface.surface = box(-20., -12., 0., 2.).union(box(0., -12., 20., 2.))
        surface.boundary = surface.surface.boundary
        plan = ego()
        nominal = surface.clearances(plan)['FL']
        self.assertGreater(nominal, 0.)
        for actual, expected_zero in ((ego(y=2.3), 'heading_loss_m'), (ego(heading=.4), 'center_loss_m')):
            tracked = surface.clearances(actual)['FL']
            self.assertLess(tracked, 0.)
            parts = margin_split(surface, actual, plan, 'FL', tracked, nominal)
            self.assertAlmostEqual(parts[expected_zero], 0.)
            self.assertAlmostEqual(parts['center_loss_m'] + parts['heading_loss_m'], nominal - tracked)
        self.assertEqual(footprint_class(dict(outside=['FR'], over_tolerance=[])), 'plan_outside_within_tolerance')

    def test_worker_rejects_conflicting_settings(self):
        with unittest.mock.patch.object(wrapper, '_PROCESS_SETTINGS', None), unittest.mock.patch.object(nr, '_init') as init:
            wrapper._init_project(.5, 20.)
            wrapper._init_project(.5, 20.)
            with self.assertRaisesRegex(ValueError, 'separate process'):
                wrapper._init_project(1., 240.)
            self.assertEqual(init.call_count, 1)

    def test_matrix_requires_matched_ids_and_preserves_ablations(self):
        from nuplan_official import summarize
        archive = json.loads(Path(summarize.REFERENCE).read_text())
        cohort = set(archive['runs']['hae_planner/nr']['scenario_scores'])
        summarize.validate_runs(archive['runs'], cohort)
        with TemporaryDirectory() as directory:
            destination = Path(directory) / 'sentinel.json'
            destination.write_text(json.dumps(archive))
            original = destination.read_bytes()
            with unittest.mock.patch.object(summarize, 'EXP', directory), self.assertRaisesRegex(ValueError, 'Missing'):
                summarize.main(['--out', str(destination)])
            default = {key: row for key, row in archive['runs'].items() if '_c2.' not in key}
            with self.assertRaisesRegex(ValueError, 'remove archived runs'):
                summarize.write_report(destination, {'runs': default})
            self.assertEqual(destination.read_bytes(), original)
            scores = default['hae_planner/nr']['scenario_scores']
            scores['substituted'] = scores.pop(next(iter(cohort)))
            with self.assertRaisesRegex(ValueError, 'cohort'):
                summarize.validate_runs(default, cohort)
            with self.assertRaisesRegex(ValueError, 'different scenario IDs'):
                summarize.paired(default)

    def test_matrix_rejects_incomplete_newest_and_failed_runner(self):
        from nuplan_official import summarize
        import pandas as pd
        with TemporaryDirectory() as directory, unittest.mock.patch.object(summarize, 'EXP', directory):
            run = Path(directory) / 'off_demo_nr' / 'challenge' / '001'
            (run / 'aggregator_metric').mkdir(parents=True)
            metrics = {name: 1. for name in summarize.METRICS}
            data = pd.DataFrame([dict(scenario='token', log_name='log', score=1., **metrics),
                                 dict(scenario='final_score', log_name=None, score=1., num_scenarios=1)])
            data.to_parquet(run / 'aggregator_metric' / 'scores.parquet')
            runner = pd.DataFrame([dict(scenario_name='token', succeeded=False)])
            runner.to_parquet(run / 'runner_report.parquet')
            with self.assertRaisesRegex(ValueError, 'failed'):
                summarize.load('off_demo_nr')
            runner.assign(succeeded=True).to_parquet(run / 'runner_report.parquet')
            self.assertEqual(len(summarize.load('off_demo_nr')[0]), 2)
            run.with_name('002').mkdir()
            with self.assertRaisesRegex(ValueError, 'incomplete latest'):
                summarize.load('off_demo_nr')

    def test_callback_includes_frame_and_plan_and_separates_cache(self):
        planner = self.planner()
        planner._iteration, planner._last_traj = 0, None
        planner.stats = dict(callback_replan_ms=[], callback_cached_ms=[])
        current = unittest.mock.Mock()
        current.history.current_state = (ego(), None)
        clock = [0.]
        def elapsed(seconds):
            clock[0] += seconds
        with unittest.mock.patch.object(wrapper.time, 'perf_counter', side_effect=lambda: clock[0]), \
                unittest.mock.patch.object(planner, '_route_roadblock_correction', side_effect=lambda *_: elapsed(.01)), \
                unittest.mock.patch.object(planner, '_build_frame', side_effect=lambda *_: elapsed(.02)), \
                unittest.mock.patch.object(planner, '_plan', side_effect=lambda *_: (elapsed(.03), object())[1]):
            first = planner.compute_planner_trajectory(current)
            self.assertIs(planner.compute_planner_trajectory(current), first)
        np.testing.assert_allclose(planner.stats['callback_replan_ms'], [60.])
        self.assertEqual(planner.stats['callback_cached_ms'], [0.])

    def test_comfort_limits_reach_the_qp_only_for_planners_that_take_them(self):
        base = wrapper._planner_class("hae")
        tight = wrapper._planner_class("hae", {"a_max": 2.2, "j_max": 4.0})
        self.assertIs(base, wrapper._planner_class("hae", {}))
        self.assertEqual(tight.COMFORT_LIMITS, {"a_max": 2.2, "j_max": 4.0})
        self.assertTrue(issubclass(tight, base))
        # the limits reach the nominal QP only; L2 / L3 keep the default authority
        p = tight(TripleIntegrator(N=40, dt=0.2))
        self.assertEqual((p.qp_comfort.a_max, p.qp_comfort.j_max), (2.2, 4.0))
        self.assertEqual((p.qp.a_max, p.qp.j_max), (base(TripleIntegrator(N=40, dt=0.2)).qp.a_max, 5.0))
        seen = []
        orig = base._solve_candidates
        with unittest.mock.patch.object(base, "_solve_candidates",
                                        lambda self, *a, **k: seen.append(self.qp) or orig(self, *a, **k)):
            p._solve_candidates(type("S", (), {"obstacles": [], "allow_lane_change": False})(), np.array([0., 10., 0.]),
                                0., np.array([0., 10., 0., 0., 0., 0.]), 10.)
        self.assertIs(seen[0], p.qp_comfort)
        self.assertIsNot(p.qp, p.qp_comfort)              # restored after the nominal solve
        self.assertEqual(self.planner("no_hae", comfort_a_max=2.0)._qp_limits, {"a_max": 2.0})
        self.assertEqual(self.planner("hae")._qp_limits, {})
        for variant in ("async_hae", "ssc"):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, comfort_a_max=2.2)

    def test_positive_reference_ramp_only_shapes_nominal_speed_cost(self):
        model = TripleIntegrator(N=40, dt=wrapper.DT_PLAN)
        limits = self.planner('hae', comfort_ref_rise=1.5, comfort_a_max=2.4)._qp_limits
        planner = wrapper._planner_class('hae', limits)(model)
        entry = np.array([0., 4., 0., 0., 0., 0.])
        bounds = np.full(model.N, 200.)
        ramp = np.minimum(8., 4. + 1.5 * model.dt * np.arange(1, model.N + 1))
        nominal = planner.qp_comfort
        for requested, expected in ((8., ramp), (8., ramp), (2., np.full(model.N, 2.))):
            states, status, _ = nominal.solve(entry, -bounds, bounds, 0., requested)
            self.assertIsNotNone(states, status)
            np.testing.assert_allclose(nominal.q[nominal.iq_v] / (-2. * nominal.w_v), expected)
        self.assertEqual((nominal.a_max, nominal.j_max), (2.4, 5.))
        full = planner.qp
        full.solve(entry, -bounds, bounds, 0., 8.)
        np.testing.assert_allclose(full.q[full.iq_v] / (-2. * full.w_v), 8.)
        self.assertEqual((full.a_max, full.j_max), (3., 5.))

    def test_comfort_trial_selects_on_development_and_flags_new_collisions(self):
        import pandas as pd
        from nuplan_official import positive_comfort as trial
        cases = {str(token): {'log': str(token), 'split': 'dev' if token < 2 else 'holdout'} for token in range(4)}
        control = pd.DataFrame({metric: [.5] * 4 for metric in trial.COLUMNS}, index=list(cases))
        control['log'], control['fault'] = list(cases), [0., 0., 0., 1.]
        runs = {(arm, mode): control.copy() for arm in trial.ARMS for mode in trial.MODES}
        for mode in trial.MODES:
            runs['accel_only', mode][['comfort', 'cls']] += .05
            runs['accel_only', mode].loc[['2', '3'], 'fault'] = [1., 0.]
            runs['both', mode].loc[['2', '3'], ['comfort', 'cls']] += .3
        result = trial.report(dict(scenarios=cases, modes=list(trial.MODES), source_sha256='test', pilot=False), runs)
        self.assertEqual(result['selected_on_development'], 'accel_only')
        self.assertFalse(result['passes_holdout'])
        self.assertEqual(result['holdout']['accel_only']['nr']['new_faults'], ['2'])
        self.assertEqual(result['holdout']['accel_only']['nr']['delta']['fault'], 0.)
        self.assertEqual([trial.ARMS[arm]['comfort_a_max'] for arm in trial.ARMS], [3., 2.4, 3., 2.4])

    def test_pickle_drops_solver_state_and_keeps_the_settings(self):
        p = self.planner("hae", comfort_a_max=2.2)
        p._planner = lambda: None          # a lambda cannot be pickled: it must be dropped
        p._map_api = object()
        p.stats = dict(cycles=3, latency_ms=[1.0], levels=[0])
        restored = pickle.loads(pickle.dumps(p))
        self.assertFalse(hasattr(restored, "_planner"))
        self.assertEqual((restored._variant, restored._qp_limits), ("hae", {"a_max": 2.2}))
        self.assertEqual(restored.stats["cycles"], 3)

    def test_standstill_and_hold_plans(self):
        p = self.planner()
        lon, lat = p._standstill(np.array([5., 0.3, 0.1]), np.array([0.2, 0.1, 0.]))
        self.assertTrue(np.all(lon == [5., 0., 0.]) and np.all(lat == [0.2, 0., 0.]))
        lon, lat = p._hold(np.array([5., 10., 1.]), np.array([0.2, 0.3, 0.1]))
        self.assertEqual((lon.shape, lat.shape), ((40, 3), (40, 3)))
        self.assertAlmostEqual(lon[-1, 0], 5. + 10. * 8.0)
        self.assertTrue(np.all(lon[:, 1] == 10.) and np.all(lat[:, 1:] == 0.) and np.all(lat[:, 0] == 0.2))

    def test_brake_fallback_stops_without_reversing(self):
        lon, lat = self.planner()._brake(np.array([5., 10., 1.]), np.array([0.3, 0.2, 0.1]))
        self.assertEqual((lon.shape, lat.shape), ((40, 3), (40, 3)))
        self.assertTrue(np.all(np.diff(lon[:, 0]) >= -1e-12) and lon[-1, 1] == 0.0)
        self.assertAlmostEqual(lon[-1, 0], 5. + 10. ** 2 / (2 * wrapper.FALLBACK_DECEL))
        self.assertTrue(np.all(lat[:, 0] == 0.3) and np.all(lat[:, 1:] == 0.))

    def test_stitching_keeps_plan_derivatives_only_within_the_tolerances(self):
        p = self.planner()
        k = np.arange(1, 41) * wrapper.DT_PLAN
        lon = np.column_stack((10. * k, np.full(40, 10.), np.full(40, 0.5)))
        lat = np.zeros((40, 3))
        p._prev_plan = (0.0, lon, lat)
        measured = np.array([2.2, 9.7, 0.0]), np.array([0.1, 0.0, 0.0])
        got_lon, got_lat, stitched = p._stitch(0.2, *measured)
        self.assertTrue(stitched)
        self.assertEqual((got_lon[0], got_lon[1], got_lon[2]), (2.2, 10., 0.5))   # measured station, planned rest
        off = np.array([2.2 + 2.0, 9.7, 0.0]), measured[1]
        got_lon, _, stitched = p._stitch(0.2, *off)
        self.assertFalse(stitched)
        self.assertEqual(got_lon[0], 4.2)

    def test_trajectory_starts_at_ego_and_follows_the_plan_on_the_grid(self):
        p = self.planner()
        e = ego(x=2., y=0., v=10., t_us=1_000_000)
        k = np.arange(1, 41) * wrapper.DT_PLAN
        lon = np.column_stack((2. + 10. * k, np.full(40, 10.), np.zeros(40)))
        lat = np.column_stack((np.full(40, 0.4), np.zeros(40), np.zeros(40)))
        states = p._to_trajectory(e, lon, lat).get_sampled_trajectory()
        self.assertEqual(len(states), 41)
        self.assertEqual([s.time_point.time_us for s in states[:3]], [1_000_000, 1_200_000, 1_400_000])
        self.assertAlmostEqual(states[0].center.x, 2.0)
        self.assertAlmostEqual(states[10].center.x, 2. + 10. * 2.0, places=3)
        self.assertAlmostEqual(states[10].center.y, 0.4, places=3)

    def test_mirrored_frame_puts_the_planner_offset_on_the_other_side(self):
        e = ego(t_us=0)
        lon = np.column_stack((10. * np.arange(1, 41) * wrapper.DT_PLAN, np.full(40, 10.), np.zeros(40)))
        lat = np.column_stack((np.full(40, 1.0), np.zeros(40), np.zeros(40)))
        y_end = {}
        for sgn in (1.0, -1.0):
            p = self.planner()
            p._sgn = sgn
            y_end[sgn] = p._to_trajectory(e, lon, lat).get_sampled_trajectory()[-1].center.y
        self.assertAlmostEqual(y_end[1.0], 1.0, places=3)
        self.assertAlmostEqual(y_end[-1.0], -1.0, places=3)


if __name__ == "__main__":
    unittest.main()
