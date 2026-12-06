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
    def test_variant_identities_agree_across_replay_hydra_and_saved_runners(self):
        import yaml
        from async_coupled_planner import CoupledAsyncHAE
        from coupled_planner import CoupledSingleStage, CoupledSingleStageHAE
        from planner_variants import PlannerVariant
        from ssc_planner import SSCPlanner
        config = Path(wrapper.__file__).parent / 'config/simulation/planner'
        expected = [('hae', 'HAE-Sync', CoupledSingleStageHAE), ('async_hae', 'HAE-Async', CoupledAsyncHAE),
                    ('no_hae', 'No HAE', CoupledSingleStage), ('ssc', 'SSC', SSCPlanner)]
        self.assertEqual({variant.value for variant in PlannerVariant}, {key for key, _, _ in expected})
        self.assertEqual(wrapper.HAENuPlanPlanner().name(), 'HAENuPlanPlanner[hae]')
        replay = nr.make_planners([key for key, _, _ in expected])
        for key, label, implementation in expected:
            with self.subTest(key=key):
                variant = PlannerVariant(key)
                settings = yaml.safe_load((config / (key + '_planner.yaml')).read_text())[key + '_planner']
                self.assertEqual(settings['variant'], key)
                self.assertEqual(variant.label, label)
                self.assertIs(replay[key], implementation)
                self.assertIs(wrapper._planner_class(key), implementation)
                self.assertIs(wrapper._planner_class(variant), implementation)
                restored = pickle.loads(pickle.dumps(wrapper.HAENuPlanPlanner(variant)))
                self.assertEqual(restored.name(), f'HAENuPlanPlanner[{key}]')
                self.assertIs(type(restored._variant), str)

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

    def test_bypass_dwell_makes_a_long_stopped_centered_vehicle_a_blocker_unless_traffic_flows_ahead(self):
        from types import SimpleNamespace
        import shapely
        from nuplan_official.static_bypass import observed_boxes, update_stationary
        ref = self.planner()._ref

        def actor(token, x, speed, side=0.):
            return SimpleNamespace(center=StateSE2(x, side, 0.), velocity=StateVector2D(speed, 0.),
                box=SimpleNamespace(geometry=shapely.box(x-2., side-1., x+2., side+1.)),
                track_token=token, tracked_object_type=SimpleNamespace(name='VEHICLE'))

        def blockers(objects, seconds, dwell=3.):
            table = {}
            frames = [SimpleNamespace(tracked_objects=objects)]
            history = SimpleNamespace(ego_states=[ego(t_us=100_000*tick) for tick in range(3)], observations=frames * 3)
            for tick in range(int(seconds * 10) + 1):
                update_stationary(table, frames[0], 100_000 * tick)
            history.ego_states[-1] = ego(t_us=int(seconds * 1e6))
            return len(observed_boxes(history, ref, 0., 2.3, dwell=dwell, stationary=table)[0])

        stopped = actor('stopped', 22., 0.)
        self.assertEqual(blockers([stopped], 4.), 1)
        self.assertEqual(blockers([stopped], 2.), 0)
        self.assertEqual(blockers([stopped, actor('moving', 40., 5.)], 4.), 0)
        self.assertEqual(blockers([actor('stopped', 22., 0.)], 4., dwell=None), 0)

    def test_bypass_dwell_passes_a_blockage_but_not_a_queue(self):
        from types import SimpleNamespace
        import shapely
        from nuplan_official.static_bypass import observed_boxes, update_stationary
        ref = self.planner()._ref

        def car(token, x, speed=0.):
            return SimpleNamespace(center=StateSE2(x, 0., 0.), velocity=StateVector2D(speed, 0.),
                box=SimpleNamespace(geometry=shapely.box(x-2.4, -1., x+2.4, 1.)),
                track_token=token, tracked_object_type=SimpleNamespace(name='VEHICLE'))

        def blockers(objects, junctions=()):
            table = {}
            frames = [SimpleNamespace(tracked_objects=objects)]
            for tick in range(51):                      # 5 s stationary
                update_stationary(table, frames[0], 100_000 * tick)
            history = SimpleNamespace(ego_states=[ego(t_us=4_800_000 + 100_000 * k) for k in range(3)], observations=frames * 3)
            return len(observed_boxes(history, ref, 0., 2.3, dwell=3., stationary=table, junctions=junctions)[0])

        queue = [car('a', 12.), car('b', 19.), car('c', 26.)]
        self.assertEqual(blockers([car('a', 20.)]), 1)                        # a broken-down car in mid-block
        self.assertEqual(blockers([car('a', 20.), car('b', 26.)]), 2)         # an accident site: two cars
        self.assertEqual(blockers(queue), 0)                                  # three stopped cars: a queue
        self.assertEqual(blockers(queue + [car('d', 40., 3.)]), 0)            # its front 14 m behind a moving car
        self.assertEqual(blockers([car('a', 20.)], junctions=[30.]), 0)       # waiting 10 m before an intersection entry
        self.assertEqual(blockers([car('a', 20.)], junctions=[60.]), 1)       # the entry is far away
        side = SimpleNamespace(**{**vars(car('n', 26., 5.)), 'center': StateSE2(26., 3.5, 0.)})
        self.assertEqual(blockers([car('a', 20.), side]), 1)                  # moving traffic in the next lane does not count

    def test_route_end_stop_is_a_stop_line_at_the_end_of_the_route_only_when_enabled(self):
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant="hae", route_end_stop=1)
        off, on = wrapper.HAENuPlanPlanner(variant="hae"), wrapper.HAENuPlanPlanner(variant="hae", route_end_stop=True)
        for planner in (off, on):
            planner._route_end_s = 100.
        self.assertEqual(off._end_stops(50.), [])
        stop, = on._end_stops(50.)
        self.assertLess(stop.s, 100. + nr.lon_margin())               # the front bumper stops at the end of the lanes
        self.assertEqual(on._end_stops(99.), [])                       # the front bumper is already at the end
        on._route_end_s = None
        self.assertEqual(on._end_stops(50.), [])
        import pickle
        self.assertTrue(pickle.loads(pickle.dumps(wrapper.HAENuPlanPlanner(variant="hae", route_end_stop=True)))._route_end_stop)

    def test_cpp_backend_is_only_for_hae_async(self):
        for variant in ("hae", "no_hae", "ssc"):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, cpp=True)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant="async_hae", cpp=1)
        self.assertTrue(wrapper.HAENuPlanPlanner(variant="async_hae", cpp=True)._cpp)

    def test_cpp_backend_matches_python_with_the_tuned_inputs(self):
        import os
        import sys
        build = os.path.join(os.path.dirname(__file__), "latency", "cpp", "build")
        sys.path.insert(0, build)
        try:
            import hae_cpp  # noqa: F401
        except ImportError:
            self.skipTest("hae_cpp is not built (sim/latency/cpp)")
        finally:
            sys.path.remove(build)
        import scenarios
        from nuplan_official.cpp_backend import CppAsyncComfort
        from nuplan_official.hae_nuplan_planner import _planner_class
        from scenarios import Scenario
        limits = dict(a_max=2.2, j_max=3.8, a_min=-3.8, w_j=0.6)
        model = TripleIntegrator(N=40, dt=wrapper.DT_PLAN)
        offsets = np.linspace(0., .4, 40)

        def scene(v0):
            scn = Scenario("t", 0., v0, [nr.Predicted(30., 0., 0., 0., 0., 4.8, 0.)], allow_lane_change=False,
                           desired_speed=13.4)
            scn.target_offsets = lambda X0_lon, m: offsets
            scn.accel_cap = lambda X0_lon, m: 1.0 if X0_lon[1] < 5. else None
            return scn

        old = scenarios.EGO_EXTRA
        scenarios.EGO_EXTRA = 0.2
        try:
            for lon0, lat0 in (([0., 6., 0.], [0., 0., 0.]), ([0.02, 0., -0.0038], [-0.0166, 0.0011, 0.0072]),
                               ([0., 2., 0.3], [0.1, 0., 0.])):
                py = _planner_class("async_hae", limits)(model)
                cpp = CppAsyncComfort(model, limits)
                plon, plat, pinfo = py.plan(scene(lon0[1]), np.array(lon0), np.array(lat0), 0.)
                clon, clat, cinfo = cpp.plan(scene(lon0[1]), np.array(lon0), np.array(lat0), 0.)
                self.assertEqual(pinfo["status"], cinfo["status"])
                self.assertEqual(pinfo["escape_level"], cinfo["escape_level"])
                np.testing.assert_allclose(np.asarray(clon), np.asarray(plon), atol=1e-8, rtol=0)
                np.testing.assert_allclose(np.asarray(clat), np.asarray(plat), atol=1e-8, rtol=0)
            wrong = scene(6.)
            wrong.target_offsets = lambda X0_lon, m: offsets[:-1]
            with self.assertRaises(ValueError):          # the C++ loop rejects offsets that are not one per step
                CppAsyncComfort(model, limits).plan(wrong, np.array([0., 6., 0.]), np.zeros(3), 0.)
            scenarios.EGO_EXTRA = -0.1
            with self.assertRaises(ValueError):
                CppAsyncComfort(model, limits).plan(scene(6.), np.array([0., 6., 0.]), np.zeros(3), 0.)
        finally:
            scenarios.EGO_EXTRA = old

    def test_bypass_options_need_the_bypass_and_survive_pickling(self):
        import pickle
        for bad in ({'bypass_dwell': 3.}, {'bypass_oncoming': True}, {'static_bypass': True, 'bypass_dwell': 0.},
                    {'static_bypass': True, 'bypass_dwell': float('nan')}, {'static_bypass': True, 'bypass_oncoming': 1}, {'bypass_standstill': True}):
            with self.assertRaises(ValueError):
                self.planner(**bad)
        planner = pickle.loads(pickle.dumps(self.planner(static_bypass=True, bypass_dwell=3., bypass_oncoming=True, bypass_standstill=True)))
        self.assertEqual((planner._bypass_dwell, planner._bypass_oncoming, planner._bypass_standstill), (3., True, True))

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

    def test_footprint_trial_checks_rear_corners_and_refuses_unknown_map(self):
        from shapely.geometry import box
        from nuplan_official.front_corner_warning import MapTiles
        tiles = MapTiles(None)
        coordinates = np.array([[[1., 1.5], [1., -1.6], [-1., 2.3], [-1., -2.]]])
        with unittest.mock.patch.object(tiles, 'tile', return_value=((-10., -10., 10., 10.), box(-3., -2., 3., 2.))):
            np.testing.assert_allclose(tiles.footprint_margins((0, 0), coordinates), [[.5, .4, -.3, 0.]], atol=1e-12)
            np.testing.assert_array_equal(tiles.masks((0, 0), coordinates[:, :2], .30), [0])
            with self.assertRaises(ValueError):
                tiles.footprint_margins((0, 0), coordinates + 20.)
            with self.assertRaises(ValueError):
                tiles.footprint_margins((0, 0), coordinates[:, :2])

    def test_footprint_trial_preserves_progress_checks_traffic_and_rolls_back_on_error(self):
        from types import SimpleNamespace
        from nuplan_official import footprint_trial_planner as trial_module
        from nuplan_official.footprint_trial_planner import FootprintTrialPlanner
        state = ego()
        current = SimpleNamespace(history=SimpleNamespace(current_state=(state, SimpleNamespace(tracked_objects=[]))))
        forecast = {'plan': state, 'actuator': state}
        def result(margin, progress):
            return margin, progress, (forecast, forecast), (0, 0)
        for mode, broken in [('shadow', False), ('select', False), ('select', True)]:
            with self.subTest(mode=mode, broken=broken):
                planner = FootprintTrialPlanner(mode, None, None)
                planner._tiles = unittest.mock.Mock()
                planner._tiles.tile.return_value = (None, None)
                planner._planner = SimpleNamespace(l1_active=False)
                counters = dict(checked=0, warnings=0, adopted=0, errors=0, decisions=[])
                planner.stats = {'footprint_trial': counters}
                lon, lat = object(), object()
                alternatives = [(.7, 0., object(), object()), (.85, .45, object(), object()), (.85, -.45, object(), object())]
                info = dict(escape_level=0, status='optimal', aeb=False, latency_ms=0., homotopy='lane@0.0')
                outcomes = [result(-.2, 10.), result(.5, 8.9), result(.25, 9.5),
                            ValueError('unknown map') if broken else result(.4, 9.6)]
                with unittest.mock.patch.object(wrapper.HAENuPlanPlanner, '_plan_view', return_value=(lon, lat, info)), \
                     unittest.mock.patch.object(planner, '_assess', side_effect=outcomes), \
                     unittest.mock.patch.object(planner, '_candidates', return_value=alternatives) as solve, \
                     unittest.mock.patch.object(trial_module, 'executable_step', side_effect=[True, True, False]) as traffic:
                    issued_lon, issued_lat, _ = planner._plan_view(current, None, np.array([0., 10., 0.]), None, 1.)
                record, = counters['decisions']
                if mode == 'select' and not broken:
                    self.assertIs(issued_lon, alternatives[1][2])
                    self.assertIs(issued_lat, alternatives[1][3])
                    self.assertEqual((record['offset_m'], traffic.call_count), (.45, 3))
                else:
                    self.assertIs(issued_lon, lon)
                    self.assertIs(issued_lat, lat)
                self.assertEqual((record['selected'], counters['adopted'], counters['errors']),
                                 (mode == 'select' and not broken, int(mode == 'select' and not broken), int(broken)))
                if mode == 'shadow':
                    solve.assert_not_called()

    def test_footprint_trial_rejects_mid_tick_traffic_on_either_prediction(self):
        from types import SimpleNamespace
        from shapely.geometry import box
        from nuplan_official import footprint_trial_planner as trial_module
        from nuplan_official.static_bypass import executable_step
        start = ego(v=12.)
        mid = ego(x=1.2, y=.012, heading=.026, v=12., t_us=100_000)
        end = ego(x=2.4, v=12., t_us=200_000)
        road = box(-12., -12., 16., 12.)
        actor = SimpleNamespace(box=SimpleNamespace(geometry=box(3.50, 1.65, 3.54, 1.69)), velocity=StateVector2D(0., 0.))
        self.assertTrue(executable_step(start, end, road, [actor]))
        self.assertFalse(executable_step(start, mid, road, [actor]))
        current = SimpleNamespace(iteration=None, history=SimpleNamespace(current_state=(start, SimpleNamespace(tracked_objects=[actor]))))
        lon, lat, alt_lon, alt_lat = (object() for _ in range(4))
        for unsafe in (None, 'plan', 'actuator'):
            with self.subTest(unsafe=unsafe):
                planner = trial_module.FootprintTrialPlanner('lateral_only', None, None)
                planner._ref = self.planner()._ref
                planner._tiles = unittest.mock.Mock()
                planner._tiles.tile.return_value = (None, road)
                planner._tiles.footprint_margins.side_effect = [np.array([-.2]), np.array([.4])]
                planner.stats = {'footprint_trial': dict(checked=0, warnings=0, adopted=0, decisions=[])}
                predictions = {stamp: {kind: ego(x=12.*stamp/1e6, v=12., t_us=stamp) for kind in ('plan', 'actuator')}
                               for stamp in trial_module.HORIZONS}
                if unsafe:
                    predictions[trial_module.TICK_US][unsafe] = mid
                with unittest.mock.patch.object(planner, '_to_trajectory'), \
                     unittest.mock.patch.object(trial_module, 'forecasts_at_callback', return_value=predictions), \
                     unittest.mock.patch.object(planner, '_candidates', return_value=[(1., .45, alt_lon, alt_lat)]):
                    chosen = planner._select(current, None, None, None, 0., lon, lat, {'homotopy': 'lane@0.0'})
                self.assertEqual(chosen, (lon, lat) if unsafe else (alt_lon, alt_lat))
                self.assertEqual(planner.stats['footprint_trial']['adopted'], int(unsafe is None))

    def test_rear_axle_orientations_recover_both_arcs_and_refuse_impossible_steps(self):
        from nuplan_official.footprint_trial_planner import rear_axle_orientations
        offset = 1.5
        for signed in (-.12, .12):
            heading = .3 + signed * np.arange(11)
            rear = np.column_stack(((np.sin(heading) - np.sin(heading[0])) / signed,
                                    (np.cos(heading[0]) - np.cos(heading)) / signed))
            centers = rear + offset * np.column_stack((np.cos(heading), np.sin(heading)))
            centers = np.vstack((centers, centers[-1]))
            yaw, curvature = rear_axle_orientations(centers, heading[0], offset, .18)
            np.testing.assert_allclose(yaw, np.r_[heading, heading[-1]], atol=1e-12)
            np.testing.assert_allclose(curvature[1:], signed, atol=1e-12)
        self.assertIsNone(rear_axle_orientations([[0., 0.], [1., 1.]], 0., offset, .18))
        self.assertIsNone(rear_axle_orientations([[0., 0.], [-1., 0.]], 0., offset, .18))

    def test_rear_axle_trial_preserves_centers_and_rejects_unsafe_tracked_steps(self):
        from types import SimpleNamespace
        from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
        from nuplan_official import footprint_trial_planner as trial
        states = [ego(x=index, y=.005*index**2, v=5., t_us=index*200_000) for index in range(8)]
        nominal = InterpolatedTrajectory(states)
        current = SimpleNamespace(iteration=None, history=SimpleNamespace(current_state=(states[0], SimpleNamespace(tracked_objects=[]))))
        near = {'plan': states[1], 'actuator': states[1]}
        for safe, brake in ((True, None), (False, None), (True, 'aeb_active')):
            with self.subTest(safe=safe, brake=brake):
                planner = trial.FootprintTrialPlanner('rear_axle', None, None)
                planner._rear_input = current
                planner._tiles = unittest.mock.Mock()
                planner._tiles.tile.return_value = (None, None)
                stats = dict(checked=0, geometry_rejected=0, step_rejected=0, adopted=0, errors=0, adopted_at_us=[])
                planner.stats = {'rear_axle_trial': stats}
                with unittest.mock.patch.object(wrapper.HAENuPlanPlanner, '_to_trajectory', return_value=nominal), \
                     unittest.mock.patch.object(trial, 'forecasts_at_callback', return_value={100_000: near, 200_000: near}), \
                     unittest.mock.patch.object(trial, 'executable_step', side_effect=[True, safe]) as step:
                    issued = planner._to_trajectory(states[0], None, None, brake_intent=brake)
                self.assertEqual(step.call_count, 0 if brake else 2)
                self.assertEqual((stats['adopted'], stats['step_rejected'], stats['errors']), (int(safe and not brake), int(not safe), 0))
                if safe and not brake:
                    targets = issued.get_sampled_trajectory()
                    self.assertIs(targets[0], states[0])
                    np.testing.assert_allclose([(item.center.x, item.center.y, item.time_us, item.dynamic_car_state.speed) for item in targets],
                                               [(item.center.x, item.center.y, item.time_us, item.dynamic_car_state.speed) for item in states])
                    self.assertGreater(targets[-1].center.heading, 0.)
                else:
                    self.assertIs(issued, nominal)

    def test_turn_speed_looks_two_seconds_ahead_on_either_bend(self):
        from types import SimpleNamespace
        from nuplan_official import footprint_trial_planner as trial
        planner = trial.FootprintTrialPlanner('turn_speed', None, None)
        planner._model = self.planner()._model
        planner._ref = self.planner()._ref
        stations = 2. * np.arange(1, 41)
        lon = np.column_stack((stations, np.full(40, 10.), np.zeros(40)))
        for sign in (-1., 1.):
            view = SimpleNamespace(curvature=lambda query: np.where(query >= 15., sign * .07, 0.))
            self.assertTrue(planner._approaching_turn(view, 0., lon))
        for view in (SimpleNamespace(), SimpleNamespace(curvature=lambda query: np.where(query > 20., .1, 0.))):
            with unittest.mock.patch.object(planner, '_assess') as assess:
                planner.stats = {'footprint_trial': {}}
                self.assertIs(planner._select(None, view, [0.], None, 0., lon, None, {})[0], lon)
                assess.assert_not_called()
        current = SimpleNamespace(iteration=None, history=SimpleNamespace(current_state=(ego(v=10.), None)))
        forecasts = {stamp: {kind: ego(x=10. * stamp / 1e6, v=10., t_us=stamp) for kind in ('plan', 'actuator')}
                     for stamp in trial.TURN_HORIZONS}
        planner._tiles = unittest.mock.Mock()
        margins = np.full((20, 2, 4), .5)
        margins[-1, 1, 0] = -.12
        planner._tiles.footprint_margins.return_value = margins
        with unittest.mock.patch.object(planner, '_to_trajectory'), \
             unittest.mock.patch.object(trial, 'forecasts_at_callback', return_value=forecasts) as forecast:
            margin, _, (mid, end), _ = planner._assess(current, lon, lon)
        self.assertEqual(forecast.call_args.kwargs['horizons'][-1], 2_000_000)
        self.assertEqual(planner._tiles.footprint_margins.call_args.args[1].shape, (20, 2, 4, 2))
        self.assertEqual(margin, -.12)
        self.assertIs(mid, forecasts[100_000])
        self.assertIs(end, forecasts[200_000])

    def test_turn_speed_keeps_highest_progress_safe_candidate(self):
        from types import SimpleNamespace
        from nuplan_official import footprint_trial_planner as trial
        planner = trial.FootprintTrialPlanner('turn_speed', None, None)
        planner.stats = {'footprint_trial': dict(checked=0, warnings=0, adopted=0, decisions=[])}
        planner._tiles = unittest.mock.Mock()
        planner._tiles.tile.return_value = (None, None)
        current = SimpleNamespace(history=SimpleNamespace(current_state=(ego(), SimpleNamespace(tracked_objects=[]))))
        command = {'plan': ego(), 'actuator': ego()}
        choices = [(fraction, 0., object(), object()) for fraction in (.85, .70, .55)]
        outcomes = [(margin, advance, (command, command), (0, 0))
                    for margin, advance in [(-.1, 10.), (.18, 9.8), (.60, 9.4), (.14, 10.)]]
        with unittest.mock.patch.object(planner, '_approaching_turn', return_value=True), \
             unittest.mock.patch.object(planner, '_assess', side_effect=outcomes), \
             unittest.mock.patch.object(planner, '_candidates', return_value=choices), \
             unittest.mock.patch.object(trial, 'executable_step', return_value=True) as step:
            chosen = planner._select(current, None, [0.], None, 0., object(), object(), {'homotopy': 'lane@0.0'})
        self.assertEqual(chosen, tuple(choices[0][2:]))
        self.assertEqual(step.call_count, 2)
        decision, = planner.stats['footprint_trial']['decisions']
        self.assertEqual((decision['fraction'], decision['candidates']['clearance_rejected']), (.85, 1))

    def test_footprint_trial_lateral_only_keeps_nominal_speed_and_corridor(self):
        from types import SimpleNamespace
        from nuplan_official.footprint_trial_planner import FootprintTrialPlanner
        lane = -3.5
        view = SimpleNamespace(desired_speed=12.)
        build = unittest.mock.Mock(return_value=SimpleNamespace(name='lane@-3.5'))
        other = unittest.mock.Mock(return_value=SimpleNamespace(name='lane@0.0'))
        for mode, expected in [('select', [(.70, 0.), (.85, .45), (.85, -.45)]),
                               ('lateral_only', [(1., .45), (1., -.45)]),
                               ('turn_speed', [(.85, 0.), (.70, 0.), (.55, 0.)]),
                               ('proposal_path', [(1., .35), (1., -.35), (1., .75), (1., -.75)]),
                               ('proposal_speed', [(.9, 0.), (.8, 0.), (.7, 0.), (.6, 0.)]),
                               ('proposal_joint', [(.8, .35), (.8, -.35), (.6, .75), (.6, -.75)])]:
            with self.subTest(mode=mode):
                planner = FootprintTrialPlanner(mode, None, None)
                planner._model = object()
                planner._alternative = SimpleNamespace(qp=object())
                with unittest.mock.patch('coupled_planner.set_centripetal'), unittest.mock.patch('coupled_planner.reach_max'), \
                     unittest.mock.patch('scenarios.homotopy_builders', return_value=[(0., other), (lane, build)]), \
                     unittest.mock.patch('coupled_planner.solve_footprint_consistent',
                                         return_value=(None, np.zeros((6, 4)), 'optimal')) as solve:
                    candidates = list(planner._candidates(view, np.array([3., 9., 0.]), np.zeros(3), 0., 'lane@-3.5'))
                self.assertEqual([(fraction, offset) for fraction, offset, *_ in candidates], expected)
                self.assertEqual(len(solve.call_args_list), len(expected))
                for call, (fraction, offset) in zip(solve.call_args_list, expected):
                    self.assertIs(call.args[1], build)
                    self.assertAlmostEqual(call.args[3], lane + offset)
                    self.assertAlmostEqual(call.args[4], fraction * view.desired_speed)

    def test_matched_proposals_measure_availability_without_actuating_in_shadow(self):
        from types import SimpleNamespace
        from nuplan_official.footprint_trial_planner import FootprintTrialPlanner, MATCHED_PROPOSALS
        from nuplan_official.proposal_window import Window
        original = object(), object()
        current = SimpleNamespace(history=SimpleNamespace(current_state=(None, SimpleNamespace(tracked_objects=[]))))
        for mode in ('proposal_shadow', *MATCHED_PROPOSALS):
            with self.subTest(mode=mode):
                planner = FootprintTrialPlanner(mode, None, None)
                trial = dict(checked=0, warnings=0, adopted=0, decisions=[])
                planner.stats = {'footprint_trial': trial}
                samples = {original[0]: Window(.2, 1., 10., True, True)}
                def candidates(*args, family, attempts):
                    for index, (speed, offset) in enumerate(MATCHED_PROPOSALS[family]):
                        command = family, index
                        samples[command] = [Window(.22, 1., 10., True, True), Window(.6, -.1, 10., True, True),
                                            Window(.6, 1., 8.9, True, True),
                                            Window(.22 if family == 'proposal_speed' else .5, 1., 9.8, True, True)][index]
                        attempts.append(dict(solved=True, status='optimal', fraction=speed, offset=offset))
                        yield speed, offset, command, command
                with unittest.mock.patch.object(planner, '_candidates', side_effect=candidates), \
                     unittest.mock.patch.object(planner, '_proposal_window', side_effect=lambda _, lon, *rest: samples[lon]):
                    issued = planner._matched_select(current, None, None, None, 2., *original, {'homotopy': 'stay'})
                decision, = trial['decisions']
                actuated = mode not in ('proposal_shadow', 'proposal_speed')
                self.assertEqual(issued, ((mode, 3), (mode, 3)) if actuated else original)
                self.assertEqual((trial['warnings'], trial['adopted'], decision['selected']), (1, int(actuated), actuated))
                self.assertEqual(set(decision['families']), set(MATCHED_PROPOSALS) if mode=='proposal_shadow' else {mode})
                for family, result in decision['families'].items():
                    self.assertEqual([item['available'] for item in result['attempts']], [True, False, False, True])
                    self.assertFalse(result['attempts'][0]['eligible'])
                    self.assertEqual(result['recommended'], None if family=='proposal_speed' else 3)

    def test_offset_approach_weight_changes_response_not_targets_or_bounds(self):
        from coupled_planner import DirectCoupledOSQP, TripleIntegrator
        from nuplan_official.release_sweep_audit import OFFSET_WEIGHTS, offset_response
        times = [0.,1.,2.]
        crossed = offset_response(times,[0.,-1.,-1.],-.35)
        self.assertAlmostEqual(crossed['half_error_s'],.175)
        self.assertAlmostEqual(crossed['within_5cm_s'],.30)
        self.assertIsNone(offset_response(times,[0.]*3,-.35)['within_5cm_s'])
        self.assertEqual(offset_response(times,[-.35]*3,-.35)['half_error_s'],0.)
        with self.assertRaisesRegex(ValueError,'samples'):
            offset_response([0.,1.,.5],[0.]*3,-.35)
        model = TripleIntegrator(N=40,dt=.2)
        free = np.full(model.N,200.)
        qps, responses = {},{}
        for label, weight in OFFSET_WEIGHTS.items():
            qp = DirectCoupledOSQP(model,w_l=weight,profiled_tracking=True,prepare_backstop=False)
            states,status,_ = qp.solve(np.array([0.,7.,0.,0.,0.,0.]),-free,free,-.35,7.,
                                       speed_profile=np.full(model.N,7.),backstop=False)
            self.assertEqual(status,'optimal')
            qps[label] = qp
            responses[label] = offset_response(np.arange(model.N+1)*model.dt,states[3],-.35)
        old,new = qps['control'],qps['earlier']
        np.testing.assert_array_equal(old.l,new.l)
        np.testing.assert_array_equal(old.u,new.u)
        np.testing.assert_array_equal(old.q[old.iq_v],new.q[new.iq_v])
        self.assertLess(responses['earlier']['half_error_s'],responses['control']['half_error_s'])
        self.assertLess(responses['earlier']['first_second_mean_abs_error_m'],responses['control']['first_second_mean_abs_error_m'])

    def test_continuation_targets_align_cubic_knots_and_extend_only_after_expiry(self):
        from coupled_planner import TripleIntegrator
        from nuplan_official.continuation_shadow import shifted_targets
        model=TripleIntegrator(N=14,dt=.2); entry=np.array([0.,6.,0.,.3,0.,0.]); knots=[entry]
        for index in range(model.N):
            jerks=(.4 if index<4 else -.1,.2 if index<5 else -.2)
            knots.append(np.r_[model.A@knots[-1][:3]+model.B[:,0]*jerks[0],model.A@knots[-1][3:]+model.B[:,0]*jerks[1]])
        prior=np.asarray(knots[1:]); exact,controls,tail=shifted_targets(model,entry,prior,200_000)
        np.testing.assert_allclose(exact[:-1],prior,atol=1e-12,rtol=0.)
        np.testing.assert_allclose(controls[-1],0.,atol=1e-12,rtol=0.)
        np.testing.assert_allclose(exact[-1],np.r_[model.A@prior[-1,:3],model.A@prior[-1,3:]],atol=1e-12,rtol=0.)
        self.assertEqual(tail,1)
        shifted,_,tail=shifted_targets(model,entry,prior,200_025)
        self.assertEqual(tail,2)
        self.assertAlmostEqual(shifted[0,2],prior[0,2]+25e-6*.4)
        broken=prior.copy();broken[3,0]+=.01
        with self.assertRaisesRegex(ValueError,'jerk dynamics'):
            shifted_targets(model,entry,broken,200_025)
        with self.assertRaisesRegex(ValueError,'age'):
            shifted_targets(model,entry,prior,2_800_000)

    def test_continuation_fit_uses_measured_entry_and_original_corridor_and_steering_limits(self):
        from coupled_planner import CoupledQP, TripleIntegrator, first_step_steering_ok, solve_footprint_consistent
        from nuplan_official.continuation_shadow import PathFitQP
        from types import SimpleNamespace
        model=TripleIntegrator(N=18,dt=.2); entry=np.array([0.,5.,0.,.08,0.,0.]); cap=np.full(model.N,5.)
        reference=[entry.copy()]; reference[0][3]=.1
        jerks=np.zeros((model.N,2)); jerks[:2,1]=-.5; jerks[2:6,1]=.5; jerks[6:8,1]=-.5
        for control in jerks:
            previous=reference[-1]
            reference.append(np.r_[model.A@previous[:3]+model.B[:,0]*control[0],model.A@previous[3:]+model.B[:,0]*control[1]])
        reference=np.asarray(reference);lane=-.35
        fit=PathFitQP(model,lane,cap,reference,jerks); stock=CoupledQP(model,profiled_tracking=True)
        lower=np.full(model.N,-100.); upper=np.full(model.N,100.); answers=[]
        def corridor(path):
            return SimpleNamespace(name='current',s_lb=lower,s_ub=upper,s_lb_hard=None)
        for qp in (stock,fit):
            _,states,status=solve_footprint_consistent(qp,corridor,entry,lane,5.,speed_profile=cap)
            self.assertEqual(status,'optimal'); self.assertIsNotNone(states)
            np.testing.assert_array_equal(states[:,0],entry)
            self.assertTrue(first_step_steering_ok(entry[:3],entry[3:],states[:3,1],states[3:,1],model.dt))
            answers.append(states.copy())
        stock_error,fit_error=(np.linalg.norm(answer[3,1:]-reference[1:,3]) for answer in answers)
        self.assertLess(fit_error,stock_error)
        with self.subTest(check='objective cost and speed cap'):
            fitted=answers[1]
            speed_cost=5.*np.sum((fitted[1,1:]-fit.fit_speed)**2)
            lateral_cost=4.*np.sum((fitted[3,1:]-reference[1:,3])**2)
            jerk_cost=.1*np.sum((fit.U.value.T-jerks)**2)
            self.assertAlmostEqual(fit.obj_val,speed_cost+lateral_cost+jerk_cost+2000.*sum(fit.sig.value),places=7)
            speed_cap=np.linspace(3.,6.,model.N)
            limited=PathFitQP(model,lane,speed_cap,reference,jerks)
            np.testing.assert_array_equal(limited.fit_speed,np.minimum(speed_cap,reference[1:,1]))
        np.testing.assert_array_equal(fit.amin.value,stock.amin.value)
        np.testing.assert_array_equal(fit.budget.value,stock.budget.value)
        self.assertEqual(len(fit.prob.constraints),len(stock.prob.constraints))
        with self.assertRaisesRegex(ValueError,'frozen fit targets'):
            fit.solve(entry,lower,upper,lane+1.,5.,speed_profile=cap)
        upper[:]=-1.
        for qp in (stock,fit):
            _,states,reason=solve_footprint_consistent(qp,corridor,entry,lane,5.,speed_profile=cap)
            self.assertIsNone(states);self.assertEqual(reason,'infeasible_fast')

    def test_lane_change_prefix_holds_the_correct_command_on_actual_ticks(self):
        from types import SimpleNamespace
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
        from nuplan_official.brake_intent import command_at
        from nuplan_official.front_corner_warning import KinematicBicycleModel
        from nuplan_official.lane_change_replan_audit import held_prefixes
        times=[SimulationIteration(TimePoint(37+100_023*index),30+index) for index in range(7)]
        state=ego(v=6.,t_us=37); model=KinematicBicycleModel(state.car_footprint.vehicle_parameters)
        tracker=SimpleNamespace(track_trajectory=lambda now,later,entry,plan:command_at(entry,plan.accel))
        history=[]
        for index,now in enumerate(times):
            if index in (0,2,4):
                plan=SimpleNamespace(start_time=now.time_point,end_time=TimePoint(8_000_037),accel=-2. if index==4 else 0.)
            history.append(SimpleNamespace(iteration=now,ego_state=state,trajectory=plan))
            if index+1<len(times):
                later=times[index+1];control=tracker.track_trajectory(now,later,state,plan)
                state=model.propagate_state(state,control,later.time_point-now.time_point)
        finish=550_037;paths,measured,errors=held_prefixes(history,finish,tracker,model)
        self.assertEqual([index for index,_ in paths],[0,2,4])
        self.assertEqual(max(errors.values()),0.)
        self.assertEqual([states[-1].time_us for _,states in paths],[finish]*3)
        speeds=lambda states:[sample.dynamic_car_state.rear_axle_velocity_2d.x for sample in states]
        np.testing.assert_array_equal(speeds(paths[0][1]),speeds(paths[1][1]))
        np.testing.assert_array_equal(speeds(paths[2][1]),speeds(measured))
        self.assertLess(speeds(measured)[-1],speeds(paths[0][1])[-1])
        history[3].ego_state=ego(v=12.,t_us=times[3].time_point.time_us)
        with self.assertRaisesRegex(ValueError,'reproduce'):
            held_prefixes(history,finish,tracker,model)

    def test_lane_change_sweep_preserves_padding_controls_and_nonmonotone_replans(self):
        from types import SimpleNamespace
        import shapely
        from nuplan_official.lane_change_replan_audit import GRIDS, interval_union, road_trace, switches
        start=ego(t_us=11); bounds=(-100.,-100.,100.,100.); crop=shapely.box(*bounds)
        surface=shapely.box(-90.,-90.,90.,start.center.y+start.car_footprint.width/2.+.22)
        context=SimpleNamespace(surface=surface,bounds=bounds,crop=crop,grids={key:shapely.set_precision(surface,size) for key,size in GRIDS.items()})
        def result(side):
            return road_trace([start,ego(x=1.,y=side,t_us=100_025)],11,context,common_margin=.18)
        clear,edge,body=result(0.),result(.10),result(.30)
        self.assertTrue(clear['padded_ok'])
        self.assertEqual(edge['first']['cause'],'padding_only')
        self.assertFalse(edge['physical_intervals_us'])
        self.assertEqual(edge['fixed_margin_failed_ends_us'],[100_014])
        self.assertEqual(body['first']['cause'],'physical_endpoint')
        self.assertEqual(body['grid_failures']['millimetre']['physical'],[100_014])
        sequence=[clear,edge,clear,body]
        flips=switches(sequence,lambda row:not row['padded_ok'])
        self.assertEqual((flips['flips_to_failure'],flips['restorations']),([1,3],[2]))
        self.assertEqual(interval_union([(8,11),(0,4),(2,6),(6,7),(8,11)]),[[0,7],[8,11]])

    def test_lane_change_fresh_horizon_distinguishes_added_tail_from_earlier_loss(self):
        from nuplan_official.lane_change_replan_audit import previous_horizon
        previous,now=1_000_000,1_200_000
        self.assertEqual(previous_horizon(None,now,previous)['location'],'covered')
        self.assertEqual(previous_horizon([1_700_000,1_800_000],now,previous)['location'],'within_previous_horizon')
        self.assertEqual(previous_horizon([1_750_000,1_850_000],now,previous)['location'],'straddles_previous_end')
        self.assertEqual(previous_horizon([1_800_000,1_900_000],now,previous),
                         dict(previous_end_us=3_000_000,first_rejected_scenario_us=[3_000_000,3_100_000],location='added_tail'))
        with self.assertRaisesRegex(ValueError,'preceding'):
            previous_horizon(None,now,now)

    def test_offset_screen_excludes_whole_parent_and_preserves_every_other_drive(self):
        from nuplan_official.offset_shadow_screen import remaining_drives
        cases={token:dict(drive=parent,split=split) for token,parent,split in
               [('anchor','old','development'),('segment','old','development'),('one','new','development'),('locked','reserve','reserve')]}
        self.assertEqual(list(remaining_drives(cases,'anchor')),['one'])
        with self.assertRaisesRegex(ValueError,'development anchor'):
            remaining_drives(cases,'locked')
        cases['locked']['drive']='new'
        with self.assertRaisesRegex(ValueError,'overlaps'):
            remaining_drives(cases,'anchor')

    def test_offset_screen_history_matches_actual_process_worker_pickle(self):
        import pickle
        from types import SimpleNamespace
        from nuplan.planning.simulation.simulation import Simulation
        from nuplan_official.offset_shadow_screen import worker_history_size
        scenario=SimpleNamespace(database_interval=.1,map_api=None,get_mission_goal=str)
        setup=SimpleNamespace(scenario=scenario,time_controller=None,observations=None,ego_controller=None)
        sim=Simulation(setup,simulation_history_buffer_duration=2.)
        worker=pickle.loads(pickle.dumps(sim))
        self.assertEqual(worker_history_size(2.,.1,False),sim._history_buffer_size)
        self.assertEqual(worker_history_size(2.,.1,True),worker._history_buffer_size)
        self.assertEqual(worker._history_buffer_size,23)

    def test_offset_screen_counts_lost_retained_and_unoffered_slots(self):
        from nuplan_official.offset_shadow_screen import PROBE_SLOT, choice_transition
        def slot(fraction,offset,progress,eligible):
            return dict(fraction=fraction,offset=offset,progress=progress,eligible=eligible,road=.5,traffic=.6,map_ok=True,step_ok=True)
        other=slot(.8,-.35,7.,True); original=slot(*PROBE_SLOT,8.,True); bank=dict(attempts=[original,other],recommended=0)
        new=dict(eligible=True,window=slot(*PROBE_SLOT,8.5,True))
        self.assertEqual(choice_transition(bank,new,.01),('retained_changed',PROBE_SLOT,PROBE_SLOT))
        self.assertEqual(choice_transition(bank,new,0.)[0],'retained_same')
        self.assertEqual(choice_transition(bank,dict(eligible=False)),('lost',PROBE_SLOT,(.8,-.35)))
        original['eligible']=False; bank['recommended']=1
        self.assertEqual(choice_transition(bank,new),('gained',(.8,-.35),PROBE_SLOT))
        self.assertEqual(choice_transition(bank,dict(eligible=False))[0],'neither')
        bank=dict(attempts=[other],recommended=0)
        self.assertEqual(choice_transition(bank,None),('not_offered',(.8,-.35),(.8,-.35)))
        with self.assertRaisesRegex(ValueError,'unoffered'):
            choice_transition(bank,new)
        self.assertEqual(choice_transition(dict(attempts=[],recommended=None),None),('not_offered',None,None))

    def test_shadow_screen_millimetre_flag_is_not_the_native_guard(self):
        from nuplan_official.offset_shadow_screen import counts, precision_pass
        def path(distance):
            return dict(covered=True,crop_resolved=True,min_mm=distance,grids={'micrometre':True,'millimetre':True})
        geometry={'plan':path(4.),'actuator':path(1.)}
        self.assertTrue(precision_pass(geometry))
        geometry['actuator']['min_mm']=.999
        self.assertFalse(precision_pass(geometry))
        geometry['actuator']['min_mm']=2.; geometry['actuator']['grids']['millimetre']=False
        self.assertFalse(precision_pass(geometry))
        row=dict(scheduled=True,attempted=True,choice='gained',control=dict(solved=True,available=False,eligible=False),
                 earlier=dict(solved=True,available=True,eligible=True,geometry=geometry),comparison=dict(forecast_delta_m=1.,
                 original_realized_2s=None,command_knot_max_difference=.3,shortlist=False,revised={'geometry':geometry}))
        result=counts([row,dict(scheduled=False,attempted=False,choice='not_offered')])
        self.assertEqual((result['warnings'],result['earlier_winners'],result['earlier_eligible_mm_grid_rejections'],result['shortlist']),(2,1,1,0))
        self.assertEqual(counts([])['warnings'],0)

    def test_development_fork_replaces_one_slot_once_then_resumes_stock_generation(self):
        from types import SimpleNamespace
        from nuplan_official.one_command_fork import OneCommandFork, PROBE_SLOT, FootprintTrialPlanner
        normal = [(1.,.35,'ordinary+','lat+'),(*PROBE_SLOT,'ordinary-','lat-'),(.8,-.35,'yield','lat-yield')]
        revised = [(*PROBE_SLOT,'alternative','lat-alternative')]
        for arm in ('sham','fork'):
            planner = object.__new__(OneCommandFork); planner._ticket={'elapsed_us':1_399_872}; planner._arm=arm
            planner._shadow=SimpleNamespace(_candidates=unittest.mock.Mock(side_effect=lambda *args,**kwargs:iter(revised)))
            planner.stats={'one_command_fork':{'substitutions':0}};planner._at_issue=False
            def at(time):
                return list(planner._candidates(None,None,None,time,'lane',family='release_guarded',attempts=[],options=()))
            with unittest.mock.patch.object(FootprintTrialPlanner,'_candidates',side_effect=lambda *args,**kwargs:iter(normal)):
                self.assertEqual(at(1.2),normal)
                planner._at_issue=True
                self.assertEqual(at(1.399872),[normal[0],revised[0],normal[2]] if arm=='fork' else normal)
                planner._at_issue=False
                self.assertEqual(at(1.6),normal)
                self.assertEqual(planner._shadow._candidates.call_count,2)
                self.assertEqual(planner.stats['one_command_fork']['substitutions'],int(arm=='fork'))
                if arm=='fork':
                    with self.assertRaisesRegex(ValueError,'Unauthorized'):
                        at(1.399872)

    def test_fork_motion_interpolates_real_clocks_and_separates_station_from_travel(self):
        from nuplan_official.one_command_fork import measured_advances
        stamps = [27,200_052,1_100_027,2_100_027]
        station = [70.,71.,75.5,80.5]
        centers = [(0.,0.),(1.,0.),(1.,9.),(1.,19.)]
        steps = measured_advances(stamps,station,centers,200_025)
        self.assertAlmostEqual(steps['next_replan']['route_advance_m'],1.)
        self.assertAlmostEqual(steps['two_seconds']['route_advance_m'],10.)
        self.assertAlmostEqual(steps['two_seconds']['center_travel_m'],19.)
        self.assertAlmostEqual(steps['scenario_end']['route_advance_m'],10.5)
        with self.assertRaisesRegex(ValueError,'Missing'):
            measured_advances(stamps[:3],station[:3],centers[:3],200_025)
        with self.assertRaisesRegex(ValueError,'Invalid'):
            measured_advances(stamps[::-1],station,centers,200_025)

    def test_fork_clearance_distinguishes_covered_touch_from_failed_polygon(self):
        import shapely
        from nuplan_official.one_command_fork import coverage_summary
        road=shapely.box(-2.,-2.,2.,2.); times=[0,99998,200010]
        hulls=[shapely.box(-1.,-1.,1.,1.),shapely.box(0.,-.5,1.99,.5)]
        inside=coverage_summary(hulls,road,times)
        self.assertAlmostEqual(inside['min_clearance_m'],.01)
        self.assertEqual(inside['closest_interval_us'],times[1:])
        touch=coverage_summary([hulls[0],shapely.box(0.,-.5,2.,.5)],road,times)
        self.assertTrue(touch['covered'])
        self.assertEqual(touch['min_clearance_m'],0.)
        outside=coverage_summary([hulls[0],shapely.box(0.,-.5,2.1,.5)],road,times)
        self.assertFalse(outside['covered'])
        self.assertIsNone(outside['min_clearance_m'])
        self.assertEqual(outside['failed_interval_ends_us'],[200010])

    def test_offset_probe_only_replaces_one_slot_and_measures_padded_clearance(self):
        import shapely
        from nuplan_official.release_sweep_audit import PROBE_SLOT, locate_sweeps, replacement_winner
        window = dict(road=.2,traffic=1.,map_ok=True,step_ok=True,progress=8.)
        def candidate(slot,eligible,progress):
            return dict(window,fraction=slot[0],offset=slot[1],eligible=eligible,progress=progress)
        competitor = (.8,-.35)
        bank = [candidate(PROBE_SLOT,False,11.),candidate(competitor,True,8.)]
        self.assertEqual(replacement_winner(bank,{'eligible':False}),competitor)
        self.assertEqual(replacement_winner(bank,dict(window=window,eligible=True)),PROBE_SLOT)
        self.assertEqual(replacement_winner(bank[::-1],dict(window=window,eligible=True)),competitor)
        self.assertEqual(replacement_winner(bank,dict(window=dict(window,progress=7.),eligible=True)),competitor)
        start = ego(t_us=19); end = ego(x=1.,t_us=100_019)
        clock = (100_000,); forecasts = {100_000:dict(plan=end,actuator=end)}
        top = start.center.y+start.car_footprint.width/2.+.18
        for clearance in (.002,0.,-.002):
            surface = shapely.box(-100.,-100.,100.,top+clearance)
            result = locate_sweeps(start,forecasts,clock,surface,measure_clearance=True)
            measured = result['paths']['actuator']['padded_clearance']
            if clearance<0.:
                self.assertFalse(result['map_ok'])
                self.assertIsNone(measured)
            else:
                self.assertTrue(result['map_ok'])
                self.assertAlmostEqual(measured['min_m'],clearance)
                self.assertEqual(measured['interval_us'],[0,100_000])

    def test_sweep_audit_localizes_first_path_and_distinguishes_padding_from_map_gaps(self):
        import shapely
        from nuplan_official.proposal_window import TrafficWindow, evaluate_sweeps
        from nuplan_official.release_sweep_audit import locate_sweeps
        start = ego(t_us=17)
        horizons = (100_000,200_000,300_000)
        surface = shapely.box(-100.,-100.,100.,start.center.y+start.car_footprint.width/2.+.19)
        forecast = {stamp:dict(plan=ego(x=index,y=0.,t_us=17+stamp),actuator=ego(x=index,y=side,t_us=17+stamp))
                    for index,(stamp,side) in enumerate(zip(horizons,(0.,.10,.5)),1)}
        result = locate_sweeps(start,forecast,horizons,surface,bounds=(-300.,-300.,300.,300.))
        self.assertEqual(result['map_ok'],evaluate_sweeps(start,forecast,surface,TrafficWindow([],horizons),.1,3.).map_ok)
        self.assertEqual(result['first_paths'],['actuator'])
        detail = result['paths']['actuator']
        self.assertEqual(detail['first']['interval_us'],[100_000,200_000])
        self.assertEqual(detail['first']['cause'],'padding_only')
        self.assertEqual(detail['physical_hull_failure_ends_us'],[300_000])
        self.assertEqual(detail['physical_box_failure_us'],[300_000])
        self.assertIsNone(result['paths']['plan']['first'])
        shifted = {stamp:dict(plan=row['actuator'],actuator=row['plan']) for stamp,row in forecast.items()}
        self.assertEqual(locate_sweeps(start,shifted,horizons,surface)['first_paths'],['plan'])
        end = ego(x=10.,t_us=100_017)
        hole = shapely.box(start.center.x+4.9,-.1,start.center.x+5.1,.1)
        holed = shapely.box(-100.,-100.,100.,100.).difference(hole)
        tied = locate_sweeps(start,{100_000:dict(plan=end,actuator=end)},horizons[:1],holed)
        self.assertEqual(tied['first_paths'],['plan','actuator'])
        self.assertEqual(tied['paths']['plan']['first']['cause'],'between_endpoints')
        self.assertEqual(tied['paths']['plan']['physical_box_failure_us'],[])
        tiny_gap = shapely.box(-100.,-100.,100.,100.).difference(shapely.box(start.center.x+5.,0.,start.center.x+5.000001,.000001))
        tiny = locate_sweeps(start,{100_000:dict(plan=end,actuator=end)},horizons[:1],tiny_gap)
        self.assertFalse(tiny['map_ok'])
        self.assertEqual(tiny['paths']['plan']['first']['cause'],'unresolved_overlay')
        self.assertEqual(tiny['paths']['plan']['positive_area_ends_us'],[])
        forecast[horizons[-1]]['plan']=start
        with self.assertRaisesRegex(ValueError,'issue clock'):
            locate_sweeps(start,forecast,horizons,surface)

    def test_matched_sweeps_check_moving_traffic_and_map_interior_on_both_paths(self):
        from types import SimpleNamespace
        from shapely.geometry import box
        from nuplan_official.proposal_window import TrafficWindow, evaluate_sweeps
        horizons = tuple(range(100_000, 500_001, 100_000))
        initial = ego(v=0.)
        surface = box(-25., -25., 25., 25.)
        forecast = {stamp: {kind: ego(v=0., t_us=stamp) for kind in ('plan', 'actuator')} for stamp in horizons}
        def traffic(speed):
            actor = SimpleNamespace(box=SimpleNamespace(geometry=box(-.2, 7.8, .2, 8.2)), velocity=StateVector2D(0.,speed))
            return TrafficWindow([actor], horizons)
        clear = evaluate_sweeps(initial, forecast, surface, traffic(20.), .8, 1.)
        crossing = evaluate_sweeps(initial, forecast, surface, traffic(-20.), .8, 1.)
        self.assertTrue(clear.available(clear, .05, .9))
        self.assertTrue(crossing.step_ok and crossing.map_ok)
        self.assertLess(crossing.traffic, 0.)
        self.assertFalse(crossing.available(clear, .05, .9))
        for kind in ('plan', 'actuator'):
            with self.subTest(kind=kind):
                later = {stamp: dict(item) for stamp,item in forecast.items()}
                later[horizons[-1]][kind] = ego(x=8., v=0., t_us=horizons[-1])
                gap = surface.difference(box(5.8, -.1, 6.1, .1))
                blocked = evaluate_sweeps(initial, later, gap, traffic(20.), .8, 1.)
                self.assertFalse(blocked.map_ok)
                self.assertTrue(blocked.step_ok)
                self.assertFalse(blocked.available(clear, .05, .9))

    def test_proposal_promotion_does_not_hide_new_failures_or_callback_cost(self):
        import pandas as pd
        from nuplan_official.proposal_study import paired_effect
        baseline = pd.DataFrame(dict(score=[0., .5, .2], road=[0, 1, 1], faults=[0, 0, 0],
                                     making=[1, 1, 1], progress=[.7, .8, .9]), index=['rescued', 'previously_safe', 'other'])
        totals = dict(callback_ms=[10., 140.], errors=0, fault_cases=0)
        candidate = baseline.copy()
        candidate.loc['rescued', ['score','road']] = [1., 1]
        accepted = paired_effect(baseline, candidate, totals, dict(totals, callback_ms=[20.,200.]))
        self.assertTrue(accepted['qualifies'])
        candidate.loc['previously_safe', ['score','road']] = [0., 0]
        refused = paired_effect(baseline, candidate, totals, dict(totals, callback_ms=[20.,201.]))
        self.assertGreater(refused['delta_points'], 0.)
        self.assertEqual(refused['new_road'], ['previously_safe'])
        self.assertEqual({key for key,passed in refused['gates'].items() if not passed}, {'no_new_road','callback_budget'})
        self.assertFalse(refused['qualifies'])

    def test_footprint_trial_never_replaces_escape_emergency_or_standstill(self):
        from types import SimpleNamespace
        from nuplan_official.footprint_trial_planner import FootprintTrialPlanner
        planner = FootprintTrialPlanner('select', None, None)
        planner._planner = SimpleNamespace(l1_active=False)
        for level, brake, speed, status in [(1, None, 10., 'optimal'), (0, 'aeb_qp', 10., 'optimal'),
                                             (0, None, .3, 'optimal'), (0, None, 10., 'infeasible')]:
            command = (object(), object(), dict(escape_level=level, brake_intent=brake, status=status))
            with unittest.mock.patch.object(wrapper.HAENuPlanPlanner, '_plan_view', return_value=command), \
                 unittest.mock.patch.object(planner, '_select') as select:
                self.assertEqual(planner._plan_view(None, None, [0., speed, 0.], None, 0.), command)
                select.assert_not_called()
        self.assertEqual(pickle.loads(pickle.dumps(planner)).name(), 'FootprintTrialPlanner[select]')
        with self.assertRaises(ValueError):
            FootprintTrialPlanner('unknown', None, None)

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

    def test_fixed_plan_lqr_fits_once_and_preserves_every_tracked_tick(self):
        from types import SimpleNamespace
        from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
        from nuplan_official import front_corner_warning as warning
        from nuplan_official.brake_intent import BrakeIntentTrajectory
        vehicle = get_pacifica_parameters()
        tracker = warning.AEBReleaseTracker(vehicle=vehicle, q_longitudinal=[10.], r_longitudinal=[1.],
            q_lateral=[1.,10.,0.], r_lateral=[1.], discretization_time=.1, tracking_horizon=10,
            jerk_penalty=1e-4, curvature_rate_penalty=.01, stopping_proportional_gain=.5, stopping_velocity=.2)
        model = warning.KinematicBicycleModel(vehicle)
        horizon = tuple(range(100_000,2_000_001,100_000))
        for braking in (False, True):
            with self.subTest(braking=braking):
                states = [ego(x=index*(.5 if braking else 1.), y=.008*index**2, heading=.012*index,
                              v=5., t_us=111+200_000*index) for index in range(41)]
                plan = BrakeIntentTrajectory(states,'aeb_active') if braking else InterpolatedTrajectory(states)
                sample = SimpleNamespace(ego_state=states[0],trajectory=plan,iteration=SimpleNamespace(index=9))
                expected = warning.forecasts_at_callback(sample,model,tracker=tracker,horizons=horizon)
                with unittest.mock.patch.object(warning,'get_velocity_curvature_profiles_with_derivatives_from_poses',
                    wraps=warning.get_velocity_curvature_profiles_with_derivatives_from_poses) as fits:
                    actual = warning.forecasts_at_callback(sample,model,tracker=tracker,horizons=horizon,fit_once=True)
                    self.assertEqual(fits.call_count,1)
                for stamp in horizon:
                    for kind in ('plan','actuator'):
                        previous, current = expected[stamp][kind], actual[stamp][kind]
                        self.assertEqual(previous.time_us,current.time_us)
                        for item in (lambda state: list(state.rear_axle), lambda state: state.tire_steering_angle,
                                     lambda state: state.dynamic_car_state.rear_axle_velocity_2d.array,
                                     lambda state: state.dynamic_car_state.rear_axle_acceleration_2d.array):
                            np.testing.assert_allclose(item(previous),item(current),atol=1e-10,rtol=0)
                self.assertNotIn('_compute_reference_velocity_and_curvature_profile',vars(tracker))
                preview = warning.fixed_plan_tracker(tracker,plan)
                with self.assertRaisesRegex(ValueError,'different trajectory'):
                    preview._compute_reference_velocity_and_curvature_profile(None,InterpolatedTrajectory(states))

    def test_guarded_proposals_distinguish_road_risk_from_positive_traffic_advisories(self):
        from nuplan_official.footprint_trial_planner import COMPACT_ROAD, COMPACT_TRAFFIC, guarded_proposals
        from nuplan_official.proposal_window import Window
        for window, expected in [(Window(.9,.25,3.,True,True),()), (Window(.9,-.03,3.,True,True),COMPACT_TRAFFIC),
                                 (Window(.9,.25,3.,True,False),COMPACT_TRAFFIC), (Window(.2,.8,3.,True,True),COMPACT_ROAD),
                                 (Window(.9,.8,3.,False,True),COMPACT_ROAD)]:
            self.assertEqual(guarded_proposals(window),expected)
        for bank in (COMPACT_ROAD,COMPACT_TRAFFIC):
            self.assertEqual(len(bank),4)
            self.assertLessEqual(max(abs(offset) for _,offset in bank),.35)
        self.assertIn((.65,0.),COMPACT_TRAFFIC)

    def test_disclosed_reserve_cannot_be_reselected_through_a_shared_data_directory(self):
        from nuplan_official.proposal_study import claim_reserve, db_folder, followup_cohort, reserve_record
        with TemporaryDirectory() as temp:
            original = Path(temp)/'initial'
            db_folder(original).mkdir(parents=True)
            first, second = Path(temp)/'first', Path(temp)/'second'
            for path in (first,second):
                db_folder(path).parent.mkdir(parents=True)
                db_folder(path).symlink_to(db_folder(original), target_is_directory=True)
            metadata = dict(cohort_sha256='cohort',source_sha256='frozen')
            claim_reserve(first,metadata,'winner')
            claim_reserve(first,metadata,'winner')
            self.assertEqual(reserve_record(first),reserve_record(second))
            with self.assertRaisesRegex(ValueError,'already assigned'):
                claim_reserve(second,metadata,'winner')
            with self.assertRaisesRegex(ValueError,'already assigned'):
                claim_reserve(first,metadata,'different')
            with self.assertRaisesRegex(ValueError,'already used'):
                followup_cohort(Path(temp)/'later',original)

    def test_new_study_excludes_prior_development_reserve_and_inherited_drives(self):
        from nuplan_official.proposal_study import drive, previous_drives, save
        with TemporaryDirectory() as temp:
            path = Path(temp)/'cohort.json'
            cases = {split: dict(log=log, drive=drive(log), split=split) for split,log in
                     [('development','2021-01-01_veh-01_001_002'),('reserve','2021-01-02_veh-02_003_004')]}
            save(path,dict(cases=cases,excluded_drives=['earlier-drive']))
            self.assertEqual(previous_drives([path]), {drive('2021-01-01_veh-01_100_200'),
                                                      drive('2021-01-02_veh-02_000_001'),'earlier-drive'})
            self.assertEqual(previous_drives([]),set())
            cases['reserve']['drive']='wrong-parent'
            broken = Path(temp)/'bad.json'
            save(broken,dict(cases=cases,excluded_drives=[]))
            with self.assertRaisesRegex(ValueError,'Invalid parent drive'):
                previous_drives([broken])

    def test_yield_recovery_profile_is_bounded_and_reaches_both_solver_backends(self):
        from coupled_planner import CoupledQP, DirectCoupledOSQP, TripleIntegrator, tracking_speed
        from nuplan_official.footprint_trial_planner import yield_speed_profile
        model = TripleIntegrator(N=40,dt=.2)
        target = yield_speed_profile(model,10.,.6)
        np.testing.assert_array_equal(target[:10],np.full(10,6.))
        np.testing.assert_allclose(target[10:20],np.arange(6.4,10.1,.4))
        np.testing.assert_array_equal(target[19:],np.full(21,10.))
        np.testing.assert_array_equal(yield_speed_profile(model,10.,1.),np.full(40,10.))
        for invalid in (target[:-1],target+1.,target*np.nan):
            with self.assertRaisesRegex(ValueError,'profile'):
                tracking_speed(6.,6.,None,profile=invalid,profile_steps=40)
        with self.assertRaisesRegex(ValueError,'profile'):
            tracking_speed(6.,6.,None,profile=target)
        free = np.full(40,1e4)
        args = (np.array([0.,6.,0.,0.,0.,0.]),-free,free,0.,6.)
        stock = DirectCoupledOSQP(model,prepare_backstop=False)
        ordinary, status, _ = stock.solve(*args,backstop=False)
        self.assertEqual(status,'optimal')
        direct = DirectCoupledOSQP(model,profiled_tracking=True,prepare_backstop=False)
        flat, status, _ = direct.solve(*args,backstop=False,speed_profile=np.full(40,6.))
        self.assertEqual(status,'optimal')
        np.testing.assert_allclose(flat,ordinary,atol=1e-10,rtol=0.)
        rising, status, _ = direct.solve(*args,backstop=False,speed_profile=target)
        self.assertEqual(status,'optimal')
        np.testing.assert_allclose(direct.l,stock.l,atol=0.,rtol=0.)
        np.testing.assert_allclose(direct.u,stock.u,atol=0.,rtol=0.)
        self.assertGreater(rising[1,-1],ordinary[1,-1]+3.)
        with unittest.mock.patch.object(direct,'_residual_ok',return_value=False):
            exact, status, _ = direct.solve(*args,speed_profile=target)
        self.assertEqual(status,'optimal_clarabel')
        self.assertIsInstance(direct._bk,CoupledQP)
        np.testing.assert_array_equal(direct._bk.ref_v.value,target)
        np.testing.assert_allclose(exact[1],rising[1],atol=.025,rtol=0.)

    def test_release_measure_uses_comparator_clock_and_requires_reactive_progress(self):
        from types import SimpleNamespace
        import pandas as pd
        from nuplan_official.proposal_study import release_comparison, release_motion
        times = np.arange(31)*100_000
        history = SimpleNamespace(data=[SimpleNamespace(ego_state=ego(x=tick*.2,t_us=int(stamp)+11)) for tick,stamp in enumerate(times)])
        trace = [dict(t=stamp,level=0,status='optimal',brake_intent=None) for stamp in (0.,.2,.4,.6,.8,1.)]
        decision = dict(t=.2,selected=True,families={'old':dict(attempts=[{'fraction':.8}],recommended=0)})
        stats = dict(trace=trace,footprint_trial={'decisions':[decision]})
        measured = release_motion(stats,history)
        self.assertEqual(measured['released_at'],.4)
        old = pd.DataFrame([dict(score=.5,road=1.,making=1.,faults=0,progress=.8)],index=['sample'])
        totals = dict(callback_ms=[1.,10.],fault_cases=0,errors=0)
        before = {'sample':{'motion':measured}}
        after = {'sample':{'motion':dict(measured,released_at=None,distance=[2.*val for val in measured['distance']])}}
        result = release_comparison(old,old,totals,totals,'r',before,after)
        self.assertAlmostEqual(result['mean_travel_delta_m'],4.)
        self.assertFalse(result['qualifies'])
        self.assertTrue(release_comparison(old,old,totals,totals,'nr',before,after)['qualifies'])
        self.assertTrue(release_comparison(old,old.assign(progress=.81),totals,totals,'r',before,after)['qualifies'])
        trace[2]['brake_intent']='aeb_active'
        self.assertIsNone(release_motion(stats,history)['released_at'])

    def test_release_crossed_tick_separates_command_and_state_on_the_archived_clock(self):
        from types import SimpleNamespace
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
        from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
        from nuplan_official.front_corner_warning import AEBReleaseTracker, KinematicBicycleModel
        from nuplan_official.release_replay import crossed_tick
        vehicle = get_pacifica_parameters()
        tracker = AEBReleaseTracker(vehicle=vehicle,q_longitudinal=[10.],r_longitudinal=[1.],q_lateral=[1.,10.,0.],
            r_lateral=[1.],discretization_time=.1,tracking_horizon=10,jerk_penalty=1e-4,curvature_rate_penalty=.01,
            stopping_proportional_gain=.5,stopping_velocity=.2)
        model = KinematicBicycleModel(vehicle,accel_time_constant=.2,steering_angle_time_constant=.05)
        current = SimulationIteration(TimePoint(100_017),7)
        following = SimulationIteration(TimePoint(200_049),8)
        tick = following.time_point-current.time_point
        plans = [InterpolatedTrajectory([ego(x=index*.2*speed,v=speed,t_us=100_017+index*200_000)
                                         for index in range(41)]) for speed in (5.,8.)]
        def replay(speeds,commands):
            starts = [SimpleNamespace(iteration=current,ego_state=ego(v=speed,t_us=100_017),trajectory=plan)
                      for speed,plan in zip(speeds,commands)]
            ends = [SimpleNamespace(iteration=following,ego_state=model.propagate_state(sample.ego_state,
                    tracker.track_trajectory(current,following,sample.ego_state,sample.trajectory),tick)) for sample in starts]
            return starts,ends
        starts,ends = replay((6.,6.),plans)
        result = crossed_tick(starts,ends,tracker,model)
        self.assertEqual(result['tick_us'],100_032)
        self.assertEqual(max(result['entry_difference'].values()),0.)
        self.assertEqual(result['effects']['request_mps2']['state'],0.)
        self.assertGreater(result['effects']['request_mps2']['command'],0.)
        starts,ends = replay((6.,7.),[plans[0]]*2)
        result = crossed_tick(starts,ends,tracker,model)
        self.assertEqual(result['effects']['request_mps2']['command'],0.)
        self.assertLess(result['effects']['request_mps2']['state'],0.)
        with self.assertRaisesRegex(ValueError,'Own command'):
            crossed_tick(starts,ends[::-1],tracker,model)
        ends[0].iteration=SimulationIteration(TimePoint(200_050),8)
        with self.assertRaisesRegex(ValueError,'clock'):
            crossed_tick(starts,ends,tracker,model)

    def test_archived_stream_swap_reproduces_partial_tick_and_isolates_extra_yields(self):
        from types import SimpleNamespace
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
        from nuplan_official.brake_intent import command_at
        from nuplan_official.front_corner_warning import KinematicBicycleModel
        from nuplan_official.release_replay import WINDOW_US, crossed_window, first_command
        clocks = [SimulationIteration(TimePoint(13+index*100_123),index) for index in range(25)]
        initial = ego(v=6.,t_us=13)
        model = KinematicBicycleModel(get_pacifica_parameters(),accel_time_constant=.2,steering_angle_time_constant=.05)
        tracker = SimpleNamespace(track_trajectory=lambda now,later,state,plan: command_at(state,plan.request))
        histories,tables = [],[]
        for scheduled in (False,True):
            history,actions,state = [],{},initial
            for index,clock in enumerate(clocks):
                slow = scheduled and 2<=index<7
                stamp = clock.time_point.time_us
                offset = (5e-7 if index==2 else .1) if slow else 0.
                knots = [ego(t_us=stamp),ego(x=1.+offset,t_us=stamp+200_000)]
                plan = SimpleNamespace(start_time=clock.time_point,get_sampled_trajectory=lambda knots=knots: knots,
                                       request=-1. if slow else 0.)
                history.append(SimpleNamespace(iteration=clock,ego_state=state,trajectory=plan))
                actions[stamp] = dict(fraction=.8 if slow else None,road_trigger=True,traffic_or_step_trigger=False)
                if index+1<len(clocks):
                    later = clocks[index+1]
                    state = model.propagate_state(state,tracker.track_trajectory(clock,later,state,plan),later.time_point-clock.time_point)
            histories.append(history); tables.append(actions)
        self.assertEqual(first_command(histories),(2,3,0.))
        self.assertEqual(first_command([histories[0]]*2),(None,None,0.))
        stamps = [clock.time_point.time_us for clock in clocks]; start = stamps[2]
        measured = {}
        for key,history in zip(('return_m','release_m'),histories):
            coords = np.array([[sample.ego_state.center.x,sample.ego_state.center.y] for sample in history])
            path = np.r_[0.,np.linalg.norm(np.diff(coords,axis=0),axis=1).cumsum()]
            measured[key] = float(np.interp(start+WINDOW_US,stamps,path)-path[2])
        replay = crossed_window(histories,2,tracker,model,measured,tables)
        self.assertEqual(replay['verified_transitions'],40)
        self.assertEqual(replay['scheduled_only_yield_issues'],5)
        self.assertEqual(replay['scheduled_only_yield_ticks'],5)
        self.assertEqual(replay['effect_m']['state'],0.)
        self.assertEqual(replay['remaining_commands_effect_m'],0.)
        self.assertAlmostEqual(replay['scheduled_only_yield_effect_m'],measured['release_m']-measured['return_m'])
        with self.assertRaises(AssertionError):
            crossed_window(histories,2,tracker,model,dict(measured,release_m=measured['release_m']+.1),tables)

    def test_return_room_offers_no_offset_until_preview_can_fit_an_out_and_back(self):
        from nuplan_official.footprint_trial_planner import COMPACT_ROAD, COMPACT_TRAFFIC, MATCHED_PROPOSALS, RETURN_SPAN_M, guarded_proposals
        from nuplan_official.proposal_window import Window
        self.assertAlmostEqual(RETURN_SPAN_M, 4. * np.sqrt(.35 / .2 - .35**2 / 4.))
        for road, traffic, normal in ((.1,1.,COMPACT_ROAD), (.8,-.1,COMPACT_TRAFFIC)):
            with self.subTest(road=road, traffic=traffic):
                for distance in (0., RETURN_SPAN_M - 1e-6):
                    window = Window(road, traffic, distance, True, True)
                    self.assertEqual(guarded_proposals(window), normal)
                    self.assertEqual(guarded_proposals(window,return_room=True), MATCHED_PROPOSALS['proposal_speed'])
                self.assertEqual(guarded_proposals(Window(road, traffic, RETURN_SPAN_M, True, True),return_room=True),normal)
        self.assertEqual(guarded_proposals(Window(.8,.25,0.,True,True),return_room=True),())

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

    def test_matrix_rejects_swapped_hae_schedule_even_with_matching_ids(self):
        import pandas as pd
        from nuplan_official import summarize
        right, wrong = 'HAENuPlanPlanner[hae]', 'HAENuPlanPlanner[async_hae]'
        with TemporaryDirectory() as directory:
            for name in ('off_hae_planner_nr', 'off_hae_planner_c2.4_4.13_m4.05_r'):
                run = Path(directory) / name / 'challenge' / '001'
                (run / 'aggregator_metric').mkdir(parents=True)
                runner = pd.DataFrame([dict(scenario_name='token', succeeded=True)])
                metrics = pd.DataFrame([dict(scenario='token', log_name='log', score=1., **dict.fromkeys(summarize.METRICS, 1.)),
                                        dict(scenario='final_score', log_name=None, score=1., num_scenarios=1)])
                for runner_id, metric_id in [(right, wrong), (wrong, right), (wrong, wrong), (right, right)]:
                    with self.subTest(name=name, runner=runner_id, metric=metric_id):
                        runner.assign(planner_name=runner_id).to_parquet(run / 'runner_report.parquet')
                        metrics.assign(planner_name=metric_id).to_parquet(run / 'aggregator_metric' / 'scores.parquet')
                        if runner_id == metric_id == right:
                            self.assertIsNotNone(summarize.load(name, exp=directory)[0])
                        else:
                            with self.assertRaisesRegex(ValueError, 'planner identity mismatch'):
                                summarize.load(name, exp=directory)

    def test_timing_history_cannot_be_substituted_across_schedules_or_scenarios(self):
        from nuplan.planning.simulation.simulation_log import SimulationLog
        from nuplan_official import summarize
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'simulation_log/HAENuPlanPlanner[hae]/turn/log/token/token.msgpack.xz'
            path.parent.mkdir(parents=True)
            path.touch()
            for variant, token in [('async_hae', 'token'), ('hae', 'different')]:
                history = unittest.mock.Mock(planner=wrapper.HAENuPlanPlanner(variant))
                history.scenario.scenario_name = token
                with self.subTest(variant=variant, token=token), \
                     unittest.mock.patch.object(SimulationLog, 'load_data', return_value=history), \
                     self.assertRaisesRegex(ValueError, 'timing history'):
                    summarize.planner_stats(directory, {'token'}, expected_runner='HAENuPlanPlanner[hae]')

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
        self.assertEqual(self.planner("async_hae", comfort_a_max=2.0)._qp_limits, {"a_max": 2.0})   # HAE-Async takes them too
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant="ssc", comfort_a_max=2.2)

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

    def test_heading_extent_widens_the_lateral_clearance_tests_only_while_planning(self):
        import scenarios as S
        from types import SimpleNamespace
        base = S.lane_clear_dist(1.0)
        p = wrapper.HAENuPlanPlanner(variant='hae', heading_extent=True)
        self.assertTrue(p._heading_extent)
        S.EGO_EXTRA = 0.4
        try:
            self.assertAlmostEqual(S.lane_clear_dist(1.0), base + 0.4)
            self.assertTrue(S._in_lane(base + 0.3, 0., 1.0) and not S._in_lane(base + 0.5, 0., 1.0))
            self.assertFalse(S.lateral_overlap(SimpleNamespace(half_w=1.0), S.EGO_HALF_W + 1.2, 0.))     # true geometry only
            beside = S.Obstacle(s0=1., v=16.7, lane0=-2.2)                                                # alongside, inside the buffer
            h = S.build_homotopy(S.Scenario("unit", 0.0, 16.7, [beside], False), 0., 0., S.EGO_LANE, TripleIntegrator(N=40, dt=wrapper.DT_PLAN), ego_l=0.)
            self.assertTrue(np.all(h.s_ub > 1e3))                                                         # still sets no bound
        finally:
            S.EGO_EXTRA = 0.0
        self.assertAlmostEqual(S.lane_clear_dist(1.0), base)
        for bad in ({'heading_extent': 1},):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', **bad)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='ssc', heading_extent=True)

    def test_curve_a_lat_lowers_the_curvature_speed_limit(self):
        limits = {}
        for value in (None, 1.5):
            p = self.planner(curve_a_lat=value)
            p._ref = nr.RefLine(np.column_stack((np.linspace(0., 300., 301), np.zeros(301))), 0., 0.)
            p._kappa = np.full(len(p._ref.s), 1. / 20.)                    # 20 m radius all along
            limits[value] = p._v_curve(0.)
        self.assertAlmostEqual(limits[None], np.sqrt(wrapper.A_LAT_CURVE * 20.), places=6)
        self.assertAlmostEqual(limits[1.5], np.sqrt(1.5 * 20.), places=6)
        for bad in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', curve_a_lat=bad)

    def test_turn_limit_caps_speed_and_acceleration_only_in_or_just_before_a_curve(self):
        p = self.planner(turn_limit=True, comfort_a_max=2.2)
        p._ref = nr.RefLine(np.column_stack((np.linspace(0., 300., 301), np.zeros(301))), 0., 0.)
        p._kappa = np.where((p._ref.s >= 100.) & (p._ref.s <= 130.), 0.06, 0.0)
        self.assertEqual(p._turn_curvature(20.), 0.)                         # straight, curve still 80 m away
        self.assertEqual(p._turn_curvature(90.), 0.06)                       # within 15 m of the curve
        self.assertEqual(p._turn_curvature(115.), 0.06)                      # in the curve
        self.assertEqual(p._turn_curvature(140.), 0.)                        # past the curve
        self.assertIsNone(p._accel_cap([20., 5., 0.], None))
        self.assertEqual(p._accel_cap([115., 5., 0.], None), wrapper.TURN_A_MAX)
        self.assertAlmostEqual(np.sqrt(wrapper.TURN_A_LAT / 0.06), 5.77, places=2)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', turn_limit=True)         # needs a comfort limit
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, turn_limit=1)

    def test_accel_cap_applies_to_the_nominal_qp_only_and_is_restored(self):
        from coupled_planner import set_centripetal
        planner = wrapper._planner_class('hae', {'a_max': 2.2})(TripleIntegrator(N=40, dt=0.2))
        escape_a_max = planner.qp.a_max
        scn = type('S', (), {'accel_cap': lambda self, x, m: 1.0})()
        set_centripetal(planner, scn, np.array([0., 5., 0.]))
        self.assertEqual((planner.qp_comfort.a_max, planner.qp.a_max), (1.0, escape_a_max))
        set_centripetal(planner, type('S', (), {})(), np.array([0., 5., 0.]))
        self.assertEqual((planner.qp_comfort.a_max, planner.qp.a_max), (2.2, escape_a_max))

    def test_shift_heading_needs_lateral_shift(self):
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', shift_heading=True)      # needs lateral_shift
        self.assertTrue(wrapper.HAENuPlanPlanner(variant='hae', lateral_shift=True, shift_heading=True)._shift_heading)

    def test_yaw_ff_predicts_the_yaw_error_from_the_lateral_rate(self):
        half = 0.5 * wrapper.R.EGO_L
        self.assertAlmostEqual(wrapper.heading_extra(10., 0., 1., 0.45), half * np.sin(0.045))
        self.assertAlmostEqual(wrapper.heading_extra(10., 0.2, -0.2, 0.45), half * np.sin(0.2))   # the measured error is a floor
        self.assertAlmostEqual(wrapper.heading_extra(10., -0.1, 3., 0.45), half * np.sin(0.8 * 0.1 + 0.135))
        self.assertAlmostEqual(wrapper.heading_extra(10., 0.1, 3.), wrapper.heading_extra(10., 0.1), places=12)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', yaw_ff=0.45)             # needs a heading margin
        for bad in (0., 2.5, float('nan')):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', heading_extent=True, yaw_ff=bad)
        p = wrapper.HAENuPlanPlanner(variant='hae', heading_extent=True, yaw_ff=0.45)
        self.assertEqual(p._yaw_ff, 0.45)
        q = pickle.loads(pickle.dumps(wrapper.HAENuPlanPlanner(variant='hae', lateral_shift=True, shift_heading=True)))
        self.assertEqual((q._yaw_ff, q._ff_rate), (None, 0.0))      # shift_heading reads _ff_rate without yaw_ff

    def test_curv_ff_predicts_a_signed_yaw_error_from_the_smoothed_curvature_change(self):
        stations = np.arange(0., 200., 1.)
        straight, turn = np.zeros_like(stations), np.where(stations > 50., 0.05, 0.)
        self.assertAlmostEqual(wrapper.curvature_rate(straight, stations, 10., 10.), 0., places=12)
        self.assertAlmostEqual(wrapper.curvature_rate(turn, stations, 10., 0.5), 0., places=12)                 # standing: none
        self.assertAlmostEqual(wrapper.curvature_rate(turn, stations, 10., 10.), 0., places=12)                 # turn not yet within 6 m
        entering = wrapper.curvature_rate(turn, stations, 47., 10.)
        self.assertGreater(entering, 0.)
        self.assertLess(wrapper.curvature_rate(turn, stations, 47., 10.), 0.05 * 10.)          # smoothed: below the step
        self.assertAlmostEqual(wrapper.curvature_rate(-turn, stations, 47., 10.), -entering)
        half = 0.5 * wrapper.R.EGO_L
        lag = 0.4 * entering
        self.assertAlmostEqual(wrapper.heading_extra(10., 0., 0., 0., entering, 0.4), half * np.sin(lag))
        self.assertAlmostEqual(wrapper.heading_extra(10., 0.3, 0., 0., entering, 0.4), half * np.sin(0.3))   # measured floor
        self.assertAlmostEqual(wrapper.heading_extra(10., 0.1, 0., 0., entering), wrapper.heading_extra(10., 0.1), places=12)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', curv_ff=0.4)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', heading_extent=True, curv_ff=3.)
        q = pickle.loads(pickle.dumps(wrapper.HAENuPlanPlanner(variant='hae', heading_extent=True, curv_ff=0.4)))
        self.assertEqual((q._curv_ff, q._curv_rate), (0.4, 0.0))

    def test_inverted_brake_reference_and_its_validation(self):
        self.assertIsNone(wrapper.inverted_brake(0.2, 6., 40, 0.2))              # below INV_V_MIN
        self.assertIsNone(wrapper.inverted_brake(7., 6., 40, 0.2))               # the plain stop already brakes at 0.91 v >= 6
        rows = wrapper.inverted_brake(3., 6., 40, 0.2)
        self.assertEqual(rows.shape, (40, 3))
        k = wrapper.TRACKER_GAIN
        self.assertAlmostEqual(rows[4, 1], 3. - 6. / k, places=6)               # reference speed 1 s ahead: v - decel / gain
        self.assertLess(rows[4, 1], 0.)                                         # a reversing reference below decel / gain
        self.assertAlmostEqual(rows[-1, 1], 0.)                                 # and it is at rest later
        slow = wrapper.inverted_brake(0.8, 6., 40, 0.2)
        self.assertAlmostEqual(slow[4, 1], 0.8 - (0.8 / wrapper.INV_STOP_T) / k, places=6)   # braking limited near standstill
        for bad in (0.5, 11., float('nan')):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', brake_inversion=bad)
        self.assertEqual(pickle.loads(pickle.dumps(wrapper.HAENuPlanPlanner(variant='hae', brake_inversion=6.)))._brake_inversion, 6.)

    def test_inverted_brake_shortens_the_stop_under_nuplans_lqr_tracker(self):
        from nuplan.common.actor_state.state_representation import TimePoint
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
        from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
        from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
        from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
        from nuplan_official.longitudinal_onset import initial_state
        vehicle = get_pacifica_parameters()
        tracker = LQRTracker(q_longitudinal=[10.], r_longitudinal=[1.], q_lateral=[1., 10., 0.], r_lateral=[1.], discretization_time=0.1,
                             tracking_horizon=10, jerk_penalty=1e-4, curvature_rate_penalty=1e-2, stopping_proportional_gain=0.5,
                             stopping_velocity=0.2, vehicle=vehicle)
        model = KinematicBicycleModel(vehicle)

        def stop_distance(inversion):
            p = self.planner(brake_inversion=inversion)
            state = initial_state(3., 0.)
            x0, t_us = state.rear_axle.x, int(state.time_point.time_us)
            for step in range(60):
                if step % 2 == 0:
                    X_lon, X_lat = p._ego_sl(state)
                    lon, lat = p._brake(X_lon, X_lat)
                    trajectory = p._to_trajectory(state, lon, lat, brake_intent='fallback_brake')
                command = tracker.track_trajectory(SimulationIteration(TimePoint(t_us), step), SimulationIteration(TimePoint(t_us + 100_000), step + 1),
                                                   state, trajectory)
                state = model.propagate_state(state, command, TimePoint(100_000))
                t_us += 100_000
            return state.rear_axle.x - x0, state.dynamic_car_state.rear_axle_velocity_2d.x
        plain, inverted = stop_distance(None), stop_distance(6.)
        self.assertLess(inverted[0], 0.8 * plain[0])
        self.assertGreater(inverted[0], 1.0)                      # a real stop, not a jump
        self.assertGreater(inverted[1], -0.4)                     # rolls back by centimetres, not metres
        p = self.planner(brake_inversion=6.)
        state = initial_state(3., 0.)
        lon, lat = p._brake(*p._ego_sl(state))
        poses = p._to_trajectory(state, lon, lat, brake_intent='fallback_brake').get_sampled_trajectory()
        self.assertTrue(all(abs(s.rear_axle.heading) < 1e-6 for s in poses))                      # no heading flip while reversing
        self.assertLess(poses[-1].rear_axle.x, max(s.rear_axle.x for s in poses))                # the reference does reverse
        untouched = p._to_trajectory(state, lon, lat).get_sampled_trajectory()                   # other intents are not changed
        reference = self.planner()._to_trajectory(state, lon, lat).get_sampled_trajectory()
        self.assertTrue(all(abs(a.rear_axle.x - b.rear_axle.x) < 1e-9 for a, b in zip(untouched, reference)))

    def test_heading_extra_ramps_in_with_speed_and_is_symmetric(self):
        full = 0.5 * wrapper.R.EGO_L * np.sin(0.2)
        self.assertEqual(wrapper.heading_extra(0., 0.2), 0.)
        self.assertAlmostEqual(wrapper.heading_extra(wrapper.HEADING_EXTENT_V / 2, 0.2), full / 2)
        self.assertAlmostEqual(wrapper.heading_extra(20., -0.2), full)
        self.assertEqual(wrapper.heading_extra(-1., 0.2), 0.)

    def test_obj_constant_with_per_step_targets_matches_the_scalar_case(self):
        import coupled_planner as coupled
        self.assertAlmostEqual(coupled.obj_constant(40, 5., 4., 7., 0.3), coupled.obj_constant(40, 5., 4., 7., np.full(40, .3)))
        offsets = np.linspace(0., .8, 40)
        self.assertAlmostEqual(coupled.obj_constant(40, 5., 4., 7., offsets), 40 * 5. * 49. + 4. * float(offsets @ offsets))
        self.assertAlmostEqual(coupled.obj_constant(40, 5., 4., np.full(40, 7.), offsets), 40 * 5. * 49. + 4. * float(offsets @ offsets))

    def test_heading_extent_is_reset_even_when_planning_fails(self):
        import scenarios as S
        from types import SimpleNamespace
        p = wrapper.HAENuPlanPlanner(variant='hae', heading_extent=True)
        p._iteration = 1
        p._last_traj = None

        def failing_plan(current_input, ego):
            S.EGO_EXTRA = 0.7
            raise RuntimeError('planner failure')
        p._plan = failing_plan
        current = SimpleNamespace(history=SimpleNamespace(current_state=(object(), None)))
        with self.assertRaises(RuntimeError):
            p.compute_planner_trajectory(current)
        self.assertEqual(S.EGO_EXTRA, 0.0)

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


@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit and tuplan_garage")
class AlignedProfile(unittest.TestCase):
    """Drivable-area road rows, TTC-aware corridor margin and the comfort options."""

    @staticmethod
    def straight_rows(surface, sgn=1.0, x0=10., v0=10.):
        import shapely
        from nuplan_official import map_rows
        shapely.prepare(surface)
        tiles = type('Tiles', (), {'tile': lambda self, key: ((-1e6,) * 2 + (1e6,) * 2, surface)})()
        params = get_pacifica_parameters()
        rows = map_rows.DrivableRows(tiles, length=params.length, width=params.width, rear_to_center=params.rear_axle_to_center)
        ref = nr.RefLine(np.array([[0., 0.], [100., 0.]]), 0., 0.)
        return rows.rows(ref, sgn, np.zeros(len(ref.s)), np.array([x0, v0, 0.]), TripleIntegrator(N=40, dt=0.2))

    def test_free_interval_stops_where_the_padded_footprint_meets_the_curb(self):
        import shapely
        from nuplan_official import map_rows
        surface = shapely.box(-50., -2.0, 400., 5.0)
        shapely.prepare(surface)
        offsets = np.round(np.arange(-4.8, 1.31, .1), 6)
        lo, hi = map_rows.free_intervals(surface, np.array([[10., 0.]]), np.array([[0., 1.]]), np.zeros(1), offsets,
                                         2.5 + .294, 1.1485 + .294)
        self.assertAlmostEqual(float(lo[0]), -0.5)               # -2.0 + 1.4425 = -0.5575, down to the 0.1 grid
        self.assertAlmostEqual(float(hi[0]), 1.3)                # open side: the end of the evaluated grid
        off = map_rows.free_intervals(shapely.box(-50., 3., 400., 5.), np.array([[10., 0.]]), np.array([[0., 1.]]),
                                      np.zeros(1), offsets, 2.5, 1.1)
        self.assertTrue(np.isnan(off[0]).all() and np.isnan(off[1]).all())

    def test_rows_only_tighten_the_fixed_rows_and_mirror_with_the_planner_side(self):
        import shapely
        from coupled_planner import LAT_ROAD_HI, LAT_ROAD_LO
        surface = shapely.box(-100., -2.0, 600., 5.0)
        lo, hi = self.straight_rows(surface, sgn=1.0)
        np.testing.assert_allclose(lo, -0.5)
        np.testing.assert_allclose(hi, LAT_ROAD_HI)              # open side never exceeds the fixed row
        lo, hi = self.straight_rows(surface, sgn=-1.0)           # planner l = -world y
        np.testing.assert_allclose(hi, 0.5)
        np.testing.assert_allclose(lo, -3.5)

    def test_rows_keep_the_fixed_value_where_the_map_ends_or_is_too_narrow(self):
        import shapely
        from coupled_planner import LAT_ROAD_HI, LAT_ROAD_LO
        lo, hi = self.straight_rows(shapely.box(-100., -2.0, 60., 5.0))
        self.assertEqual(lo[0], -0.5)
        self.assertEqual((lo[-1], hi[-1]), (LAT_ROAD_LO, LAT_ROAD_HI))    # reach passes the map's end
        lo, hi = self.straight_rows(shapely.box(-100., -1.4, 600., 1.4))  # narrower than the footprint: nothing free
        np.testing.assert_allclose((lo, hi), (np.full(40, LAT_ROAD_LO), np.full(40, LAT_ROAD_HI)))

    def test_rows_reach_the_qp_and_bound_the_plan(self):
        from coupled_planner import LAT_ROAD_HI, lateral_entry_rows, make_qp, set_centripetal
        model = TripleIntegrator(N=40, dt=0.2)
        lo, hi, _ = lateral_entry_rows(np.array([0., 10., 0., 0.2, 0.5, 0.]), np.full(41, 5.), 8., 0.2, 40,
                                       road=(np.full(40, -.5), np.full(40, LAT_ROAD_HI)))
        np.testing.assert_array_equal(lo, np.full(40, -.5))
        qp = make_qp(model)
        entry, free = np.array([0., 10., 0., 0., 0., 0.]), np.full(model.N, 400.)
        fixed, status, _ = qp.solve(entry, -free, free, -3.5, 10.)
        self.assertLess(fixed[3].min(), -1., status)
        planner = type('P', (), {'m': model, 'qp': qp})()
        set_centripetal(planner, type('S', (), {'road_rows': lambda self, x, m: (np.full(m.N, -.5), np.full(m.N, 1.))})(),
                        entry[:3])
        states, status, _ = qp.solve(entry, -free, free, -3.5, 10.)
        self.assertGreater(states[3].min(), -.5 - 5e-3, status)
        set_centripetal(planner, type('S', (), {})(), entry[:3])          # a scenario without rows restores the fixed ones
        self.assertIsNone(qp.road_rows)

    def test_ttc_margin_follows_closing_speed_and_never_blocks_a_comfortable_stop(self):
        import scenarios
        model = TripleIntegrator(N=40, dt=0.2)

        def bound(ego_v, lead_v, tau, s0=30.):
            scn = scenarios.Scenario('t', 0., ego_v, [scenarios.Obstacle(s0=s0, v=lead_v, lane0=0.)])
            scn.ttc_tau = tau
            return scenarios.build_homotopy(scn, 0., 0., 0., model, current_lane=0.).s_ub

        plain, closing = bound(10., 0., None), bound(10., 0., 1.)
        np.testing.assert_allclose(plain, bound(10., 0., 0.))             # tau 0 / None keep the fixed margin
        stop = scenarios.comfort_stop_station(0., 10., model.dt, model.N)
        self.assertTrue(np.all(closing <= plain + 1e-12) and np.all(closing >= np.minimum(plain, stop) - 1e-9))
        self.assertLess(closing[0], plain[0] - 1.)
        self.assertTrue(np.any(closing < plain - 1.))
        np.testing.assert_allclose(bound(10., 10., 1.), bound(10., 10., 0.))   # no closing speed, no extra margin
        np.testing.assert_allclose(bound(0., 0., 1.), bound(0., 0., 0.))       # standing ego
        line = scenarios.Scenario('t', 0., 10., [type('Line', (), {'all_lanes': True, 'state': lambda self, t: (30., 0., 0.)})()])
        line.ttc_tau = 1.
        base = scenarios.build_homotopy(line, 0., 0., 0., model, current_lane=0.).s_ub
        line.ttc_tau = 0.
        np.testing.assert_allclose(base, scenarios.build_homotopy(line, 0., 0., 0., model, current_lane=0.).s_ub)

    def test_comfort_stop_station_is_monotone_and_stops(self):
        import scenarios
        station = scenarios.comfort_stop_station(5., 12., 0.2, 40)
        self.assertTrue(np.all(np.diff(station) >= -1e-12))
        self.assertAlmostEqual(station[-1], 5. + 12. * scenarios.TTC_STOP_LAG + 12. ** 2 / (2 * scenarios.TTC_STOP_DECEL))
        np.testing.assert_allclose(scenarios.comfort_stop_station(5., 0., 0.2, 3), 5.)

    def test_front_time_gap_follows_the_ego_speed_and_never_blocks_a_comfortable_stop(self):
        import scenarios
        model = TripleIntegrator(N=40, dt=0.2)

        def bound(ego_v, lead_v, tau, s0=40.):
            scn = scenarios.Scenario('t', 0., ego_v, [scenarios.Obstacle(s0=s0, v=lead_v, lane0=0.)])
            scn.front_tau = tau
            return scenarios.build_homotopy(scn, 0., 0., 0., model, current_lane=0.).s_ub

        plain, gap = bound(10., 10., None), bound(10., 10., 1.)
        np.testing.assert_allclose(plain, bound(10., 10., 0.))
        np.testing.assert_allclose(gap, plain - 10., atol=1e-9)           # a same-speed leader still gets tau * v
        self.assertTrue(np.all(bound(10., 0., 3.) >= np.minimum(bound(10., 0., None), scenarios.comfort_stop_station(0., 10., model.dt, model.N)) - 1e-9))
        np.testing.assert_allclose(bound(0., 0., 1.), bound(0., 0., None))   # standing ego
        line = scenarios.Scenario('t', 0., 10., [type('Line', (), {'all_lanes': True, 'state': lambda self, t: (30., 0., 0.)})()])
        base = scenarios.build_homotopy(line, 0., 0., 0., model, current_lane=0.).s_ub
        line.front_tau = 1.
        np.testing.assert_allclose(base, scenarios.build_homotopy(line, 0., 0., 0., model, current_lane=0.).s_ub)

    def test_cutin_relax_keeps_the_current_gap_of_a_vehicle_that_is_not_closing(self):
        import scenarios
        model = TripleIntegrator(N=40, dt=0.2)

        def bound(ego_v, lead_v, gap, relax):
            scn = scenarios.Scenario('t', 0., ego_v, [scenarios.Obstacle(s0=gap, v=lead_v, lane0=0.)])
            scn.cutin_relax = relax
            return scenarios.build_homotopy(scn, 0., 0., 0., model, current_lane=0.).s_ub

        buffer = 0.5
        coast = 10. * model.dt * np.arange(1, model.N + 1)              # the ego keeps its speed
        plain, relaxed = bound(10., 12., 5.5, None), bound(10., 12., 5.5, buffer)
        self.assertLess(plain[0], coast[0])                             # a faster cut-in at 5.5 m forced the ego to brake
        self.assertTrue(np.all(relaxed >= coast - 1e-9))                # relaxed: coasting is inside the corridor
        np.testing.assert_allclose(relaxed - plain, scenarios.LON_MARGIN - 5.5, atol=1e-9)   # the margin shrank to the gap
        np.testing.assert_allclose(bound(10., 10., 5.5, buffer), coast, atol=1e-9)           # equal speed: the gap is kept
        np.testing.assert_allclose(bound(10., 12., 20., buffer), bound(10., 12., 20., None))  # far enough: unchanged
        np.testing.assert_allclose(bound(10., 8., 5.5, buffer), bound(10., 8., 5.5, None))    # slower, closing: unchanged
        close = bound(10., 12., 3., buffer)                              # nearer than contact + buffer: floor applies
        self.assertAlmostEqual(close[0], 3. + 12. * model.dt - (scenarios.LON_HALF + buffer))
        scn = scenarios.Scenario('t', 0., 10., [scenarios.Obstacle(s0=5.5, v=12., lane0=0.)])   # no cutin_relax set
        np.testing.assert_allclose(scenarios.build_homotopy(scn, 0., 0., 0., model, current_lane=0.).s_ub, plain)

    def test_rear_time_gap_follows_the_closing_speed_of_a_follower(self):
        import scenarios
        model = TripleIntegrator(N=40, dt=0.2)

        def lower(ego_v, follower_v, tau):
            scn = scenarios.Scenario('t', 0., ego_v, [scenarios.Obstacle(s0=-40., v=follower_v, lane0=0.)])
            scn.rear_tau = tau
            return scenarios.build_homotopy(scn, 0., 0., 0., model, current_lane=0.).s_lb

        plain = lower(10., 15., None)
        np.testing.assert_allclose(lower(10., 15., 1.), plain + 5., atol=1e-9)     # 1 s of the 5 m/s it closes
        np.testing.assert_allclose(lower(10., 8., 1.), lower(10., 8., None))       # a slower follower gets no extra margin
        np.testing.assert_allclose(lower(10., 15., 0.), plain)

    def test_lateral_safe_rows_keep_the_free_space_on_both_sides_and_only_for_obstacles_passed(self):
        import scenarios
        model = TripleIntegrator(N=40, dt=0.2)
        base = (np.full(model.N, -5.), np.full(model.N, 5.))
        need = scenarios.EGO_HALF_W + scenarios.OBS_HALF_W

        def rows(obstacles, v=0., d=.5, ego_l=0., start=base):
            scn = scenarios.Scenario('t', 0., v, obstacles)
            return scenarios.lateral_safe_rows(scn, 0., 0., ego_l, v, model, start, d)

        lo, hi = rows([scenarios.Obstacle(s0=0., v=0., lane0=3.5)])               # beside on the left
        np.testing.assert_allclose(hi, 3.5 - need - .5)
        np.testing.assert_allclose(lo, base[0])
        lo, hi = rows([scenarios.Obstacle(s0=0., v=0., lane0=-3.5)])              # beside on the right
        np.testing.assert_allclose(lo, -3.5 + need + .5)
        np.testing.assert_allclose(hi, base[1])
        lo, hi = rows([scenarios.Obstacle(s0=0., v=0., lane0=3.5)], start=(np.full(model.N, -5.), np.full(model.N, 0.2)))
        np.testing.assert_allclose(hi, 0.2)                                      # never looser than the rows it starts from
        for in_the_way in (scenarios.Obstacle(s0=0., v=0., lane0=0.5), scenarios.Obstacle(s0=30., v=0., lane0=3.5)):
            np.testing.assert_allclose(rows([in_the_way]), base)                  # overlapping ego / not alongside: no row
        line = type('Line', (), {'all_lanes': True, 'state': lambda self, t: (0., 3.5, 0.)})()
        np.testing.assert_allclose(rows([line]), base)
        lo, hi = rows([scenarios.Obstacle(s0=20., v=0., lane0=3.5)], v=10.)       # reached at about 2 s: only those steps
        self.assertTrue(np.all(hi[:3] == 5.) and np.all(hi[9:12] < 5.) and np.all(hi[-3:] == 5.))
        lo, hi = rows([scenarios.Obstacle(s0=0., v=0., lane0=3.), scenarios.Obstacle(s0=0., v=0., lane0=-3.)], d=1.)
        np.testing.assert_allclose((lo, hi), (np.full(model.N, -.1), np.full(model.N, .1)))   # squeezed: a narrow corridor in the middle
        wider = rows([scenarios.Obstacle(s0=0., v=0., lane0=3.5)], d=1.)[1][0]
        self.assertLess(wider, rows([scenarios.Obstacle(s0=0., v=0., lane0=3.5)], d=0.)[1][0])   # more distance, less room

    def test_lateral_safe_rows_reach_the_nominal_qp_only(self):
        from coupled_planner import LAT_ROAD_HI, LAT_ROAD_LO, set_centripetal
        planner = wrapper._planner_class('hae', {'a_max': 2.2})(TripleIntegrator(N=40, dt=0.2))
        rows = (np.full(40, -.5), np.full(40, .8))
        seen = []
        scn = type('S', (), {'safe_rows': lambda self, x, m, base: seen.append(base) or rows})()
        set_centripetal(planner, scn, np.array([0., 5., 0.]))
        self.assertIs(planner.qp_comfort.road_rows, rows)
        self.assertIsNone(planner.qp.road_rows)                                    # the escape QP keeps its own rows
        np.testing.assert_allclose(seen[0], (np.full(40, LAT_ROAD_LO), np.full(40, LAT_ROAD_HI)))   # the fixed rows are the start
        set_centripetal(planner, type('S', (), {})(), np.array([0., 5., 0.]))
        self.assertIsNone(planner.qp_comfort.road_rows)

    def test_lateral_speed_weight_damps_the_swing_back_to_the_target(self):
        from coupled_planner import make_qp
        model = TripleIntegrator(N=40, dt=0.2)
        entry, free = np.array([0., 10., 0., 0.3, -1.5, 0.]), np.full(model.N, 400.)
        plain = make_qp(model)
        damped = make_qp(model, w_ld=2.)
        self.assertEqual(damped.Pd[4], 0.)                                     # the entry state itself carries no cost
        self.assertEqual(damped.Pd[6 * 1 + 4], 4.)                             # 2 w_ld on the lateral speed of step 1
        self.assertEqual(plain.Pd[6 * 1 + 4], 0.)
        free_states, status, _ = plain.solve(entry, -free, free, 0., 10.)
        damped_states, status_d, _ = damped.solve(entry, -free, free, 0., 10.)
        self.assertEqual((status, status_d), ('optimal', 'optimal'))
        self.assertLess(np.sum(damped_states[4, 1:] ** 2), np.sum(free_states[4, 1:] ** 2) - 1e-3)      # less lateral motion
        self.assertGreater(damped_states[3].min(), free_states[3].min() - 1e-9)            # and a smaller overshoot

    def test_rows_yaw_widens_the_margin_of_the_drivable_rows_and_neighbour_band_is_checked(self):
        import shapely
        from nuplan_official import map_rows
        surface = shapely.box(-100., -2.0, 600., 5.0)
        shapely.prepare(surface)
        tiles = type('Tiles', (), {'tile': lambda self, key: ((-1e6,) * 2 + (1e6,) * 2, surface)})()
        params = get_pacifica_parameters()
        geometry = dict(length=params.length, width=params.width, rear_to_center=params.rear_axle_to_center)
        ref = nr.RefLine(np.array([[0., 0.], [100., 0.]]), 0., 0.)

        def lower(**kw):
            rows = map_rows.DrivableRows(tiles, **geometry, **kw)
            return rows.rows(ref, 1.0, np.zeros(len(ref.s)), np.array([10., 10., 0.]), TripleIntegrator(N=40, dt=0.2))[0][0]

        yawed = lower(margin=map_rows.BODY_MARGIN + 0.5 * params.length * np.sin(0.17))
        self.assertGreater(yawed, lower() + 0.2)                                   # the footprint must clear the curb for 10 degrees of yaw
        self.assertTrue(wrapper.neighbour_in_band([3.4, 3.6, 3.5], +1, 0.5))
        self.assertTrue(wrapper.neighbour_in_band([-3.2], -1, 0.5))
        self.assertFalse(wrapper.neighbour_in_band([-3.5], +1, 0.5))               # wrong side
        self.assertFalse(wrapper.neighbour_in_band([2.7, 2.8], +1, 0.5))           # a narrow lane the planner does not model
        self.assertFalse(wrapper.neighbour_in_band([], +1, 0.5))

    def test_async_comfort_uses_the_comfort_qp_for_the_nominal_solve_only(self):
        import scenarios
        from planner_variants import PlannerVariant
        model = TripleIntegrator(N=40, dt=0.2)
        cls = wrapper._planner_class('async_hae', {'a_max': 2.2, 'a_min': -3.8})
        self.assertIsInstance(wrapper.HAENuPlanPlanner(variant='async_hae', comfort_a_max=2.2, turn_limit=True), wrapper.HAENuPlanPlanner)
        planner = cls(model)
        self.assertEqual((planner.qp_comfort.a_max, planner.qp.a_max, planner.NOMINAL_AMIN), (2.2, 3.0, -3.8))
        self.assertEqual(type(planner._oracle).__name__, 'CoupledSingleStageHAEComfort')       # the oracle plans with the comfort stack
        self.assertEqual(planner._oracle.qp_comfort.a_max, 2.2)
        scn = scenarios.Scenario('t', 0., 10., [], desired_speed=12.)
        solved = planner._fast_solve(scn, np.array([0., 10., 0.]), 0., np.array([0., 10., 0., 0., 0., 0.]), 0, 12.)[0]
        self.assertIsNotNone(solved)
        self.assertTrue(np.isfinite(planner.qp_comfort.obj_val) and not np.isfinite(planner.qp.obj_val))   # mode 0 used the comfort QP
        self.assertLessEqual(solved[2].max(), 2.2 + 1e-6)
        planner._fast_solve(scn, np.array([0., 10., 0.]), 0., np.array([0., 10., 0., 0., 0., 0.]), 3, 12.)
        self.assertTrue(np.isfinite(planner.qp.obj_val))                                         # the emergency solve used the full QP
        self.assertIs(PlannerVariant.HAE_ASYNC.planner_class(), type(planner).__mro__[1])

    def test_lateral_dynamics_options_validate(self):
        p = wrapper.HAENuPlanPlanner(variant='hae', comfort_w_ld=1., drivable_rows=True, rows_yaw=.17, adjacent_tol=.5)
        self.assertEqual((p._qp_limits, p._rows_yaw, p._adjacent_tol), ({'w_ld': 1.}, .17, .5))
        for kw in ({'comfort_w_ld': 0.}, {'adjacent_tol': -1.}, {'rows_yaw': float('nan')}):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', drivable_rows=True, **kw)
        for kw in ({'rows_yaw': .17}, {'drivable_rows': True, 'rows_yaw': .9}):          # needs the rows, at most 0.6 rad
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', **kw)
        for variant in ('ssc',):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, adjacent_tol=.5)
        nominal = wrapper._planner_class('hae', {'w_ld': 1.})(TripleIntegrator(N=40, dt=0.2))
        self.assertEqual(nominal.qp_comfort.Pd[6 * 1 + 4], 2.)
        self.assertEqual(nominal.qp.Pd[6 * 1 + 4], 0.)                                   # the escape QP is unchanged

    def test_cutin_anticipate_lifts_off_for_a_neighbouring_lane_vehicle_that_may_cut_in(self):
        import scenarios
        p = wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5, cutin_coast=True, cutin_anticipate=12.)
        self.assertEqual(p.__getstate__()['_cutin_anticipate'], 12.)

        class Neighbour:                                                  # constant-velocity vehicle with a lateral drift
            half_w = 1.0

            def __init__(self, gap, speed, lane, drift, dpsi):
                self.gap, self.speed, self.lane, self.drift, self.dpsi = gap, speed, lane, drift, dpsi

            def state(self, t):
                return self.gap + self.speed * t, self.lane + self.drift * t, self.speed

        def cap(gap, lead_v=8., lane=-3.5, dpsi=np.radians(20.), drift=1.5, ego_v=10.):
            scn = scenarios.Scenario('t', 0., ego_v, [Neighbour(gap, lead_v, lane, drift, dpsi)])
            return p._accel_cap([0., ego_v, 0.], None, scn, 0., 0.)

        self.assertEqual(cap(10.), wrapper.COAST_A_MAX)                                   # 20 deg towards the ego lane, 10 m ahead: lift off
        self.assertEqual(cap(10., lead_v=12.), wrapper.COAST_A_MAX)
        self.assertEqual(cap(10., dpsi=np.radians(80.)), wrapper.COAST_A_MAX)
        self.assertIsNone(cap(10., dpsi=np.radians(5.)))                 # a few degrees are lane noise, not a cut-in
        self.assertIsNone(cap(10., dpsi=0.))
        self.assertIsNone(cap(10., drift=-1.5))                          # steering away from the ego lane
        self.assertIsNone(cap(14.))                                      # beyond the window
        self.assertIsNone(cap(-3.))                                      # behind the ego
        self.assertIsNone(cap(10., dpsi=np.radians(100.)))               # oncoming or crossing
        self.assertIsNone(cap(10., lead_v=0.5))                          # parked or walking
        self.assertIsNone(cap(10., lane=-9.))                            # two lanes away
        plain = wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5, cutin_coast=True)
        scn = scenarios.Scenario('t', 0., 10., [Neighbour(10., 8., -3.5, 1.5, np.radians(20.))])
        self.assertIsNone(plain._accel_cap([0., 10., 0.], None, scn, 0., 0.))
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5, cutin_anticipate=12.)   # needs coast

    def test_cutin_gain_shrinks_the_margin_in_proportion_to_the_relative_speed(self):
        import scenarios
        model = TripleIntegrator(N=40, dt=0.2)

        def first_bound(lead_v, gain, gap=8., ego_v=10.):
            scn = scenarios.Scenario('t', 0., ego_v, [scenarios.Obstacle(s0=gap, v=lead_v, lane0=0.)])
            scn.cutin_relax, scn.cutin_gain = 0.5, gain
            return scenarios.build_homotopy(scn, 0., 0., 0., model, current_lane=0.).s_ub[0]

        step = lambda lead_v: lead_v * model.dt
        floor = scenarios.LON_HALF + 0.5
        self.assertAlmostEqual(first_bound(11., 1.), 8. + step(11.) - (scenarios.LON_MARGIN - 1. * 1.))   # 1 m/s faster, 1 s
        self.assertAlmostEqual(first_bound(10.5, 1.), 8. + step(10.5) - (scenarios.LON_MARGIN - .5))     # proportional
        self.assertAlmostEqual(first_bound(12., 1.), 8. + step(12.) - floor)                              # 2 m/s: already at the floor
        self.assertAlmostEqual(first_bound(20., 1.), 8. + step(20.) - floor)                              # clamped at contact + buffer
        self.assertAlmostEqual(first_bound(9., 1.), 8. + step(9.) - scenarios.LON_MARGIN)                 # closing: unchanged
        self.assertAlmostEqual(first_bound(11., 1.), first_bound(11., 1., gap=8.))
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_gain=1.)                    # needs cutin_relax
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5, cutin_gain=6.)

    def test_lift_off_cap_solves_in_the_exact_backstop(self):
        # a zero bound made the tightened acceleration row negative: "Parameter value must be nonnegative"
        import coupled_planner
        qp = coupled_planner.CoupledQP(TripleIntegrator(N=40, dt=0.2))
        qp.a_max = wrapper.COAST_A_MAX
        states, status, _ = qp.solve(np.array([0., 10., 0.5, 0., 0., 0.]), np.full(40, -1e4), np.full(40, 1e4), 0., 10.,
                                     exact_only=True)
        self.assertIsNotNone(states)
        self.assertTrue(np.all(states[2] <= wrapper.COAST_A_MAX + 1e-6) or states[2, 0] > wrapper.COAST_A_MAX)

    def test_cutin_coast_caps_acceleration_only_while_a_faster_leader_is_inside_the_margin(self):
        import scenarios
        p = wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5, cutin_coast=True)
        self.assertTrue(p.__getstate__()['_cutin_coast'])

        def cap(gap, lead_v, ego_v=10., lane=0.):
            scn = scenarios.Scenario('t', 0., ego_v, [scenarios.Obstacle(s0=gap, v=lead_v, lane0=lane)])
            return p._accel_cap([0., ego_v, 0.], None, scn, 0., 0.)

        self.assertEqual(cap(5.5, 12.), wrapper.COAST_A_MAX)                              # faster and inside the margin: lift off
        self.assertEqual(cap(5.5, 10.), wrapper.COAST_A_MAX)                              # equal speed counts as not closing
        self.assertIsNone(cap(5.5, 8.))                                  # closing: the ordinary corridor decides
        self.assertIsNone(cap(scenarios.LON_MARGIN + 1., 12.))           # already beyond the margin
        self.assertIsNone(cap(5.5, 12., lane=3.5))                       # another lane
        self.assertIsNone(wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5)._accel_cap(
            [0., 10., 0.], None, scenarios.Scenario('t', 0., 10., [scenarios.Obstacle(s0=5.5, v=12., lane0=0.)]), 0., 0.))
        for kw in ({'cutin_coast': True}, {'cutin_relax': .5, 'cutin_coast': 1}):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, **kw)

    def test_cutin_relax_validates_and_is_kept_when_pickled(self):
        p = wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=.5)
        self.assertEqual(p._cutin_relax, .5)
        self.assertEqual(p.__getstate__()['_cutin_relax'], .5)
        self.assertIsNone(wrapper.HAENuPlanPlanner(variant='hae')._cutin_relax)
        for value in (0., -1., 3.5, float('nan')):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, cutin_relax=value)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='ssc', cutin_relax=.5)

    def test_safe_distance_options_validate_and_reach_the_scenario(self):
        p = wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, front_tau=1., rear_tau=.5, lat_gap=.3, lat_tau=.02)
        self.assertEqual((p._front_tau, p._rear_tau, p._lat_gap, p._lat_tau), (1., .5, .3, .02))
        self.assertEqual(wrapper.HAENuPlanPlanner(variant='hae')._front_tau, None)
        for kw in ({'front_tau': 0.}, {'rear_tau': -1.}, {'lat_gap': float('nan')}, {'lat_tau': float('inf')}):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', comfort_a_max=2.2, **kw)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(variant='hae', lat_gap=.3)                    # the rows bound the comfort QP
        for variant in ('ssc',):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, front_tau=1.)
        self.assertEqual(p.__getstate__()['_lat_gap'], .3)

    def test_options_validate_and_reach_the_planner(self):
        p = wrapper.HAENuPlanPlanner(variant='hae', comfort_w_j=.6, yaw_rate_max=.85, drivable_rows=True, ttc_tau=1.)
        self.assertEqual((p._qp_limits, p._yaw_rate_max, p._drivable_rows, p._ttc_tau), ({'w_j': .6}, .85, True, 1.))
        for kw in ({'ttc_tau': 0.}, {'yaw_rate_max': -1.}, {'comfort_w_j': float('nan')}, {'drivable_rows': 1}, {'lateral_shift': 1},
                   {'shift_tracking': -.1}, {'shift_tracking': float('nan')}):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant='hae', **kw)
        for variant in ('ssc',):
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, drivable_rows=True)
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, ttc_tau=1.)
            with self.assertRaises(ValueError):
                wrapper.HAENuPlanPlanner(variant=variant, lateral_shift=True)
        base = wrapper.HAENuPlanPlanner(variant='hae')
        self.assertEqual((base._qp_limits, base._yaw_rate_max, base._drivable_rows, base._ttc_tau), ({}, None, False, None))
        nominal = wrapper._planner_class('hae', {'w_j': .6})(TripleIntegrator(N=40, dt=0.2))
        self.assertEqual(nominal.qp_comfort.Pd[6 * 41], 1.2)              # 2 w_j on the first jerk
        self.assertEqual(nominal.qp.Pd[6 * 41], .2)                       # the escape QP keeps the default weight

    @staticmethod
    def shift_offsets(surface, sgn=1.0, extra=0.0):
        import shapely
        from nuplan_official import map_rows
        shapely.prepare(surface)
        tiles = type('Tiles', (), {'tile': lambda self, key: ((-1e6,) * 2 + (1e6,) * 2, surface)})()
        params = get_pacifica_parameters()
        shift = map_rows.LateralShift(tiles, length=params.length, width=params.width, rear_to_center=params.rear_axle_to_center)
        ref = nr.RefLine(np.array([[0., 0.], [100., 0.]]), 0., 0.)
        return shift.offsets_for(ref, sgn, np.zeros(len(ref.s)), np.array([10., 10., 0.]), TripleIntegrator(N=40, dt=0.2), extra=extra)

    def test_shift_heading_margin_moves_the_target_further_from_a_close_boundary_near_the_ego_only(self):
        import shapely
        surface = shapely.box(-100., -1.5, 600., 5.0)                        # right edge 1.5 m from the lane centre line
        plain = self.shift_offsets(surface)
        wide = self.shift_offsets(surface, extra=0.4)
        self.assertTrue(np.all(wide >= plain - 1e-9) and wide.max() > plain.max() + 0.05)
        self.assertAlmostEqual(wide[-1], plain[-1])                          # beyond the zone the margin is not applied

    def test_shift_keeps_the_heading_margin_when_only_the_tracking_allowance_cannot_fit(self):
        import shapely
        surface = shapely.box(-100., -0.6, 600., 5.0)             # the tracking allowance does not fit within 1 m, the body does
        plain, wide = self.shift_offsets(surface), self.shift_offsets(surface, extra=0.1)
        self.assertAlmostEqual(plain[0], 0.9)                      # body margin alone
        self.assertAlmostEqual(wide[0], 1.0)                       # body + heading margin, tracking dropped first
        self.assertAlmostEqual(wide[-1], plain[-1])                # beyond the zone the margin is not applied

    def test_the_heading_margin_of_the_fallback_level_is_capped(self):
        import shapely
        surface = shapely.box(-100., -0.9, 600., 5.0)              # body + tracking + 0.5 m does not fit within 1 m
        capped = self.shift_offsets(surface, extra=0.5)
        np.testing.assert_allclose(capped[0], self.shift_offsets(surface, extra=0.3)[0])
        self.assertAlmostEqual(capped[0], 0.9)                     # an uncapped 0.5 m would need 1.0

    def test_lateral_shift_moves_away_from_a_close_boundary_only(self):
        import shapely
        np.testing.assert_allclose(self.shift_offsets(shapely.box(-100., -3.0, 600., 5.0)), 0.0)        # room on both sides
        right_close = self.shift_offsets(shapely.box(-100., -1.5, 600., 5.0))
        np.testing.assert_allclose(right_close, 0.2, atol=1e-9)           # half width 1.69 incl. margins: centre >= -1.5 + 1.69
        np.testing.assert_allclose(self.shift_offsets(shapely.box(-100., -1.5, 600., 5.0), sgn=-1.0), -0.2, atol=1e-9)
        np.testing.assert_allclose(self.shift_offsets(shapely.box(-100., -0.5, 600., 5.0)), 1.0)       # only the body margin fits: 1.0 m
        self.assertTrue(np.all(self.shift_offsets(shapely.box(-100., -0.2, 600., 5.0)) == 0.))          # nothing within 1 m fits: no shift
        self.assertTrue(np.all(self.shift_offsets(shapely.box(-100., 3., 600., 5.)) == 0.))            # reference off the map: no shift

    def test_target_offsets_move_only_the_own_lane_target_and_keep_the_objective_consistent(self):
        from coupled_planner import lateral_targets, make_qp, obj_constant
        model = TripleIntegrator(N=40, dt=0.2)
        np.testing.assert_array_equal(lateral_targets(0., None, 40), np.zeros(40))
        np.testing.assert_array_equal(lateral_targets(-3.5, np.full(40, .5), 40), np.full(40, -3.5))   # lane-change target untouched
        np.testing.assert_array_equal(lateral_targets(0., np.full(40, .5), 40), np.full(40, .5))
        self.assertEqual(obj_constant(2, 3., 4., 5., np.array([-2., -2.])), obj_constant(2, 3., 4., 5., -2.))
        qp = make_qp(model)
        entry, free = np.array([0., 10., 0., 0., 0., 0.]), np.full(model.N, 400.)
        plain, status, _ = qp.solve(entry, -free, free, 0., 10.)
        qp.target_offsets = np.full(model.N, .5)
        shifted, status, _ = qp.solve(entry, -free, free, 0., 10.)
        self.assertGreater(shifted[3, -1], .4, status)
        self.assertLess(abs(plain[3, -1]), 1e-3)
        qp.target_offsets = None
        again, _, _ = qp.solve(entry, -free, free, 0., 10.)
        np.testing.assert_allclose(again, plain, atol=1e-6)

    def test_yaw_rate_cap_lowers_the_curve_speed_limit_only_when_set(self):
        for cap, expected in ((None, np.sqrt(wrapper.A_LAT_CURVE / .2)), (.5, .5 / .2)):
            p = wrapper.HAENuPlanPlanner(variant='hae', yaw_rate_max=cap)
            p._ref = type('Ref', (), {'s': np.arange(0., 100., 1.)})()
            p._kappa = np.full(100, .2)
            self.assertAlmostEqual(p._v_curve(0.), expected)



@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit and tuplan_garage")
class StitchBlend(unittest.TestCase):
    def test_stitched_lateral_speed_blends_the_measured_one_only_when_asked(self):
        plan_lon = np.array([[2.0, 10.0, 0.1]] * 3)
        plan_lat = np.array([[0.3, 0.2, 0.0]] * 3)
        X_lon, X_lat = np.array([2.1, 10.2, 0.0]), np.array([0.35, -0.4, 0.05])
        results = []
        for blend in (None, 0.5, 1.0):
            p = wrapper.HAENuPlanPlanner(stitch_blend=blend)
            p._prev_plan = (0.0, plan_lon, plan_lat)
            lon, lat, stitched = p._stitch(wrapper.DT_PLAN, X_lon.copy(), X_lat.copy())
            self.assertTrue(stitched)
            self.assertEqual((lon[0], lat[0]), (X_lon[0], X_lat[0]))           # positions are measured
            results.append(lat[1])
        np.testing.assert_allclose(results, [0.2, -0.1, -0.4])
        self.assertEqual(pickle.loads(pickle.dumps(wrapper.HAENuPlanPlanner(stitch_blend=0.5)))._stitch_blend, 0.5)
        with self.assertRaises(ValueError):
            wrapper.HAENuPlanPlanner(stitch_blend=1.5)


@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit and tuplan_garage")
class HybridPlanner(unittest.TestCase):
    def test_hae_replaces_pdm_only_when_it_removes_a_problem(self):
        from nuplan_official.hybrid_planner import prefer_hae
        hard, ttc = np.array([1., 0., 1., 1.]), np.array([1., 1., 0., 1.])
        self.assertFalse(prefer_hae(hard, ttc, pdm_best=0, hae=3))          # equal: PDM-Closed keeps it
        self.assertTrue(prefer_hae(hard, ttc, pdm_best=1, hae=3))           # PDM's best fails a multiplier
        self.assertTrue(prefer_hae(hard, ttc, pdm_best=2, hae=3))           # PDM's best has a TTC infraction
        self.assertFalse(prefer_hae(np.array([1., .5]), np.array([1., 1.]), pdm_best=0, hae=1))

    def test_switch_rule_defaults_to_prefer_hae_and_damps_with_persistence_and_commit(self):
        from nuplan_official.hybrid_planner import hae_switch, prefer_hae
        better = (np.array([1., 0., 1.]), np.array([1., 1., 1.]))            # proposal 1 (PDM best) fails a multiplier
        equal = (np.array([1., 1., 1.]), np.array([1., 1., 1.]))
        worse = (np.array([1., 1., 0.]), np.array([1., 1., 1.]))
        for hard, ttc in (better, equal, worse):
            use, streak = hae_switch(hard, ttc, 1, 2, 0, False)
            self.assertEqual(use, prefer_hae(hard, ttc, 1, 2))
        use, streak = hae_switch(*better, 1, 2, 0, False, persistence=2)     # first strictly better cycle: not yet
        self.assertEqual((use, streak), (False, 1))
        use, streak = hae_switch(*better, 1, 2, streak, False, persistence=2)
        self.assertEqual((use, streak), (True, 2))
        use, streak = hae_switch(*equal, 1, 2, streak, False, persistence=2)  # not better: the streak restarts
        self.assertEqual((use, streak), (False, 0))
        # without commit a followed HAE-Sync trajectory drops out as soon as it is merely equal; with commit it stays
        self.assertFalse(hae_switch(*equal, 1, 2, 2, True, persistence=2)[0])
        self.assertTrue(hae_switch(*equal, 1, 2, 2, True, persistence=2, commit=True)[0])
        self.assertFalse(hae_switch(*worse, 1, 2, 2, True, persistence=2, commit=True)[0])   # released when worse
        self.assertEqual(hae_switch(*worse, 1, 2, 2, True, persistence=2, commit=True)[1], 0)

    def test_trajectory_state_array_matches_direct_sampling(self):
        from nuplan.common.actor_state.state_representation import TimePoint
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from tuplan_garage.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
        from nuplan_official.hybrid_planner import trajectory_state_array
        p = wrapper.HAENuPlanPlanner()
        p._model = TripleIntegrator(N=40, dt=wrapper.DT_PLAN)
        p._ref = nr.RefLine(np.array([[0., 0.], [400., 0.]]), 0., 0.)
        p._kappa = np.zeros(len(p._ref.s))
        p._sgn = 1.0
        t = wrapper.DT_PLAN * np.arange(1, 41)
        lon = np.column_stack([10. * t, np.full(40, 10.), np.zeros(40)])
        shape = np.clip(t / 4., 0., 1.)
        lat = np.column_stack([3. * (3 * shape**2 - 2 * shape**3), 3. * 6 * shape * (1 - shape) / 4. * (t < 4.), np.zeros(40)])
        start = ego(v=10.)
        trajectory = p._to_trajectory(start, lon, lat)
        sampling = TrajectorySampling(num_poses=80, interval_length=0.1)
        fast = trajectory_state_array(start, trajectory, sampling)
        end = trajectory.end_time.time_us
        direct = ego_states_to_state_array([start] + [trajectory.get_state_at_time(TimePoint(min(start.time_point.time_us + k * 100000, end)))
                                                      for k in range(1, 81)])
        self.assertEqual(fast.shape, (81, direct.shape[1]))
        np.testing.assert_allclose(fast, direct, atol=1e-6)

    def test_config_holds_the_hae_planner_settings(self):
        import yaml
        config = Path(wrapper.__file__).parent / 'config/simulation/planner'
        tuned = yaml.safe_load((config / 'hae_planner.yaml').read_text())['hae_planner']
        hybrid = yaml.safe_load((config / 'hybrid_pdm_hae_planner.yaml').read_text())['hybrid_pdm_hae_planner']
        self.assertEqual(hybrid['hae'], {k: v for k, v in tuned.items() if not k.startswith('_')})
        self.assertEqual(hybrid['_target_'], 'nuplan_official.hybrid_planner.HybridPDMHAEPlanner')
        self.assertEqual(hybrid['lateral_offsets'], [-1.0, 1.0])            # PDM-Closed's own settings, unchanged


@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit and tuplan_garage")
class GapBreakdown(unittest.TestCase):
    def frame(self, override=None):
        import pandas as pd
        from nuplan_official import gap_breakdown as G
        row = {m: 1.0 for m in G.MULTIPLIERS + list(G.WEIGHTS)}
        rows = [dict(row, **(override or {}).get(i, {})) for i in range(3)]
        return pd.DataFrame(rows, index=["a", "b", "c"])

    def test_cls_matches_the_official_formula(self):
        from nuplan_official import gap_breakdown as G
        arm = self.frame({0: {"drivable_area_compliance": 0.}, 1: {"ego_is_comfortable": 0., "no_ego_at_fault_collisions": .5}})
        np.testing.assert_allclose(G.cls(arm).values, [0., .5 * 14 / 16, 1.])

    def test_bases_file_ignores_comments(self):
        import tempfile
        from nuplan_official import gap_breakdown as G
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
            handle.write("# interPlan development bases\n# (pilots)\naaaa\n\nbbbb  # note\n")
        self.assertEqual(G.read_bases(handle.name), ["aaaa", "bbbb"])
        self.assertEqual(len(G.read_bases(str(Path(G.__file__).parent / "interplan_dev_bases.txt"))), 10)

    def test_metric_share_is_the_change_from_taking_the_reference_value(self):
        from nuplan_official import gap_breakdown as G
        run = self.frame({0: {"drivable_area_compliance": 0.}, 1: {"time_to_collision_within_bound": 0.}})
        shares = G.metric_shares(run, self.frame())
        self.assertAlmostEqual(shares["drivable_area_compliance"]["share"], 100. / 3)
        self.assertAlmostEqual(shares["time_to_collision_within_bound"]["share"], 100. * 5 / 16 / 3)
        self.assertEqual(shares["ego_is_comfortable"]["share"], 0.)
        self.assertEqual((shares["drivable_area_compliance"]["run_zero"], shares["drivable_area_compliance"]["reference_zero"]), (1, 0))


@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit and tuplan_garage")
class ScoredPlanner(unittest.TestCase):
    def test_only_nominal_cycles_are_eligible(self):
        from nuplan_official.scored_planner import nominal_cycle
        ok = dict(status='optimal', escape_level=0)
        self.assertTrue(nominal_cycle(ok, False, 5.))
        for info, l1, speed in ((dict(ok, escape_level=2), False, 5.), (dict(ok, aeb=True), False, 5.),
                                (dict(ok, brake_intent='l4_stop'), False, 5.), (dict(ok, status='infeasible'), False, 5.),
                                (ok, True, 5.), (ok, False, .5)):
            self.assertFalse(nominal_cycle(info, l1, speed))

    def test_switches_only_to_an_alternative_that_removes_a_problem(self):
        from nuplan_official.scored_planner import choose, flagged
        self.assertFalse(flagged(1., 1.))
        self.assertTrue(flagged(0., 1.) and flagged(.5, 1.) and flagged(1., 0.))
        self.assertEqual(choose([1., 1.], [1., 1.], [.90, .99]), 0)          # a higher score alone keeps HAE's plan
        self.assertEqual(choose([0., 1., 1.], [1., 1., 1.], [0., .9, .95]), 2)  # leaves the road: best of the fixes
        self.assertEqual(choose([1., 1.], [0., 1.], [.5, .7]), 1)            # TTC infraction removed
        self.assertEqual(choose([0., 0.], [1., 1.], [0., 0.]), 0)            # nothing better: keep HAE's plan
        self.assertEqual(choose([1., .5], [0., 1.], [.5, .5]), 0)            # a hard failure is worse than a TTC one
        with self.assertRaises(ValueError):
            choose([1., float('nan')], [1., 1.], [1., 1.])
        self.assertEqual(choose([0., 1., 1.], [1., 1., 1.], [0., .95, .90], preferred=2), 2)  # keep the alternative followed
        self.assertEqual(choose([0., 1., .5], [1., 1., 1.], [0., .8, .9], preferred=2), 1)   # unless it no longer fixes it as well

    def test_waits_for_a_persistent_flag_and_keeps_the_alternative_it_follows(self):
        from types import SimpleNamespace
        from unittest import mock
        from nuplan_official import scored_planner as S
        p = S.ScoredHAEPlanner()
        p.stats = {'scoring': dict(checked=0, flagged=0, waited=0, switched=0, candidates=0, errors=0, ms=[], switches=[])}
        p._flag_run, p._following = 0, None
        p._score_observation = SimpleNamespace(update=lambda *args: None)
        p._map_api, p._map_radius, p._route_lane_dict = None, 50., {}
        alternatives = [(1., .35, 'plus', 'plus'), (1., -.35, 'minus', 'minus')]
        p._candidates = lambda *args, only=None: iter([a for a in alternatives if only is None or only(*a[:2])])
        script = iter([
            ([0.], [1.], [0.]),                                    # 1: flagged once: wait
            ([0.], [1.], [0.]), ([0., 1., 1.], [1., 1., 1.], [0., .90, .95]),   # 2: flagged again: best fix (minus)
            ([0.], [1.], [0.]), ([0., 1.], [1., 1.], [0., .95]),             # 3: the followed alternative alone is clean: kept
            ([1.], [1.], [1.]),                                    # 4: not flagged: HAE's plan, commitment ends
        ])
        p._score = lambda ego, plans, area: tuple(np.array(x) for x in next(script))
        current = SimpleNamespace(history=SimpleNamespace(current_state=(None, None)), traffic_light_data=[])
        view = SimpleNamespace(desired_speed=10.)
        with mock.patch.object(S, 'get_drivable_area_map', return_value=None):
            chosen = [p._select(current, view, np.zeros(3), np.zeros(3), k, 'hae', 'hae', {})[0] for k in range(4)]
        self.assertEqual(chosen, ['hae', 'minus', 'minus', 'hae'])
        self.assertEqual((p.stats['scoring']['waited'], p.stats['scoring']['switched'], p._following), (1, 2, None))
        self.assertEqual(p.stats['scoring']['kept'], 1)

    def test_candidates_solve_every_alternative_without_the_backstop(self):
        from types import SimpleNamespace
        from unittest import mock
        import coupled_planner, scenarios
        from nuplan_official.scored_planner import ScoredHAEPlanner
        p = ScoredHAEPlanner()
        p._alternative, p._qp_limits = SimpleNamespace(qp=object()), {}
        p._model = SimpleNamespace(N=4)
        calls = []
        def solve(qp, build, entry, target, speed, **kw):
            calls.append((round(target, 2), round(speed, 2), kw.get('backstop')))
            return None, np.zeros((6, 5)), 'optimal'
        build = lambda path: SimpleNamespace(name='h')
        with mock.patch.object(coupled_planner, 'set_centripetal', lambda *a: None), \
             mock.patch.object(coupled_planner, 'solve_footprint_consistent', solve), \
             mock.patch.object(scenarios, 'homotopy_builders', lambda *a, **k: [(0., build)]), \
             mock.patch.object(scenarios, 'reach_max', lambda *a: 0.):
            args = (SimpleNamespace(desired_speed=10.), np.zeros(3), np.zeros(3), 0., 'h')
            every = list(p._candidates(*args))
            self.assertEqual((len(every), len(calls)), (14, 14))
            self.assertTrue(all(backstop is False for *_, backstop in calls))

    def test_fast_state_array_matches_the_trajectory_interpolation(self):
        from nuplan_official.scored_planner import ScoredHAEPlanner
        p = ScoredHAEPlanner()
        p._model = TripleIntegrator(N=40, dt=wrapper.DT_PLAN)
        p._ref = nr.RefLine(np.array([[0., 0.], [400., 0.]]), 0., 0.)
        p._kappa = np.zeros(len(p._ref.s))
        p._sgn = 1.0
        t = wrapper.DT_PLAN * np.arange(1, 41)
        lon = np.column_stack([12. * t, np.full(40, 12.), np.zeros(40)])
        shape = np.clip(t / 4., 0., 1.)                 # a 3.5 m lane change over 4 s
        lat = np.column_stack([3.5 * (3 * shape**2 - 2 * shape**3), 3.5 * 6 * shape * (1 - shape) / 4. * (t < 4.), np.zeros(40)])
        start = ego(v=12.)
        fast, reference = p._state_array(start, lon, lat), p._state_array_reference(start, lon, lat)
        self.assertEqual(fast.shape, reference.shape)
        np.testing.assert_allclose(fast, reference, atol=1e-6)

    def test_config_is_the_tuned_profile_and_survives_pickling(self):
        import yaml
        from nuplan_official.scored_planner import ScoredHAEPlanner
        config = Path(wrapper.__file__).parent / 'config/simulation/planner'
        tuned = yaml.safe_load((config / 'hae_planner.yaml').read_text())['hae_planner']
        scored = yaml.safe_load((config / 'scored_hae_planner.yaml').read_text())['scored_hae_planner']
        self.assertEqual({k: v for k, v in scored.items() if k not in ('_target_', 'offsets', 'fractions', 'persistence', 'commit')},
                         {k: v for k, v in tuned.items() if k != '_target_'})
        planner = ScoredHAEPlanner(**{k: v for k, v in scored.items() if not k.startswith('_')})
        restored = pickle.loads(pickle.dumps(planner))
        self.assertEqual((restored._offsets, restored._fractions, restored._qp_limits),
                         (planner._offsets, planner._fractions, planner._qp_limits))
        self.assertEqual(restored.name(), 'ScoredHAEPlanner[hae]')
        with self.assertRaises(ValueError):
            ScoredHAEPlanner(variant='async_hae')
        with self.assertRaises(ValueError):
            ScoredHAEPlanner(fractions=(1.2,))
        with self.assertRaises(ValueError):
            ScoredHAEPlanner(persistence=0)
        self.assertEqual((restored._persistence, restored._commit), (2, True))


if __name__ == "__main__":
    unittest.main()
