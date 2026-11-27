import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from async_coupled_planner import CoupledAsyncHAE
from common import TripleIntegrator
from bicycle_closed_loop import BicyclePlant, _road_velocity
from ssc_planner import SSCPlanner
from coupled_planner import coupled_brake
from planners import DecoupledBaseline, brake_primitive, lateral_settle
from scenarios import make_scenario_E


class AsyncRegressionTests(unittest.TestCase):
    def setUp(self):
        self.model = TripleIntegrator(N=40, dt=0.2)
        self.lon = np.array([0., 12., 0.])
        self.lat = np.zeros(3)

    def test_mid_merge_brake_propagates_lateral_state(self):
        for velocity in (-1., 1.):
            initial = np.array([1., velocity, 0.])
            lon, lat = coupled_brake(self.model, self.lon, initial)
            jerks = np.diff(np.r_[initial[2], lat[:, 2]]) / self.model.dt
            np.testing.assert_allclose(lat, self.model.propagate(initial, jerks), atol=1e-10)
            self.assertLessEqual(max(abs(jerks)), 8.)
            self.assertLessEqual(max(abs(lon[:, 2]) + abs(lat[:, 2])), 8. + 1e-10)
            self.assertLess(abs(lat[-1, 1]), 1e-3)

    def test_straight_brake_preserves_certified_law(self):
        lon, lat = coupled_brake(self.model, self.lon, self.lat)
        np.testing.assert_array_equal(lon, brake_primitive(self.model, self.lon, -8., 8.))
        np.testing.assert_array_equal(lat, np.zeros((self.model.N, 3)))

    def test_decoupled_failed_axes_share_aeb_budget(self):
        planner = DecoupledBaseline(self.model)
        planner.aeb_latched = True
        with patch.object(planner.lat, 'solve', return_value=(None, None, None)), \
                patch.object(planner.lon, 'solve', return_value=(None, None, None)):
            lon, lat, info = planner.plan(make_scenario_E(), np.array([0., 12., -7.]),
                                          np.array([0., 1., 0.]), 0.)
        self.assertTrue(info['aeb'])
        self.assertLessEqual(max(abs(lon[:, 2]) + abs(lat[:, 2])), 8. + 1e-10)

    def test_lateral_settle_integrates_through_velocity_reversal(self):
        initial = np.array([0., .03, -3.])
        lat = lateral_settle(self.model, initial)
        jerks = np.diff(np.r_[initial[2], lat[:, 2]]) / self.model.dt
        self.assertLessEqual(max(abs(jerks)), 8. + 1e-10)
        np.testing.assert_allclose(lat, self.model.propagate(initial, jerks), atol=1e-10)
        np.testing.assert_allclose(lat[-1, 1:], 0., atol=1e-10)

    def test_substep_stop_brakes_along_heading(self):
        lon, lat = coupled_brake(self.model, [0., .25, 0.], [0., .04, 0.])
        np.testing.assert_allclose(lat, (.04 / .25) * lon, atol=1e-10)

    def test_solver_residue_uses_certified_law(self):
        # SSC's lane-keeping Bezier output carries |v_l| ~ 1e-12 (G1/G2 regression)
        lon, lat = coupled_brake(self.model, self.lon, np.array([1., 1e-12, -1e-13]))
        np.testing.assert_array_equal(lon, brake_primitive(self.model, self.lon, -8., 8.))
        np.testing.assert_array_equal(lat, np.tile([1., 0., 0.], (self.model.N, 1)))

    def test_lateral_motion_keeps_maximum_braking(self):
        # the shared-budget stop must stay close to the certified straight-line stop
        lon0 = np.array([0., 16.7, 0.])
        straight = brake_primitive(self.model, lon0, -8., 8.)[-1, 0]
        for lateral_speed in (0.1, 1.0, -1.5):
            lon, lat = coupled_brake(self.model, lon0, [1., lateral_speed, 0.])
            self.assertLess(lon[-1, 0] - straight, 0.5)
            self.assertLessEqual(max(abs(lon[:, 2]) + abs(lat[:, 2])), 8. + 1e-10)

    def test_near_stop_keeps_heading_and_stops_both_axes(self):
        for lateral_speed in (-0.9, 0.9):
            lon, lat = coupled_brake(self.model, [0., 3., -8.], [1., lateral_speed, 0.])
            stopped = lon[:, 1] == 0.
            self.assertTrue(stopped.any())
            self.assertTrue(np.all(abs(lat[:, 1]) <= 0.3 * lon[:, 1] + 1e-10))
            np.testing.assert_array_equal(lat[stopped, 1:], 0.)
            self.assertEqual(np.ptp(lat[stopped, 0]), 0.)

    def test_both_holds_reject_intersample_corner_crossing(self):
        lon = np.column_stack((2. * np.arange(self.model.N), np.full(self.model.N, 10.), np.zeros(self.model.N)))
        lat = np.zeros_like(lon)
        crossing = SimpleNamespace(state=lambda time: (-4.286 + 8*time, 2.206 - 2*time, 8.))
        for planner_type in (CoupledAsyncHAE, SSCPlanner):
            planner = object.__new__(planner_type)
            planner.m = self.model
            planner.qp = SimpleNamespace(k_hard=10)
            planner.last_lon, planner.last_lat = planner.prev = lon, lat
            check = planner._prev_still_safe
            self.assertIsNone(check(SimpleNamespace(obstacles=[crossing]), 0., lon[0], lat[0]))
            self.assertIsNotNone(check(SimpleNamespace(obstacles=[]), 0., lon[0], lat[0]))

    def test_replay_velocity_matches_bicycle_dynamics(self):
        plant = BicyclePlant(theta=np.radians(15.), v=10.)
        derivative = plant._deriv([plant.x, plant.y, plant.theta, plant.v], 0., 0.)
        np.testing.assert_allclose(_road_velocity(plant), derivative[:2])

    def test_success_cancels_stale_result_and_charges_both_solves(self):
        planner = CoupledAsyncHAE(self.model)
        planner.mode, planner.pending_mode, planner.escape_left = 2, 4, 1
        trajectory = np.zeros((6, self.model.N + 1))
        trajectory[1] = 12.
        clock = Mock(return_value=0.)

        def fast_solve(*args):
            clock.return_value += 0.005
            return trajectory, False

        with patch.object(planner, '_fast_solve', side_effect=fast_solve) as solve, \
                patch('async_coupled_planner.time.perf_counter', clock):
            _, _, info = planner.plan(SimpleNamespace(), self.lon, self.lat, 0.)
        self.assertEqual([call.args[-2] for call in solve.call_args_list], [2, 0])
        self.assertAlmostEqual(info['latency_ms'], 10.)
        self.assertIsNone(planner.pending_mode)
        self.assertEqual(planner.escape_left, 0)

    def test_artificial_delay_is_not_subtracted_from_foreground(self):
        planner = CoupledAsyncHAE(self.model)
        planner.ESCAPE_MS = 800.
        with patch.object(planner, '_fast_solve', return_value=(None, False)), \
                patch.object(planner._oracle, 'plan', return_value=(None, None, {'escape_level': 4})), \
                patch('async_coupled_planner.time.perf_counter', side_effect=[0., .003, .023, .028]):
            _, _, info = planner.plan(SimpleNamespace(), self.lon, self.lat, 0.)
        self.assertAlmostEqual(info['latency_ms'], 8.)
        self.assertEqual(info['escape_ms'], 800.)
        self.assertEqual(planner.escape_left, 4)