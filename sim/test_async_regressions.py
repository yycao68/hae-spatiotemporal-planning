import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from async_coupled_planner import CoupledAsyncHAE
from common import TripleIntegrator
from coupled_planner import coupled_brake
from planners import brake_primitive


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