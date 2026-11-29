"""Tests of the devkit planner plug-in; skipped without the nuPlan devkit and tuplan_garage
(run with the devkit environment, ~/nuplan-env/bin/python)."""
import pickle
import unittest
import unittest.mock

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
