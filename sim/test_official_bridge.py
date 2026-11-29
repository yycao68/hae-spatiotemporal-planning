"""Tests of the devkit planner plug-in; skipped without the nuPlan devkit (run with ~/nuplan-env/bin/python)."""
import pickle
import unittest
from types import SimpleNamespace

import numpy as np

try:
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    import official_nuplan_planner as bridge
    import nuplan_replay as nr
    HAVE_DEVKIT = True
except ImportError:
    HAVE_DEVKIT = False

IDM = dict(target_velocity=10, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0,
           decel_max=3.0, planned_trajectory_samples=16, planned_trajectory_sample_interval=0.5,
           occupancy_map_radius=40)


def ego(x=0., y=0., heading=0., v=10., t_us=0):
    return EgoState.build_from_center(
        center=StateSE2(x, y, heading), center_velocity_2d=StateVector2D(v, 0.),
        center_acceleration_2d=StateVector2D(0., 0.), tire_steering_angle=0.,
        time_point=TimePoint(t_us), vehicle_parameters=get_pacifica_parameters())


def tracked(token, x, y, vx=0., vy=0., cat="vehicle"):
    box = SimpleNamespace(length=4.5, width=2.0)
    kind = SimpleNamespace(fullname=cat)
    return SimpleNamespace(track_token=token, box=box, tracked_object_type=kind,
                           center=SimpleNamespace(x=x, y=y, heading=0.),
                           velocity=SimpleNamespace(x=vx, y=vy))


def observation(*objects):
    return SimpleNamespace(tracked_objects=SimpleNamespace(tracked_objects=list(objects)))


@unittest.skipUnless(HAVE_DEVKIT, "needs the nuPlan devkit")
class BridgePlanner(unittest.TestCase):
    def planner(self, name="hae"):
        p = bridge.HaeBridgePlanner(planner=name, **IDM)
        p._ref = nr.RefLine(np.array([[0., 0.], [300., 0.]]), 0., 0.)
        p._t0_us = 0
        return p

    def test_rejects_unknown_planner_and_non_causal_prediction(self):
        with self.assertRaises(ValueError):
            bridge.HaeBridgePlanner(planner="oracle_planner", **IDM)
        with self.assertRaises(ValueError):
            bridge.HaeBridgePlanner(planner="hae", pred="oracle", **IDM)

    def test_comfort_limits_reach_the_qp_only_for_planners_that_take_them(self):
        base = bridge.HaeBridgePlanner(planner="hae", **IDM)._planner_class()
        tight = bridge.HaeBridgePlanner(planner="hae", comfort_a_max=2.2, comfort_j_max=4.0,
                                        **IDM)._planner_class()
        self.assertEqual(base.QP_KW, {})
        self.assertEqual(tight.QP_KW, {"a_max": 2.2, "j_max": 4.0})
        self.assertTrue(issubclass(tight, base))
        partial = bridge.HaeBridgePlanner(planner="no_hae", comfort_a_max=2.0, **IDM)._planner_class()
        self.assertEqual(partial.QP_KW, {"a_max": 2.0})
        for name in ("decoupled", "async_hae", "ssc"):
            with self.assertRaises(ValueError):
                bridge.HaeBridgePlanner(planner=name, comfort_a_max=2.2, **IDM)

    def test_replan_period_is_one_or_two_simulator_steps(self):
        self.assertEqual(bridge.HaeBridgePlanner(planner="hae", **IDM)._period_us, 200_000)
        self.assertEqual(bridge.HaeBridgePlanner(planner="hae", plan_period_s=0.1, **IDM)._period_us, 100_000)
        with self.assertRaises(ValueError):
            bridge.HaeBridgePlanner(planner="hae", plan_period_s=0.15, **IDM)

    def test_pickle_drops_solver_state(self):
        p = self.planner()
        p._engine = lambda: None          # a lambda cannot be pickled: it must be dropped
        p._map_api = object()
        restored = pickle.loads(pickle.dumps(p))
        self.assertIsNone(restored._engine)
        self.assertEqual(restored.name(), "HaeBridge_hae")

    def test_emergency_plan_stops_without_reversing(self):
        lon, lat = self.planner()._emergency_plan(np.array([5., 10., 0.]), np.array([0.3, 0., 0.]))
        self.assertEqual((lon.shape, lat.shape), ((40, 3), (40, 3)))
        self.assertTrue(np.all(np.diff(lon[:, 0]) >= -1e-12))
        self.assertEqual(lon[-1, 1], 0.0)
        self.assertAlmostEqual(lon[-1, 0], 5. + 10. ** 2 / (2 * bridge.EMERGENCY_DECEL))
        self.assertTrue(np.all(lat[:, 0] == 0.3))

    def test_trajectory_starts_at_ego_and_follows_plan_on_the_grid(self):
        p = self.planner()
        e = ego(x=2., y=0.4, v=10., t_us=1_000_000)
        k = np.arange(1, 41) * 0.2
        lon = np.column_stack((2. + 10. * k, np.full(40, 10.), np.zeros(40)))
        lat = np.column_stack((np.full(40, 0.4), np.zeros(40), np.zeros(40)))
        traj = p._to_trajectory(e, 1_000_000, np.array([2., 10., 0.]), np.array([0.4, 0., 0.]),
                                lon, lat, 1.0, 0.0)
        states = traj.get_sampled_trajectory()
        self.assertEqual(len(states), 41)
        self.assertEqual([s.time_point.time_us for s in states[:3]], [1_000_000, 1_200_000, 1_400_000])
        self.assertAlmostEqual(states[0].center.x, 2.0)
        self.assertAlmostEqual(states[10].center.x, 2. + 10. * 2.0, places=3)
        self.assertAlmostEqual(states[10].center.y, 0.4, places=3)

    def test_mirrored_frame_puts_planner_offset_on_the_other_side(self):
        p = self.planner()
        e = ego(t_us=0)
        lon = np.column_stack((10. * np.arange(1, 41) * 0.2, np.full(40, 10.), np.zeros(40)))
        lat = np.column_stack((np.full(40, 1.0), np.zeros(40), np.zeros(40)))
        xs = {}
        for sgn in (1.0, -1.0):
            states = p._to_trajectory(e, 0, np.array([0., 10., 0.]), np.zeros(3), lon, lat,
                                      sgn, 0.0).get_sampled_trajectory()
            xs[sgn] = states[-1].center.y
        self.assertAlmostEqual(xs[1.0], 1.0, places=3)
        self.assertAlmostEqual(xs[-1.0], -1.0, places=3)

    def test_lane_change_frame_follows_the_side_with_a_lane_and_keeps_it_otherwise(self):
        p = self.planner()
        coverage = {"value": ({+1: 1.0, -1: 0.0}, 1.0)}
        p._lmap = SimpleNamespace(adjacent_coverage=lambda ref, need, s_start=0.: coverage["value"])
        p._scn = SimpleNamespace(home_lane=3.5)
        p._update_lane_change(0.)
        self.assertEqual((p._allow_lc, p._sgn, p._scn.home_lane), (True, -1.0, -3.5))
        coverage["value"] = ({+1: 0.0, -1: 0.0}, 1.0)
        p._n_plans = bridge.LC_REFRESH
        p._update_lane_change(0.)
        self.assertEqual((p._allow_lc, p._sgn), (False, -1.0))
        p._lmap = None
        p._n_plans = 2 * bridge.LC_REFRESH
        p._update_lane_change(0.)
        self.assertFalse(p._allow_lc)

    def test_tracks_are_pruned_and_projected_in_the_planner_frame(self):
        p = self.planner()
        for step in range(30):
            t_us = step * 100_000
            p._add_observation(t_us, observation(tracked("a", 20. + 0.5 * step, 3.0, vx=5.)))
        rows = p._tracks["a"]["rows"]
        self.assertLessEqual(rows[-1][0] - rows[0][0], bridge.HISTORY_S + 1e-9)
        now = 2.9
        e = ego(x=0., t_us=int(now * 1e6))
        plain = p._agents(e, now, 1.0)
        mirrored = p._agents(e, now, -1.0)
        self.assertEqual(len(plain), 1)
        self.assertAlmostEqual(plain[0].l[-1], 3.0, places=3)
        self.assertAlmostEqual(mirrored[0].l[-1], -3.0, places=3)
        self.assertAlmostEqual(plain[0].s[-1], 20. + 0.5 * 29, places=3)

    def test_agent_that_left_the_scene_or_is_far_is_not_handed_over(self):
        p = self.planner()
        p._add_observation(0, observation(tracked("gone", 10., 0.), tracked("far", 400., 0.)))
        p._add_observation(100_000, observation())
        self.assertEqual(p._agents(ego(t_us=100_000), 0.1, 1.0), [])
        p._add_observation(200_000, observation(tracked("far", 400., 0.)))
        self.assertEqual(p._agents(ego(t_us=200_000), 0.2, 1.0), [])


if __name__ == "__main__":
    unittest.main()
