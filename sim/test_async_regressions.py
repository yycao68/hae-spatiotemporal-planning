import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import nuplan_replay as replay

from async_coupled_planner import CoupledAsyncHAE
from common import TripleIntegrator
from bicycle_closed_loop import BicyclePlant, _road_velocity
from ssc_planner import SSCPlanner
from coupled_planner import coupled_brake
from planners import DecoupledBaseline, brake_primitive, coast_trajectory, lateral_settle
from scenarios import make_scenario_E
from scenarios import Scenario
from benchmark import rollout
from coupled_planner import CoupledSingleStageHAE
from mixed_benchmark import record_oracle_selection
from common import iso2631_weighted_rms, budget_norm
import nuplan_analysis


class ReplayRegressionTests(unittest.TestCase):
    def test_desired_speed_without_a_map_limit_uses_only_past_ego_speed(self):
        times = np.arange(0., 21., .1)
        log = dict(t=times, xy=np.column_stack((2 * times, 0 * times)), yaw=0 * times,
                   v=np.where(times <= 1., 12., 20.), tracks={}, tag_t=np.array([]), tag_type=np.array([]))
        road = SimpleNamespace(speed_limit=lambda *args: np.nan,
                               adjacent_coverage=lambda *args: ({-1: 0., 1: 0.}, 1.))
        scenario, meta = replay.build_window(log, 1., road, 'log', 'cv')[0]
        self.assertAlmostEqual(meta['v_des'], 12. * 1.05)                  # the later 20 m/s is not seen

    def test_expert_contact_between_scoring_frames_is_detected(self):
        meta = dict(expert_s=np.zeros(2), expert_xy=np.zeros((2, 2)), expert_yaw=np.zeros(2))
        agent = SimpleNamespace(L=1., W=1., log_pose=lambda time: (np.array([0., 25.*(time - .3)]), 0.))
        self.assertTrue(replay.obb_overlap(meta['expert_xy'][0], 0., replay.EGO_L, replay.EGO_W,
                                           *agent.log_pose(.3), agent.L, agent.W))
        self.assertTrue(replay.expert_hits(agent, meta, .3))
        self.assertFalse(replay.expert_hits(agent, meta, .1))

    def test_backstop_timings_exclude_the_discarded_warmup_cycle(self):
        # the first cycle is discarded only for planners that compile on their
        # first solve; for the others it is a real cycle and is counted
        for compiles in (True, False):
            qp = SimpleNamespace(_backstop=lambda: None)
            def plan(view, lon, lat, now, qp=qp):
                if now == 0.:
                    qp._backstop()
                return np.array([lon]), np.array([lat]), {'latency_ms': 0.}
            planner = SimpleNamespace(qp=qp, plan=plan, FIRST_SOLVE_COMPILES=compiles)
            result = replay.replay(planner, *self.window({}))
            self.assertEqual(any(result['backstop']), not compiles)
            self.assertEqual(len(result['backstop_ms']), 0 if compiles else 1)

    times = np.arange(0., 21., .1)

    def track(self, x, y, length, width, heading, label):
        coords = np.tile([x, y], (len(self.times), 1))
        return dict(t=self.times, xy=coords, yaw=np.broadcast_to(heading, self.times.shape),
                    vxy=np.zeros_like(coords), L=length, W=width, cat=label)

    def window(self, tracks, prediction='cv', agents='log'):
        times = self.times
        log = dict(t=times, xy=np.column_stack((2 * times, 0 * times)), yaw=0 * times,
                   v=np.full_like(times, 2.), tracks=tracks, tag_t=np.array([]), tag_type=np.array([]))
        road = SimpleNamespace(speed_limit=lambda *args: 10.,
                               adjacent_coverage=lambda *args: ({-1: 0., 1: 0.}, 1.))
        return replay.build_window(log, 1., road, agents, prediction)[0]

    def test_idm_keeps_oncoming_vehicle_logged_and_forward_cap_monotone(self):
        vehicles = {}
        for direction in (-1, 1):
            track = self.track(40., 0., 4., 2., np.pi if direction < 0 else 0., 'vehicle')
            track['xy'][:, 0] += direction * 5 * self.times
            track['vxy'][:, 0] = direction * 5.
            vehicles[direction] = track
        scenario, _ = self.window(vehicles, agents='idm')
        oncoming, forward = scenario.agents
        self.assertFalse(oncoming.reactive)
        self.assertTrue(forward.reactive)
        forward.sim = (10., .1)
        with patch.object(forward, 'log_state', return_value=(9.9, 0., -.5)):
            forward.idm_step(0., .2, None, 0.)
        self.assertEqual(forward.sim, (10., 0.))

    def test_first_detection_does_not_depend_on_future_frames(self):
        for prediction in ('cv', 'ca'):
            for traffic in ('log', 'idm'):
                for later in ([], [19.], [5., 19.]):
                    with self.subTest(prediction=prediction, traffic=traffic, later=later):
                        stamps = np.array([1., *later])
                        track = dict(t=stamps, xy=np.column_stack((8. + stamps, 0. * stamps)),
                                     yaw=0. * stamps, vxy=np.ones((len(stamps), 2)), L=4., W=2., cat='vehicle')
                        scene, _ = self.window({'lead': track}, prediction, traffic)
                        agent, = scene.agents
                        self.assertIsNone(agent.log_pose(-.01))
                        self.assertIsNotNone(agent.log_state(.2))
                        obstacle, = scene.view(0., 0., 0.).obstacles
                        self.assertEqual(obstacle.state(0.)[2], 0.)
                        self.assertAlmostEqual(obstacle.state(0.)[0] + obstacle.sh, 7.)
                track['xy'][0, 1] = 30.
                scene, _ = self.window({'lead': track}, prediction, traffic)
                self.assertFalse(scene.view(0., 0., 0.).obstacles)
                self.assertTrue(scene.view(0., 0., 4.).obstacles)

    def drive(self, scenario, meta, speed=4.):
        def plan(view, lon, lat, now):
            return np.array([[lon[0] + speed * replay.DT_EXEC, speed, 0.]]), np.array([lat]), {'latency_ms': 0.}
        return replay.replay(SimpleNamespace(plan=plan), scenario, meta)

    def test_rotated_bus_contact_survives_prefilter(self):
        bus = self.track(10., 6., 12.8, 2.5, np.pi / 2, 'bus')
        result = self.drive(*self.window({'bus': bus}))
        self.assertTrue(result['collided'])

    def test_oracle_reactive_obstacle_starts_at_simulated_pose(self):
        scene, _ = self.window({'lead': self.track(30., 0., 5., 2., 0., 'vehicle')}, 'oracle')
        agent = scene.agents[0]
        agent.reactive, agent.sim = True, (12., 1.)
        obstacle, = scene.view(0., 0., 0.).obstacles
        station, _, speed = obstacle.state(0.)
        self.assertAlmostEqual(station + obstacle.sh, 12.)
        self.assertEqual(speed, 1.)

    def test_virtual_stop_release_and_visibility(self):
        scene, _ = self.window({})
        stop = replay.VirtualStop(20., 1.)
        scene.stops = [stop]
        seen = scene.view(0., -3.5, .8).obstacles                 # a HeldStop: no release time
        self.assertEqual([(type(ob).__name__, ob.s, ob.all_lanes) for ob in seen], [('HeldStop', 20., True)])
        self.assertTrue(stop.all_lanes)
        self.assertEqual(stop.state(.8)[0], 20.)
        self.assertFalse(scene.view(21., 0., .8).obstacles)
        self.assertFalse(scene.view(0., 0., 1.).obstacles)
        self.assertGreater(stop.state(1.)[0], 1000.)

    def test_replay_peak_jerk_includes_first_applied_acceleration(self):
        model = TripleIntegrator(1, replay.DT_EXEC)
        def command(scene, lon, lat, now):
            return model.propagate(lon, [(1.-lon[2])/model.dt]), model.propagate(lat, [0.]), {'latency_ms':0.}
        result = replay.replay(SimpleNamespace(plan=command), *self.window({}))
        self.assertAlmostEqual(result['max_jerk'], 1./model.dt)

    def test_idm_selects_nearest_same_lane_leader_from_pre_step_state(self):
        follower = SimpleNamespace(reactive=True, L=4., true_now=lambda now: (0.,0.,5.), idm_step=Mock())
        near = SimpleNamespace(reactive=False, L=6., true_now=lambda now: (10.,0.,3.))
        adjacent = SimpleNamespace(reactive=False, L=5., true_now=lambda now: (6.,3.5,1.))
        replay._idm_update(SimpleNamespace(agents=[adjacent, near, follower]), 1., 20., 0., 8.)
        follower.idm_step.assert_called_once_with(1., replay.DT_EXEC, 5., 3.)

    def test_hold_only_escape_count_agrees_across_reports(self):
        result = self.drive(*self.window({}))
        result.update(levels=[], hold_brake_cycles=1)
        row = dict(log='test', location='test', allow_lc=False, virtual_stops=0, hae=result)
        summary = replay.summarize([row], ['hae'])['hae']
        table = nuplan_analysis.planner_table([row], 'hae')
        self.assertEqual(table['escape_windows'][0], 1.)
        self.assertEqual(summary['windows_any_escape'], 1)

    def test_empty_window_summary_keeps_zero_counts(self):
        summary = replay.summarize([], ['hae'])
        self.assertEqual(summary['windows'], 0)
        self.assertEqual(summary['hae']['at_fault'], 0)
        self.assertIsNone(summary['hae']['latency_p99'])

    def test_window_admits_overlapping_track_outside_center_band(self):
        bus = self.track(3., 9., 18., 2.5, np.pi / 2, 'bus')
        scene, meta = self.window({'bus': bus})
        self.assertEqual(len(scene.agents), 1)
        self.assertTrue(self.drive(scene, meta)['collided'])

    def test_oncoming_track_extrapolation_agrees_in_both_frames(self):
        track = self.track(20., 1., 4.5, 2., np.pi, 'vehicle')
        track = {key: value[:21] if isinstance(value, np.ndarray) else value for key, value in track.items()}
        track['vxy'][:] = [-5., .25]
        track['xy'] += track['t'][:, None] * track['vxy']
        scene, _ = self.window({'car': track})
        agent = scene.agents[0]
        time = agent.t[-1] + 1.
        position, _ = agent.log_pose(time)
        np.testing.assert_allclose(position, agent.xy[-1] + [-5., .25])
        station, lateral, _ = scene.ref.project(position)
        np.testing.assert_allclose(agent.log_state(time), [station[0], scene.sgn * lateral[0], -5.])

    def test_rotated_bus_has_one_metre_lead_gap(self):
        bus = self.track(2. + replay.EGO_L / 2 + 1.25 + 1., 4., 12.8, 2.5, np.pi / 2, 'bus')
        scene, meta = self.window({'bus': bus})
        scene.ego_v = 0.
        self.assertAlmostEqual(replay.initial_gap(scene), 1.)
        self.assertAlmostEqual(self.drive(scene, meta, 0.)['min_gap'], 1.)

    def test_corner_contact_detected_during_turning_step(self):
        marker = self.track(2. + .16 + 2.15, .016 + 1.42, .2, .2, 0., 'marker')
        scene, meta = self.window({'marker': marker})
        scene.ego_v = .8
        def plan(view, lon, lat, now):
            return (np.array([[lon[0] + .16, .8, 0.]]),
                    np.array([[lat[0] + .016, .16, 0.]]), {'latency_ms': 0.})
        result = replay.replay(SimpleNamespace(plan=plan), scene, meta)
        self.assertTrue(result['collided'])
        self.assertLessEqual(result['coll_info']['t'], replay.DT_EXEC)

    def test_curved_road_lead_counts(self):
        # R = 50 m turn: a car 14 m ahead in the ego lane must be a lead (Frenet test)
        radius, s = 50., np.arange(-20., 80., .5)
        ref = SimpleNamespace(s=s, P=np.column_stack((radius * np.sin(s / radius), radius * (1 - np.cos(s / radius)))),
                              T=np.column_stack((np.cos(s / radius), np.sin(s / radius))))
        car = SimpleNamespace(L=4.5, W=2.)
        gap = replay.lead_clearance(ref, 0., 0., 0., 14., 0., 14. / radius, car)
        self.assertAlmostEqual(gap, 14. - replay.EGO_L / 2 - 2.25, places=6)

    def test_near_standstill_heading_is_bounded(self):
        # v = 0.02, v_l = 0.05: the unbounded heading (68 deg) reaches a marker beside
        # the ego; the kinematic bound (arctan 0.3) does not
        x, y = 2.02, 2.2
        wide = np.arctan2(.05, .02)
        self.assertTrue(replay.obb_overlap(np.array([2., 0.]), wide, replay.EGO_L, replay.EGO_W,
                                           np.array([x, y]), 0., .2, .2))
        self.assertFalse(replay.obb_overlap(np.array([2., 0.]), replay.HEADING_MAX, replay.EGO_L,
                                            replay.EGO_W, np.array([x, y]), 0., .2, .2))
        scene, meta = self.window({'marker': self.track(x, y, .2, .2, 0., 'marker')})
        scene.ego_v = .02
        def plan(view, lon, lat, now):
            return (np.array([[lon[0] + .004, .02, 0.]]), np.array([[lat[0], .05, 0.]]), {'latency_ms': 0.})
        self.assertFalse(replay.replay(SimpleNamespace(plan=plan), scene, meta)['collided'])

    def test_replay_jerk_counts_first_step(self):
        scene, meta = self.window({})
        def plan(view, lon, lat, now):
            return (np.array([[lon[0] + max(lon[1], 0.) * .2, max(lon[1] - .6, 0.), -3.]]),
                    np.zeros((1, 3)), {'latency_ms': 0.})
        self.assertGreater(replay.replay(SimpleNamespace(plan=plan), scene, meta)['max_jerk'], 0.)

    def test_static_track_holds_position_after_its_end(self):
        track = self.track(30., 5., 4.5, 2., 0., 'parked')
        track = {key: value[:41] if isinstance(value, np.ndarray) else value for key, value in track.items()}
        track['vxy'] = np.zeros((41, 2)); track['vxy'][-1] = [0., .3]     # last-frame jitter
        scene, _ = self.window({'parked': track})
        agent = scene.agents[0]
        position, _ = agent.log_pose(agent.t[-1] + 5.)
        np.testing.assert_allclose(position, agent.xy[-1])

    def test_excluded_first_fault_does_not_mask_second(self):
        tracks = {label: self.track(station, 0., 4., 2., 0., label)
                  for label, station in [('first', 10.), ('second', 20.)]}
        scenario, meta = self.window(tracks)
        meta['expert_xy'][:] = [10., 0.]
        result = self.drive(scenario, meta)
        self.assertTrue(result['genuine'])
        self.assertEqual([event['expert_hits'] for event in result['fault_events']], [True, False])
        self.assertEqual(result['coll_info']['cat'], 'second')
        from nuplan_section6 import setting_report
        row = dict(log='test', location='test', allow_lc=False, virtual_stops=0, idm_planner=result)
        summary = replay.summarize([row], ['idm_planner'])['idm_planner']
        table = nuplan_analysis.planner_table([row], 'idm_planner')
        section = setting_report([row])
        self.assertEqual((summary['at_fault'], section['contact_windows']['idm_planner']), (1, 1))
        for counts in (summary['at_fault_events'], table['at_fault_events'], section['at_fault_events']['idm_planner']):
            self.assertEqual(counts, {'all': 2, 'genuine': 1})
        self.assertEqual(nuplan_analysis.fault_event_counts([{'fault_events': []}]), {'all': 0, 'genuine': 0})
        self.assertEqual(nuplan_analysis.fault_event_counts([result, {'collided': True}]), {'all': None, 'genuine': None})

    def test_future_yaw_cannot_change_observed_width(self):
        for prediction in ('cv', 'ca'):
            for future in (0., np.pi / 2):
                yaw = np.where(self.times <= 1., 0., future)
                bus = self.track(10., 6., 12.8, 2.5, yaw, 'bus')
                scenario, _ = self.window({'bus': bus}, prediction)
                self.assertAlmostEqual(scenario.view(0., 0., 0.).obstacles[0].half_w, 1.25)

    def test_only_available_frames_enter_cv_and_ca(self):
        for prediction in ('cv', 'ca'):
            states = []
            for future in (0., 1.):
                track = self.track(12., 0., 4.5, 2., 0., 'car')
                track['t'] = self.times + .05
                track['xy'][track['t'] > 1., 0] += future
                scene, _ = self.window({'car': track}, prediction)
                states.append(scene.view(0., 0., 0.).obstacles[0].state(0.))
            np.testing.assert_allclose(states[0], states[1])

    def test_fault_speed_cutoff_uses_unrounded_speed(self):
        for speed, genuine in ((.504, True), (.5, False)):
            scene, meta = self.window({'car': self.track(7., 0., 4., 2., 0., 'car')})
            scene.ego_v = speed
            meta['expert_xy'][:] = [100., 0.]
            result = self.drive(scene, meta, speed)
            self.assertTrue(result['collided'])
            self.assertEqual(result['genuine'], genuine)


    def test_motion_based_static_flag_does_not_zero_a_crawling_vehicle(self):
        # the whole-window static test uses future frames; prediction must not
        car = self.track(15., 0., 4., 2., 0., 'vehicle')
        car['xy'][:, 0] += .25 * self.times                     # crawls: flagged static over the window
        scene, _ = self.window({'car': car})
        self.assertTrue(scene.agents[0].static)
        obstacle, = scene.view(0., 0., 1.).obstacles
        self.assertGreater(obstacle.state(1.)[2], .2)            # seen moving, as observed

    def test_one_frame_heading_jump_does_not_rotate_the_planner_box(self):
        # full code review 2026-11-27, finding 8: the planner used the raw per-frame
        # yaw, so a parked van labelled at 45 deg for one frame reached into the lane
        yaw = np.where(np.isclose(self.times, 2.), np.pi / 4, 0.)        # window t0 = 1: relative t = 1
        van = self.track(15., -3.5, 5., 2., yaw, 'vehicle')
        scene, _ = self.window({'van': van})
        self.assertAlmostEqual(scene._rel_heading(scene.agents[0], 15., 1.), 0., places=6)

    def test_flipped_latest_yaw_keeps_a_follower_a_follower(self):
        # full code review 2026-11-27: the mod-pi median was resolved towards the
        # latest frame, so one flipped label gave dpsi = pi (follows = False)
        yaw = np.where(np.isclose(self.times, 2.), np.pi, 0.)        # relative t = 1
        car = self.track(15., 0., 4., 2., yaw, 'vehicle')
        scene, _ = self.window({'car': car})
        self.assertAlmostEqual(scene._rel_heading(scene.agents[0], 15., 1.), 0., places=6)

    def test_sliding_cone_label_is_predicted_at_rest(self):
        cone = self.track(15., -3.5, .6, .6, 0., 'traffic_cone')
        cone['xy'][:, 0] += 4. * self.times                      # label slides at 4 m/s
        scene, _ = self.window({'cone': cone})
        obstacle, = scene.view(0., 0., 1.).obstacles
        s_now, _, v_now = obstacle.state(1.)
        s_later, _, _ = obstacle.state(5.)
        self.assertEqual(v_now, 0.)
        self.assertAlmostEqual(s_later, s_now)                    # held, as the collision check holds it

    def test_prediction_is_independent_of_samples_after_the_planning_time(self):
        for prediction in ('cv', 'ca'):
            for t_now in (0., 1.5):
                with self.subTest(prediction=prediction, t_now=t_now):
                    cars = {}
                    for name, (x, y, v) in dict(lead=(30., 0., 3.), side=(12., -3.5, 6.)).items():
                        car = self.track(x, y, 4., 2., 0., 'vehicle')
                        car['xy'][:, 0] += v * self.times
                        car['vxy'][:, 0] = v
                        cars[name] = car
                    scene, _ = self.window(cars, prediction)

                    def seen():
                        return [[ob.state(t_now + h) for h in (0., 1., 3.)]
                                for ob in scene.view(0., 0., t_now).obstacles]

                    before = seen()
                    for a in scene.agents:
                        future = a.t > t_now + 1e-9
                        self.assertTrue(future.any())
                        a.s[future] += 100.
                        a.l[future] += 5.
                        a.v[future] = -9.
                        a.observed_yaw[future] += 1.
                    self.assertEqual(before, seen())


class AsyncRegressionTests(unittest.TestCase):
    def test_coupled_progress_does_not_override_recovery(self):
        scene = SimpleNamespace(obstacles=[], allow_lane_change=True, desired_speed=12.)
        corridor = SimpleNamespace(name='lane')
        stop = np.zeros((6, self.model.N + 1))
        faster = stop.copy()
        faster[1] = 12.
        for level in (2, 3, 4):
            planner = CoupledSingleStageHAE(self.model)
            with self.subTest(level=level), patch.object(planner, '_solve_candidates', side_effect=[
                    [(corridor, None, 'infeasible', np.inf)], [(corridor, faster, 'optimal', 0.)]]), \
                    patch.object(planner, '_escape', return_value=(corridor, stop, 'recovery', level)), \
                    patch.object(planner, '_topology', return_value=(corridor, faster, 'l2_topology')):
                lon, _, info = planner.plan(scene, self.lon, self.lat, 0.)
                self.assertEqual(info['status'], 'recovery')
                np.testing.assert_array_equal(lon[:, 1], stop[1, 1:])

    def setUp(self):
        self.model = TripleIntegrator(N=40, dt=0.2)
        self.lon = np.array([0., 12., 0.])
        self.lat = np.zeros(3)

    def test_alongside_cut_in_and_parallel_traffic(self):
        for planner in (CoupledSingleStageHAE, SSCPlanner):
            for merging in (True, False):
                obstacle = SimpleNamespace(state=lambda time: (
                    3. + 10 * time, max(0., 3.5 - time) if merging else 2.25, 10.))
                scene = Scenario('E', 0., 10., [obstacle], False, 3., 10.)
                result = rollout(planner(self.model), scene)
                self.assertFalse(result['collided'])
                self.assertTrue(np.isnan(result['iso_lon']))
                if not merging:
                    self.assertGreater(result['avg_speed'], 9.5)
        self.assertTrue(np.isfinite(iso2631_weighted_rms(np.zeros(16), .2)))

    def test_empty_analysis_never_opens_archive(self):
        with patch('sys.argv', ['nuplan_analysis.py']), patch('nuplan_analysis.os.path.isfile', return_value=False), \
                patch('builtins.open') as opened:
            with self.assertRaises(SystemExit):
                nuplan_analysis.main()
            opened.assert_not_called()

    def test_unsolved_is_not_an_l4_selection(self):
        counts = np.zeros((5, 5), dtype=int)
        self.assertIsNone(record_oracle_selection(counts, [False] * 5, 4))
        self.assertEqual(counts.sum(), 0)
        self.assertEqual(record_oracle_selection(counts, [False] * 4 + [True], 4), 4)
        self.assertEqual(counts[4, 4], 1)

    def test_mid_merge_brake_propagates_lateral_state(self):
        for velocity in (-1., 1.):
            initial = np.array([1., velocity, 0.])
            lon, lat = coupled_brake(self.model, self.lon, initial)
            jerks = np.diff(np.r_[initial[2], lat[:, 2]]) / self.model.dt
            np.testing.assert_allclose(lat, self.model.propagate(initial, jerks), atol=1e-10)
            self.assertLessEqual(max(abs(jerks)), 8.)
            self.assertLessEqual(max(budget_norm(lon[:, 2], lat[:, 2])), 8. + 1e-10)
            self.assertLess(abs(lat[-1, 1]), 1e-3)

    def test_straight_brake_preserves_certified_law(self):
        lon, lat = coupled_brake(self.model, self.lon, self.lat)
        np.testing.assert_array_equal(lon, brake_primitive(self.model, self.lon, -8., 8.))
        np.testing.assert_array_equal(lat, np.zeros((self.model.N, 3)))

    def test_decoupled_detection_releases_drive_without_weakening_active_aeb(self):
        from planners import AEB_RELEASE_REQUEST
        planner = DecoupledBaseline(self.model, release_on_detection=True)
        scene = Scenario('release', 0., 10., [], False, 2., 10.)
        entry = np.array([0., 10., 2.])
        lateral = np.zeros(3)
        with patch.object(planner.lon, 'solve', return_value=(None, 'infeasible', 0.)):
            lon, lat, info = planner.plan(scene, entry, lateral, 0.)
            self.assertEqual((info['brake_intent'], info['status'], info['aeb']), ('aeb_detection', 'aeb_detect_release', False))
            expected = brake_primitive(self.model, entry, a_target=AEB_RELEASE_REQUEST, j_limit=8.)
            np.testing.assert_allclose(lon, expected)
            self.assertAlmostEqual(lon[0, 1], 10.24)
            active, _, info = planner.plan(scene, lon[0], lat[0], self.model.dt)
            self.assertTrue(info['aeb'])
            self.assertEqual(info['brake_intent'], 'aeb_active')
            np.testing.assert_allclose(active, brake_primitive(self.model, lon[0], j_limit=8.))
            self.assertLess(active[:, 2].min(), -7.9)
            planner.aeb_latched = False
            braking, _, _ = planner.plan(scene, np.array([0., 10., -3.]), lateral, 0.)
            self.assertAlmostEqual(braking[0, 2], -3.)
            planner.aeb_latched = False
            blocked, _, info = planner.plan(scene, np.array([0., 0., 2.]), lateral, 0.)
            self.assertEqual(info['brake_intent'], 'aeb_detection')
            np.testing.assert_array_equal(blocked, np.zeros_like(blocked))

    def test_decoupled_detection_coasts_by_default(self):
        planner = DecoupledBaseline(self.model)
        scene = Scenario('coast', 0., 10., [], False, 2., 10.)
        entry = np.array([0., 10., 2.])
        with patch.object(planner.lon, 'solve', return_value=(None, 'infeasible', 0.)):
            lon, _, info = planner.plan(scene, entry, np.zeros(3), 0.)
        self.assertEqual((info['brake_intent'], info['status'], info['aeb']), ('aeb_detection', 'aeb_detect_latency', False))
        np.testing.assert_allclose(lon, coast_trajectory(self.model, entry))

    def test_decoupled_failed_axes_share_aeb_budget(self):
        planner = DecoupledBaseline(self.model)
        planner.aeb_latched = True
        with patch.object(planner.lat, 'solve', return_value=(None, None, None)), \
                patch.object(planner.lon, 'solve', return_value=(None, None, None)):
            lon, lat, info = planner.plan(make_scenario_E(), np.array([0., 12., -7.]),
                                          np.array([0., 1., 0.]), 0.)
        self.assertTrue(info['aeb'])
        self.assertLessEqual(max(budget_norm(lon[:, 2], lat[:, 2])), 8. + 1e-10)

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
            self.assertLessEqual(max(budget_norm(lon[:, 2], lat[:, 2])), 8. + 1e-10)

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
            wide = SimpleNamespace(half_w=6.4, state=lambda time: (-2., 3., 0.))
            self.assertIsNone(check(SimpleNamespace(obstacles=[wide]), 0., lon[0], lat[0]))
            for length in (4.5, 8.):
                rear = replay.Predicted(-4.7 - (length - 4.5) / 2, 0., 0., 2.4, 0.,
                                        length, 0., W=3., ahead=False)
                self.assertIsNone(check(SimpleNamespace(obstacles=[rear]), 0., lon[0], lat[0]))
            self.assertIsNotNone(check(SimpleNamespace(obstacles=[]), 0., lon[0], lat[0]))

    def test_stop_inside_step_reports_applied_braking(self):
        plant = BicyclePlant(v=.39)
        accel, _, util = plant.step(-4., 0., .1)
        self.assertAlmostEqual(accel, -.39 / .1, places=6)
        self.assertGreater(util, 3.9 / 8.34)
        self.assertEqual(plant.v, 0.)

    def test_alongside_guard_uses_ego_offset_without_path(self):
        from scenarios import build_homotopy, EGO_LANE
        drifting = SimpleNamespace(state=lambda t: (1. + 10. * t, 2.9 - .3 * t, 10.), follows=True)
        scn = SimpleNamespace(obstacles=[drifting])
        homo = build_homotopy(scn, 0., 0., EGO_LANE, self.model, ego_l=.8)
        # at k with |l_o - 0.8| < 2 the drifting car bounds the stay-in-lane corridor
        k = int(np.argmax([drifting.state((i + 1) * .2)[1] < 2.5 for i in range(self.model.N)]))
        self.assertLess(homo.s_ub[k], 1e3)

    def test_ssc_box_accounts_for_offset_ego_footprint(self):
        from scenarios import Obstacle
        obstacle = Obstacle(s0=4.9, v=0., lane0=-2.55)
        scene = Scenario('offset', 0., 7., [obstacle], False, desired_speed=7.)
        planner = SSCPlanner(self.model)
        lon, lat = np.array([0., 7., 0.]), np.array([-.58, 0., 0.])
        _, upper, _, _ = planner._corridor(scene, lon, lat[0], 0., 0.)
        self.assertLess(upper[0], 0.)
        self.assertIsNone(planner._candidate(scene, lon, lat, 0., 0., 7.))
        self.assertEqual(planner.plan(scene, lon, lat, 0.)[2]['status'], 'fallback_stop')

    def test_ssc_recovers_from_fallback_deceleration(self):
        empty = Scenario("empty", 0., 10., [], False)
        for accel in (-6., -8.):
            _, _, info = SSCPlanner(self.model).plan(empty, np.array([0., 10., accel]), np.zeros(3), 0.)
            self.assertEqual(info["status"], "optimal")

    def test_decoupled_drops_the_lane_it_left(self):
        import planners
        from scenarios import ADJ_LANE
        planner = DecoupledBaseline(self.model)
        scene = Scenario("left", 0., 10., [], True, desired_speed=10.)
        with patch.object(planner, '_dp_path', return_value=ADJ_LANE), \
                patch('planners.build_homotopy', wraps=planners.build_homotopy) as build:
            planner.plan(scene, np.array([0., 10., 0.]), np.array([ADJ_LANE, 0., 0.]), 0.)
        self.assertEqual(build.call_args.kwargs.get('current_lane'), ADJ_LANE)

    def test_capped_iterate_is_rolled_out_from_current_state(self):
        from coupled_planner import make_qp
        qp = make_qp(self.model)
        qp.prob.update_settings(max_iter=100)
        statuses, solve = [], qp.prob.solve
        def record():
            result = solve(); statuses.append(result.info.status_val); return result
        qp.prob.solve = record
        x0 = np.array([0., 12., -1., .3, .2, 0.])
        X, _, _ = qp.solve(x0, np.full(40, -1e4), np.full(40, 1e4), 0., 12., backstop=False)
        if X is None or statuses[-1] == 1:
            self.skipTest("no accepted unconverged iterate")
        np.testing.assert_array_equal(X[:, 0], x0)
        for axis in (slice(0, 3), slice(3, 6)):
            states = X[axis]
            jerks = np.diff(np.r_[states[2, 0], states[2, 1:]]) / self.model.dt
            np.testing.assert_allclose(states[:, 1:].T, self.model.propagate(states[:, 0], jerks), atol=1e-9)

    def test_active_l2_rechecks_lane_permission(self):
        from scenarios import make_scenario_D, nearest_lane
        scene = make_scenario_D()
        planner = CoupledAsyncHAE(self.model)
        lon, lat = np.array([scene.ego_s, scene.ego_v, 0.]), np.zeros(3)
        for cycle in range(2):
            track, side, info = planner.plan(scene, lon, lat, cycle * self.model.dt)
            lon, lat = track[0], side[0]
        self.assertEqual(info['escape_level'], 2)
        scene.allow_lane_change = False
        _, side, _ = planner.plan(scene, lon, lat, 2 * self.model.dt)
        self.assertEqual(nearest_lane(side[-1, 0]), nearest_lane(lat[0]))

    def test_closed_lane_discards_pending_crossing_but_keeps_occupied_lane(self):
        from scenarios import ADJ_LANE, candidate_lanes, shifted_plan_if_safe
        scene = Scenario('closed', 0., 10., [], False)
        planner = CoupledAsyncHAE(self.model)
        planner.pending_mode, planner.escape_left = 2, 1
        lat = np.zeros(3)
        track, side, info = planner.plan(scene, self.lon, lat, 0.)
        self.assertNotEqual(info['escape_level'], 2)
        self.assertIsNone(planner.pending_mode)
        side[-1, 0] = ADJ_LANE
        self.assertIsNone(shifted_plan_if_safe(scene, .2, track[0], side[0], track, side, .2, 9))
        self.assertEqual(candidate_lanes(scene, -2.), (ADJ_LANE,))

    def test_failed_launch_tracks_checked_plan_or_brakes(self):
        scene = Scenario('clear', 0., 10., [], False)
        prior = self.model.propagate([0., 10., 0.], np.zeros(self.model.N))
        lateral = np.zeros_like(prior)
        for reusable in (True, False):
            planner = CoupledAsyncHAE(self.model)
            if reusable:
                planner.last_lon, planner.last_lat = prior, lateral
            with self.subTest(reusable=reusable), patch.object(planner, '_fast_solve', return_value=(None, False)), \
                    patch.object(planner._oracle, 'plan', return_value=(None, None, {'escape_level': 4})):
                lon, _, info = planner.plan(scene, prior[0], lateral[0], self.model.dt)
                self.assertGreater(info['hold_cycles'], 0)
                self.assertEqual(info['status'], 'hold_prev' if reusable else 'hold_brake')
                self.assertEqual(info['hold_brake'], not reusable)
                expected = prior[1] if reusable else brake_primitive(self.model, prior[0], -8., 8.)[0]
                np.testing.assert_allclose(lon[0], expected)

    def test_adopted_level_without_fast_plan_holds_previous_plan(self):
        planner = CoupledAsyncHAE(self.model)
        planner.pending_mode, planner.escape_left = 0, 1
        kept = (np.zeros((self.model.N, 3)), np.zeros((self.model.N, 3)))
        with patch.object(planner, '_fast_solve', return_value=(None, False)), \
                patch.object(planner, '_prev_still_safe', return_value=kept):
            _, _, info = planner.plan(SimpleNamespace(obstacles=[]), self.lon, self.lat, 0.)
        self.assertEqual(info['status'], 'hold_prev')
        self.assertEqual(planner.mode, 0)

    def test_nominal_adoption_counts_only_actual_braking_as_escape(self):
        for solved in (True, False):
            planner = CoupledAsyncHAE(self.model)
            planner.pending_mode, planner.escape_left = 0, 1
            trajectory = np.zeros((6, self.model.N + 1)) if solved else None
            with self.subTest(solved=solved), patch.object(planner, '_fast_solve', side_effect=[
                    (None, False), (trajectory, False)]):
                _, _, info = planner.plan(SimpleNamespace(obstacles=[]), self.lon, self.lat, 0.)
                self.assertEqual((info['escaped'], info['escape_level']), (not solved, 0 if solved else 4))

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
            _, _, info = planner.plan(SimpleNamespace(allow_lane_change=True), self.lon, self.lat, 0.)
        self.assertEqual([call.args[-2] for call in solve.call_args_list], [2, 0])
        self.assertAlmostEqual(info['latency_ms'], 10.)
        self.assertIsNone(planner.pending_mode)
        self.assertEqual(planner.escape_left, 0)

    def test_artificial_delay_is_not_subtracted_from_foreground(self):
        self.check_artificial_delay(self.model, 4)

    def test_artificial_delay_uses_execution_step(self):
        self.check_artificial_delay(TripleIntegrator(N=40, dt=0.1), 8)

    def check_artificial_delay(self, model, expected_cycles):
        planner = CoupledAsyncHAE(model)
        planner.ESCAPE_MS = 800.
        with patch.object(planner, '_fast_solve', return_value=(None, False)), \
                patch.object(planner._oracle, 'plan', return_value=(None, None, {'escape_level': 4})), \
                patch('async_coupled_planner.time.perf_counter', side_effect=[0., .003, .023, .028]):
            _, _, info = planner.plan(SimpleNamespace(), self.lon, self.lat, 0.)
        self.assertAlmostEqual(info['latency_ms'], 8.)
        self.assertEqual(info['escape_ms'], 800.)
        self.assertEqual(planner.escape_left, expected_cycles)