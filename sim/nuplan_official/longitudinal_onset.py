"""Simulation-only longitudinal acceleration onset tests. No production planner changes."""

import numpy as np
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from planners import AEB_RELEASE_REQUEST
from .brake_intent import AEBReleaseTracker, command_at

TICK_US = 100_000
DT = TICK_US / 1e6
JERK = 5.
MASS_KG, CDA_M2, AIR_DENSITY, ROLLING_COEFFICIENT = 1800., .70, 1.225, .010
PREVIEW_US, WINDOW_US = 1_500_000, 1_000_000
SPEED_DROP, MIN_SPEED, MIN_ACCEL = .5, 2., .3
ARMS = ('stock', 'lift', 'step05')


def coast_request(speed):
    """Illustrative flat-road, no-wind, zero-drive/zero-brake net demand; not a calibrated pedal map."""
    return -(ROLLING_COEFFICIENT * 9.81 + .5 * AIR_DENSITY * CDA_M2 * speed ** 2 / MASS_KG) if speed > 0 else 0.


def initial_state(speed, acceleration):
    return EgoState.build_from_rear_axle(rear_axle_pose=StateSE2(0., 0., 0.),
        rear_axle_velocity_2d=StateVector2D(speed, 0.), rear_axle_acceleration_2d=StateVector2D(acceleration, 0.),
        tire_steering_angle=0., time_point=TimePoint(0), vehicle_parameters=get_pacifica_parameters())


def longitudinal(state):
    dynamics = state.dynamic_car_state
    return float(dynamics.rear_axle_velocity_2d.x), float(dynamics.rear_axle_acceleration_2d.x)


def onset_metrics(speeds, accelerations, dt=DT, *, times=None):
    speeds, accelerations = np.asarray(speeds, dtype=float), np.asarray(accelerations, dtype=float)
    if (speeds.ndim != 1 or len(speeds) < 2 or accelerations.shape != speeds.shape or dt <= 0.
            or not np.isfinite(speeds).all() or not np.isfinite(accelerations).all()):
        raise ValueError('Invalid onset samples')
    times = np.arange(len(speeds)) * dt if times is None else np.asarray(times, dtype=float)
    if times.shape != speeds.shape or times[0] != 0. or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.):
        raise ValueError('Invalid onset timestamps')
    crossing = np.flatnonzero(accelerations[1:] <= 0.)
    end = int(crossing[0] + 1) if crossing.size else len(speeds) - 1
    return dict(nonpositive_s=round(float(times[end]), 6) if crossing.size else None,
                time_or_window_s=float(times[end]), duration_s=float(times[-1]),
                peak_gain_mps=float(np.max(speeds[:end + 1]) - speeds[0]),
                window_peak_gain_mps=float(np.max(speeds) - speeds[0]),
                peak_abs_jerk_mps3=float(np.max(np.abs(np.diff(accelerations) / np.diff(times)))),
                final_speed_mps=float(speeds[-1]), final_accel_mps2=float(accelerations[-1]))


def step_toward(value, target, max_change):
    return value + float(np.clip(target - value, -max_change, max_change))


class SlowdownGate:
    """One prospective slowdown onset per scenario; initially slowing is not an observed transition."""

    def __init__(self):
        self.prior_slow = None
        self.entry_us = None
        self.finished = False

    def update(self, stamp, speed, accel, preview):
        triggered = False
        if preview is not None:
            slow = bool(preview <= speed - SPEED_DROP)
            triggered = self.entry_us is None and self.prior_slow is False and slow and speed >= MIN_SPEED and accel >= MIN_ACCEL
            self.prior_slow = slow
            if triggered:
                self.entry_us = stamp
        if self.entry_us is None or self.finished:
            return triggered, None
        age_us = stamp - self.entry_us
        if age_us < 0:
            raise ValueError('Nonmonotone callback time')
        if age_us >= WINDOW_US or not self.prior_slow or accel <= 0.:
            self.finished = True
            return triggered, None
        return triggered, age_us * 1e-6


def plan_preview(state, plan):
    if not plan.start_time.time_us <= state.time_us < plan.end_time.time_us:
        raise ValueError('Plan is unavailable at the callback')
    if plan.start_time.time_us != state.time_us:
        return None
    target_time = TimePoint(state.time_us + PREVIEW_US)
    if target_time.time_us > plan.end_time.time_us:
        raise ValueError('Plan does not cover the intent preview')
    preview = longitudinal(plan.get_state_at_time(target_time))[0]
    if not np.isfinite(preview):
        raise ValueError('Nonfinite plan speed')
    return preview


def onset_request(policy, native, speed, age_s):
    if policy not in ARMS:
        raise ValueError(f'Unsupported onset arm: {policy}')
    if age_s is None or policy == 'stock':
        return native
    ceiling = coast_request(speed) if policy == 'lift' else AEB_RELEASE_REQUEST
    return min(native, ceiling)


class OnsetTracker(AEBReleaseTracker):
    """Devkit-only longitudinal command intervention; never changes the nominal planner or lateral command."""

    def __init__(self, onset_policy, **kwargs):
        if onset_policy not in ARMS:
            raise ValueError(f'Unsupported onset arm: {onset_policy}')
        super().__init__(**kwargs)
        self._onset_policy = onset_policy
        self._gate = SlowdownGate()

    def track_trajectory(self, current_iteration, next_iteration, initial_state, trajectory):
        if current_iteration.index == 0:
            self._gate = SlowdownGate()
        control = super().track_trajectory(current_iteration, next_iteration, initial_state, trajectory)
        speed, accel = longitudinal(initial_state)
        _, age = self._gate.update(initial_state.time_us, speed, accel, plan_preview(initial_state, trajectory))
        native = float(control.rear_axle_acceleration_2d.x)
        requested = onset_request(self._onset_policy, native, speed, age)
        return control if requested == native else command_at(initial_state, requested, control.tire_steering_rate)


def bench_case(speed, acceleration, target, policy, *, ticks=10):
    """Paired demand profiles on the same lagged plant; symmetric ramp is a command comparator, not a QP."""
    if policy not in ('ramp', 'direct', 'lift_then_ramp') or (policy == 'lift_then_ramp' and target is not None and target > 0.):
        raise ValueError('Unknown or inapplicable demand profile')
    state = initial_state(speed, acceleration)
    model = KinematicBicycleModel(state.car_footprint.vehicle_parameters)
    speeds, accelerations, demands = [speed], [acceleration], []
    requested, brake = acceleration, 0.
    for _ in range(ticks):
        coast = coast_request(speeds[-1])
        desired = coast if target is None else target
        if policy == 'direct':
            requested = desired
        elif policy == 'ramp':
            requested = step_toward(requested, desired, JERK * DT)
        else:
            brake = step_toward(brake, min(0., desired - coast), JERK * DT)
            requested = coast + brake
        state = model.propagate_state(state, command_at(state, requested), TimePoint(TICK_US))
        velocity, accel = longitudinal(state)
        demands.append(requested)
        speeds.append(velocity)
        accelerations.append(accel)
    metrics = onset_metrics(speeds, accelerations)
    if target is not None and target > 0.:
        reached = np.flatnonzero(np.asarray(accelerations[1:]) >= .9 * target)
        metrics['time_to_90pct_target_s'] = round((int(reached[0]) + 1) * DT, 6) if reached.size else None
    return dict(speed=speed, entry_accel=acceleration, net_target=target, policy=policy, metrics=metrics,
                demands=demands, speeds=speeds, accelerations=accelerations)