"""Carry executed emergency intent to the nuPlan actuator without changing the measured state."""

import math

from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
from nuplan.common.actor_state.state_representation import StateVector2D
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from planners import AEB_RELEASE_REQUEST

CREEP_V = 0.5


class BrakeIntentTrajectory(InterpolatedTrajectory):
    def __init__(self, states, brake_intent):
        if brake_intent not in ('aeb_detection', 'aeb_active', 'aeb_qp', 'l4_stop', 'fallback_brake'):
            raise ValueError(f'Unknown brake intent: {brake_intent}')
        super().__init__(states)
        self.brake_intent = brake_intent

    def __reduce__(self):
        return type(self), (self.get_sampled_trajectory(), self.brake_intent)


def command_at(state, requested, steer_rate=0.):
    return DynamicCarState.build_from_rear_axle(state.car_footprint.rear_axle_to_center_dist,
        state.dynamic_car_state.rear_axle_velocity_2d, StateVector2D(requested, 0.), tire_steering_rate=steer_rate)


def forward_release_applicable(speed, accel, dt):
    return speed >= max(0., -accel * dt)


def guarded_brake_request(native, speed, accel, dt):
    """Release positive drive immediately; apply mild brake only to moving positive-acceleration entries."""
    if not all(map(math.isfinite, (native, speed, accel, dt))) or dt <= 0.:
        raise ValueError('Invalid brake actuator state or time step')
    if not forward_release_applicable(speed, accel, dt):
        return native
    if speed < CREEP_V or accel <= 0.:
        return min(native, 0.)
    ceiling = max(AEB_RELEASE_REQUEST, -speed / dt)
    return min(native, ceiling)


class AEBReleaseTracker(LQRTracker):
    def track_trajectory(self, current_iteration, next_iteration, initial_state, trajectory):
        control = super().track_trajectory(current_iteration, next_iteration, initial_state, trajectory)
        if not isinstance(trajectory, BrakeIntentTrajectory):
            return control
        dynamics = initial_state.dynamic_car_state
        native = float(control.rear_axle_acceleration_2d.x)
        dt = (next_iteration.time_point - current_iteration.time_point).time_s
        requested = guarded_brake_request(native, dynamics.rear_axle_velocity_2d.x, dynamics.rear_axle_acceleration_2d.x, dt)
        return control if requested == native else command_at(initial_state, requested, control.tire_steering_rate)