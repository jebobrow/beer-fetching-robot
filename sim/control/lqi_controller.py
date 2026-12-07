"""LQI balance controller with independent yaw and arm loops."""

from __future__ import annotations

import numpy as np

from model.arm_kinematics import arm_gravity_hold_torque
from model.dynamics import WHEEL_MOTOR_SHARE
from model.gain_schedule import check_gains, gains_at


class LQIController:
    """
    Apply one LQI control law to an externally supplied state estimate.

    The controller does not know whether the state came from direct sensor
    reconstruction or a Kalman filter. That estimator/controller separation is
    what makes the same control code usable in simulation and on the real robot.
    """

    def __init__(self, K_lqi, robot, control_params, dt):
        # Six gains from solve_lqi_discrete: five on the integrator-augmented
        # state and one on the total balance torque applied now (the
        # one-sample delay between measurement and command). Either one
        # fixed vector or a GainSchedule interpolated at the arm angle.
        self.K = check_gains(K_lqi)
        if dt <= 0.0:
            raise ValueError("dt must be positive.")

        self.dt = float(dt)
        self.robot = robot
        self.cp = control_params

        self.pos_integral = 0.0
        self.x_target = 0.0
        self.yaw_target = 0.0
        self.arm_target = 0.0

        # Requested balance torque is retained for the existing logger.
        self.last_torque = 0.0
        self.last_applied_balance_torque = 0.0
        self.previous_total_torque = 0.0

    def reset(self, x0=None):
        del x0  # State initialization belongs to the estimator.
        self.pos_integral = 0.0
        self.last_torque = 0.0
        self.last_applied_balance_torque = 0.0
        self.previous_total_torque = 0.0

    @staticmethod
    def _wrap_angle(angle):
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def compute(self, state_estimate, yaw, yaw_rate, arm_angle, arm_rate):
        """
        Return left-wheel, right-wheel, and arm torque commands.

        ``state_estimate`` is ordered as [x, x_dot, pitch, pitch_rate].
        """
        x_hat = np.asarray(state_estimate, dtype=float)
        if x_hat.shape != (4,):
            raise ValueError("state_estimate must have shape (4,).")
        if not np.all(np.isfinite(x_hat)):
            raise ValueError("state_estimate contains a non-finite value.")

        # Integrator remains in the controller rather than in the estimator.
        position_error = x_hat[0] - self.x_target
        self.pos_integral += position_error * self.dt

        state_aug = np.array([
            position_error,
            x_hat[1],
            x_hat[2],
            x_hat[3],
            self.pos_integral,
        ])

        # -K s is the total axle torque; each motor gets its share. The
        # command is applied over the next control interval.
        K = gains_at(self.K, arm_angle)
        total_torque = float(
            -K[:5] @ state_aug - K[5] * self.previous_total_torque
        )
        wheel_torque = WHEEL_MOTOR_SHARE * total_torque
        self.last_torque = wheel_torque

        # +Y is left, so positive yaw correction adds to the left command and
        # subtracts from the right command. This is the V5 sign fix confirmed
        # on the working simulator.
        yaw_error = self._wrap_angle(yaw - self.yaw_target)
        yaw_torque = (
            self.cp["kp_yaw"] * yaw_error
            + self.cp["kd_yaw"] * yaw_rate
        )

        # Arm PD plus gravity compensation from the complete SolidWorks
        # forearm COM, zero-pose orientation, and selected joint-axis sign.
        arm_error = self.arm_target - arm_angle
        gravity_hold = arm_gravity_hold_torque(self.robot, arm_angle)
        arm_torque = (
            self.cp["arm_kp"] * arm_error
            - self.cp["arm_kd"] * arm_rate
            + gravity_hold
        )

        max_wheel_torque = self.robot["max_wheel_torque"]
        max_arm_torque = self.robot["max_arm_torque"]

        ctrl_l = float(np.clip(
            wheel_torque + yaw_torque,
            -max_wheel_torque,
            max_wheel_torque,
        ))
        ctrl_r = float(np.clip(
            wheel_torque - yaw_torque,
            -max_wheel_torque,
            max_wheel_torque,
        ))
        ctrl_a = float(np.clip(
            arm_torque,
            -max_arm_torque,
            max_arm_torque,
        ))

        # Useful fallback for systems that cannot measure actual motor torque.
        # Total axle torque, the estimator model's input.
        self.last_applied_balance_torque = ctrl_l + ctrl_r
        # The yaw term cancels in the sum: this is the total balance torque
        # that will be applied over the next interval.
        self.previous_total_torque = ctrl_l + ctrl_r

        return ctrl_l, ctrl_r, ctrl_a
