"""Controller interface and sign-convention tests."""

from __future__ import annotations

import numpy as np

from config.control_params import ARM_KD, ARM_KP, KD_YAW, KP_YAW
from config.robot import ROBOT_PARAMS as ROBOT
from config.sim_params import DT
from control.lqi_controller import LQIController


def make_controller():
    return LQIController(
        K_lqi=np.zeros(6),
        robot=ROBOT,
        control_params={
            "arm_kp": ARM_KP,
            "arm_kd": ARM_KD,
            "kp_yaw": KP_YAW,
            "kd_yaw": KD_YAW,
        },
        dt=DT,
    )


def test_confirmed_yaw_mixing_sign():
    controller = make_controller()
    left, right, _ = controller.compute(
        state_estimate=np.zeros(4),
        yaw=0.1,
        yaw_rate=0.0,
        arm_angle=0.0,
        arm_rate=0.0,
    )

    assert left > 0.0
    assert right < 0.0


def test_balance_torque_is_saturated_and_recorded():
    controller = LQIController(
        K_lqi=np.array([0.0, 0.0, 1000.0, 0.0, 0.0, 0.0]),
        robot=ROBOT,
        control_params={
            "arm_kp": ARM_KP,
            "arm_kd": ARM_KD,
            "kp_yaw": KP_YAW,
            "kd_yaw": KD_YAW,
        },
        dt=DT,
    )
    left, right, _ = controller.compute(
        state_estimate=np.array([0.0, 0.0, 1.0, 0.0]),
        yaw=0.0,
        yaw_rate=0.0,
        arm_angle=0.0,
        arm_rate=0.0,
    )

    limit = ROBOT["max_wheel_torque"]
    assert left == -limit
    assert right == -limit
    assert controller.last_torque < -limit
    assert controller.last_applied_balance_torque == -2.0 * limit  # total axle torque
