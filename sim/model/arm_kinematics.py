"""Kinematics and gravity torque for the complete CAD forearm rigid body."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from model.rotations import axis_angle_matrix, quaternion_to_matrix


def arm_com_relative_to_hinge(robot: Mapping[str, object], arm_angle: float) -> np.ndarray:
    """Return the arm COM vector from the hinge in base/chassis coordinates."""

    zero_rotation = quaternion_to_matrix(robot["arm_zero_quaternion_wxyz"])
    joint_rotation = axis_angle_matrix(robot["arm_joint_axis_local"], arm_angle)
    local_com = np.asarray(robot["arm_com_local"], dtype=float)
    return zero_rotation @ joint_rotation @ local_com


def arm_gravity_hold_torque(
    robot: Mapping[str, object], arm_angle: float, gravity: float = 9.81
) -> float:
    """Return actuator torque required to hold the arm statically against gravity.

    Positive torque follows the MuJoCo joint coordinate.  The expression is
    general for the CAD zero-pose quaternion, local joint axis, and local COM.
    """

    zero_rotation = quaternion_to_matrix(robot["arm_zero_quaternion_wxyz"])
    axis_local = np.asarray(robot["arm_joint_axis_local"], dtype=float)
    axis_local = axis_local / np.linalg.norm(axis_local)
    axis_base = zero_rotation @ axis_local
    com_base = arm_com_relative_to_hinge(robot, arm_angle)
    dz_dq = float(np.dot((0.0, 0.0, 1.0), np.cross(axis_base, com_base)))
    return float(robot["arm_mass"]) * float(gravity) * dz_dq
