"""Reference construction for straight-line balancing-robot repositioning.

The translation reference includes an explicit stationary terminal-hold interval.
"""

from __future__ import annotations

import numpy as np

try:
    import mujoco
except ModuleNotFoundError:
    mujoco = None

from optimization.equilibrium import StaticEquilibrium, get_model_addresses
from optimization.mujoco_state import require_mujoco
from optimization.nominal_trajectory import (
    ReferenceTrajectory,
    minimum_jerk_profile,
)


def _yaw_pitch_quaternion(yaw: float, pitch: float) -> np.ndarray:
    """Quaternion for world-Z yaw followed by body-Y pitch (w, x, y, z)."""
    cy = np.cos(0.5 * yaw)
    sy = np.sin(0.5 * yaw)
    cp = np.cos(0.5 * pitch)
    sp = np.sin(0.5 * pitch)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=float)


def build_reposition_reference_trajectory(
    model,
    equilibrium: StaticEquilibrium,
    *,
    x_initial: float,
    x_final: float,
    arm_angle: float,
    yaw: float,
    pre_hold_time: float,
    move_time: float,
    settle_time: float,
    dt: float,
    wheel_radius: float,
) -> ReferenceTrajectory:
    """Create a straight minimum-jerk translation reference.

    The chassis moves along world +X while yaw and arm angle remain fixed.
    The reference is stopped at both endpoints.  Wheel angles are consistent
    with the balance-controller coordinate

        x_balance = wheel_radius * (mean_wheel_angle + pitch).

    Since pitch is constant at the static equilibrium, a displacement ``dx``
    requires equal wheel rotation ``dx / wheel_radius``.
    """
    require_mujoco()
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if move_time <= 0.0:
        raise ValueError("move_time must be positive")
    if pre_hold_time < 0.0 or settle_time < 0.0:
        raise ValueError("pre-hold and settle times cannot be negative")
    if wheel_radius <= 0.0:
        raise ValueError("wheel_radius must be positive")
    if abs(float(arm_angle) - float(equilibrium.arm_angle)) > 1.0e-10:
        raise ValueError("arm_angle must match the supplied static equilibrium")

    total_time = pre_hold_time + move_time + settle_time
    intervals = int(round(total_time / dt))
    if intervals < 2:
        raise ValueError("trajectory must contain at least two intervals")

    time = np.arange(intervals + 1, dtype=float) * dt
    time[-1] = total_time
    progress, progress_rate = minimum_jerk_profile(
        time,
        pre_hold_time=pre_hold_time,
        move_time=move_time,
    )

    displacement = float(x_final) - float(x_initial)
    x_position = float(x_initial) + displacement * progress
    x_velocity = displacement * progress_rate

    addresses = get_model_addresses(model)
    qpos = np.zeros((intervals + 1, model.nq), dtype=float)
    qvel = np.zeros((intervals + 1, model.nv), dtype=float)
    act = np.zeros((intervals + 1, model.na), dtype=float)
    ctrl = np.zeros((intervals, model.nu), dtype=float)

    pitch = np.full(intervals + 1, equilibrium.pitch, dtype=float)
    yaw_reference = np.full(intervals + 1, float(yaw), dtype=float)
    arm_reference = np.full(intervals + 1, float(arm_angle), dtype=float)
    relative_travel = x_position - float(x_initial)
    wheel_angle = relative_travel / wheel_radius

    quaternion = _yaw_pitch_quaternion(float(yaw), equilibrium.pitch)
    for index in range(intervals + 1):
        qpos[index, 0:3] = (
            x_position[index],
            0.0,
            equilibrium.chassis_z,
        )
        qpos[index, 3:7] = quaternion
        qpos[index, addresses.left_wheel_qpos] = wheel_angle[index]
        qpos[index, addresses.right_wheel_qpos] = wheel_angle[index]
        qpos[index, addresses.arm_qpos] = arm_angle

    # Quaternion-aware differentiation keeps the state convention identical to
    # the arm/yaw optimizer.  The quintic motion has exact zero endpoint rates;
    # set those explicitly after finite differencing.
    for index in range(intervals + 1):
        if index == 0:
            first, second, denominator = 0, 1, dt
        elif index == intervals:
            first, second, denominator = intervals - 1, intervals, dt
        else:
            first, second, denominator = index - 1, index + 1, 2.0 * dt
        mujoco.mj_differentiatePos(
            model,
            qvel[index],
            denominator,
            qpos[first],
            qpos[second],
        )
    qvel[0] = 0.0
    qvel[-1] = 0.0

    arm_hold_torque = float(equilibrium.control[addresses.arm_motor])
    for index in range(intervals):
        ctrl[index, addresses.left_motor] = 0.0
        ctrl[index, addresses.right_motor] = 0.0
        ctrl[index, addresses.arm_motor] = arm_hold_torque

    pitch_rate = qvel[:, 4]
    yaw_rate = qvel[:, 5]
    balance_position = wheel_radius * equilibrium.pitch + relative_travel
    balance_velocity = x_velocity.copy()

    return ReferenceTrajectory(
        qpos=qpos,
        qvel=qvel,
        act=act,
        ctrl=ctrl,
        time=time,
        arm_angle=arm_reference,
        arm_rate=qvel[:, addresses.arm_dof],
        pitch=pitch,
        pitch_rate=pitch_rate,
        yaw=yaw_reference,
        yaw_rate=yaw_rate,
        balance_position=balance_position,
        balance_velocity=balance_velocity,
        pre_hold_time=float(pre_hold_time),
        move_time=float(move_time),
    )
