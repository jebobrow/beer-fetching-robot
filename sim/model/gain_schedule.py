"""Balance gains scheduled on the arm angle.

Raising the forearm moves the center of mass of the non-wheel body up and
forward and multiplies its pitch inertia (with the 2 lb payload: 0.71 kg m^2
with the arm down, 1.35 kg m^2 at 90 deg; with 10 lb at 90 deg, 3.2 kg m^2).
One gain vector designed with the arm down does not stabilize the robot with
a heavy payload held up. This module lumps the frame, the forearm at a given
angle and the nominal payload into one body, designs the same 200 Hz LQI
(``solve_lqi_discrete``) for it, and tabulates the gains against arm angle.
The controller interpolates the table at the measured arm angle.

The lumped body is linearized about the pitch at which its center of mass is
over the axle, so the planar model uses the distance from the axle to that
center of mass as its pendulum length.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from config.payload import PayloadConfig
from config.robot import ROBOT
from model.dynamics import build_state_space, solve_lqi_discrete
from model.rotations import axis_angle_matrix, quaternion_to_matrix


def lumped_body_at_arm_angle(
    robot: Mapping[str, object], payload: PayloadConfig, arm_angle: float
) -> dict[str, float]:
    """Mass, COM (base frame, origin at the axle) and pitch inertia about the
    axle of frame + forearm at ``arm_angle`` (rad) + payload."""

    zero_rotation = quaternion_to_matrix(robot["arm_zero_quaternion_wxyz"])
    joint_rotation = axis_angle_matrix(robot["arm_joint_axis_local"], float(arm_angle))
    # Rotation of the arm about its hinge, expressed in base coordinates.
    swing = zero_rotation @ joint_rotation @ zero_rotation.T
    pivot = np.asarray(robot["arm_pivot"], dtype=float)

    parts = []  # (mass, com, inertia tensor about com, base frame)
    parts.append((
        ROBOT.body("frame").mass,
        ROBOT.body_com_position("frame"),
        ROBOT.inertia_tensor_at_com("frame"),
    ))
    arm_com_zero = ROBOT.body_com_position("arm")
    parts.append((
        ROBOT.body("arm").mass,
        pivot + swing @ (arm_com_zero - pivot),
        swing @ ROBOT.inertia_tensor_at_com("arm") @ swing.T,
    ))
    payload_local = np.asarray(payload.center_arm_frame_m, dtype=float)
    parts.append((
        float(payload.mass_kg),
        pivot + zero_rotation @ joint_rotation @ payload_local,
        np.eye(3) * payload.inertia_kg_m2,
    ))

    mass = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / mass
    pitch_inertia = sum(I[1, 1] + m * (c[0] ** 2 + c[2] ** 2) for m, c, I in parts)
    return {"mass": float(mass), "com_x": float(com[0]), "com_z": float(com[2]),
            "pitch_inertia_axle": float(pitch_inertia)}


@dataclass(frozen=True)
class GainSchedule:
    """LQI gains (one row of six per arm angle) and the arm angles (rad)."""

    arm_angles: np.ndarray
    gains: np.ndarray

    def __post_init__(self):
        angles = np.asarray(self.arm_angles, dtype=float).reshape(-1)
        gains = np.asarray(self.gains, dtype=float)
        if gains.shape != (angles.size, 6) or angles.size < 2:
            raise ValueError("gain table must be (n, 6) with n >= 2 arm angles")
        if np.any(np.diff(angles) <= 0.0):
            raise ValueError("arm angles must increase")
        object.__setattr__(self, "arm_angles", angles)
        object.__setattr__(self, "gains", gains)

    def copy(self) -> "GainSchedule":
        return self  # immutable

    def at(self, arm_angle: float) -> np.ndarray:
        """Gains at ``arm_angle`` (rad), linearly interpolated, held at the ends."""
        a = float(arm_angle)
        return np.array([np.interp(a, self.arm_angles, self.gains[:, j]) for j in range(6)])


def design_gain_schedule(
    robot: Mapping[str, object],
    payload: PayloadConfig,
    q_diag,
    r_cost: float,
    dt: float,
    arm_angles_deg=None,
) -> GainSchedule:
    """Tabulate the 200 Hz LQI gains against arm angle for ``payload``."""

    if arm_angles_deg is None:
        lo = float(robot.get("arm_lower_limit_deg", 0.0))
        hi = float(robot.get("arm_upper_limit_deg", 120.0))
        arm_angles_deg = np.arange(lo, hi + 1e-9, 5.0)
    angles = np.radians(np.asarray(arm_angles_deg, dtype=float))
    rows = []
    for angle in angles:
        body = lumped_body_at_arm_angle(robot, payload, angle)
        planar = dict(robot)
        planar.update(
            body_mass=body["mass"],
            body_com_x=0.0,
            body_com_z=float(np.hypot(body["com_x"], body["com_z"])),
            body_pitch_inertia_axle=body["pitch_inertia_axle"],
        )
        A, B, _ = build_state_space(planar)
        K, _, _ = solve_lqi_discrete(A, B, q_diag, r_cost, dt)
        rows.append(K)
    return GainSchedule(angles, np.array(rows))


def gains_at(K_or_schedule, arm_angle: float) -> np.ndarray:
    """Six gains from a fixed vector or a schedule at ``arm_angle`` (rad)."""
    if isinstance(K_or_schedule, GainSchedule):
        return K_or_schedule.at(arm_angle)
    return np.asarray(K_or_schedule, dtype=float).reshape(-1)


def gain_arrays_for_archive(K_or_schedule) -> dict[str, np.ndarray]:
    """Arrays to store with a saved trajectory (np.savez keywords)."""
    if isinstance(K_or_schedule, GainSchedule):
        return {"K_lqi": K_or_schedule.gains.copy(),
                "K_lqi_arm_angles": K_or_schedule.arm_angles.copy()}
    return {"K_lqi": np.asarray(K_or_schedule, dtype=float).reshape(-1)}


def gains_from_archive(archive):
    """Inverse of ``gain_arrays_for_archive``; None if no gains were saved."""
    if "K_lqi" not in archive.files:
        return None
    K = np.asarray(archive["K_lqi"], dtype=float)
    if "K_lqi_arm_angles" in archive.files:
        return GainSchedule(np.asarray(archive["K_lqi_arm_angles"], dtype=float), K)
    K = K.reshape(-1)
    if K.shape != (6,):
        raise ValueError(f"K_lqi must have shape (6,), got {K.shape}.")
    return K


def check_gains(K_or_schedule):
    """Return a validated fixed gain vector (copy) or the schedule itself."""
    if isinstance(K_or_schedule, GainSchedule):
        return K_or_schedule
    K = np.asarray(K_or_schedule, dtype=float).reshape(-1)
    if K.shape != (6,):
        raise ValueError(f"K_lqi must have shape (6,), got {K.shape}.")
    return K.copy()


def nominal_balance_gains(scheduled: bool | None = None):
    """The balance gains every script uses: the 200 Hz LQI for the nominal
    2 lb payload, either scheduled on arm angle or one vector (arm down)."""
    from config.control_params import Q_DIAG, R_COST, SCHEDULE_GAINS_ON_ARM_ANGLE
    from config.payload import NOMINAL_PAYLOAD
    from config.robot import ROBOT_PARAMS
    from config.sim_params import CONTROL_DT
    from model.payload_dynamics import robot_with_payload

    if scheduled is None:
        scheduled = SCHEDULE_GAINS_ON_ARM_ANGLE
    if scheduled:
        return design_gain_schedule(ROBOT_PARAMS, NOMINAL_PAYLOAD, Q_DIAG, R_COST, CONTROL_DT)
    A, B, _ = build_state_space(robot_with_payload(ROBOT_PARAMS, NOMINAL_PAYLOAD))
    K, _, _ = solve_lqi_discrete(A, B, Q_DIAG, R_COST, CONTROL_DT)
    return K
