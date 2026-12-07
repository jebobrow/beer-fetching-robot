"""Static-equilibrium calculations for the arm and balancing base."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin
from typing import Iterable, Optional

import numpy as np
from scipy.optimize import least_squares

try:
    import mujoco
except ModuleNotFoundError:
    mujoco = None

from config.robot import ROBOT_PARAMS
from model.arm_kinematics import arm_gravity_hold_torque
from optimization.mujoco_state import require_mujoco, set_data_state


@dataclass(frozen=True)
class StaticEquilibrium:
    arm_angle: float
    pitch: float
    chassis_z: float
    control: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    scaled_acceleration: np.ndarray
    qacc_warmstart: np.ndarray

    @property
    def max_scaled_acceleration(self) -> float:
        return float(np.max(np.abs(self.scaled_acceleration)))


@dataclass(frozen=True)
class ModelAddresses:
    left_motor: int
    right_motor: int
    arm_motor: int
    left_wheel_joint: int
    right_wheel_joint: int
    arm_joint: int
    left_wheel_qpos: int
    right_wheel_qpos: int
    arm_qpos: int
    left_wheel_dof: int
    right_wheel_dof: int
    arm_dof: int


def _named_id(model, object_type, name: str) -> int:
    identifier = mujoco.mj_name2id(model, object_type, name)
    if identifier < 0:
        raise RuntimeError(f"MuJoCo object not found: {name}")
    return int(identifier)


def get_model_addresses(model) -> ModelAddresses:
    require_mujoco()
    left_wheel_joint = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_wheel")
    right_wheel_joint = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_wheel")
    arm_joint = _named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm")
    return ModelAddresses(
        left_motor=_named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_motor"),
        right_motor=_named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_motor"),
        arm_motor=_named_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_motor"),
        left_wheel_joint=left_wheel_joint,
        right_wheel_joint=right_wheel_joint,
        arm_joint=arm_joint,
        left_wheel_qpos=int(model.jnt_qposadr[left_wheel_joint]),
        right_wheel_qpos=int(model.jnt_qposadr[right_wheel_joint]),
        arm_qpos=int(model.jnt_qposadr[arm_joint]),
        left_wheel_dof=int(model.jnt_dofadr[left_wheel_joint]),
        right_wheel_dof=int(model.jnt_dofadr[right_wheel_joint]),
        arm_dof=int(model.jnt_dofadr[arm_joint]),
    )


def _pitch_quaternion(pitch: float) -> np.ndarray:
    return np.array([cos(0.5 * pitch), 0.0, sin(0.5 * pitch), 0.0])


def solve_static_equilibrium(
    model,
    arm_angle: float,
    *,
    wheel_radius: float,
    initial_guess: Optional[Iterable[float]] = None,
    acceleration_scale: Optional[np.ndarray] = None,
) -> StaticEquilibrium:
    """Solve a static pose with zero left/right motor torque.

    Unknowns are chassis contact height, chassis pitch, and arm holding torque.
    The residual scaling is the same formulation already verified in the earlier
    endpoint tests.
    """
    require_mujoco()
    addresses = get_model_addresses(model)
    data = mujoco.MjData(model)

    torque_guess = arm_gravity_hold_torque(ROBOT_PARAMS, float(arm_angle))

    arm_limits = model.actuator_ctrlrange[addresses.arm_motor]
    if initial_guess is None:
        x0 = np.array([
            0.985 * wheel_radius,
            0.0,
            np.clip(torque_guess, arm_limits[0], arm_limits[1]),
        ], dtype=float)
    else:
        x0 = np.asarray(tuple(initial_guess), dtype=float)
        if x0.shape != (3,):
            raise ValueError(
                "initial_guess must contain [chassis_z, pitch, arm_torque]"
            )

    lower = np.array([
        0.85 * wheel_radius,
        np.radians(-35.0),
        arm_limits[0],
    ], dtype=float)
    upper = np.array([
        1.05 * wheel_radius,
        np.radians(+35.0),
        arm_limits[1],
    ], dtype=float)
    x0 = np.clip(x0, lower + 1e-10, upper - 1e-10)

    def evaluate(decision: np.ndarray, return_state: bool = False):
        chassis_z, pitch, arm_torque = decision
        qpos = np.zeros(model.nq, dtype=float)
        qvel = np.zeros(model.nv, dtype=float)
        act = np.zeros(model.na, dtype=float)
        ctrl = np.zeros(model.nu, dtype=float)

        qpos[0:3] = (0.0, 0.0, chassis_z)
        qpos[3:7] = _pitch_quaternion(pitch)
        qpos[addresses.left_wheel_qpos] = 0.0
        qpos[addresses.right_wheel_qpos] = 0.0
        qpos[addresses.arm_qpos] = arm_angle
        ctrl[addresses.left_motor] = 0.0
        ctrl[addresses.right_motor] = 0.0
        ctrl[addresses.arm_motor] = arm_torque

        set_data_state(
            model, data, qpos, qvel, act, time=0.0, ctrl=ctrl, forward=True
        )
        residual = np.array([
            data.qacc[0],
            data.qacc[2],
            0.5 * data.qacc[4],
            wheel_radius * data.qacc[addresses.left_wheel_dof],
            wheel_radius * data.qacc[addresses.right_wheel_dof],
            0.5 * data.qacc[addresses.arm_dof],
        ], dtype=float)
        if acceleration_scale is not None:
            residual = np.asarray(acceleration_scale, dtype=float) * residual
        if return_state:
            return residual, qpos, qvel, act, ctrl, data.qacc_warmstart.copy()
        return residual

    result = least_squares(
        evaluate,
        x0,
        bounds=(lower, upper),
        ftol=1e-11,
        xtol=1e-11,
        gtol=1e-11,
        max_nfev=300,
    )
    residual, qpos, qvel, act, ctrl, warmstart = evaluate(
        result.x, return_state=True
    )
    if not result.success:
        raise RuntimeError(f"Static equilibrium solve failed: {result.message}")
    if not np.all(np.isfinite(residual)):
        raise RuntimeError("Static equilibrium produced non-finite accelerations")

    return StaticEquilibrium(
        arm_angle=float(arm_angle),
        pitch=float(result.x[1]),
        chassis_z=float(result.x[0]),
        control=ctrl.copy(),
        qpos=qpos.copy(),
        qvel=qvel.copy(),
        act=act.copy(),
        scaled_acceleration=residual.copy(),
        qacc_warmstart=warmstart.copy(),
    )


def solve_equilibrium_path(
    model,
    arm_angles: np.ndarray,
    *,
    wheel_radius: float,
) -> list[StaticEquilibrium]:
    arm_angles = np.asarray(arm_angles, dtype=float)
    if arm_angles.ndim != 1 or arm_angles.size < 2:
        raise ValueError("arm_angles must be a one-dimensional array with at least 2 values")

    equilibria: list[StaticEquilibrium] = []
    guess = None
    for arm_angle in arm_angles:
        equilibrium = solve_static_equilibrium(
            model,
            float(arm_angle),
            wheel_radius=wheel_radius,
            initial_guess=guess,
        )
        if equilibrium.max_scaled_acceleration > 0.02:
            raise RuntimeError(
                "Equilibrium continuation residual is too large at "
                f"arm={np.degrees(arm_angle):.3f} deg: "
                f"{equilibrium.max_scaled_acceleration:.3e}"
            )
        equilibria.append(equilibrium)
        guess = (
            equilibrium.chassis_z,
            equilibrium.pitch,
            equilibrium.control[get_model_addresses(model).arm_motor],
        )
    return equilibria
