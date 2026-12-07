"""Helpers for MuJoCo full-state trajectories in tangent coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import mujoco
except ModuleNotFoundError:  # Allows pure-Python tests without MuJoCo installed.
    mujoco = None

from config.sim_params import CONTROL_DT


# ---------------------------------------------------------------------------
# Control-rate stepping. The controller runs at CONTROL_DT (200 Hz). MuJoCo
# steps at the model's physics timestep, 5 ms by default, so one control
# interval is one step. With a smaller physics step (DT and "physics_dt" in
# config), an interval is several physics steps with the control held
# (zero-order hold), and the iLQR Jacobians are chained over them. Every
# trajectory in the optimization code is indexed by control intervals.
# ---------------------------------------------------------------------------
def control_substeps(model, control_dt: float = CONTROL_DT) -> int:
    """Physics steps per control interval."""
    physics_dt = float(model.opt.timestep)
    count = int(round(float(control_dt) / physics_dt))
    if count < 1 or abs(count * physics_dt - float(control_dt)) > 1e-9:
        raise ValueError(
            f"control period {control_dt} s is not a multiple of the physics "
            f"step {physics_dt} s"
        )
    return count


def control_dt(model) -> float:
    """Length of one control interval for this model (s)."""
    return control_substeps(model) * float(model.opt.timestep)


def step_control(model, data) -> None:
    """Advance one control interval with data.ctrl held."""
    for _ in range(control_substeps(model)):
        mujoco.mj_step(model, data)


def control_transition_fd(model, data, epsilon, centered, A, B) -> None:
    """Jacobians of one control interval (several physics steps, control held).

    Chains MuJoCo's one-step finite-difference Jacobians along the substeps:
    A = A_n ... A_1 and B = sum_j (A_n ... A_{j+1}) B_j. ``data`` is left at
    the end of the interval.
    """
    nx = A.shape[0]
    nu = B.shape[1]
    A_step = np.zeros((nx, nx))
    B_step = np.zeros((nx, nu))
    A[:] = np.eye(nx)
    B[:] = 0.0
    for _ in range(control_substeps(model)):
        mujoco.mjd_transitionFD(
            model, data, float(epsilon), bool(centered), A_step, B_step, None, None
        )
        B[:] = A_step @ B + B_step
        A[:] = A_step @ A
        mujoco.mj_step(model, data)


@dataclass
class StateTrajectory:
    """A dynamically generated MuJoCo trajectory.

    Arrays have the following lengths:
      qpos, qvel, act, time: N + 1
      ctrl, actuator_force: N
    """

    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    time: np.ndarray
    actuator_force: Optional[np.ndarray] = None
    qacc_warmstart: Optional[np.ndarray] = None

    @property
    def intervals(self) -> int:
        return int(self.ctrl.shape[0])

    def copy(self) -> "StateTrajectory":
        return StateTrajectory(
            qpos=self.qpos.copy(),
            qvel=self.qvel.copy(),
            act=self.act.copy(),
            ctrl=self.ctrl.copy(),
            time=self.time.copy(),
            actuator_force=(
                None if self.actuator_force is None
                else self.actuator_force.copy()
            ),
            qacc_warmstart=(
                None if self.qacc_warmstart is None
                else self.qacc_warmstart.copy()
            ),
        )


def tangent_size(model) -> int:
    return int(2 * model.nv + model.na)


def require_mujoco() -> None:
    if mujoco is None:
        raise ModuleNotFoundError(
            "MuJoCo is required for trajectory optimization. "
            "Install it in the active environment with: python -m pip install mujoco"
        )


def copy_data_state(model, source, target) -> None:
    """Copy integration-relevant state and controls between ``MjData`` objects."""
    del model
    target.time = float(source.time)
    target.qpos[:] = source.qpos
    target.qvel[:] = source.qvel
    if target.act.size:
        target.act[:] = source.act
    target.ctrl[:] = source.ctrl
    if target.qacc_warmstart.size:
        target.qacc_warmstart[:] = source.qacc_warmstart


def set_data_state(
    model,
    data,
    qpos: np.ndarray,
    qvel: np.ndarray,
    act: Optional[np.ndarray] = None,
    *,
    time: float = 0.0,
    ctrl: Optional[np.ndarray] = None,
    qacc_warmstart: Optional[np.ndarray] = None,
    forward: bool = True,
) -> None:
    require_mujoco()
    data.time = float(time)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    if model.na:
        if act is None:
            data.act[:] = 0.0
        else:
            data.act[:] = act
    data.qfrc_applied[:] = 0.0
    data.xfrc_applied[:] = 0.0
    if ctrl is not None:
        data.ctrl[:] = ctrl
    if data.qacc_warmstart.size:
        if qacc_warmstart is None:
            data.qacc_warmstart[:] = 0.0
        else:
            data.qacc_warmstart[:] = qacc_warmstart
    if forward:
        mujoco.mj_forward(model, data)


def state_difference(
    model,
    qpos_reference: np.ndarray,
    qvel_reference: np.ndarray,
    act_reference: np.ndarray,
    qpos_actual: np.ndarray,
    qvel_actual: np.ndarray,
    act_actual: np.ndarray,
) -> np.ndarray:
    """Return actual minus reference in MuJoCo tangent coordinates."""
    require_mujoco()
    dq = np.zeros(model.nv, dtype=float)
    mujoco.mj_differentiatePos(
        model,
        dq,
        1.0,
        np.asarray(qpos_reference, dtype=float),
        np.asarray(qpos_actual, dtype=float),
    )
    dv = np.asarray(qvel_actual, dtype=float) - np.asarray(qvel_reference, dtype=float)
    if model.na:
        da = np.asarray(act_actual, dtype=float) - np.asarray(act_reference, dtype=float)
    else:
        da = np.zeros(0, dtype=float)
    return np.concatenate((dq, dv, da))


def data_state_difference(model, reference: StateTrajectory, index: int, data) -> np.ndarray:
    return state_difference(
        model,
        reference.qpos[index],
        reference.qvel[index],
        reference.act[index],
        data.qpos,
        data.qvel,
        data.act,
    )


def apply_tangent_delta(
    model,
    qpos_reference: np.ndarray,
    qvel_reference: np.ndarray,
    act_reference: np.ndarray,
    delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a tangent-state increment to a reference state."""
    require_mujoco()
    delta = np.asarray(delta, dtype=float)
    nx = tangent_size(model)
    if delta.shape != (nx,):
        raise ValueError(f"delta must have shape ({nx},), got {delta.shape}")

    qpos = np.asarray(qpos_reference, dtype=float).copy()
    mujoco.mj_integratePos(model, qpos, delta[: model.nv], 1.0)
    mujoco.mj_normalizeQuat(model, qpos)
    qvel = np.asarray(qvel_reference, dtype=float) + delta[
        model.nv : 2 * model.nv
    ]
    if model.na:
        act = np.asarray(act_reference, dtype=float) + delta[2 * model.nv :]
    else:
        act = np.zeros(0, dtype=float)
    return qpos, qvel, act


def allocate_trajectory(model, intervals: int) -> StateTrajectory:
    if intervals <= 0:
        raise ValueError("intervals must be positive")
    return StateTrajectory(
        qpos=np.zeros((intervals + 1, model.nq), dtype=float),
        qvel=np.zeros((intervals + 1, model.nv), dtype=float),
        act=np.zeros((intervals + 1, model.na), dtype=float),
        ctrl=np.zeros((intervals, model.nu), dtype=float),
        time=np.zeros(intervals + 1, dtype=float),
        actuator_force=np.zeros((intervals, model.nu), dtype=float),
        qacc_warmstart=np.zeros((intervals + 1, model.nv), dtype=float),
    )
