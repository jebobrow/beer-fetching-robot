"""Utilities for loading and replaying nominal MuJoCo trajectories.

The saved ``ctrl`` array is the physical open-loop/feedforward torque sequence.
For controller-performance tests, the desired state trajectory is stored beside
it and tracked with one constant nominal LQI gain vector plus fixed arm/yaw PD
gains. The optimizer's time-varying backward-pass gains are intentionally not
part of the runtime controller.
"""

from __future__ import annotations

import time as wall_time
from dataclasses import dataclass
from pathlib import Path

try:
    import mujoco
except ModuleNotFoundError:  # Pure-Python tests may run without MuJoCo.
    mujoco = None

import numpy as np

from model.gain_schedule import check_gains, gains_from_archive
from optimization.mujoco_state import step_control


@dataclass(frozen=True)
class SavedTrajectory:
    """Nominal motion used by open-loop or fixed-gain tracking replay.

    ``ctrl`` is always the optimized nominal actuator torque sequence. When
    ``nominal_qpos`` and ``nominal_qvel`` are present, they are the desired
    states tracked by the nominal controller. ``K_lqi`` is one fixed
    six-element gain vector or a GainSchedule on arm angle (from the 2 lb
    model), not a time-varying iLQR gain sequence.
    """

    qpos0: np.ndarray
    qvel0: np.ndarray
    act0: np.ndarray
    qacc_warmstart0: np.ndarray
    ctrl: np.ndarray
    timestep: float
    nominal_qpos: np.ndarray | None = None
    nominal_qvel: np.ndarray | None = None
    nominal_act: np.ndarray | None = None
    K_lqi: np.ndarray | None = None
    integral_limit: float = 2.0

    @property
    def has_fixed_gain_tracking(self) -> bool:
        return (
            self.nominal_qpos is not None
            and self.nominal_qvel is not None
            and self.K_lqi is not None
        )


def _validate_basic_arrays(
    model: mujoco.MjModel,
    qpos: np.ndarray,
    qvel: np.ndarray,
    ctrl: np.ndarray,
    timestep: float,
) -> None:
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise ValueError(
            f"Saved qpos shape {qpos.shape} does not match model nq={model.nq}."
        )
    if qvel.ndim != 2 or qvel.shape[1] != model.nv:
        raise ValueError(
            f"Saved qvel shape {qvel.shape} does not match model nv={model.nv}."
        )
    if ctrl.ndim != 2 or ctrl.shape[1] != model.nu:
        raise ValueError(
            f"Saved ctrl shape {ctrl.shape} does not match model nu={model.nu}."
        )
    if qpos.shape[0] != ctrl.shape[0] + 1:
        raise ValueError(
            "Expected one more saved state than control intervals: "
            f"qpos rows={qpos.shape[0]}, ctrl rows={ctrl.shape[0]}."
        )
    if qvel.shape[0] != qpos.shape[0]:
        raise ValueError("Saved qpos and qvel lengths do not match.")
    if timestep <= 0.0:
        raise ValueError(f"Saved timestep must be positive, got {timestep}.")


def load_saved_trajectory(
    path: Path,
    model: mujoco.MjModel,
    *,
    motion: str = "optimized",
) -> SavedTrajectory:
    """Load and validate a saved optimized or controller-nominal trajectory."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Saved trajectory not found: {path}\n"
            "Run the optimizer once to create it."
        )

    motion = motion.lower().strip()
    if motion not in {"optimized", "nominal"}:
        raise ValueError(
            f"Unknown motion {motion!r}; choose 'optimized' or 'nominal'."
        )

    with np.load(path, allow_pickle=False) as archive:
        if motion == "optimized":
            qpos_key = "qpos"
            qvel_key = "qvel"
            ctrl_key = "ctrl"
            act_key = "act"
            warm_key = "qacc_warmstart"
        else:
            qpos_key = "nominal_qpos"
            qvel_key = "nominal_qvel"
            ctrl_key = "nominal_ctrl"
            act_key = "nominal_act"
            warm_key = "nominal_qacc_warmstart"

        required = {qpos_key, qvel_key, ctrl_key, "timestep"}
        missing = sorted(required - set(archive.files))
        if missing:
            raise KeyError(
                f"Trajectory file does not contain the saved {motion} motion; "
                f"missing arrays: {missing}"
            )

        qpos = np.asarray(archive[qpos_key], dtype=float)
        qvel = np.asarray(archive[qvel_key], dtype=float)
        ctrl = np.asarray(archive[ctrl_key], dtype=float)
        timestep = float(np.asarray(archive["timestep"]).reshape(()))
        _validate_basic_arrays(model, qpos, qvel, ctrl, timestep)

        if model.na:
            selected_act_key = act_key if act_key in archive.files else "act"
            if selected_act_key not in archive.files:
                raise KeyError(
                    f"Trajectory file has no activation array for {motion} replay."
                )
            act = np.asarray(archive[selected_act_key], dtype=float)
            if act.ndim != 2 or act.shape != (qpos.shape[0], model.na):
                raise ValueError(
                    f"Saved act shape {act.shape} does not match "
                    f"({qpos.shape[0]}, {model.na})."
                )
            act0 = act[0].copy()
        else:
            act0 = np.zeros(0, dtype=float)

        if warm_key in archive.files:
            warm = np.asarray(archive[warm_key], dtype=float)
            if warm.ndim != 2 or warm.shape != (qpos.shape[0], model.nv):
                raise ValueError(
                    f"Saved qacc_warmstart shape {warm.shape} does not match "
                    f"({qpos.shape[0]}, {model.nv})."
                )
            warm0 = warm[0].copy()
        else:
            warm0 = np.zeros(model.nv, dtype=float)

    return SavedTrajectory(
        qpos0=qpos[0].copy(),
        qvel0=qvel[0].copy(),
        act0=act0,
        qacc_warmstart0=warm0,
        ctrl=ctrl.copy(),
        timestep=timestep,
    )


def load_saved_fixed_gain_trajectory(
    path: Path,
    model: mujoco.MjModel,
    *,
    fallback_K_lqi: np.ndarray | None = None,
    fallback_integral_limit: float = 2.0,
) -> SavedTrajectory:
    """Load feedforward torques, desired states, and one constant LQI gain.

    ``fallback_K_lqi`` permits replay of an older archive that predates saving
    ``K_lqi``. The fallback must still be the gain vector computed from the same
    nominal 2 lb model used by the public script.
    """

    basic = load_saved_trajectory(path, model, motion="optimized")
    with np.load(path, allow_pickle=False) as archive:
        qpos = np.asarray(archive["qpos"], dtype=float)
        qvel = np.asarray(archive["qvel"], dtype=float)
        if model.na:
            act = np.asarray(archive["act"], dtype=float)
        else:
            act = np.zeros((qpos.shape[0], 0), dtype=float)

        K_lqi = gains_from_archive(archive)
        if K_lqi is None and fallback_K_lqi is not None:
            K_lqi = check_gains(fallback_K_lqi)
        if K_lqi is None:
            raise KeyError(
                "Saved trajectory has no K_lqi. Re-run the optimizer or provide "
                "the nominal gains as fallback_K_lqi."
            )

        if "integral_limit" in archive.files:
            integral_limit = float(
                np.asarray(archive["integral_limit"]).reshape(())
            )
        else:
            integral_limit = float(fallback_integral_limit)
        if integral_limit <= 0.0:
            raise ValueError("integral_limit must be positive.")

    return SavedTrajectory(
        qpos0=basic.qpos0,
        qvel0=basic.qvel0,
        act0=basic.act0,
        qacc_warmstart0=basic.qacc_warmstart0,
        ctrl=basic.ctrl,
        timestep=basic.timestep,
        nominal_qpos=qpos,
        nominal_qvel=qvel,
        nominal_act=act,
        K_lqi=K_lqi.copy(),
        integral_limit=integral_limit,
    )


def reset_to_start(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    trajectory: SavedTrajectory,
) -> None:
    """Reset MuJoCo exactly to the trajectory's saved initial state."""

    mujoco.mj_resetData(model, data)
    data.qpos[:] = trajectory.qpos0
    data.qvel[:] = trajectory.qvel0
    if model.na:
        data.act[:] = trajectory.act0
    data.qacc_warmstart[:] = trajectory.qacc_warmstart0
    data.ctrl[:] = 0.0
    data.time = 0.0
    mujoco.mj_forward(model, data)


def replay_in_viewer(
    model: mujoco.MjModel,
    trajectory: SavedTrajectory,
    *,
    loop: bool = True,
    speed: float = 1.0,
    pause_between_loops: float = 0.5,
) -> None:
    """Replay saved torques open loop in the passive viewer."""

    if speed <= 0.0:
        raise ValueError("Playback speed must be positive.")
    if pause_between_loops < 0.0:
        raise ValueError("Loop pause cannot be negative.")

    import mujoco.viewer

    data = mujoco.MjData(model)
    reset_to_start(model, data, trajectory)

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        viewer.cam.distance = 3.5
        viewer.cam.elevation = -12.0
        viewer.cam.azimuth = 120.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.5]

        while viewer.is_running():
            reset_to_start(model, data, trajectory)
            viewer.cam.lookat[0:2] = data.qpos[0:2]
            viewer.sync()

            replay_start = wall_time.perf_counter()
            for step_index, command in enumerate(trajectory.ctrl, start=1):
                if not viewer.is_running():
                    return

                data.ctrl[:] = command
                step_control(model, data)
                viewer.cam.lookat[0:2] = data.qpos[0:2]

                target_wall_time = (
                    replay_start + step_index * trajectory.timestep / speed
                )
                remaining = target_wall_time - wall_time.perf_counter()
                if remaining > 0.0:
                    wall_time.sleep(remaining)
                viewer.sync()

            if not loop:
                while viewer.is_running():
                    viewer.sync()
                    wall_time.sleep(0.02)
                return

            pause_end = wall_time.perf_counter() + pause_between_loops
            while viewer.is_running() and wall_time.perf_counter() < pause_end:
                viewer.sync()
                wall_time.sleep(0.02)
