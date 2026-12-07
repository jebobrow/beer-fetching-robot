"""CAD feedback/iLQR/feedback trajectory assembly.

Every motion is divided automatically from the existing timing settings:

* ``pre_hold_time``: feedback controller,
* ``move_time``: full commanded-motion iLQR,
* ``settle_time``: feedback controller from the optimized handoff.

No separate optimization start time, end time, or active-rate threshold is
configured.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from optimization.mujoco_state import StateTrajectory, allocate_trajectory
from optimization.nominal_trajectory import (
    NominalDiagnostics,
    ReferenceTrajectory,
    rollout_feedback_segment,
)


@dataclass(frozen=True)
class TrajectoryPhases:
    """State indices separating feedback, iLQR, and feedback phases."""

    command_start_index: int
    command_end_index: int
    optimization_start_index: int
    optimization_end_index: int
    total_intervals: int
    command_start_time: float
    command_end_time: float
    optimization_start_time: float
    optimization_end_time: float

    @property
    def move_start_index(self) -> int:
        return self.optimization_start_index

    @property
    def move_end_index(self) -> int:
        return self.optimization_end_index

    @property
    def move_start_time(self) -> float:
        return self.optimization_start_time

    @property
    def move_end_time(self) -> float:
        return self.optimization_end_time

    @property
    def move_intervals(self) -> int:
        return self.optimization_end_index - self.optimization_start_index

    @property
    def pre_hold_intervals(self) -> int:
        return self.optimization_start_index

    @property
    def settle_intervals(self) -> int:
        return self.total_intervals - self.optimization_end_index


def compute_trajectory_phases(
    reference: ReferenceTrajectory,
    dt: float,
) -> TrajectoryPhases:
    """Use feedback for pre-hold and settling and iLQR for all of move_time."""
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    command_start_time = float(reference.pre_hold_time)
    command_end_time = float(reference.pre_hold_time + reference.move_time)
    command_start_index = int(round(command_start_time / dt))
    command_end_index = int(round(command_end_time / dt))

    if not (
        0 <= command_start_index
        < command_end_index
        <= reference.intervals
    ):
        raise ValueError(
            "Derived command indices are outside the reference trajectory: "
            f"start={command_start_index}, end={command_end_index}, "
            f"total={reference.intervals}"
        )

    time_tolerance = max(1.0e-10, 0.25 * dt)
    if (
        abs(float(reference.time[command_start_index]) - command_start_time)
        > time_tolerance
    ):
        raise ValueError("pre_hold_time is not aligned with the timestep")
    if (
        abs(float(reference.time[command_end_index]) - command_end_time)
        > time_tolerance
    ):
        raise ValueError(
            "pre_hold_time + move_time is not aligned with the timestep"
        )

    # The CAD revision deliberately optimizes the complete commanded move.
    optimization_start_index = command_start_index
    optimization_end_index = command_end_index

    return TrajectoryPhases(
        command_start_index=command_start_index,
        command_end_index=command_end_index,
        optimization_start_index=optimization_start_index,
        optimization_end_index=optimization_end_index,
        total_intervals=reference.intervals,
        command_start_time=command_start_time,
        command_end_time=command_end_time,
        optimization_start_time=command_start_time,
        optimization_end_time=command_end_time,
    )


def slice_state_trajectory(
    trajectory: StateTrajectory,
    start_index: int,
    end_index: int,
) -> StateTrajectory:
    """Extract state indices ``start_index:end_index`` inclusively."""
    if not (0 <= start_index < end_index <= trajectory.intervals):
        raise ValueError(
            "Expected 0 <= start_index < end_index <= trajectory.intervals"
        )
    return StateTrajectory(
        qpos=trajectory.qpos[start_index : end_index + 1].copy(),
        qvel=trajectory.qvel[start_index : end_index + 1].copy(),
        act=trajectory.act[start_index : end_index + 1].copy(),
        ctrl=trajectory.ctrl[start_index:end_index].copy(),
        time=trajectory.time[start_index : end_index + 1].copy(),
        actuator_force=(
            None
            if trajectory.actuator_force is None
            else trajectory.actuator_force[start_index:end_index].copy()
        ),
        qacc_warmstart=(
            None
            if trajectory.qacc_warmstart is None
            else trajectory.qacc_warmstart[start_index : end_index + 1].copy()
        ),
    )


def slice_reference_trajectory(
    reference: ReferenceTrajectory,
    start_index: int,
    end_index: int,
) -> ReferenceTrajectory:
    """Extract the complete commanded-move reference used by iLQR."""
    if not (0 <= start_index < end_index <= reference.intervals):
        raise ValueError(
            "Expected 0 <= start_index < end_index <= reference.intervals"
        )
    states = slice(start_index, end_index + 1)
    controls = slice(start_index, end_index)
    return ReferenceTrajectory(
        qpos=reference.qpos[states].copy(),
        qvel=reference.qvel[states].copy(),
        act=reference.act[states].copy(),
        ctrl=reference.ctrl[controls].copy(),
        time=reference.time[states].copy(),
        arm_angle=reference.arm_angle[states].copy(),
        arm_rate=reference.arm_rate[states].copy(),
        pitch=reference.pitch[states].copy(),
        pitch_rate=reference.pitch_rate[states].copy(),
        yaw=reference.yaw[states].copy(),
        yaw_rate=reference.yaw_rate[states].copy(),
        balance_position=reference.balance_position[states].copy(),
        balance_velocity=reference.balance_velocity[states].copy(),
        pre_hold_time=0.0,
        move_time=float(reference.time[end_index] - reference.time[start_index]),
    )


def build_hybrid_trajectory(
    model,
    reference: ReferenceTrajectory,
    nominal: StateTrajectory,
    optimized_move: StateTrajectory,
    phases: TrajectoryPhases,
    *,
    K_lqi: np.ndarray,
    robot: Mapping[str, float],
    control_parameters: Mapping[str, float],
    dt: float,
    integral_limit: float,
    fall_angle_radians: float,
) -> tuple[StateTrajectory, Optional[NominalDiagnostics]]:
    """Combine feedback pre-hold, full optimized move, and feedback settling.

    The post-iLQR LQI position integral is reset at the handoff because it is
    controller memory rather than a physical MuJoCo state.
    """
    start = phases.optimization_start_index
    end = phases.optimization_end_index
    if optimized_move.intervals != phases.move_intervals:
        raise ValueError(
            "optimized_move interval count does not match move_time"
        )

    hybrid = allocate_trajectory(model, reference.intervals)
    hybrid.time[:] = reference.time

    # Phase 1: feedback pre-hold.
    hybrid.qpos[: start + 1] = nominal.qpos[: start + 1]
    hybrid.qvel[: start + 1] = nominal.qvel[: start + 1]
    hybrid.act[: start + 1] = nominal.act[: start + 1]
    hybrid.ctrl[:start] = nominal.ctrl[:start]
    if hybrid.actuator_force is not None and nominal.actuator_force is not None:
        hybrid.actuator_force[:start] = nominal.actuator_force[:start]
    if hybrid.qacc_warmstart is not None and nominal.qacc_warmstart is not None:
        hybrid.qacc_warmstart[: start + 1] = nominal.qacc_warmstart[: start + 1]

    # Phase 2: complete iLQR-refined commanded move.
    hybrid.qpos[start : end + 1] = optimized_move.qpos
    hybrid.qvel[start : end + 1] = optimized_move.qvel
    hybrid.act[start : end + 1] = optimized_move.act
    hybrid.ctrl[start:end] = optimized_move.ctrl
    if (
        hybrid.actuator_force is not None
        and optimized_move.actuator_force is not None
    ):
        hybrid.actuator_force[start:end] = optimized_move.actuator_force
    if (
        hybrid.qacc_warmstart is not None
        and optimized_move.qacc_warmstart is not None
    ):
        hybrid.qacc_warmstart[start : end + 1] = (
            optimized_move.qacc_warmstart
        )

    # Phase 3: feedback settling.
    settle_diagnostics: Optional[NominalDiagnostics] = None
    if end < reference.intervals:
        initial_ctrl = (
            optimized_move.ctrl[-1]
            if optimized_move.intervals > 0
            else reference.ctrl[end]
        )
        initial_warmstart = (
            np.zeros(model.nv, dtype=float)
            if optimized_move.qacc_warmstart is None
            else optimized_move.qacc_warmstart[-1]
        )
        settling, settle_diagnostics = rollout_feedback_segment(
            model,
            reference,
            start_index=end,
            end_index=reference.intervals,
            initial_qpos=optimized_move.qpos[-1],
            initial_qvel=optimized_move.qvel[-1],
            initial_act=optimized_move.act[-1],
            initial_ctrl=initial_ctrl,
            initial_qacc_warmstart=initial_warmstart,
            K_lqi=K_lqi,
            robot=robot,
            control_parameters=control_parameters,
            dt=dt,
            integral_limit=integral_limit,
            fall_angle_radians=fall_angle_radians,
            initial_position_integral=0.0,
        )
        hybrid.qpos[end:] = settling.qpos
        hybrid.qvel[end:] = settling.qvel
        hybrid.act[end:] = settling.act
        hybrid.ctrl[end:] = settling.ctrl
        if (
            hybrid.actuator_force is not None
            and settling.actuator_force is not None
        ):
            hybrid.actuator_force[end:] = settling.actuator_force
        if (
            hybrid.qacc_warmstart is not None
            and settling.qacc_warmstart is not None
        ):
            hybrid.qacc_warmstart[end:] = settling.qacc_warmstart
        hybrid.time[end:] = settling.time

    return hybrid, settle_diagnostics
