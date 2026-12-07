"""Pure numerical checks for CAD full-move phase selection."""

import numpy as np

from optimization.hybrid_trajectory import (
    build_hybrid_trajectory,
    compute_trajectory_phases,
    slice_reference_trajectory,
    slice_state_trajectory,
)
from optimization.mujoco_state import StateTrajectory
from optimization.nominal_trajectory import ReferenceTrajectory, minimum_jerk_profile


def make_reference(dt=0.1, pre=0.5, move=2.0, settle=1.0):
    intervals = int(round((pre + move + settle) / dt))
    states = intervals + 1
    time = np.arange(states, dtype=float) * dt
    progress, rate = minimum_jerk_profile(
        time,
        pre_hold_time=pre,
        move_time=move,
    )
    qpos = np.zeros((states, 2))
    qvel = np.zeros((states, 2))
    act = np.zeros((states, 0))
    ctrl = np.zeros((intervals, 3))
    arm = 1.0 - 0.4 * progress
    yaw = 0.8 * progress
    return ReferenceTrajectory(
        qpos=qpos,
        qvel=qvel,
        act=act,
        ctrl=ctrl,
        time=time,
        arm_angle=arm,
        arm_rate=-0.4 * rate,
        pitch=np.zeros(states),
        pitch_rate=np.zeros(states),
        yaw=yaw,
        yaw_rate=0.8 * rate,
        balance_position=np.zeros(states),
        balance_velocity=np.zeros(states),
        pre_hold_time=pre,
        move_time=move,
    )


def test_phase_indices_use_complete_move_time():
    reference = make_reference()
    phases = compute_trajectory_phases(reference, 0.1)
    assert phases.command_start_index == 5
    assert phases.command_end_index == 25
    assert phases.optimization_start_index == phases.command_start_index
    assert phases.optimization_end_index == phases.command_end_index
    assert phases.pre_hold_intervals == 5
    assert phases.move_intervals == 20
    assert phases.settle_intervals == 10
    assert np.isclose(phases.move_start_time, 0.5)
    assert np.isclose(phases.move_end_time, 2.5)


def test_reference_slice_contains_complete_commanded_move():
    reference = make_reference()
    phases = compute_trajectory_phases(reference, 0.1)
    sliced = slice_reference_trajectory(
        reference,
        phases.move_start_index,
        phases.move_end_index,
    )
    assert sliced.intervals == phases.move_intervals
    assert np.isclose(sliced.time[0], 0.5)
    assert np.isclose(sliced.time[-1], 2.5)
    assert sliced.pre_hold_time == 0.0
    assert np.isclose(sliced.move_time, 2.0)


def test_state_slice_preserves_absolute_time_and_control_alignment():
    intervals = 35
    qpos = np.arange((intervals + 1) * 2, dtype=float).reshape(intervals + 1, 2)
    trajectory = StateTrajectory(
        qpos=qpos,
        qvel=np.zeros((intervals + 1, 2)),
        act=np.zeros((intervals + 1, 0)),
        ctrl=np.arange(intervals * 3, dtype=float).reshape(intervals, 3),
        time=np.arange(intervals + 1, dtype=float) * 0.1,
        actuator_force=np.zeros((intervals, 3)),
        qacc_warmstart=np.zeros((intervals + 1, 2)),
    )
    sliced = slice_state_trajectory(trajectory, 5, 25)
    assert sliced.intervals == 20
    assert np.array_equal(sliced.qpos[0], trajectory.qpos[5])
    assert np.array_equal(sliced.qpos[-1], trajectory.qpos[25])
    assert np.array_equal(sliced.ctrl[0], trajectory.ctrl[5])
    assert np.array_equal(sliced.ctrl[-1], trajectory.ctrl[24])
    assert np.isclose(sliced.time[0], 0.5)
    assert np.isclose(sliced.time[-1], 2.5)


def test_hybrid_assembly_places_prehold_move_and_settle(monkeypatch):
    import optimization.hybrid_trajectory as hybrid_module

    class Model:
        nq = 2
        nv = 2
        na = 0
        nu = 3

    model = Model()
    reference = make_reference(dt=0.02, pre=0.2, move=0.4, settle=0.2)
    phases = compute_trajectory_phases(reference, 0.02)
    total = reference.intervals

    nominal = StateTrajectory(
        qpos=np.column_stack((np.arange(total + 1), np.zeros(total + 1))),
        qvel=np.zeros((total + 1, 2)),
        act=np.zeros((total + 1, 0)),
        ctrl=np.full((total, 3), 10.0),
        time=reference.time.copy(),
        actuator_force=np.full((total, 3), 11.0),
        qacc_warmstart=np.full((total + 1, 2), 12.0),
    )
    optimized_move = StateTrajectory(
        qpos=np.full((phases.move_intervals + 1, 2), 20.0),
        qvel=np.full((phases.move_intervals + 1, 2), 21.0),
        act=np.zeros((phases.move_intervals + 1, 0)),
        ctrl=np.full((phases.move_intervals, 3), 22.0),
        time=reference.time[
            phases.move_start_index : phases.move_end_index + 1
        ].copy(),
        actuator_force=np.full((phases.move_intervals, 3), 23.0),
        qacc_warmstart=np.full((phases.move_intervals + 1, 2), 24.0),
    )

    settling = StateTrajectory(
        qpos=np.full((phases.settle_intervals + 1, 2), 30.0),
        qvel=np.full((phases.settle_intervals + 1, 2), 31.0),
        act=np.zeros((phases.settle_intervals + 1, 0)),
        ctrl=np.full((phases.settle_intervals, 3), 32.0),
        time=reference.time[phases.move_end_index :].copy(),
        actuator_force=np.full((phases.settle_intervals, 3), 33.0),
        qacc_warmstart=np.full((phases.settle_intervals + 1, 2), 34.0),
    )

    monkeypatch.setattr(
        hybrid_module,
        "rollout_feedback_segment",
        lambda *args, **kwargs: (settling, None),
    )
    assembled, diagnostics = build_hybrid_trajectory(
        model,
        reference,
        nominal,
        optimized_move,
        phases,
        K_lqi=np.zeros(6),
        robot={},
        control_parameters={},
        dt=0.02,
        integral_limit=1.0,
        fall_angle_radians=1.0,
    )

    start = phases.move_start_index
    end = phases.move_end_index
    assert diagnostics is None
    assert np.all(assembled.ctrl[:start] == 10.0)
    assert np.all(assembled.ctrl[start:end] == 22.0)
    assert np.all(assembled.ctrl[end:] == 32.0)
    assert np.all(assembled.qpos[start:end] == 20.0)
    assert np.all(assembled.qpos[end:] == 30.0)
