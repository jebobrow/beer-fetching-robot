"""Generate a feasible nominal trajectory with the existing LQI gains.

The nominal rollout runs the controller every 5 ms control interval (several
1 ms MuJoCo steps with the command held), as the balance script does.  The
wheel controller is applied to errors about a moving static-
equilibrium reference, while the arm uses equilibrium holding torque plus a
PD tracking correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from model.dynamics import WHEEL_MOTOR_SHARE
from model.gain_schedule import check_gains, gains_at

try:
    import mujoco
except ModuleNotFoundError:
    mujoco = None

from optimization.equilibrium import (
    StaticEquilibrium,
    get_model_addresses,
)
from optimization.mujoco_state import (
    StateTrajectory,
    allocate_trajectory,
    control_dt,
    require_mujoco,
    set_data_state,
    step_control,
)


@dataclass(frozen=True)
class ReferenceTrajectory:
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    time: np.ndarray
    arm_angle: np.ndarray
    arm_rate: np.ndarray
    pitch: np.ndarray
    pitch_rate: np.ndarray
    yaw: np.ndarray
    yaw_rate: np.ndarray
    balance_position: np.ndarray
    balance_velocity: np.ndarray
    pre_hold_time: float
    move_time: float

    @property
    def intervals(self) -> int:
        return int(self.ctrl.shape[0])


@dataclass(frozen=True)
class NominalDiagnostics:
    maximum_abs_pitch: float
    maximum_abs_pitch_error: float
    maximum_abs_yaw_error: float
    final_state_error_norm: float
    final_wheel_control_norm: float
    final_arm_control_error: float
    position_integral: float
    saturated_wheel_steps: int


def minimum_jerk_profile(
    time: np.ndarray,
    *,
    pre_hold_time: float,
    move_time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return minimum-jerk progress and progress rate.

    Progress is zero during the initial hold, transitions from zero to one over
    ``move_time``, and remains one afterward.
    """
    time = np.asarray(time, dtype=float)
    if pre_hold_time < 0.0:
        raise ValueError("pre_hold_time cannot be negative")
    if move_time <= 0.0:
        raise ValueError("move_time must be positive")

    r = np.clip((time - pre_hold_time) / move_time, 0.0, 1.0)
    s = 10.0 * r**3 - 15.0 * r**4 + 6.0 * r**5
    sdot = np.zeros_like(r)
    active = (time > pre_hold_time) & (time < pre_hold_time + move_time)
    ra = r[active]
    sdot[active] = (
        30.0 * ra**2 - 60.0 * ra**3 + 30.0 * ra**4
    ) / move_time
    return s, sdot


def _pitch_from_qpos(qpos: np.ndarray) -> float:
    """Return ZYX pitch without assuming yaw is zero."""
    w, x, y, z = qpos[3:7]
    sine_pitch = 2.0 * (w * y - z * x)
    return float(np.arcsin(np.clip(sine_pitch, -1.0, 1.0)))


def _yaw_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    body_x_x = 1.0 - 2.0 * (y * y + z * z)
    body_x_y = 2.0 * (x * y + w * z)
    return float(np.arctan2(body_x_y, body_x_x))


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _yaw_pitch_quaternion(yaw: float, pitch: float) -> np.ndarray:
    """Quaternion for world-Z yaw followed by body-Y pitch (w, x, y, z)."""
    cy = np.cos(0.5 * yaw)
    sy = np.sin(0.5 * yaw)
    cp = np.cos(0.5 * pitch)
    sp = np.sin(0.5 * pitch)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=float)


def _interpolate_equilibrium_quantity(
    arm_query: np.ndarray,
    equilibria: list[StaticEquilibrium],
    values: np.ndarray,
) -> np.ndarray:
    arm_grid = np.array([item.arm_angle for item in equilibria], dtype=float)
    order = np.argsort(arm_grid)
    return np.interp(arm_query, arm_grid[order], np.asarray(values)[order])


def build_reference_trajectory(
    model,
    equilibria: list[StaticEquilibrium],
    *,
    pre_hold_time: float,
    move_time: float,
    settle_time: float,
    dt: float,
    wheel_radius: float,
    track_width: float,
    yaw_initial: float = 0.0,
    yaw_final: float = 0.0,
) -> ReferenceTrajectory:
    """Create a smooth arm-and-yaw path through the static equilibria.

    Arm angle and yaw use the same minimum-jerk progress variable. Static
    pitch, height, and arm holding torque are interpolated from the equilibrium
    path. Differential wheel angles represent the requested in-place yaw.
    """
    require_mujoco()
    if pre_hold_time < 0.0 or settle_time < 0.0:
        raise ValueError("hold and settle times cannot be negative")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if wheel_radius <= 0.0 or track_width <= 0.0:
        raise ValueError("wheel_radius and track_width must be positive")

    total_time = pre_hold_time + move_time + settle_time
    intervals = int(round(total_time / dt))
    if intervals < 2:
        raise ValueError("trajectory must contain at least two intervals")

    time = np.arange(intervals + 1, dtype=float) * dt
    time[-1] = total_time

    initial = equilibria[0]
    final = equilibria[-1]
    progress, _ = minimum_jerk_profile(
        time, pre_hold_time=pre_hold_time, move_time=move_time
    )
    arm_angle = initial.arm_angle + progress * (final.arm_angle - initial.arm_angle)
    yaw = float(yaw_initial) + progress * (float(yaw_final) - float(yaw_initial))

    pitch_values = np.array([item.pitch for item in equilibria], dtype=float)
    z_values = np.array([item.chassis_z for item in equilibria], dtype=float)
    addresses = get_model_addresses(model)
    arm_torque_values = np.array(
        [item.control[addresses.arm_motor] for item in equilibria], dtype=float
    )

    pitch = _interpolate_equilibrium_quantity(arm_angle, equilibria, pitch_values)
    chassis_z = _interpolate_equilibrium_quantity(arm_angle, equilibria, z_values)
    arm_hold = _interpolate_equilibrium_quantity(
        arm_angle, equilibria, arm_torque_values
    )

    qpos = np.zeros((intervals + 1, model.nq), dtype=float)
    qvel = np.zeros((intervals + 1, model.nv), dtype=float)
    act = np.zeros((intervals + 1, model.na), dtype=float)
    ctrl = np.zeros((intervals, model.nu), dtype=float)

    # Small translation caused by the changing equilibrium pitch. Integrate it
    # along the current heading while the robot turns.
    rolling_displacement = wheel_radius * (pitch - initial.pitch)
    base_x = np.zeros(intervals + 1, dtype=float)
    base_y = np.zeros(intervals + 1, dtype=float)
    ds = np.diff(rolling_displacement)
    yaw_mid = 0.5 * (yaw[:-1] + yaw[1:])
    base_x[1:] = np.cumsum(ds * np.cos(yaw_mid))
    base_y[1:] = np.cumsum(ds * np.sin(yaw_mid))

    # Positive yaw: left wheel backward, right wheel forward.
    turn_angle = (0.5 * track_width / wheel_radius) * (yaw - float(yaw_initial))

    for index in range(intervals + 1):
        qpos[index, 0:3] = (base_x[index], base_y[index], chassis_z[index])
        qpos[index, 3:7] = _yaw_pitch_quaternion(
            float(yaw[index]), float(pitch[index])
        )
        qpos[index, addresses.left_wheel_qpos] = -turn_angle[index]
        qpos[index, addresses.right_wheel_qpos] = turn_angle[index]
        qpos[index, addresses.arm_qpos] = arm_angle[index]

    # Quaternion-aware finite differences produce tangent velocities.
    for index in range(intervals + 1):
        if index == 0:
            first, second, denominator = 0, 1, dt
        elif index == intervals:
            first, second, denominator = intervals - 1, intervals, dt
        else:
            first, second, denominator = index - 1, index + 1, 2.0 * dt
        mujoco.mj_differentiatePos(
            model, qvel[index], denominator, qpos[first], qpos[second]
        )

    qvel[0] = 0.0
    qvel[-1] = 0.0

    for index in range(intervals):
        ctrl[index, addresses.left_motor] = 0.0
        ctrl[index, addresses.right_motor] = 0.0
        ctrl[index, addresses.arm_motor] = arm_hold[index]

    # MuJoCo gyro/free-joint rotational velocities are body-frame rates.
    pitch_rate = qvel[:, 4]
    yaw_rate = qvel[:, 5]
    balance_position = wheel_radius * pitch
    balance_velocity = wheel_radius * pitch_rate

    return ReferenceTrajectory(
        qpos=qpos,
        qvel=qvel,
        act=act,
        ctrl=ctrl,
        time=time,
        arm_angle=arm_angle,
        arm_rate=qvel[:, addresses.arm_dof],
        pitch=pitch,
        pitch_rate=pitch_rate,
        yaw=yaw,
        yaw_rate=yaw_rate,
        balance_position=balance_position,
        balance_velocity=balance_velocity,
        pre_hold_time=float(pre_hold_time),
        move_time=float(move_time),
    )

def _sensor_address(model, name: str) -> int:
    identifier = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if identifier < 0:
        raise RuntimeError(f"MuJoCo sensor not found: {name}")
    return int(model.sensor_adr[identifier])


def _record_state(trajectory: StateTrajectory, index: int, data) -> None:
    trajectory.qpos[index] = data.qpos
    trajectory.qvel[index] = data.qvel
    if data.act.size:
        trajectory.act[index] = data.act
    trajectory.time[index] = data.time
    if trajectory.qacc_warmstart is not None:
        trajectory.qacc_warmstart[index] = data.qacc_warmstart


def rollout_feedback_segment(
    model,
    reference: ReferenceTrajectory,
    *,
    start_index: int,
    end_index: int,
    initial_qpos: np.ndarray,
    initial_qvel: np.ndarray,
    initial_act: np.ndarray,
    initial_ctrl: np.ndarray,
    initial_qacc_warmstart: np.ndarray,
    K_lqi: np.ndarray,
    robot: Mapping[str, float],
    control_parameters: Mapping[str, float],
    dt: float,
    integral_limit: float = 2.0,
    fall_angle_radians: float = np.radians(75.0),
    initial_position_integral: float = 0.0,
) -> tuple[StateTrajectory, NominalDiagnostics]:
    """Run the existing feedback controller over part of a reference.

    ``start_index`` and ``end_index`` are state indices in the full reference;
    controls are generated for intervals ``start_index`` through
    ``end_index - 1``.  This function is used for the full controller nominal
    and for the CAD feedback-settling phase after the optimized motion.
    """
    require_mujoco()
    if not (0 <= start_index < end_index <= reference.intervals):
        raise ValueError(
            "Expected 0 <= start_index < end_index <= reference.intervals"
        )
    if abs(control_dt(model) - float(dt)) > 1e-12:
        raise ValueError(
            "Controller dt must equal the control interval of the model"
        )

    K_lqi = check_gains(K_lqi)  # fixed vector or GainSchedule

    addresses = get_model_addresses(model)
    data = mujoco.MjData(model)
    set_data_state(
        model,
        data,
        initial_qpos,
        initial_qvel,
        initial_act,
        time=float(reference.time[start_index]),
        ctrl=initial_ctrl,
        qacc_warmstart=initial_qacc_warmstart,
        forward=True,
    )

    gyro_address = _sensor_address(model, "imu_gyro")
    left_position_address = _sensor_address(model, "left_wheel_pos")
    right_position_address = _sensor_address(model, "right_wheel_pos")
    left_velocity_address = _sensor_address(model, "left_wheel_vel")
    right_velocity_address = _sensor_address(model, "right_wheel_vel")
    arm_position_address = _sensor_address(model, "arm_pos")
    arm_velocity_address = _sensor_address(model, "arm_vel")

    intervals = end_index - start_index
    trajectory = allocate_trajectory(model, intervals)
    _record_state(trajectory, 0, data)

    position_integral = float(np.clip(
        initial_position_integral,
        -integral_limit,
        integral_limit,
    ))
    max_pitch = 0.0
    max_pitch_error = 0.0
    max_yaw_error = 0.0
    saturated_wheel_steps = 0

    max_wheel_torque = float(robot["max_wheel_torque"])
    max_arm_torque = float(robot["max_arm_torque"])

    # One sample of delay: the feedback computed at a tick is applied over
    # the next interval. The feedforward (reference.ctrl) is known ahead and
    # is applied on time. ``pending_feedback`` is the feedback being applied
    # now; at the start it is whatever the initial command adds to the
    # reference.
    pending_feedback = (
        np.asarray(initial_ctrl, dtype=float) - reference.ctrl[start_index]
    )

    for local_index in range(intervals):
        reference_index = start_index + local_index

        # The command for this interval: feedforward plus the feedback
        # computed at the previous tick. Its total wheel feedback is the
        # delay state of the LQI law below.
        command = reference.ctrl[reference_index] + pending_feedback
        command[addresses.arm_motor] = float(np.clip(
            command[addresses.arm_motor], -max_arm_torque, max_arm_torque
        ))
        command = np.clip(
            command,
            model.actuator_ctrlrange[:, 0],
            model.actuator_ctrlrange[:, 1],
        )
        applied_total = float(
            command[addresses.left_motor]
            - reference.ctrl[reference_index, addresses.left_motor]
            + command[addresses.right_motor]
            - reference.ctrl[reference_index, addresses.right_motor]
        )

        pitch = _pitch_from_qpos(data.qpos)
        yaw = _yaw_from_qpos(data.qpos)
        pitch_rate = float(data.sensordata[gyro_address + 1])
        yaw_rate = float(data.sensordata[gyro_address + 2])
        arm_angle = float(data.sensordata[arm_position_address])
        arm_rate = float(data.sensordata[arm_velocity_address])

        mean_wheel_angle = 0.5 * (
            float(data.sensordata[left_position_address])
            + float(data.sensordata[right_position_address])
        )
        mean_wheel_rate = 0.5 * (
            float(data.sensordata[left_velocity_address])
            + float(data.sensordata[right_velocity_address])
        )
        balance_position = robot["wheel_radius"] * (mean_wheel_angle + pitch)
        balance_velocity = robot["wheel_radius"] * (
            mean_wheel_rate + pitch_rate
        )

        position_error = (
            balance_position - reference.balance_position[reference_index]
        )
        velocity_error = (
            balance_velocity - reference.balance_velocity[reference_index]
        )
        pitch_error = pitch - reference.pitch[reference_index]
        pitch_rate_error = pitch_rate - reference.pitch_rate[reference_index]

        candidate_integral = float(np.clip(
            position_integral + position_error * dt,
            -integral_limit,
            integral_limit,
        ))
        state_aug = np.array([
            position_error,
            velocity_error,
            pitch_error,
            pitch_rate_error,
            candidate_integral,
        ])
        # -K s is the total axle torque; each motor gets its share.
        K = gains_at(K_lqi, arm_angle)
        wheel_unsaturated = WHEEL_MOTOR_SHARE * float(
            -K[:5] @ state_aug - K[5] * applied_total
        )

        yaw_error = _wrap_angle(yaw - reference.yaw[reference_index])
        yaw_rate_error = yaw_rate - reference.yaw_rate[reference_index]
        yaw_torque = (
            control_parameters["kp_yaw"] * yaw_error
            + control_parameters["kd_yaw"] * yaw_rate_error
        )
        left_unsaturated = wheel_unsaturated + yaw_torque
        right_unsaturated = wheel_unsaturated - yaw_torque

        ctrl_left = float(np.clip(
            left_unsaturated, -max_wheel_torque, max_wheel_torque
        ))
        ctrl_right = float(np.clip(
            right_unsaturated, -max_wheel_torque, max_wheel_torque
        ))

        if (
            abs(ctrl_left - left_unsaturated) > 1e-12
            or abs(ctrl_right - right_unsaturated) > 1e-12
        ):
            saturated_wheel_steps += 1
        else:
            position_integral = candidate_integral

        arm_error = reference.arm_angle[reference_index] - arm_angle
        arm_rate_error = reference.arm_rate[reference_index] - arm_rate
        arm_feedback = (
            control_parameters["arm_kp"] * arm_error
            + control_parameters["arm_kd"] * arm_rate_error
        )

        new_feedback = np.zeros(model.nu, dtype=float)
        new_feedback[addresses.left_motor] = ctrl_left
        new_feedback[addresses.right_motor] = ctrl_right
        new_feedback[addresses.arm_motor] = arm_feedback

        pending_feedback = new_feedback

        trajectory.ctrl[local_index] = command
        data.ctrl[:] = command
        step_control(model, data)
        trajectory.actuator_force[local_index] = data.actuator_force
        _record_state(trajectory, local_index + 1, data)

        next_reference_index = reference_index + 1
        current_pitch = _pitch_from_qpos(data.qpos)
        current_reference_pitch = reference.pitch[next_reference_index]
        current_yaw = _yaw_from_qpos(data.qpos)
        current_yaw_error = _wrap_angle(
            current_yaw - reference.yaw[next_reference_index]
        )
        max_pitch = max(max_pitch, abs(current_pitch))
        max_pitch_error = max(
            max_pitch_error,
            abs(current_pitch - current_reference_pitch),
        )
        max_yaw_error = max(max_yaw_error, abs(current_yaw_error))

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.qacc))
        ):
            raise RuntimeError(
                f"Feedback rollout became non-finite at t={data.time:.3f} s"
            )
        if abs(current_pitch) > fall_angle_radians:
            if data.time <= reference.pre_hold_time + 1e-12:
                phase = "initial equilibrium hold"
            elif data.time <= (
                reference.pre_hold_time + reference.move_time + 1e-12
            ):
                phase = "commanded motion"
            else:
                phase = "final settling"
            raise RuntimeError(
                "Feedback rollout fell during the "
                f"{phase}: t={data.time:.3f} s, "
                f"pitch={np.degrees(current_pitch):+.2f} deg, "
                f"pitch error="
                f"{np.degrees(current_pitch-current_reference_pitch):+.2f} deg, "
                f"wheel command=[{ctrl_left:+.3f}, {ctrl_right:+.3f}] N m."
            )

    from optimization.mujoco_state import state_difference

    final_error = state_difference(
        model,
        reference.qpos[end_index],
        reference.qvel[end_index],
        reference.act[end_index],
        trajectory.qpos[-1],
        trajectory.qvel[-1],
        trajectory.act[-1],
    )
    final_wheel_control = trajectory.ctrl[
        -1, [addresses.left_motor, addresses.right_motor]
    ]
    final_arm_error = (
        trajectory.ctrl[-1, addresses.arm_motor]
        - reference.ctrl[end_index - 1, addresses.arm_motor]
    )
    diagnostics = NominalDiagnostics(
        maximum_abs_pitch=max_pitch,
        maximum_abs_pitch_error=max_pitch_error,
        maximum_abs_yaw_error=max_yaw_error,
        final_state_error_norm=float(np.linalg.norm(final_error)),
        final_wheel_control_norm=float(np.linalg.norm(final_wheel_control)),
        final_arm_control_error=float(final_arm_error),
        position_integral=float(position_integral),
        saturated_wheel_steps=int(saturated_wheel_steps),
    )
    return trajectory, diagnostics


def generate_controller_nominal(
    model,
    reference: ReferenceTrajectory,
    initial_equilibrium: StaticEquilibrium,
    *,
    K_lqi: np.ndarray,
    robot: Mapping[str, float],
    control_parameters: Mapping[str, float],
    dt: float,
    integral_limit: float = 2.0,
    fall_angle_radians: float = np.radians(75.0),
) -> tuple[StateTrajectory, NominalDiagnostics]:
    """Generate the full feasible controller baseline trajectory."""
    return rollout_feedback_segment(
        model,
        reference,
        start_index=0,
        end_index=reference.intervals,
        initial_qpos=reference.qpos[0],
        initial_qvel=reference.qvel[0],
        initial_act=initial_equilibrium.act,
        initial_ctrl=initial_equilibrium.control,
        initial_qacc_warmstart=initial_equilibrium.qacc_warmstart,
        K_lqi=K_lqi,
        robot=robot,
        control_parameters=control_parameters,
        dt=dt,
        integral_limit=integral_limit,
        fall_angle_radians=fall_angle_radians,
        initial_position_integral=0.0,
    )
