"""Shared keyboard-controlled payload-mismatch viewers.

All three public scripts use the same controls:

* Page Up, Up Arrow, U, or +: add one pound and restart the experiment.
* Page Down, Down Arrow, D, or -: subtract one pound and restart.
* N: restore the nominal 2 lb payload and restart.
* R: replay the currently selected payload case.

Only the MuJoCo plant payload mass and matching sphere inertia change. The
nominal trajectory, feedforward torque sequence, constant LQI gain vector,
fixed arm/yaw gains, and estimator/controller settings do not change.
"""

from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, SimpleQueue
import time as wall_time
from typing import Mapping

try:
    import mujoco
except ModuleNotFoundError:  # Pure controller-law tests do not need MuJoCo.
    mujoco = None

import numpy as np

from config.payload import PayloadConfig, PayloadSweepConfig, POUND_TO_KG
from model.dynamics import WHEEL_MOTOR_SHARE
from model.gain_schedule import check_gains, gains_at
from optimization.mujoco_state import step_control
from optimization.trajectory_replay import SavedTrajectory, reset_to_start


# MuJoCo keyboard codes match GLFW.  Some Lenovo laptop keyboards implement
# Page Up/Page Down as Fn+Up/Fn+Down and report the arrow key instead, so the
# arrow, letter, and +/- aliases intentionally perform the same actions.
KEY_PAGE_UP = 266
KEY_PAGE_DOWN = 267
KEY_UP = 265
KEY_DOWN = 264
KEY_KP_SUBTRACT = 333
KEY_KP_ADD = 334
KEY_EQUAL = ord("=")       # '+' shares this physical key with Shift.
KEY_MINUS = ord("-")
KEY_U = ord("U")
KEY_D = ord("D")
KEY_N = ord("N")
KEY_R = ord("R")

INCREASE_KEYS = frozenset((KEY_PAGE_UP, KEY_UP, KEY_U, KEY_EQUAL, KEY_KP_ADD))
DECREASE_KEYS = frozenset((KEY_PAGE_DOWN, KEY_DOWN, KEY_D, KEY_MINUS, KEY_KP_SUBTRACT))


@dataclass(frozen=True)
class PayloadCommand:
    action: str


class PayloadKeyboard:
    """Thread-safe key callback and selected payload-mass state."""

    def __init__(self, sweep: PayloadSweepConfig):
        self.sweep = sweep
        self.current_mass_lb = float(sweep.nominal_mass_lb)
        self.commands: SimpleQueue[PayloadCommand] = SimpleQueue()

    def callback(self, keycode: int) -> None:
        keycode = int(keycode)
        if keycode in INCREASE_KEYS:
            self.commands.put(PayloadCommand("increase"))
        elif keycode in DECREASE_KEYS:
            self.commands.put(PayloadCommand("decrease"))
        elif keycode == KEY_N:
            self.commands.put(PayloadCommand("nominal"))
        elif keycode == KEY_R:
            self.commands.put(PayloadCommand("replay"))

    def next_mass(self) -> float | None:
        """Apply queued commands and return a requested restart mass."""

        requested: float | None = None
        while True:
            try:
                command = self.commands.get_nowait()
            except Empty:
                break
            if command.action == "increase":
                self.current_mass_lb = self.sweep.increase(self.current_mass_lb)
                requested = self.current_mass_lb
            elif command.action == "decrease":
                self.current_mass_lb = self.sweep.decrease(self.current_mass_lb)
                requested = self.current_mass_lb
            elif command.action == "nominal":
                self.current_mass_lb = float(self.sweep.nominal_mass_lb)
                requested = self.current_mass_lb
            elif command.action == "replay":
                requested = self.current_mass_lb
        return requested


def print_keyboard_help(sweep: PayloadSweepConfig) -> None:
    print("Viewer keys (same in balance, move_forward, and lift_with_turn):")
    print(
        f"  Page Up / Up / U / +     payload +{sweep.mass_step_lb:g} lb "
        f"(maximum {sweep.maximum_mass_lb:g} lb), then restart"
    )
    print(
        f"  Page Down / Down / D / - payload -{sweep.mass_step_lb:g} lb "
        f"(minimum {sweep.minimum_mass_lb:g} lb), then restart"
    )
    print(f"  N                         nominal {sweep.nominal_mass_lb:g} lb, then restart")
    print("  R                         replay the currently selected payload case")
    print("  Close the viewer window to stop.")


@dataclass(frozen=True)
class ViewerStyleState:
    """Rendering options captured before MuJoCo keyboard shortcuts modify them."""

    flags: np.ndarray
    geomgroup: np.ndarray
    sitegroup: np.ndarray
    jointgroup: np.ndarray
    tendongroup: np.ndarray
    actuatorgroup: np.ndarray
    frame: int
    label: int
    scene_flags: np.ndarray | None


def capture_viewer_style(viewer) -> ViewerStyleState:
    """Capture the initial appearance of a passive viewer.

    MuJoCo's native viewer also handles keyboard shortcuts.  In particular, a
    letter used by this experiment can toggle a built-in visualization mode.
    Restoring this snapshot whenever an experiment restarts keeps the robot's
    colors and rendering options unchanged.
    """

    user_scene = getattr(viewer, "user_scn", None)
    scene_flags = (
        None
        if user_scene is None
        else np.array(user_scene.flags, dtype=np.uint8, copy=True)
    )
    return ViewerStyleState(
        flags=np.array(viewer.opt.flags, dtype=np.uint8, copy=True),
        geomgroup=np.array(viewer.opt.geomgroup, dtype=np.uint8, copy=True),
        sitegroup=np.array(viewer.opt.sitegroup, dtype=np.uint8, copy=True),
        jointgroup=np.array(viewer.opt.jointgroup, dtype=np.uint8, copy=True),
        tendongroup=np.array(viewer.opt.tendongroup, dtype=np.uint8, copy=True),
        actuatorgroup=np.array(viewer.opt.actuatorgroup, dtype=np.uint8, copy=True),
        frame=int(viewer.opt.frame),
        label=int(viewer.opt.label),
        scene_flags=scene_flags,
    )


def restore_viewer_style(viewer, style: ViewerStyleState) -> None:
    """Undo native-viewer visual shortcuts without changing the camera."""

    viewer.opt.flags[:] = style.flags
    viewer.opt.geomgroup[:] = style.geomgroup
    viewer.opt.sitegroup[:] = style.sitegroup
    viewer.opt.jointgroup[:] = style.jointgroup
    viewer.opt.tendongroup[:] = style.tendongroup
    viewer.opt.actuatorgroup[:] = style.actuatorgroup
    viewer.opt.frame = style.frame
    viewer.opt.label = style.label
    user_scene = getattr(viewer, "user_scn", None)
    if user_scene is not None and style.scene_flags is not None:
        user_scene.flags[:] = style.scene_flags


def payload_body_id(model: mujoco.MjModel) -> int:
    identifier = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload")
    if identifier < 0:
        raise RuntimeError(
            "The model has no body named 'payload'. Build it with NOMINAL_PAYLOAD."
        )
    return int(identifier)


def set_payload_mass(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    body_id: int,
    mass_lb: float,
    radius_m: float,
) -> None:
    """Change only the simulated payload mass and solid-sphere inertia."""

    mass_kg = float(mass_lb) * POUND_TO_KG
    inertia = 0.4 * mass_kg * float(radius_m) ** 2
    model.body_mass[body_id] = mass_kg
    model.body_inertia[body_id, :] = inertia
    mujoco.mj_setConst(model, data)


def pitch_from_qpos(qpos: np.ndarray) -> float:
    """Return ZYX pitch without assuming yaw is zero."""

    w, x, y, z = qpos[3:7]
    sine_pitch = 2.0 * (w * y - z * x)
    return float(np.arcsin(np.clip(sine_pitch, -1.0, 1.0)))


def yaw_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    return float(
        np.arctan2(
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (y * y + z * z),
        )
    )


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _named_id(model: mujoco.MjModel, object_type, name: str) -> int:
    identifier = mujoco.mj_name2id(model, object_type, name)
    if identifier < 0:
        raise RuntimeError(f"MuJoCo object not found: {name}")
    return int(identifier)


def _sensor_address(model: mujoco.MjModel, name: str) -> int:
    sensor_id = _named_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return int(model.sensor_adr[sensor_id])


@dataclass(frozen=True)
class TrackingErrors:
    position: float
    velocity: float
    pitch: float
    pitch_rate: float
    yaw: float
    yaw_rate: float
    arm: float
    arm_rate: float


class FixedNominalControlLaw:
    """Constant nominal gains applied around a moving desired trajectory.

    Runtime command:

    ``u = u_feedforward + fixed balance/yaw/arm feedback``

    The six LQI gains (one fixed vector, or a table interpolated at the
    measured arm angle), arm PD gains, and yaw PD gains are the same for the
    entire trajectory and for every selected payload mass. The feedback has
    one control interval of delay: what is computed from the errors at one
    tick is applied over the next interval. The feedforward is applied on
    time.
    """

    def __init__(
        self,
        K_lqi: np.ndarray,
        control_parameters: Mapping[str, float],
        *,
        dt: float,
        integral_limit: float,
        left_motor: int,
        right_motor: int,
        arm_motor: int,
        ctrl_lower: np.ndarray,
        ctrl_upper: np.ndarray,
    ) -> None:
        K = check_gains(K_lqi)
        if dt <= 0.0:
            raise ValueError("dt must be positive.")
        if integral_limit <= 0.0:
            raise ValueError("integral_limit must be positive.")

        self.K = K
        self.cp = dict(control_parameters)
        self.dt = float(dt)
        self.integral_limit = float(integral_limit)
        self.left_motor = int(left_motor)
        self.right_motor = int(right_motor)
        self.arm_motor = int(arm_motor)
        self.ctrl_lower = np.asarray(ctrl_lower, dtype=float).copy()
        self.ctrl_upper = np.asarray(ctrl_upper, dtype=float).copy()
        self.position_integral = 0.0
        self.pending_feedback = np.zeros_like(self.ctrl_lower)

    def reset(self) -> None:
        self.position_integral = 0.0
        self.pending_feedback = np.zeros_like(self.ctrl_lower)

    def compute(
        self,
        feedforward: np.ndarray,
        errors: TrackingErrors,
        arm_angle: float = 0.0,
    ) -> np.ndarray:
        """Return the command for this interval: feedforward plus the
        feedback computed at the previous tick. Then compute the feedback
        from the current errors, to be applied over the next interval."""

        command_ff = np.asarray(feedforward, dtype=float)
        if command_ff.shape != self.ctrl_lower.shape:
            raise ValueError(
                f"feedforward shape {command_ff.shape} does not match "
                f"actuator count {self.ctrl_lower.shape}."
            )

        command = np.clip(
            command_ff + self.pending_feedback, self.ctrl_lower, self.ctrl_upper
        )
        applied_total = float(
            command[self.left_motor] - command_ff[self.left_motor]
            + command[self.right_motor] - command_ff[self.right_motor]
        )

        candidate_integral = float(
            np.clip(
                self.position_integral + errors.position * self.dt,
                -self.integral_limit,
                self.integral_limit,
            )
        )
        balance_state = np.array(
            [
                errors.position,
                errors.velocity,
                errors.pitch,
                errors.pitch_rate,
                candidate_integral,
            ],
            dtype=float,
        )
        # -K s is the total axle torque; each motor gets its share.
        K = gains_at(self.K, arm_angle)  # measured arm angle if scheduled
        balance_feedback = WHEEL_MOTOR_SHARE * float(
            -K[:5] @ balance_state - K[5] * applied_total
        )
        yaw_feedback = float(
            self.cp["kp_yaw"] * errors.yaw
            + self.cp["kd_yaw"] * errors.yaw_rate
        )
        arm_feedback = float(
            self.cp["arm_kp"] * errors.arm
            + self.cp["arm_kd"] * errors.arm_rate
        )

        feedback = np.zeros_like(self.ctrl_lower)
        feedback[self.left_motor] = balance_feedback + yaw_feedback
        feedback[self.right_motor] = balance_feedback - yaw_feedback
        feedback[self.arm_motor] = arm_feedback

        unsaturated = command_ff + feedback
        clipped = np.clip(unsaturated, self.ctrl_lower, self.ctrl_upper)
        wheel_saturated = (
            abs(clipped[self.left_motor] - unsaturated[self.left_motor]) > 1e-12
            or abs(clipped[self.right_motor] - unsaturated[self.right_motor]) > 1e-12
        )
        if not wheel_saturated:
            self.position_integral = candidate_integral
        self.pending_feedback = feedback
        return command


@dataclass(frozen=True)
class DesiredSignals:
    balance_position: np.ndarray
    balance_velocity: np.ndarray
    pitch: np.ndarray
    pitch_rate: np.ndarray
    yaw: np.ndarray
    yaw_rate: np.ndarray
    arm_angle: np.ndarray
    arm_rate: np.ndarray


class FixedGainTrajectoryTracker:
    """Translate desired MuJoCo states into fixed-gain tracking commands."""

    def __init__(
        self,
        model: mujoco.MjModel,
        trajectory: SavedTrajectory,
        robot: Mapping[str, object],
        control_parameters: Mapping[str, float],
    ) -> None:
        if not trajectory.has_fixed_gain_tracking:
            raise ValueError(
                "Trajectory needs desired qpos/qvel arrays and one fixed K_lqi vector."
            )
        assert trajectory.nominal_qpos is not None
        assert trajectory.nominal_qvel is not None
        assert trajectory.K_lqi is not None
        if trajectory.nominal_qpos.shape != (trajectory.ctrl.shape[0] + 1, model.nq):
            raise ValueError("Desired qpos array does not match the trajectory horizon.")
        if trajectory.nominal_qvel.shape != (trajectory.ctrl.shape[0] + 1, model.nv):
            raise ValueError("Desired qvel array does not match the trajectory horizon.")

        self.model = model
        self.trajectory = trajectory
        self.wheel_radius = float(robot["wheel_radius"])

        self.gyro_adr = _sensor_address(model, "imu_gyro")
        self.arm_pos_adr = _sensor_address(model, "arm_pos")
        self.arm_vel_adr = _sensor_address(model, "arm_vel")
        self.left_vel_adr = _sensor_address(model, "left_wheel_vel")
        self.right_vel_adr = _sensor_address(model, "right_wheel_vel")
        self.left_pos_adr = _sensor_address(model, "left_wheel_pos")
        self.right_pos_adr = _sensor_address(model, "right_wheel_pos")

        self.left_motor = _named_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_motor"
        )
        self.right_motor = _named_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_motor"
        )
        self.arm_motor = _named_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_motor"
        )

        self.control_law = FixedNominalControlLaw(
            trajectory.K_lqi,
            control_parameters,
            dt=trajectory.timestep,
            integral_limit=trajectory.integral_limit,
            left_motor=self.left_motor,
            right_motor=self.right_motor,
            arm_motor=self.arm_motor,
            ctrl_lower=model.actuator_ctrlrange[:, 0],
            ctrl_upper=model.actuator_ctrlrange[:, 1],
        )
        self.desired = self._precompute_desired_signals()

    def _precompute_desired_signals(self) -> DesiredSignals:
        qpos = self.trajectory.nominal_qpos
        qvel = self.trajectory.nominal_qvel
        assert qpos is not None and qvel is not None
        count = qpos.shape[0]
        balance_position = np.zeros(count)
        balance_velocity = np.zeros(count)
        pitch = np.zeros(count)
        pitch_rate = np.zeros(count)
        yaw = np.zeros(count)
        yaw_rate = np.zeros(count)
        arm_angle = np.zeros(count)
        arm_rate = np.zeros(count)

        reference_data = mujoco.MjData(self.model)
        for index in range(count):
            reference_data.qpos[:] = qpos[index]
            reference_data.qvel[:] = qvel[index]
            if self.model.na and self.trajectory.nominal_act is not None:
                reference_data.act[:] = self.trajectory.nominal_act[index]
            mujoco.mj_forward(self.model, reference_data)

            pitch[index] = pitch_from_qpos(reference_data.qpos)
            yaw[index] = yaw_from_qpos(reference_data.qpos)
            pitch_rate[index] = reference_data.sensordata[self.gyro_adr + 1]
            yaw_rate[index] = reference_data.sensordata[self.gyro_adr + 2]
            arm_angle[index] = reference_data.sensordata[self.arm_pos_adr]
            arm_rate[index] = reference_data.sensordata[self.arm_vel_adr]
            mean_wheel_angle = 0.5 * (
                reference_data.sensordata[self.left_pos_adr]
                + reference_data.sensordata[self.right_pos_adr]
            )
            mean_wheel_rate = 0.5 * (
                reference_data.sensordata[self.left_vel_adr]
                + reference_data.sensordata[self.right_vel_adr]
            )
            balance_position[index] = self.wheel_radius * (
                mean_wheel_angle + pitch[index]
            )
            balance_velocity[index] = self.wheel_radius * (
                mean_wheel_rate + pitch_rate[index]
            )

        return DesiredSignals(
            balance_position=balance_position,
            balance_velocity=balance_velocity,
            pitch=pitch,
            pitch_rate=pitch_rate,
            yaw=yaw,
            yaw_rate=yaw_rate,
            arm_angle=arm_angle,
            arm_rate=arm_rate,
        )

    def reset(self) -> None:
        self.control_law.reset()

    def compute(self, data: mujoco.MjData, index: int) -> np.ndarray:
        """Track state ``index`` using constant gains and saved feedforward."""

        if not 0 <= index < self.trajectory.ctrl.shape[0]:
            raise IndexError("Trajectory control index is outside the horizon.")

        pitch = pitch_from_qpos(data.qpos)
        yaw = yaw_from_qpos(data.qpos)
        pitch_rate = float(data.sensordata[self.gyro_adr + 1])
        yaw_rate = float(data.sensordata[self.gyro_adr + 2])
        arm_angle = float(data.sensordata[self.arm_pos_adr])
        arm_rate = float(data.sensordata[self.arm_vel_adr])
        mean_wheel_angle = 0.5 * (
            float(data.sensordata[self.left_pos_adr])
            + float(data.sensordata[self.right_pos_adr])
        )
        mean_wheel_rate = 0.5 * (
            float(data.sensordata[self.left_vel_adr])
            + float(data.sensordata[self.right_vel_adr])
        )
        balance_position = self.wheel_radius * (mean_wheel_angle + pitch)
        balance_velocity = self.wheel_radius * (mean_wheel_rate + pitch_rate)

        errors = TrackingErrors(
            position=balance_position - self.desired.balance_position[index],
            velocity=balance_velocity - self.desired.balance_velocity[index],
            pitch=pitch - self.desired.pitch[index],
            pitch_rate=pitch_rate - self.desired.pitch_rate[index],
            yaw=_wrap_angle(yaw - self.desired.yaw[index]),
            yaw_rate=yaw_rate - self.desired.yaw_rate[index],
            arm=self.desired.arm_angle[index] - arm_angle,
            arm_rate=self.desired.arm_rate[index] - arm_rate,
        )
        return self.control_law.compute(
            self.trajectory.ctrl[index], errors, arm_angle=arm_angle
        )


def replay_payload_sweep_in_viewer(
    model: mujoco.MjModel,
    trajectory: SavedTrajectory,
    nominal_payload: PayloadConfig,
    sweep: PayloadSweepConfig,
    *,
    robot: Mapping[str, object],
    control_parameters: Mapping[str, float],
    speed: float = 1.0,
) -> None:
    """Track one nominal motion against lighter/nominal/heavier plants."""

    if speed <= 0.0:
        raise ValueError("Playback speed must be positive.")

    import mujoco.viewer

    data = mujoco.MjData(model)
    body_id = payload_body_id(model)
    keyboard = PayloadKeyboard(sweep)
    tracker = FixedGainTrajectoryTracker(
        model, trajectory, robot, control_parameters
    )
    print_keyboard_help(sweep)
    print("Runtime controller:")
    print("  u = saved nominal feedforward torque + fixed nominal feedback")
    print("  balance K_lqi: 2 lb design (one vector, or scheduled on arm angle if configured)")
    print("  arm/yaw gains: fixed constants over the full motion")
    print("  Payload keys change only plant payload mass and sphere inertia")

    playing = False
    step_index = 0
    next_step_wall = wall_time.perf_counter()

    def restart(mass_lb: float, viewer) -> None:
        nonlocal playing, step_index, next_step_wall
        with viewer.lock():
            restore_viewer_style(viewer, viewer_style)
            set_payload_mass(
                model,
                data,
                body_id=body_id,
                mass_lb=mass_lb,
                radius_m=nominal_payload.radius_m,
            )
            reset_to_start(model, data, trajectory)
        tracker.reset()
        playing = True
        step_index = 0
        next_step_wall = wall_time.perf_counter()
        print(
            f"\nPlant payload: {mass_lb:.1f} lb; "
            f"trajectory/feedforward/gains remain "
            f"{sweep.nominal_mass_lb:.1f} lb nominal"
        )

    with mujoco.viewer.launch_passive(
        model,
        data,
        key_callback=keyboard.callback,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        viewer.cam.distance = 3.5
        viewer.cam.elevation = -12.0
        viewer.cam.azimuth = 120.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.5]
        viewer_style = capture_viewer_style(viewer)
        restart(sweep.nominal_mass_lb, viewer)

        while viewer.is_running():
            requested_mass = keyboard.next_mass()
            if requested_mass is not None:
                restart(requested_mass, viewer)

            if playing and step_index < trajectory.ctrl.shape[0]:
                data.ctrl[:] = tracker.compute(data, step_index)
                step_control(model, data)
                step_index += 1
                viewer.cam.lookat[0:2] = data.qpos[0:2]

                pitch = pitch_from_qpos(data.qpos)
                if (
                    not np.all(np.isfinite(data.qpos))
                    or not np.all(np.isfinite(data.qvel))
                    or abs(pitch) > np.radians(85.0)
                ):
                    playing = False
                    print(
                        f"  FALL/invalid rollout at t={data.time:.3f} s, "
                        f"pitch={np.degrees(pitch):+.2f} deg"
                    )
                    print("  Press R or N, or use a payload increase/decrease key.")

                next_step_wall += trajectory.timestep / speed
                remaining = next_step_wall - wall_time.perf_counter()
                if remaining > 0.0:
                    wall_time.sleep(remaining)
            elif playing:
                playing = False
                print(
                    f"  completed {keyboard.current_mass_lb:.1f} lb case: "
                    f"x={data.qpos[0]:+.4f} m, "
                    f"pitch={np.degrees(pitch_from_qpos(data.qpos)):+.3f} deg, "
                    f"|qvel|={np.linalg.norm(data.qvel):.5f}"
                )
                print("  Press R or N, or use a payload increase/decrease key.")
            else:
                wall_time.sleep(0.02)

            viewer.sync()
