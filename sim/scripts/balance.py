#!/usr/bin/env python3
"""Balance with disturbances using gains computed for the nominal 2 lb payload.

Run:
    python -m scripts.balance

The viewer starts with the nominal 2 lb payload. Page Up/Page Down, the arrow
keys, U/D, or +/- select a heavier/lighter plant, while the LQI gains, estimator
model and arm gravity compensation remain fixed at the nominal 2 lb design.
"""

from __future__ import annotations

import argparse
import os
import sys
import time as wall_time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import mujoco.viewer
import numpy as np

from config.control_params import ARM_KD, ARM_KP, KD_YAW, KP_YAW, Q_DIAG, R_COST
from config.payload import NOMINAL_PAYLOAD, PAYLOAD_SWEEP
from config.robot import ROBOT_PARAMS as CAD_ROBOT
from config.sim_params import ARM_INITIAL, CONTROL_DT, DT, EVENTS, INITIAL_PITCH, SIM_TIME
from control.lqi_controller import LQIController
from control.state_estimator import (
    BalanceSensorSample,
    VALID_ESTIMATOR_MODES,
    create_state_estimator,
    load_estimator_config,
)
from model.builder import build_xml
from model.dynamics import build_state_space, solve_lqi_discrete
from model.gain_schedule import GainSchedule, nominal_balance_gains
from model.payload_dynamics import robot_with_payload
from sim.events import EventScheduler
from sim.interactive_payload import (
    PayloadKeyboard,
    capture_viewer_style,
    payload_body_id,
    pitch_from_qpos,
    print_keyboard_help,
    restore_viewer_style,
    set_payload_mass,
)


NOMINAL_ROBOT = robot_with_payload(CAD_ROBOT, NOMINAL_PAYLOAD)


def yaw_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    body_x_x = 1.0 - 2.0 * (y * y + z * z)
    body_x_y = 2.0 * (x * y + w * z)
    return float(np.arctan2(body_x_y, body_x_x))


def parse_args(argv=None):
    estimator_config = load_estimator_config()
    parser = argparse.ArgumentParser(
        description="Interactive payload robustness test for the balance controller."
    )
    parser.add_argument(
        "--estimator",
        choices=sorted(VALID_ESTIMATOR_MODES),
        default=estimator_config["default_mode"],
    )
    parser.add_argument(
        "--sensor-noise",
        action="store_true",
        help="Enable configured noise/latency when using the Kalman estimator.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Viewer speed multiplier; 1.0 is real time.",
    )
    return parser.parse_args(argv), estimator_config


def _sensor_address(model: mujoco.MjModel, name: str) -> int:
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sensor_id < 0:
        raise RuntimeError(f"MuJoCo sensor not found: {name}")
    return int(model.sensor_adr[sensor_id])


def _actuator_id(model: mujoco.MjModel, name: str) -> int:
    identifier = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    if identifier < 0:
        raise RuntimeError(f"MuJoCo actuator not found: {name}")
    return int(identifier)


def balance(argv=None) -> None:
    args, estimator_config = parse_args(argv)
    if args.speed <= 0.0:
        raise ValueError("--speed must be positive")

    # Plant geometry is compiled once with the nominal payload. The viewer only
    # changes its mass/inertia at reset. Controller quantities below never change.
    model = mujoco.MjModel.from_xml_string(
        build_xml(CAD_ROBOT, dt=DT, payload=NOMINAL_PAYLOAD)
    )
    data = mujoco.MjData(model)
    payload_id = payload_body_id(model)

    A, B, balance_info = build_state_space(NOMINAL_ROBOT)
    K_fixed, closed_loop_z, closed_loop_s = solve_lqi_discrete(
        A, B, Q_DIAG, R_COST, CONTROL_DT
    )
    K_lqi = nominal_balance_gains()  # scheduled on arm angle unless configured off
    open_loop_poles = np.linalg.eigvals(A)
    # Leave out the delay mode (z = 0) when reporting the closed-loop poles.
    closed_loop_poles = closed_loop_s[np.abs(closed_loop_z) > 1e-6]
    substeps = int(round(CONTROL_DT / DT))
    print(f"Controller: {1.0 / CONTROL_DT:.0f} Hz with one sample of delay; "
          f"physics step {DT * 1000:.1f} ms")
    print(f"Nominal design payload: {NOMINAL_PAYLOAD.mass_lb:.1f} lb")
    print(f"Nominal non-wheel mass: {balance_info['M_b']:.5f} kg")
    print(f"LQI K (arm down) = [{', '.join(f'{gain:+.3f}' for gain in K_fixed)}]")
    if isinstance(K_lqi, GainSchedule):
        print(f"  scheduled on arm angle; at 90 deg: "
              f"[{', '.join(f'{g:+.3f}' for g in K_lqi.at(np.radians(90.0)))}]")
    print(
        "Open-loop unstable pole: "
        f"{max(open_loop_poles, key=lambda pole: pole.real).real:+.4f}"
    )
    print(
        "Fastest closed-loop pole: "
        f"{min(closed_loop_poles, key=lambda pole: pole.real).real:+.4f}"
    )
    print_keyboard_help(PAYLOAD_SWEEP)

    gyro_adr = _sensor_address(model, "imu_gyro")
    arm_pos_adr = _sensor_address(model, "arm_pos")
    arm_vel_adr = _sensor_address(model, "arm_vel")
    left_vel_adr = _sensor_address(model, "left_wheel_vel")
    right_vel_adr = _sensor_address(model, "right_wheel_vel")
    left_pos_adr = _sensor_address(model, "left_wheel_pos")
    right_pos_adr = _sensor_address(model, "right_wheel_pos")

    left_motor = _actuator_id(model, "left_motor")
    right_motor = _actuator_id(model, "right_motor")
    arm_motor = _actuator_id(model, "arm_motor")

    arm_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm")
    arm_qpos_adr = int(model.jnt_qposadr[arm_joint])
    chassis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")

    controller_parameters = {
        "arm_kp": ARM_KP,
        "arm_kd": ARM_KD,
        "kp_yaw": KP_YAW,
        "kd_yaw": KD_YAW,
    }
    keyboard = PayloadKeyboard(PAYLOAD_SWEEP)

    controller: LQIController
    estimator = None
    scheduler: EventScheduler
    previous_applied_balance_torque = 0.0
    pending_command = None
    step_count = 0
    running = False
    next_step_wall = wall_time.perf_counter()

    def read_sample() -> BalanceSensorSample:
        return BalanceSensorSample(
            left_wheel_angle=float(data.sensordata[left_pos_adr]),
            right_wheel_angle=float(data.sensordata[right_pos_adr]),
            left_wheel_rate=float(data.sensordata[left_vel_adr]),
            right_wheel_rate=float(data.sensordata[right_vel_adr]),
            pitch=float(pitch_from_qpos(data.qpos)),
            pitch_rate=float(data.sensordata[gyro_adr + 1]),
        )

    def restart(mass_lb: float, viewer) -> None:
        nonlocal controller, estimator, scheduler
        nonlocal previous_applied_balance_torque, running, next_step_wall
        nonlocal pending_command, step_count

        with viewer.lock():
            restore_viewer_style(viewer, viewer_style)
            set_payload_mass(
                model,
                data,
                body_id=payload_id,
                mass_lb=mass_lb,
                radius_m=NOMINAL_PAYLOAD.radius_m,
            )
            mujoco.mj_resetData(model, data)
            data.qpos[2] = float(CAD_ROBOT["wheel_radius"])
            half_pitch = 0.5 * INITIAL_PITCH
            data.qpos[3] = np.cos(half_pitch)
            data.qpos[5] = np.sin(half_pitch)
            data.qpos[arm_qpos_adr] = ARM_INITIAL
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

        controller = LQIController(
            K_lqi, NOMINAL_ROBOT, controller_parameters, CONTROL_DT
        )
        controller.reset()
        controller.arm_target = ARM_INITIAL
        estimator = create_state_estimator(
            mode=args.estimator,
            A=A,
            B=B,
            wheel_radius=float(CAD_ROBOT["wheel_radius"]),
            dt=CONTROL_DT,
            estimator_config=estimator_config,
            simulate_sensor_imperfections=args.sensor_noise,
        )

        initial_sample = read_sample()
        phi = 0.5 * (
            initial_sample.left_wheel_angle + initial_sample.right_wheel_angle
        )
        phi_rate = 0.5 * (
            initial_sample.left_wheel_rate + initial_sample.right_wheel_rate
        )
        radius = float(CAD_ROBOT["wheel_radius"])
        initial_state = np.array(
            [
                radius * (phi + initial_sample.pitch),
                radius * (phi_rate + initial_sample.pitch_rate),
                initial_sample.pitch,
                initial_sample.pitch_rate,
            ]
        )
        estimator.reset(initial_state, initial_sample)
        scheduler = EventScheduler(EVENTS)
        previous_applied_balance_torque = 0.0
        pending_command = None
        step_count = 0
        running = True
        next_step_wall = wall_time.perf_counter()
        print(
            f"\nBalance plant payload: {mass_lb:.1f} lb; "
            f"controller/gains remain {PAYLOAD_SWEEP.nominal_mass_lb:.1f} lb nominal"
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
        restart(PAYLOAD_SWEEP.nominal_mass_lb, viewer)

        while viewer.is_running():
            requested_mass = keyboard.next_mass()
            if requested_mass is not None:
                restart(requested_mass, viewer)

            if running:
                scheduler.process(data.time, data, chassis_id, controller)
                if step_count % substeps == 0:
                    # Control tick (200 Hz). The command computed from these
                    # measurements is applied over the next interval; the one
                    # computed at the previous tick is applied now.
                    sample = read_sample()
                    x_hat = estimator.update(sample, previous_applied_balance_torque)
                    new_command = controller.compute(
                        state_estimate=x_hat,
                        yaw=yaw_from_qpos(data.qpos),
                        yaw_rate=float(data.sensordata[gyro_adr + 2]),
                        arm_angle=float(data.sensordata[arm_pos_adr]),
                        arm_rate=float(data.sensordata[arm_vel_adr]),
                    )
                    if pending_command is None:
                        pending_command = new_command
                    ctrl_l, ctrl_r, ctrl_a = pending_command
                    pending_command = new_command
                    data.ctrl[left_motor] = ctrl_l
                    data.ctrl[right_motor] = ctrl_r
                    data.ctrl[arm_motor] = ctrl_a
                mujoco.mj_step(model, data)
                step_count += 1
                # The estimator's model input is the total axle torque.
                previous_applied_balance_torque = (
                    data.actuator_force[left_motor]
                    + data.actuator_force[right_motor]
                )
                viewer.cam.lookat[0:2] = data.qpos[0:2]

                pitch = pitch_from_qpos(data.qpos)
                if abs(pitch) > np.radians(80.0):
                    running = False
                    print(
                        f"  FELL at t={data.time:.3f} s, "
                        f"pitch={np.degrees(pitch):+.2f} deg"
                    )
                    print("  Press R or N, or use a payload increase/decrease key.")
                elif data.time >= SIM_TIME:
                    running = False
                    print(
                        f"  completed {keyboard.current_mass_lb:.1f} lb case: "
                        f"x={data.qpos[0]:+.4f} m, "
                        f"pitch={np.degrees(pitch):+.3f} deg, "
                        f"arm={np.degrees(data.qpos[arm_qpos_adr]):+.3f} deg"
                    )
                    print("  Press R or N, or use a payload increase/decrease key.")

                next_step_wall += DT / args.speed
                remaining = next_step_wall - wall_time.perf_counter()
                if remaining > 0.0:
                    wall_time.sleep(remaining)
            else:
                wall_time.sleep(0.02)

            viewer.sync()


def main(argv=None) -> None:
    balance(argv)


if __name__ == "__main__":
    main()
