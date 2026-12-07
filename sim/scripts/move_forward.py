"""Optimize and view a nominal-payload 2 m stopped-to-stopped move.

Public command
--------------
``python -m scripts.move_forward``

All optimization, controller seeding and saved torques use the nominal 2 lb
payload. The viewer tracks the optimized desired states with the same constant
nominal LQI/PD gains while replaying the same feedforward torques for 1, 2 or
3 lb plants.

Legacy description
------------------

Default motion
--------------
* 0.000-0.250 s: feedback initial hold.
* 0.250-2.750 s: iLQR translation.
* 2.750-3.000 s: iLQR stationary terminal hold.

The arm remains fixed at the 0-degree SolidWorks Home Position and yaw remains fixed at zero. The final
hold is part of the optimization horizon; no post-motion validation rollout is
performed or saved.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from config.control_params import ARM_KD, ARM_KP, KD_YAW, KP_YAW
from config.payload import NOMINAL_PAYLOAD, PAYLOAD_SWEEP
from config.robot import ROBOT_PARAMS as ROBOT
from model.builder import build_xml
from config.sim_params import CONTROL_DT
from model.gain_schedule import (
    GainSchedule,
    gain_arrays_for_archive,
    nominal_balance_gains,
)
from model.payload_dynamics import robot_with_payload
from optimization.equilibrium import get_model_addresses, solve_static_equilibrium
from optimization.ilqr import (
    ILQROptions,
    maximum_trajectory_difference,
    optimize_ilqr,
    replay_open_loop,
    trajectory_cost,
)
from optimization.mujoco_state import (
    StateTrajectory,
    allocate_trajectory,
    state_difference,
)
from optimization.nominal_trajectory import (
    ReferenceTrajectory,
    generate_controller_nominal,
)
from optimization.reposition_cost import reposition_weights
from optimization.reposition_trajectory import build_reposition_reference_trajectory
from optimization.trajectory_replay import (
    SavedTrajectory,
    load_saved_fixed_gain_trajectory,
)
from sim.interactive_payload import replay_payload_sweep_in_viewer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "move_forward.json"
OUTPUT_DIRECTORY = PROJECT_ROOT / "viz"
OUTPUT_NPZ = OUTPUT_DIRECTORY / "move_forward_nominal_2lb.npz"
OUTPUT_PNG = OUTPUT_DIRECTORY / "move_forward_nominal_2lb.png"
NOMINAL_ROBOT = robot_with_payload(ROBOT, NOMINAL_PAYLOAD)
CONTROL_PARAMETERS = {
    "arm_kp": ARM_KP,
    "arm_kd": ARM_KD,
    "kp_yaw": KP_YAW,
    "kd_yaw": KD_YAW,
}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="2 m stopped-to-stopped MuJoCo iLQR reposition"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--equilibrium-only", action="store_true")
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--dt", type=float, help="MuJoCo physics timestep (controller runs at CONTROL_DT)")
    parser.add_argument("--x-final", type=float)
    parser.add_argument(
        "--no-view", action="store_true",
        help="Optimize and save without opening the interactive viewer.",
    )
    parser.add_argument(
        "--replay-only", action="store_true",
        help="Skip optimization and replay the existing nominal trajectory.",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="Viewer speed multiplier; 1.0 is real time.",
    )
    return parser.parse_args(argv)


def pitch_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    return float(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))


def yaw_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    return float(
        np.arctan2(
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (y * y + z * z),
        )
    )


def terminal_components(model, trajectory, reference, addresses) -> dict[str, float]:
    qvel = trajectory.qvel[-1]
    terminal_error = state_difference(
        model,
        reference.qpos[-1],
        reference.qvel[-1],
        reference.act[-1],
        trajectory.qpos[-1],
        trajectory.qvel[-1],
        trajectory.act[-1],
    )
    return {
        "tangent_norm": float(np.linalg.norm(terminal_error)),
        "x_error": float(trajectory.qpos[-1, 0] - reference.qpos[-1, 0]),
        "y_error": float(trajectory.qpos[-1, 1] - reference.qpos[-1, 1]),
        "x_velocity": float(qvel[0]),
        "pitch_error": float(
            pitch_from_qpos(trajectory.qpos[-1]) - reference.pitch[-1]
        ),
        "pitch_rate": float(qvel[4]),
        "yaw_error": float(
            (yaw_from_qpos(trajectory.qpos[-1]) - reference.yaw[-1] + np.pi)
            % (2.0 * np.pi)
            - np.pi
        ),
        "mean_wheel_rate": float(
            0.5
            * (
                qvel[addresses.left_wheel_dof]
                + qvel[addresses.right_wheel_dof]
            )
        ),
        "arm_error": float(
            trajectory.qpos[-1, addresses.arm_qpos]
            - reference.qpos[-1, addresses.arm_qpos]
        ),
        "arm_rate": float(qvel[addresses.arm_dof]),
        "qvel_norm": float(np.linalg.norm(qvel)),
    }


def print_terminal(model, trajectory, reference, addresses, label: str) -> None:
    values = terminal_components(model, trajectory, reference, addresses)
    control = trajectory.ctrl[-1]
    target_control = reference.ctrl[-1]
    control_error = control - target_control

    print(f"{label}:")
    print(f"  terminal tangent error norm: {values['tangent_norm']:.6g}")
    print(f"  final x error:               {values['x_error']:+.6f} m")
    print(f"  final y error:               {values['y_error']:+.6f} m")
    print(f"  final chassis x velocity:    {values['x_velocity']:+.6f} m/s")
    print(f"  final mean wheel rate:       {values['mean_wheel_rate']:+.6f} rad/s")
    print(
        f"  final pitch error:           "
        f"{np.degrees(values['pitch_error']):+.6f} deg"
    )
    print(
        f"  final pitch rate:            "
        f"{np.degrees(values['pitch_rate']):+.6f} deg/s"
    )
    print(
        f"  final yaw error:             "
        f"{np.degrees(values['yaw_error']):+.6f} deg"
    )
    print(
        f"  final arm error:             "
        f"{np.degrees(values['arm_error']):+.6f} deg"
    )
    print(
        f"  final arm rate:              "
        f"{np.degrees(values['arm_rate']):+.6f} deg/s"
    )
    print(f"  final |qvel|:                {values['qvel_norm']:.6g}")
    print(
        "  final commanded control:    "
        f"[{control[addresses.left_motor]:+.5f}, "
        f"{control[addresses.right_motor]:+.5f}, "
        f"{control[addresses.arm_motor]:+.5f}] N m"
    )
    print(
        "  equilibrium control target: "
        f"[{target_control[addresses.left_motor]:+.5f}, "
        f"{target_control[addresses.right_motor]:+.5f}, "
        f"{target_control[addresses.arm_motor]:+.5f}] N m"
    )
    print(
        "  final control error:        "
        f"[{control_error[addresses.left_motor]:+.5f}, "
        f"{control_error[addresses.right_motor]:+.5f}, "
        f"{control_error[addresses.arm_motor]:+.5f}] N m"
    )


def print_controller_diagnostics(diagnostics, label: str) -> None:
    print(f"{label} diagnostics:")
    print(
        f"  maximum |pitch|:             "
        f"{np.degrees(diagnostics.maximum_abs_pitch):.3f} deg"
    )
    print(
        f"  maximum |pitch error|:       "
        f"{np.degrees(diagnostics.maximum_abs_pitch_error):.3f} deg"
    )
    print(
        f"  maximum |yaw error|:         "
        f"{np.degrees(diagnostics.maximum_abs_yaw_error):.3f} deg"
    )
    print(f"  wheel saturation steps:      {diagnostics.saturated_wheel_steps}")
    print(
        f"  final wheel-control norm:    "
        f"{diagnostics.final_wheel_control_norm:.6g} N m"
    )
    print(f"  final position integral:     {diagnostics.position_integral:+.6g}")


def slice_trajectory(
    trajectory: StateTrajectory,
    start: int,
    end: int,
) -> StateTrajectory:
    return StateTrajectory(
        qpos=trajectory.qpos[start : end + 1].copy(),
        qvel=trajectory.qvel[start : end + 1].copy(),
        act=trajectory.act[start : end + 1].copy(),
        ctrl=trajectory.ctrl[start:end].copy(),
        time=trajectory.time[start : end + 1].copy(),
        actuator_force=(
            None
            if trajectory.actuator_force is None
            else trajectory.actuator_force[start:end].copy()
        ),
        qacc_warmstart=(
            None
            if trajectory.qacc_warmstart is None
            else trajectory.qacc_warmstart[start : end + 1].copy()
        ),
    )


def slice_reference(
    reference: ReferenceTrajectory,
    start: int,
    end: int,
) -> ReferenceTrajectory:
    states = slice(start, end + 1)
    controls = slice(start, end)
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
        move_time=float(reference.time[end] - reference.time[start]),
    )


def combine_prehold_and_optimized(
    model,
    nominal: StateTrajectory,
    optimized: StateTrajectory,
    start_index: int,
) -> StateTrajectory:
    if optimized.intervals != nominal.intervals - start_index:
        raise ValueError("Optimized horizon does not reach the 3 s endpoint")

    result = allocate_trajectory(model, nominal.intervals)
    result.time[:] = nominal.time
    result.qpos[: start_index + 1] = nominal.qpos[: start_index + 1]
    result.qvel[: start_index + 1] = nominal.qvel[: start_index + 1]
    result.act[: start_index + 1] = nominal.act[: start_index + 1]
    result.ctrl[:start_index] = nominal.ctrl[:start_index]
    result.qpos[start_index:] = optimized.qpos
    result.qvel[start_index:] = optimized.qvel
    result.act[start_index:] = optimized.act
    result.ctrl[start_index:] = optimized.ctrl

    if result.actuator_force is not None:
        result.actuator_force[:start_index] = nominal.actuator_force[:start_index]
        result.actuator_force[start_index:] = optimized.actuator_force
    if result.qacc_warmstart is not None:
        result.qacc_warmstart[: start_index + 1] = nominal.qacc_warmstart[
            : start_index + 1
        ]
        result.qacc_warmstart[start_index:] = optimized.qacc_warmstart
    return result


def save_results(
    model,
    reference: ReferenceTrajectory,
    nominal: StateTrajectory,
    optimized: StateTrajectory,
    result,
    weights,
    start_index: int,
    K_lqi: np.ndarray,
    integral_limit: float,
    *,
    output_npz: Path,
    payload_enabled: bool,
) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        time=optimized.time,
        qpos=optimized.qpos,
        qvel=optimized.qvel,
        act=optimized.act,
        ctrl=optimized.ctrl,
        actuator_force=optimized.actuator_force,
        qacc_warmstart=optimized.qacc_warmstart,
        nominal_qpos=nominal.qpos,
        nominal_qvel=nominal.qvel,
        nominal_act=nominal.act,
        nominal_ctrl=nominal.ctrl,
        nominal_qacc_warmstart=nominal.qacc_warmstart,
        reference_qpos=reference.qpos,
        reference_qvel=reference.qvel,
        reference_act=reference.act,
        reference_ctrl=reference.ctrl,
        reference_x=reference.qpos[:, 0],
        reference_pitch=reference.pitch,
        reference_yaw=reference.yaw,
        reference_arm=reference.arm_angle,
        optimization_start_index=np.int64(start_index),
        optimization_end_index=np.int64(reference.intervals),
        optimization_start_time=np.float64(reference.time[start_index]),
        optimization_end_time=np.float64(reference.time[-1]),
        translation_end_time=np.float64(
            reference.pre_hold_time + reference.move_time
        ),
        terminal_hold_time=np.float64(
            reference.time[-1]
            - (reference.pre_hold_time + reference.move_time)
        ),
        **gain_arrays_for_archive(K_lqi),
        integral_limit=np.float64(integral_limit),
        controller_architecture=np.array(
            "scheduled_lqi_plus_feedforward"
            if isinstance(K_lqi, GainSchedule)
            else "fixed_lqi_plus_feedforward"
        ),
        optimizer_cost_history=np.asarray(result.cost_history),
        Q=weights.Q,
        R=weights.R,
        Q_terminal=weights.Q_terminal,
        timestep=np.float64(CONTROL_DT),
        physics_timestep=np.float64(model.opt.timestep),
        payload_enabled=np.bool_(payload_enabled),
        nominal_payload_mass_lb=np.float64(NOMINAL_PAYLOAD.mass_lb),
        payload_mass_kg=np.float64(NOMINAL_PAYLOAD.mass_kg if payload_enabled else 0.0),
        payload_radius_m=np.float64(NOMINAL_PAYLOAD.radius_m if payload_enabled else 0.0),
        payload_center_arm_frame_m=np.asarray(
            NOMINAL_PAYLOAD.center_arm_frame_m if payload_enabled else (0.0, 0.0, 0.0),
            dtype=float,
        ),
    )


def plot_results(
    reference,
    nominal,
    optimized,
    result,
    addresses,
    *,
    output_png: Path,
    payload_enabled: bool,
) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    time = optimized.time
    figure, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=False)

    axes[0, 0].plot(time, reference.qpos[:, 0], "--", label="reference")
    axes[0, 0].plot(time, nominal.qpos[:, 0], label="feedback baseline")
    axes[0, 0].plot(time, optimized.qpos[:, 0], label="iLQR")
    axes[0, 0].set_ylabel("World X (m)")
    axes[0, 0].legend()

    axes[0, 1].plot(time, reference.qvel[:, 0], "--", label="reference")
    axes[0, 1].plot(time, nominal.qvel[:, 0], label="feedback baseline")
    axes[0, 1].plot(time, optimized.qvel[:, 0], label="iLQR")
    axes[0, 1].set_ylabel("Chassis X velocity (m/s)")
    axes[0, 1].legend()

    nominal_pitch = np.degrees([pitch_from_qpos(q) for q in nominal.qpos])
    optimized_pitch = np.degrees([pitch_from_qpos(q) for q in optimized.qpos])
    axes[1, 0].plot(time, np.degrees(reference.pitch), "--", label="reference")
    axes[1, 0].plot(time, nominal_pitch, label="feedback baseline")
    axes[1, 0].plot(time, optimized_pitch, label="iLQR")
    axes[1, 0].set_ylabel("Pitch (deg)")
    axes[1, 0].legend()

    mean_wheel_rate = 0.5 * (
        optimized.qvel[:, addresses.left_wheel_dof]
        + optimized.qvel[:, addresses.right_wheel_dof]
    )
    axes[1, 1].plot(time, mean_wheel_rate, label="mean wheel rate")
    axes[1, 1].axhline(0.0, linestyle="--", linewidth=0.8)
    axes[1, 1].set_ylabel("Mean wheel rate (rad/s)")
    axes[1, 1].legend()

    for actuator, name in (
        (addresses.left_motor, "Left wheel"),
        (addresses.right_motor, "Right wheel"),
        (addresses.arm_motor, "Arm"),
    ):
        axes[2, 0].plot(time[:-1], optimized.ctrl[:, actuator], label=name)
    axes[2, 0].set_ylabel("Commanded torque (N m)")
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 0].legend()

    axes[2, 1].plot(
        np.arange(len(result.cost_history)),
        result.cost_history,
        marker="o",
    )
    axes[2, 1].set_yscale("log")
    axes[2, 1].set_ylabel("Reposition iLQR cost")
    axes[2, 1].set_xlabel("Accepted trajectory")

    for axis in axes.flat[:5]:
        axis.axvline(reference.pre_hold_time, linestyle=":", linewidth=1.0)
        axis.axvline(
            reference.pre_hold_time + reference.move_time,
            linestyle=":",
            linewidth=1.0,
        )
        axis.axvline(reference.time[-1], linestyle=":", linewidth=1.0)

    title = "2 m stopped-to-stopped reposition in 3.0 s"
    if payload_enabled:
        title += f" with {NOMINAL_PAYLOAD.mass_kg:.3f} kg tip payload"
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_png, dpi=160)
    plt.close(figure)


def move_forward(argv=None):
    args = parse_args(argv)
    config = load_config(args.config)

    physics_dt = float(config["physics_dt"] if args.dt is None else args.dt)
    dt = CONTROL_DT  # controller / iLQR interval; torques held between ticks
    x_initial = float(config["x_initial_m"])
    x_final = float(config["x_final_m"] if args.x_final is None else args.x_final)
    pre_hold = float(config["pre_hold_time"])
    move_time = float(config["move_time"])
    terminal_hold = float(config["terminal_hold_time"])
    total_time = pre_hold + move_time + terminal_hold
    max_iterations = int(
        config["max_iterations"]
        if args.max_iterations is None
        else args.max_iterations
    )

    if abs(total_time - 3.0) > 1.0e-12:
        raise ValueError("The configured reposition must total exactly 3.0 s")
    if abs(total_time / dt - round(total_time / dt)) > 1.0e-9:
        raise ValueError("The total duration must be an integer multiple of dt")

    plant_payload = NOMINAL_PAYLOAD
    output_npz, output_png = OUTPUT_NPZ, OUTPUT_PNG

    if args.replay_only:
        if not OUTPUT_NPZ.is_file():
            raise FileNotFoundError(
                f"Saved nominal trajectory not found: {OUTPUT_NPZ}\n"
                "Run python -m scripts.move_forward once without --replay-only."
            )
        with np.load(OUTPUT_NPZ, allow_pickle=False) as archive:
            replay_physics_dt = float(
                np.asarray(archive["physics_timestep"]).reshape(())
            ) if "physics_timestep" in archive.files else physics_dt
        model = mujoco.MjModel.from_xml_string(
            build_xml(ROBOT, dt=replay_physics_dt, payload=plant_payload)
        )
        replay_K_lqi = nominal_balance_gains()
        saved = load_saved_fixed_gain_trajectory(
            OUTPUT_NPZ,
            model,
            fallback_K_lqi=replay_K_lqi,
            fallback_integral_limit=float(config["integral_limit"]),
        )
        replay_payload_sweep_in_viewer(
            model,
            saved,
            NOMINAL_PAYLOAD,
            PAYLOAD_SWEEP,
            robot=NOMINAL_ROBOT,
            control_parameters=CONTROL_PARAMETERS,
            speed=args.speed,
        )
        return

    model = mujoco.MjModel.from_xml_string(
        build_xml(ROBOT, dt=physics_dt, payload=plant_payload)
    )
    addresses = get_model_addresses(model)
    arm_angle = np.radians(float(config["arm_angle_deg"]))
    yaw = np.radians(float(config["yaw_deg"]))

    print(f"Optimization model: {plant_payload.summary()}")
    print("Perturbed viewer plants reuse the same nominal torque trajectory.")
    print("Solving fixed-arm static equilibrium ...")
    equilibrium = solve_static_equilibrium(
        model,
        arm_angle,
        wheel_radius=ROBOT["wheel_radius"],
    )
    print(
        f"  arm={np.degrees(equilibrium.arm_angle):.2f} deg, "
        f"pitch={np.degrees(equilibrium.pitch):+.3f} deg, "
        f"z={equilibrium.chassis_z:.5f} m, "
        f"arm torque={equilibrium.control[addresses.arm_motor]:+.4f} N m, "
        f"max|scaled accel|={equilibrium.max_scaled_acceleration:.3e}"
    )
    if args.equilibrium_only:
        return

    reference = build_reposition_reference_trajectory(
        model,
        equilibrium,
        x_initial=x_initial,
        x_final=x_final,
        arm_angle=arm_angle,
        yaw=yaw,
        pre_hold_time=pre_hold,
        move_time=move_time,
        settle_time=terminal_hold,
        dt=dt,
        wheel_radius=ROBOT["wheel_radius"],
    )
    start_index = int(round(pre_hold / dt))
    translation_end_index = int(round((pre_hold + move_time) / dt))

    print("Reposition plan:")
    print(
        f"  feedback initial hold: 0.000 to {pre_hold:.3f} s "
        f"({start_index} intervals)"
    )
    print(
        f"  iLQR translation:      {pre_hold:.3f} to "
        f"{pre_hold + move_time:.3f} s"
    )
    print(
        f"  iLQR terminal hold:    {pre_hold + move_time:.3f} to "
        f"{total_time:.3f} s"
    )
    print(
        f"  full iLQR horizon:     {pre_hold:.3f} to {total_time:.3f} s "
        f"({reference.intervals - start_index} intervals)"
    )
    print(f"  translation:          {x_initial:.3f} to {x_final:.3f} m")
    print(
        f"  arm/yaw:              {np.degrees(arm_angle):.0f} deg fixed / "
        f"{np.degrees(yaw):.0f} deg fixed"
    )
    print("  contact model:        smooth d0=0, NoSlip disabled")

    K_lqi = nominal_balance_gains()
    controller_parameters = CONTROL_PARAMETERS
    fall_angle = np.radians(float(config["fall_angle_deg"]))
    integral_limit = float(config["integral_limit"])

    print(
        f"Generating feedback baseline: {reference.intervals} intervals "
        f"at {dt:.4f} s ..."
    )
    nominal, nominal_diagnostics = generate_controller_nominal(
        model,
        reference,
        equilibrium,
        K_lqi=K_lqi,
        robot=NOMINAL_ROBOT,
        control_parameters=controller_parameters,
        dt=dt,
        integral_limit=integral_limit,
        fall_angle_radians=fall_angle,
    )
    print_terminal(model, nominal, reference, addresses, "Feedback baseline")
    print_controller_diagnostics(nominal_diagnostics, "Baseline")

    nominal_replay = replay_open_loop(model, nominal, nominal.ctrl)
    if nominal_replay is None:
        raise RuntimeError("The feedback baseline did not replay open loop")
    print(
        f"  baseline replay max error: "
        f"{maximum_trajectory_difference(model, nominal, nominal_replay):.3e}"
    )

    optimization_nominal = slice_trajectory(
        nominal,
        start_index,
        reference.intervals,
    )
    optimization_reference = slice_reference(
        reference,
        start_index,
        reference.intervals,
    )
    hold_start_in_horizon = translation_end_index - start_index
    weights = reposition_weights(
        model,
        config,
        intervals=optimization_nominal.intervals,
        hold_start_index=hold_start_in_horizon,
    )
    print(
        "  terminal-hold control weight: "
        f"quadratic ramp 1x to {float(config['R_hold_multiplier']):g}x R "
        f"over {optimization_nominal.intervals - hold_start_in_horizon} "
        "intervals"
    )
    baseline_cost = trajectory_cost(
        model,
        optimization_nominal,
        optimization_reference,
        weights,
    )
    print(f"  reposition-specific baseline cost: {baseline_cost:.9g}")

    if args.nominal_only or max_iterations <= 0:
        print("Nominal-only check complete; iLQR was not run.")
        return

    print(
        "Optimizing translation plus terminal hold "
        f"({max_iterations} iterations maximum) ..."
    )
    result = optimize_ilqr(
        model,
        optimization_nominal,
        optimization_reference,
        weights=weights,
        options=ILQROptions(
            max_iterations=max_iterations,
            derivative_epsilon=float(config["derivative_epsilon"]),
            centered_differences=bool(config["centered_differences"]),
            fixed_solver_iterations=int(config["fixed_solver_iterations"]),
            regularization_initial=float(config["regularization_initial"]),
            relative_cost_tolerance=float(config["relative_cost_tolerance"]),
            line_search_alphas=tuple(
                float(value) for value in config["line_search_alphas"]
            ),
            fall_angle_radians=fall_angle,
        ),
        verbose=True,
    )

    optimized = combine_prehold_and_optimized(
        model,
        nominal,
        result.trajectory,
        start_index,
    )
    print_terminal(model, optimized, reference, addresses, "Three-second result")
    print(f"  accepted iLQR steps:        {sum(r.accepted for r in result.iterations)}")
    print(f"  accepted cost history:      {result.cost_history}")
    print(
        f"  optimized horizon cost:     "
        f"{trajectory_cost(model, result.trajectory, optimization_reference, weights):.9g}"
    )
    print(f"  optimized-horizon replay max error: {result.replay_maximum_error:.3e}")

    complete_replay = replay_open_loop(model, optimized, optimized.ctrl)
    if complete_replay is None:
        raise RuntimeError("The complete reposition trajectory did not replay")
    print(
        f"  complete 3 s replay max error: "
        f"{maximum_trajectory_difference(model, optimized, complete_replay):.3e}"
    )

    save_results(
        model,
        reference,
        nominal,
        optimized,
        result,
        weights,
        start_index,
        K_lqi,
        integral_limit,
        output_npz=output_npz,
        payload_enabled=True,
    )
    plot_results(
        reference,
        nominal,
        optimized,
        result,
        addresses,
        output_png=output_png,
        payload_enabled=True,
    )
    print(f"  trajectory: {output_npz}")
    print(f"  plot:       {output_png}")

    if not args.no_view:
        saved = SavedTrajectory(
            qpos0=optimized.qpos[0].copy(),
            qvel0=optimized.qvel[0].copy(),
            act0=optimized.act[0].copy() if model.na else np.zeros(0),
            qacc_warmstart0=optimized.qacc_warmstart[0].copy(),
            ctrl=optimized.ctrl.copy(),
            timestep=dt,
            nominal_qpos=optimized.qpos.copy(),
            nominal_qvel=optimized.qvel.copy(),
            nominal_act=optimized.act.copy(),
            K_lqi=K_lqi.copy(),
            integral_limit=integral_limit,
        )
        replay_payload_sweep_in_viewer(
            model,
            saved,
            NOMINAL_PAYLOAD,
            PAYLOAD_SWEEP,
            robot=NOMINAL_ROBOT,
            control_parameters=CONTROL_PARAMETERS,
            speed=args.speed,
        )



def main(argv=None):
    move_forward(argv)


if __name__ == "__main__":
    main()
