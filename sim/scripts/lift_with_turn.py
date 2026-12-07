"""Optimize and view the nominal-payload lift-with-turn motion.

Run:
    python -m scripts.lift_with_turn

The optimizer, LQI seed, arm gravity compensation and saved torque trajectory
all use the nominal 2 lb payload. The viewer tracks the saved desired states
with one constant nominal LQI gain vector and fixed arm/yaw gains while applying
the same saved feedforward torques to payload plants from 1 through 10 lb.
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
from optimization.equilibrium import (
    StaticEquilibrium,
    get_model_addresses,
    solve_equilibrium_path,
)
from optimization.hybrid_trajectory import (
    TrajectoryPhases,
    build_hybrid_trajectory,
    compute_trajectory_phases,
    slice_reference_trajectory,
    slice_state_trajectory,
)
from optimization.ilqr import (
    ILQROptions,
    ILQRResult,
    maximum_trajectory_difference,
    optimize_ilqr,
    replay_open_loop,
)
from optimization.mujoco_state import StateTrajectory, state_difference
from optimization.nominal_trajectory import (
    NominalDiagnostics,
    ReferenceTrajectory,
    build_reference_trajectory,
    generate_controller_nominal,
)
from optimization.trajectory_replay import (
    SavedTrajectory,
    load_saved_fixed_gain_trajectory,
)
from sim.interactive_payload import replay_payload_sweep_in_viewer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "lift_with_turn.json"
OUTPUT_DIRECTORY = PROJECT_ROOT / "viz"
OUTPUT_NPZ = OUTPUT_DIRECTORY / "lift_with_turn_nominal_2lb.npz"
OUTPUT_PNG = OUTPUT_DIRECTORY / "lift_with_turn_nominal_2lb.png"
NOMINAL_ROBOT = robot_with_payload(ROBOT, NOMINAL_PAYLOAD)
CONTROL_PARAMETERS = {
    "arm_kp": ARM_KP,
    "arm_kd": ARM_KD,
    "kp_yaw": KP_YAW,
    "kd_yaw": KD_YAW,
}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = {
        "arm_initial_deg",
        "arm_final_deg",
        "yaw_initial_deg",
        "yaw_final_deg",
        "physics_dt",
        "pre_hold_time",
        "move_time",
        "settle_time",
        "equilibrium_points",
        "max_iterations",
        "derivative_epsilon",
        "centered_differences",
        "fixed_solver_iterations",
        "integral_limit",
        "fall_angle_deg",
        "regularization_initial",
        "relative_cost_tolerance",
        "line_search_alphas",
    }
    missing = sorted(required - set(config))
    if missing:
        raise KeyError(f"Missing trajectory optimization settings: {missing}")
    return config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="CAD-model feedback/iLQR/feedback MuJoCo arm transition."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--equilibrium-only", action="store_true")
    parser.add_argument("--nominal-only", action="store_true")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--dt", type=float, help="MuJoCo physics timestep (controller runs at CONTROL_DT)")
    parser.add_argument("--move-time", type=float)
    parser.add_argument("--settle-time", type=float)
    parser.add_argument("--yaw-initial", type=float, help="Initial yaw in degrees")
    parser.add_argument("--yaw-final", type=float, help="Final yaw in degrees")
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
    sine_pitch = 2.0 * (w * y - z * x)
    return float(np.arcsin(np.clip(sine_pitch, -1.0, 1.0)))


def yaw_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    return float(np.arctan2(
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (y * y + z * z),
    ))


def print_equilibrium(label: str, equilibrium: StaticEquilibrium, addresses) -> None:
    control = equilibrium.control
    print(
        f"  {label:<7}: arm={np.degrees(equilibrium.arm_angle):7.2f} deg, "
        f"pitch={np.degrees(equilibrium.pitch):8.3f} deg, "
        f"z={equilibrium.chassis_z:.5f} m, "
        f"u=[{control[addresses.left_motor]:+.4f}, "
        f"{control[addresses.right_motor]:+.4f}, "
        f"{control[addresses.arm_motor]:+.4f}], "
        f"max|scaled accel|={equilibrium.max_scaled_acceleration:.3e}"
    )


def terminal_summary(
    model,
    trajectory: StateTrajectory,
    reference: ReferenceTrajectory,
    addresses,
    label: str,
) -> None:
    error = state_difference(
        model,
        reference.qpos[-1],
        reference.qvel[-1],
        reference.act[-1],
        trajectory.qpos[-1],
        trajectory.qvel[-1],
        trajectory.act[-1],
    )
    arm_error = (
        trajectory.qpos[-1, addresses.arm_qpos]
        - reference.qpos[-1, addresses.arm_qpos]
    )
    pitch_error = pitch_from_qpos(trajectory.qpos[-1]) - reference.pitch[-1]
    yaw_error = (
        yaw_from_qpos(trajectory.qpos[-1]) - reference.yaw[-1] + np.pi
    ) % (2.0 * np.pi) - np.pi
    final_control = trajectory.ctrl[-1]
    print(f"{label}:")
    print(f"  terminal tangent error norm: {np.linalg.norm(error):.6g}")
    print(f"  final arm error:             {np.degrees(arm_error):+.6f} deg")
    print(f"  final pitch error:           {np.degrees(pitch_error):+.6f} deg")
    print(f"  final yaw error:             {np.degrees(yaw_error):+.6f} deg")
    print(f"  final |qvel|:                {np.linalg.norm(trajectory.qvel[-1]):.6g}")
    print(
        "  final commanded control:    "
        f"[{final_control[addresses.left_motor]:+.5f}, "
        f"{final_control[addresses.right_motor]:+.5f}, "
        f"{final_control[addresses.arm_motor]:+.5f}] N m"
    )


def print_controller_diagnostics(
    diagnostics: NominalDiagnostics,
    label: str,
) -> None:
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


def save_results(
    model,
    reference: ReferenceTrajectory,
    nominal: StateTrajectory,
    hybrid: StateTrajectory,
    nominal_move: StateTrajectory,
    optimized_move: StateTrajectory,
    result: ILQRResult | None,
    equilibria: list[StaticEquilibrium],
    K_lqi: np.ndarray,
    addresses,
    phases: TrajectoryPhases,
    integral_limit: float,
) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cost_history = np.array([]) if result is None else np.asarray(result.cost_history)

    phase = np.full(reference.intervals, 2, dtype=np.int8)
    phase[: phases.move_start_index] = 0
    phase[phases.move_start_index : phases.move_end_index] = 1

    np.savez_compressed(
        OUTPUT_NPZ,
        time=hybrid.time,
        qpos=hybrid.qpos,
        qvel=hybrid.qvel,
        act=hybrid.act,
        ctrl=hybrid.ctrl,
        actuator_force=hybrid.actuator_force,
        qacc_warmstart=hybrid.qacc_warmstart,
        nominal_qpos=nominal.qpos,
        nominal_qvel=nominal.qvel,
        nominal_act=nominal.act,
        nominal_ctrl=nominal.ctrl,
        nominal_actuator_force=nominal.actuator_force,
        nominal_qacc_warmstart=nominal.qacc_warmstart,
        move_nominal_qpos=nominal_move.qpos,
        move_nominal_qvel=nominal_move.qvel,
        move_nominal_act=nominal_move.act,
        move_nominal_ctrl=nominal_move.ctrl,
        move_optimized_qpos=optimized_move.qpos,
        move_optimized_qvel=optimized_move.qvel,
        move_optimized_act=optimized_move.act,
        move_optimized_ctrl=optimized_move.ctrl,
        reference_qpos=reference.qpos,
        reference_qvel=reference.qvel,
        reference_act=reference.act,
        reference_ctrl=reference.ctrl,
        reference_yaw=reference.yaw,
        reference_yaw_rate=reference.yaw_rate,
        equilibrium_arm=np.array([item.arm_angle for item in equilibria]),
        equilibrium_pitch=np.array([item.pitch for item in equilibria]),
        equilibrium_arm_torque=np.array([
            item.control[addresses.arm_motor] for item in equilibria
        ]),
        **gain_arrays_for_archive(K_lqi),
        integral_limit=np.float64(integral_limit),
        controller_architecture=np.array(
            "scheduled_lqi_plus_feedforward"
            if isinstance(K_lqi, GainSchedule)
            else "fixed_lqi_plus_feedforward"
        ),
        optimizer_cost_history=cost_history,
        control_phase=phase,
        command_start_index=np.int64(phases.command_start_index),
        command_end_index=np.int64(phases.command_end_index),
        command_start_time=np.float64(phases.command_start_time),
        command_end_time=np.float64(phases.command_end_time),
        optimization_start_index=np.int64(phases.optimization_start_index),
        optimization_end_index=np.int64(phases.optimization_end_index),
        optimization_start_time=np.float64(phases.optimization_start_time),
        optimization_end_time=np.float64(phases.optimization_end_time),
        settle_integral_reset=np.int8(1),
        nominal_payload_mass_lb=np.float64(NOMINAL_PAYLOAD.mass_lb),
        nominal_payload_mass_kg=np.float64(NOMINAL_PAYLOAD.mass_kg),
        payload_radius_m=np.float64(NOMINAL_PAYLOAD.radius_m),
        payload_center_arm_frame_m=np.asarray(
            NOMINAL_PAYLOAD.center_arm_frame_m, dtype=float
        ),
        timestep=float(CONTROL_DT),
        physics_timestep=float(model.opt.timestep),
    )


def plot_results(
    reference: ReferenceTrajectory,
    nominal: StateTrajectory,
    hybrid: StateTrajectory,
    result: ILQRResult | None,
    addresses,
    phases: TrajectoryPhases,
) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    time = hybrid.time
    nominal_pitch = np.degrees([pitch_from_qpos(q) for q in nominal.qpos])
    hybrid_pitch = np.degrees([pitch_from_qpos(q) for q in hybrid.qpos])
    nominal_yaw = np.degrees(np.unwrap([yaw_from_qpos(q) for q in nominal.qpos]))
    hybrid_yaw = np.degrees(np.unwrap([yaw_from_qpos(q) for q in hybrid.qpos]))

    figure, axes = plt.subplots(3, 2, figsize=(12, 11), sharex=True)
    axes[0, 0].plot(time, np.degrees(reference.arm_angle), "--", label="reference")
    axes[0, 0].plot(
        time,
        np.degrees(nominal.qpos[:, addresses.arm_qpos]),
        label="feedback baseline",
    )
    axes[0, 0].plot(
        time,
        np.degrees(hybrid.qpos[:, addresses.arm_qpos]),
        label="CAD hybrid",
    )
    axes[0, 0].set_ylabel("Arm angle (deg)")
    axes[0, 0].legend()

    axes[0, 1].plot(time, np.degrees(reference.pitch), "--", label="reference")
    axes[0, 1].plot(time, nominal_pitch, label="feedback baseline")
    axes[0, 1].plot(time, hybrid_pitch, label="CAD hybrid")
    axes[0, 1].set_ylabel("Pitch (deg)")
    axes[0, 1].legend()

    control_time = time[:-1]
    for actuator_index, name in (
        (addresses.left_motor, "Left wheel"),
        (addresses.right_motor, "Right wheel"),
        (addresses.arm_motor, "Arm"),
    ):
        axes[1, 0].plot(
            control_time,
            nominal.ctrl[:, actuator_index],
            alpha=0.65,
            label=f"{name} baseline",
        )
        axes[1, 0].plot(
            control_time,
            hybrid.ctrl[:, actuator_index],
            label=f"{name} CAD",
        )
    axes[1, 0].set_ylabel("Commanded torque (N m)")
    axes[1, 0].legend(ncol=2, fontsize=8)

    axes[1, 1].plot(time, np.degrees(reference.yaw), "--", label="reference")
    axes[1, 1].plot(time, nominal_yaw, label="feedback baseline")
    axes[1, 1].plot(time, hybrid_yaw, label="CAD hybrid")
    axes[1, 1].set_ylabel("Yaw (deg)")
    axes[1, 1].legend()

    axes[2, 0].plot(
        time,
        np.linalg.norm(nominal.qvel, axis=1),
        label="feedback baseline",
    )
    axes[2, 0].plot(
        time,
        np.linalg.norm(hybrid.qvel, axis=1),
        label="CAD hybrid",
    )
    axes[2, 0].set_ylabel("|qvel|")
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 0].legend()

    if result is not None and result.cost_history:
        axes[2, 1].plot(
            np.arange(len(result.cost_history)),
            result.cost_history,
            marker="o",
        )
        axes[2, 1].set_yscale("log")
    axes[2, 1].set_ylabel("Full-move iLQR cost")
    axes[2, 1].set_xlabel("Accepted trajectory")

    for axis in axes.flat:
        axis.axvline(
            phases.command_start_time,
            linestyle="--",
            linewidth=0.8,
            alpha=0.55,
        )
        axis.axvline(
            phases.command_end_time,
            linestyle="--",
            linewidth=0.8,
            alpha=0.55,
        )
        axis.axvline(
            phases.optimization_start_time,
            linestyle=":",
            linewidth=1.2,
        )
        axis.axvline(
            phases.optimization_end_time,
            linestyle=":",
            linewidth=1.2,
        )

    figure.suptitle(
        "CAD: feedback pre-hold, full-move iLQR, feedback settling"
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_PNG, dpi=160)
    plt.close(figure)


def lift_with_turn(argv=None):
    args = parse_args(argv)
    config = load_config(args.config)

    physics_dt = float(config["physics_dt"] if args.dt is None else args.dt)
    dt = CONTROL_DT  # controller / iLQR interval; torques held between ticks
    pre_hold_time = float(config["pre_hold_time"])
    move_time = float(
        config["move_time"] if args.move_time is None else args.move_time
    )
    settle_time = float(
        config["settle_time"] if args.settle_time is None else args.settle_time
    )
    yaw_initial_deg = float(
        config["yaw_initial_deg"] if args.yaw_initial is None else args.yaw_initial
    )
    yaw_final_deg = float(
        config["yaw_final_deg"] if args.yaw_final is None else args.yaw_final
    )
    max_iterations = int(
        config["max_iterations"]
        if args.max_iterations is None
        else args.max_iterations
    )
    if (
        dt <= 0.0
        or move_time <= 0.0
        or pre_hold_time < 0.0
        or settle_time < 0.0
    ):
        raise ValueError(
            "dt and move_time must be positive; hold/settle times cannot be negative"
        )

    if args.replay_only:
        if not OUTPUT_NPZ.is_file():
            raise FileNotFoundError(
                f"Saved nominal trajectory not found: {OUTPUT_NPZ}\n"
                "Run python -m scripts.lift_with_turn once without --replay-only."
            )
        with np.load(OUTPUT_NPZ, allow_pickle=False) as archive:
            replay_physics_dt = float(
                np.asarray(archive["physics_timestep"]).reshape(())
            ) if "physics_timestep" in archive.files else physics_dt
        model = mujoco.MjModel.from_xml_string(
            build_xml(ROBOT, dt=replay_physics_dt, payload=NOMINAL_PAYLOAD)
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
        build_xml(ROBOT, dt=physics_dt, payload=NOMINAL_PAYLOAD)
    )
    addresses = get_model_addresses(model)

    print(f"Optimization model: {NOMINAL_PAYLOAD.summary()}")
    print("Perturbed viewer plants reuse the same nominal torque trajectory.")

    arm_grid = np.radians(np.linspace(
        config["arm_initial_deg"],
        config["arm_final_deg"],
        int(config["equilibrium_points"]),
    ))
    print("Solving static endpoints and equilibrium path ...")
    equilibria = solve_equilibrium_path(
        model,
        arm_grid,
        wheel_radius=ROBOT["wheel_radius"],
    )
    print_equilibrium("initial", equilibria[0], addresses)
    print_equilibrium("final", equilibria[-1], addresses)
    if args.equilibrium_only:
        print("Equilibrium-only check complete.")
        return

    reference = build_reference_trajectory(
        model,
        equilibria,
        pre_hold_time=pre_hold_time,
        move_time=move_time,
        settle_time=settle_time,
        dt=dt,
        wheel_radius=ROBOT["wheel_radius"],
        track_width=ROBOT["track_width"],
        yaw_initial=np.radians(yaw_initial_deg),
        yaw_final=np.radians(yaw_final_deg),
    )
    phases = compute_trajectory_phases(reference, dt)
    print("CAD phase plan:")
    print(
        f"  feedback pre-hold: 0.000 to {phases.move_start_time:.3f} s "
        f"({phases.pre_hold_intervals} intervals)"
    )
    print(
        f"  full iLQR move:     {phases.move_start_time:.3f} to "
        f"{phases.move_end_time:.3f} s "
        f"({phases.move_intervals} intervals)"
    )
    print(
        f"  feedback settling: {phases.move_end_time:.3f} to "
        f"{reference.time[-1]:.3f} s "
        f"({phases.settle_intervals} intervals)"
    )
    print("  contact model:      smooth d0=0, NoSlip disabled")

    K_lqi = nominal_balance_gains()
    controller_parameters = CONTROL_PARAMETERS
    fall_angle_radians = np.radians(config["fall_angle_deg"])
    integral_limit = float(config["integral_limit"])

    print(
        "Generating the complete feedback-controller baseline: "
        f"{reference.intervals} intervals at {dt:.4f} s ..."
    )
    nominal, nominal_diagnostics = generate_controller_nominal(
        model,
        reference,
        equilibria[0],
        K_lqi=K_lqi,
        robot=NOMINAL_ROBOT,
        control_parameters=controller_parameters,
        dt=dt,
        integral_limit=integral_limit,
        fall_angle_radians=fall_angle_radians,
    )
    terminal_summary(model, nominal, reference, addresses, "Feedback baseline")
    print_controller_diagnostics(nominal_diagnostics, "Baseline")

    nominal_replay = replay_open_loop(model, nominal, nominal.ctrl)
    if nominal_replay is None:
        raise RuntimeError("The baseline torque sequence did not replay open loop")
    nominal_replay_error = maximum_trajectory_difference(
        model,
        nominal,
        nominal_replay,
    )
    print(f"  baseline open-loop replay max error: {nominal_replay_error:.3e}")

    nominal_move = slice_state_trajectory(
        nominal,
        phases.move_start_index,
        phases.move_end_index,
    )
    move_reference = slice_reference_trajectory(
        reference,
        phases.move_start_index,
        phases.move_end_index,
    )

    result = None
    optimized_move = nominal_move
    settle_diagnostics = None
    hybrid = nominal

    if not args.nominal_only and max_iterations > 0:
        print(
            "Refining the complete commanded-motion segment with MuJoCo iLQR "
            f"({max_iterations} iterations maximum) ..."
        )
        options = ILQROptions(
            max_iterations=max_iterations,
            derivative_epsilon=float(config["derivative_epsilon"]),
            centered_differences=bool(config["centered_differences"]),
            fixed_solver_iterations=int(config["fixed_solver_iterations"]),
            regularization_initial=float(config["regularization_initial"]),
            relative_cost_tolerance=float(config["relative_cost_tolerance"]),
            line_search_alphas=tuple(
                float(value) for value in config["line_search_alphas"]
            ),
            fall_angle_radians=fall_angle_radians,
        )
        result = optimize_ilqr(
            model,
            nominal_move,
            move_reference,
            options=options,
            verbose=True,
        )
        optimized_move = result.trajectory
        terminal_summary(
            model,
            optimized_move,
            move_reference,
            addresses,
            "Full-move handoff",
        )
        accepted_steps = sum(record.accepted for record in result.iterations)
        print(f"  accepted iLQR steps:        {accepted_steps}")
        print(f"  accepted cost history:      {result.cost_history}")
        print(f"  move replay max error:      {result.replay_maximum_error:.3e}")
        if accepted_steps == 0:
            print(
                "  NOTE: no iLQR update was accepted; the move segment "
                "remains the controller seed."
            )

        print("Running feedback-controller settling from the optimized handoff ...")
        hybrid, settle_diagnostics = build_hybrid_trajectory(
            model,
            reference,
            nominal,
            optimized_move,
            phases,
            K_lqi=K_lqi,
            robot=NOMINAL_ROBOT,
            control_parameters=controller_parameters,
            dt=dt,
            integral_limit=integral_limit,
            fall_angle_radians=fall_angle_radians,
        )
        terminal_summary(model, hybrid, reference, addresses, "CAD hybrid result")
        if settle_diagnostics is not None:
            print_controller_diagnostics(settle_diagnostics, "Settling")

        hybrid_replay = replay_open_loop(model, hybrid, hybrid.ctrl)
        if hybrid_replay is None:
            raise RuntimeError("The complete CAD hybrid torque sequence did not replay")
        hybrid_replay_error = maximum_trajectory_difference(
            model,
            hybrid,
            hybrid_replay,
        )
        print(f"  complete hybrid replay max error: {hybrid_replay_error:.3e}")
    else:
        print("Nominal-only check complete; iLQR was not run.")

    save_results(
        model,
        reference,
        nominal,
        hybrid,
        nominal_move,
        optimized_move,
        result,
        equilibria,
        K_lqi,
        addresses,
        phases,
        integral_limit,
    )
    plot_results(reference, nominal, hybrid, result, addresses, phases)
    print(f"  trajectory: {OUTPUT_NPZ}")
    print(f"  plot:       {OUTPUT_PNG}")

    if not args.no_view:
        saved = SavedTrajectory(
            qpos0=hybrid.qpos[0].copy(),
            qvel0=hybrid.qvel[0].copy(),
            act0=hybrid.act[0].copy() if model.na else np.zeros(0),
            qacc_warmstart0=hybrid.qacc_warmstart[0].copy(),
            ctrl=hybrid.ctrl.copy(),
            timestep=dt,
            nominal_qpos=hybrid.qpos.copy(),
            nominal_qvel=hybrid.qvel.copy(),
            nominal_act=hybrid.act.copy(),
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
    lift_with_turn(argv)


if __name__ == "__main__":
    main()
