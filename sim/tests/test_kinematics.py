#!/usr/bin/env python3
"""
Test: verify x = r*(phi_enc + theta) matches freejoint position.
The robot MUST be controlled (balanced) for no-slip to hold.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from config.robot import ROBOT_PARAMS as ROBOT
from config.control_params import Q_DIAG, R_COST, ARM_KP, ARM_KD, KP_YAW, KD_YAW
from config.sim_params import CONTROL_DT, DT
from model.builder import build_xml
from model.dynamics import build_state_space, solve_lqi_discrete
from control.lqi_controller import LQIController
from control.state_estimator import (BalanceSensorSample,
                                     PerfectStateEstimator,
                                     load_estimator_config)


def get_pitch(qpos):
    w, x, y, z = qpos[3:7]
    bz_x = 2*(x*z + w*y)
    bz_z = 1 - 2*(x*x + y*y)
    return np.arctan2(bz_x, bz_z)


def test_no_slip():
    """
    Push the robot WHILE BALANCED and verify encoder-based x
    matches freejoint x throughout the motion.
    """
    # --- Setup ---
    xml = build_xml(ROBOT, dt=DT, use_tire_compliance=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    A, B, _ = build_state_space(ROBOT)
    K_lqi, _, _ = solve_lqi_discrete(A, B, Q_DIAG, R_COST, CONTROL_DT)
    substeps = int(round(CONTROL_DT / DT))
    pending = None

    def sadr(name):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return model.sensor_adr[sid]

    GYRO = sadr("imu_gyro")
    LW_P = sadr("left_wheel_pos")
    RW_P = sadr("right_wheel_pos")
    LW_V = sadr("left_wheel_vel")
    RW_V = sadr("right_wheel_vel")
    ARM_P = sadr("arm_pos")

    arm_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm")
    arm_qadr = model.jnt_qposadr[arm_jid]
    chassis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")

    wr = ROBOT["wheel_radius"]

    # --- Reset ---
    mujoco.mj_resetData(model, data)
    data.qpos[2] = wr
    data.qpos[arm_qadr] = np.radians(0.0)
    mujoco.mj_forward(model, data)

    # --- Active controller used by the simulator ---
    ctrl_params = {
        "arm_kp": ARM_KP,
        "arm_kd": ARM_KD,
        "kp_yaw": KP_YAW,
        "kd_yaw": KD_YAW,
    }
    controller = LQIController(K_lqi, ROBOT, ctrl_params, CONTROL_DT)
    estimator_config = load_estimator_config()
    estimator = PerfectStateEstimator(
        wheel_radius=wr,
        dt=CONTROL_DT,
        sensor_config=estimator_config["simulated_sensors"],
    )
    controller.reset()
    controller.arm_target = np.radians(0.0)

    # --- Run: push at t=0.5s for 0.2s, observe for 4s total ---
    errors = []
    x_enc_list = []
    x_free_list = []
    t_list = []

    PUSH_START = 0.5
    PUSH_END = 0.7
    PUSH_FORCE = 80.0  # moderate push
    N_STEPS = int(4.0 / DT)  # 4 seconds

    for step in range(N_STEPS):
        t = step * DT

        # --- Apply push ---
        if PUSH_START <= t < PUSH_END:
            data.xfrc_applied[chassis_id, 0] = PUSH_FORCE
        else:
            data.xfrc_applied[chassis_id, :] = 0

        # --- Read sensors ---
        pitch = get_pitch(data.qpos)
        gyro_y = data.sensordata[GYRO + 1]
        phi_enc_l = data.sensordata[LW_P]
        phi_enc_r = data.sensordata[RW_P]
        phi_dot_l = data.sensordata[LW_V]
        phi_dot_r = data.sensordata[RW_V]

        phi_enc = 0.5 * (phi_enc_l + phi_enc_r)
        phi_dot = 0.5 * (phi_dot_l + phi_dot_r)

        # --- Encoder-based position (the formula under test) ---
        x_encoder = wr * (phi_enc + pitch)
        v_encoder = wr * (phi_dot + gyro_y)

        # --- Ground truth ---
        x_freejoint = data.qpos[0]

        # --- Estimator + LQI controller (keeps robot upright) ---
        sample = BalanceSensorSample(
            left_wheel_angle=phi_enc_l,
            right_wheel_angle=phi_enc_r,
            left_wheel_rate=phi_dot_l,
            right_wheel_rate=phi_dot_r,
            pitch=pitch,
            pitch_rate=gyro_y,
        )
        # 200 Hz control tick; each command is applied over the next interval.
        if step % substeps == 0:
            x_hat = estimator.update(sample, controller.last_applied_balance_torque)
            new = controller.compute(
                state_estimate=x_hat,
                yaw=0.0,
                yaw_rate=0.0,
                arm_angle=data.sensordata[ARM_P],
                arm_rate=0.0,
            )
            if pending is None:
                pending = new
            data.ctrl[0], data.ctrl[1], data.ctrl[2] = pending
            pending = new

        # --- Step ---
        mujoco.mj_step(model, data)

        # --- Record (log every 10 steps) ---
        if step % 10 == 0:
            err = abs(x_encoder - x_freejoint)
            errors.append(err)
            x_enc_list.append(x_encoder)
            x_free_list.append(x_freejoint)
            t_list.append(t)

    # --- Results ---
    max_err = max(errors)
    avg_err = np.mean(errors)
    max_travel = max(abs(x) for x in x_free_list)

    print(f"  Max travel:           {max_travel*100:.1f} cm")
    print(f"  Max |x_enc - x_free|: {max_err*1000:.3f} mm")
    print(f"  Avg |x_enc - x_free|: {avg_err*1000:.3f} mm")

    # Should be very small — any error is from contact slip
    if max_err < 0.005:  # 5 mm
        print("  ✓ No-slip kinematics verified (< 5mm error)")
    elif max_err < 0.02:  # 20 mm
        print(f"  ⚠ Minor slip detected ({max_err*1000:.1f} mm) — "
              f"acceptable for soft contacts")
    else:
        print(f"  ✗ LARGE MISMATCH: {max_err*1000:.1f} mm — "
              f"check contact model or pitch extraction")

    assert max_err < 0.02, (
        f"Kinematic mismatch too large: {max_err*1000:.1f} mm. "
        f"Expected < 20 mm."
    )

    # Optional: print side-by-side at peak travel
    peak_idx = np.argmax(np.abs(x_free_list))
    print(f"\n  At peak travel (t={t_list[peak_idx]:.2f}s):")
    print(f"    x_encoder:   {x_enc_list[peak_idx]*100:+.2f} cm")
    print(f"    x_freejoint: {x_free_list[peak_idx]*100:+.2f} cm")
    print(f"    difference:  {(x_enc_list[peak_idx]-x_free_list[peak_idx])*1000:+.2f} mm")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  KINEMATICS TEST (with controller active)")
    print("="*60 + "\n")
    test_no_slip()
    print()