"""Headless copy of scripts.balance: start tilted 15 deg, 40 N push at 3 s,
arm to 90 deg over 2 s from 6 s (or a step, with "step"), 16 s total.  Gains are designed for the nominal 2 lb
payload; the plant payload is swept 1..10 lb (and optionally beyond).

python bb_balance.py <sim dir> <out dir> [estimator] [noise] [step] [fixed]

"scheduled" interpolates gains tabulated against arm angle instead of the one
arm-down gain vector (config SCHEDULE_GAINS_ON_ARM_ANGLE).
"""

from __future__ import annotations

import json
import sys

import numpy as np

from bb_common import setup

setup(sys.argv[1])
OUT = sys.argv[2]
EST = sys.argv[3] if len(sys.argv) > 3 else "perfect"
NOISE = "noise" in sys.argv[4:]
SCHEDULED = "scheduled" in sys.argv[4:]  # gains scheduled on arm angle
STEP = "step" in sys.argv[4:]  # step the arm to 90 deg instead of the 2 s ramp

import mujoco  # noqa: E402

from config.control_params import ARM_KD, ARM_KP, KD_YAW, KP_YAW  # noqa: E402
from config.payload import NOMINAL_PAYLOAD  # noqa: E402
from config.robot import ROBOT_PARAMS as CAD_ROBOT  # noqa: E402
from config.sim_params import ARM_INITIAL, CONTROL_DT, DT, EVENTS, INITIAL_PITCH, SIM_TIME  # noqa: E402
from control.lqi_controller import LQIController  # noqa: E402
from control.state_estimator import (BalanceSensorSample, create_state_estimator,  # noqa: E402
                                     load_estimator_config)
from model.builder import build_xml  # noqa: E402
from model.dynamics import build_state_space  # noqa: E402
from model.gain_schedule import nominal_balance_gains  # noqa: E402
from model.payload_dynamics import robot_with_payload  # noqa: E402
from sim.events import EventScheduler  # noqa: E402
from sim.interactive_payload import payload_body_id, pitch_from_qpos, set_payload_mass  # noqa: E402

NOMINAL_ROBOT = robot_with_payload(CAD_ROBOT, NOMINAL_PAYLOAD)


def yaw_from_qpos(q):
    w, x, y, z = q[3:7]
    return float(np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))


def run(mass_lb: float, record: bool = False):
    model = mujoco.MjModel.from_xml_string(build_xml(CAD_ROBOT, dt=DT, payload=NOMINAL_PAYLOAD))
    data = mujoco.MjData(model)
    sa = lambda n: int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, n)])
    aid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    gyro, apos, avel = sa("imu_gyro"), sa("arm_pos"), sa("arm_vel")
    lv, rv, lp, rp = sa("left_wheel_vel"), sa("right_wheel_vel"), sa("left_wheel_pos"), sa("right_wheel_pos")
    lm, rm, am = aid("left_motor"), aid("right_motor"), aid("arm_motor")
    arm_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm")])
    chassis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")

    A, B, _ = build_state_space(NOMINAL_ROBOT)
    K = nominal_balance_gains(scheduled=True if SCHEDULED else None)
    nsub = int(round(CONTROL_DT / DT))
    set_payload_mass(model, data, body_id=payload_body_id(model), mass_lb=mass_lb,
                     radius_m=NOMINAL_PAYLOAD.radius_m)
    mujoco.mj_resetData(model, data)
    data.qpos[2] = float(CAD_ROBOT["wheel_radius"])
    data.qpos[3] = np.cos(0.5 * INITIAL_PITCH)
    data.qpos[5] = np.sin(0.5 * INITIAL_PITCH)
    data.qpos[arm_q] = ARM_INITIAL
    mujoco.mj_forward(model, data)

    cp = {"arm_kp": ARM_KP, "arm_kd": ARM_KD, "kp_yaw": KP_YAW, "kd_yaw": KD_YAW}
    ctl = LQIController(K, NOMINAL_ROBOT, cp, CONTROL_DT)
    ctl.reset()
    ctl.arm_target = ARM_INITIAL
    est = create_state_estimator(mode=EST, A=A, B=B, wheel_radius=float(CAD_ROBOT["wheel_radius"]),
                                 dt=CONTROL_DT, estimator_config=load_estimator_config(),
                                 simulate_sensor_imperfections=NOISE)

    def sample():
        return BalanceSensorSample(
            left_wheel_angle=float(data.sensordata[lp]), right_wheel_angle=float(data.sensordata[rp]),
            left_wheel_rate=float(data.sensordata[lv]), right_wheel_rate=float(data.sensordata[rv]),
            pitch=float(pitch_from_qpos(data.qpos)), pitch_rate=float(data.sensordata[gyro + 1]))

    s0 = sample()
    r = float(CAD_ROBOT["wheel_radius"])
    phi = 0.5 * (s0.left_wheel_angle + s0.right_wheel_angle)
    phid = 0.5 * (s0.left_wheel_rate + s0.right_wheel_rate)
    est.reset(np.array([r * (phi + s0.pitch), r * (phid + s0.pitch_rate), s0.pitch, s0.pitch_rate]), s0)
    events = [dict(e) for e in EVENTS]
    if STEP:
        for e in events:
            e.pop("ramp", None)
    sched = EventScheduler(events)
    prev = 0.0
    pending = None
    step = 0
    u = (0.0, 0.0, 0.0)
    log = []
    fell = None
    import io, contextlib
    while data.time < SIM_TIME - 1e-12:
        with contextlib.redirect_stdout(io.StringIO()):
            sched.process(data.time, data, chassis, ctl)
        if step % nsub == 0:  # 200 Hz control tick; command applied one tick later
            s = sample()
            xh = est.update(s, prev)
            new = ctl.compute(state_estimate=xh, yaw=yaw_from_qpos(data.qpos),
                              yaw_rate=float(data.sensordata[gyro + 2]),
                              arm_angle=float(data.sensordata[apos]), arm_rate=float(data.sensordata[avel]))
            u = new if pending is None else pending
            pending = new
            data.ctrl[lm], data.ctrl[rm], data.ctrl[am] = u
        t = data.time
        mujoco.mj_step(model, data)
        step += 1
        prev = data.actuator_force[lm] + data.actuator_force[rm]  # total axle torque
        p = pitch_from_qpos(data.qpos)
        if record:
            log.append([t, data.qpos[0], p, data.qpos[arm_q], u[0], u[1], u[2],
                        r * (0.5 * (data.sensordata[lp] + data.sensordata[rp]) + p)])
        else:
            log.append([t, data.qpos[0], p, data.qpos[arm_q], u[0], u[1], u[2], 0.0])
        if abs(p) > np.radians(80.0):
            fell = float(data.time)
            break
    L = np.array(log)
    after_push = L[L[:, 0] >= 3.0]
    push_window = L[(L[:, 0] >= 3.0) & (L[:, 0] < 6.0)]  # before the arm moves
    after_arm = L[L[:, 0] >= 6.0]
    summary = {
        "mass_lb": mass_lb,
        "fell_at": fell,
        "upright_at_end": bool(fell is None and abs(L[-1, 2]) < np.radians(45.0) and abs(L[-1, 1]) < 2.0),
        "max_pitch_deg": float(np.degrees(np.max(np.abs(L[:, 2])))),
        "max_pitch_after_push_deg": float(np.degrees(np.max(np.abs(after_push[:, 2])))) if len(after_push) else None,
        "push_peak_pitch_deg": float(np.degrees(np.max(np.abs(push_window[:, 2])))) if len(push_window) else None,
        "push_travel": float(np.max(push_window[:, 1]) - push_window[0, 1]) if len(push_window) else None,
        "max_x_after_push": float(np.max(after_push[:, 1]) - after_push[0, 1]) if len(after_push) else None,
        "final_x": float(L[-1, 1]),
        "final_pitch_deg": float(np.degrees(L[-1, 2])),
        "final_arm_deg": float(np.degrees(L[-1, 3])),
        "max_wheel_torque": float(np.max(np.abs(L[:, 4:6]))),
        "max_arm_torque": float(np.max(np.abs(L[:, 6]))),
        "max_arm_torque_after_6s": float(np.max(np.abs(after_arm[:, 6]))) if len(after_arm) else None,
    }
    return summary, L


if __name__ == "__main__":
    tag = EST + ("_noise" if NOISE else "") + ("_step" if STEP else "") + ("_scheduled" if SCHEDULED else "")
    rows = []
    for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]:
        s, L = run(float(m), record=(m == 2))
        rows.append(s)
        if m == 2:
            np.save(f"{OUT}/balance_{tag}_2lb.npy", L)
        print("%5.1f lb fell=%s upright=%s push peak=%.2f travel=%.3f maxpitch=%.2f final arm=%.2f pitch=%.3f x=%.3f wheel=%.2f arm=%.2f" % (
            m, s["fell_at"], s["upright_at_end"], s["push_peak_pitch_deg"] or -1, s["push_travel"] or -1, s["max_pitch_deg"],
            s["final_arm_deg"], s["final_pitch_deg"], s["final_x"], s["max_wheel_torque"], s["max_arm_torque"]))
    with open(f"{OUT}/balance_{tag}.json", "w") as f:
        json.dump(rows, f, indent=1)
