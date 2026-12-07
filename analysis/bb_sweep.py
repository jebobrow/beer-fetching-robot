"""Payload robustness of the two planned motions, headless.

Each saved nominal (2 lb) motion is replayed with the runtime controller the
viewer uses: saved feedforward torque + one constant LQI gain vector + fixed
arm and yaw PD gains, tracking the saved states.  Only the plant's payload
mass changes.  After the horizon, the same law keeps tracking the last saved
state for HOLD seconds (feedforward = the static-equilibrium command) so we can see
whether the robot settles.

python bb_sweep.py <iLQR_CAD dir> <out dir> <viz dir with the two npz files>
"""

from __future__ import annotations

import json
import sys

import numpy as np

from bb_common import setup

setup(sys.argv[1])
OUT = sys.argv[2]
VIZ = sys.argv[3]
HOLD = 5.0

import mujoco  # noqa: E402

from config.control_params import ARM_KD, ARM_KP, KD_YAW, KP_YAW  # noqa: E402
from config.payload import NOMINAL_PAYLOAD  # noqa: E402
from config.robot import ROBOT_PARAMS as ROBOT  # noqa: E402
from model.builder import build_xml  # noqa: E402
from config.sim_params import DT  # noqa: E402
from model.gain_schedule import nominal_balance_gains  # noqa: E402
from optimization.mujoco_state import step_control  # noqa: E402
from model.payload_dynamics import robot_with_payload  # noqa: E402
from optimization.trajectory_replay import load_saved_fixed_gain_trajectory, reset_to_start  # noqa: E402
from sim.interactive_payload import (FixedGainTrajectoryTracker, payload_body_id,  # noqa: E402
                                     pitch_from_qpos, set_payload_mass, yaw_from_qpos)

NOMINAL_ROBOT = robot_with_payload(ROBOT, NOMINAL_PAYLOAD)
CP = {"arm_kp": ARM_KP, "arm_kd": ARM_KD, "kp_yaw": KP_YAW, "kd_yaw": KD_YAW}


def run(npz: str, mass_lb: float, record=False):
    with np.load(npz, allow_pickle=False) as a:
        dt = float(np.asarray(a["timestep"]).reshape(()))  # control interval
        physics_dt = float(np.asarray(a["physics_timestep"]).reshape(())) if "physics_timestep" in a.files else DT
        u_eq = np.asarray(a["reference_ctrl"], dtype=float)[-1].copy()
    model = mujoco.MjModel.from_xml_string(build_xml(ROBOT, dt=physics_dt, payload=NOMINAL_PAYLOAD))
    K = nominal_balance_gains()  # only used if the archive has no gains
    from pathlib import Path
    saved = load_saved_fixed_gain_trajectory(Path(npz), model, fallback_K_lqi=K)
    data = mujoco.MjData(model)
    tracker = FixedGainTrajectoryTracker(model, saved, NOMINAL_ROBOT, CP)
    set_payload_mass(model, data, body_id=payload_body_id(model), mass_lb=mass_lb,
                     radius_m=NOMINAL_PAYLOAD.radius_m)
    reset_to_start(model, data, saved)
    tracker.reset()
    arm_q = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm")])
    N = saved.ctrl.shape[0]
    nH = int(round(HOLD / dt))
    log, fell, end = [], None, None
    max_err = {"x": 0.0, "pitch": 0.0, "yaw": 0.0, "arm": 0.0}
    des = tracker.desired
    for k in range(N + nH):
        idx = min(k, N - 1)
        if k >= N:
            # hold: track the final saved state, last feedforward value
            u = tracker.control_law.compute(u_eq, _errors_to_final(tracker, data, N),
                                            arm_angle=float(data.sensordata[tracker.arm_pos_adr]))
        else:
            u = tracker.compute(data, idx)
        data.ctrl[:] = u
        step_control(model, data)
        p = pitch_from_qpos(data.qpos)
        y = yaw_from_qpos(data.qpos)
        j = min(k + 1, N)
        if k < N:
            max_err["x"] = max(max_err["x"], abs(data.qpos[0] - saved.nominal_qpos[j, 0]))
            max_err["pitch"] = max(max_err["pitch"], abs(np.degrees(p - des.pitch[j])))
            dy = (y - des.yaw[j] + np.pi) % (2 * np.pi) - np.pi
            max_err["yaw"] = max(max_err["yaw"], abs(np.degrees(dy)))
            max_err["arm"] = max(max_err["arm"], abs(np.degrees(data.qpos[arm_q] - des.arm_angle[j])))
        if record:
            log.append([data.time, data.qpos[0], data.qpos[1], p, y, data.qpos[arm_q], *u])
        # Fallen: the planned motions never pitch past 25 deg; a robot past 60 deg
        # is on the floor or lying on its arm.
        if not np.all(np.isfinite(data.qpos)) or abs(p) > np.radians(60):
            fell = float(data.time)
            break
        if k == N - 1:
            end = dict(x=float(data.qpos[0]), pitch=float(np.degrees(p)), yaw=float(np.degrees(y)),
                       arm=float(np.degrees(data.qpos[arm_q])), qvel=float(np.linalg.norm(data.qvel)))
    final = dict(x=float(data.qpos[0]), pitch=float(np.degrees(pitch_from_qpos(data.qpos))),
                 yaw=float(np.degrees(yaw_from_qpos(data.qpos))), arm=float(np.degrees(data.qpos[arm_q])),
                 qvel=float(np.linalg.norm(data.qvel)))
    goal = dict(x=float(saved.nominal_qpos[-1, 0]), pitch=float(np.degrees(des.pitch[-1])),
                yaw=float(np.degrees(des.yaw[-1])), arm=float(np.degrees(des.arm_angle[-1])))
    out = {"mass_lb": mass_lb, "fell_at": fell, "max_err": max_err,
           "end": end, "after_hold": final if fell is None else None, "goal": goal}
    return out, np.array(log)


def _errors_to_final(tracker, data, N):
    """Tracking errors relative to the last saved state (same formulas as the tracker)."""
    from sim.interactive_payload import TrackingErrors, _wrap_angle
    t = tracker
    d = t.desired
    pitch = pitch_from_qpos(data.qpos)
    yaw = yaw_from_qpos(data.qpos)
    s = data.sensordata
    pr = float(s[t.gyro_adr + 1]); yr = float(s[t.gyro_adr + 2])
    arm = float(s[t.arm_pos_adr]); armr = float(s[t.arm_vel_adr])
    ma = 0.5 * (float(s[t.left_pos_adr]) + float(s[t.right_pos_adr]))
    mr = 0.5 * (float(s[t.left_vel_adr]) + float(s[t.right_vel_adr]))
    bp = t.wheel_radius * (ma + pitch)
    bv = t.wheel_radius * (mr + pr)
    return TrackingErrors(position=bp - d.balance_position[N], velocity=bv - 0.0,
                          pitch=pitch - d.pitch[N], pitch_rate=pr, yaw=_wrap_angle(yaw - d.yaw[N]),
                          yaw_rate=yr, arm=d.arm_angle[N] - arm, arm_rate=-armr)


if __name__ == "__main__":
    allres = {}
    for name in ["move_forward_nominal_2lb", "lift_with_turn_nominal_2lb"]:
        rows = []
        for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
            r, L = run(f"{VIZ}/{name}.npz", float(m), record=(m in (1, 2, 5, 10)))
            rows.append(r)
            if len(L):
                np.save(f"{OUT}/sweep_{name}_{m}lb.npy", L)
            e = r["end"] or {}
            h = r["after_hold"] or {}
            print(f"{name[:12]} {m:4.1f} lb fell={r['fell_at']} maxerr x={r['max_err']['x']:.3f} "
                  f"pitch={r['max_err']['pitch']:.2f} yaw={r['max_err']['yaw']:.2f} arm={r['max_err']['arm']:.2f} | "
                  f"end x={e.get('x', np.nan):.3f} pitch={e.get('pitch', np.nan):.2f} yaw={e.get('yaw', np.nan):.2f} "
                  f"arm={e.get('arm', np.nan):.2f} qv={e.get('qvel', np.nan):.3f} | hold x={h.get('x', np.nan):.3f} pitch={h.get('pitch', np.nan):.2f} "
                  f"arm={h.get('arm', np.nan):.2f} qvel={h.get('qvel', np.nan):.4f}")
        allres[name] = rows
    with open(f"{OUT}/sweep.json", "w") as f:
        json.dump(allres, f, indent=1)
