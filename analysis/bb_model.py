"""Model numbers for the paper: mass properties, WIP linearization, LQI design,
static equilibrium versus arm angle.

python bb_model.py <iLQR_CAD dir> <out dir>
"""

from __future__ import annotations

import json
import sys

import numpy as np

from bb_common import setup

setup(sys.argv[1])
OUT = sys.argv[2]

import mujoco  # noqa: E402

from config.control_params import Q_DIAG, R_COST, ARM_KP, ARM_KD, KP_YAW, KD_YAW  # noqa: E402
from config.payload import NOMINAL_PAYLOAD  # noqa: E402
from config.robot import ROBOT, ROBOT_PARAMS  # noqa: E402
from model.arm_kinematics import arm_gravity_hold_torque  # noqa: E402
from model.builder import build_xml  # noqa: E402
from config.sim_params import CONTROL_DT, DT  # noqa: E402
from model.dynamics import build_state_space, solve_lqi, solve_lqi_discrete  # noqa: E402
from model.gain_schedule import design_gain_schedule, lumped_body_at_arm_angle  # noqa: E402
from model.payload_dynamics import robot_with_payload  # noqa: E402
from optimization.equilibrium import solve_static_equilibrium, get_model_addresses  # noqa: E402

nominal = robot_with_payload(ROBOT_PARAMS, NOMINAL_PAYLOAD)
A, B, info = build_state_space(nominal)
Kc, clc, ol = solve_lqi(A, B, Q_DIAG, R_COST)  # continuous-time design, for comparison
K, z, cl = solve_lqi_discrete(A, B, Q_DIAG, R_COST, CONTROL_DT)  # what runs

res = {
    "bodies": {
        name: {
            "mass": ROBOT.body(name).mass,
            "com_base": list(map(float, ROBOT.body_com_position(name))),
        }
        for name in ("frame", "left_wheel", "right_wheel", "arm")
    },
    "total_mass_no_payload": ROBOT.total_mass(),
    "payload_mass": NOMINAL_PAYLOAD.mass_kg,
    "payload_radius": NOMINAL_PAYLOAD.radius_m,
    "payload_center_arm": list(NOMINAL_PAYLOAD.center_arm_frame_m),
    "wheel_radius": ROBOT_PARAMS["wheel_radius"],
    "track": float(ROBOT_PARAMS.get("track_width", 0.2794)),
    "arm_pivot": ROBOT_PARAMS["arm_pivot"],
    "wip": {k: (float(v) if np.isscalar(v) else [complex(x).real for x in v])
            for k, v in info.items() if k != "open_loop_poles"},
    "A": A.tolist(),
    "B": B.ravel().tolist(),
    "open_loop_poles": [[complex(p).real, complex(p).imag] for p in ol],
    "control_dt": CONTROL_DT,
    "K_lqi": K.tolist(),
    "closed_loop_z": [[complex(p).real, complex(p).imag] for p in z],
    "closed_loop_poles": [[complex(p).real, complex(p).imag] for p in cl],
    "K_lqi_continuous": Kc.tolist(),
    "gain_schedule": None,  # filled below
    "closed_loop_poles_continuous": [[complex(p).real, complex(p).imag] for p in clc],
    "Q_diag": Q_DIAG,
    "R": R_COST,
    "arm_kp": ARM_KP, "arm_kd": ARM_KD, "kp_yaw": KP_YAW, "kd_yaw": KD_YAW,
}

# Gains scheduled on arm angle (2 lb), and why: the lumped body at each angle,
# and the closed loop of the arm-down gains on the planar model at that angle
# with heavier payloads.
from scipy.linalg import expm  # noqa: E402
from model.dynamics import augment_with_integrator  # noqa: E402

def planar_at(payload, arm_deg):
    b = lumped_body_at_arm_angle(ROBOT_PARAMS, payload, np.radians(arm_deg))
    rob = dict(nominal)
    rob.update(body_mass=b["mass"], body_com_x=0.0, body_com_z=float(np.hypot(b["com_x"], b["com_z"])),
               body_pitch_inertia_axle=b["pitch_inertia_axle"])
    A_, B_, _ = build_state_space(rob)
    return b, A_, B_

def closed_loop_max_re(A_, B_, gains):
    Aa, Ba = augment_with_integrator(A_, B_)
    blk = np.zeros((6, 6)); blk[:5, :5] = Aa; blk[:5, 5:] = Ba
    E = expm(blk * CONTROL_DT)
    Ae = np.zeros((6, 6)); Ae[:5, :5] = E[:5, :5]; Ae[:5, 5:] = E[:5, 5:]
    Be = np.zeros((6, 1)); Be[5, 0] = 1.0
    zz = np.linalg.eigvals(Ae - Be @ np.asarray(gains).reshape(1, -1))
    zz = zz[np.abs(zz) > 1e-9]
    return float(np.max(np.log(zz.astype(complex)).real) / CONTROL_DT)

sched = design_gain_schedule(ROBOT_PARAMS, NOMINAL_PAYLOAD, Q_DIAG, R_COST, CONTROL_DT)
res["gain_schedule"] = {"arm_deg": np.degrees(sched.arm_angles).tolist(), "K": sched.gains.tolist()}
rows = []
for lb in (2, 5, 8, 10, 15, 20):
    for arm_deg in (0, 45, 90):
        pl = NOMINAL_PAYLOAD.with_mass_lb(lb)
        b, A_, B_ = planar_at(pl, arm_deg)
        rows.append({"payload_lb": lb, "arm_deg": arm_deg, "mass": b["mass"],
                     "l": float(np.hypot(b["com_x"], b["com_z"])), "I_axle": b["pitch_inertia_axle"],
                     "lean_deg": float(-np.degrees(np.arctan2(b["com_x"], b["com_z"]))),
                     "max_re_fixed": closed_loop_max_re(A_, B_, K),
                     "max_re_scheduled": closed_loop_max_re(A_, B_, sched.at(np.radians(arm_deg)))})
res["arm_angle_check"] = rows

# Static equilibrium (MuJoCo, full model with nominal payload) vs arm angle.
model = mujoco.MjModel.from_xml_string(build_xml(ROBOT_PARAMS, dt=DT, payload=NOMINAL_PAYLOAD))
addr = get_model_addresses(model)
angles = np.radians(np.arange(0, 121, 5))
eq = []
guess = None
for a in angles:
    e = solve_static_equilibrium(model, float(a), wheel_radius=ROBOT_PARAMS["wheel_radius"],
                                 initial_guess=guess)
    guess = [e.chassis_z, e.pitch, e.control[addr.arm_motor]]
    eq.append({
        "arm_deg": float(np.degrees(a)),
        "pitch_deg": float(np.degrees(e.pitch)),
        "arm_torque": float(e.control[addr.arm_motor]),
        "chassis_z": float(e.chassis_z),
        "gravity_model_torque": float(arm_gravity_hold_torque(nominal, float(a))),
    })
res["equilibrium"] = eq

# Tire sinkage at rest and contact stiffness check.
res["model_sizes"] = {"nq": model.nq, "nv": model.nv, "nu": model.nu, "na": model.na,
                      "timestep": float(model.opt.timestep)}
with open(f"{OUT}/model.json", "w") as f:
    json.dump(res, f, indent=1)

print("mass (no payload) %.3f kg, payload %.3f kg" % (res["total_mass_no_payload"], res["payload_mass"]))
for k, v in res["wip"].items():
    print(f"  {k}: {v}")
print("A=", np.array2string(A, precision=4))
print("B=", B.ravel())
print("open-loop poles", np.round(ol, 4))
print("continuous K", np.round(Kc, 3), "poles", np.round(clc, 3))
print(f"K_lqi at {1/CONTROL_DT:.0f} Hz with one-sample delay", np.round(K, 3))
print("closed-loop z", np.round(z, 4))
print("closed-loop s = ln(z)/dt", np.round(cl, 3))
print("gain schedule (2 lb):")
for a_, k_ in zip(np.degrees(sched.arm_angles)[::3], sched.gains[::3]):
    print(f"  arm {a_:5.1f}  K = {np.round(k_, 3)}")
print("planar closed loop at arm angle, largest real part (1/s): fixed arm-down gains | scheduled")
for r_ in rows:
    print(f"  {r_['payload_lb']:4.0f} lb arm {r_['arm_deg']:3.0f}: M={r_['mass']:.2f} l={r_['l']:.3f} I={r_['I_axle']:.3f} "
          f"lean={r_['lean_deg']:+.1f}  {r_['max_re_fixed']:+.3f} | {r_['max_re_scheduled']:+.3f}")
for e in eq[::3]:
    print("arm %5.1f  pitch %+6.2f  torque %+6.3f  (gravity model %+6.3f)  z %.5f" % (
        e["arm_deg"], e["pitch_deg"], e["arm_torque"], e["gravity_model_torque"], e["chassis_z"]))
