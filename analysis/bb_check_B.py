"""Check the planar model's input matrix against MuJoCo (equal torque on both motors)."""
import sys
import numpy as np
from bb_common import setup
setup(sys.argv[1])
import mujoco
from config.payload import NOMINAL_PAYLOAD
from config.robot import ROBOT_PARAMS
from config.sim_params import DT
from model.builder import build_xml
from model.dynamics import build_state_space
from model.payload_dynamics import robot_with_payload
from optimization.equilibrium import solve_static_equilibrium, get_model_addresses
from optimization.mujoco_state import set_data_state
nom = robot_with_payload(ROBOT_PARAMS, NOMINAL_PAYLOAD)
A, B, info = build_state_space(nom)
model = mujoco.MjModel.from_xml_string(build_xml(ROBOT_PARAMS, dt=DT, payload=NOMINAL_PAYLOAD))
ad = get_model_addresses(model)
eq = solve_static_equilibrium(model, 0.0, wheel_radius=ROBOT_PARAMS["wheel_radius"])
d = mujoco.MjData(model)
r = ROBOT_PARAMS["wheel_radius"]
def acc(du, dth=0.0):
    q = eq.qpos.copy()
    th = eq.pitch + dth
    q[3:7] = [np.cos(th/2), 0, np.sin(th/2), 0]
    u = eq.control.copy(); u[ad.left_motor] += du; u[ad.right_motor] += du
    set_data_state(model, d, q, eq.qvel, eq.act, time=0.0, ctrl=u, qacc_warmstart=eq.qacc_warmstart, forward=True)
    # pitch acc = qacc[4] (body y angular acc, local frame approx), wheel acc rel body
    thdd = d.qacc[4]
    phidd = 0.5*(d.qacc[ad.left_wheel_dof] + d.qacc[ad.right_wheel_dof])
    xdd = r*(phidd + thdd)
    return np.array([xdd, thdd])
a0 = acc(0.0)
h = 0.05
print("per-motor torque step 0.05 N m on both motors:")
print("  MuJoCo  d(xdd)/du, d(thdd)/du =", (acc(h)-acc(-h))/(2*h))
print("  model B[1], B[3]               =", B[1,0], B[3,0])
hh = 1e-3
print("pitch stiffness: MuJoCo d(thdd)/dth =", (acc(0, hh)[1]-acc(0, -hh)[1])/(2*hh), " model A[3,2] =", A[3,2])
print("  MuJoCo d(xdd)/dth =", (acc(0, hh)[0]-acc(0, -hh)[0])/(2*hh), " model A[1,2] =", A[1,2])

# Short-horizon comparison: constant extra torque du on each motor for T seconds.
from scipy.linalg import expm
def mj_traj(du, T=0.06):
    q = eq.qpos.copy()
    u = eq.control.copy(); u[ad.left_motor] += du; u[ad.right_motor] += du
    set_data_state(model, d, q, eq.qvel, eq.act, time=0.0, ctrl=u, qacc_warmstart=eq.qacc_warmstart, forward=True)
    out = []
    for k in range(int(round(T/DT))):
        d.ctrl[:] = u
        mujoco.mj_step(model, d)
        w, x, y, z = d.qpos[3:7]
        th = np.arcsin(2*(w*y - z*x)) - eq.pitch
        phi = 0.5*(d.qpos[7] + d.qpos[8])
        out.append([d.time, r*(phi + th + eq.pitch) - r*eq.pitch, th])
    return np.array(out)
du = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
base = mj_traj(0.0); pert = mj_traj(du)
dlt = pert - base
for T in (0.02, 0.04, 0.06):
    k = int(round(T/DT)) - 1
    Ad = expm(np.block([[A, B], [np.zeros((1, 5))]]) * T)
    for scale, name in ((1, "u = per-motor torque"), (2, "u = total torque")):
        xT = Ad[:4, 4] * du * scale
        print(f"T={T:.2f}  MuJoCo dx={dlt[k,1]:+.5f} dth={dlt[k,2]:+.5f} | model ({name}) dx={xT[0]:+.5f} dth={xT[2]:+.5f}")
