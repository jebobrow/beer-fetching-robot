"""Render still frames of the robot from the saved trajectories (offscreen).

python bb_render.py <iLQR_CAD dir> <out dir> <viz dir>
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from bb_common import setup

setup(sys.argv[1])
OUT = sys.argv[2]
VIZ = sys.argv[3]

import mujoco  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from config.payload import NOMINAL_PAYLOAD  # noqa: E402
from config.robot import ROBOT_PARAMS as ROBOT  # noqa: E402
from model.builder import build_xml  # noqa: E402

xml = build_xml(ROBOT, dt=0.005, payload=NOMINAL_PAYLOAD)
xml = xml.replace('<asset>', '<asset>\n    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.86 0.89 0.93" width="512" height="512"/>', 1)
xml = xml.replace('<quality shadowsize="4096"/>', '<quality shadowsize="4096" offsamples="8"/>\n    <global offwidth="1600" offheight="1200"/>')
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
W, H = 1200, 1000
renderer = mujoco.Renderer(model, height=H, width=W)


def frame(qpos, az, el, dist, look):
    data.qpos[:] = qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    cam.lookat[:] = look
    renderer.update_scene(data, camera=cam)
    return renderer.render()


lt = np.load(f"{VIZ}/lift_with_turn_nominal_2lb.npz")
q = lt["qpos"]
# Hero image: arm down and arm at 90 deg.
img0 = frame(q[0], 125, -8, 1.35, [0.0, 0.0, 0.36])
plt.imsave(f"{OUT}/robot_arm_down.png", img0)
img1 = frame(q[-1], 215, -8, 1.35, [q[-1, 0], q[-1, 1], 0.40])
plt.imsave(f"{OUT}/robot_arm_up.png", img1)
# Side view (looking along +y), arm down, for the coordinate figure.
img2 = frame(q[0], 90, 0, 1.25, [0.0, 0.0, 0.36])
plt.imsave(f"{OUT}/robot_side.png", img2)

# Filmstrip of lift-with-turn.
t = lt["time"]
idx = [int(np.argmin(np.abs(t - s))) for s in (0.5, 1.0, 1.5, 2.0, 2.5)]
strip = [frame(q[i], 125, -8, 1.5, [q[i, 0], q[i, 1], 0.40])[60:960, 250:950] for i in idx]
plt.imsave(f"{OUT}/lift_strip.png", np.concatenate(strip, axis=1))

mf = np.load(f"{VIZ}/move_forward_nominal_2lb.npz")
q = mf["qpos"]
t = mf["time"]
idx = [int(np.argmin(np.abs(t - s))) for s in (0.25, 0.9, 1.5, 2.1, 2.75)]
strip = [frame(q[i], 90, -3, 1.5, [q[i, 0], 0.0, 0.38])[60:960, 300:900] for i in idx]
plt.imsave(f"{OUT}/move_strip.png", np.concatenate(strip, axis=1))
print("ok")
