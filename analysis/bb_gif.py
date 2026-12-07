"""Animated GIF for the README: the 2 m move, then the arm lift while turning.

python bb_gif.py <sim dir> <out gif> <viz dir with the two npz files>
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from PIL import Image

from bb_common import setup

OUT = os.path.abspath(sys.argv[2])
VIZ = os.path.abspath(sys.argv[3])
setup(sys.argv[1])

import mujoco  # noqa: E402

from config.payload import NOMINAL_PAYLOAD  # noqa: E402
from config.robot import ROBOT_PARAMS as ROBOT  # noqa: E402
from model.builder import build_xml  # noqa: E402

FPS = 10
W, H = 840, 560  # rendered size; the GIF is half this

xml = build_xml(ROBOT, dt=0.005, payload=NOMINAL_PAYLOAD)
xml = xml.replace('<asset>', '<asset>\n    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.86 0.89 0.93" width="512" height="512"/>', 1)
xml = xml.replace('<quality shadowsize="4096"/>', '<quality shadowsize="4096" offsamples="8"/>\n    <global offwidth="1600" offheight="1200"/>')
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=H, width=W)


def frame(qpos, az, el, dist, look):
    data.qpos[:] = qpos
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = az, el, dist
    cam.lookat[:] = look
    renderer.update_scene(data, camera=cam)
    img = Image.fromarray(renderer.render())
    return img.resize((W // 2, H // 2), Image.LANCZOS)


def times(t):
    return np.arange(0.0, t[-1] + 1e-9, 1.0 / FPS)


frames = []
mf = np.load(f"{VIZ}/move_forward_nominal_2lb.npz")
q, t = mf["qpos"], mf["time"]
for s in times(t):
    i = int(np.argmin(np.abs(t - s)))
    frames.append(frame(q[i], 90, -6, 1.55, [q[i, 0], 0.0, 0.36]))
frames += [frames[-1]] * 5

lt = np.load(f"{VIZ}/lift_with_turn_nominal_2lb.npz")
q, t = lt["qpos"], lt["time"]
for s in times(t):
    i = int(np.argmin(np.abs(t - s)))
    frames.append(frame(q[i], 125, -8, 1.55, [q[i, 0], q[i, 1], 0.40]))
frames += [frames[-1]] * 8

pal = [f.convert("P", palette=Image.ADAPTIVE, colors=256) for f in frames]
pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=int(1000 / FPS), loop=0, optimize=True)
print(f"{len(frames)} frames -> {OUT}")
