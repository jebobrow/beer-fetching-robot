"""Draw the paper's figures and print the numbers quoted in the text.

python bb_figs.py <results dir> <viz dir with the two npz files> <figure dir>
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

B, O, A, Y, G, INK, MUT = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.5, "font.family": "DejaVu Sans", "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.03})

R, VIZ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)


def lab(ax, x, y, s, c, **kw):
    ax.text(x, y, s, color=c, fontsize=8, va="center", **kw)


def pitch(q):
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    return np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))


def yaw(q):
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    return np.degrees(np.unwrap(np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))))


M = json.load(open(f"{R}/model.json"))

# ---- 1. static equilibrium vs arm angle ----
eq = M["equilibrium"]
a = np.array([e["arm_deg"] for e in eq]); p = np.array([e["pitch_deg"] for e in eq])
tq = np.array([e["arm_torque"] for e in eq])
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
ax[0].plot(a, p, color=B); ax[0].set_xlabel("arm angle (deg)"); ax[0].set_ylabel("balanced chassis pitch (deg)")
ax[0].axhline(0, color="#999999", lw=0.6); ax[0].set_xticks(range(0, 121, 30)); ax[0].set_xlim(0, 120)
ax[1].plot(a, tq, color=O); ax[1].set_xlabel("arm angle (deg)"); ax[1].set_ylabel("arm holding torque (N m)")
ax[1].set_xticks(range(0, 121, 30)); ax[1].set_xlim(0, 120); ax[1].set_ylim(0, 5.5)
fig.tight_layout(); fig.savefig(OUT + "/equilibrium.pdf"); plt.close(fig)
i = int(np.argmin(p))
print(f"[eq] pitch {p[0]:+.2f} deg at arm 0, {p[a == 90][0]:+.2f} at 90, min {p[i]:+.2f} at {a[i]:.0f}; "
      f"torque max {tq.max():.2f} at {a[np.argmax(tq)]:.0f} deg, {tq[a == 90][0]:.2f} at 90")

# ---- 2. balance run (2 lb) ----
L = np.load(f"{R}/balance_perfect_2lb.npy")
t = L[:, 0]
fig, ax = plt.subplots(3, 1, figsize=(6.2, 4.8), sharex=True)
ax[0].plot(t, np.degrees(L[:, 2]), color=B); ax[0].set_ylabel("pitch (deg)")
ax[1].plot(t, L[:, 1], color=B); ax[1].set_ylabel("x (m)")
ax2 = ax[1].twinx(); ax2.plot(t, np.degrees(L[:, 3]), color=O, lw=1.2); ax2.set_ylabel("arm (deg)", color=O)
ax2.spines["right"].set_visible(True); ax2.tick_params(axis="y", colors=O); ax2.grid(False); ax2.set_ylim(-10, 110)
ax[2].plot(t, 0.5 * (L[:, 4] + L[:, 5]), color=B, lw=1.0); ax[2].set_ylabel("motor torque, each (N m)")
ax[2].set_ylim(-15, 15)
ax3 = ax[2].twinx(); ax3.plot(t, L[:, 6], color=O, lw=1.0); ax3.set_ylabel("arm torque (N m)", color=O)
ax3.spines["right"].set_visible(True); ax3.tick_params(axis="y", colors=O); ax3.grid(False)
for axx in ax:
    for te in (3.0, 6.0):
        axx.axvline(te, color=G, lw=0.7, ls=":")
ax[0].text(3.05, 12, "40 N push", fontsize=7.5, color=MUT); ax[0].text(6.05, 12, "arm to 90° over 2 s", fontsize=7.5, color=MUT)
ax[2].set_xlabel("time (s)"); ax[2].set_xlim(0, 16)
fig.tight_layout(); fig.savefig(OUT + "/balance.pdf"); plt.close(fig)

# ---- 3. 2 m move: feedback seed vs iLQR ----
mf = np.load(f"{VIZ}/move_forward_nominal_2lb.npz")
t = mf["time"]; tc = t[:-1]
fig, ax = plt.subplots(3, 1, figsize=(6.2, 4.8), sharex=True)
ax[0].plot(t, mf["reference_x"], color=G, ls=":", lw=1.2)
ax[0].plot(t, mf["nominal_qpos"][:, 0], color=O); ax[0].plot(t, mf["qpos"][:, 0], color=B)
ax[0].set_ylabel("x (m)")
ax[0].text(0.02, 0.88, "reference", color=G, transform=ax[0].transAxes, fontsize=8)
ax[0].text(0.02, 0.72, "LQI tracking (seed)", color=O, transform=ax[0].transAxes, fontsize=8)
ax[0].text(0.02, 0.56, "iLQR", color=B, transform=ax[0].transAxes, fontsize=8)
ax[1].plot(t, mf["reference_pitch"] * 180 / np.pi, color=G, ls=":", lw=1.2)
ax[1].plot(t, pitch(mf["nominal_qpos"]), color=O); ax[1].plot(t, pitch(mf["qpos"]), color=B)
ax[1].set_ylabel("pitch (deg)")
ax[2].plot(tc, 0.5 * (mf["nominal_ctrl"][:, 0] + mf["nominal_ctrl"][:, 1]), color=O, lw=1.0)
ax[2].plot(tc, 0.5 * (mf["ctrl"][:, 0] + mf["ctrl"][:, 1]), color=B, lw=1.2)
ax[2].set_ylabel("mean wheel torque (N m)"); ax[2].set_xlabel("time (s)"); ax[2].set_xlim(0, 3.0)
for axx in ax:
    for te in (0.25, 2.75):
        axx.axvline(te, color=G, lw=0.7, ls=":")
fig.tight_layout(); fig.savefig(OUT + "/move_forward.pdf"); plt.close(fig)
u = mf["ctrl"]; un = mf["nominal_ctrl"]
pm = pitch(mf["qpos"]); pn = pitch(mf["nominal_qpos"])
print(f"[move] iLQR: max |wheel torque| {np.abs(u[:, :2]).max():.2f} N m, pitch range {pm.min():+.2f}..{pm.max():+.2f} deg; "
      f"seed: max |wheel| {np.abs(un[:, :2]).max():.2f}, pitch range {pn.min():+.2f}..{pn.max():+.2f}")
v = np.gradient(mf["qpos"][:, 0], t)
print(f"[move] peak speed iLQR {v.max():.2f} m/s; reference peak {np.gradient(mf['reference_x'], t).max():.2f}")
print(f"[move] cost history {np.round(mf['optimizer_cost_history'], 4).tolist()}")

# ---- 4. lift with turn ----
lt = np.load(f"{VIZ}/lift_with_turn_nominal_2lb.npz")
t = lt["time"]; tc = t[:-1]
arm_ref = np.degrees(lt["reference_qpos"][:, 9]); arm_n = np.degrees(lt["nominal_qpos"][:, 9]); arm_o = np.degrees(lt["qpos"][:, 9])
fig, ax = plt.subplots(2, 2, figsize=(6.8, 4.2), sharex=True)
ax[0, 0].plot(t, arm_ref, color=G, ls=":", lw=1.2); ax[0, 0].plot(t, arm_n, color=O); ax[0, 0].plot(t, arm_o, color=B)
ax[0, 0].set_ylabel("arm (deg)")
ax[0, 1].plot(t, np.degrees(np.unwrap(lt["reference_yaw"])), color=G, ls=":", lw=1.2)
ax[0, 1].plot(t, yaw(lt["nominal_qpos"]), color=O); ax[0, 1].plot(t, yaw(lt["qpos"]), color=B)
ax[0, 1].set_ylabel("yaw (deg)")
ax[1, 0].plot(t, pitch(lt["reference_qpos"]), color=G, ls=":", lw=1.2)
ax[1, 0].plot(t, pitch(lt["nominal_qpos"]), color=O); ax[1, 0].plot(t, pitch(lt["qpos"]), color=B)
ax[1, 0].set_ylabel("pitch (deg)"); ax[1, 0].set_xlabel("time (s)")
ax[1, 1].plot(tc, lt["nominal_ctrl"][:, 2], color=O, lw=1.0); ax[1, 1].plot(tc, lt["ctrl"][:, 2], color=B, lw=1.2)
ax[1, 1].plot(tc, lt["ctrl"][:, 0] - lt["ctrl"][:, 1], color=B, lw=0.9, ls="--")
ax[1, 1].set_ylabel("torque (N m)"); ax[1, 1].set_xlabel("time (s)")
lab(ax[1, 1], 2.7, 3.2, "arm", INK); lab(ax[1, 1], 2.7, -2.0, r"$\tau_L-\tau_R$ (iLQR)", INK)
for axx in ax.ravel():
    for te in (0.5, 2.5):
        axx.axvline(te, color=G, lw=0.7, ls=":")
    axx.set_xlim(0, 3.5)
ax[0, 0].text(0.05, 0.85, "reference", color=G, transform=ax[0, 0].transAxes, fontsize=8)
ax[0, 0].text(0.05, 0.72, "LQI/PD tracking (seed)", color=O, transform=ax[0, 0].transAxes, fontsize=8)
ax[0, 0].text(0.05, 0.59, "iLQR", color=B, transform=ax[0, 0].transAxes, fontsize=8)
fig.tight_layout(); fig.savefig(OUT + "/lift_turn.pdf"); plt.close(fig)
mv = slice(250, 1251)
yerr_n = np.abs(yaw(lt["nominal_qpos"]) - np.degrees(np.unwrap(lt["reference_yaw"])))
yerr_o = np.abs(yaw(lt["qpos"]) - np.degrees(np.unwrap(lt["reference_yaw"])))
aerr_n = np.abs(arm_n - arm_ref); aerr_o = np.abs(arm_o - arm_ref)
perr_n = np.abs(pitch(lt["nominal_qpos"]) - pitch(lt["reference_qpos"]))
perr_o = np.abs(pitch(lt["qpos"]) - pitch(lt["reference_qpos"]))
print(f"[lift] max yaw err seed {yerr_n.max():.2f} iLQR {yerr_o.max():.3f}; arm err seed {aerr_n.max():.2f} iLQR {aerr_o.max():.3f}; "
      f"pitch err seed {perr_n.max():.2f} iLQR {perr_o.max():.3f} deg")
print(f"[lift] max |arm torque| iLQR {np.abs(lt['ctrl'][:, 2]).max():.2f} seed {np.abs(lt['nominal_ctrl'][:, 2]).max():.2f}; "
      f"max |wheel| iLQR {np.abs(lt['ctrl'][:, :2]).max():.2f}")
print(f"[lift] cost history {np.round(lt['optimizer_cost_history'], 4).tolist()}")

# ---- 5. iLQR cost history ----
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for arr, c, s in ((mf["optimizer_cost_history"], B, "2 m move"), (lt["optimizer_cost_history"], O, "lift + turn")):
    ax.semilogy(range(len(arr)), arr / arr[0], color=c, marker="o", ms=3)
    lab(ax, len(arr) - 0.6, arr[-1] / arr[0] * 1.6, s, c)
ax.set_xlabel("accepted iteration"); ax.set_ylabel("cost / seed cost")
fig.tight_layout(); fig.savefig(OUT + "/cost_history.pdf"); plt.close(fig)

# ---- 6. payload sweep ----
S = json.load(open(f"{R}/sweep.json"))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
for name, c, s in (("move_forward_nominal_2lb", B, "2 m move"), ("lift_with_turn_nominal_2lb", O, "lift + turn")):
    rows = S[name]
    m = [r["mass_lb"] for r in rows]
    ax[0].plot(m, [r["max_err"]["pitch"] for r in rows], color=c, marker="o", ms=3)
    ax[1].plot(m, [100 * r["max_err"]["x"] for r in rows], color=c, marker="o", ms=3)
    lab(ax[0], 10.2, rows[-1]["max_err"]["pitch"], s, c)
ax[0].set_xlabel("payload (lb)"); ax[0].set_ylabel("max pitch tracking error (deg)")
ax[1].set_xlabel("payload (lb)"); ax[1].set_ylabel("max position error (cm)")
for axx in ax:
    axx.axvline(2, color=G, lw=0.7, ls=":"); axx.set_xticks(range(1, 11))
fig.tight_layout(); fig.savefig(OUT + "/payload_sweep.pdf"); plt.close(fig)
print("ok")
