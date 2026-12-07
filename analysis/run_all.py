"""Re-create every number, table and figure in the paper.

python analysis/run_all.py            (from the repository root)

Steps (a few minutes in all):
  1. copy sim/ to runs/work/ and re-run both iLQR optimizations there
     (the saved trajectories in sim/viz/ are left alone);
  2. model numbers, balance tests, payload sweep, B-matrix check,
     finite-difference / contact variants;
  3. renders, figures (paper/fig/) and the README GIF (media/).

On a machine without a display, MuJoCo's offscreen renderer needs EGL or
OSMesa; this script sets MUJOCO_GL=egl unless you set it yourself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "sim"
AN = ROOT / "analysis"
RUNS = ROOT / "runs"
WORK = RUNS / "work"
RES = RUNS / "results"
IMG = RUNS / "img"
FIG = ROOT / "paper" / "fig"
PY = sys.executable
ENV = dict(os.environ)
ENV.setdefault("MUJOCO_GL", "egl")


def run(args, cwd, log):
    t0 = time.time()
    print(f"-> {' '.join(str(a) for a in args)}", flush=True)
    with open(log, "w") as f:
        r = subprocess.run([str(a) for a in args], cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    print(f"   {time.time() - t0:.0f} s, log {log.relative_to(ROOT)}", flush=True)
    if r.returncode:
        sys.exit(f"failed: see {log}")


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    for d in (RES, RES / "variants", IMG, FIG):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SIM, WORK, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    for p in WORK.rglob("*"):
        p.chmod(p.stat().st_mode | 0o200)

    # 1. the two planned motions
    run([PY, "-m", "scripts.move_forward", "--no-view"], WORK, RUNS / "move_forward.log")
    run([PY, "-m", "scripts.lift_with_turn", "--no-view"], WORK, RUNS / "lift_with_turn.log")
    viz = WORK / "viz"

    # 2. numbers
    a = AN
    run([PY, a / "bb_model.py", WORK, RES], a, RUNS / "model.log")
    run([PY, a / "bb_balance.py", WORK, RES, "perfect"], a, RUNS / "balance_perfect.log")
    run([PY, a / "bb_balance.py", WORK, RES, "kalman"], a, RUNS / "balance_kalman.log")
    run([PY, a / "bb_balance.py", WORK, RES, "kalman", "noise"], a, RUNS / "balance_kalman_noise.log")
    run([PY, a / "bb_balance.py", WORK, RES, "perfect", "scheduled"], a, RUNS / "balance_perfect_scheduled.log")
    run([PY, a / "bb_balance.py", WORK, RES, "perfect", "step"], a, RUNS / "balance_perfect_step.log")
    run([PY, a / "bb_balance.py", WORK, RES, "kalman", "noise", "step"], a, RUNS / "balance_kalman_noise_step.log")
    run([PY, a / "bb_check_B.py", WORK, "1"], a, RUNS / "check_B_1Nm.log")
    run([PY, a / "bb_check_B.py", WORK, "3"], a, RUNS / "check_B_3Nm.log")
    run([PY, a / "bb_sweep.py", WORK, RES, viz], a, RUNS / "sweep.log")
    run([PY, a / "bb_variants.py", WORK, RES / "variants", "move_forward"], a, RUNS / "variants_move.log")
    run([PY, a / "bb_variants.py", WORK, RES / "variants", "lift_with_turn"], a, RUNS / "variants_lift.log")

    # 3. pictures
    run([PY, a / "bb_render.py", WORK, IMG, viz], a, RUNS / "render.log")
    run([PY, a / "bb_figs.py", RES, viz, FIG], a, RUNS / "figs.log")
    run([PY, a / "bb_gif.py", WORK, ROOT / "media" / "beer_robot.gif", viz], a, RUNS / "gif.log")

    from PIL import Image
    for name in ("robot_arm_down", "robot_arm_up", "robot_side"):
        Image.open(IMG / f"{name}.png").convert("RGB").crop((240, 80, 960, 920)).save(FIG / f"{name}.jpg", quality=90)
    for name in ("lift_strip", "move_strip"):
        im = Image.open(IMG / f"{name}.png").convert("RGB")
        im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(FIG / f"{name}.jpg", quality=90)
    print("done: numbers in runs/, figures in paper/fig/, GIF in media/")


if __name__ == "__main__":
    main()
