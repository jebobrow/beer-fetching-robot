"""How the finite-difference iLQR responds to contact and differencing settings.

Runs the 2 m move optimization (same reference, weights and seed as
scripts.move_forward) with one setting changed at a time, and records the
cost history and wall time.  Writes nothing into the simulator folder.

python bb_variants.py <iLQR_CAD dir> <out dir>
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from bb_common import setup

setup(sys.argv[1])
OUT = sys.argv[2]
MOTION = sys.argv[3] if len(sys.argv) > 3 else "move_forward"

import importlib  # noqa: E402
mf = importlib.import_module(f"scripts.{MOTION}")
from model import builder  # noqa: E402

BASE_XML = builder.build_xml

VARIANTS = [
    ("Baseline (as published)", {}, {}),
    ("Forward differences", {}, {"centered_differences": False}),
    ("Solver run to tolerance during differencing", {"free_solver": True}, {}),
    ("NoSlip post-processor on (3 iterations)", {"noslip": 3}, {}),
    ("Hard contact onset (solimp d0 = 0.9)", {"d0": 0.9}, {}),
    ("Differencing step 1e-4", {}, {"derivative_epsilon": 1e-4}),
]


def make_builder(opts):
    def build_xml(*args, **kwargs):
        xml = BASE_XML(*args, **kwargs)
        if "noslip" in opts:
            xml = xml.replace('noslip_iterations="0"', f'noslip_iterations="{opts["noslip"]}"')
        if "d0" in opts:
            xml = re.sub(r'solimp="0 0\.99 ', f'solimp="{opts["d0"]} 0.99 ', xml)
        return xml
    return build_xml


rows = []
for label, model_opts, cfg_opts in VARIANTS:
    tmp = Path(tempfile.mkdtemp())
    cfg = mf.load_config(mf.DEFAULT_CONFIG)
    cfg.update(cfg_opts)
    if model_opts.get("free_solver"):
        cfg["fixed_solver_iterations"] = -1
    cfgfile = tmp / "cfg.json"
    cfgfile.write_text(json.dumps(cfg))
    mf.build_xml = make_builder(model_opts)
    mf.OUTPUT_NPZ = tmp / "out.npz"
    mf.OUTPUT_PNG = tmp / "out.png"
    if model_opts.get("free_solver"):
        # Leave MuJoCo's own iteration count and tolerance in place while differencing.
        import optimization.ilqr as il
        orig = il.linearize_trajectory

        def lin(model, trajectory, *, epsilon, centered, fixed_solver_iterations):
            import numpy as np, mujoco
            from optimization.mujoco_state import control_transition_fd, set_data_state, tangent_size
            nx = tangent_size(model)
            A = np.zeros((trajectory.intervals, nx, nx)); B = np.zeros((trajectory.intervals, nx, model.nu))
            data = mujoco.MjData(model)
            for i in range(trajectory.intervals):
                set_data_state(model, data, trajectory.qpos[i], trajectory.qvel[i], trajectory.act[i],
                               time=trajectory.time[i], ctrl=trajectory.ctrl[i],
                               qacc_warmstart=None if trajectory.qacc_warmstart is None else trajectory.qacc_warmstart[i],
                               forward=True)
                control_transition_fd(model, data, float(epsilon), bool(centered), A[i], B[i])
            return A, B
        il.linearize_trajectory = lin
    buf = io.StringIO()
    t0 = time.perf_counter()
    err = None
    try:
        with contextlib.redirect_stdout(buf):
            getattr(mf, MOTION)(["--config", str(cfgfile), "--no-view"])
    except Exception as exc:  # report, keep going
        err = repr(exc)
    wall = time.perf_counter() - t0
    if model_opts.get("free_solver"):
        il.linearize_trajectory = orig
    text = buf.getvalue()
    m = re.search(r"accepted cost history:\s*\[([^\]]*)\]", text)
    hist = [float(v) for v in m.group(1).split(",")] if m else []
    xerr = re.search(r"(?:Three-second result|CAD hybrid result):.*?final (?:x|arm) error:\s*([-+0-9.e]+)", text, re.S)
    perr = re.search(r"(?:Three-second result|CAD hybrid result):.*?final pitch error:\s*([-+0-9.e]+)", text, re.S)
    fails = text.count("rollout failed or fell")
    rejected = text.count("backward pass rejected")
    nalpha = len(re.findall(r"alpha=", text))
    row = {"label": label, "wall_s": wall, "cost_history": hist, "error": err,
           "final_x_error": float(xerr.group(1)) if xerr else None,
           "final_pitch_error_deg": float(perr.group(1)) if perr else None,
           "failed_rollouts": fails, "rejected_backward": rejected, "rollouts": nalpha}
    rows.append(row)
    print(f"{label:45s} steps={max(len(hist)-1,0):2d} cost {hist[0] if hist else float('nan'):.1f} -> "
          f"{hist[-1] if hist else float('nan'):.4f}  x_err={row['final_x_error']} pitch_err={row['final_pitch_error_deg']} "
          f"rollouts={nalpha} fails={fails} wall={wall:.1f}s err={err}")
    (Path(OUT) / f"{MOTION}_variant_{len(rows)}.log").write_text(text)

with open(f"{OUT}/variants_{MOTION}.json", "w") as f:
    json.dump(rows, f, indent=1)
