"""Pure numerical checks for the stopped-to-stopped reposition."""

import json
from pathlib import Path

import numpy as np

from config.sim_params import CONTROL_DT
from optimization.equilibrium import _pitch_quaternion
from optimization.reposition_cost import reposition_weights


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Opt:
    timestep = 0.005


class DummyModel:
    nv = 9
    nu = 3
    na = 0
    opt = Opt()


def load_config():
    return json.loads(
        (PROJECT_ROOT / "config" / "move_forward.json").read_text()
    )


def test_required_motion_is_exactly_three_seconds():
    config = load_config()
    total = (
        config["pre_hold_time"]
        + config["move_time"]
        + config["terminal_hold_time"]
    )
    assert np.isclose(total, 3.0)
    assert np.isclose(config["x_final_m"] - config["x_initial_m"], 2.0)
    assert np.isclose(config["arm_angle_deg"], 0.0)
    assert "validation_hold_time" not in config


def test_ilqr_horizon_includes_terminal_hold():
    config = load_config()
    dt = CONTROL_DT  # iLQR control interval
    start = round(config["pre_hold_time"] / dt)
    translation_end = round(
        (config["pre_hold_time"] + config["move_time"]) / dt
    )
    final = round(
        (
            config["pre_hold_time"]
            + config["move_time"]
            + config["terminal_hold_time"]
        )
        / dt
    )
    assert start == 50
    assert translation_end == 550
    assert final == 600
    assert final - translation_end == 50
    assert final - start == 550


def test_terminal_stop_weights_dominate_running_weights():
    config = load_config()
    weights = reposition_weights(DummyModel(), config)
    running = np.diag(weights.Q) / CONTROL_DT
    terminal = np.diag(weights.Q_terminal)

    # x velocity, pitch, pitch rate, and both wheel rates.
    for index in (4, 9, 13, 15, 16):
        assert terminal[index] > 100.0 * running[index]
    assert terminal[9] >= 10000.0
    assert terminal[15] >= 2000.0
    assert terminal[16] >= 2000.0


def test_terminal_hold_control_weight_ramps_to_configured_multiplier():
    config = load_config()
    intervals = 550
    hold_start = 500
    weights = reposition_weights(
        DummyModel(),
        config,
        intervals=intervals,
        hold_start_index=hold_start,
    )

    assert np.isclose(config["R_hold_multiplier"], 100.0)
    assert weights.R.shape == (intervals, DummyModel.nu, DummyModel.nu)

    base = np.diag(weights.R[0])
    assert np.allclose(np.diag(weights.R[hold_start]), base)
    assert np.allclose(
        np.diag(weights.R[-1]),
        config["R_hold_multiplier"] * base,
    )

    wheel_weight = weights.R[:, 0, 0]
    assert np.allclose(wheel_weight[:hold_start], wheel_weight[0])
    assert np.all(np.diff(wheel_weight[hold_start:]) >= 0.0)


def test_pitch_quaternion_is_finite_and_normalized():
    quaternion = _pitch_quaternion(np.radians(12.0))
    assert np.all(np.isfinite(quaternion))
    assert np.isclose(np.linalg.norm(quaternion), 1.0)
    assert np.isclose(quaternion[1], 0.0)
    assert np.isclose(quaternion[3], 0.0)
