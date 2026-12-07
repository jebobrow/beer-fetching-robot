"""Tests for the optional perfect and Kalman estimator layers."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from config.robot import ROBOT_PARAMS as ROBOT
from config.sim_params import CONTROL_DT, DT
from control.kalman_filter import DiscreteKalmanFilter
from control.state_estimator import (
    BalanceSensorSample,
    KalmanStateEstimator,
    PerfectStateEstimator,
    create_state_estimator,
    load_estimator_config,
)
from model.dynamics import build_state_space


def sample_from_state(state, wheel_radius):
    x_position, x_velocity, pitch, pitch_rate = state
    wheel_angle = x_position / wheel_radius - pitch
    wheel_rate = x_velocity / wheel_radius - pitch_rate
    return BalanceSensorSample(
        left_wheel_angle=wheel_angle,
        right_wheel_angle=wheel_angle,
        left_wheel_rate=wheel_rate,
        right_wheel_rate=wheel_rate,
        pitch=pitch,
        pitch_rate=pitch_rate,
    )


def test_estimator_config_loads():
    config = load_estimator_config()
    assert config["schema_version"] == 1
    assert config["default_mode"] in {"perfect", "kalman"}
    assert len(config["kalman"]["measurement_noise_variance"]) == 4


def test_perfect_estimator_reconstructs_kinematic_state():
    config = load_estimator_config()
    estimator = PerfectStateEstimator(
        wheel_radius=ROBOT["wheel_radius"],
        dt=DT,
        sensor_config=config["simulated_sensors"],
    )

    expected = np.array([0.35, -0.42, 0.11, -0.18])
    sample = sample_from_state(expected, ROBOT["wheel_radius"])
    estimator.reset(expected, sample)
    estimated = estimator.update(sample, applied_balance_torque=12.0)

    assert np.allclose(estimated, expected, atol=1e-12)


def test_discrete_kalman_filter_remains_finite_and_symmetric():
    A, B, _ = build_state_space(ROBOT)
    config = load_estimator_config()["kalman"]
    kalman = DiscreteKalmanFilter(
        A=A,
        B=B,
        dt=DT,
        process_noise_spectral_density=np.asarray(
            config["process_noise_spectral_density"]
        ),
        measurement_noise_covariance=np.asarray(
            config["measurement_noise_variance"]
        ),
        initial_covariance=np.asarray(
            config["initial_covariance_diagonal"]
        ),
    )

    true_state = np.array([0.1, 0.0, 0.05, 0.0])
    kalman.reset(np.zeros(4))
    for _ in range(200):
        estimate = kalman.update(true_state, applied_input=0.0)

    assert np.all(np.isfinite(estimate))
    assert np.allclose(kalman.P, kalman.P.T, atol=1e-12)
    assert np.linalg.norm(estimate - true_state) < 0.02


def test_kalman_estimator_tracks_exact_measurements():
    """Measurements of a trajectory that obeys the filter's own model (the
    exact zero-order-hold discretization, stabilized by a discrete LQR) at the
    200 Hz control rate: the estimate must converge to the true state."""
    A, B, _ = build_state_space(ROBOT)
    dt = CONTROL_DT
    block = np.zeros((5, 5))
    block[:4, :4] = A
    block[:4, 4:] = B
    E = expm(block * dt)
    Ad, Bd = E[:4, :4], E[:4, 4]
    P = solve_discrete_are(Ad, Bd.reshape(4, 1), np.eye(4), np.array([[1.0]]))
    K = (Bd @ P @ Ad) / (1.0 + Bd @ P @ Bd)

    config = load_estimator_config()
    estimator = KalmanStateEstimator(
        A=A,
        B=B,
        wheel_radius=ROBOT["wheel_radius"],
        dt=dt,
        estimator_config=config,
        simulate_sensor_imperfections=False,
    )

    true_state = np.array([0.22, -0.15, 0.07, -0.09])
    estimator.reset(np.zeros(4), sample_from_state(true_state, ROBOT["wheel_radius"]))
    for _ in range(40):  # 0.2 s; the true state is still far from zero
        torque = float(-K @ true_state)
        true_state = Ad @ true_state + Bd * torque
        estimate = estimator.update(
            sample_from_state(true_state, ROBOT["wheel_radius"]),
            applied_balance_torque=torque,
        )

    assert np.linalg.norm(true_state) > 0.1
    assert np.linalg.norm(estimate - true_state) < 1e-4


def test_factory_modes():
    A, B, _ = build_state_space(ROBOT)
    config = load_estimator_config()

    perfect = create_state_estimator(
        "perfect", A, B, ROBOT["wheel_radius"], DT, config
    )
    kalman = create_state_estimator(
        "kalman", A, B, ROBOT["wheel_radius"], DT, config
    )

    assert perfect.mode == "perfect"
    assert kalman.mode == "kalman"
