"""Interchangeable perfect-state and Kalman estimators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from control.kalman_filter import DiscreteKalmanFilter


VALID_ESTIMATOR_MODES = {"perfect", "kalman"}


@dataclass(frozen=True)
class BalanceSensorSample:
    """Raw measurements available to the forward-balance estimator."""

    left_wheel_angle: float
    right_wheel_angle: float
    left_wheel_rate: float
    right_wheel_rate: float
    pitch: float
    pitch_rate: float


class BalanceMeasurementModel:
    """
    Convert wheel and IMU measurements into [x, x_dot, pitch, pitch_rate].

    Optional noise and latency are only for simulation. On a real robot, pass
    the actual sensor readings and leave this artificial-noise option disabled.
    """

    def __init__(
        self,
        wheel_radius: float,
        dt: float,
        sensor_config: dict[str, Any],
        simulate_imperfections: bool,
    ) -> None:
        if wheel_radius <= 0.0:
            raise ValueError("wheel_radius must be positive.")
        if dt <= 0.0:
            raise ValueError("dt must be positive.")

        self.r = float(wheel_radius)
        self.dt = float(dt)
        self.config = sensor_config
        self.simulate_imperfections = bool(simulate_imperfections)
        self.rng = np.random.default_rng(int(sensor_config["random_seed"]))

        delay_seconds = float(sensor_config["imu_latency_ms"]) / 1000.0
        self.delay_steps = max(0, int(round(delay_seconds / self.dt)))
        self._pitch_delay: deque[float] = deque(maxlen=self.delay_steps + 1)
        self._gyro_delay: deque[float] = deque(maxlen=self.delay_steps + 1)

    def reset(self, initial_sample: BalanceSensorSample | None = None) -> None:
        self._pitch_delay.clear()
        self._gyro_delay.clear()
        self.rng = np.random.default_rng(int(self.config["random_seed"]))

        if initial_sample is not None:
            for _ in range(self.delay_steps + 1):
                self._pitch_delay.append(float(initial_sample.pitch))
                self._gyro_delay.append(float(initial_sample.pitch_rate))

    def measure(self, sample: BalanceSensorSample) -> np.ndarray:
        values = np.array([
            sample.left_wheel_angle,
            sample.right_wheel_angle,
            sample.left_wheel_rate,
            sample.right_wheel_rate,
            sample.pitch,
            sample.pitch_rate,
        ], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Sensor sample contains a non-finite value.")

        phi = 0.5 * (sample.left_wheel_angle + sample.right_wheel_angle)
        phi_dot = 0.5 * (sample.left_wheel_rate + sample.right_wheel_rate)
        pitch = float(sample.pitch)
        pitch_rate = float(sample.pitch_rate)

        if self.simulate_imperfections:
            phi += self.rng.normal(
                0.0,
                float(self.config["encoder_angle_noise_std_rad"]),
            )
            phi_dot += self.rng.normal(
                0.0,
                float(self.config["encoder_rate_noise_std_rad_per_s"]),
            )
            pitch += self.rng.normal(
                0.0,
                float(self.config["pitch_noise_std_rad"]),
            )
            pitch_rate += self.rng.normal(
                0.0,
                float(self.config["gyro_noise_std_rad_per_s"]),
            )

            self._pitch_delay.append(pitch)
            self._gyro_delay.append(pitch_rate)
            pitch = self._pitch_delay[0]
            pitch_rate = self._gyro_delay[0]

        # Rolling kinematics used throughout this simulator.
        x_position = self.r * (phi + pitch)
        x_velocity = self.r * (phi_dot + pitch_rate)

        return np.array([
            x_position,
            x_velocity,
            pitch,
            pitch_rate,
        ])


class PerfectStateEstimator:
    """Return the directly reconstructed state used by the proven V5 setup."""

    mode = "perfect"

    def __init__(
        self,
        wheel_radius: float,
        dt: float,
        sensor_config: dict[str, Any],
    ) -> None:
        self.measurements = BalanceMeasurementModel(
            wheel_radius=wheel_radius,
            dt=dt,
            sensor_config=sensor_config,
            simulate_imperfections=False,
        )
        self.x_hat = np.zeros(4)

    def reset(
        self,
        x0: np.ndarray | None = None,
        initial_sample: BalanceSensorSample | None = None,
    ) -> None:
        self.measurements.reset(initial_sample)
        self.x_hat = (
            np.zeros(4)
            if x0 is None
            else np.asarray(x0, dtype=float).copy()
        )
        if self.x_hat.shape != (4,):
            raise ValueError("x0 must have shape (4,).")

    def update(
        self,
        sample: BalanceSensorSample,
        applied_balance_torque: float,
    ) -> np.ndarray:
        del applied_balance_torque  # Perfect reconstruction does not need a model input.
        self.x_hat = self.measurements.measure(sample)
        return self.x_hat.copy()

    @property
    def state(self) -> np.ndarray:
        return self.x_hat.copy()


class KalmanStateEstimator:
    """Estimate the four balance states from wheel/IMU measurements."""

    mode = "kalman"

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        wheel_radius: float,
        dt: float,
        estimator_config: dict[str, Any],
        simulate_sensor_imperfections: bool,
    ) -> None:
        sensor_config = estimator_config["simulated_sensors"]
        kalman_config = estimator_config["kalman"]

        self.measurements = BalanceMeasurementModel(
            wheel_radius=wheel_radius,
            dt=dt,
            sensor_config=sensor_config,
            simulate_imperfections=simulate_sensor_imperfections,
        )
        self.filter = DiscreteKalmanFilter(
            A=A,
            B=B,
            dt=dt,
            process_noise_spectral_density=np.asarray(
                kalman_config["process_noise_spectral_density"],
                dtype=float,
            ),
            measurement_noise_covariance=np.asarray(
                kalman_config["measurement_noise_variance"],
                dtype=float,
            ),
            initial_covariance=np.asarray(
                kalman_config["initial_covariance_diagonal"],
                dtype=float,
            ),
        )

    def reset(
        self,
        x0: np.ndarray | None = None,
        initial_sample: BalanceSensorSample | None = None,
    ) -> None:
        self.measurements.reset(initial_sample)
        self.filter.reset(x0)

    def update(
        self,
        sample: BalanceSensorSample,
        applied_balance_torque: float,
    ) -> np.ndarray:
        measurement = self.measurements.measure(sample)
        return self.filter.update(measurement, applied_balance_torque)

    @property
    def state(self) -> np.ndarray:
        return self.filter.state


def load_estimator_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read and validate ``config/estimator_params.json``."""
    config_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[1] / "config" / "estimator_params.json"
    )

    try:
        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Estimator configuration not found: {config_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in estimator configuration {config_path}: {exc}"
        ) from exc

    if config.get("schema_version") != 1:
        raise ValueError("Unsupported estimator configuration schema_version.")

    mode = str(config.get("default_mode", "")).lower()
    if mode not in VALID_ESTIMATOR_MODES:
        raise ValueError(
            f"default_mode must be one of {sorted(VALID_ESTIMATOR_MODES)}."
        )

    state_order = config.get("state_order")
    if not isinstance(state_order, list) or len(state_order) != 4:
        raise ValueError("state_order must contain four state names.")

    kalman = config.get("kalman")
    sensors = config.get("simulated_sensors")
    if not isinstance(kalman, dict) or not isinstance(sensors, dict):
        raise ValueError("Missing kalman or simulated_sensors section.")

    for key in (
        "process_noise_spectral_density",
        "measurement_noise_variance",
        "initial_covariance_diagonal",
    ):
        values = np.asarray(kalman.get(key), dtype=float)
        if values.shape != (4,) or np.any(values < 0.0):
            raise ValueError(f"kalman.{key} must contain four nonnegative values.")

    required_sensor_keys = (
        "enabled",
        "random_seed",
        "encoder_angle_noise_std_rad",
        "encoder_rate_noise_std_rad_per_s",
        "pitch_noise_std_rad",
        "gyro_noise_std_rad_per_s",
        "imu_latency_ms",
    )
    for key in required_sensor_keys:
        if key not in sensors:
            raise ValueError(f"Missing simulated_sensors.{key}.")

    for key in required_sensor_keys[2:]:
        if float(sensors[key]) < 0.0:
            raise ValueError(f"simulated_sensors.{key} cannot be negative.")

    return config


def create_state_estimator(
    mode: str,
    A: np.ndarray,
    B: np.ndarray,
    wheel_radius: float,
    dt: float,
    estimator_config: dict[str, Any],
    simulate_sensor_imperfections: bool | None = None,
):
    """Factory returning the requested estimator implementation."""
    normalized_mode = mode.lower().strip()
    if normalized_mode not in VALID_ESTIMATOR_MODES:
        raise ValueError(
            f"Unknown estimator mode {mode!r}; choose from "
            f"{sorted(VALID_ESTIMATOR_MODES)}."
        )

    if normalized_mode == "perfect":
        return PerfectStateEstimator(
            wheel_radius=wheel_radius,
            dt=dt,
            sensor_config=estimator_config["simulated_sensors"],
        )

    if simulate_sensor_imperfections is None:
        simulate_sensor_imperfections = bool(
            estimator_config["simulated_sensors"]["enabled"]
        )

    return KalmanStateEstimator(
        A=A,
        B=B,
        wheel_radius=wheel_radius,
        dt=dt,
        estimator_config=estimator_config,
        simulate_sensor_imperfections=simulate_sensor_imperfections,
    )
