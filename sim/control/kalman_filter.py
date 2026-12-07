"""Discrete linear Kalman filter for the four balance states."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm


class DiscreteKalmanFilter:
    """
    Discrete Kalman filter for

        x[k+1] = A_d x[k] + B_d u[k] + w[k]
        z[k]   = C x[k] + v[k]

    The continuous A and B matrices are converted with a zero-order hold.
    The process-noise values are interpreted as continuous spectral densities
    and multiplied by ``dt`` to obtain a practical discrete covariance.
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        dt: float,
        process_noise_spectral_density: np.ndarray,
        measurement_noise_covariance: np.ndarray,
        initial_covariance: np.ndarray,
        C: np.ndarray | None = None,
    ) -> None:
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)

        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a square matrix.")
        if B.ndim == 1:
            B = B.reshape(-1, 1)
        if B.shape[0] != A.shape[0]:
            raise ValueError("A and B dimensions are inconsistent.")
        if dt <= 0.0:
            raise ValueError("dt must be positive.")

        self.n = A.shape[0]
        self.m = B.shape[1]
        self.dt = float(dt)
        self.Ad, self.Bd = self._zero_order_hold(A, B, self.dt)

        self.C = (
            np.eye(self.n)
            if C is None
            else np.asarray(C, dtype=float)
        )
        if self.C.ndim != 2 or self.C.shape[1] != self.n:
            raise ValueError("C has incompatible dimensions.")

        process = np.asarray(process_noise_spectral_density, dtype=float)
        measurement = np.asarray(measurement_noise_covariance, dtype=float)
        initial = np.asarray(initial_covariance, dtype=float)

        self.Q = self._as_covariance(process, self.n, "process noise") * self.dt
        self.R = self._as_covariance(
            measurement,
            self.C.shape[0],
            "measurement noise",
        )
        self.P0 = self._as_covariance(initial, self.n, "initial covariance")

        self.x_hat = np.zeros(self.n)
        self.P = self.P0.copy()

    @staticmethod
    def _zero_order_hold(
        A: np.ndarray,
        B: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact zero-order-hold discretization using a block exponential."""
        n, m = B.shape
        block = np.zeros((n + m, n + m))
        block[:n, :n] = A
        block[:n, n:] = B
        discrete = expm(block * dt)
        return discrete[:n, :n], discrete[:n, n:]

    @staticmethod
    def _as_covariance(
        value: np.ndarray,
        size: int,
        label: str,
    ) -> np.ndarray:
        if value.ndim == 1:
            if value.shape != (size,):
                raise ValueError(f"{label} diagonal must contain {size} values.")
            if np.any(value < 0.0):
                raise ValueError(f"{label} values cannot be negative.")
            return np.diag(value)

        if value.shape != (size, size):
            raise ValueError(f"{label} must have shape ({size}, {size}).")
        if not np.allclose(value, value.T, atol=1e-12):
            raise ValueError(f"{label} must be symmetric.")
        if np.min(np.linalg.eigvalsh(value)) < -1e-12:
            raise ValueError(f"{label} must be positive semidefinite.")
        return value.copy()

    def reset(self, x0: np.ndarray | None = None) -> None:
        """Reset the estimate and covariance."""
        if x0 is None:
            self.x_hat = np.zeros(self.n)
        else:
            x0 = np.asarray(x0, dtype=float)
            if x0.shape != (self.n,):
                raise ValueError(f"x0 must have shape ({self.n},).")
            self.x_hat = x0.copy()
        self.P = self.P0.copy()

    def update(self, measurement: np.ndarray, applied_input: float) -> np.ndarray:
        """Run one predict/correct cycle and return a copy of the estimate."""
        z = np.asarray(measurement, dtype=float)
        if z.shape != (self.C.shape[0],):
            raise ValueError(
                f"measurement must have shape ({self.C.shape[0]},)."
            )
        if not np.all(np.isfinite(z)):
            raise ValueError("measurement contains a non-finite value.")

        u = np.asarray([applied_input], dtype=float)
        if self.m != 1:
            raise ValueError("This balance estimator expects one control input.")

        # Predict using the torque applied during the preceding sample interval.
        x_pred = self.Ad @ self.x_hat + self.Bd @ u
        P_pred = self.Ad @ self.P @ self.Ad.T + self.Q

        # Correct. Solve the linear system instead of explicitly inverting S.
        innovation = z - self.C @ x_pred
        S = self.C @ P_pred @ self.C.T + self.R
        PCt = P_pred @ self.C.T
        gain = np.linalg.solve(S.T, PCt.T).T

        self.x_hat = x_pred + gain @ innovation

        # Joseph form preserves symmetry and positive semidefiniteness better.
        identity = np.eye(self.n)
        correction = identity - gain @ self.C
        self.P = (
            correction @ P_pred @ correction.T
            + gain @ self.R @ gain.T
        )
        self.P = 0.5 * (self.P + self.P.T)

        return self.x_hat.copy()

    @property
    def state(self) -> np.ndarray:
        return self.x_hat.copy()
