"""Quadratic cost for stopped-to-stopped repositioning.

The general arm/yaw weights are intentionally left unchanged.  This module
adds a translation-specific cost with modest running penalties and strong
terminal penalties on world-X position, chassis velocity, pitch, pitch rate,
wheel rates, and the fixed arm state.

During the optimized terminal hold, the control penalty can be ramped above
its normal value. Since the reference control is the static-equilibrium
command, this explicitly drives wheel torque toward zero and arm torque toward
its gravity-compensation value before the handoff.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from optimization.ilqr import QuadraticWeights
from optimization.mujoco_state import control_dt
from optimization.mujoco_state import tangent_size


_POSITION_KEYS = (
    "x_position",
    "lateral_position",
    "vertical_position",
    "roll",
    "pitch",
    "yaw",
    "left_wheel_angle",
    "right_wheel_angle",
    "arm_angle",
)

_VELOCITY_KEYS = (
    "x_velocity",
    "lateral_velocity",
    "vertical_velocity",
    "roll_rate",
    "pitch_rate",
    "yaw_rate",
    "left_wheel_rate",
    "right_wheel_rate",
    "arm_rate",
)

_CONTROL_KEYS = (
    "left_wheel",
    "right_wheel",
    "arm",
)


def _ordered_values(values: Mapping[str, float], keys: tuple[str, ...]) -> np.ndarray:
    missing = [key for key in keys if key not in values]
    if missing:
        raise KeyError(f"Missing reposition cost weights: {missing}")
    result = np.asarray([float(values[key]) for key in keys], dtype=float)
    if np.any(~np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError("Reposition cost weights must be finite and nonnegative")
    return result


def reposition_weights(
    model,
    config: Mapping[str, object],
    *,
    intervals: int | None = None,
    hold_start_index: int | None = None,
) -> QuadraticWeights:
    """Build translation-specific state and control weights.

    With ``intervals`` and ``hold_start_index``, ``R`` becomes time varying:
    it is unchanged during translation and ramps quadratically from 1x to
    ``R_hold_multiplier`` over the terminal hold.
    """
    if model.nv != 9:
        raise ValueError(
            "Reposition weights expect free base plus left wheel, right wheel, "
            "and arm DOFs (nv=9)"
        )
    if model.nu != 3:
        raise ValueError("Reposition weights expect three actuators")

    running = config["running_weights"]
    terminal = config["terminal_weights"]
    control = config["control_weights"]
    if not isinstance(running, Mapping) or not isinstance(terminal, Mapping):
        raise TypeError("running_weights and terminal_weights must be mappings")
    if not isinstance(control, Mapping):
        raise TypeError("control_weights must be a mapping")

    running_diag = np.concatenate((
        _ordered_values(running, _POSITION_KEYS),
        _ordered_values(running, _VELOCITY_KEYS),
        np.full(model.na, 0.1, dtype=float),
    ))
    terminal_diag = np.concatenate((
        _ordered_values(terminal, _POSITION_KEYS),
        _ordered_values(terminal, _VELOCITY_KEYS),
        np.full(model.na, 100.0, dtype=float),
    ))
    control_diag = _ordered_values(control, _CONTROL_KEYS)

    if running_diag.size != tangent_size(model):
        raise RuntimeError("Reposition state-weight size does not match model")

    dt = control_dt(model)
    base_R = dt * np.diag(control_diag)

    if (intervals is None) != (hold_start_index is None):
        raise ValueError(
            "intervals and hold_start_index must be supplied together"
        )

    if intervals is None:
        control_weights = base_R
    else:
        intervals = int(intervals)
        hold_start_index = int(hold_start_index)
        if intervals <= 0:
            raise ValueError("intervals must be positive")
        if not 0 <= hold_start_index < intervals:
            raise ValueError(
                "hold_start_index must identify an interval in the horizon"
            )

        multiplier = float(config.get("R_hold_multiplier", 1.0))
        if not np.isfinite(multiplier) or multiplier < 1.0:
            raise ValueError(
                "R_hold_multiplier must be finite and at least 1.0"
            )

        control_weights = np.repeat(
            base_R[np.newaxis, :, :],
            intervals,
            axis=0,
        )
        hold_intervals = intervals - hold_start_index
        progress = np.linspace(0.0, 1.0, hold_intervals)
        ramp = 1.0 + (multiplier - 1.0) * progress**2
        control_weights[hold_start_index:] *= ramp[:, None, None]

    return QuadraticWeights(
        Q=dt * np.diag(running_diag),
        R=control_weights,
        Q_terminal=np.diag(terminal_diag),
    )
