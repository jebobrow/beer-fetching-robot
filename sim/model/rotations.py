"""Small rotation helpers used by the CAD-derived robot model."""

from __future__ import annotations

import numpy as np


def quaternion_to_matrix(quaternion_wxyz) -> np.ndarray:
    """Return a 3x3 rotation matrix from a normalized ``(w, x, y, z)`` quaternion."""

    q = np.asarray(quaternion_wxyz, dtype=float)
    if q.shape != (4,):
        raise ValueError("Quaternion must contain four values in wxyz order.")
    norm = float(np.linalg.norm(q))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Quaternion must have a finite nonzero norm.")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def axis_angle_matrix(axis, angle: float) -> np.ndarray:
    """Return the Rodrigues rotation matrix for ``angle`` radians about ``axis``."""

    vector = np.asarray(axis, dtype=float)
    if vector.shape != (3,):
        raise ValueError("Axis must contain three values.")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Axis must have a finite nonzero norm.")
    x, y, z = vector / norm
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    one_minus_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=float,
    )
