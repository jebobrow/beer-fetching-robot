"""Linearized balance dynamics, controllability, and ARE solvers."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_discrete_are

# The planar model lumps both wheels into one, so its input tau, and the LQI
# gain designed on it, is the TOTAL torque on the axle. Each of the two wheel
# motors supplies half of it.
WHEEL_MOTOR_SHARE = 0.5


def build_state_space(robot):
    """Linearize the wheeled inverted pendulum about the CAD zero pose.

    The non-wheel body is the exact SolidWorks frame plus complete forearm at
    the configured arm zero angle.  Its COM and pitch inertia about the axle
    are precomputed from the full CAD inertia tensors.  The wheel rotational
    term uses the measured wheel axial inertias rather than a solid-cylinder
    estimate.

    No-slip kinematics: ``x = r * (phi_encoder + pitch)``.
    """

    r = float(robot["wheel_radius"])
    g = 9.81

    M_b = float(robot["body_mass"])
    M_w = 2.0 * float(robot["wheel_mass"])
    I_w = float(robot["wheel_axial_inertia_total"])
    M_total = M_b + M_w

    # The x-offset creates a constant gravity bias but the local stiffness at
    # zero pitch is governed by the vertical COM coordinate.
    l = float(robot["body_com_z"])
    I_b_axle = float(robot["body_pitch_inertia_axle"])
    I_b = I_b_axle - M_b * (
        float(robot["body_com_x"]) ** 2 + l**2
    )

    if l <= 0.0:
        raise ValueError("The CAD non-wheel COM must be above the axle.")
    if I_b_axle <= 0.0 or I_w <= 0.0:
        raise ValueError("CAD pitch and wheel inertias must be positive.")

    M11 = M_total + I_w / r**2
    M12 = M_b * l
    M22 = I_b_axle
    Delta = M11 * M22 - M12**2
    if Delta <= 0.0:
        raise ValueError("The linearized CAD mass matrix is not positive definite.")

    A = np.zeros((4, 4))
    A[0, 1] = 1.0
    A[1, 2] = -M12 * M_b * g * l / Delta
    A[2, 3] = 1.0
    A[3, 2] = M11 * M_b * g * l / Delta

    B = np.zeros((4, 1))
    B[1, 0] = (M22 / r + M12) / Delta
    B[3, 0] = -(M12 / r + M11) / Delta

    info = {
        "M_b": M_b,
        "M_w": M_w,
        "M_total": M_total,
        "l_cm": l,
        "x_cm": float(robot["body_com_x"]),
        "I_b": I_b,
        "I_b_axle": I_b_axle,
        "I_w_axial_total": I_w,
        "Delta": Delta,
        "r": r,
        "open_loop_poles": np.linalg.eigvals(A),
    }
    return A, B, info


def augment_with_integrator(A, B):
    """Add position integrator: state5 = integral(x dt)."""

    A_aug = np.zeros((5, 5))
    A_aug[:4, :4] = A
    A_aug[4, 0] = 1.0
    B_aug = np.zeros((5, 1))
    B_aug[:4, :] = B
    return A_aug, B_aug


def check_controllability(A, B):
    n = A.shape[0]
    C = B.copy()
    Ak = np.eye(n)
    for _ in range(n - 1):
        Ak = Ak @ A
        C = np.hstack([C, Ak @ B])
    return np.linalg.matrix_rank(C) == n


def solve_lqi(A, B, q_diag, r_cost):
    A_aug, B_aug = augment_with_integrator(A, B)
    if not check_controllability(A_aug, B_aug):
        raise ValueError("Augmented balance model is not controllable.")
    Q = np.diag(q_diag)
    R = np.array([[r_cost]])
    P = solve_continuous_are(A_aug, B_aug, Q, R)
    K = (np.linalg.inv(R) @ B_aug.T @ P)[0]
    A_cl = A_aug - B_aug @ K.reshape(1, -1)
    return K, np.linalg.eigvals(A_cl), np.linalg.eigvals(A)


def solve_lqi_discrete(A, B, q_diag, r_cost, dt):
    """Discrete-time LQI for a controller that runs every ``dt`` seconds.

    The integrator-augmented planar model is sampled with a zero-order hold,
    and one sample of delay is added: the torque computed from the
    measurements at one tick is applied over the next interval, as on the
    Pico. The state is [x - x*, xdot, theta, thetadot, int(x - x*), tau_prev],
    where tau_prev is the (total) torque being applied now. The cost
    sum((s'Qs + R tau^2) dt) keeps the continuous weights.

    Returns the six gains (the last multiplies tau_prev), the closed-loop
    eigenvalues in z, and the same mapped to s = ln(z)/dt.
    """
    A_aug, B_aug = augment_with_integrator(A, B)
    n = A_aug.shape[0]
    block = np.zeros((n + 1, n + 1))
    block[:n, :n] = A_aug
    block[:n, n:] = B_aug
    E = expm(block * float(dt))
    Ad, Bd = E[:n, :n], E[:n, n:]
    Ae = np.zeros((n + 1, n + 1))
    Ae[:n, :n] = Ad
    Ae[:n, n:] = Bd
    Be = np.zeros((n + 1, 1))
    Be[n, 0] = 1.0
    Q = np.zeros((n + 1, n + 1))
    Q[:n, :n] = np.diag(q_diag) * float(dt)
    R = np.array([[float(r_cost) * float(dt)]])
    P = solve_discrete_are(Ae, Be, Q, R)
    K = np.linalg.solve(R + Be.T @ P @ Be, Be.T @ P @ Ae)[0]
    z = np.linalg.eigvals(Ae - Be @ K.reshape(1, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.log(z.astype(complex)) / float(dt)  # the delay mode (z = 0) maps to -inf
    return K, z, s
