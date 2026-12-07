"""Single-shooting iLQR for a smooth MuJoCo trajectory segment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import mujoco
except ModuleNotFoundError:
    mujoco = None

from optimization.mujoco_state import (
    StateTrajectory,
    allocate_trajectory,
    control_dt,
    control_transition_fd,
    data_state_difference,
    require_mujoco,
    set_data_state,
    step_control,
    state_difference,
    tangent_size,
)
from optimization.nominal_trajectory import ReferenceTrajectory


@dataclass(frozen=True)
class QuadraticWeights:
    Q: np.ndarray
    R: np.ndarray
    Q_terminal: np.ndarray

    def validate(
        self,
        nx: int,
        nu: int,
        intervals: int | None = None,
    ) -> None:
        if self.Q.shape != (nx, nx):
            raise ValueError(f"Q must have shape {(nx, nx)}")
        if self.Q_terminal.shape != (nx, nx):
            raise ValueError(f"Q_terminal must have shape {(nx, nx)}")

        if self.R.ndim == 2:
            if self.R.shape != (nu, nu):
                raise ValueError(f"R must have shape {(nu, nu)}")
        elif self.R.ndim == 3:
            if self.R.shape[1:] != (nu, nu):
                raise ValueError(
                    f"time-varying R must have trailing shape {(nu, nu)}"
                )
            if intervals is not None and self.R.shape[0] != intervals:
                raise ValueError(
                    "time-varying R interval count does not match trajectory"
                )
        else:
            raise ValueError("R must be a 2-D matrix or 3-D matrix sequence")

        for name, matrix in (
            ("Q", self.Q),
            ("R", self.R),
            ("Q_terminal", self.Q_terminal),
        ):
            if not np.all(np.isfinite(matrix)):
                raise ValueError(f"{name} contains non-finite values")

        if not np.allclose(self.Q, self.Q.T, atol=1e-12):
            raise ValueError("Q must be symmetric")
        if not np.allclose(
            self.Q_terminal,
            self.Q_terminal.T,
            atol=1e-12,
        ):
            raise ValueError("Q_terminal must be symmetric")
        if self.R.ndim == 2:
            if not np.allclose(self.R, self.R.T, atol=1e-12):
                raise ValueError("R must be symmetric")
        elif not np.allclose(
            self.R,
            np.swapaxes(self.R, -1, -2),
            atol=1e-12,
        ):
            raise ValueError("every time-varying R matrix must be symmetric")

    def control_matrix(self, index: int) -> np.ndarray:
        """Return the control Hessian for one trajectory interval."""
        return self.R if self.R.ndim == 2 else self.R[index]


@dataclass(frozen=True)
class ILQROptions:
    max_iterations: int = 10
    derivative_epsilon: float = 1e-6
    centered_differences: bool = True
    fixed_solver_iterations: int = 20
    regularization_initial: float = 1e-2
    regularization_minimum: float = 1e-8
    regularization_maximum: float = 1e8
    regularization_scale_up: float = 10.0
    regularization_scale_down: float = 0.3
    line_search_alphas: tuple[float, ...] = (
        1.0,
        0.5,
        0.25,
        0.1,
        0.05,
        0.01,
        0.005,
        0.001,
    )
    relative_cost_tolerance: float = 1e-6
    fall_angle_radians: float = np.radians(80.0)


@dataclass
class ILQRIteration:
    iteration: int
    cost_before: float
    cost_after: float
    regularization: float
    alpha: float
    accepted: bool
    maximum_feedforward: float
    maximum_gain: float
    maximum_A: float
    maximum_B: float


@dataclass
class ILQRResult:
    trajectory: StateTrajectory
    gains: np.ndarray
    feedforward: np.ndarray
    cost_history: list[float]
    iterations: list[ILQRIteration] = field(default_factory=list)
    converged: bool = False
    replay_maximum_error: float = np.inf


def default_weights(model) -> QuadraticWeights:
    """Weights for the full MuJoCo tangent state."""
    nx = tangent_size(model)
    if model.nv < 9:
        raise ValueError(
            "Expected free base plus left wheel, right wheel, and arm DOFs"
        )

    q_position = np.ones(model.nv, dtype=float) * 0.02
    q_position[0:3] = (2.0, 80.0, 150.0)
    q_position[3:6] = (150.0, 500.0, 150.0)
    q_position[6:9] = (0.05, 0.05, 250.0)

    q_velocity = np.ones(model.nv, dtype=float) * 0.05
    q_velocity[0:3] = (1.0, 20.0, 20.0)
    q_velocity[3:6] = (20.0, 30.0, 20.0)
    q_velocity[6:9] = (0.2, 0.2, 8.0)

    q_diag = np.concatenate((
        q_position,
        q_velocity,
        np.ones(model.na, dtype=float) * 0.1,
    ))
    terminal_diag = q_diag.copy()
    terminal_diag[: model.nv] *= 80.0
    terminal_diag[model.nv : 2 * model.nv] *= 40.0
    if model.na:
        terminal_diag[2 * model.nv :] *= 10.0

    r_diag = np.ones(model.nu, dtype=float) * 0.02
    if model.nu >= 3:
        r_diag[2] = 0.004

    dt = control_dt(model)
    return QuadraticWeights(
        Q=dt * np.diag(q_diag),
        R=dt * np.diag(r_diag),
        Q_terminal=np.diag(terminal_diag),
    )


def _stage_terms(
    model,
    trajectory: StateTrajectory,
    reference: ReferenceTrajectory,
    weights: QuadraticWeights,
    index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state_error = state_difference(
        model,
        reference.qpos[index],
        reference.qvel[index],
        reference.act[index],
        trajectory.qpos[index],
        trajectory.qvel[index],
        trajectory.act[index],
    )
    control_error = trajectory.ctrl[index] - reference.ctrl[index]
    control_matrix = weights.control_matrix(index)
    return (
        weights.Q @ state_error,
        control_matrix @ control_error,
        weights.Q,
        control_matrix,
    )


def trajectory_cost(
    model,
    trajectory: StateTrajectory,
    reference: ReferenceTrajectory,
    weights: QuadraticWeights,
) -> float:
    weights.validate(tangent_size(model), model.nu, trajectory.intervals)
    if trajectory.intervals != reference.intervals:
        raise ValueError("trajectory and reference interval counts differ")

    cost = 0.0
    for index in range(trajectory.intervals):
        state_error = state_difference(
            model,
            reference.qpos[index],
            reference.qvel[index],
            reference.act[index],
            trajectory.qpos[index],
            trajectory.qvel[index],
            trajectory.act[index],
        )
        control_error = trajectory.ctrl[index] - reference.ctrl[index]
        control_matrix = weights.control_matrix(index)
        cost += 0.5 * float(state_error @ weights.Q @ state_error)
        cost += 0.5 * float(
            control_error @ control_matrix @ control_error
        )

    terminal_error = state_difference(
        model,
        reference.qpos[-1],
        reference.qvel[-1],
        reference.act[-1],
        trajectory.qpos[-1],
        trajectory.qvel[-1],
        trajectory.act[-1],
    )
    cost += 0.5 * float(
        terminal_error @ weights.Q_terminal @ terminal_error
    )
    return float(cost)


def linearize_trajectory(
    model,
    trajectory: StateTrajectory,
    *,
    epsilon: float,
    centered: bool,
    fixed_solver_iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute discrete MuJoCo transition Jacobians along a feasible segment."""
    require_mujoco()
    if epsilon <= 0.0:
        raise ValueError("derivative epsilon must be positive")

    nx = tangent_size(model)
    intervals = trajectory.intervals
    A = np.zeros((intervals, nx, nx), dtype=float)
    B = np.zeros((intervals, nx, model.nu), dtype=float)
    data = mujoco.MjData(model)

    old_iterations = int(model.opt.iterations)
    old_tolerance = float(model.opt.tolerance)
    try:
        model.opt.iterations = int(fixed_solver_iterations)
        model.opt.tolerance = 0.0
        for index in range(intervals):
            set_data_state(
                model,
                data,
                trajectory.qpos[index],
                trajectory.qvel[index],
                trajectory.act[index],
                time=trajectory.time[index],
                ctrl=trajectory.ctrl[index],
                qacc_warmstart=(
                    None
                    if trajectory.qacc_warmstart is None
                    else trajectory.qacc_warmstart[index]
                ),
                forward=True,
            )
            control_transition_fd(
                model, data, float(epsilon), bool(centered), A[index], B[index]
            )
            if not (
                np.all(np.isfinite(A[index]))
                and np.all(np.isfinite(B[index]))
            ):
                raise RuntimeError(
                    "Non-finite MuJoCo Jacobian at "
                    f"t={trajectory.time[index]:.4f} s"
                )
    finally:
        model.opt.iterations = old_iterations
        model.opt.tolerance = old_tolerance
    return A, B


def _backward_pass(
    model,
    nominal: StateTrajectory,
    reference: ReferenceTrajectory,
    weights: QuadraticWeights,
    A: np.ndarray,
    B: np.ndarray,
    regularization: float,
) -> tuple[np.ndarray, np.ndarray]:
    intervals = nominal.intervals
    nx = tangent_size(model)
    nu = model.nu
    gains = np.zeros((intervals, nu, nx), dtype=float)
    feedforward = np.zeros((intervals, nu), dtype=float)

    terminal_error = state_difference(
        model,
        reference.qpos[-1],
        reference.qvel[-1],
        reference.act[-1],
        nominal.qpos[-1],
        nominal.qvel[-1],
        nominal.act[-1],
    )
    value_gradient = weights.Q_terminal @ terminal_error
    value_hessian = weights.Q_terminal.copy()

    for index in range(intervals - 1, -1, -1):
        l_x, l_u, l_xx, l_uu = _stage_terms(
            model,
            nominal,
            reference,
            weights,
            index,
        )
        Ak = A[index]
        Bk = B[index]
        q_x = l_x + Ak.T @ value_gradient
        q_u = l_u + Bk.T @ value_gradient
        q_xx = l_xx + Ak.T @ value_hessian @ Ak
        q_ux = Bk.T @ value_hessian @ Ak
        q_uu = l_uu + Bk.T @ value_hessian @ Bk
        q_uu = 0.5 * (q_uu + q_uu.T)
        q_uu_regularized = q_uu + regularization * np.eye(nu)

        try:
            feedforward[index] = -np.linalg.solve(q_uu_regularized, q_u)
            gains[index] = -np.linalg.solve(q_uu_regularized, q_ux)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                f"iLQR backward pass failed at interval {index}"
            ) from exc

        k = feedforward[index]
        K = gains[index]
        value_gradient = (
            q_x
            + K.T @ q_uu @ k
            + K.T @ q_u
            + q_ux.T @ k
        )
        value_hessian = (
            q_xx
            + K.T @ q_uu @ K
            + K.T @ q_ux
            + q_ux.T @ K
        )
        value_hessian = 0.5 * (value_hessian + value_hessian.T)
        if not (
            np.all(np.isfinite(value_gradient))
            and np.all(np.isfinite(value_hessian))
        ):
            raise RuntimeError(
                "Non-finite value function in backward pass at "
                f"interval {index}"
            )

    return feedforward, gains


def _pitch_from_qpos(qpos: np.ndarray) -> float:
    w, x, y, z = qpos[3:7]
    sine_pitch = 2.0 * (w * y - z * x)
    return float(np.arcsin(np.clip(sine_pitch, -1.0, 1.0)))


def rollout_policy(
    model,
    initial: StateTrajectory,
    nominal: StateTrajectory,
    feedforward: np.ndarray,
    gains: np.ndarray,
    alpha: float,
    *,
    fall_angle_radians: float,
) -> Optional[StateTrajectory]:
    """Nonlinear rollout of the standard iLQR trial policy.

    The command is ``u_bar + alpha*k + K*delta_x``.  The actual controls used
    during the rollout are stored, so an accepted trajectory can be replayed as
    a deterministic torque sequence.
    """
    require_mujoco()
    data = mujoco.MjData(model)
    set_data_state(
        model,
        data,
        initial.qpos[0],
        initial.qvel[0],
        initial.act[0],
        time=initial.time[0],
        ctrl=nominal.ctrl[0],
        qacc_warmstart=(
            None
            if initial.qacc_warmstart is None
            else initial.qacc_warmstart[0]
        ),
        forward=True,
    )

    result = allocate_trajectory(model, nominal.intervals)
    result.qpos[0] = data.qpos
    result.qvel[0] = data.qvel
    if model.na:
        result.act[0] = data.act
    result.time[0] = data.time
    if result.qacc_warmstart is not None:
        result.qacc_warmstart[0] = data.qacc_warmstart

    lower = model.actuator_ctrlrange[:, 0]
    upper = model.actuator_ctrlrange[:, 1]

    for index in range(nominal.intervals):
        delta_state = data_state_difference(model, nominal, index, data)
        command = (
            nominal.ctrl[index]
            + alpha * feedforward[index]
            + gains[index] @ delta_state
        )
        command = np.clip(command, lower, upper)
        data.ctrl[:] = command
        result.ctrl[index] = command
        step_control(model, data)
        result.actuator_force[index] = data.actuator_force
        result.qpos[index + 1] = data.qpos
        result.qvel[index + 1] = data.qvel
        if model.na:
            result.act[index + 1] = data.act
        result.time[index + 1] = data.time
        if result.qacc_warmstart is not None:
            result.qacc_warmstart[index + 1] = data.qacc_warmstart

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.qacc))
        ):
            return None
        if abs(_pitch_from_qpos(data.qpos)) > fall_angle_radians:
            return None

    return result


def replay_open_loop(
    model,
    initial: StateTrajectory,
    controls: np.ndarray,
    *,
    fall_angle_radians: float = np.radians(85.0),
) -> Optional[StateTrajectory]:
    require_mujoco()
    controls = np.asarray(controls, dtype=float)
    if controls.ndim != 2 or controls.shape[1] != model.nu:
        raise ValueError(f"controls must have shape (N, {model.nu})")

    data = mujoco.MjData(model)
    set_data_state(
        model,
        data,
        initial.qpos[0],
        initial.qvel[0],
        initial.act[0],
        time=initial.time[0],
        ctrl=controls[0],
        qacc_warmstart=(
            None
            if initial.qacc_warmstart is None
            else initial.qacc_warmstart[0]
        ),
        forward=True,
    )
    result = allocate_trajectory(model, controls.shape[0])
    result.qpos[0] = data.qpos
    result.qvel[0] = data.qvel
    if model.na:
        result.act[0] = data.act
    result.time[0] = data.time
    if result.qacc_warmstart is not None:
        result.qacc_warmstart[0] = data.qacc_warmstart

    lower = model.actuator_ctrlrange[:, 0]
    upper = model.actuator_ctrlrange[:, 1]
    for index, command in enumerate(controls):
        command = np.clip(command, lower, upper)
        result.ctrl[index] = command
        data.ctrl[:] = command
        step_control(model, data)
        result.actuator_force[index] = data.actuator_force
        result.qpos[index + 1] = data.qpos
        result.qvel[index + 1] = data.qvel
        if model.na:
            result.act[index + 1] = data.act
        result.time[index + 1] = data.time
        if result.qacc_warmstart is not None:
            result.qacc_warmstart[index + 1] = data.qacc_warmstart
        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.qacc))
        ):
            return None
        if abs(_pitch_from_qpos(data.qpos)) > fall_angle_radians:
            return None
    return result


def maximum_trajectory_difference(
    model,
    reference: StateTrajectory,
    actual: StateTrajectory,
) -> float:
    if reference.qpos.shape != actual.qpos.shape:
        raise ValueError("trajectory shapes differ")
    maximum = 0.0
    for index in range(reference.qpos.shape[0]):
        error = state_difference(
            model,
            reference.qpos[index],
            reference.qvel[index],
            reference.act[index],
            actual.qpos[index],
            actual.qvel[index],
            actual.act[index],
        )
        maximum = max(maximum, float(np.linalg.norm(error, ord=np.inf)))
    return maximum


def optimize_ilqr(
    model,
    nominal: StateTrajectory,
    reference: ReferenceTrajectory,
    *,
    weights: Optional[QuadraticWeights] = None,
    options: Optional[ILQROptions] = None,
    verbose: bool = True,
) -> ILQRResult:
    """Refine a feasible commanded-motion segment with standard iLQR."""
    require_mujoco()
    if weights is None:
        weights = default_weights(model)
    if options is None:
        options = ILQROptions()
    if options.max_iterations < 0:
        raise ValueError("max_iterations cannot be negative")
    weights.validate(tangent_size(model), model.nu, nominal.intervals)

    current = nominal.copy()
    current_cost = trajectory_cost(model, current, reference, weights)
    cost_history = [current_cost]
    records: list[ILQRIteration] = []
    regularization = float(options.regularization_initial)
    last_feedforward = np.zeros_like(current.ctrl)
    last_gains = np.zeros((
        current.intervals,
        model.nu,
        tangent_size(model),
    ))
    converged = False

    for iteration in range(1, options.max_iterations + 1):
        A, B = linearize_trajectory(
            model,
            current,
            epsilon=options.derivative_epsilon,
            centered=options.centered_differences,
            fixed_solver_iterations=options.fixed_solver_iterations,
        )
        A_interval_maximum = np.max(np.abs(A), axis=(1, 2))
        maximum_A_index = int(np.argmax(A_interval_maximum))
        maximum_A = float(A_interval_maximum[maximum_A_index])
        maximum_A_time = float(current.time[maximum_A_index])
        maximum_B = float(np.max(np.abs(B)))

        try:
            feedforward, gains = _backward_pass(
                model,
                current,
                reference,
                weights,
                A,
                B,
                regularization,
            )
        except RuntimeError:
            records.append(ILQRIteration(
                iteration=iteration,
                cost_before=current_cost,
                cost_after=current_cost,
                regularization=regularization,
                alpha=0.0,
                accepted=False,
                maximum_feedforward=np.inf,
                maximum_gain=np.inf,
                maximum_A=maximum_A,
                maximum_B=maximum_B,
            ))
            regularization = min(
                options.regularization_maximum,
                regularization * options.regularization_scale_up,
            )
            if verbose:
                print(
                    f"  iter {iteration:02d}: backward pass rejected; "
                    f"max|A|={maximum_A:.3g} at t={maximum_A_time:.4f}s, "
                    f"max|B|={maximum_B:.3g}, reg -> {regularization:.2e}"
                )
            if regularization >= options.regularization_maximum:
                break
            continue

        maximum_feedforward = float(np.max(np.abs(feedforward)))
        maximum_gain = float(np.max(np.abs(gains)))
        accepted = False
        accepted_alpha = 0.0
        accepted_cost = current_cost
        accepted_trajectory: Optional[StateTrajectory] = None
        best_trial_cost = np.inf

        for alpha in options.line_search_alphas:
            trial = rollout_policy(
                model,
                current,
                current,
                feedforward,
                gains,
                float(alpha),
                fall_angle_radians=options.fall_angle_radians,
            )
            if trial is None:
                if verbose:
                    print(f"    alpha={alpha:g}: rollout failed or fell")
                continue

            trial_cost = trajectory_cost(model, trial, reference, weights)
            best_trial_cost = min(best_trial_cost, trial_cost)
            if verbose:
                maximum_control_change = float(
                    np.max(np.abs(trial.ctrl - current.ctrl))
                )
                print(
                    f"    alpha={alpha:g}: cost={trial_cost:.9g}, "
                    f"change={trial_cost-current_cost:+.6g}, "
                    f"max|du|={maximum_control_change:.6g}"
                )
            if np.isfinite(trial_cost) and trial_cost < current_cost:
                accepted = True
                accepted_alpha = float(alpha)
                accepted_cost = float(trial_cost)
                accepted_trajectory = trial
                break

        records.append(ILQRIteration(
            iteration=iteration,
            cost_before=current_cost,
            cost_after=accepted_cost,
            regularization=regularization,
            alpha=accepted_alpha,
            accepted=accepted,
            maximum_feedforward=maximum_feedforward,
            maximum_gain=maximum_gain,
            maximum_A=maximum_A,
            maximum_B=maximum_B,
        ))

        if accepted and accepted_trajectory is not None:
            relative_improvement = (
                (current_cost - accepted_cost) / max(1.0, abs(current_cost))
            )
            current = accepted_trajectory
            current_cost = accepted_cost
            cost_history.append(current_cost)
            last_feedforward = feedforward
            last_gains = gains
            regularization = max(
                options.regularization_minimum,
                regularization * options.regularization_scale_down,
            )
            if verbose:
                print(
                    f"  iter {iteration:02d}: cost={current_cost:.7g}, "
                    f"alpha={accepted_alpha:g}, reg={regularization:.2e}, "
                    f"max|A|={maximum_A:.3g} at t={maximum_A_time:.4f}s, "
                    f"max|K|={maximum_gain:.3g}"
                )
            if relative_improvement < options.relative_cost_tolerance:
                converged = True
                break
        else:
            regularization = min(
                options.regularization_maximum,
                regularization * options.regularization_scale_up,
            )
            if verbose:
                print(
                    f"  iter {iteration:02d}: no lower-cost trial "
                    f"(best={best_trial_cost:.9g}); "
                    f"max|A|={maximum_A:.3g} at t={maximum_A_time:.4f}s, "
                    f"max|K|={maximum_gain:.3g}, "
                    f"reg -> {regularization:.2e}"
                )
            if regularization >= options.regularization_maximum:
                break

    replay = replay_open_loop(model, current, current.ctrl)
    replay_error = np.inf
    if replay is not None:
        replay_error = maximum_trajectory_difference(model, current, replay)

    return ILQRResult(
        trajectory=current,
        gains=last_gains,
        feedforward=last_feedforward,
        cost_history=cost_history,
        iterations=records,
        converged=converged,
        replay_maximum_error=float(replay_error),
    )
