"""Mass-property calculations for the CAD-derived balancing robot."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from model.rigid_body import RigidBody
from model.rotations import quaternion_to_matrix


class RobotModel:
    """Collection of rigid bodies and robot-level mass-property calculations."""

    def __init__(self, bodies: Mapping[str, RigidBody]) -> None:
        if not bodies:
            raise ValueError("RobotModel requires at least one rigid body.")
        self._bodies = dict(bodies)
        self._validate_bodies()

    def _validate_bodies(self) -> None:
        for key, body in self._bodies.items():
            if not isinstance(body, RigidBody):
                raise TypeError(f'Entry "{key}" must be a RigidBody, not {type(body).__name__}.')
            if key != body.name:
                raise ValueError(
                    f'Body dictionary key "{key}" does not match RigidBody.name "{body.name}".'
                )
            body.validate()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._bodies.keys())

    def bodies(self) -> Iterable[RigidBody]:
        return self._bodies.values()

    def body(self, name: str) -> RigidBody:
        try:
            return self._bodies[name]
        except KeyError as exc:
            available = ", ".join(self._bodies)
            raise KeyError(f'Unknown body "{name}". Available bodies: {available}') from exc

    def has_body(self, name: str) -> bool:
        return name in self._bodies

    def total_mass(self, names: Iterable[str] | None = None) -> float:
        return sum(body.mass for body in self._selected_bodies(names))

    def body_rotation(self, name: str) -> np.ndarray:
        """Return the body's zero-pose orientation in robot/base coordinates."""

        return quaternion_to_matrix(self.body(name).quaternion)

    def body_com_position(self, name: str) -> np.ndarray:
        """Return a body's zero-pose COM in robot/base coordinates."""

        body = self.body(name)
        return (
            np.asarray(body.position, dtype=float)
            + self.body_rotation(name) @ np.asarray(body.com, dtype=float)
        )

    @staticmethod
    def _local_inertia_matrix(body: RigidBody) -> np.ndarray:
        ixx, iyy, izz, ixy, ixz, iyz = body.inertia
        return np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
            dtype=float,
        )

    def inertia_tensor_at_com(self, name: str) -> np.ndarray:
        """Return a body's zero-pose inertia about its COM in base coordinates."""

        body = self.body(name)
        rotation = self.body_rotation(name)
        return rotation @ self._local_inertia_matrix(body) @ rotation.T

    def center_of_mass(self, names: Iterable[str] | None = None) -> np.ndarray:
        selected = list(self._selected_bodies(names))
        total_mass = sum(body.mass for body in selected)
        if total_mass <= 0.0:
            raise ValueError("Selected bodies have zero total mass.")
        weighted_sum = np.zeros(3, dtype=float)
        for body in selected:
            weighted_sum += body.mass * self.body_com_position(body.name)
        return weighted_sum / total_mass

    def combined_inertia_about_point(
        self,
        point: tuple[float, float, float] | np.ndarray,
        names: Iterable[str] | None = None,
    ) -> np.ndarray:
        reference = np.asarray(point, dtype=float)
        if reference.shape != (3,):
            raise ValueError("Reference point must contain three values.")
        identity = np.eye(3)
        total = np.zeros((3, 3), dtype=float)
        for body in self._selected_bodies(names):
            displacement = self.body_com_position(body.name) - reference
            shift = body.mass * (
                np.dot(displacement, displacement) * identity
                - np.outer(displacement, displacement)
            )
            total += self.inertia_tensor_at_com(body.name) + shift
        return total

    def combined_inertia_about_system_com(
        self, names: Iterable[str] | None = None
    ) -> np.ndarray:
        return self.combined_inertia_about_point(self.center_of_mass(names), names)

    def pitch_inertia_about_axle(
        self, names: Iterable[str] | None = None
    ) -> float:
        return float(self.combined_inertia_about_point((0.0, 0.0, 0.0), names)[1, 1])

    def summary(self) -> str:
        com = self.center_of_mass()
        inertia_com = self.combined_inertia_about_system_com()
        inertia_axle = self.combined_inertia_about_point((0.0, 0.0, 0.0))
        return "\n".join(
            [
                "Robot mass-property summary",
                "---------------------------",
                f"Body count: {len(self._bodies)}",
                f"Total mass: {self.total_mass():.6f} kg",
                f"Combined zero-pose COM: ({com[0]:.6f}, {com[1]:.6f}, {com[2]:.6f}) m",
                "Inertia about combined COM:",
                np.array2string(inertia_com, precision=8, suppress_small=True),
                "Inertia about axle origin:",
                np.array2string(inertia_axle, precision=8, suppress_small=True),
                f"Pitch inertia about axle: {inertia_axle[1, 1]:.8f} kg*m^2",
            ]
        )

    def _selected_bodies(self, names: Iterable[str] | None) -> list[RigidBody]:
        if names is None:
            return list(self._bodies.values())
        selected_names = tuple(names)
        if not selected_names:
            raise ValueError("At least one body name must be selected.")
        return [self.body(name) for name in selected_names]
