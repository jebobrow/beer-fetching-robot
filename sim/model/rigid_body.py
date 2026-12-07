"""Definition of one SI-unit rigid body in the robot model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union


Vector3 = Tuple[float, float, float]
Quaternion4 = Tuple[float, float, float, float]
Inertia6 = Tuple[float, float, float, float, float, float]
Color4 = Tuple[float, float, float, float]
MeshSpec = Optional[Union[str, Tuple[str, ...]]]


@dataclass(slots=True)
class RigidBody:
    """One rigid component with pose, inertial properties, and visualization.

    ``mesh`` may be one filename or a tuple of filenames.  Multiple files are
    useful when a detailed CAD STL must be split to satisfy MuJoCo's per-mesh
    triangle limit while keeping every original triangle.
    """

    name: str
    parent: str = "chassis"

    # Body-coordinate-system pose relative to the parent frame.
    position: Vector3 = (0.0, 0.0, 0.0)
    quaternion: Quaternion4 = (1.0, 0.0, 0.0, 0.0)

    # Inertial data are expressed in the body coordinate system.
    mass: float = 0.0
    com: Vector3 = (0.0, 0.0, 0.0)
    # Ixx Iyy Izz Ixy Ixz Iyz about the COM.
    inertia: Inertia6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    geometry_type: str = "box"
    geometry: Dict[str, float] = field(default_factory=dict)

    mesh: MeshSpec = None
    mesh_scale: Vector3 = (1.0, 1.0, 1.0)
    material: str = "default"
    color: Color4 = (0.8, 0.8, 0.8, 1.0)

    @property
    def mesh_files(self) -> Tuple[str, ...]:
        """Return zero, one, or several mesh filenames as a tuple."""

        if self.mesh is None:
            return ()
        if isinstance(self.mesh, str):
            return (self.mesh,)
        return tuple(self.mesh)

    @property
    def is_mesh(self) -> bool:
        return bool(self.mesh_files)

    @property
    def principal_inertia(self):
        return self.inertia[:3]

    def validate(self) -> None:
        if self.mass <= 0.0:
            raise ValueError(f"{self.name}: mass must be positive.")
        if len(self.position) != 3:
            raise ValueError(f"{self.name}: position must have 3 values.")
        if len(self.com) != 3:
            raise ValueError(f"{self.name}: COM must have 3 values.")
        if len(self.inertia) != 6:
            raise ValueError(f"{self.name}: inertia must have 6 values.")
        if len(self.quaternion) != 4:
            raise ValueError(f"{self.name}: quaternion must have 4 values.")
        if len(self.mesh_scale) != 3 or any(value <= 0.0 for value in self.mesh_scale):
            raise ValueError(f"{self.name}: mesh_scale must contain 3 positive values.")
        for filename in self.mesh_files:
            if not isinstance(filename, str) or not filename.strip():
                raise ValueError(f"{self.name}: each mesh filename must be a non-empty string.")
        ixx, iyy, izz = self.principal_inertia
        if ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0:
            raise ValueError(f"{self.name}: principal inertias must be positive.")

    def __str__(self) -> str:
        return (
            f"{self.name}: mass={self.mass:.3f} kg, "
            f"pos={self.position}, com={self.com}"
        )
