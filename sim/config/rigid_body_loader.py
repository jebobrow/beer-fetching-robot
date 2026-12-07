"""Load and validate the robot rigid-body description from JSON."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import json

import numpy as np

from model.rigid_body import RigidBody
from model.robot_model import RobotModel


@dataclass(frozen=True, slots=True)
class RobotFrame:
    """Robot-fixed base-frame convention declared by the JSON file."""

    name: str
    origin: str
    x_axis: str
    y_axis: str
    z_axis: str


@dataclass(frozen=True, slots=True)
class LoadedRobotConfig:
    """Validated configuration returned by :func:`load_robot_config`."""

    schema_version: int
    frame: RobotFrame
    units: Mapping[str, str]
    dimensions: Mapping[str, float]
    bodies: Mapping[str, RigidBody]
    body_metadata: Mapping[str, Mapping[str, Any]]

    @property
    def robot_model(self) -> RobotModel:
        return RobotModel(self.bodies)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    return value


def _vector(value: Any, length: int, label: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label} must contain exactly {length} numbers.")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only numbers.") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must contain finite values.")
    return result




def _mesh_spec(value: Any, label: str):
    """Return one mesh filename, several filenames, or ``None``."""

    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{label} must not be empty.")
        return value
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{label} must contain at least one filename.")
        filenames = tuple(str(item) for item in value)
        if any(not item.strip() for item in filenames):
            raise ValueError(f"{label} must contain only non-empty filenames.")
        return filenames
    raise ValueError(f"{label} must be a filename or a list of filenames.")

def _inertia6(matrix_value: Any, label: str) -> tuple[float, ...]:
    matrix = np.asarray(matrix_value, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError(f"{label} must be a 3x3 matrix.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{label} must contain finite values.")
    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0.0):
        raise ValueError(f"{label} must be symmetric.")

    eigenvalues = np.linalg.eigvalsh(matrix)
    if np.any(eigenvalues <= 0.0):
        raise ValueError(f"{label} must be positive definite.")

    principal = np.sort(eigenvalues)
    if principal[2] > principal[0] + principal[1] + 1e-10:
        raise ValueError(f"{label} violates the rigid-body inertia triangle inequality.")

    return (
        float(matrix[0, 0]),
        float(matrix[1, 1]),
        float(matrix[2, 2]),
        float(matrix[0, 1]),
        float(matrix[0, 2]),
        float(matrix[1, 2]),
    )


def load_robot_config(path: str | Path) -> LoadedRobotConfig:
    """Read one JSON file and return a validated robot configuration."""

    json_path = Path(path).expanduser().resolve()
    if not json_path.is_file():
        raise FileNotFoundError(f"Rigid-body configuration not found: {json_path}")

    with json_path.open("r", encoding="utf-8") as stream:
        try:
            document = json.load(stream)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in rigid-body configuration {json_path}: "
                f"line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc

    root = _require_mapping(document, "JSON document")
    schema_version = int(root.get("schema_version", 0))
    if schema_version != 1:
        raise ValueError(f"Unsupported schema_version {schema_version}; expected 1.")

    units = _require_mapping(root.get("units"), "units")
    required_units = {
        "mass": "kg",
        "length": "m",
        "inertia": "kg_m2",
        "angle": "rad",
    }
    for key, expected in required_units.items():
        actual = units.get(key)
        if actual != expected:
            raise ValueError(f"units.{key} must be '{expected}', not {actual!r}.")

    frame_data = _require_mapping(root.get("robot_frame"), "robot_frame")
    axes = _require_mapping(frame_data.get("axes"), "robot_frame.axes")
    frame = RobotFrame(
        name=str(frame_data.get("name", "")),
        origin=str(frame_data.get("origin", "")),
        x_axis=str(axes.get("x", "")),
        y_axis=str(axes.get("y", "")),
        z_axis=str(axes.get("z", "")),
    )
    if not all((frame.name, frame.origin, frame.x_axis, frame.y_axis, frame.z_axis)):
        raise ValueError("robot_frame must define name, origin, and all three axes.")

    dimensions_raw = _require_mapping(root.get("dimensions", {}), "dimensions")
    dimensions = {str(k): float(v) for k, v in dimensions_raw.items()}
    if not all(np.isfinite(value) and value > 0.0 for value in dimensions.values()):
        raise ValueError("All dimensions must be finite and positive.")

    bodies_raw = _require_mapping(root.get("bodies"), "bodies")
    if not bodies_raw:
        raise ValueError("At least one rigid body must be defined.")

    bodies: dict[str, RigidBody] = {}
    metadata: dict[str, Mapping[str, Any]] = {}

    for name, raw_value in bodies_raw.items():
        body_data = _require_mapping(raw_value, f"bodies.{name}")
        location = _require_mapping(body_data.get("location"), f"bodies.{name}.location")
        com_data = _require_mapping(body_data.get("com"), f"bodies.{name}.com")
        inertia_data = _require_mapping(body_data.get("inertia"), f"bodies.{name}.inertia")
        visual = _require_mapping(body_data.get("visual", {}), f"bodies.{name}.visual")
        geometry = _require_mapping(body_data.get("geometry", {}), f"bodies.{name}.geometry")

        location_frame = str(location.get("frame", ""))
        com_frame = str(com_data.get("frame", ""))
        inertia_frame = str(inertia_data.get("frame", ""))
        inertia_about = str(inertia_data.get("about", ""))

        if location_frame != frame.name:
            raise ValueError(
                f"bodies.{name}.location.frame must be '{frame.name}' in schema 1."
            )
        if com_frame != "body":
            raise ValueError(f"bodies.{name}.com.frame must be 'body'.")
        if inertia_frame != "body" or inertia_about != "center_of_mass":
            raise ValueError(
                f"bodies.{name}.inertia must use frame 'body' and about 'center_of_mass'."
            )

        mass = float(body_data.get("mass", 0.0))
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError(f"bodies.{name}.mass must be finite and positive.")

        quaternion = _vector(
            location.get("quaternion_wxyz", [1.0, 0.0, 0.0, 0.0]),
            4,
            f"bodies.{name}.location.quaternion_wxyz",
        )
        if not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-8):
            raise ValueError(f"bodies.{name} quaternion must have unit norm.")

        body = RigidBody(
            name=str(name),
            parent=str(body_data.get("parent", "chassis")),
            position=_vector(location.get("xyz"), 3, f"bodies.{name}.location.xyz"),
            quaternion=quaternion,
            mass=mass,
            com=_vector(com_data.get("xyz"), 3, f"bodies.{name}.com.xyz"),
            inertia=_inertia6(inertia_data.get("matrix"), f"bodies.{name}.inertia.matrix"),
            geometry_type=str(geometry.get("type", "box")),
            geometry={
                str(key): float(value)
                for key, value in _require_mapping(
                    geometry.get("parameters", {}),
                    f"bodies.{name}.geometry.parameters",
                ).items()
            },
            mesh=_mesh_spec(visual.get("mesh"), f"bodies.{name}.visual.mesh"),
            mesh_scale=_vector(
                visual.get("mesh_scale", [1.0, 1.0, 1.0]),
                3,
                f"bodies.{name}.visual.mesh_scale",
            ),
            material=str(visual.get("material", "default")),
            color=_vector(
                visual.get("rgba", [0.8, 0.8, 0.8, 1.0]),
                4,
                f"bodies.{name}.visual.rgba",
            ),
        )
        body.validate()
        bodies[str(name)] = body
        metadata[str(name)] = {
            "source": str(body_data.get("source", "unspecified")),
            "confidence": str(body_data.get("confidence", "unspecified")),
            "notes": str(body_data.get("notes", "")),
            "location_frame": location_frame,
            "com_frame": com_frame,
            "inertia_frame": inertia_frame,
            "inertia_about": inertia_about,
        }

    valid_parents = {"chassis", "world", *bodies.keys()}
    for body in bodies.values():
        if body.parent not in valid_parents:
            raise ValueError(f"{body.name}: unknown parent '{body.parent}'.")
        if body.parent == body.name:
            raise ValueError(f"{body.name}: a body cannot be its own parent.")

    return LoadedRobotConfig(
        schema_version=schema_version,
        frame=frame,
        units=dict(units),
        dimensions=dimensions,
        bodies=bodies,
        body_metadata=metadata,
    )
