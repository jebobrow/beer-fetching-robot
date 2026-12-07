"""Audit the packaged CAD reports, meshes, and simulation configuration.

Run from the project root:

    python -m scripts.audit_cad_model
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np

from config.robot import PROJECT_ROOT, ROBOT
from config.solidworks_mass_properties import parse_solidworks_mass_properties


REPORTS = {
    "frame": PROJECT_ROOT / "cad" / "solidworks" / "Frame_mass.txt",
    "left_wheel": PROJECT_ROOT / "cad" / "solidworks" / "Wheel_mass.txt",
    "arm": PROJECT_ROOT / "cad" / "solidworks" / "Forearm_mass.txt",
}
MUJOCO_MAX_STL_FACES = 200_000


def configured_mesh_paths(body_name: str) -> tuple[Path, ...]:
    """Return the mesh files currently declared for one rigid body."""

    body = ROBOT.body(body_name)
    return tuple(PROJECT_ROOT / "model" / "meshes" / name for name in body.mesh_files)


def binary_stl_info(path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    """Return triangle count and bounds from one exact binary STL."""

    file_size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(80)
        count_bytes = handle.read(4)
        if len(header) != 80 or len(count_bytes) != 4:
            raise ValueError(f"Invalid binary STL: {path}")
        triangle_count = struct.unpack("<I", count_bytes)[0]
        expected_size = 84 + 50 * triangle_count
        if file_size != expected_size:
            raise ValueError(
                f"Invalid binary STL size for {path}: expected {expected_size}, got {file_size}"
            )
        if not 1 <= triangle_count <= MUJOCO_MAX_STL_FACES:
            raise ValueError(
                f"{path} has {triangle_count} triangles; MuJoCo accepts at most "
                f"{MUJOCO_MAX_STL_FACES} per STL mesh."
            )

        minimum = np.full(3, np.inf)
        maximum = np.full(3, -np.inf)
        for _ in range(triangle_count):
            record = handle.read(50)
            if len(record) != 50:
                raise ValueError(f"Truncated binary STL: {path}")
            values = struct.unpack("<12fH", record)
            vertices = np.asarray(values[3:12], dtype=float).reshape(3, 3)
            minimum = np.minimum(minimum, vertices.min(axis=0))
            maximum = np.maximum(maximum, vertices.max(axis=0))

        if handle.read(1):
            raise ValueError(f"Unexpected trailing bytes in binary STL: {path}")

    return triangle_count, minimum, maximum


def main() -> None:
    print("CAD mass-property audit")
    print("-----------------------")
    mapping = {"frame": "frame", "left_wheel": "left_wheel", "arm": "arm"}
    for report_name, body_name in mapping.items():
        report = parse_solidworks_mass_properties(REPORTS[report_name])
        body = ROBOT.body(body_name)
        configured_matrix = ROBOT._local_inertia_matrix(body)  # local SW coordinate system
        print(f"{body_name}:")
        print(f"  mass report/config: {report.mass_kg:.9f} / {body.mass:.9f} kg")
        print(f"  COM report/config:  {np.asarray(report.com_m)} / {np.asarray(body.com)} m")
        print(
            "  max inertia difference: "
            f"{np.max(np.abs(report.inertia_kg_m2 - configured_matrix)):.3e} kg*m^2"
        )
        if not np.isclose(report.mass_kg, body.mass, atol=1e-12):
            raise RuntimeError(f"Mass mismatch for {body_name}")
        if not np.allclose(report.com_m, body.com, atol=1e-12):
            raise RuntimeError(f"COM mismatch for {body_name}")
        if not np.allclose(report.inertia_kg_m2, configured_matrix, atol=1e-12):
            raise RuntimeError(f"Inertia mismatch for {body_name}")

    geometry = json.loads((PROJECT_ROOT / "cad" / "cad_geometry.json").read_text())
    settings = json.loads((PROJECT_ROOT / "cad" / "CAD_SETTINGS.json").read_text())
    arm_zero = geometry["arm_zero_pose"]
    expected_quaternion = settings["arm"]["zero_pose_quaternion_wxyz"]
    expected_limits = [
        settings["arm"]["lower_limit_deg"],
        settings["arm"]["upper_limit_deg"],
    ]
    if not np.allclose(arm_zero["body_quaternion_wxyz"], expected_quaternion):
        raise RuntimeError("Arm zero-pose quaternion does not match CAD_SETTINGS.json")
    if not np.allclose(arm_zero["limits_deg"], expected_limits):
        raise RuntimeError("Arm limits do not match CAD_SETTINGS.json")
    arm_body = ROBOT.body("arm")
    arm_com_base = ROBOT.body_com_position("arm")
    if not arm_com_base[2] < arm_body.position[2]:
        raise RuntimeError("At q=0 the forearm COM must be below the hinge")
    print("\nArm zero pose:")
    print("  q=0: straight down")
    print(f"  body quaternion: {arm_zero['body_quaternion_wxyz']}")
    print(f"  joint limits: {arm_zero['limits_deg']} deg")
    print(f"  arm COM in base: {arm_com_base} m")

    print("\nJoint centers relative to CS_BASE:")
    for name, data in geometry["joint_centers_relative_to_CS_BASE"].items():
        print(f"  {name:12s}: {data['meters']} m")

    mesh_scale = float(geometry["mesh_scale_to_meters"][0])
    print(f"\nMesh audit after {mesh_scale:g} scale:")
    mesh_bodies = ("frame", "left_wheel", "arm")
    for name in mesh_bodies:
        paths = configured_mesh_paths(name)
        if not paths:
            raise RuntimeError(f"No visual mesh is configured for {name}")
        combined_min = np.full(3, np.inf)
        combined_max = np.full(3, -np.inf)
        total_triangles = 0
        for path in paths:
            triangle_count, minimum_mm, maximum_mm = binary_stl_info(path)
            total_triangles += triangle_count
            combined_min = np.minimum(combined_min, minimum_mm)
            combined_max = np.maximum(combined_max, maximum_mm)
            print(f"  {path.name:20s}: {triangle_count:6d} triangles")
        print(
            f"  {name:20s}: total={total_triangles:6d}, "
            f"min={combined_min * mesh_scale}, max={combined_max * mesh_scale} m"
        )

    print(f"\nTotal robot mass: {ROBOT.total_mass():.9f} kg")
    print("Audit passed.")


if __name__ == "__main__":
    main()
