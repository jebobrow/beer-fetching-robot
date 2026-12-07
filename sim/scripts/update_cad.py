"""One-command SolidWorks-to-iLQR CAD update.

Ordinary workflow
-----------------
Overwrite the six files in ``CAD_UPDATE`` and run::

    python -m scripts.update_cad

The script:

* parses all SolidWorks mass-property reports and converts them to SI;
* validates the expected SolidWorks coordinate-system names;
* copies or splits binary STL files to satisfy MuJoCo's face limit;
* updates ``config/rigid_bodies.json`` automatically;
* regenerates ``cad/cad_geometry.json`` from ``cad/CAD_SETTINGS.json``;
* updates fallback bounding boxes from the CAD meshes;
* creates a ZIP backup before changing the working model;
* runs the CAD audit and MuJoCo builder check in fresh Python processes.

Only ``cad/CAD_SETTINGS.json`` needs manual editing when joint locations,
joint axes, arm limits, or effective tire-contact dimensions change.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Iterable
import zipfile

import numpy as np

from config.solidworks_mass_properties import parse_solidworks_mass_properties


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DROP_FOLDER = PROJECT_ROOT / "CAD_UPDATE"
SETTINGS_PATH = PROJECT_ROOT / "cad" / "CAD_SETTINGS.json"
RIGID_BODIES_PATH = PROJECT_ROOT / "config" / "rigid_bodies.json"
CAD_GEOMETRY_PATH = PROJECT_ROOT / "cad" / "cad_geometry.json"
REPORT_DIRECTORY = PROJECT_ROOT / "cad" / "solidworks"
MESH_DIRECTORY = PROJECT_ROOT / "model" / "meshes"
BACKUP_DIRECTORY = PROJECT_ROOT / "cad" / "backups"

REPORT_SPECS = {
    "frame": ("Frame_mass.txt",),
    "wheel": ("Wheel_mass.txt",),
    "arm": ("Forearm_mass.txt", "Forarm_mass.txt"),
}
MESH_SPECS = {
    "frame": ("Frame.STL", "frame.stl"),
    "wheel": ("Wheel.STL", "wheel.stl"),
    "arm": ("Forearm.STL", "Forarm.STL", "forearm.stl", "forarm.stl"),
}
STANDARD_REPORT_NAMES = {
    "frame": "Frame_mass.txt",
    "wheel": "Wheel_mass.txt",
    "arm": "Forearm_mass.txt",
}
STANDARD_MESH_BASES = {
    "frame": "frame",
    "wheel": "wheel",
    "arm": "forearm",
}

INCH_TO_M = 0.0254
MILLIMETER_TO_M = 0.001


class UpdateError(RuntimeError):
    """Raised for an invalid CAD update package."""


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise UpdateError(f"Required file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise UpdateError(
            f"Invalid JSON in {path}: line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc


def _find_case_insensitive(folder: Path, aliases: Iterable[str], label: str) -> Path:
    if not folder.is_dir():
        raise UpdateError(f"CAD drop folder does not exist: {folder}")
    files = {path.name.casefold(): path for path in folder.iterdir() if path.is_file()}
    for alias in aliases:
        match = files.get(alias.casefold())
        if match is not None:
            return match
    expected = ", ".join(aliases)
    raise UpdateError(f"Missing {label} in {folder}. Expected one of: {expected}")


def _length_factor(unit: str) -> float:
    normalized = unit.strip().casefold()
    factors = {
        "inch": INCH_TO_M,
        "inches": INCH_TO_M,
        "in": INCH_TO_M,
        "millimeter": MILLIMETER_TO_M,
        "millimeters": MILLIMETER_TO_M,
        "mm": MILLIMETER_TO_M,
        "meter": 1.0,
        "meters": 1.0,
        "m": 1.0,
    }
    try:
        return factors[normalized]
    except KeyError as exc:
        raise UpdateError(f"Unsupported CAD_SETTINGS length_unit: {unit!r}") from exc


def _vector3(value, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise UpdateError(f"{label} must be exactly three finite numbers.")
    return array


def _vector4(value, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (4,) or not np.all(np.isfinite(array)):
        raise UpdateError(f"{label} must be exactly four finite numbers.")
    if not np.isclose(np.linalg.norm(array), 1.0, atol=1e-9):
        raise UpdateError(f"{label} must be a unit quaternion.")
    return array


def _load_settings() -> dict:
    settings = _load_json(SETTINGS_PATH)
    if int(settings.get("schema_version", 0)) != 1:
        raise UpdateError("cad/CAD_SETTINGS.json must have schema_version 1.")

    factor = _length_factor(str(settings.get("length_unit", "")))
    centers_raw = settings.get("joint_centers", {})
    centers_m = {
        name: _vector3(centers_raw.get(name), f"joint_centers.{name}") * factor
        for name in ("left_wheel", "right_wheel", "arm")
    }

    axes_raw = settings.get("joint_axes", {})
    axes = {
        name: _vector3(axes_raw.get(name), f"joint_axes.{name}")
        for name in ("left_wheel", "right_wheel", "arm")
    }
    for name, axis in axes.items():
        norm = np.linalg.norm(axis)
        if norm <= 0.0:
            raise UpdateError(f"joint_axes.{name} must be nonzero.")
        axes[name] = axis / norm

    if not np.allclose(axes["left_wheel"], (0.0, 1.0, 0.0), atol=1e-12):
        raise UpdateError("This model currently requires left_wheel axis [0, 1, 0].")
    if not np.allclose(axes["right_wheel"], (0.0, 1.0, 0.0), atol=1e-12):
        raise UpdateError("This model currently requires right_wheel axis [0, 1, 0].")

    arm = settings.get("arm", {})
    arm_quaternion = _vector4(
        arm.get("zero_pose_quaternion_wxyz"),
        "arm.zero_pose_quaternion_wxyz",
    )
    lower = float(arm.get("lower_limit_deg"))
    upper = float(arm.get("upper_limit_deg"))
    initial = float(arm.get("initial_angle_deg"))
    if not all(np.isfinite((lower, upper, initial))):
        raise UpdateError("Arm angles must be finite.")
    if not lower < upper:
        raise UpdateError("arm.lower_limit_deg must be less than upper_limit_deg.")
    if not lower <= initial <= upper:
        raise UpdateError("arm.initial_angle_deg must lie inside the joint limits.")

    wheel_contact = settings.get("wheel_contact", {})
    wheel_radius_m = float(wheel_contact.get("radius")) * factor
    wheel_width_m = float(wheel_contact.get("width")) * factor
    if not (np.isfinite(wheel_radius_m) and wheel_radius_m > 0.0):
        raise UpdateError("wheel_contact.radius must be finite and positive.")
    if not (np.isfinite(wheel_width_m) and wheel_width_m > 0.0):
        raise UpdateError("wheel_contact.width must be finite and positive.")

    mesh = settings.get("mesh", {})
    source_unit = str(mesh.get("source_unit", "millimeter")).casefold()
    if source_unit not in {"millimeter", "millimeters", "mm"}:
        raise UpdateError("The current STL updater expects millimeter STL coordinates.")
    mesh_scale = float(mesh.get("scale_to_meter", MILLIMETER_TO_M))
    if not np.isclose(mesh_scale, MILLIMETER_TO_M, atol=0.0, rtol=1e-12):
        raise UpdateError("mesh.scale_to_meter must be 0.001 for millimeter STL files.")
    maximum_faces = int(mesh.get("maximum_faces_per_file", 200_000))
    if not 1 <= maximum_faces <= 200_000:
        raise UpdateError("mesh.maximum_faces_per_file must be between 1 and 200000.")

    return {
        "raw": settings,
        "length_factor": factor,
        "centers_m": centers_m,
        "axes": axes,
        "arm_quaternion": arm_quaternion,
        "arm_limits": (lower, upper),
        "arm_initial": initial,
        "wheel_radius_m": wheel_radius_m,
        "wheel_width_m": wheel_width_m,
        "mesh_scale": mesh_scale,
        "maximum_faces": maximum_faces,
        "expected_coordinate_systems": settings.get("expected_coordinate_systems", {}),
    }


def _binary_stl(path: Path) -> tuple[int, bytes, bytes, np.ndarray, np.ndarray]:
    """Return count, header, triangle bytes, and bounds for an exact binary STL."""

    raw = path.read_bytes()
    if len(raw) < 84:
        raise UpdateError(f"STL is too short to be a binary STL: {path}")
    count = struct.unpack_from("<I", raw, 80)[0]
    expected = 84 + 50 * count
    if count < 1 or len(raw) != expected:
        raise UpdateError(
            f"{path.name} is not an exact binary STL. In SolidWorks choose binary STL; "
            "ASCII STL is not accepted by this updater."
        )

    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    records = np.frombuffer(raw, dtype=dtype, count=count, offset=84)
    vertices = np.asarray(records["vertices"], dtype=float).reshape(-1, 3)
    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    return count, raw[:80], raw[84:], minimum, maximum


def _write_binary_stl(path: Path, header: bytes, triangle_bytes: bytes, count: int) -> None:
    clean_header = bytearray(80)
    label = f"iLQR CAD updater: {path.name}".encode("ascii", errors="replace")[:80]
    clean_header[: len(label)] = label
    path.write_bytes(bytes(clean_header) + struct.pack("<I", count) + triangle_bytes)


def _stage_mesh(
    source: Path,
    body_name: str,
    stage_directory: Path,
    maximum_faces: int,
) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    count, header, records, minimum, maximum = _binary_stl(source)
    base = STANDARD_MESH_BASES[body_name]
    filenames: list[str] = []

    if count <= maximum_faces:
        filename = f"{base}.stl"
        _write_binary_stl(stage_directory / filename, header, records, count)
        filenames.append(filename)
    else:
        part_count = (count + maximum_faces - 1) // maximum_faces
        for part_index in range(part_count):
            start = part_index * maximum_faces
            end = min(count, (part_index + 1) * maximum_faces)
            filename = f"{base}_part{part_index + 1}.stl"
            triangle_bytes = records[start * 50 : end * 50]
            _write_binary_stl(
                stage_directory / filename,
                header,
                triangle_bytes,
                end - start,
            )
            filenames.append(filename)

    return filenames, minimum, maximum, count


def _matrix_list(matrix: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in np.asarray(matrix, dtype=float)]


def _update_box_geometry(body: dict, minimum_m: np.ndarray, maximum_m: np.ndarray) -> None:
    center = 0.5 * (minimum_m + maximum_m)
    half_size = 0.5 * (maximum_m - minimum_m)
    parameters = body.setdefault("geometry", {}).setdefault("parameters", {})
    parameters.update(
        {
            "half_size_x": float(half_size[0]),
            "half_size_y": float(half_size[1]),
            "half_size_z": float(half_size[2]),
            "center_x": float(center[0]),
            "center_y": float(center[1]),
            "center_z": float(center[2]),
        }
    )


def _update_mass_body(body: dict, report, source_name: str) -> None:
    body["mass"] = float(report.mass_kg)
    body.setdefault("com", {})["xyz"] = [float(value) for value in report.com_m]
    body.setdefault("inertia", {})["matrix"] = _matrix_list(report.inertia_kg_m2)
    body["source"] = f"SolidWorks Mass Properties: cad/solidworks/{source_name}"
    body["confidence"] = "CAD-derived"


def _mesh_json_value(filenames: list[str]):
    return filenames[0] if len(filenames) == 1 else filenames


def _build_updated_documents(
    settings: dict,
    reports: dict,
    staged_meshes: dict,
    bounds_mm: dict,
) -> tuple[dict, dict]:
    rigid = _load_json(RIGID_BODIES_PATH)
    bodies = rigid["bodies"]

    _update_mass_body(bodies["frame"], reports["frame"], STANDARD_REPORT_NAMES["frame"])
    _update_mass_body(bodies["left_wheel"], reports["wheel"], STANDARD_REPORT_NAMES["wheel"])
    _update_mass_body(bodies["right_wheel"], reports["wheel"], STANDARD_REPORT_NAMES["wheel"])
    _update_mass_body(bodies["arm"], reports["arm"], STANDARD_REPORT_NAMES["arm"])

    for name in ("left_wheel", "right_wheel", "arm"):
        bodies[name]["location"]["xyz"] = [
            float(value) for value in settings["centers_m"][name]
        ]
    bodies["arm"]["location"]["quaternion_wxyz"] = [
        float(value) for value in settings["arm_quaternion"]
    ]

    mesh_scale_vector = [settings["mesh_scale"]] * 3
    bodies["frame"]["visual"]["mesh"] = _mesh_json_value(staged_meshes["frame"])
    bodies["left_wheel"]["visual"]["mesh"] = _mesh_json_value(staged_meshes["wheel"])
    bodies["right_wheel"]["visual"]["mesh"] = _mesh_json_value(staged_meshes["wheel"])
    bodies["arm"]["visual"]["mesh"] = _mesh_json_value(staged_meshes["arm"])
    for name in ("frame", "left_wheel", "right_wheel", "arm"):
        bodies[name]["visual"]["mesh_scale"] = mesh_scale_vector

    frame_min, frame_max = bounds_mm["frame"]
    arm_min, arm_max = bounds_mm["arm"]
    _update_box_geometry(
        bodies["frame"], frame_min * settings["mesh_scale"], frame_max * settings["mesh_scale"]
    )
    _update_box_geometry(
        bodies["arm"], arm_min * settings["mesh_scale"], arm_max * settings["mesh_scale"]
    )

    wheel_parameters = {
        "radius": settings["wheel_radius_m"],
        "width": settings["wheel_width_m"],
    }
    bodies["left_wheel"]["geometry"]["parameters"].update(wheel_parameters)
    bodies["right_wheel"]["geometry"]["parameters"].update(wheel_parameters)

    arm_parameters = bodies["arm"]["geometry"]["parameters"]
    arm_parameters.update(
        {
            "joint_axis_x": float(settings["axes"]["arm"][0]),
            "joint_axis_y": float(settings["axes"]["arm"][1]),
            "joint_axis_z": float(settings["axes"]["arm"][2]),
            "lower_limit_deg": float(settings["arm_limits"][0]),
            "upper_limit_deg": float(settings["arm_limits"][1]),
            "initial_angle_deg": float(settings["arm_initial"]),
        }
    )

    left = settings["centers_m"]["left_wheel"]
    right = settings["centers_m"]["right_wheel"]
    wheel_min, wheel_max = bounds_mm["wheel"]
    visual_width = float((wheel_max[1] - wheel_min[1]) * settings["mesh_scale"])
    dimensions = rigid["dimensions"]
    dimensions.update(
        {
            "wheel_radius": float(settings["wheel_radius_m"]),
            "wheel_width": float(settings["wheel_width_m"]),
            "wheel_visual_width": visual_width,
            "track_width": float(np.linalg.norm(left - right)),
            "mesh_scale": float(settings["mesh_scale"]),
        }
    )

    raw_settings = settings["raw"]
    unit = str(raw_settings["length_unit"])
    center_values = raw_settings["joint_centers"]
    geometry = {
        "schema_version": 1,
        "base_frame": {
            "name": "CS_BASE",
            "x": "forward",
            "y": "left",
            "z": "up",
        },
        "mesh_units": "millimeter",
        "mesh_scale_to_meters": mesh_scale_vector,
        "joint_centers_relative_to_CS_BASE": {
            name: {
                unit: [float(value) for value in center_values[name]],
                "meters": [float(value) for value in settings["centers_m"][name]],
            }
            for name in ("left_wheel", "right_wheel", "arm")
        },
        "joint_axes": {
            "left_wheel": {"base_xyz": [float(v) for v in settings["axes"]["left_wheel"]]},
            "right_wheel": {"base_xyz": [float(v) for v in settings["axes"]["right_wheel"]]},
            "arm": {"body_local_xyz": [float(v) for v in settings["axes"]["arm"]]},
        },
        "arm_zero_pose": {
            "body_quaternion_wxyz": [float(v) for v in settings["arm_quaternion"]],
            "limits_deg": [float(v) for v in settings["arm_limits"]],
            "initial_deg": float(settings["arm_initial"]),
            "note": (
                "The CS_ARM-exported mesh is already in the SolidWorks zero pose. "
                "Positive q follows the configured local joint axis."
            ),
        },
        "contact_geometry": {
            "wheel_radius_m": float(settings["wheel_radius_m"]),
            "wheel_contact_width_m": float(settings["wheel_width_m"]),
            "note": (
                "These are effective MuJoCo tire-contact dimensions. The CAD wheel "
                "mesh remains visual geometry."
            ),
        },
    }
    return rigid, geometry


def _validate_coordinate_systems(reports: dict, settings: dict) -> None:
    expected = settings["expected_coordinate_systems"]
    keys = {"frame": "frame", "wheel": "wheel", "arm": "arm"}
    for report_key, expected_key in keys.items():
        expected_name = str(expected.get(expected_key, "")).strip()
        if expected_name and reports[report_key].coordinate_system.casefold() != expected_name.casefold():
            raise UpdateError(
                f"{reports[report_key].source_path.name} uses coordinate system "
                f"{reports[report_key].coordinate_system!r}; expected {expected_name!r}."
            )


def _warn_mesh_origins(bounds_mm: dict) -> None:
    wheel_min, wheel_max = bounds_mm["wheel"]
    wheel_center = 0.5 * (wheel_min + wheel_max)
    if np.linalg.norm(wheel_center) > 0.5:
        raise UpdateError(
            "Wheel STL is not centered at CS_Wheel. Its bounding-box center is "
            f"{wheel_center} mm. Re-export with output coordinate system CS_Wheel and "
            "enable 'Do not translate output data to positive space'."
        )

    for name in ("frame", "arm"):
        minimum, maximum = bounds_mm[name]
        if np.all(minimum >= -1e-5):
            print(
                f"WARNING: {name} STL has no negative coordinates. Confirm that "
                "'Do not translate output data to positive space' was enabled."
            )
        if not np.all(maximum > minimum):
            raise UpdateError(f"{name} STL has a degenerate bounding box.")


def _backup_current_model() -> Path:
    BACKUP_DIRECTORY.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP_DIRECTORY / f"cad_model_before_{stamp}.zip"
    included: list[Path] = [RIGID_BODIES_PATH, CAD_GEOMETRY_PATH]
    included.extend(path for path in REPORT_DIRECTORY.glob("*.txt") if path.is_file())
    included.extend(path for path in MESH_DIRECTORY.glob("*.stl") if path.is_file())
    with zipfile.ZipFile(backup, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in included:
            if path.is_file():
                archive.write(path, path.relative_to(PROJECT_ROOT))
    return backup


def _restore_backup(backup: Path) -> None:
    for path in REPORT_DIRECTORY.glob("*.txt"):
        path.unlink(missing_ok=True)
    for path in MESH_DIRECTORY.glob("*.stl"):
        path.unlink(missing_ok=True)
    RIGID_BODIES_PATH.unlink(missing_ok=True)
    CAD_GEOMETRY_PATH.unlink(missing_ok=True)
    with zipfile.ZipFile(backup, "r") as archive:
        archive.extractall(PROJECT_ROOT)


def _write_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _apply_stage(stage: Path, rigid: dict, geometry: dict, reports_source: dict) -> None:
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    MESH_DIRECTORY.mkdir(parents=True, exist_ok=True)

    for old in MESH_DIRECTORY.glob("*.stl"):
        old.unlink()
    for staged in stage.glob("*.stl"):
        shutil.copy2(staged, MESH_DIRECTORY / staged.name)

    for key, source in reports_source.items():
        shutil.copy2(source, REPORT_DIRECTORY / STANDARD_REPORT_NAMES[key])

    _write_json(RIGID_BODIES_PATH, rigid)
    _write_json(CAD_GEOMETRY_PATH, geometry)


def _run(command: list[str]) -> None:
    print("\n> " + " ".join(command))
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if result.returncode != 0:
        raise UpdateError(f"Validation command failed with exit code {result.returncode}.")


def _invalidate_saved_trajectories(stamp: str) -> list[Path]:
    moved: list[Path] = []
    destination = BACKUP_DIRECTORY / f"stale_trajectories_{stamp}"
    for path in (
        PROJECT_ROOT / "viz" / "lift_with_turn_nominal_2lb.npz",
        PROJECT_ROOT / "viz" / "move_forward_nominal_2lb.npz",
    ):
        if path.is_file():
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / path.name
            shutil.move(str(path), str(target))
            moved.append(target)
    return moved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Run the audit and builder check but skip pytest.",
    )
    parser.add_argument(
        "--skip-builder",
        action="store_true",
        help="Skip MuJoCo XML compilation (useful on a machine without MuJoCo).",
    )
    args = parser.parse_args()

    settings = _load_settings()
    report_sources = {
        key: _find_case_insensitive(DROP_FOLDER, aliases, f"{key} mass report")
        for key, aliases in REPORT_SPECS.items()
    }
    mesh_sources = {
        key: _find_case_insensitive(DROP_FOLDER, aliases, f"{key} STL")
        for key, aliases in MESH_SPECS.items()
    }

    reports = {
        key: parse_solidworks_mass_properties(path)
        for key, path in report_sources.items()
    }
    _validate_coordinate_systems(reports, settings)

    with tempfile.TemporaryDirectory(prefix="ilqr_cad_stage_") as temp_name:
        stage = Path(temp_name)
        staged_meshes: dict[str, list[str]] = {}
        bounds_mm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        triangle_counts: dict[str, int] = {}
        for key, source in mesh_sources.items():
            filenames, minimum, maximum, count = _stage_mesh(
                source,
                key,
                stage,
                settings["maximum_faces"],
            )
            staged_meshes[key] = filenames
            bounds_mm[key] = (minimum, maximum)
            triangle_counts[key] = count

        _warn_mesh_origins(bounds_mm)
        rigid, geometry = _build_updated_documents(
            settings,
            reports,
            staged_meshes,
            bounds_mm,
        )

        backup = _backup_current_model()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            _apply_stage(stage, rigid, geometry, report_sources)
            _run([sys.executable, "-m", "scripts.audit_cad_model"])
            if not args.skip_builder:
                _run([sys.executable, "-m", "scripts.builder_only"])
            if not args.skip_tests:
                _run([sys.executable, "-m", "pytest", "-q"])
        except Exception:
            print(f"\nUpdate failed. Restoring backup: {backup}")
            _restore_backup(backup)
            raise

    stale = _invalidate_saved_trajectories(stamp)

    total_mass = reports["frame"].mass_kg + 2.0 * reports["wheel"].mass_kg + reports["arm"].mass_kg
    print("\nCAD update complete")
    print("-------------------")
    print(f"Backup: {backup}")
    print(f"Frame mass:   {reports['frame'].mass_kg:.9f} kg")
    print(f"Wheel mass:   {reports['wheel'].mass_kg:.9f} kg each")
    print(f"Forearm mass: {reports['arm'].mass_kg:.9f} kg")
    print(f"Total mass:   {total_mass:.9f} kg")
    for name in ("frame", "wheel", "arm"):
        print(
            f"{name.capitalize():8s} mesh: {triangle_counts[name]} triangles -> "
            + ", ".join(staged_meshes[name])
        )
    if stale:
        print("Saved trajectories were moved aside because the physical model changed:")
        for path in stale:
            print(f"  {path}")
        print("Regenerate them with:")
        print("  python -m scripts.lift_with_turn")
        print("  python -m scripts.move_forward")


if __name__ == "__main__":
    try:
        main()
    except (UpdateError, ValueError, OSError) as exc:
        print(f"\nCAD UPDATE ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
