"""Authoritative CAD-derived robot configuration.

Base frame
----------
Origin: ``CS_BASE`` at the midpoint of the wheel axle.
Axes: +X forward, +Y left, +Z upward.

The frame, each wheel, and the complete moving forearm are the four physical
rigid bodies.  Motors, batteries, and other fixed hardware are already included
in the SolidWorks frame mass properties; the end hardware is already included
in the SolidWorks forearm mass properties.
"""

from __future__ import annotations

from math import radians
from pathlib import Path

import numpy as np

from config.rigid_body_loader import load_robot_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("rigid_bodies.json")
ROBOT_CONFIG = load_robot_config(CONFIG_PATH)
ROBOT_FRAME = ROBOT_CONFIG.frame
BODIES = dict(ROBOT_CONFIG.bodies)
ROBOT = ROBOT_CONFIG.robot_model
BODY_METADATA = ROBOT_CONFIG.body_metadata


def _dimension(name: str) -> float:
    try:
        return float(ROBOT_CONFIG.dimensions[name])
    except KeyError as exc:
        raise KeyError(f"Missing required dimension '{name}' in {CONFIG_PATH.name}.") from exc


WHEEL_RADIUS = _dimension("wheel_radius")
WHEEL_WIDTH = _dimension("wheel_width")  # calibrated collision-cylinder width
WHEEL_VISUAL_WIDTH = _dimension("wheel_visual_width")
TRACK_WIDTH = _dimension("track_width")
DRIVE_MOTOR_OUTPUT_ARMATURE = _dimension("drive_motor_output_armature")

FRAME_MASS = ROBOT.body("frame").mass
WHEEL_MASS = ROBOT.body("left_wheel").mass
WHEEL_IXX, WHEEL_IYY, WHEEL_IZZ = ROBOT.body("left_wheel").principal_inertia
ARM_MASS = ROBOT.body("arm").mass
ARM_PIVOT_X, ARM_PIVOT_Y, ARM_PIVOT_Z = ROBOT.body("arm").position
ARM_COM_LOCAL = tuple(ROBOT.body("arm").com)
ARM_ZERO_QUATERNION_WXYZ = tuple(ROBOT.body("arm").quaternion)
ARM_JOINT_AXIS_LOCAL = (
    ROBOT.body("arm").geometry["joint_axis_x"],
    ROBOT.body("arm").geometry["joint_axis_y"],
    ROBOT.body("arm").geometry["joint_axis_z"],
)
ARM_LOWER_LIMIT_DEG = ROBOT.body("arm").geometry["lower_limit_deg"]
ARM_UPPER_LIMIT_DEG = ROBOT.body("arm").geometry["upper_limit_deg"]
ARM_INITIAL_ANGLE_DEG = ROBOT.body("arm").geometry["initial_angle_deg"]
ARM_INITIAL_ANGLE_RAD = radians(ARM_INITIAL_ANGLE_DEG)

# Zero-pose global locations, useful for summaries and tests.
ARM_COM_X, ARM_COM_Y, ARM_COM_Z = ROBOT.body_com_position("arm")
FRAME_COM_X, FRAME_COM_Y, FRAME_COM_Z = ROBOT.body_com_position("frame")

# Non-wheel rigid body used by the WIP linearization.
BALANCING_BODY_NAMES = ("frame", "arm")
BALANCING_BODY_MASS = ROBOT.total_mass(BALANCING_BODY_NAMES)
BALANCING_BODY_COM = ROBOT.center_of_mass(BALANCING_BODY_NAMES)
BALANCING_BODY_INERTIA_AXLE = ROBOT.combined_inertia_about_point(
    (0.0, 0.0, 0.0), BALANCING_BODY_NAMES
)
WHEEL_AXIAL_INERTIA_TOTAL = (
    ROBOT.inertia_tensor_at_com("left_wheel")[1, 1]
    + ROBOT.inertia_tensor_at_com("right_wheel")[1, 1]
)

# Hardware and contact settings intentionally remain outside SolidWorks reports.
MAX_WHEEL_TORQUE = 14.0
MAX_ARM_TORQUE = 200.0
TIRE_STIFFNESS = 17500.0
TIRE_DAMPING = 370.0
TIRE_MAX_DEFORMATION = 0.0127
USE_MESHES = True
MESH_DIRECTORY = (PROJECT_ROOT / "model" / "meshes").as_posix()

# Compatibility dimensions used only for rough fallback geometry or plotting.
FRAME_WIDTH = 0.2207879067
FRAME_DEPTH = 0.1653540039
FRAME_HEIGHT = 0.5913392792
ARM_LENGTH = 0.4136480713
ARM_RADIUS = 0.0254

ROBOT_PARAMS = {
    "wheel_radius": WHEEL_RADIUS,
    "wheel_width": WHEEL_WIDTH,
    "wheel_visual_width": WHEEL_VISUAL_WIDTH,
    "track_width": TRACK_WIDTH,
    "wheel_mass": WHEEL_MASS,
    "wheel_axial_inertia_total": WHEEL_AXIAL_INERTIA_TOTAL,
    "frame_mass": FRAME_MASS,
    "arm_mass": ARM_MASS,
    "body_mass": BALANCING_BODY_MASS,
    "body_com_x": float(BALANCING_BODY_COM[0]),
    "body_com_y": float(BALANCING_BODY_COM[1]),
    "body_com_z": float(BALANCING_BODY_COM[2]),
    "body_pitch_inertia_axle": float(BALANCING_BODY_INERTIA_AXLE[1, 1]),
    "arm_pivot": [ARM_PIVOT_X, ARM_PIVOT_Y, ARM_PIVOT_Z],
    "arm_com_local": list(ARM_COM_LOCAL),
    "arm_zero_quaternion_wxyz": list(ARM_ZERO_QUATERNION_WXYZ),
    "arm_joint_axis_local": list(ARM_JOINT_AXIS_LOCAL),
    "arm_lower_limit_deg": ARM_LOWER_LIMIT_DEG,
    "arm_upper_limit_deg": ARM_UPPER_LIMIT_DEG,
    "arm_initial_angle_deg": ARM_INITIAL_ANGLE_DEG,
    # Retained for older code paths; the forearm report already includes all end hardware.
    "arm_length": ARM_LENGTH,
    "max_wheel_torque": MAX_WHEEL_TORQUE,
    "max_arm_torque": MAX_ARM_TORQUE,
    "tire_stiffness": TIRE_STIFFNESS,
    "tire_damping": TIRE_DAMPING,
    "tire_max_defl": TIRE_MAX_DEFORMATION,
    "use_meshes": USE_MESHES,
    "mesh_dir": MESH_DIRECTORY,
}


def total_mass(robot_model=ROBOT) -> float:
    return robot_model.total_mass()


def print_summary() -> None:
    print(ROBOT.summary())
    print(f"Wheel-center track: {TRACK_WIDTH:.6f} m")
    print(f"Arm zero angle: {ARM_INITIAL_ANGLE_DEG:.3f} deg")
    print(f"Arm joint axis (local): {np.asarray(ARM_JOINT_AXIS_LOCAL)}")
