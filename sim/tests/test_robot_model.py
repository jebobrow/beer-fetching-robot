"""Checks for the four-body SolidWorks-derived robot model."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from config.robot import (
    ARM_COM_LOCAL,
    ARM_COM_X,
    ARM_COM_Z,
    ARM_INITIAL_ANGLE_DEG,
    ARM_JOINT_AXIS_LOCAL,
    ARM_MASS,
    ARM_PIVOT_X,
    ARM_PIVOT_Z,
    ARM_ZERO_QUATERNION_WXYZ,
    FRAME_MASS,
    ROBOT,
    TRACK_WIDTH,
    WHEEL_MASS,
)
from model.arm_kinematics import arm_gravity_hold_torque


EXPECTED_TOTAL_MASS = 10.2012924013


def test_four_cad_bodies_and_total_mass():
    assert ROBOT.names == ("frame", "left_wheel", "right_wheel", "arm")
    assert np.isclose(ROBOT.total_mass(), EXPECTED_TOTAL_MASS)
    assert np.isclose(ROBOT.total_mass(), FRAME_MASS + 2.0 * WHEEL_MASS + ARM_MASS)


def test_joint_centers_and_axis_convention():
    assert np.allclose(ROBOT.body("left_wheel").position, (0.0, TRACK_WIDTH / 2.0, 0.0))
    assert np.allclose(ROBOT.body("right_wheel").position, (0.0, -TRACK_WIDTH / 2.0, 0.0))
    assert np.allclose((ARM_PIVOT_X, ARM_PIVOT_Z), (-0.0036576, 0.537972))
    assert np.allclose(ARM_JOINT_AXIS_LOCAL, (0.0, -1.0, 0.0))
    assert np.allclose(ARM_ZERO_QUATERNION_WXYZ, (1.0, 0.0, 0.0, 0.0))
    assert np.isclose(ARM_INITIAL_ANGLE_DEG, 0.0)


def test_arm_zero_pose_is_the_exported_straight_down_home_pose():
    # The STL was exported in CS_ARM with the forearm already straight down.
    # Therefore the body frame is not rotated at q=0.
    expected = np.array(
        [ARM_PIVOT_X + ARM_COM_LOCAL[0], 0.0, ARM_PIVOT_Z + ARM_COM_LOCAL[2]]
    )
    actual = ROBOT.body_com_position("arm")
    assert np.allclose(actual, expected)
    assert np.isclose(ARM_COM_X, 0.0387604)
    assert np.isclose(ARM_COM_Z, 0.410718)
    assert ARM_COM_Z < ARM_PIVOT_Z


def test_cad_inertias_are_symmetric_positive_and_include_products():
    for name in ROBOT.names:
        inertia = ROBOT.inertia_tensor_at_com(name)
        assert np.allclose(inertia, inertia.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(inertia) > 0.0)
    assert not np.isclose(ROBOT.body("frame").inertia[4], 0.0)
    assert not np.isclose(ROBOT.body("arm").inertia[4], 0.0)


def test_combined_mass_properties_are_finite():
    com = ROBOT.center_of_mass()
    inertia_com = ROBOT.combined_inertia_about_system_com()
    inertia_axle = ROBOT.combined_inertia_about_point((0.0, 0.0, 0.0))
    assert np.all(np.isfinite(com))
    assert com[2] > 0.0
    assert np.allclose(inertia_com, inertia_com.T)
    assert np.allclose(inertia_axle, inertia_axle.T)
    assert np.all(np.diag(inertia_axle) > 0.0)


def test_arm_gravity_compensation_uses_cad_com_and_sign():
    torque_at_zero = arm_gravity_hold_torque(
        {
            "arm_mass": ARM_MASS,
            "arm_com_local": list(ARM_COM_LOCAL),
            "arm_zero_quaternion_wxyz": list(ARM_ZERO_QUATERNION_WXYZ),
            "arm_joint_axis_local": list(ARM_JOINT_AXIS_LOCAL),
        },
        0.0,
    )
    assert torque_at_zero > 0.0
    assert np.isclose(torque_at_zero, 0.4755, atol=0.002)


def test_cad_mesh_files_are_packaged_and_mujoco_compatible():
    root = Path(__file__).resolve().parents[1]
    names = ("frame.stl", "wheel.stl", "forearm_part1.stl", "forearm_part2.stl")
    for name in names:
        path = root / "model" / "meshes" / name
        assert path.is_file()
        assert path.stat().st_size > 1000
        with path.open("rb") as stream:
            stream.seek(80)
            triangle_count = struct.unpack("<I", stream.read(4))[0]
        assert 1 <= triangle_count <= 200_000
        assert path.stat().st_size == 84 + 50 * triangle_count

    assert ROBOT.body("arm").mesh_files == (
        "forearm_part1.stl",
        "forearm_part2.stl",
    )
