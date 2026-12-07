"""Tests for the JSON rigid-body configuration and frame convention."""

from pathlib import Path

import numpy as np

from config.rigid_body_loader import load_robot_config


EXPECTED_TOTAL_MASS = 10.2012924013


def test_json_robot_configuration_loads():
    path = Path(__file__).parents[1] / "config" / "rigid_bodies.json"
    config = load_robot_config(path)
    assert config.schema_version == 1
    assert config.frame.name == "base"
    assert config.frame.x_axis == "forward"
    assert config.frame.y_axis == "left"
    assert config.frame.z_axis == "up"
    assert "axle" in config.frame.origin.lower()
    assert "not on the ground" in config.frame.origin.lower()
    assert np.isclose(config.robot_model.total_mass(), EXPECTED_TOTAL_MASS)
    assert set(config.robot_model.names) == {"frame", "left_wheel", "right_wheel", "arm"}


def test_left_right_follow_positive_y_left_convention():
    path = Path(__file__).parents[1] / "config" / "rigid_bodies.json"
    robot = load_robot_config(path).robot_model
    assert robot.body("left_wheel").position[1] > 0.0
    assert robot.body("right_wheel").position[1] < 0.0
    assert np.isclose(robot.body("left_wheel").position[1], 0.1397)
    assert np.isclose(robot.body("right_wheel").position[1], -0.1397)


def test_mesh_scale_converts_solidworks_millimeters_to_meters():
    path = Path(__file__).parents[1] / "config" / "rigid_bodies.json"
    robot = load_robot_config(path).robot_model
    for name in robot.names:
        assert np.allclose(robot.body(name).mesh_scale, (0.001, 0.001, 0.001))


def test_loader_accepts_split_visual_meshes():
    path = Path(__file__).parents[1] / "config" / "rigid_bodies.json"
    robot = load_robot_config(path).robot_model
    assert robot.body("arm").mesh_files == (
        "forearm_part1.stl",
        "forearm_part2.stl",
    )
