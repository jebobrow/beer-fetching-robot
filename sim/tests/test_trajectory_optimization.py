"""Pure numerical checks for the controller-seeded trajectory utilities."""

import numpy as np

from optimization.nominal_trajectory import (
    _pitch_from_qpos,
    _yaw_from_qpos,
    _yaw_pitch_quaternion,
    minimum_jerk_profile,
)


def test_minimum_jerk_has_initial_hold_zero_endpoint_velocity_and_final_hold():
    time = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0])
    progress, rate = minimum_jerk_profile(
        time,
        pre_hold_time=1.0,
        move_time=2.0,
    )

    assert np.isclose(progress[0], 0.0)
    assert np.isclose(progress[1], 0.0)
    assert np.isclose(progress[2], 0.0)
    assert np.isclose(rate[0], 0.0)
    assert np.isclose(rate[2], 0.0)
    assert np.isclose(progress[4], 1.0)
    assert np.isclose(rate[4], 0.0)
    assert np.isclose(progress[5], 1.0)
    assert np.isclose(rate[5], 0.0)
    assert np.all(np.diff(progress) >= 0.0)


def test_minimum_jerk_rejects_invalid_times():
    with np.testing.assert_raises(ValueError):
        minimum_jerk_profile(
            np.array([0.0, 1.0]),
            pre_hold_time=0.0,
            move_time=0.0,
        )
    with np.testing.assert_raises(ValueError):
        minimum_jerk_profile(
            np.array([0.0, 1.0]),
            pre_hold_time=-1.0,
            move_time=1.0,
        )


def test_yaw_pitch_quaternion_round_trip():
    qpos = np.zeros(7)
    qpos[3:7] = _yaw_pitch_quaternion(np.radians(180.0), np.radians(-8.0))
    assert np.isclose(_pitch_from_qpos(qpos), np.radians(-8.0), atol=1e-12)
    yaw_error = (_yaw_from_qpos(qpos) - np.pi + np.pi) % (2.0 * np.pi) - np.pi
    assert np.isclose(yaw_error, 0.0, atol=1e-12)
