"""Balance gains scheduled on arm angle."""

from __future__ import annotations

import io

import numpy as np

from config.control_params import Q_DIAG, R_COST
from config.payload import NOMINAL_PAYLOAD
from config.robot import ROBOT_PARAMS
from config.sim_params import CONTROL_DT
from model.dynamics import build_state_space, solve_lqi_discrete
from model.gain_schedule import (
    GainSchedule,
    design_gain_schedule,
    gain_arrays_for_archive,
    gains_at,
    gains_from_archive,
    lumped_body_at_arm_angle,
)
from model.payload_dynamics import robot_with_payload


def test_lumped_body_at_zero_matches_reduced_model():
    nominal = robot_with_payload(ROBOT_PARAMS, NOMINAL_PAYLOAD)
    body = lumped_body_at_arm_angle(ROBOT_PARAMS, NOMINAL_PAYLOAD, 0.0)
    assert np.isclose(body["mass"], nominal["body_mass"])
    assert np.isclose(body["com_x"], nominal["body_com_x"])
    assert np.isclose(body["com_z"], nominal["body_com_z"])
    assert np.isclose(body["pitch_inertia_axle"], nominal["body_pitch_inertia_axle"])


def test_raising_the_arm_raises_the_com_and_inertia():
    down = lumped_body_at_arm_angle(ROBOT_PARAMS, NOMINAL_PAYLOAD, 0.0)
    up = lumped_body_at_arm_angle(ROBOT_PARAMS, NOMINAL_PAYLOAD, np.radians(90.0))
    assert np.isclose(up["mass"], down["mass"])
    assert up["com_z"] > down["com_z"] and up["com_x"] > down["com_x"]
    assert up["pitch_inertia_axle"] > 1.5 * down["pitch_inertia_axle"]


def test_schedule_starts_at_the_arm_down_design_and_interpolates():
    schedule = design_gain_schedule(ROBOT_PARAMS, NOMINAL_PAYLOAD, Q_DIAG, R_COST, CONTROL_DT)
    A, B, _ = build_state_space(robot_with_payload(ROBOT_PARAMS, NOMINAL_PAYLOAD))
    K0, _, _ = solve_lqi_discrete(A, B, Q_DIAG, R_COST, CONTROL_DT)
    assert np.allclose(schedule.at(0.0), K0, rtol=0.01)
    a, b = schedule.arm_angles[3], schedule.arm_angles[4]
    mid = schedule.at(0.5 * (a + b))
    assert np.allclose(mid, 0.5 * (schedule.gains[3] + schedule.gains[4]))
    assert np.allclose(schedule.at(10.0), schedule.gains[-1])  # held past the end
    assert np.allclose(gains_at(K0, 1.0), K0)


def test_schedule_round_trips_through_an_archive():
    schedule = GainSchedule(np.radians([0.0, 60.0, 120.0]), np.arange(18.0).reshape(3, 6))
    buffer = io.BytesIO()
    np.savez(buffer, **gain_arrays_for_archive(schedule))
    buffer.seek(0)
    with np.load(buffer) as archive:
        loaded = gains_from_archive(archive)
    assert isinstance(loaded, GainSchedule)
    assert np.allclose(loaded.gains, schedule.gains)
    assert np.allclose(loaded.arm_angles, schedule.arm_angles)
