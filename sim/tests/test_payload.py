"""Checks for the nominal 2 lb payload and controller-model augmentation."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from config.payload import (
    INCH_TO_M,
    NOMINAL_PAYLOAD,
    PAYLOAD_SWEEP,
    POUND_TO_KG,
)
from config.robot import ROBOT_PARAMS
from model.builder import build_xml
from model.payload_dynamics import robot_with_payload


def _find_payload(xml_text: str):
    root = ET.fromstring(xml_text)
    return root.find(".//body[@name='payload']")


def test_payload_single_source_units_and_sweep():
    assert np.isclose(NOMINAL_PAYLOAD.mass_kg, 2.0 * POUND_TO_KG)
    assert np.isclose(NOMINAL_PAYLOAD.radius_m, 2.0 * INCH_TO_M)
    assert np.allclose(
        NOMINAL_PAYLOAD.center_arm_frame_m,
        (2.0 * INCH_TO_M, 0.0, -15.5 * INCH_TO_M),
    )
    assert np.allclose(NOMINAL_PAYLOAD.rgba, (1.0, 0.0, 0.0, 1.0))
    assert np.isclose(PAYLOAD_SWEEP.nominal_mass_lb, 2.0)
    assert np.isclose(PAYLOAD_SWEEP.decrease(2.0), 1.0)
    assert np.isclose(PAYLOAD_SWEEP.increase(2.0), 3.0)
    assert np.isclose(PAYLOAD_SWEEP.minimum_mass_lb, 1.0)
    assert np.isclose(PAYLOAD_SWEEP.maximum_mass_lb, 10.0)
    assert np.isclose(PAYLOAD_SWEEP.decrease(1.0), 1.0)
    assert np.isclose(PAYLOAD_SWEEP.increase(9.0), 10.0)
    assert np.isclose(PAYLOAD_SWEEP.increase(10.0), 10.0)


def test_payload_is_present_in_nominal_plant_xml():
    payload_body = _find_payload(
        build_xml(
            ROBOT_PARAMS,
            use_tire_compliance=False,
            payload=NOMINAL_PAYLOAD,
        )
    )
    assert payload_body is not None
    assert payload_body.attrib["pos"] == "0.0508 0 -0.3937"
    inertial = payload_body.find("inertial")
    assert inertial is not None
    assert np.isclose(float(inertial.attrib["mass"]), 2.0 * POUND_TO_KG)


def test_nominal_controller_model_includes_payload_mass_and_gravity_com():
    nominal = robot_with_payload(ROBOT_PARAMS, NOMINAL_PAYLOAD)
    assert np.isclose(
        nominal["body_mass"],
        ROBOT_PARAMS["body_mass"] + NOMINAL_PAYLOAD.mass_kg,
    )
    assert np.isclose(
        nominal["arm_mass"],
        ROBOT_PARAMS["arm_mass"] + NOMINAL_PAYLOAD.mass_kg,
    )
    assert nominal["body_pitch_inertia_axle"] > ROBOT_PARAMS["body_pitch_inertia_axle"]
    assert not np.allclose(nominal["arm_com_local"], ROBOT_PARAMS["arm_com_local"])
