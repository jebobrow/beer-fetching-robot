"""Regression checks for the packaged mixed-unit SOLIDWORKS reports."""

from pathlib import Path

import numpy as np

from config.solidworks_mass_properties import parse_solidworks_mass_properties


ROOT = Path(__file__).resolve().parents[1]


def test_pound_inch_reports_convert_to_si():
    frame = parse_solidworks_mass_properties(ROOT / "cad" / "solidworks" / "Frame_mass.txt")
    wheel = parse_solidworks_mass_properties(ROOT / "cad" / "solidworks" / "Wheel_mass.txt")
    arm = parse_solidworks_mass_properties(ROOT / "cad" / "solidworks" / "Forearm_mass.txt")
    assert np.isclose(frame.mass_kg, 7.2529419963)
    assert np.allclose(frame.com_m, (-0.026162, 0.000254, 0.177038))
    assert np.isclose(wheel.mass_kg, 0.9026488163)
    assert np.allclose(wheel.com_m, (0.0, 0.0, 0.0))
    assert np.isclose(arm.mass_kg, 1.1430527724)
    assert np.allclose(arm.com_m, (0.042418, 0.0, -0.127254))
    for report in (frame, wheel, arm):
        assert np.all(np.linalg.eigvalsh(report.inertia_kg_m2) > 0.0)
