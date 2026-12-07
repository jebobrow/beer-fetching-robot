"""Parse copied SOLIDWORKS Mass Properties reports into SI units.

The parser intentionally reads the block labelled:

``Taken at the center of mass and aligned with the output coordinate system``

because that is the inertia tensor required by MuJoCo.  The final block taken
at the output-coordinate-system origin is not used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np


POUND_TO_KG = 0.45359237
INCH_TO_M = 0.0254
GRAM_TO_KG = 0.001
MILLIMETER_TO_M = 0.001


@dataclass(frozen=True)
class SolidWorksMassProperties:
    name: str
    coordinate_system: str
    mass_kg: float
    com_m: tuple[float, float, float]
    inertia_kg_m2: np.ndarray
    source_path: Path

    @property
    def inertia6(self) -> tuple[float, float, float, float, float, float]:
        matrix = self.inertia_kg_m2
        return (
            float(matrix[0, 0]),
            float(matrix[1, 1]),
            float(matrix[2, 2]),
            float(matrix[0, 1]),
            float(matrix[0, 2]),
            float(matrix[1, 2]),
        )


def _number(pattern: str, text: str, label: str) -> float:
    match = re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE)
    if not match:
        raise ValueError(f"Could not find {label} in SOLIDWORKS report.")
    return float(match.group(1))


def _unit_factor(unit: str, kind: str) -> float:
    normalized = " ".join(unit.lower().replace("·", "*").split())
    if kind == "mass":
        factors = {
            "pound": POUND_TO_KG,
            "pounds": POUND_TO_KG,
            "gram": GRAM_TO_KG,
            "grams": GRAM_TO_KG,
            "kilogram": 1.0,
            "kilograms": 1.0,
            "kg": 1.0,
        }
    elif kind == "length":
        factors = {
            "inch": INCH_TO_M,
            "inches": INCH_TO_M,
            "millimeter": MILLIMETER_TO_M,
            "millimeters": MILLIMETER_TO_M,
            "meter": 1.0,
            "meters": 1.0,
            "m": 1.0,
        }
    elif kind == "inertia":
        compact = normalized.replace(" ", "")
        if compact in {"pounds*squareinches", "pound*squareinches", "lb*in^2", "lb*in2"}:
            return POUND_TO_KG * INCH_TO_M**2
        if compact in {"grams*squaremillimeters", "gram*squaremillimeters", "g*mm^2", "g*mm2"}:
            return GRAM_TO_KG * MILLIMETER_TO_M**2
        if compact in {"kilograms*squaremeters", "kilogram*squaremeters", "kg*m^2", "kg*m2"}:
            return 1.0
        raise ValueError(f"Unsupported SOLIDWORKS inertia unit: {unit!r}")
    else:
        raise ValueError(f"Unknown unit kind: {kind}")
    try:
        return factors[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported SOLIDWORKS {kind} unit: {unit!r}") from exc


def parse_solidworks_mass_properties(path: str | Path) -> SolidWorksMassProperties:
    source = Path(path).expanduser().resolve()
    text = source.read_text(encoding="utf-8", errors="replace")

    name_match = re.search(r"Mass properties of\s+(.+)", text, re.IGNORECASE)
    name = name_match.group(1).strip() if name_match else source.stem
    cs_match = re.search(r"Coordinate system:\s*(\S+)", text, re.IGNORECASE)
    coordinate_system = cs_match.group(1).strip() if cs_match else "unspecified"

    mass_match = re.search(r"^Mass\s*=\s*([-+0-9.eE]+)\s+(.+?)\s*$", text, re.IGNORECASE | re.MULTILINE)
    if not mass_match:
        raise ValueError("Could not find mass and mass unit in SOLIDWORKS report.")
    mass_kg = float(mass_match.group(1)) * _unit_factor(mass_match.group(2), "mass")

    com_header = re.search(r"Center of mass:\s*\(\s*([^\)]+)\s*\)", text, re.IGNORECASE)
    if not com_header:
        raise ValueError("Could not find center-of-mass units in SOLIDWORKS report.")
    length_factor = _unit_factor(com_header.group(1), "length")
    com = tuple(
        _number(rf"^\s*{axis}\s*=\s*([-+0-9.eE]+)", text, f"COM {axis}") * length_factor
        for axis in "XYZ"
    )

    inertia_header = re.search(
        r"Moments of inertia:\s*\(\s*([^\)]+)\s*\)\s*\n"
        r"Taken at the center of mass and aligned with the output coordinate system\.[^\n]*\n"
        r"(?P<block>.*?)(?:\n\s*\n|\Z)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not inertia_header:
        raise ValueError("Could not find the COM-aligned inertia block in SOLIDWORKS report.")
    inertia_factor = _unit_factor(inertia_header.group(1), "inertia")
    block = inertia_header.group("block")
    values = {
        label: _number(rf"\b{label}\s*=\s*([-+0-9.eE]+)", block, label) * inertia_factor
        for label in ("Lxx", "Lxy", "Lxz", "Lyx", "Lyy", "Lyz", "Lzx", "Lzy", "Lzz")
    }
    matrix = np.array(
        [
            [values["Lxx"], values["Lxy"], values["Lxz"]],
            [values["Lyx"], values["Lyy"], values["Lyz"]],
            [values["Lzx"], values["Lzy"], values["Lzz"]],
        ],
        dtype=float,
    )
    if not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0.0):
        raise ValueError("SOLIDWORKS inertia tensor is not symmetric after conversion.")
    if np.any(np.linalg.eigvalsh(matrix) <= 0.0):
        raise ValueError("SOLIDWORKS inertia tensor is not positive definite.")

    return SolidWorksMassProperties(
        name=name,
        coordinate_system=coordinate_system,
        mass_kg=float(mass_kg),
        com_m=tuple(float(value) for value in com),
        inertia_kg_m2=matrix,
        source_path=source,
    )
