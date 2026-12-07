"""Nominal payload and payload-sweep settings.

``payload.json`` has one authoritative set of dimensions in the units used at
the workbench: pounds and inches.  This module converts them to SI exactly once.
The nominal 2 lb payload is used to compute LQI gains and both iLQR trajectories.
The interactive viewers change only the MuJoCo plant mass; gains and torques stay
those of the nominal model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping


CONFIG_PATH = Path(__file__).with_name("payload.json")
POUND_TO_KG = 0.45359237
INCH_TO_M = 0.0254


@dataclass(frozen=True)
class PayloadConfig:
    """Rigid spherical payload expressed in the forearm coordinate frame."""

    name: str
    enabled: bool
    mass_kg: float
    radius_m: float
    center_arm_frame_m: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    collision_enabled: bool

    @property
    def mass_lb(self) -> float:
        return self.mass_kg / POUND_TO_KG

    @property
    def inertia_kg_m2(self) -> float:
        """Solid-sphere inertia about any center axis: ``2/5 m r²``."""

        return 0.4 * self.mass_kg * self.radius_m**2

    def with_mass_lb(self, mass_lb: float) -> "PayloadConfig":
        mass_lb = float(mass_lb)
        if mass_lb <= 0.0:
            raise ValueError(f"Payload mass must be positive, got {mass_lb} lb.")
        return replace(self, mass_kg=mass_lb * POUND_TO_KG)

    def summary(self) -> str:
        center = ", ".join(f"{value:.6f}" for value in self.center_arm_frame_m)
        return (
            f"{self.name}: mass={self.mass_lb:.3f} lb "
            f"({self.mass_kg:.6f} kg), diameter={2.0 * self.radius_m:.4f} m, "
            f"center_arm=[{center}] m"
        )


@dataclass(frozen=True)
class PayloadSweepConfig:
    """Allowed interactive payload masses and their nominal value."""

    nominal_mass_lb: float
    mass_step_lb: float
    minimum_mass_lb: float
    maximum_mass_lb: float

    def clamp(self, mass_lb: float) -> float:
        return min(self.maximum_mass_lb, max(self.minimum_mass_lb, float(mass_lb)))

    def increase(self, mass_lb: float) -> float:
        return self.clamp(float(mass_lb) + self.mass_step_lb)

    def decrease(self, mass_lb: float) -> float:
        return self.clamp(float(mass_lb) - self.mass_step_lb)


def _require_number(mapping: Mapping[str, Any], key: str) -> float:
    if key not in mapping:
        raise KeyError(f"Missing payload setting '{key}' in {CONFIG_PATH.name}.")
    value = float(mapping[key])
    if not value > 0.0:
        raise ValueError(f"Payload setting '{key}' must be positive, got {value}.")
    return value


def _require_vector(
    mapping: Mapping[str, Any], key: str, length: int
) -> tuple[float, ...]:
    if key not in mapping:
        raise KeyError(f"Missing payload setting '{key}' in {CONFIG_PATH.name}.")
    values = tuple(float(value) for value in mapping[key])
    if len(values) != length:
        raise ValueError(
            f"Payload setting '{key}' must contain {length} values, got {len(values)}."
        )
    return values


def load_payload_config(
    path: Path = CONFIG_PATH,
) -> tuple[PayloadConfig, PayloadSweepConfig]:
    """Read and validate the single-source payload experiment configuration."""

    with path.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)

    if int(raw.get("schema_version", 0)) != 2:
        raise ValueError("payload.json must use schema_version 2.")

    nominal_mass_lb = _require_number(raw, "nominal_mass_lb")
    mass_step_lb = _require_number(raw, "mass_step_lb")
    minimum_mass_lb = _require_number(raw, "minimum_mass_lb")
    maximum_mass_lb = _require_number(raw, "maximum_mass_lb")
    if not minimum_mass_lb <= nominal_mass_lb <= maximum_mass_lb:
        raise ValueError("Nominal payload mass must lie inside the sweep limits.")

    diameter_in = _require_number(raw, "diameter_in")
    center_in = _require_vector(raw, "center_arm_frame_in", 3)
    rgba = _require_vector(raw, "rgba", 4)
    if any(value < 0.0 or value > 1.0 for value in rgba):
        raise ValueError("Payload RGBA values must be between 0 and 1.")

    payload = PayloadConfig(
        name=str(raw.get("name", "tip_payload")),
        enabled=True,
        mass_kg=nominal_mass_lb * POUND_TO_KG,
        radius_m=0.5 * diameter_in * INCH_TO_M,
        center_arm_frame_m=tuple(value * INCH_TO_M for value in center_in),
        rgba=(rgba[0], rgba[1], rgba[2], rgba[3]),
        collision_enabled=bool(raw.get("collision_enabled", True)),
    )
    sweep = PayloadSweepConfig(
        nominal_mass_lb=nominal_mass_lb,
        mass_step_lb=mass_step_lb,
        minimum_mass_lb=minimum_mass_lb,
        maximum_mass_lb=maximum_mass_lb,
    )
    return payload, sweep


NOMINAL_PAYLOAD, PAYLOAD_SWEEP = load_payload_config()

# Compatibility name used by the CAD builder and a few older tests/modules.
PAYLOAD = NOMINAL_PAYLOAD
