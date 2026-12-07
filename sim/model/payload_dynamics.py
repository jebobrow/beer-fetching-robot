"""Augment the nominal controller model with the known nominal tip payload."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from config.payload import PayloadConfig
from model.rotations import quaternion_to_matrix


def robot_with_payload(
    robot: Mapping[str, object], payload: PayloadConfig
) -> dict[str, object]:
    """Return controller/linearization parameters including ``payload``.

    The MuJoCo plant already receives the payload as a separate rigid body.  The
    reduced LQI and arm-gravity models need the same nominal mass represented in
    their lumped parameters.  This function adds it without modifying the CAD
    dictionary in place.
    """

    result = dict(robot)
    payload_mass = float(payload.mass_kg)
    payload_local = np.asarray(payload.center_arm_frame_m, dtype=float)

    # Arm PD gravity compensation: replace the forearm by the exact combined
    # forearm+payload mass and center of mass in CS_ARM.
    arm_mass = float(robot["arm_mass"])
    arm_com_local = np.asarray(robot["arm_com_local"], dtype=float)
    combined_arm_mass = arm_mass + payload_mass
    combined_arm_com = (
        arm_mass * arm_com_local + payload_mass * payload_local
    ) / combined_arm_mass
    result["arm_mass"] = combined_arm_mass
    result["arm_com_local"] = combined_arm_com.tolist()
    result["payload_mass"] = payload_mass

    # Reduced balance model: add the payload at the arm zero pose to the
    # non-wheel body mass, COM and pitch inertia about the axle Y-axis.
    zero_rotation = quaternion_to_matrix(robot["arm_zero_quaternion_wxyz"])
    arm_pivot = np.asarray(robot["arm_pivot"], dtype=float)
    payload_base = arm_pivot + zero_rotation @ payload_local

    body_mass = float(robot["body_mass"])
    body_com = np.array(
        [
            float(robot["body_com_x"]),
            float(robot["body_com_y"]),
            float(robot["body_com_z"]),
        ],
        dtype=float,
    )
    combined_body_mass = body_mass + payload_mass
    combined_body_com = (
        body_mass * body_com + payload_mass * payload_base
    ) / combined_body_mass

    sphere_inertia = payload.inertia_kg_m2
    x, _y, z = payload_base
    pitch_inertia_axle = (
        float(robot["body_pitch_inertia_axle"])
        + sphere_inertia
        + payload_mass * (x * x + z * z)
    )

    result["body_mass"] = combined_body_mass
    result["body_com_x"] = float(combined_body_com[0])
    result["body_com_y"] = float(combined_body_com[1])
    result["body_com_z"] = float(combined_body_com[2])
    result["body_pitch_inertia_axle"] = float(pitch_inertia_axle)
    return result
