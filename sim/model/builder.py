"""Generate the MuJoCo XML for the CAD-derived balancing robot.

Coordinate convention
---------------------
``CS_BASE`` is at the midpoint of the wheel axle.  +X is forward, +Y is
robot-left, and +Z is upward.  The frame and mesh origins are the SolidWorks
coordinate-system origins used for the corresponding mass-property reports.

Only the calibrated cylindrical tire geoms participate in ground contact.  The
CAD meshes are visual geometry.
"""

from __future__ import annotations

from html import escape
from math import radians
import os
from typing import Any, Mapping, Optional

from config.payload import PayloadConfig

from config.robot import (
    ARM_INITIAL_ANGLE_DEG,
    DRIVE_MOTOR_OUTPUT_ARMATURE,
    ROBOT,
    MESH_DIRECTORY,
    USE_MESHES,
    WHEEL_RADIUS,
    WHEEL_WIDTH,
)
from model.rigid_body import RigidBody
from model.robot_model import RobotModel


QUATERNION_Z_TO_Y = "0.7071067812 -0.7071067812 0 0"

DEFAULT_MAX_WHEEL_TORQUE = 20.0
DEFAULT_MAX_ARM_TORQUE = 20.0
DEFAULT_TIRE_STIFFNESS = 35000.0
DEFAULT_TIRE_DAMPING = 500.0
DEFAULT_TIRE_MAX_DEFORMATION = 0.0127
DEFAULT_WHEEL_JOINT_DAMPING = 0.05
DEFAULT_WHEEL_FRICTION_LOSS = 0.10
DEFAULT_ARM_JOINT_DAMPING = 0.10
DEFAULT_MESH_DIRECTORY = MESH_DIRECTORY
DEFAULT_USE_MESHES = USE_MESHES


def _format_number(value: float) -> str:
    return f"{float(value):.12g}"


def _format_vector(values) -> str:
    return " ".join(_format_number(value) for value in values)


def _get_setting(settings: Optional[Mapping[str, Any]], name: str, default: Any) -> Any:
    return default if settings is None else settings.get(name, default)


def _body_pose(body: RigidBody) -> str:
    return (
        f'pos="{_format_vector(body.position)}" '
        f'quat="{_format_vector(body.quaternion)}"'
    )


def _body_inertial_xml(body: RigidBody, indent: str = "        ") -> str:
    ixx, iyy, izz, ixy, ixz, iyz = body.inertia
    return (
        f'{indent}<inertial pos="{_format_vector(body.com)}" '
        f'mass="{_format_number(body.mass)}" '
        f'fullinertia="{_format_number(ixx)} {_format_number(iyy)} '
        f'{_format_number(izz)} {_format_number(ixy)} '
        f'{_format_number(ixz)} {_format_number(iyz)}"/>\n'
    )


def _geometry_center(body: RigidBody) -> tuple[float, float, float]:
    return (
        body.geometry.get("center_x", body.com[0]),
        body.geometry.get("center_y", body.com[1]),
        body.geometry.get("center_z", body.com[2]),
    )


def _primitive_visual_xml(body: RigidBody, indent: str = "        ") -> str:
    common = (
        f'{indent}<geom name="{escape(body.name)}_visual" '
        f'pos="{_format_vector(_geometry_center(body))}" mass="0" '
        f'material="{escape(body.material or "frame_mat")}" '
        f'contype="0" conaffinity="0"'
    )
    if body.geometry_type == "box":
        size = (
            body.geometry["half_size_x"],
            body.geometry["half_size_y"],
            body.geometry["half_size_z"],
        )
        return f'{common} type="box" size="{_format_vector(size)}"/>\n'
    if body.geometry_type == "sphere":
        return f'{common} type="sphere" size="{_format_number(body.geometry["radius"])}"/>\n'
    if body.geometry_type == "cylinder":
        half_width = body.geometry.get("width", body.geometry.get("length")) / 2.0
        return (
            f'{common} type="cylinder" '
            f'size="{_format_number(body.geometry["radius"])} {_format_number(half_width)}" '
            f'quat="{QUATERNION_Z_TO_Y}"/>\n'
        )
    raise ValueError(f'Unsupported fallback geometry type "{body.geometry_type}" for {body.name}.')


def _mesh_files_exist(body: RigidBody, mesh_directory: str) -> bool:
    files = body.mesh_files
    return bool(files) and all(
        os.path.isfile(os.path.join(mesh_directory, filename)) for filename in files
    )


def _mesh_asset_name(body: RigidBody, index: int) -> str:
    if len(body.mesh_files) == 1:
        return f"{body.name}_mesh"
    return f"{body.name}_mesh_{index + 1}"


def _mesh_assets_xml(body: RigidBody, mesh_directory: str, indent: str = "    ") -> str:
    if not _mesh_files_exist(body, mesh_directory):
        return ""
    lines = []
    for index, filename in enumerate(body.mesh_files):
        lines.append(
            f'{indent}<mesh name="{escape(_mesh_asset_name(body, index))}" '
            f'file="{escape(filename)}" scale="{_format_vector(body.mesh_scale)}"/>\n'
        )
    return "".join(lines)


def _visual_geom_xml(
    body: RigidBody,
    *,
    use_meshes: bool,
    mesh_directory: str,
    indent: str = "        ",
) -> str:
    if use_meshes and _mesh_files_exist(body, mesh_directory):
        lines = []
        multiple = len(body.mesh_files) > 1
        for index, _filename in enumerate(body.mesh_files):
            suffix = f"_{index + 1}" if multiple else ""
            lines.append(
                f'{indent}<geom name="{escape(body.name)}_visual{suffix}" type="mesh" '
                f'mesh="{escape(_mesh_asset_name(body, index))}" mass="0" '
                f'material="{escape(body.material or "frame_mat")}" '
                f'contype="0" conaffinity="0"/>\n'
            )
        return "".join(lines)
    return _primitive_visual_xml(body, indent=indent)


def _fixed_frame_xml(body: RigidBody, *, use_meshes: bool, mesh_directory: str) -> str:
    xml = f'      <body name="{escape(body.name)}" {_body_pose(body)}>\n'
    xml += _body_inertial_xml(body)
    xml += _visual_geom_xml(body, use_meshes=use_meshes, mesh_directory=mesh_directory)
    xml += "      </body>\n"
    return xml


def _wheel_body_xml(
    body: RigidBody,
    *,
    joint_name: str,
    tire_solref: str,
    tire_solimp: str,
    wheel_joint_damping: float,
    wheel_friction_loss: float,
    use_meshes: bool,
    mesh_directory: str,
) -> str:
    xml = f'      <body name="{escape(body.name)}" {_body_pose(body)}>\n'
    xml += _body_inertial_xml(body)
    xml += (
        f'        <joint name="{escape(joint_name)}" type="hinge" axis="0 1 0" '
        f'armature="{_format_number(DRIVE_MOTOR_OUTPUT_ARMATURE)}" '
        f'damping="{_format_number(wheel_joint_damping)}" '
        f'frictionloss="{_format_number(wheel_friction_loss)}"/>\n'
    )
    xml += (
        f'        <geom name="{escape(body.name)}_contact" type="cylinder" '
        f'size="{_format_number(WHEEL_RADIUS)} {_format_number(WHEEL_WIDTH / 2.0)}" '
        f'quat="{QUATERNION_Z_TO_Y}" mass="0" rgba="0 0 0 0" '
        f'friction="1.5 0.005 0.001" solref="{tire_solref}" '
        f'solimp="{tire_solimp}" contype="1" conaffinity="1"/>\n'
    )
    xml += _visual_geom_xml(body, use_meshes=use_meshes, mesh_directory=mesh_directory)
    xml += "      </body>\n"
    return xml


def _payload_body_xml(
    payload: Optional[PayloadConfig],
    indent: str = "        ",
) -> str:
    """Return a rigid spherical payload body fixed to the forearm.

    The position is expressed directly in ``CS_ARM``.  The child body has no
    joint, so MuJoCo welds it rigidly to the arm while retaining its mass and
    inertia in the simulation plant.
    """

    if payload is None or not payload.enabled:
        return ""

    contact = (
        'contype="1" conaffinity="1" friction="0.8 0.005 0.001"'
        if payload.collision_enabled
        else 'contype="0" conaffinity="0"'
    )
    inertia = payload.inertia_kg_m2
    child = indent + "  "
    return (
        f'{indent}<body name="payload" pos="{_format_vector(payload.center_arm_frame_m)}">\n'
        f'{child}<inertial pos="0 0 0" mass="{_format_number(payload.mass_kg)}" '
        f'diaginertia="{_format_number(inertia)} {_format_number(inertia)} '
        f'{_format_number(inertia)}"/>\n'
        f'{child}<geom name="payload_geom" type="sphere" '
        f'size="{_format_number(payload.radius_m)}" mass="0" '
        f'rgba="{_format_vector(payload.rgba)}" {contact}/>\n'
        f'{indent}</body>\n'
    )


def _arm_body_xml(
    body: RigidBody,
    *,
    arm_joint_damping: float,
    use_meshes: bool,
    mesh_directory: str,
    payload: Optional[PayloadConfig],
) -> str:
    axis = (
        body.geometry["joint_axis_x"],
        body.geometry["joint_axis_y"],
        body.geometry["joint_axis_z"],
    )
    lower = body.geometry["lower_limit_deg"]
    upper = body.geometry["upper_limit_deg"]
    xml = f'      <body name="arm" {_body_pose(body)}>\n'
    xml += (
        f'        <joint name="arm" type="hinge" axis="{_format_vector(axis)}" '
        f'limited="true" range="{_format_number(lower)} {_format_number(upper)}" '
        f'damping="{_format_number(arm_joint_damping)}"/>\n'
    )
    xml += _body_inertial_xml(body)
    xml += _visual_geom_xml(body, use_meshes=use_meshes, mesh_directory=mesh_directory)
    xml += _payload_body_xml(payload)
    xml += "      </body>\n"
    return xml


def build_xml(
    robot: Optional[Mapping[str, Any] | RobotModel] = None,
    dt: float = 0.005,
    use_tire_compliance: bool = True,
    *,
    payload: Optional[PayloadConfig] = None,
) -> str:
    if isinstance(robot, RobotModel):
        robot_model = robot
        settings: Optional[Mapping[str, Any]] = None
    elif isinstance(robot, Mapping):
        robot_model = ROBOT
        settings = robot
    elif robot is None:
        robot_model = ROBOT
        settings = None
    else:
        raise TypeError("robot must be a RobotModel, parameter dictionary, or None.")

    mesh_directory = str(_get_setting(settings, "mesh_dir", DEFAULT_MESH_DIRECTORY))
    use_meshes = bool(_get_setting(settings, "use_meshes", DEFAULT_USE_MESHES))
    max_wheel_torque = float(_get_setting(settings, "max_wheel_torque", DEFAULT_MAX_WHEEL_TORQUE))
    max_arm_torque = float(_get_setting(settings, "max_arm_torque", DEFAULT_MAX_ARM_TORQUE))
    wheel_joint_damping = float(_get_setting(settings, "wheel_joint_damping", DEFAULT_WHEEL_JOINT_DAMPING))
    wheel_friction_loss = float(_get_setting(settings, "wheel_friction_loss", DEFAULT_WHEEL_FRICTION_LOSS))
    arm_joint_damping = float(_get_setting(settings, "arm_joint_damping", DEFAULT_ARM_JOINT_DAMPING))
    tire_stiffness = float(_get_setting(settings, "tire_stiffness", DEFAULT_TIRE_STIFFNESS))
    tire_damping = float(_get_setting(settings, "tire_damping", DEFAULT_TIRE_DAMPING))
    tire_max_deformation = float(_get_setting(settings, "tire_max_defl", DEFAULT_TIRE_MAX_DEFORMATION))

    if use_tire_compliance:
        tire_solref = f"-{_format_number(tire_stiffness)} -{_format_number(tire_damping)}"
        tire_solimp = f"0 0.99 {_format_number(tire_max_deformation)} 0.5 2"
    else:
        tire_solref = "0.005 1"
        tire_solimp = "0.95 0.99 0.001"

    required_bodies = ("frame", "left_wheel", "right_wheel", "arm")
    for name in required_bodies:
        if not robot_model.has_body(name):
            raise ValueError(f'RobotModel is missing required body "{name}".')

    mesh_assets = ""
    if use_meshes:
        for name in required_bodies:
            mesh_assets += _mesh_assets_xml(robot_model.body(name), mesh_directory)

    frame_xml = _fixed_frame_xml(
        robot_model.body("frame"), use_meshes=use_meshes, mesh_directory=mesh_directory
    )
    left_wheel_xml = _wheel_body_xml(
        robot_model.body("left_wheel"),
        joint_name="left_wheel",
        tire_solref=tire_solref,
        tire_solimp=tire_solimp,
        wheel_joint_damping=wheel_joint_damping,
        wheel_friction_loss=wheel_friction_loss,
        use_meshes=use_meshes,
        mesh_directory=mesh_directory,
    )
    right_wheel_xml = _wheel_body_xml(
        robot_model.body("right_wheel"),
        joint_name="right_wheel",
        tire_solref=tire_solref,
        tire_solimp=tire_solimp,
        wheel_joint_damping=wheel_joint_damping,
        wheel_friction_loss=wheel_friction_loss,
        use_meshes=use_meshes,
        mesh_directory=mesh_directory,
    )
    arm_xml = _arm_body_xml(
        robot_model.body("arm"),
        arm_joint_damping=arm_joint_damping,
        use_meshes=use_meshes,
        mesh_directory=mesh_directory,
        payload=payload,
    )

    initial_qpos = (
        0.0, 0.0, WHEEL_RADIUS,
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, radians(ARM_INITIAL_ANGLE_DEG),
    )

    xml = f"""<mujoco model="BalancingRobotCAD">

  <compiler angle="degree" eulerseq="xyz" meshdir="{escape(mesh_directory)}"
            inertiafromgeom="false" autolimits="true"/>

  <option timestep="{_format_number(dt)}" gravity="0 0 -9.81"
          integrator="implicitfast" noslip_iterations="0"/>

  <default>
    <geom condim="3" friction="0.8 0.005 0.001"
          solref="0.005 1" solimp="0.95 0.99 0.001"/>
    <joint damping="0.01"/>
  </default>

  <visual>
<headlight diffuse="0.35 0.35 0.35"
           ambient="0.12 0.12 0.12"
           specular="0.60 0.60 0.60"/>
    <map znear="0.01" zfar="100"/>
    <quality shadowsize="4096"/>
  </visual>

  <asset>
<texture type="2d"
         name="grid"
         builtin="checker"
         width="512"
         height="512"
         rgb1="0.55 0.55 0.55"
         rgb2="0.32 0.32 0.32"/>

<material name="ground_mat"
          texture="grid"
          texrepeat="8 8"
          texuniform="true"
          reflectance="0.0"/>

<material name="frame_mat"
          rgba="0.62 0.65 0.68 1"
          specular="1.0"
          shininess="0.70"/>

    <material name="wheel_mat"
              rgba="0.12 0.12 0.12 1"
              specular="0.25"/>

    <material name="arm_mat"
              rgba="0.68 0.60 0.34 1"
              specular="0.55"/>

{mesh_assets}  </asset>

  <worldbody>

    <!-- Main light -->
    <light type="directional"
           dir="-0.3 0.3 -1"
           diffuse="0.85 0.85 0.85"
           specular="1.0 1.0 1.0"
           castshadow="true"/>

    <!-- Fill light -->
    <light type="directional"
           dir="0.3 -0.3 -1"
           diffuse="0.45 0.45 0.45"
           specular="0.80 0.80 0.80"
           castshadow="false"/>

    <geom name="floor"
          type="plane"
          size="20 20 0.01"
          material="ground_mat"
          contype="1"
          conaffinity="1"/>
          
    <body name="chassis" pos="0 0 {_format_number(WHEEL_RADIUS)}">
      <freejoint name="root"/>
{frame_xml}{left_wheel_xml}{right_wheel_xml}{arm_xml}      <site name="imu" pos="0 0 0.35" size="0.01"/>
    </body>
  </worldbody>

  <actuator>
    <motor name="left_motor" joint="left_wheel" gear="1" ctrllimited="true"
           ctrlrange="-{_format_number(max_wheel_torque)} {_format_number(max_wheel_torque)}"/>
    <motor name="right_motor" joint="right_wheel" gear="1" ctrllimited="true"
           ctrlrange="-{_format_number(max_wheel_torque)} {_format_number(max_wheel_torque)}"/>
    <motor name="arm_motor" joint="arm" gear="1" ctrllimited="true"
           ctrlrange="-{_format_number(max_arm_torque)} {_format_number(max_arm_torque)}"/>
  </actuator>

  <sensor>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
    <framequat name="chassis_quat" objtype="body" objname="chassis"/>
    <jointpos name="arm_pos" joint="arm"/>
    <jointvel name="arm_vel" joint="arm"/>
    <jointvel name="left_wheel_vel" joint="left_wheel"/>
    <jointvel name="right_wheel_vel" joint="right_wheel"/>
    <jointpos name="left_wheel_pos" joint="left_wheel"/>
    <jointpos name="right_wheel_pos" joint="right_wheel"/>
  </sensor>

  <keyframe>
    <key name="initial_pose" qpos="{_format_vector(initial_qpos)}"/>
  </keyframe>

  <custom>
    <numeric name="arm_initial_angle_deg" data="{_format_number(ARM_INITIAL_ANGLE_DEG)}"/>
    <numeric name="arm_initial_angle_rad" data="{_format_number(radians(ARM_INITIAL_ANGLE_DEG))}"/>
  </custom>

</mujoco>"""
    return xml
