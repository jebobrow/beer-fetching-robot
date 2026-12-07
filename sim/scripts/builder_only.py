"""Compile the bare CAD model and the nominal 2 lb experiment model."""

import mujoco

from config.payload import NOMINAL_PAYLOAD
from config.robot import ROBOT_PARAMS as ROBOT
from model.builder import build_xml


def compile_model(label, payload):
    xml = build_xml(
        ROBOT,
        dt=0.005,
        use_tire_compliance=True,
        payload=payload,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "initial_pose")
    assert key_id >= 0
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    arm_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "arm")
    arm_qpos_address = model.jnt_qposadr[arm_joint_id]
    payload_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "payload"
    )

    print(f"{label}:")
    print(f"  nbody/nq/nv/nu: {model.nbody}/{model.nq}/{model.nv}/{model.nu}")
    print(f"  arm angle: {data.qpos[arm_qpos_address] * 180.0 / 3.141592653589793:.3f} deg")
    print(f"  payload present: {payload_body_id >= 0}")
    if payload_body_id >= 0:
        print(f"  payload mass: {model.body_mass[payload_body_id]:.6f} kg")


compile_model("Bare CAD model", None)
compile_model("Nominal 2 lb experiment model", NOMINAL_PAYLOAD)
print("Builder XML loaded successfully.")
