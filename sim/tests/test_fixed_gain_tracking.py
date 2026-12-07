"""Pure-Python checks for the runtime fixed-gain trajectory controller."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim.interactive_payload import FixedNominalControlLaw, TrackingErrors


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_feedforward_plus_one_constant_gain_vector():
    K_lqi = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    law = FixedNominalControlLaw(
        K_lqi,
        {"kp_yaw": 5.0, "kd_yaw": 2.0, "arm_kp": 40.0, "arm_kd": 10.0},
        dt=0.01,
        integral_limit=2.0,
        left_motor=0,
        right_motor=1,
        arm_motor=2,
        ctrl_lower=np.array([-20.0, -20.0, -20.0]),
        ctrl_upper=np.array([20.0, 20.0, 20.0]),
    )
    original_gain = law.K.copy()
    errors = TrackingErrors(
        position=0.5,
        velocity=0.0,
        pitch=0.0,
        pitch_rate=0.0,
        yaw=0.1,
        yaw_rate=0.0,
        arm=0.01,
        arm_rate=0.0,
    )
    # The feedback is applied one control interval later.
    first = law.compute(np.array([1.0, 2.0, 3.0]), errors)
    assert np.allclose(first, (1.0, 2.0, 3.0))
    command = law.compute(np.array([1.0, 2.0, 3.0]), errors)
    # balance: total -1, so -0.5 per motor; yaw=+0.5 left/-0.5 right, arm=+0.4
    assert np.allclose(command, (1.0, 1.0, 3.4))
    assert np.array_equal(law.K, original_gain)


def test_controller_integral_resets_for_each_payload_replay():
    law = FixedNominalControlLaw(
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        {"kp_yaw": 0.0, "kd_yaw": 0.0, "arm_kp": 0.0, "arm_kd": 0.0},
        dt=0.1,
        integral_limit=2.0,
        left_motor=0,
        right_motor=1,
        arm_motor=2,
        ctrl_lower=np.array([-20.0, -20.0, -20.0]),
        ctrl_upper=np.array([20.0, 20.0, 20.0]),
    )
    error = TrackingErrors(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    law.compute(np.zeros(3), error)
    assert np.isclose(law.position_integral, 0.1)
    law.reset()
    assert law.position_integral == 0.0


def test_public_trajectory_scripts_do_not_replay_ilqr_gain_sequences():
    for filename in ("move_forward.py", "lift_with_turn.py"):
        text = (PROJECT_ROOT / "scripts" / filename).read_text(encoding="utf-8")
        assert "load_saved_fixed_gain_trajectory" in text
        assert "feedback_gains=" not in text
        assert "K_tvlqr=" not in text
        assert "K_lqi=K_lqi.copy()" in text
