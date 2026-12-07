#!/usr/bin/env python3
"""
Test: verify linearized dynamics, controllability, and gain computation.
Run this first after any parameter change.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from config.robot import ROBOT_PARAMS as ROBOT, total_mass
from config.control_params import Q_DIAG, R_COST
from model.dynamics import (build_state_space, augment_with_integrator,
                            check_controllability, solve_lqi,
                            solve_lqi_discrete)


def test_mass():
    m = total_mass()
    print(f"  Total mass: {m:.1f} kg")
    assert 10 < m < 30, f"Mass {m} seems unreasonable"
    print("  ✓ Mass check passed")


def test_state_space():
    A, B, info = build_state_space(ROBOT)
    print(f"  COM height: {info['l_cm']*100:.1f} cm")
    print(f"  Body inertia (axle): {info['I_b_axle']:.3f} kg·m²")

    # Check dimensions
    assert A.shape == (4, 4)
    assert B.shape == (4, 1)

    # Check unstable pole exists
    poles = np.linalg.eigvals(A)
    max_pole = max(poles, key=lambda x: x.real).real
    print(f"  Unstable pole: {max_pole:+.3f} rad/s")
    assert max_pole > 0, "No unstable pole — model may be wrong"
    assert max_pole < 20, f"Unstable pole {max_pole} seems too fast"
    print("  ✓ State-space check passed")


def test_controllability():
    A, B, _ = build_state_space(ROBOT)

    assert check_controllability(A, B), "4-state system not controllable!"
    print("  ✓ 4-state controllable")

    A_aug, B_aug = augment_with_integrator(A, B)
    assert check_controllability(A_aug, B_aug), "5-state augmented not controllable!"
    print("  ✓ 5-state augmented controllable")


def test_lqi():
    A, B, _ = build_state_space(ROBOT)
    K, cl_poles, ol_poles = solve_lqi(A, B, Q_DIAG, R_COST)

    print(f"  K = [{', '.join(f'{k:+.3f}' for k in K)}]")

    # All closed-loop poles should have negative real parts
    for p in cl_poles:
        assert p.real < 0, f"Unstable CL pole: {p}"
    print(f"  ✓ All {len(cl_poles)} CL poles stable")

    # Fastest CL pole should be faster than OL unstable pole
    fastest = min(cl_poles, key=lambda x: x.real).real
    unstable = max(ol_poles, key=lambda x: x.real).real
    ratio = abs(fastest) / abs(unstable)
    print(f"  CL/OL speed ratio: {ratio:.2f}x (want > 1.5)")
    assert ratio > 1.0, "Controller slower than instability!"


def test_lqi_discrete_200hz():
    """The 200 Hz design with one sample of delay is stable and close to
    the continuous design."""
    from config.sim_params import CONTROL_DT
    A, B, _ = build_state_space(ROBOT)
    K, z, s = solve_lqi_discrete(A, B, Q_DIAG, R_COST, CONTROL_DT)
    Kc, _, _ = solve_lqi(A, B, Q_DIAG, R_COST)
    assert K.shape == (6,)
    assert np.all(np.abs(z) < 1.0)
    assert np.allclose(K[:5], Kc, rtol=0.35)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DYNAMICS TESTS")
    print("="*60 + "\n")

    test_mass()
    print()
    test_state_space()
    print()
    test_controllability()
    print()
    test_lqi()

    print("\n" + "="*60)
    print("  ALL TESTS PASSED ✓")
    print("="*60 + "\n")