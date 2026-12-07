"""Keyboard aliases and viewer-style restoration for payload experiments."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from config.payload import PAYLOAD_SWEEP
from sim.interactive_payload import (
    KEY_D,
    KEY_DOWN,
    KEY_EQUAL,
    KEY_KP_ADD,
    KEY_KP_SUBTRACT,
    KEY_MINUS,
    KEY_PAGE_DOWN,
    KEY_PAGE_UP,
    KEY_U,
    KEY_UP,
    PayloadKeyboard,
    capture_viewer_style,
    restore_viewer_style,
)


def _requested_mass(keycode: int) -> float:
    keyboard = PayloadKeyboard(PAYLOAD_SWEEP)
    keyboard.callback(keycode)
    requested = keyboard.next_mass()
    assert requested is not None
    return requested


def test_all_increase_aliases_select_three_pounds():
    for keycode in (KEY_PAGE_UP, KEY_UP, KEY_U, KEY_EQUAL, KEY_KP_ADD):
        assert np.isclose(_requested_mass(keycode), 3.0)


def test_all_decrease_aliases_select_one_pound():
    for keycode in (KEY_PAGE_DOWN, KEY_DOWN, KEY_D, KEY_MINUS, KEY_KP_SUBTRACT):
        assert np.isclose(_requested_mass(keycode), 1.0)


def test_viewer_style_is_restored_after_native_shortcut_changes():
    opt = SimpleNamespace(
        flags=np.array([1, 0, 1, 0], dtype=np.uint8),
        geomgroup=np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8),
        sitegroup=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        jointgroup=np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8),
        tendongroup=np.array([1, 0, 1, 0, 0, 0], dtype=np.uint8),
        actuatorgroup=np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8),
        frame=0,
        label=0,
    )
    user_scn = SimpleNamespace(flags=np.array([1, 0, 0], dtype=np.uint8))
    viewer = SimpleNamespace(opt=opt, user_scn=user_scn)

    style = capture_viewer_style(viewer)
    opt.flags[:] = 1 - opt.flags
    opt.geomgroup[:] = 0
    opt.sitegroup[:] = 0
    opt.jointgroup[:] = 0
    opt.tendongroup[:] = 0
    opt.actuatorgroup[:] = 0
    opt.frame = 5
    opt.label = 7
    user_scn.flags[:] = 1 - user_scn.flags

    restore_viewer_style(viewer, style)

    assert np.array_equal(opt.flags, style.flags)
    assert np.array_equal(opt.geomgroup, style.geomgroup)
    assert np.array_equal(opt.sitegroup, style.sitegroup)
    assert np.array_equal(opt.jointgroup, style.jointgroup)
    assert np.array_equal(opt.tendongroup, style.tendongroup)
    assert np.array_equal(opt.actuatorgroup, style.actuatorgroup)
    assert opt.frame == style.frame
    assert opt.label == style.label
    assert np.array_equal(user_scn.flags, style.scene_flags)
