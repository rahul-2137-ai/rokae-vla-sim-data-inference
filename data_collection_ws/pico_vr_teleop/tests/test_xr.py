"""Reading the PICO through xrobotoolkit_sdk, and the start/stop button combo."""
import types

import pytest

from pico_teleop.xr import BUTTONS, ComboToggle, XrSource


def press(t, **buttons):
    return t.update({name: buttons.get(name, False) for name in BUTTONS})


def test_combo_fires_once_when_both_buttons_go_down():
    t = ComboToggle(("left_menu", "right_menu"))
    assert press(t, left_menu=True) is False
    assert press(t, left_menu=True, right_menu=True) is True
    assert press(t, left_menu=True, right_menu=True) is False      # still held: no repeat


def test_combo_fires_again_only_after_a_release():
    t = ComboToggle(("left_menu", "right_menu"))
    press(t, left_menu=True, right_menu=True)
    assert press(t, left_menu=True) is False                         # one released
    assert press(t, left_menu=True, right_menu=True) is True


def test_one_button_alone_never_fires():
    t = ComboToggle(("left_menu", "right_menu"))
    for _ in range(3):
        assert press(t, right_menu=True) is False
        assert press(t) is False


def test_combo_can_use_other_buttons():
    t = ComboToggle(("A", "X"))
    assert press(t, left_menu=True, right_menu=True) is False
    assert press(t, A=True, X=True) is True


def test_unknown_combo_button_is_rejected():
    with pytest.raises(ValueError):
        ComboToggle(("left_menu", "home"))


def fake_sdk(**overrides):
    values = dict(
        get_time_stamp_ns=123, get_headset_pose=[0, 1.6, 0, 0, 0, 0, 1],
        get_left_controller_pose=[-0.2, 1.0, -0.3, 0, 0, 0, 1], get_right_controller_pose=[0.2, 1.0, -0.3, 0, 0, 0, 1],
        get_left_trigger=0.25, get_right_trigger=0.75, get_left_grip=0.0, get_right_grip=1.0,
        get_left_menu_button=True, get_right_menu_button=False, get_A_button=False, get_B_button=True,
        get_X_button=False, get_Y_button=False, get_left_axis_click=False, get_right_axis_click=False,
        get_left_axis=[0.0, 0.0], get_right_axis=[0.0, 0.0])
    values.update(overrides)
    sdk = types.SimpleNamespace(**{k: (lambda v=v: v) for k, v in values.items()})
    sdk.calls = []
    sdk.init = lambda: sdk.calls.append("init")
    sdk.close = lambda: sdk.calls.append("close")
    return sdk


def test_source_reads_one_frame_from_the_sdk():
    sdk = fake_sdk()
    src = XrSource(sdk)
    f = src.read()
    assert sdk.calls == ["init"]
    assert f.stamp_ns == 123
    assert f.left_pose == [-0.2, 1.0, -0.3, 0, 0, 0, 1]
    assert f.right_pose == [0.2, 1.0, -0.3, 0, 0, 0, 1]
    assert f.head_pose == [0, 1.6, 0, 0, 0, 0, 1]
    assert (f.left_trigger, f.right_trigger) == (0.25, 0.75)
    assert f.buttons["left_menu"] is True and f.buttons["right_menu"] is False
    assert f.buttons["B"] is True and f.buttons["A"] is False
    assert f.buttons["right_grip"] is True and f.buttons["left_grip"] is False   # grips count as pressed above half
    assert f.buttons["right_trigger"] is True and f.buttons["left_trigger"] is False   # triggers too
    assert f.left_axis == [0.0, 0.0] and f.right_axis == [0.0, 0.0]
    src.close()
    assert sdk.calls == ["init", "close"]


def test_combo_can_use_a_trigger():
    t = ComboToggle(("left_menu", "right_trigger"))
    assert press(t, left_menu=True) is False
    assert press(t, left_menu=True, right_trigger=True) is True
