"""Key handling and command shaping of the keyboard teleop, without DDS or a terminal.

All expected numbers are worked out by hand from the ROKAE AR5 limits in robot_sdk.rokae_config:
J6/J7 within +-0.8727 rad, gripper from -0.436332 (open) to 0.08 (closed).
"""
import pytest

from robot_sdk import load_robot_config
from teleop_core import TeleopCore

rc = load_robot_config("rokae")
LEFT_START = [0.0, 0.5, 0.0, 1.0, 0.0, 0.2, 0.0]
RIGHT_START = [0.1, -0.5, 0.2, 1.2, -0.3, -0.2, 0.1]
START = LEFT_START + RIGHT_START
GRIP_START = [-0.15, -0.15]
ZERO14 = [0.0] * 14


def make(q=START, grip=GRIP_START, **kw):
    kw.setdefault("step", 0.02)
    kw.setdefault("joint_speed", 1.0)
    kw.setdefault("grip_speed", 2.0)
    return TeleopCore(rc, list(q), list(grip), **kw)


def press(core, keys, now=0.0):
    for k in keys:
        core.handle_key(k, now)


def settle(core, seconds=2.0, dt=0.01):
    for _ in range(int(seconds / dt)):
        out = core.step(dt)
    return out


# ---- arm joints ------------------------------------------------------------------------------------------------------
def test_holds_start_pose_before_any_key():
    q, dq, grip = make().step(0.005)
    assert q == pytest.approx(START)
    assert dq == pytest.approx(ZERO14)
    assert grip == pytest.approx(GRIP_START)


def test_plus_key_raises_only_that_joint_of_the_left_arm():
    core = make()
    assert core.handle_key("w", 0.0) is True              # w = J2 +
    want = list(START); want[1] = 0.52
    assert core.goal_q == pytest.approx(want)


def test_minus_key_lowers_that_joint():
    core = make()
    press(core, ["j"])                                     # j = J7 -
    assert core.goal_q[6] == pytest.approx(-0.02)


@pytest.mark.parametrize("key, joint", [("q", 0), ("w", 1), ("e", 2), ("r", 3), ("t", 4), ("y", 5), ("u", 6)])
def test_each_top_row_key_drives_its_own_joint(key, joint):
    core = make()
    press(core, [key])
    moved = [i for i in range(14) if abs(core.goal_q[i] - START[i]) > 1e-9]
    assert moved == [joint]


def test_tab_moves_the_joint_keys_to_the_right_arm():
    core = make()
    press(core, ["\t", "q"])
    assert core.goal_q[7] == pytest.approx(0.12)
    assert core.goal_q[0] == pytest.approx(0.0)


def test_second_tab_returns_to_the_left_arm():
    core = make()
    press(core, ["\t", "\t", "q"])
    assert core.goal_q[0] == pytest.approx(0.02)
    assert core.goal_q[7] == pytest.approx(0.1)


def test_caps_lock_letters_act_like_lowercase():
    core = make()
    press(core, ["Q"])
    assert core.goal_q[0] == pytest.approx(0.02)


def test_goal_stops_short_of_the_joint_limit():
    q = list(START); q[5] = 0.85                           # left J6, limit +0.8727
    core = make(q=q)
    press(core, ["y"])                                     # 0.85 + 0.02 would pass the limit
    assert core.goal_q[5] == pytest.approx(0.8627)        # limit - 0.01 margin


def test_holding_a_key_cannot_run_the_goal_far_ahead_of_the_arm():
    core = make()
    press(core, ["q"] * 50)                                # 50 key repeats, the arm has not moved yet
    assert core.goal_q[0] == pytest.approx(0.25)


def test_command_moves_toward_goal_at_joint_speed_with_velocity_feedforward():
    core = make()
    press(core, ["q"] * 5)                                 # goal J1 = 0.10
    q, dq, _ = core.step(0.01)                             # 1.0 rad/s * 0.01 s
    assert q[0] == pytest.approx(0.01)
    assert dq[0] == pytest.approx(1.0)
    assert dq[1:] == pytest.approx(ZERO14[1:])


def test_command_settles_on_goal_with_zero_velocity():
    core = make()
    press(core, ["q"] * 5)
    q, dq, _ = settle(core)
    assert q[0] == pytest.approx(0.10)
    assert dq[0] == pytest.approx(0.0)


def test_space_freezes_the_arm_where_the_command_is_now():
    core = make()
    press(core, ["q"] * 5)
    core.step(0.01); core.step(0.01)                       # command at 0.02 of the way to 0.10
    press(core, [" "])
    assert core.goal_q[0] == pytest.approx(0.02)
    q, dq, _ = core.step(0.01)
    assert q[0] == pytest.approx(0.02)
    assert dq[0] == pytest.approx(0.0)


def test_zero_key_sends_both_arms_and_grippers_back_to_the_start_pose():
    core = make()
    press(core, ["q"] * 10 + ["c", "\t", "r"] * 3)
    settle(core)
    press(core, ["0"])
    assert core.goal_q == pytest.approx(START)
    assert core.grip_goal == pytest.approx(GRIP_START)
    q, _, grip = settle(core)
    assert q == pytest.approx(START)
    assert grip == pytest.approx(GRIP_START)


def test_step_size_keys_double_and_halve_the_step():
    core = make()
    press(core, ["=", "q"])
    assert core.goal_q[0] == pytest.approx(0.04)
    press(core, ["-", "-", "w"])
    assert core.goal_q[1] == pytest.approx(0.51)


def test_step_size_stays_within_bounds():
    core = make()
    press(core, ["="] * 20)
    assert core.step_size == pytest.approx(0.2)
    press(core, ["-"] * 20)
    assert core.step_size == pytest.approx(0.005)


# ---- grippers --------------------------------------------------------------------------------------------------------
def test_x_closes_and_z_opens_the_active_gripper_only():
    core = make()
    press(core, ["x"])
    assert core.grip_goal == pytest.approx([-0.11, -0.15])
    press(core, ["\t", "z"])
    assert core.grip_goal == pytest.approx([-0.11, -0.19])


def test_gripper_goal_stays_between_open_and_closed():
    core = make()
    press(core, ["x"] * 30)
    assert core.grip_goal[0] == pytest.approx(0.08)
    press(core, ["z"] * 30)
    assert core.grip_goal[0] == pytest.approx(-0.436332)


def test_c_toggles_the_gripper_fully_open_then_fully_closed():
    core = make()                                          # -0.15 is nearer closed than open
    press(core, ["c"])
    assert core.grip_goal[0] == pytest.approx(-0.436332)
    press(core, ["c"])
    assert core.grip_goal[0] == pytest.approx(0.08)


def test_gripper_command_moves_at_gripper_speed():
    core = make()
    press(core, ["c"])                                     # goal fully open
    _, _, grip = core.step(0.01)                           # 2.0 rad/s * 0.01 s
    assert grip == pytest.approx([-0.17, -0.15])


# ---- base ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("key, want", [
    ("KEY_UP", (0.25, 0.0, 0.0)), ("KEY_DOWN", (-0.25, 0.0, 0.0)),
    ("KEY_LEFT", (0.0, 0.0, 0.5)), ("KEY_RIGHT", (0.0, 0.0, -0.5)),
    (",", (0.0, 0.25, 0.0)), (".", (0.0, -0.25, 0.0)),
])
def test_base_keys_drive_while_held(key, want):
    core = make()
    core.handle_key(key, 10.0)
    assert core.base_velocity(10.3) == pytest.approx(want)


def test_base_stops_when_key_repeats_stop_arriving():
    core = make()
    core.handle_key("KEY_UP", 10.0)
    assert core.base_velocity(10.7) == pytest.approx((0.0, 0.0, 0.0))


def test_space_stops_the_base_at_once():
    core = make()
    core.handle_key("KEY_UP", 10.0)
    core.handle_key(" ", 10.1)
    assert core.base_velocity(10.2) == pytest.approx((0.0, 0.0, 0.0))


def test_base_counts_as_used_only_after_a_base_key():
    core = make()
    press(core, ["q", "x", " "])
    assert core.base_active is False
    press(core, ["KEY_LEFT"])
    assert core.base_active is True


# ---- lift ------------------------------------------------------------------------------------------------------------
def test_lift_keys_wait_for_a_measured_height():
    core = make()
    assert core.handle_key("KEY_PPAGE", 0.0) is True
    assert core.height_goal is None


def test_lift_keys_step_from_the_measured_height():
    core = make()
    core.measured_height = 0.5
    press(core, ["KEY_PPAGE"])
    assert core.height_goal == pytest.approx(0.52)
    press(core, ["KEY_NPAGE", "KEY_NPAGE"])
    assert core.height_goal == pytest.approx(0.48)


def test_lift_goal_stays_between_zero_and_one():
    core = make()
    core.measured_height = 0.995
    press(core, ["KEY_PPAGE"])
    assert core.height_goal == pytest.approx(1.0)


# ---- other keys ------------------------------------------------------------------------------------------------------
def test_unknown_key_changes_nothing():
    core = make()
    assert core.handle_key("!", 0.0) is False
    assert core.goal_q == pytest.approx(START)


def test_escape_asks_to_quit():
    core = make()
    assert core.quit is False
    press(core, ["\x1b"])
    assert core.quit is True
