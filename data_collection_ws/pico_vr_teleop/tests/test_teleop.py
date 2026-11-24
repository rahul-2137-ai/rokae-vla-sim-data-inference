"""The teleop state machine with real kinematics and made-up PICO frames (no DDS, no headset).

PICO positions are in its tracking space: x right, y up, z backward. Hands held still face forward (identity quat).
"""
import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop.kinematics import ArmKinematics
from pico_teleop.teleop import Teleop
from pico_teleop.xr import BUTTONS, XrFrame

INIT = np.array(C.INIT_POSE)
OPEN, CLOSED = rc.GRIPPER_OPEN, rc.GRIPPER_CLOSED
DT = 1.0 / C.RATE
LEFT_HAND, RIGHT_HAND = np.array([-0.2, 1.0, -0.3]), np.array([0.2, 1.0, -0.3])


@pytest.fixture(scope="module")
def kin():
    return ArmKinematics()


class Pico:
    """Made-up PICO stream: a new time stamp on every frame, like a connected headset."""

    def __init__(self):
        self.stamp = 0
        self.left, self.right = LEFT_HAND.copy(), RIGHT_HAND.copy()
        self.left_trigger = self.right_trigger = 0.0

    def frame(self, combo=False, fresh=True, menu=None):
        """combo: LEFT MENU held and the RIGHT TRIGGER pulled all the way. menu: LEFT MENU alone (default: = combo)."""
        if fresh:
            self.stamp += 1
        right_trigger = 1.0 if combo else self.right_trigger
        buttons = {b: False for b in BUTTONS}
        buttons["left_menu"] = combo if menu is None else menu
        buttons["left_trigger"] = self.left_trigger > 0.5
        buttons["right_trigger"] = right_trigger > 0.5
        return XrFrame(stamp_ns=self.stamp, head_pose=[0, 1.6, 0, 0, 0, 0, 1],
                       left_pose=list(self.left) + [0, 0, 0, 1], right_pose=list(self.right) + [0, 0, 0, 1],
                       left_trigger=self.left_trigger, right_trigger=right_trigger, buttons=buttons)


def run(t, pico, now, seconds, **frame_kw):
    out = None
    for _ in range(int(round(seconds / DT))):
        now += DT
        out = t.step(now, pico.frame(**frame_kw))
    return now, out


def started(kin):
    """Teleop at the start pose, PICO connected, combo pressed once: active."""
    t, pico = Teleop(kin, INIT, [OPEN, OPEN], now=0.0), Pico()
    now = C.INIT_MOVE_MIN_TIME
    t.step(now, None)
    now, _ = run(t, pico, now, 0.05)
    now, _ = run(t, pico, now, DT, combo=True)
    now, _ = run(t, pico, now, DT)
    assert t.state == "active"
    return t, pico, now


def tip(kin, side, q14):
    return kin.fk(side, q14[:7] if side == "left" else q14[7:])


# ---- moving to the start pose ----------------------------------------------------------------------------------------
def test_moves_to_the_start_pose_in_the_minimum_time_for_small_moves(kin):
    q0 = INIT.copy(); q0[0] -= 1.2                         # 1.2 rad at 0.4 rad/s = 3 s = the minimum
    t = Teleop(kin, q0, [-0.15, -0.15], now=0.0)
    q, dq, grip = t.step(0.0, None)
    assert q == pytest.approx(q0)
    q, _, _ = t.step(1.5, None)
    assert q[0] == pytest.approx(q0[0] + 0.6)             # half way in time = half way (cosine profile)
    q, dq, grip = t.step(3.0, None)
    assert q == pytest.approx(INIT)
    assert dq == pytest.approx(np.zeros(14))
    assert grip == pytest.approx([OPEN, OPEN])


def test_a_long_move_to_the_start_pose_takes_longer(kin):
    q0 = INIT.copy(); q0[0] -= 2.0                         # 2.0 rad at 0.4 rad/s = 5 s
    t = Teleop(kin, q0, [OPEN, OPEN], now=0.0)
    q, _, _ = t.step(3.0, None)
    assert q[0] != pytest.approx(INIT[0])
    q, _, _ = t.step(5.0, None)
    assert q == pytest.approx(INIT)


def test_waits_for_the_pico_at_the_start_pose(kin):
    t = Teleop(kin, INIT, [OPEN, OPEN], now=0.0)
    t.step(3.0, None)
    q, _, _ = t.step(4.0, None)
    assert t.state == "waiting_for_pico"
    assert q == pytest.approx(INIT)


def test_a_pico_that_never_sent_data_is_not_connected(kin):
    t = Teleop(kin, INIT, [OPEN, OPEN], now=0.0)
    t.step(3.0, None)
    t.step(3.01, XrFrame())                                # time stamp 0: the SDK's value before a headset connects
    assert t.state == "waiting_for_pico"


def test_combo_during_the_move_to_the_start_pose_is_ignored(kin):
    t, pico = Teleop(kin, INIT, [OPEN, OPEN], now=0.0), Pico()
    run(t, pico, 0.0, 1.0, combo=True)
    now, _ = run(t, pico, 1.0, 2.1)
    assert t.state == "ready"


# ---- starting and following the hands --------------------------------------------------------------------------------
def test_starting_does_not_move_the_robot(kin):
    t, pico, now = started(kin)
    now, (q, dq, _) = run(t, pico, now, 0.5)
    assert q == pytest.approx(INIT, abs=1e-6)


def test_moving_the_left_hand_forward_moves_only_the_left_gripper_forward(kin):
    t, pico, now = started(kin)
    p0, R0 = tip(kin, "left", INIT)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.05]              # 5 cm forward (PICO z is backward)
    now, (q, _, _) = run(t, pico, now, 1.0)
    p, R = tip(kin, "left", q)
    assert p - p0 == pytest.approx([0.0, 0.05, 0.0], abs=2e-3)   # torso +y is forward
    assert np.abs(R - R0).max() < 0.02
    assert q[7:] == pytest.approx(INIT[7:], abs=1e-6)


def test_moving_the_right_hand_up_moves_the_right_gripper_up(kin):
    t, pico, now = started(kin)
    p0, _ = tip(kin, "right", INIT)
    pico.right = RIGHT_HAND + [0.0, 0.08, 0.0]
    now, (q, _, _) = run(t, pico, now, 1.0)
    assert tip(kin, "right", q)[0] - p0 == pytest.approx([0.0, 0.0, 0.08], abs=2e-3)


def test_a_sudden_hand_jump_is_followed_no_faster_than_the_joint_speed_limit(kin):
    t, pico, now = started(kin)
    q_prev = INIT.copy()
    pico.left = LEFT_HAND + [0.0, 0.0, -0.4]
    for _ in range(100):
        now += DT
        q, dq, _ = t.step(now, pico.frame())
        assert np.max(np.abs(q - q_prev)) <= C.JOINT_SPEED * DT + 1e-9
        assert np.max(np.abs(dq)) <= C.JOINT_SPEED + 1e-9
        q_prev = q


def test_a_sudden_hand_jump_starts_the_arm_gently_and_without_speed_steps(kin):
    """The joint command is smoothed (critically damped, JOINT_SMOOTH_HZ): no jerk the robot would shake at."""
    t, pico, now = started(kin)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.05]               # hand 5 cm forward in one frame
    dqs = []
    for _ in range(150):
        now += DT
        q, dq, _ = t.step(now, pico.frame())
        dqs.append(dq)
    dqs = np.array(dqs)
    assert np.max(np.abs(dqs[0])) < 0.5 * np.max(np.abs(dqs))         # starts slowly ...
    assert np.max(np.abs(np.diff(dqs, axis=0))) < 0.5 * np.max(np.abs(dqs))   # ... with no speed steps
    p0, _ = tip(kin, "left", INIT)
    assert tip(kin, "left", q)[0] - p0 == pytest.approx([0.0, 0.05, 0.0], abs=2e-3)   # and gets there
    assert np.max(np.abs(dqs[-1])) < 0.01                              # and stops


@pytest.mark.parametrize("trigger, want", [(1.0, CLOSED), (0.5, (OPEN + CLOSED) / 2), (0.0, OPEN)])
def test_the_trigger_sets_how_far_the_gripper_closes(kin, trigger, want):
    t, pico, now = started(kin)
    pico.right_trigger = trigger
    now, (_, _, grip) = run(t, pico, now, 1.0)
    assert grip == pytest.approx([OPEN, want])


# ---- stopping --------------------------------------------------------------------------------------------------------
def test_pressing_the_combo_again_stops_and_the_robot_holds(kin, monkeypatch):
    monkeypatch.setattr(C, "STOP_ACTION", "hold")
    t, pico, now = started(kin)
    now, _ = run(t, pico, now, DT, combo=True)
    assert t.state == "paused"
    now, (q_held, _, _) = run(t, pico, now, DT)
    pico.left = LEFT_HAND + [0.0, 0.1, 0.0]
    pico.right_trigger = 1.0
    now, (q, dq, grip) = run(t, pico, now, 0.5)
    assert q == pytest.approx(q_held)
    assert dq == pytest.approx(np.zeros(14))
    assert grip == pytest.approx([OPEN, OPEN])


def test_restarting_continues_from_where_the_robot_is_without_a_jump(kin, monkeypatch):
    monkeypatch.setattr(C, "STOP_ACTION", "hold")
    t, pico, now = started(kin)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.05]
    now, _ = run(t, pico, now, 1.0)
    now, _ = run(t, pico, now, DT, combo=True)             # stop
    now, (q_held, _, _) = run(t, pico, now, DT)
    pico.left = LEFT_HAND + [0.1, 0.1, 0.1]                 # hand wanders off while stopped
    now, _ = run(t, pico, now, 0.3)
    now, _ = run(t, pico, now, DT, combo=True)             # start again
    now, (q, _, _) = run(t, pico, now, 0.3)
    assert t.state == "active"
    for side in ("left", "right"):                         # the grippers do not move at the restart ...
        (p0, R0), (p1, R1) = tip(kin, side, q_held), tip(kin, side, q)
        assert np.linalg.norm(p1 - p0) < 5e-4 and np.abs(R1 - R0).max() < 5e-3
    assert q == pytest.approx(q_held, abs=0.01)            # ... and the joints barely (the elbow may settle)
    p_held, _ = tip(kin, "left", q_held)
    pico.left = pico.left + [0.0, 0.0, -0.03]               # and follows from there
    now, (q, _, _) = run(t, pico, now, 1.0)
    assert tip(kin, "left", q)[0] - p_held == pytest.approx([0.0, 0.03, 0.0], abs=2e-3)


def test_losing_the_pico_stops_the_teleop(kin):
    t, pico, now = started(kin)
    now, (q_last, _, _) = run(t, pico, now, DT)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.1]
    now, (q, _, _) = run(t, pico, now, C.XR_STALE + 0.1, fresh=False)   # no new PICO data
    assert t.state == "paused"
    assert "PICO" in t.message


def test_after_the_pico_comes_back_the_combo_continues(kin):
    t, pico, now = started(kin)
    now, _ = run(t, pico, now, C.XR_STALE + 0.1, fresh=False)
    now, _ = run(t, pico, now, 0.1)                        # data again
    assert t.state == "paused"
    assert "lost" not in t.message
    now, _ = run(t, pico, now, DT, combo=True)
    assert t.state == "active"


# ---- controller tracking ---------------------------------------------------------------------------------------------
def untracked(frame, side="right"):
    setattr(frame, f"{side}_pose", [0.0] * 7)              # what the SDK reports for a controller it has no pose for
    return frame


def test_the_combo_does_not_start_with_an_untracked_controller(kin):
    t, pico = Teleop(kin, INIT, [OPEN, OPEN], now=0.0), Pico()
    now, _ = run(t, pico, C.INIT_MOVE_MIN_TIME, 0.1)
    now += DT
    t.step(now, untracked(pico.frame(combo=True)))
    assert t.state == "ready"
    assert "controller" in t.message


def test_losing_a_controller_stops_the_teleop_and_the_robot_holds(kin):
    t, pico, now = started(kin)
    now, (q_held, _, _) = run(t, pico, now, DT)
    now += DT
    q, dq, _ = t.step(now, untracked(pico.frame(), "left"))
    assert t.state == "paused"
    assert "controller" in t.message
    assert q == pytest.approx(q_held)


# ---- start/stop combo: LEFT MENU + RIGHT TRIGGER ---------------------------------------------------------------------
def at_ready(kin):
    t, pico = Teleop(kin, INIT, [OPEN, OPEN], now=0.0), Pico()
    now, _ = run(t, pico, C.INIT_MOVE_MIN_TIME, 0.1)
    assert t.state == "ready"
    return t, pico, now


def test_left_menu_alone_or_right_trigger_alone_does_not_start(kin):
    t, pico, now = at_ready(kin)
    now, _ = run(t, pico, now, 0.2, menu=True)
    pico.right_trigger = 1.0
    now, _ = run(t, pico, now, 0.2)
    assert t.state == "ready"


def test_pulling_the_right_trigger_to_start_does_not_close_the_right_gripper(kin):
    t, pico, now = at_ready(kin)
    now, (_, _, grip) = run(t, pico, now, 0.1, combo=True)          # menu + trigger held a moment
    assert t.state == "active"
    pico.right_trigger = 1.0
    now, (_, _, grip) = run(t, pico, now, 0.5)                       # menu released, trigger still pulled
    assert grip == pytest.approx([OPEN, OPEN])
    pico.right_trigger = 0.0
    now, (_, _, grip) = run(t, pico, now, 0.2)                       # trigger released: now it drives the gripper
    pico.right_trigger = 1.0
    now, (_, _, grip) = run(t, pico, now, 0.5)
    assert grip == pytest.approx([OPEN, CLOSED])


def test_holding_left_menu_to_stop_keeps_the_right_trigger_off_the_gripper(kin, monkeypatch):
    monkeypatch.setattr(C, "STOP_ACTION", "hold")
    t, pico, now = started(kin)
    now, _ = run(t, pico, now, 0.1, menu=True)                        # LEFT MENU first ...
    for trig in (0.1, 0.2, 0.3, 0.4):                                 # ... then the trigger is pulled
        pico.right_trigger = trig
        now, (_, _, grip) = run(t, pico, now, 0.05, menu=True)
    assert t.state == "active"
    assert grip == pytest.approx([OPEN, OPEN])
    pico.right_trigger = 1.0
    now, (_, _, grip) = run(t, pico, now, DT, menu=True)
    assert t.state == "paused"
    assert grip == pytest.approx([OPEN, OPEN])


def test_stopping_while_holding_an_object_keeps_it_held_through_a_restart(kin, monkeypatch):
    monkeypatch.setattr(C, "STOP_ACTION", "hold")
    t, pico, now = started(kin)
    pico.right_trigger = 1.0
    now, _ = run(t, pico, now, 0.5)                                   # right gripper closed on something
    now, (_, _, grip) = run(t, pico, now, DT, combo=True)            # stop
    assert t.state == "paused"
    pico.right_trigger = 0.0
    now, (_, _, grip) = run(t, pico, now, 0.3)                        # trigger released while stopped
    assert grip == pytest.approx([OPEN, CLOSED])
    now, _ = run(t, pico, now, DT, combo=True)                        # start again (the combo pulls the trigger)
    pico.right_trigger = 1.0
    now, (_, _, grip) = run(t, pico, now, 0.3)
    assert t.state == "active"
    assert grip == pytest.approx([OPEN, CLOSED])                      # still held
    pico.right_trigger = 0.0
    now, (_, _, grip) = run(t, pico, now, 0.5)                        # letting go after the combo ...
    assert grip == pytest.approx([OPEN, CLOSED])                      # ... does not drop it
    for trig in (0.5, 1.0):                                           # squeeze again: the trigger takes over
        pico.right_trigger = trig
        now, _ = run(t, pico, now, 0.1)
    pico.right_trigger = 0.0
    now, (_, _, grip) = run(t, pico, now, 0.5)
    assert grip == pytest.approx([OPEN, OPEN])                        # released on purpose: opens


def test_after_a_restart_a_gripper_waits_until_its_trigger_reaches_it(kin, monkeypatch):
    monkeypatch.setattr(C, "STOP_ACTION", "hold")
    t, pico, now = started(kin)
    pico.left_trigger = 1.0
    now, _ = run(t, pico, now, 0.5)                                   # left gripper closed
    now, _ = run(t, pico, now, DT, combo=True)                        # stop
    pico.left_trigger = 0.0
    now, _ = run(t, pico, now, 0.2)
    now, _ = run(t, pico, now, DT, combo=True)                        # start again, left trigger released
    now, (_, _, grip) = run(t, pico, now, 0.3)
    assert grip[0] == pytest.approx(CLOSED)                           # holds: the trigger is far from it
    for trig in (0.3, 0.6, 0.9, 1.0):                                 # squeeze up to the gripper's position
        pico.left_trigger = trig
        now, (_, _, grip) = run(t, pico, now, 0.05)
    pico.left_trigger = 0.5
    now, (_, _, grip) = run(t, pico, now, 0.5)
    assert grip[0] == pytest.approx((OPEN + CLOSED) / 2)              # from then on it follows


# ---- smoothing -------------------------------------------------------------------------------------------------------
def test_tracking_noise_on_still_hands_barely_moves_the_grippers(kin):
    t, pico, now = started(kin)
    rng = np.random.default_rng(1)
    tips = []
    for _ in range(300):                                   # 3 s of a still hand with 2 mm of tracking noise
        pico.left = LEFT_HAND + rng.normal(0, 0.002, 3)
        now += DT
        q, _, _ = t.step(now, pico.frame())
        tips.append(tip(kin, "left", q)[0])
    tips = np.array(tips[100:])
    assert np.sqrt(np.mean(np.sum((tips - tips.mean(axis=0)) ** 2, axis=1))) < 0.0008


# ---- base and lift from the joysticks and X/Y (as in NVIDIA GR00T's PICO teleop) ------------------------------------
def with_sticks(frame, left=(0.0, 0.0), right=(0.0, 0.0), **buttons):
    frame.left_axis, frame.right_axis = list(left), list(right)
    frame.buttons.update(buttons)
    return frame


@pytest.mark.parametrize("left, right, want", [
    ((0.0, 1.0), (0.0, 0.0), (0.5, 0.0, 0.0)),            # left stick forward: drive forward 0.5 m/s
    ((-1.0, 0.0), (0.0, 0.0), (0.0, 0.5, 0.0)),           # left stick left: strafe left
    ((0.0, 0.0), (1.0, 0.0), (0.0, 0.0, -1.0)),           # right stick right: turn right 1 rad/s
    ((0.0, 0.55), (0.0, 0.0), (0.25, 0.0, 0.0)),          # past the 0.1 dead zone, rescaled: (0.55-0.1)/0.9 * 0.5
    ((0.05, 0.08), (0.09, 0.0), (0.0, 0.0, 0.0)),         # inside the dead zone: nothing
])
def test_the_joysticks_drive_the_base_while_teleop_runs(kin, left, right, want):
    t, pico, now = started(kin)
    now += DT
    t.step(now, with_sticks(pico.frame(), left, right))
    assert t.base_cmd == pytest.approx(want)


def test_the_joysticks_do_nothing_while_stopped(kin):
    t, pico, now = started(kin)
    now, _ = run(t, pico, now, DT, combo=True)            # stop
    now += DT
    t.step(now, with_sticks(pico.frame(), (0.0, 1.0), (1.0, 0.0)))
    assert t.base_cmd == pytest.approx((0.0, 0.0, 0.0))


def test_y_raises_and_x_lowers_the_lift_from_its_measured_height(kin):
    t, pico, now = started(kin)
    t.measured_height = 0.5
    assert t.lift_target is None                          # untouched until Y or X is pressed
    for _ in range(50):                                   # hold Y for 0.5 s at 0.2 m/s
        now += DT
        t.step(now, with_sticks(pico.frame(), Y=True))
    assert t.lift_target == pytest.approx(0.6, abs=1e-6)
    for _ in range(100):                                  # hold X for 1 s
        now += DT
        t.step(now, with_sticks(pico.frame(), X=True))
    assert t.lift_target == pytest.approx(0.4, abs=1e-6)


def test_the_lift_stays_within_its_range(kin):
    t, pico, now = started(kin)
    t.measured_height = rc.HEIGHT_MAX - 0.01
    for _ in range(50):
        now += DT
        t.step(now, with_sticks(pico.frame(), Y=True))
    assert t.lift_target == pytest.approx(rc.HEIGHT_MAX)


# ---- stopping returns the arms to the start pose (STOP_ACTION = "home", the default) ---------------------------------
def test_stopping_sends_the_arms_back_to_the_start_pose(kin):
    assert C.STOP_ACTION == "home"
    t, pico, now = started(kin)
    pico.left = LEFT_HAND + [0.0, 0.1, -0.1]
    pico.right_trigger = 1.0
    now, _ = run(t, pico, now, 1.5)                        # arm moved, right gripper closed on something
    now, (q_stop, _, grip_stop) = run(t, pico, now, DT, combo=True)
    assert t.state == "returning_to_start"
    now, (q, dq, grip) = run(t, pico, now, 6.0)
    assert t.state == "ready"
    assert q == pytest.approx(INIT, abs=1e-9)
    assert dq == pytest.approx(np.zeros(14))
    assert grip == pytest.approx(grip_stop)                # the grippers stay as they were: nothing is dropped


def test_the_way_back_is_smooth_and_within_the_speed_limit(kin):
    t, pico, now = started(kin)
    pico.left = LEFT_HAND + [0.1, 0.1, -0.1]
    now, _ = run(t, pico, now, 1.5)
    now, (q_prev, _, _) = run(t, pico, now, DT, combo=True)
    for _ in range(300):
        now += DT
        q, dq, _ = t.step(now, pico.frame())
        assert np.max(np.abs(q - q_prev)) <= C.INIT_MOVE_SPEED * 1.6 * DT + 1e-9   # cosine profile: peak 1.57x mean
        q_prev = q


def test_the_combo_does_nothing_while_the_arms_return(kin):
    t, pico, now = started(kin)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.1]
    now, _ = run(t, pico, now, 1.0)
    now, _ = run(t, pico, now, DT, combo=True)            # stop
    now, _ = run(t, pico, now, 0.3)
    now, _ = run(t, pico, now, DT, combo=True)            # pressed again during the way back
    assert t.state == "returning_to_start"


def test_after_the_return_the_combo_starts_again_from_the_start_pose(kin):
    t, pico, now = started(kin)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.1]
    now, _ = run(t, pico, now, 1.0)
    now, _ = run(t, pico, now, DT, combo=True)
    now, _ = run(t, pico, now, 6.0)
    now, _ = run(t, pico, now, DT, combo=True)            # start again, hand still 10 cm forward: that is the new zero
    now, (q, _, _) = run(t, pico, now, 0.5)
    assert t.state == "active"
    assert q == pytest.approx(INIT, abs=1e-4)


# ---- forward reach calibration (hold B in "ready", push both hands forward as far as you can, release) ---------------
def calibrate(t, pico, now, reach):
    base_l, base_r = pico.left.copy(), pico.right.copy()
    path = list(np.linspace(0, reach, 40)) + list(np.linspace(reach, 0, 40))
    for d in path:                                         # PICO z is backward: forward is -z
        pico.left, pico.right = base_l + [0, 0, -d], base_r + [0, 0, -d]
        now += DT
        f = pico.frame(); f.buttons["B"] = True
        t.step(now, f)
    now += DT
    t.step(now, pico.frame())                              # B released
    return now


def test_reach_calibration_sets_the_forward_scale(kin):
    t, pico, now = at_ready(kin)
    now = calibrate(t, pico, now, 0.30)
    assert t.forward_scale == pytest.approx(kin.forward_reach() / 0.30, rel=0.02)
    assert t.calibrated is True
    assert "scale" in t.message


def test_a_too_short_reach_is_ignored(kin):
    t, pico, now = at_ready(kin)
    now = calibrate(t, pico, now, 0.05)
    assert t.forward_scale == pytest.approx(1.0)
    assert t.calibrated is False


def test_the_forward_scale_is_used_after_start(kin):
    t, pico = Teleop(kin, INIT, [OPEN, OPEN], now=0.0, forward_scale=1.5), Pico()
    now, _ = run(t, pico, C.INIT_MOVE_MIN_TIME, 0.1)
    now, _ = run(t, pico, now, DT, combo=True)
    now, _ = run(t, pico, now, DT)
    p0, _ = tip(kin, "left", INIT)
    pico.left = LEFT_HAND + [0.0, 0.0, -0.1]               # hand 10 cm forward ...
    now, (q, _, _) = run(t, pico, now, 2.0)
    assert tip(kin, "left", q)[0] - p0 == pytest.approx([0.0, 0.15, 0.0], abs=3e-3)   # ... gripper 15 cm


def test_a_steadily_moving_hand_is_followed_with_less_delay_thanks_to_the_speed_feed_forward(kin, monkeypatch):
    def lag(ff_hz):
        monkeypatch.setattr(C, "JOINT_SMOOTH_FF_HZ", ff_hz)
        t, pico, now = started(kin)
        p0, _ = tip(kin, "left", INIT)
        for k in range(100):                               # hand forward at 0.15 m/s for 1 s
            pico.left = LEFT_HAND + [0.0, 0.0, -0.0015 * (k + 1)]
            now += DT
            q, _, _ = t.step(now, pico.frame())
        return 0.15 - (tip(kin, "left", q)[0] - p0)[1]
    assert C.JOINT_SMOOTH_FF_HZ > 0
    assert lag(C.JOINT_SMOOTH_FF_HZ) < 0.7 * lag(0.0)
