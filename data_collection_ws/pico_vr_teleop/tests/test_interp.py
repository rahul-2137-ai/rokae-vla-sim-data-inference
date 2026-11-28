"""CommandInterpolator: the command sent between control ticks."""
import numpy as np
import pytest

from pico_teleop.interp import CommandInterpolator

T = 0.01


def test_the_first_command_is_sent_as_it_is():
    it = CommandInterpolator(T)
    it.push(1.0, [0.3, -0.2], [5.0, 5.0], [0.1])
    for t in (1.0, 1.004, 1.5):
        q, dq, g = it.at(t)
        assert q == pytest.approx([0.3, -0.2]) and dq == pytest.approx([0.0, 0.0]) and g == pytest.approx([0.1])


def test_a_steady_move_is_followed_exactly_one_tick_later():
    it, v = CommandInterpolator(T), np.array([0.8, -1.5])
    it.push(0.0, [0.0, 0.0], v, [0.0])
    for k in range(1, 20):                                     # commands on the ramp q = v t
        it.push(k * T, v * k * T, v, [0.0])
        if k >= 2:
            for f in (0.0, 0.25, 0.5, 0.9):                    # in between: on the same ramp, one tick behind
                t = (k + f) * T
                q, dq, _ = it.at(t)
                assert q == pytest.approx(v * (t - T), abs=1e-9)
                assert dq == pytest.approx(v, abs=1e-9)


def test_position_and_speed_stay_continuous_when_a_new_command_arrives():
    rng = np.random.default_rng(0)
    it = CommandInterpolator(T)
    it.push(0.0, [0.0] * 3, [0.0] * 3, [0.0])
    for k in range(1, 50):
        t = k * T + rng.uniform(-0.001, 0.001)                 # jittery ticks, as from a Python loop
        before = it.at(t)
        it.push(t, rng.normal(size=3) * 0.05, rng.normal(size=3), [0.0])
        after = it.at(t)
        assert after[0] == pytest.approx(before[0], abs=1e-12)
        assert after[1] == pytest.approx(before[1], abs=1e-12)


def test_the_new_command_is_reached_one_period_after_it_arrives():
    it = CommandInterpolator(T)
    it.push(0.0, [0.0], [0.0], [0.0])
    it.push(T, [0.1], [0.0], [0.4])
    q, dq, g = it.at(2 * T)
    assert q == pytest.approx([0.1]) and dq == pytest.approx([0.0]) and g == pytest.approx([0.4])
    q, _, g = it.at(1.5 * T)                                   # half way: half way (symmetric curve), gripper too
    assert q == pytest.approx([0.05]) and g == pytest.approx([0.2])


def test_a_late_command_goes_on_at_its_speed_briefly_then_holds():
    it = CommandInterpolator(T, grace=0.5)
    it.push(0.0, [0.0], [0.0], [0.0])
    it.push(T, [0.1], [2.0], [0.0])                            # reached at 2T, moving at 2 rad/s
    q, dq, _ = it.at(2 * T + 0.002)
    assert q == pytest.approx([0.1 + 2.0 * 0.002]) and dq == pytest.approx([2.0])
    for t in (2 * T + 0.006, 2 * T + 1.0):                     # past the grace (0.5 T = 5 ms): held, speed 0
        q, dq, _ = it.at(t)
        assert q == pytest.approx([0.1 + 2.0 * 0.005]) and dq == pytest.approx([0.0])


def test_the_period_follows_the_time_between_commands():
    it = CommandInterpolator(T)
    for k in range(200):                                       # 30 Hz, e.g. a dataset replayed at its own rate
        it.push(k / 30.0, [0.0], [0.0], [0.0])
    assert it.period == pytest.approx(1 / 30.0, rel=1e-3)
    it.push(200 / 30.0 + 5.0, [0.0], [0.0], [0.0])            # a long pause (teleop not sending) is not a period
    assert it.period == pytest.approx(1 / 30.0, rel=1e-3)


def test_the_arm_command_stays_within_the_joint_limits():
    it = CommandInterpolator(T, lo=[-1.0], hi=[1.0])
    it.push(0.0, [0.99], [0.0], [0.0])
    it.push(T, [0.99], [3.0], [0.0])                           # arriving fast at the limit: the curve would overshoot
    for f in np.linspace(0.0, 1.5, 31):
        assert it.at(T + f * T)[0][0] <= 1.0
