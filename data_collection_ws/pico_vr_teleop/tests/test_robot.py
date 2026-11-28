"""RobotIO over real DDS against a fake robot that publishes state and records the commands it gets."""
import time
import types

import pytest

from robot_sdk import rokae_config as rc
from robot_sdk.core.channel import ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import GripperCmd_, GripperState_, LowCmd_, LowState_
from robot_sdk.utils.thread import RecurrentThread
from pico_teleop.robot import RobotIO

Q = [0.1 * i for i in range(14)]
GRIP = [-0.3, 0.05]


def wait_for(cond, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(scope="module")
def robot():
    low, grip = LowState_(), GripperState_()
    for i, q in enumerate(Q):
        low.motor_state[i].q = q
    for g, q in enumerate(GRIP):
        grip.motor_state[g].q = q
    pub_low = ChannelPublisher(rc.TOPIC_LOW_STATE, LowState_); pub_low.Init()
    pub_grip = ChannelPublisher(rc.TOPIC_GRIPPER_STATE, GripperState_); pub_grip.Init()
    got = types.SimpleNamespace(low=[], grip=[])
    sub_low = ChannelSubscriber(rc.TOPIC_LOW_CMD, LowCmd_); sub_low.Init(got.low.append)
    sub_grip = ChannelSubscriber(rc.TOPIC_GRIPPER_CMD, GripperCmd_); sub_grip.Init(got.grip.append)
    loop = RecurrentThread(interval=0.01, target=lambda: (pub_low.Write(low), pub_grip.Write(grip))); loop.Start()
    yield got
    loop.Shutdown()
    for c in (pub_low, pub_grip, sub_low, sub_grip):
        c.Close()


def test_wait_for_state_returns_the_measured_joints_and_grippers(robot):
    io = RobotIO(rc)
    try:
        q, grip = io.wait_for_state(timeout=5.0)
        assert q == pytest.approx(Q, abs=1e-6)
        assert grip == pytest.approx(GRIP, abs=1e-6)
        assert io.state_age() < 0.5
    finally:
        io.close()


def test_send_publishes_position_commands_with_the_robot_gains(robot):
    io = RobotIO(rc, send_rate=0)                          # no interpolation: the command goes out as it is
    try:
        io.wait_for_state(timeout=5.0)
        robot.low.clear(); robot.grip.clear()
        dq = [0.01 * i for i in range(14)]
        assert wait_for(lambda: (io.send(Q, dq, GRIP), robot.low and robot.grip)[1])
        cmd = robot.low[-1].motor_cmd
        assert [c.q for c in cmd] == pytest.approx(Q, abs=1e-6)
        assert [c.dq for c in cmd] == pytest.approx(dq, abs=1e-6)
        assert [c.mode for c in cmd] == [1] * 14
        assert [c.tau for c in cmd] == pytest.approx([0.0] * 14)
        assert [c.kp for c in cmd] == pytest.approx([900, 900, 500, 500, 120, 120, 120] * 2)
        assert [c.kd for c in cmd] == pytest.approx([48.35, 48.85, 23.1, 24.45, 3.856, 3.847, 3.931] * 2, abs=1e-4)
        g = robot.grip[-1].motor_cmd
        assert [c.q for c in g] == pytest.approx(GRIP, abs=1e-6)
        assert [(c.mode, c.kp, c.kd) for c in g] == [(1, 60.0, 1.0), (1, 60.0, 1.0)]
    finally:
        io.close()


def test_interpolated_commands_go_out_at_the_send_rate_and_end_at_the_last_command(robot):
    q1 = [0.5 * (lo + hi) + 0.01 * i for i, (lo, hi) in enumerate(rc.JOINT_LIMITS)]   # within the joint limits
    io = RobotIO(rc, send_rate=500.0)
    try:
        io.wait_for_state(timeout=5.0)
        robot.low.clear()
        time.sleep(0.05)
        assert not robot.low                               # nothing is sent before the first command
        io.send(q1, [0.0] * 14, GRIP)
        time.sleep(0.2)                                    # no new command: the sender keeps sending it
        n = len(robot.low)
        assert n >= 40                                     # ~100 in 0.2 s at 500 Hz (a loaded machine: fewer)
        assert [c.q for c in robot.low[-1].motor_cmd] == pytest.approx(q1, abs=1e-6)
        q2 = [q + 0.05 for q in q1]
        io.send(q2, [0.0] * 14, GRIP)
        time.sleep(0.1)                                    # reached one period (10 ms) later, then held
        assert [c.q for c in robot.low[-1].motor_cmd] == pytest.approx(q2, abs=1e-6)
        assert [c.dq for c in robot.low[-1].motor_cmd] == pytest.approx([0.0] * 14, abs=1e-9)
        between = [m.motor_cmd[0].q for m in robot.low[n:]]
        assert any(q1[0] + 1e-4 < q < q2[0] - 1e-4 for q in between)  # and on the way there, in between
    finally:
        io.close()


def test_wait_for_state_gives_up_when_no_robot_answers():
    cfg = types.SimpleNamespace(**{k: getattr(rc, k) for k in dir(rc) if k.isupper()})
    cfg.TOPIC_LOW_STATE, cfg.TOPIC_GRIPPER_STATE = "rt/test_nobody_low", "rt/test_nobody_grip"
    io = RobotIO(cfg)
    try:
        with pytest.raises(TimeoutError):
            io.wait_for_state(timeout=0.3)
    finally:
        io.close()


def test_base_and_lift_commands_and_the_measured_height():
    from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
    from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_, HeightCmd_
    got = types.SimpleNamespace(vel=[], height=[])
    sub_v = ChannelSubscriber(rc.TOPIC_CMD_VEL, Twist_); sub_v.Init(got.vel.append)
    sub_h = ChannelSubscriber(rc.TOPIC_CONTROL_HEIGHT, HeightCmd_); sub_h.Init(got.height.append)
    pub_b = ChannelPublisher(rc.TOPIC_BASE_STATE, BaseState_); pub_b.Init()
    io = RobotIO(rc)
    try:
        assert wait_for(lambda: (pub_b.Write(BaseState_(height=0.42)), io.base_height() is not None)[1])
        assert io.base_height() == pytest.approx(0.42)
        assert wait_for(lambda: (io.send_base(0.3, -0.1, 0.5), got.vel)[1])
        v = got.vel[-1]
        assert (v.linear.x, v.linear.y, v.angular.z) == pytest.approx((0.3, -0.1, 0.5))
        assert wait_for(lambda: (io.send_height(0.6), got.height)[1])
        assert got.height[-1].height == pytest.approx(0.6)
    finally:
        io.close()
        for c in (sub_v, sub_h, pub_b):
            c.Close()
