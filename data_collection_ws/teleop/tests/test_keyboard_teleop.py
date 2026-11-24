"""TeleopNode over real DDS, against a fake robot that publishes state and records the commands it gets."""
import time

import pytest

from robot_sdk import load_robot_config
from robot_sdk.core.channel import ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import (BaseState_, GripperCmd_, GripperState_, HeightCmd_, LowCmd_,
                                               LowState_)
from robot_sdk.utils.thread import RecurrentThread
from keyboard_teleop import TeleopNode, decode_escape

rc = load_robot_config("rokae")
START = [0.0, 0.5, 0.0, 1.0, 0.0, 0.2, 0.0, 0.1, -0.5, 0.2, 1.2, -0.3, -0.2, 0.1]
GRIP_START = [-0.15, -0.25]
HEIGHT = 0.5


class FakeRobot:
    def __init__(self):
        self.low_cmd, self.gripper_cmd, self.cmd_vel, self.height_cmd = [], [], [], []
        self.pubs = {}
        for topic, typ in ((rc.TOPIC_LOW_STATE, LowState_), (rc.TOPIC_GRIPPER_STATE, GripperState_),
                           (rc.TOPIC_BASE_STATE, BaseState_)):
            self.pubs[topic] = ChannelPublisher(topic, typ); self.pubs[topic].Init()
        self.subs = []
        for topic, typ, sink in ((rc.TOPIC_LOW_CMD, LowCmd_, self.low_cmd),
                                 (rc.TOPIC_GRIPPER_CMD, GripperCmd_, self.gripper_cmd),
                                 (rc.TOPIC_CMD_VEL, Twist_, self.cmd_vel),
                                 (rc.TOPIC_CONTROL_HEIGHT, HeightCmd_, self.height_cmd)):
            s = ChannelSubscriber(topic, typ); s.Init(sink.append); self.subs.append(s)
        self.low, self.grip, self.base = LowState_(), GripperState_(), BaseState_(height=HEIGHT)
        for i, q in enumerate(START):
            self.low.motor_state[i].q = q
        for g, q in enumerate(GRIP_START):
            self.grip.motor_state[g].q = q
        self.loop = RecurrentThread(interval=0.01, target=self.publish_state); self.loop.Start()

    def publish_state(self):
        self.pubs[rc.TOPIC_LOW_STATE].Write(self.low)
        self.pubs[rc.TOPIC_GRIPPER_STATE].Write(self.grip)
        self.pubs[rc.TOPIC_BASE_STATE].Write(self.base)

    def clear(self):
        for sink in (self.low_cmd, self.gripper_cmd, self.cmd_vel, self.height_cmd):
            sink.clear()

    def close(self):
        self.loop.Shutdown()
        for c in list(self.pubs.values()) + self.subs:
            c.Close()


def wait_for(cond, timeout=3.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(scope="module")
def robot():
    r = FakeRobot()
    yield r
    r.close()


@pytest.fixture
def node(robot):
    n = TeleopNode(rc)
    n.wait_for_state(timeout=5.0)
    robot.clear()
    n.start()
    yield n
    n.close()
    robot.clear()


def test_starts_by_holding_the_measured_pose_with_the_robot_gains(robot, node):
    assert wait_for(lambda: robot.low_cmd and robot.gripper_cmd)
    cmd = robot.low_cmd[-1]
    assert [c.q for c in cmd.motor_cmd] == pytest.approx(START, abs=1e-6)
    assert [c.dq for c in cmd.motor_cmd] == pytest.approx([0.0] * 14)
    assert [c.mode for c in cmd.motor_cmd] == [1] * 14
    assert [c.kp for c in cmd.motor_cmd] == pytest.approx([900, 900, 500, 500, 120, 120, 120] * 2)
    assert [c.kd for c in cmd.motor_cmd] == pytest.approx([48.35, 48.85, 23.1, 24.45, 3.856, 3.847, 3.931] * 2,
                                                          abs=1e-4)
    grip = robot.gripper_cmd[-1]
    assert [c.q for c in grip.motor_cmd] == pytest.approx(GRIP_START, abs=1e-6)
    assert [c.mode for c in grip.motor_cmd] == [1, 1]
    assert [c.kp for c in grip.motor_cmd] == pytest.approx([60.0, 60.0])
    assert [c.kd for c in grip.motor_cmd] == pytest.approx([1.0, 1.0])


def test_a_key_press_moves_that_joint_in_the_published_command(robot, node):
    node.press("\t")
    node.press("w")                                        # right arm J2 + 0.02
    assert wait_for(lambda: robot.low_cmd and abs(robot.low_cmd[-1].motor_cmd[8].q - (-0.48)) < 1e-6)
    assert robot.low_cmd[-1].motor_cmd[1].q == pytest.approx(0.5, abs=1e-6)


def test_gripper_key_reaches_the_gripper_command(robot, node):
    node.press("c")                                        # left gripper: -0.15 is nearer closed -> open fully
    assert wait_for(lambda: robot.gripper_cmd and abs(robot.gripper_cmd[-1].motor_cmd[0].q - (-0.436332)) < 1e-5)
    assert robot.gripper_cmd[-1].motor_cmd[1].q == pytest.approx(-0.25, abs=1e-6)


def test_cmd_vel_is_sent_only_after_a_base_key(robot, node):
    time.sleep(0.3)
    assert robot.cmd_vel == []                             # base fixed in the default AR5 sim: stay quiet
    node.press("KEY_UP")
    assert wait_for(lambda: robot.cmd_vel and abs(robot.cmd_vel[-1].linear.x - 0.25) < 1e-9)


def test_close_stops_the_base(robot, node):
    node.press("KEY_LEFT")
    assert wait_for(lambda: robot.cmd_vel and abs(robot.cmd_vel[-1].angular.z - 0.5) < 1e-9)
    node.close()
    assert wait_for(lambda: robot.cmd_vel[-1].angular.z == 0.0 and robot.cmd_vel[-1].linear.x == 0.0)


def test_lift_key_steps_from_the_height_in_base_state(robot, node):
    node.press("KEY_PPAGE")
    assert wait_for(lambda: robot.height_cmd and abs(robot.height_cmd[-1].height - 0.52) < 1e-6)


# ---- escape sequences curses did not turn into a key -----------------------------------------------------------------
def test_a_lone_escape_is_the_esc_key():
    assert decode_escape("") == "\x1b"


@pytest.mark.parametrize("seq, key", [
    ("[A", "KEY_UP"), ("OA", "KEY_UP"), ("[B", "KEY_DOWN"), ("OB", "KEY_DOWN"),
    ("[C", "KEY_RIGHT"), ("OC", "KEY_RIGHT"), ("[D", "KEY_LEFT"), ("OD", "KEY_LEFT"),
    ("[5~", "KEY_PPAGE"), ("[6~", "KEY_NPAGE"), ("[H", "KEY_HOME"), ("OH", "KEY_HOME"), ("[Z", "KEY_BTAB"),
])
def test_arrow_and_page_sequences_become_their_keys(seq, key):
    assert decode_escape(seq) == key


@pytest.mark.parametrize("seq", ["x", "[1;5A", "[15~", "OP"])
def test_other_sequences_are_ignored_instead_of_quitting(seq):
    assert decode_escape(seq) is None                      # Alt+x, Ctrl+Up, F5, F1
