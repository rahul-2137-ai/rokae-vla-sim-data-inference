"""The main loop and the PC address shown for the XRoboToolkit app, with stand-ins for the robot and the PICO."""
import io
import ipaddress

import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop.cli import pc_address, run_loop
from pico_teleop.kinematics import ArmKinematics
from pico_teleop.teleop import Teleop
from pico_teleop.xr import BUTTONS, XrFrame


class FakeRobot:
    def __init__(self):
        self.sent = []

    def send(self, q, dq, grip):
        self.sent.append((np.array(q), np.array(grip)))

    def state_age(self):
        return 0.0


class FakePico:
    def __init__(self):
        self.n = 0

    def read(self):
        self.n += 1
        return XrFrame(stamp_ns=self.n, head_pose=[0, 1.6, 0, 0, 0, 0, 1],
                       left_pose=[-0.2, 1.0, -0.3, 0, 0, 0, 1], right_pose=[0.2, 1.0, -0.3, 0, 0, 0, 1],
                       buttons={b: False for b in BUTTONS})


def test_run_loop_sends_a_command_every_tick_and_reports_state_changes():
    teleop = Teleop(ArmKinematics(), C.INIT_POSE, [rc.GRIPPER_OPEN] * 2, now=0.0)
    teleop._T = 0.2                                        # short move to the start pose, to keep the test quick
    robot, out = FakeRobot(), io.StringIO()
    run_loop(robot, FakePico(), teleop, rate=100.0, duration=0.5, out=out)
    assert 40 <= len(robot.sent) <= 55                     # ~100 Hz for 0.5 s
    assert robot.sent[-1][0] == pytest.approx(C.INIT_POSE)
    assert "ready" in out.getvalue()


def test_pc_address_is_an_ipv4_address():
    ipaddress.IPv4Address(pc_address())


def test_the_calibration_file_round_trips(tmp_path):
    from pico_teleop.cli import load_calibration, save_calibration
    path = tmp_path / "teleop_calibration.json"
    assert load_calibration(path) == {}
    save_calibration(path, forward_scale=1.37)
    assert load_calibration(path)["forward_scale"] == pytest.approx(1.37)
