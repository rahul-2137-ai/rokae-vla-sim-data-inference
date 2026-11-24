"""The robot side through robot_sdk: arm and gripper state in, position commands out."""
import time

from robot_sdk.core.channel import ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_, GripperCmd_, GripperState_, HeightCmd_, LowCmd_, LowState_


class RobotIO:
    """Call ChannelFactoryInitialize(domain, interface) before creating one. cfg: robot_sdk.rokae_config."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.low_state = self.gripper_state = self.base_state = None
        self._low_time = None
        self._sub_low = ChannelSubscriber(cfg.TOPIC_LOW_STATE, LowState_); self._sub_low.Init(self._on_low)
        self._sub_grip = ChannelSubscriber(cfg.TOPIC_GRIPPER_STATE, GripperState_); self._sub_grip.Init(self._on_grip)
        self._pub_low = ChannelPublisher(cfg.TOPIC_LOW_CMD, LowCmd_); self._pub_low.Init()
        self._pub_grip = ChannelPublisher(cfg.TOPIC_GRIPPER_CMD, GripperCmd_); self._pub_grip.Init()
        self._sub_base = ChannelSubscriber(cfg.TOPIC_BASE_STATE, BaseState_); self._sub_base.Init(self._on_base)
        self._pub_vel = ChannelPublisher(cfg.TOPIC_CMD_VEL, Twist_); self._pub_vel.Init()
        self._pub_height = ChannelPublisher(cfg.TOPIC_CONTROL_HEIGHT, HeightCmd_); self._pub_height.Init()
        self._twist, self._height = Twist_(), HeightCmd_()
        self._low_cmd, self._grip_cmd = LowCmd_(), GripperCmd_()

    def _on_low(self, msg):
        self.low_state, self._low_time = msg, time.monotonic()

    def _on_grip(self, msg):
        self.gripper_state = msg

    def _on_base(self, msg):
        self.base_state = msg

    def base_height(self):
        """Lift height (m) from rt/base_state, or None before the first."""
        return None if self.base_state is None else float(self.base_state.height)

    def send_base(self, vx, vy, wz):
        """Base velocity in the robot frame (the base stops if this is not sent for 0.5 s)."""
        self._twist.linear.x, self._twist.linear.y, self._twist.angular.z = float(vx), float(vy), float(wz)
        self._pub_vel.Write(self._twist)

    def send_height(self, h):
        self._height.height = float(h)
        self._pub_height.Write(self._height)

    def wait_for_state(self, timeout=5.0):
        """Measured (14 arm joints, 2 grippers) once both have arrived. Raises TimeoutError."""
        t0 = time.monotonic()
        while self.low_state is None or self.gripper_state is None:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"no {self.cfg.TOPIC_LOW_STATE} / {self.cfg.TOPIC_GRIPPER_STATE} from the robot "
                                   f"within {timeout:g} s - is the robot (./rokae_sim.sh) running on the same DDS "
                                   f"domain and interface?")
            time.sleep(0.01)
        return self.arm_q(), self.gripper_q()

    def arm_q(self):
        return [self.low_state.motor_state[i].q for i in range(self.cfg.NUM_MOTOR)]

    def gripper_q(self):
        return [self.gripper_state.motor_state[g].q for g in range(self.cfg.NUM_GRIPPER)]

    def state_tick(self):
        """The robot's clock (ms) in its last arm state, or None."""
        return None if self.low_state is None else int(self.low_state.tick)

    def state_age(self):
        """Seconds since the last arm state (inf before the first)."""
        return float("inf") if self._low_time is None else time.monotonic() - self._low_time

    def send(self, q, dq, grip):
        """Position command for the 14 arm joints (with velocity feed-forward dq) and the 2 grippers."""
        cfg = self.cfg
        for i, c in enumerate(self._low_cmd.motor_cmd):
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(q[i]), float(dq[i]), 0.0, cfg.JOINT_KP[i], cfg.JOINT_KD[i]
        for g, c in enumerate(self._grip_cmd.motor_cmd):
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(grip[g]), 0.0, 0.0, cfg.GRIPPER_KP, cfg.GRIPPER_KD
        self._pub_low.Write(self._low_cmd)
        self._pub_grip.Write(self._grip_cmd)

    def close(self):
        for ch in (self._sub_low, self._sub_grip, self._pub_low, self._pub_grip, self._sub_base, self._pub_vel,
                   self._pub_height):
            ch.Close()
