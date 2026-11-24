"""Robot message types (DDS IDL structs).

Motor order in LowState_ / LowCmd_ (see robot_sdk.robot_config.JointIndex):
    0-6   left arm  J1..J7
    7-13  right arm J1..J7
Motor order in GripperState_ / GripperCmd_ (see robot_sdk.robot_config.GripperIndex):
    0     left gripper   (jaw angle: -0.4363 rad = open, 0 = closed)
    1     right gripper
"""
from dataclasses import dataclass, field

import cyclonedds.idl as idl
import cyclonedds.idl.types as types

NUM_MOTOR = 14
NUM_GRIPPER = 2


@dataclass
class MotorCmd_(idl.IdlStruct, typename="robot_msgs::msg::dds_::MotorCmd_"):
    """Command for one joint. Applied torque = tau + kp * (q - q_now) + kd * (dq - dq_now)."""
    mode: types.uint8 = 0       # 1 = enabled, 0 = disabled (zero torque)
    q: types.float32 = 0.0      # target position [rad]
    dq: types.float32 = 0.0     # target velocity [rad/s]
    tau: types.float32 = 0.0    # feed-forward torque [N*m]
    kp: types.float32 = 0.0     # position gain [N*m/rad]
    kd: types.float32 = 0.0     # velocity gain [N*m*s/rad]


@dataclass
class MotorState_(idl.IdlStruct, typename="robot_msgs::msg::dds_::MotorState_"):
    """Measured state of one joint."""
    mode: types.uint8 = 0       # mode of the command currently applied
    q: types.float32 = 0.0      # position [rad]
    dq: types.float32 = 0.0     # velocity [rad/s]
    ddq: types.float32 = 0.0    # acceleration [rad/s^2]
    tau_est: types.float32 = 0.0  # torque applied by the motor [N*m]


@dataclass
class LowCmd_(idl.IdlStruct, typename="robot_msgs::msg::dds_::LowCmd_"):
    motor_cmd: types.array[MotorCmd_, NUM_MOTOR] = field(default_factory=lambda: [MotorCmd_() for _ in range(NUM_MOTOR)])


@dataclass
class LowState_(idl.IdlStruct, typename="robot_msgs::msg::dds_::LowState_"):
    tick: types.uint32 = 0      # robot time [ms]
    motor_state: types.array[MotorState_, NUM_MOTOR] = field(default_factory=lambda: [MotorState_() for _ in range(NUM_MOTOR)])


@dataclass
class GripperCmd_(idl.IdlStruct, typename="robot_msgs::msg::dds_::GripperCmd_"):
    motor_cmd: types.array[MotorCmd_, NUM_GRIPPER] = field(default_factory=lambda: [MotorCmd_() for _ in range(NUM_GRIPPER)])


@dataclass
class GripperState_(idl.IdlStruct, typename="robot_msgs::msg::dds_::GripperState_"):
    tick: types.uint32 = 0      # robot time [ms]
    motor_state: types.array[MotorState_, NUM_GRIPPER] = field(default_factory=lambda: [MotorState_() for _ in range(NUM_GRIPPER)])


@dataclass
class HeightCmd_(idl.IdlStruct, typename="robot_msgs::msg::dds_::HeightCmd_"):
    height: types.float32 = 0.0  # target lift height [m], 0 (lowest) to 1 (highest)


@dataclass
class BaseState_(idl.IdlStruct, typename="robot_msgs::msg::dds_::BaseState_"):
    """Mobile base pose and velocity, plus the lift."""
    tick: types.uint32 = 0      # robot time [ms]
    x: types.float32 = 0.0      # position in the odometry/world frame [m]
    y: types.float32 = 0.0
    yaw: types.float32 = 0.0    # heading [rad], counter-clockwise positive
    vx: types.float32 = 0.0     # velocity in the robot frame: forward [m/s]
    vy: types.float32 = 0.0     # left [m/s]
    wz: types.float32 = 0.0     # turn rate [rad/s]
    height: types.float32 = 0.0   # lift height [m]
    dheight: types.float32 = 0.0  # lift velocity [m/s]


__all__ = ["NUM_MOTOR", "NUM_GRIPPER", "MotorCmd_", "MotorState_", "LowCmd_", "LowState_",
           "GripperCmd_", "GripperState_", "HeightCmd_", "BaseState_"]
