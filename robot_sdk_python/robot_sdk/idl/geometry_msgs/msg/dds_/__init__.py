"""geometry_msgs types, laid out exactly like ROS 2's geometry_msgs/msg/Twist."""
from dataclasses import dataclass, field

import cyclonedds.idl as idl
import cyclonedds.idl.types as types


@dataclass
class Vector3_(idl.IdlStruct, typename="geometry_msgs::msg::dds_::Vector3_"):
    x: types.float64 = 0.0
    y: types.float64 = 0.0
    z: types.float64 = 0.0


@dataclass
class Twist_(idl.IdlStruct, typename="geometry_msgs::msg::dds_::Twist_"):
    """cmd_vel: linear.x forward [m/s], linear.y left [m/s], angular.z turn [rad/s], in the robot frame."""
    linear: Vector3_ = field(default_factory=Vector3_)
    angular: Vector3_ = field(default_factory=Vector3_)


__all__ = ["Vector3_", "Twist_"]
