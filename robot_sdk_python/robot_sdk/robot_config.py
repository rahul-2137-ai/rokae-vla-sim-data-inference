"""Robot constants for the LinearBot with two AgileX Nero arms: topic names, joint order, limits and default gains
(values from test/sim/native/scene.xml). For the ROKAE AR5 arms use robot_sdk.rokae_config, which has the same names."""
from enum import IntEnum

ROBOT_NAME = "nero"

# ---- topics ------------------------------------------------------------------------------------------------
TOPIC_LOW_STATE = "rt/low_state"            # LowState_      robot -> you: arm joint state (left arm, then right)
TOPIC_LOW_CMD = "rt/low_cmd"                # LowCmd_        you -> robot: arm joint commands
TOPIC_GRIPPER_STATE = "rt/gripper_state"    # GripperState_  robot -> you: gripper state (left, then right)
TOPIC_GRIPPER_CMD = "rt/gripper_cmd"        # GripperCmd_    you -> robot: gripper commands
TOPIC_CMD_VEL = "rt/cmd_vel"                # Twist_         you -> robot: mobile base velocity (robot frame)
TOPIC_CONTROL_HEIGHT = "rt/control_height"  # HeightCmd_     you -> robot: lift height target
TOPIC_BASE_STATE = "rt/base_state"          # BaseState_     robot -> you: base pose/velocity + lift height

# ---- network defaults for the simulator (same convention as unitree_mujoco) --------------------------------------
SIM_DOMAIN_ID = 1
SIM_INTERFACE = "lo"

# ---- camera stream (ZeroMQ, robot_sdk.camera): what CameraClient(cameras=CAMERA_NAMES) subscribes to ---------------
CAMERA_NAMES = ("head_cam", "left_hand_cam", "right_hand_cam")


# ---- arm joints: order in LowState_.motor_state / LowCmd_.motor_cmd ----------------------------------------------
class JointIndex(IntEnum):
    LeftJoint1 = 0
    LeftJoint2 = 1
    LeftJoint3 = 2
    LeftJoint4 = 3
    LeftJoint5 = 4
    LeftJoint6 = 5
    LeftJoint7 = 6
    RightJoint1 = 7
    RightJoint2 = 8
    RightJoint3 = 9
    RightJoint4 = 10
    RightJoint5 = 11
    RightJoint6 = 12
    RightJoint7 = 13


NUM_MOTOR = 14
LEFT_ARM = list(range(0, 7))
RIGHT_ARM = list(range(7, 14))
JOINT_NAMES = [f"left_joint{k}" for k in range(1, 8)] + [f"right_joint{k}" for k in range(1, 8)]   # MuJoCo joints
_ARM_LIMITS = [(-2.70526, 2.70526), (-1.74, 1.74), (-2.75, 2.75), (-1.01, 2.14),
               (-2.75, 2.75), (-0.733038, 0.872665), (-1.5708, 1.5708)]
JOINT_LIMITS = _ARM_LIMITS + _ARM_LIMITS     # (lower, upper) [rad]
ARM_TAU_MAX = 60.0                           # N*m
ARM_KP, ARM_KD = 250.0, 15.0                 # gains of the model's original position servos: a good default
# the same values per joint, in LowCmd_ order: code that uses these works for every robot config
JOINT_TAU_MAX = [ARM_TAU_MAX] * NUM_MOTOR
JOINT_KP = [ARM_KP] * NUM_MOTOR
JOINT_KD = [ARM_KD] * NUM_MOTOR


# ---- grippers: order in GripperState_.motor_state / GripperCmd_.motor_cmd -----------------------------------------
class GripperIndex(IntEnum):
    Left = 0
    Right = 1


NUM_GRIPPER = 2
GRIPPER_JOINT_NAMES = ["left_jaw_left", "right_jaw_left"]   # the driven jaw; the other jaw mirrors it
GRIPPER_OPEN = -0.436332     # rad (finger pads ~88 mm apart)
GRIPPER_CLOSED = 0.0         # rad (pads ~18 mm apart)
GRIPPER_LIMITS = (GRIPPER_OPEN, GRIPPER_CLOSED)
GRIPPER_TAU_MAX = 20.0       # N*m
GRIPPER_KP, GRIPPER_KD = 60.0, 1.0

# ---- base and lift --------------------------------------------------------------------------------------------
MAX_LINEAR_SPEED = 0.8      # m/s, limit on |(vx, vy)|
MAX_ANGULAR_SPEED = 1.2     # rad/s
CMD_VEL_TIMEOUT = 0.5       # s; the base stops if no cmd_vel arrives for this long
HEIGHT_MIN, HEIGHT_MAX = 0.0, 1.0   # m
