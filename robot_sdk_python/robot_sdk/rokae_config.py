"""Robot constants for the LinearBot with two ROKAE AR5 arms (AR5-5_08, 7 DoF each) and YUBI grippers.

Same names, topics and message layout as robot_sdk.robot_config (the Nero arms), so a client switches robots by
importing this module instead (or with robot_sdk.load_robot_config("rokae")). What differs: joint limits, per-joint
torque limits and gains, and the gripper's closed position and grip torque.
Values from umi_env/sim/physics_v2/build_fixed/scene.xml (see umi_env/sim/robot_rokae/README.md for their sources:
ranges are the datasheet range intersected with ROKAE's URDF, torque limits are the URDF 'effort', gains are assumed).
"""
from enum import IntEnum

ROBOT_NAME = "rokae"

# ---- topics (same as robot_config) ---------------------------------------------------------------------------------
TOPIC_LOW_STATE = "rt/low_state"            # LowState_      robot -> you: arm joint state (left arm, then right)
TOPIC_LOW_CMD = "rt/low_cmd"                # LowCmd_        you -> robot: arm joint commands
TOPIC_GRIPPER_STATE = "rt/gripper_state"    # GripperState_  robot -> you: gripper state (left, then right)
TOPIC_GRIPPER_CMD = "rt/gripper_cmd"        # GripperCmd_    you -> robot: gripper commands
TOPIC_CMD_VEL = "rt/cmd_vel"                # Twist_         you -> robot: mobile base velocity (robot frame)
TOPIC_CONTROL_HEIGHT = "rt/control_height"  # HeightCmd_     you -> robot: lift height target
TOPIC_BASE_STATE = "rt/base_state"          # BaseState_     robot -> you: base pose/velocity + lift height

# ---- network defaults for the simulator ----------------------------------------------------------------------------
SIM_DOMAIN_ID = 1
SIM_INTERFACE = "lo"

# ---- camera stream (ZeroMQ, robot_sdk.camera): what CameraClient(cameras=CAMERA_NAMES) subscribes to ---------------
# umi_head_cam: the UMI head camera on the torso (the head view of the UMI data collection), instead of head_cam
CAMERA_NAMES = ("umi_head_cam", "left_hand_cam", "right_hand_cam")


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
#                J1 +-178 deg         J2 +-120 deg       J3 +-178 deg         J4 -60..145 deg
_ARM_LIMITS = [(-3.10669, 3.10669), (-2.0944, 2.0944), (-3.10669, 3.10669), (-1.0472, 2.5307),
               (-3.10669, 3.10669), (-0.8727, 0.8727), (-0.8727, 0.8727)]
#                J5 +-178 deg         J6 +-50 deg        J7 +-50 deg (ROKAE's URDF; the datasheet says +-60 / +-90)
JOINT_LIMITS = _ARM_LIMITS + _ARM_LIMITS     # (lower, upper) [rad]
_TAU_MAX = [108.0, 108.0, 66.0, 66.0, 19.0, 19.0, 19.0]          # N*m (gravity compensation counts against it)
_KP = [900.0, 900.0, 500.0, 500.0, 120.0, 120.0, 120.0]          # gains of the model's position servos:
_KD = [48.35, 48.85, 23.1, 24.45, 3.856, 3.847, 3.931]           # a good default (critically damped at home)
JOINT_TAU_MAX = _TAU_MAX + _TAU_MAX
JOINT_KP = _KP + _KP
JOINT_KD = _KD + _KD


# ---- grippers: order in GripperState_.motor_state / GripperCmd_.motor_cmd -----------------------------------------
class GripperIndex(IntEnum):
    Left = 0
    Right = 1


NUM_GRIPPER = 2
GRIPPER_JOINT_NAMES = ["left_jaw_left", "right_jaw_left"]   # the driven jaw; the other jaw mirrors it
GRIPPER_OPEN = -0.436332     # rad (finger pads ~88 mm apart)
GRIPPER_CLOSED = 0.08        # rad (the pad tips meet)
GRIPPER_LIMITS = (GRIPPER_OPEN, GRIPPER_CLOSED)
GRIPPER_TAU_MAX = 2.5        # N*m (about 40 N at the pads; an assumed value, see physics_v2/README.md)
GRIPPER_KP, GRIPPER_KD = 60.0, 1.0

# ---- base and lift (same LinearBot as robot_config) ----------------------------------------------------------------
# The default AR5 simulation has the base and lift fixed at their start pose: rt/cmd_vel and rt/control_height are
# then ignored and rt/base_state reports the fixed pose. Run it with --mobile for a moving base and lift.
MAX_LINEAR_SPEED = 0.8      # m/s, limit on |(vx, vy)|
MAX_ANGULAR_SPEED = 1.2     # rad/s
CMD_VEL_TIMEOUT = 0.5       # s; the base stops if no cmd_vel arrives for this long
HEIGHT_MIN, HEIGHT_MAX = 0.0, 1.0   # m
