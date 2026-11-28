"""Constants of the PICO teleop: start pose, frames, speeds and IK settings."""
import numpy as np

# ---- start pose (left J1..J7, right J1..J7, rad) ---------------------------------------------------------------------
# Gripper tips at the same place as in the simulator's home keyframe (0.40 m in front of the torso, 0.19 m below it,
# 0.24 m to each side, pointing forward and down), but with the wrist joints J6/J7 near the middle of their +-0.87 rad
# range so the hands can turn every way. (The home keyframe has left J6 at -0.843, 0.03 rad from its limit.)
# The joint path from the home keyframe to this pose was checked for collisions in the full simulator scene.
INIT_POSE = [0.716, 1.541, 1.537, 2.136, -1.646, -0.028, 0.131,
             2.426, 1.537, -1.538, 2.137, -1.499, 0.029, 0.131]
INIT_MOVE_SPEED = 0.4       # rad/s, fastest joint while moving to the start pose ...
INIT_MOVE_MIN_TIME = 3.0    # s     ... and never faster than this

# ---- frames ----------------------------------------------------------------------------------------------------------
# PICO / XRoboToolkit poses are [x, y, z, qx, qy, qz, qw] in the headset's tracking space: x right, y up, z backward.
R_XR_TO_OP = np.array([[0.0, 0.0, -1.0],      # operator frame: x forward, y left, z up
                       [-1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0]])
R_OP_TO_TORSO = np.array([[0.0, -1.0, 0.0],   # robot torso frame (the IK frame): x right, y forward, z up
                          [1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0]])

# ---- teleop ----------------------------------------------------------------------------------------------------------
RATE = 100.0                # Hz, read PICO -> IK -> joint command
POS_SCALE = 1.0             # gripper moves this many metres per metre of hand motion
JOINT_SPEED = 3.0           # rad/s, fastest any arm joint may move (a hard limit of the IK; the AR5's own
                            # limits are 3.05 to 5.24 rad/s)
GRIP_SPEED = 3.0            # rad/s, gripper command
JOINT_SMOOTH_HZ = 8.0       # the joint command follows the IK through a critically damped filter at this frequency
                            # (0 = off) ...
JOINT_SMOOTH_FF_HZ = 3.0    # ... with the IK's speed, low-passed at this frequency, fed forward (0 = off): steady moves
                            # without the filter's delay. On a real session: fast (> 8 Hz) command motion halved
                            # (0.48 -> 0.25 rad/s) while the gripper followed the hand nearly as closely (19 -> 24 mm p95)
SEND_RATE = 500.0           # Hz: the joint commands are sent this often, interpolated between the RATE ticks (interp.py,
                            # as GR00T's G1 control loop does), so the robot's servo loop gets a smooth command instead
                            # of a step every tick (0 = off: each tick's command is sent once and held). The sim's PD
                            # loop runs at 500 Hz. Costs one tick (10 ms) of delay
XR_STALE = 0.3              # s without new PICO data before teleop pauses itself
START_BUTTONS = ("left_menu", "right_trigger")   # pressed together: start teleop; again: stop
CALIBRATE_BUTTON = "B"      # in "ready": hold it, push both hands forward as far as you can, release (reach scale)
CALIBRATE_MIN_REACH = 0.15  # m: a shorter push is ignored
CALIBRATION_FILE = "teleop_calibration.json"   # the forward scale is saved here (in the folder tele_op.sh runs in)
STOP_ACTION = "home"        # the stop combo: "home" = arms go back to the start pose (grippers unchanged), then the
                            # combo starts again from there; "hold" = arms stay where they are, the combo continues
# hand-pose smoothing (filters.py, One-Euro): cut-off = min_cutoff + beta * speed. Still hand: ~min_cutoff Hz (removes
# tremor and tracking noise); fast hand (0.5 m/s, 2 rad/s): ~8 Hz (little delay)
FILTER_MIN_CUTOFF = 0.5     # Hz
FILTER_BETA = 15.0          # Hz per m/s
FILTER_ROT_MIN_CUTOFF = 0.5 # Hz
FILTER_ROT_BETA = 2.0       # Hz per rad/s
FILTER_D_CUTOFF = 0.5       # Hz, smoothing of the speed estimate itself
# base and lift (as in NVIDIA GR00T's PICO teleop; only while the teleop runs; only the --mobile sim moves them)
BASE_DEADZONE = 0.1         # joystick dead zone; the rest of the range is rescaled to 0..1
BASE_MAX_LINEAR = 0.5       # m/s at full left stick (forward/back, left/right)
BASE_MAX_ANGULAR = 1.0      # rad/s at full right stick (left/right = turn)
LIFT_SPEED = 0.2            # m/s while Y (up) or X (down) is held
GRIP_PICKUP = 0.05          # after a start, a gripper follows its trigger once the trigger comes this close
                            # (fraction of the open..closed range) or passes it

# ---- end-effector tracking (kinematics.py: Pinocchio + pink, one small QP per control tick) ------------------------
EE_POS_COST = 1.0           # cost per metre of gripper-tip position error
EE_ROT_COST = 0.05          # cost per radian of gripper orientation error: far below the position's, so when the
                            # AR5 wrist (J6/J7 only +-50 deg) cannot turn as far as the hand, the gripper still goes
                            # where the hand is and turns as far as it can. Tilting the hand 46 / 92 deg (beyond the
                            # wrist): 2 / 4 mm position drift at 0.05, 8 / 14 mm at 0.1, 140 mm at 1.0 (the old IK)
POSTURE_COST = 1e-3         # tiny posture term in the gripper QP (regularisation only)
POSTURE_GAIN = 1.0          # 1/s: second QP, toward the start pose using only motion that leaves both grippers'
                            # motion unchanged (the elbow swivel): natural elbows without costing gripper accuracy
JOINT_WINDOW = {1: 1.5, 3: 1.5, 5: 1.5}   # J1, J3, J5 (rad) stay this close to the start pose: no flips
# keeping the arms out of the robot's own body (found by checking real sessions' commands in the full sim scene)
JOINT_MAX = {4: 2.40}       # elbow J4: from 2.43 rad on the forearm hits the upper arm (limit 2.53)
ELBOW_MIN_SIDE = 0.12       # m: each elbow stays this far to its side of the torso centre (torso contacts had ~0.08;
                            # normal work ~0.22)
ELBOW_MIN_Y = -0.03         # m: elbows no further back than this (behind it the upper arm hits the column;
                            # -0.06 still let it, in a real session)
ELBOW_WALL_GAIN = 0.5       # how fast an elbow may approach a wall (barrier gain, 0..1]
EE_LM_DAMPING = 3.0         # Levenberg-Marquardt damping of the gripper tasks (as in NVIDIA GR00T's teleop): steps
                            # shrink with large errors, so unreachable targets do not make the arm thrash. On real
                            # sessions it cut fast (> 8 Hz) joint motion by half at no cost in accuracy
# ---- dataset recording for VLA training (./tele_op.sh --data, dataset.py: LeRobot v2.1) -----------------------------
DATA_ROOT = "output"        # a new dataset goes to output/<date_time>/ (in the folder tele_op.sh runs in)
DATA_CAMERAS = ("umi_head_cam", "left_hand_cam", "right_hand_cam")   # the AR5 sim's camera streams (rokae_sim.sh)
DATA_RECORD_BUTTON = "A"    # while the teleop runs: start recording an episode; again: stop and save it
DATA_DISCARD_BUTTON = "B"   # while recording: throw the episode away (B calibrates the reach only in "ready")
DATA_MIN_EPISODE_S = 1.0    # shorter episodes are not saved (e.g. the combo pressed twice by mistake)
ROBOT_TYPE = "rokae_ar5_dual"
VIDEO_CODEC = "libx264"     # H.264 mp4, yuv420p: decoded by LeRobot (pyav / torchcodec) and GR00T alike
VIDEO_PRESET = "veryfast"   # x264 speed preset: 3 live 640x480 streams take ~a quarter of a CPU core
VIDEO_CRF = 23              # x264 quality (lower = better and bigger; 18 is visually lossless)
VIDEO_GOP = 10              # a keyframe every this many frames: training loaders seek to random frames, and a
                            # short GOP keeps that fast (LeRobot uses 2) at a moderate size cost

IK_SOLVER = "quadprog"
LIMIT_MARGIN = 0.02         # rad kept clear of every joint limit
IK_TOL_POS, IK_TOL_ROT = 2e-4, 2e-3   # ik() only: converged when closer than this (m, rad)
IK_MAX_STEPS = 500          # ik() only: most tracking steps it takes
