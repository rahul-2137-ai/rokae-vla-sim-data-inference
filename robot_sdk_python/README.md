# robot_sdk

`robot_sdk` is a Python SDK for the bimanual mobile robot: a LinearBot base and lift, two 7-joint arms and two YUBI grippers. There are two arm versions with the same topics and messages:

| Robot | Arms | Simulation | Constants |
|---|---|---|---|
| `nero` | AgileX Nero | shoe factory (`test/sim/native/scene.xml`), `run_sim.py` | `robot_sdk.robot_config` |
| `rokae` | ROKAE AR5 (AR5-5_08) | UMI table room (`umi_env/sim/physics_v2`), `./rokae_sim.sh` | `robot_sdk.rokae_config` |

It works like [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python). You join a DDS domain once, then publish commands and subscribe to state on named topics. The API calls are the same ones Unitree uses: `ChannelFactoryInitialize`, `ChannelPublisher`, `ChannelSubscriber` and `RecurrentThread`.

The MuJoCo simulation in `test/sim/sdk_bridge/` behaves as the robot. Any program that uses `robot_sdk` can read its state and control it.

`robot_sdk.load_robot_config("nero" | "rokae")` returns the constants module of either robot. Both define the same names, so code written against them runs on both.

## Install

From the project root:

```bash
.venv/bin/python -m pip install -e "robot_sdk_python[camera]"
```

The topics need only `cyclonedds==0.10.2`, which ships its own DDS library. The `[camera]` extra adds `pyzmq`, `numpy` and `pillow` for the camera stream.

Use `python -m pip`, not `.venv/bin/pip`. In this folder's venv the `pip` script points at another copy of the project and would install the package there.

## Quick start

Terminal 1, the simulated robot:

```bash
cd test/sim/sdk_bridge
../../../.venv/bin/python run_sim.py              # opens the MuJoCo viewer
../../../.venv/bin/python run_sim.py --headless   # or: no window
```

For the ROKAE AR5 arms, start this instead (from the project root):

```bash
./rokae_sim.sh                # opens the MuJoCo viewer; base and lift are fixed in place
./rokae_sim.sh --headless     # or: no window
./rokae_sim.sh --mobile       # the AR5 version with a moving base and lift
```

The viewer window shows only the simulation. Press Tab (left) or Shift+Tab (right) to show MuJoCo's option panels, or start with `--show-ui` to have them open from the start.

Terminal 2, the examples (add `--robot rokae` to `read_state.py`, `arm_low_cmd.py` and `gripper_cmd.py` when the AR5 sim is running):

```bash
cd robot_sdk_python/example
../../.venv/bin/python read_state.py         # print arm, gripper, base and lift state
../../.venv/bin/python arm_low_cmd.py        # wave the wrists through rt/low_cmd, then return
../../.venv/bin/python gripper_cmd.py        # open and close each gripper
../../.venv/bin/python control_height.py --height 0.95
../../.venv/bin/python base_cmd_vel.py       # back up, strafe left and right, come back
../../.venv/bin/python cam_client.py         # window with the three camera streams (either sim)
```

## Topics

| Topic | Message | Direction | What it carries |
|---|---|---|---|
| `rt/low_state` | `LowState_` | robot → you, 250 Hz | 14 arm joints: `q`, `dq`, `ddq`, `tau_est`, `mode` |
| `rt/low_cmd` | `LowCmd_` | you → robot | 14 arm joint commands: `q`, `dq`, `tau`, `kp`, `kd`, `mode` |
| `rt/gripper_state` | `GripperState_` | robot → you, 250 Hz | 2 grippers, same fields as `low_state` |
| `rt/gripper_cmd` | `GripperCmd_` | you → robot | 2 gripper commands, same fields as `low_cmd` |
| `rt/cmd_vel` | `Twist_` | you → robot | base velocity in the robot frame |
| `rt/control_height` | `HeightCmd_` | you → robot | lift height target |
| `rt/base_state` | `BaseState_` | robot → you, 250 Hz | base pose and velocity, lift height |

The topic names are also available as constants in `robot_sdk.robot_config` (and `rokae_config`): `TOPIC_LOW_STATE`, `TOPIC_LOW_CMD`, and so on.

### Joint order

| Message | Index | Joint |
|---|---|---|
| `LowState_` / `LowCmd_` | 0–6 | left arm J1…J7 |
| `LowState_` / `LowCmd_` | 7–13 | right arm J1…J7 |
| `GripperState_` / `GripperCmd_` | 0 | left gripper |
| `GripperState_` / `GripperCmd_` | 1 | right gripper |

You can use names instead of numbers: `robot_config.JointIndex.RightJoint3` is 9, and `robot_config.GripperIndex.Left` is 0.

### Joint commands (`MotorCmd_`, used by `low_cmd` and `gripper_cmd`)

The robot applies this torque to each joint:

```
tau_applied = mode * (tau + kp * (q - q_now) + kd * (dq - dq_now))      clipped to the torque limit
```

| Field | Meaning |
|---|---|
| `mode` | 1 = enabled; 0 = disabled (no torque) |
| `q` | target position, rad |
| `dq` | target velocity, rad/s |
| `tau` | feed-forward torque, N·m |
| `kp` | position gain |
| `kd` | velocity gain |

- **Position control:** set `q`, `kp` and `kd`, and leave `dq` and `tau` at 0.
- **Velocity control:** set `kp` = 0 and give `dq` and `kd`.
- **Torque control:** set `kp` = `kd` = 0 and give `tau`.
- **Smooth motion:** also send `dq` as velocity feed-forward. Without it the `kd` term drags the joint behind the target.

| | Nero arms | ROKAE AR5 arms (J1…J7) | Grippers: Nero / AR5 |
|---|---|---|---|
| Torque limit (`JOINT_TAU_MAX`, `GRIPPER_TAU_MAX`) | 60 N·m | 108, 108, 66, 66, 19, 19, 19 N·m | 20 / 2.5 N·m |
| Default kp (`JOINT_KP`, `GRIPPER_KP`) | 250 | 900, 900, 500, 500, 120, 120, 120 | 60 |
| Default kd (`JOINT_KD`, `GRIPPER_KD`) | 15 | 48.35, 48.85, 23.1, 24.45, 3.856, 3.847, 3.931 | 1 |
| Position range | `JOINT_LIMITS` | `JOINT_LIMITS`; J6 and J7 only ±50° (0.8727 rad) | `GRIPPER_OPEN` −0.4363 rad (open) to `GRIPPER_CLOSED` 0 / +0.08 rad (closed) |

- `JOINT_KP`, `JOINT_KD` and `JOINT_TAU_MAX` are lists of 14, one value per `LowCmd_` index. The Nero config also keeps its single values `ARM_KP`, `ARM_KD` and `ARM_TAU_MAX`.
- The default gains are the ones the simulated servos originally used.
- Gravity on the arms is compensated by the robot, so position control needs no feed-forward torque. On the AR5 that compensation counts against the joint's torque limit, as on the real controller.

**Command lifetime:**
- A joint command stays in force until you send a new one.
- Before the first command arrives, every joint holds its start pose with the default gains.
- A command that contains NaN or infinity is ignored as a whole.

### Base and lift

- **`cmd_vel` (`Twist_`):** `linear.x` is forward, `linear.y` is left, `angular.z` turns left (all robot-frame).
  - The speed is limited to 0.8 m/s and the turn rate to 1.2 rad/s.
  - **The base stops if no `cmd_vel` arrives for 0.5 s**, so keep publishing, for example at 20 Hz. The layout matches ROS 2's `geometry_msgs/Twist`.
- **Fixed base (AR5 default):** `./rokae_sim.sh` without `--mobile` has the base and lift welded in place, as in the scene used for data collection. `cmd_vel` and `control_height` are then ignored (the sim says so once), and `base_state` reports the fixed pose (x 0, y −0.66 m, yaw 90°, height 0.569 m) with zero velocity.
- **`control_height` (`HeightCmd_`):** `height` is the lift height in metres, from 0 (lowest) to 1 (highest), and is clamped to that range. The shoulders sit at about 0.576 m + height.
- **`base_state` (`BaseState_`):**
  - `x`, `y`, `yaw`: the pose in the world/odometry frame.
  - `vx`, `vy`, `wz`: the velocity in the robot frame.
  - `height`, `dheight`: the lift position and velocity.

## Writing your own program

```python
import time
from robot_sdk import load_robot_config
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import LowCmd_, LowState_

rc = load_robot_config("nero")                                   # or "rokae" for the AR5 arms
ChannelFactoryInitialize(rc.SIM_DOMAIN_ID, rc.SIM_INTERFACE)    # domain 1 on "lo" for the simulator

state = ChannelSubscriber(rc.TOPIC_LOW_STATE, LowState_); state.Init()
s = state.Read(timeout=2.0)                                      # newest LowState_, or None
print("left J1:", s.motor_state[rc.JointIndex.LeftJoint1].q)

pub = ChannelPublisher(rc.TOPIC_LOW_CMD, LowCmd_); pub.Init()
time.sleep(0.5)                                                  # let DDS connect before the first write
cmd = LowCmd_()
for i in range(rc.NUM_MOTOR):                                    # hold every joint where it is ...
    c = cmd.motor_cmd[i]
    c.mode, c.q, c.kp, c.kd = 1, s.motor_state[i].q, rc.JOINT_KP[i], rc.JOINT_KD[i]
cmd.motor_cmd[rc.JointIndex.LeftJoint7].q += 0.3                 # ... except: turn the left wrist 0.3 rad
pub.Write(cmd)
```

- **Callbacks:** `sub.Init(handler, 10)` calls `handler(msg)` for every message on its own thread, buffering up to 10 messages. `sub.Init(handler)` calls it directly on the DDS thread.
- **Discovery:** a message published before the other side has connected is dropped, which takes a moment after start-up. Publish in a loop (`RecurrentThread`), or wait for state before sending your first command.
- **Lifetime:** channels stay open until you call `Close()` or the program exits.

## Camera stream

The robot streams three cameras over ZeroMQ, separately from the DDS topics. The two sims send different head cameras; each robot config lists its streams in `CAMERA_NAMES`:

| Stream name | Camera | Notes |
|---|---|---|
| `head_cam` | Nero sim only: camera on the post above the chest | moves with the lift |
| `umi_head_cam` | AR5 sim (`rokae_sim.sh`) only: the UMI head camera on the torso (`umi_head_cam` in the scene), the head view of the UMI data collection; it replaces `head_cam` there | 108° vertical field of view, plain pinhole (the UMI fisheye remap is not applied); moves with the lift in `--mobile` |
| `left_hand_cam` | left wrist camera (`left_wrist_cam` in the model) | looks at the left fingertips |
| `right_hand_cam` | right wrist camera (`right_wrist_cam` in the model) | looks at the right fingertips |

- **Images:** 640 × 480 RGB (arrays of shape `(480, 640, 3)`, `uint8`), the size most VLA models expect.
- **Rate:** 30 fps on the sim clock.
- **Address:** `tcp://127.0.0.1:5555` by default.

To see the cameras, run `cam_client.py` (above). It shows whichever cameras the running sim sends (`umi_head_cam` from the AR5 sim, `head_cam` from the Nero sim) and says it is waiting until the sim starts. Options:
- `--robot rokae`: always show the AR5's three panels, each marked "waiting" until it streams.
- `--scale 0.5`: images at half size. By default the window shows them as large as fits the screen: three 640 px images need about 1950 px, so on a 1680 px screen they are shown at 540 × 405. The streams stay 640 × 480 (each panel's title shows the stream's resolution).
- `--cameras head_cam`: show only some cameras.
- `--no-gui --seconds 5`: print each camera's frame rate instead of opening a window.

To use the frames in your own code, for example as VLA model input:

```python
from robot_sdk import load_robot_config
from robot_sdk.camera import CameraClient

rc = load_robot_config("rokae")               # or "nero"
cams = CameraClient(cameras=rc.CAMERA_NAMES)  # host="127.0.0.1", port=5555; CameraClient() alone = the Nero names
frames = cams.get_all(timeout=2.0)            # {"umi_head_cam": (img, header), "left_hand_cam": ..., "right_hand_cam": ...}
img, header = frames[rc.CAMERA_NAMES[0]]      # the head camera; img: (480, 640, 3) uint8 RGB
print(header["frame_id"], header["tick"])     # tick = sim time in ms, the same clock as LowState_.tick
cams.close()
```

- **Matching images to state:** the three images of one capture share the same `frame_id` and `tick`, and the tick uses the same clock as `low_state`, so you can pair each image set with the joint state at that moment.
- **Newest frame only:** `get()` and `get_all()` always return the newest frame; slow readers skip frames instead of falling behind.
- **Wire format:** each frame is one ZeroMQ multipart message: `[camera name, JSON header, image]`. The format is documented in `robot_sdk/camera/protocol.py`.

### Camera options on `run_sim.py`

| Option | Default | |
|---|---|---|
| `--cam-port` | 5555 | |
| `--cam-host` | 127.0.0.1 | `0.0.0.0` makes the stream reachable from other machines |
| `--cam-fps` | 30 | |
| `--cam-encoding` | `jpeg` | `jpeg` is about 40 KB per frame; `raw` is lossless RGB, 900 KB per frame |
| `--cam-quality` | 90 | JPEG quality |
| `--cam-shadows` | off | live shadows; the factory's own shadows are baked into its textures, so these only add the robot's faint shadow, at about twice the render cost (about 28 fps with the viewer open) |
| `--no-cameras` | | turns the stream off |

**Frame rate:**
- All three cameras stream at a steady 30.0 fps, both headless and with the viewer window open. This was measured while other people's jobs held the GPU at 100 %; rendering the three cameras takes about 8 ms per frame set.
- The cameras render on the GPU in their own thread, so a slow render never slows the physics; frames are dropped instead.
- If the rate does fall below the target, `run_sim.py` prints a warning with the actual rate (check `nvidia-smi`).

## Network

`ChannelFactoryInitialize(domain_id, interface)` must be called once, before any channel is created.

- **Simulator:** `run_sim.py` and the examples default to domain 1 on `lo`, so traffic stays on this machine.
- **Across machines:** give both sides the same domain and the name of the network card that connects them, for example `ChannelFactoryInitialize(0, "eth0")`. Pass `--domain` and `--interface` to `run_sim.py` and to the examples.

## About the simulator (`test/sim/sdk_bridge/`)

- **Control at the physics rate:** `sim_bridge.py` turns the model's arm and gripper position servos into torque motors and applies the command formula above every 2 ms physics step. It also adds the lift's gravity load to the lift target, so the commanded height is the height reached.
- **Start pose:** the left arm, base and lift start at the scene's `home` keyframe, but the right arm does not. The keyframe sets `right_joint4` to −1.97 rad, outside its −1.01 to 2.14 range, which makes the right gripper hit the packing table. The bridge instead starts the right arm in an IK pose (`RIGHT_ARM_START`) that puts its gripper at the mirror image of the left one.
- **Physics:**
  - The contact settings are the grasp-friendly ones from `native/pack_bimanual.py`. They run at about 1.4× real time on an idle machine.
  - On a busy machine `run_sim.py` prints a warning when it falls behind; the sim keeps working, only more slowly than the clock.
  - `--fast` uses the scene's default contact settings instead: about 7× faster, but grasping is less reliable.
- **Large meshes are split:** `load_sim` splits any visual-only mesh with more than 300,000 vertices into smaller pieces. NVIDIA's OpenGL driver draws meshes above about 1M vertices roughly 30× slower, and the baked factory mesh `vis_props_3` (1.05M vertices) used to hold the cameras to 3–10 fps and slow the viewer. The pieces render pixel-identically and never collide, so physics is unchanged.
- **Reset (Backspace in the viewer, or its Reset button):** the robot and every object go back to exactly where they were when the sim started, and the robot holds its start pose. MuJoCo's own reset would set every joint to 0, which puts the robot at the room origin inside the table; `run_sim.py` notices it and restores the start state instead (`SimBridge.reset()`).
  - Commands sent before the reset are dropped. A program that keeps publishing `low_cmd` or `cmd_vel` takes over again straight away.
  - The clock keeps counting: `tick` and camera `frame_id` never go backwards, so a recording can mark the reset by the jump in pose.
- **Viewer:** the window shows only the simulation. MuJoCo's option panels are hidden; Tab and Shift+Tab show or hide the left and right panel, and `--show-ui` opens them at start. With the viewer open you can drag the robot with the mouse (double-click a body, then Ctrl+right-drag). The viewer is refreshed with `sync(state_only=True)`: a full sync copies the model's render data on every frame (30–50 ms for these scenes) and held the physics back.

### The ROKAE AR5 simulation (`./rokae_sim.sh`, `run_sim.py --robot rokae`)

- **Scene:** `umi_env/sim/physics_v2/build_fixed/scene.xml` (base and lift fixed), or `build/scene.xml` with `--mobile`. Robot pose, arms and contact settings come unchanged from the scene file; see `umi_env/sim/robot_rokae/README.md` and `umi_env/sim/physics_v2/README.md` for where the AR5 values come from and which are assumed.
- **Start pose:** the scene's `home` keyframe (inside every joint limit, no robot contact). Both grippers start at −0.15 rad.
- **Sleeping objects keep it real-time:** the room has 24 loose objects, 18 of them spare shoe and box variants parked metres away. Resting in about 600 contacts they cost about 6 ms per 2 ms step, a third of real time. The bridge switches on MuJoCo's sleeping. After loading, the objects settle and fall asleep before the sim starts, and then only the two arms are simulated: about 0.2 ms per step. An object wakes on the step a gripper (or another awake object) touches it: pushing the brown box with a gripper wakes it on first contact and moves it as far as without sleeping (169 vs 175 mm).
- **Measured** with the viewer open and the GPU shared with other jobs: cameras at 29.6–30.2 fps, no real-time warnings, arm example tracking error 0.045 rad.
- **Cameras:** `umi_head_cam`, `left_hand_cam`, `right_hand_cam` (see [Camera stream](#camera-stream)). The robot's own `head_cam` is still in the scene, for the viewer, but it is not streamed.
- **`tau_est`** is the torque of the command law above. The gravity-compensation torque the robot adds is not included, so a resting arm reads about 0.

## Tests

From the project root:

```bash
.venv/bin/python -m pytest
```

This runs two test folders and takes about 3 minutes:

- `robot_sdk_python/tests`: channels, threads, both robot configs, the camera protocol and client, and `cam_client.py`.
- `test/sim/sdk_bridge/tests`:
  - the control law, joint order, base and lift behaviour and the start pose, for the Nero and the AR5 scenes;
  - the AR5 config against both AR5 scene files, the fixed base, and sleeping objects waking when pushed;
  - all topics end to end over DDS;
  - the camera server against the real renderer;
  - `run_sim.py` and `rokae_sim.sh` as separate processes.

The tests that open a viewer window are skipped unless you set `ROBOT_SDK_VIEWER_TESTS=1`. The viewer tests (Backspace reset, hidden option panels) run on a private Xvfb display and press their keys there, so they never type into your desktop.

## Layout

```
robot_sdk_python/
  robot_sdk/
    core/channel.py                  ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    idl/robot_msgs/msg/dds_/         LowCmd_, LowState_, GripperCmd_, GripperState_, MotorCmd_, MotorState_,
                                     HeightCmd_, BaseState_
    idl/geometry_msgs/msg/dds_/      Twist_, Vector3_
    robot_config.py                  topic names, joint order, limits, default gains (Nero arms)
    rokae_config.py                  the same names for the ROKAE AR5 arms
    camera/                          CameraClient, camera stream wire format (ZeroMQ)
    utils/thread.py                  RecurrentThread
  example/                           read_state, arm_low_cmd, gripper_cmd, base_cmd_vel, control_height, cam_client
  tests/
test/sim/sdk_bridge/
  sim_bridge.py                      SimBridge (MuJoCo <-> robot_sdk), load_sim
  camera_server.py                   CameraServer: renders and streams the three cameras
  run_sim.py                         command-line launcher (viewer / headless, --robot nero|rokae)
  tests/
rokae_sim.sh                         starts the ROKAE AR5 sim (run_sim.py --robot rokae)
```
