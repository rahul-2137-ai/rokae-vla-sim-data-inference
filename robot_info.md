# Robot info: LinearBot + two Nero arms + YUBI grippers

> Copy of [test/sim/robot/robot_info.md](test/sim/robot/robot_info.md), with paths adjusted for the project root. File names in the tables are relative to `test/sim/robot/`.

This is the robot used in the shoe-packing simulation. It is a bimanual mobile manipulator made of four parts:

- an **i2rt LinearBot** mobile base with a vertical **lift column**;
- a **chest** that rides on the lift;
- two **AgileX Nero** 7-joint arms;
- a **YUBI** two-finger gripper on each arm.

The model is `robot2.xml` (built by `build_robot_v2.py`). The simulation loads it through `test/sim/native/scene.xml`, where it is combined with the factory, table, shoebox and shoes. All numbers below come from the compiled MuJoCo model.

![Robot overview](test/sim/robot/robot_info_images/01_overview.png)

## At a glance

| Item | Count / value |
|---|---|
| Robot joints | **22** (all 1-DoF) |
| Actuators (controls) | **20** |
| Arm joints | **14**: 7 per arm, all revolute |
| Gripper joints | **4**: 2 jaw hinges per gripper, driven by **1 actuator** per gripper |
| Height adjustment | **1** slide joint, `lift`, range 0 to 1 m |
| Base motion | **3** joints (`base_x`, `base_y`, `base_yaw`), velocity-controlled |
| Wheels | **4** steerable casters on the real robot; in the sim they are fixed meshes (see [Base and wheels](#base-and-wheels)) |
| Cameras on the robot | **3**: `head_cam`, `left_wrist_cam`, `right_wrist_cam` (`scene.xml` adds 6 fixed scene cameras) |
| Sensors | none defined in the model; read state from `qpos`, `qvel` and `actuator_force` |
| Total mass in sim | 79.5 kg: base 60, lift carriage 4, chest 5.25, each arm with gripper 5.1 |
| Physics | timestep 2 ms, implicitfast integrator |

The full scene has 26 joints: the robot's 22 plus 4 free joints for the shoebox, the lid and the two sneakers. That gives `nq` = 50 and `nv` = 46.

## Kinematic tree

```
world
└── robot ............ base_x (slide)  base_y (slide)  base_yaw (hinge)   mobile base, 60 kg
    ├── 4 caster meshes (fixed, visual only)
    └── lift ......... lift (slide, 0 to 1 m)
        └── torso .... chest, head_cam
            ├── left_mount → left_base_link
            │   └── left_link1 (left_joint1) → link2 (J2) → link3 (J3) → link4 (J4)
            │       → link5 (J5) → link6 (J6) → link7 (J7)
            │       └── left_flange .... left_wrist_cam, left_tcp site
            │           ├── left_jaw_left .. left_jaw_left (hinge)    ← actuated by left_gripper
            │           └── left_jaw_right . left_jaw_right (hinge)   ← follows jaw_left (equality)
            └── right_mount → right_base_link
                └── same chain as the left arm, with the right_ prefix
```

## All joints and their controls

Index values are for `test/sim/native/scene.xml`: `qpos` is the position index, `ctrl` is the actuator index. In `robot2.xml` loaded on its own, subtract 28 from `qpos`; the free objects take the first 28 slots in the scene.

| # | Joint | Type | Range | Actuator (ctrl index) | qpos |
|---|---|---|---|---|---|
| 1 | `base_x` | slide | unlimited | `base_vx` (0), velocity | 28 |
| 2 | `base_y` | slide | unlimited | `base_vy` (1), velocity | 29 |
| 3 | `base_yaw` | hinge | unlimited | `base_wz` (2), velocity | 30 |
| 4 | `lift` | slide | 0 to 1 m | `lift` (19), position | 31 |
| 5–11 | `left_joint1` … `left_joint7` | hinge | see [Arms](#arms) | `left_joint1` … `left_joint7` (3–9), position | 32–38 |
| 12 | `left_jaw_left` | hinge | −25° to 0° | `left_gripper` (10), position | 39 |
| 13 | `left_jaw_right` | hinge | 0° to +25° | none (coupled to joint 12) | 40 |
| 14–20 | `right_joint1` … `right_joint7` | hinge | see [Arms](#arms) | `right_joint1` … `right_joint7` (11–17), position | 41–47 |
| 21 | `right_jaw_left` | hinge | −25° to 0° | `right_gripper` (18), position | 48 |
| 22 | `right_jaw_right` | hinge | 0° to +25° | none (coupled to joint 21) | 49 |

The actuators are in this order: `base_vx`, `base_vy`, `base_wz`, then the 7 left-arm joints, `left_gripper`, the 7 right-arm joints, `right_gripper`, and last `lift`.

## Arms

![Arm joints](test/sim/robot/robot_info_images/02_arm_joints.png)

Each arm is an AgileX Nero with 7 revolute joints. The joint frames, limits and inertias come from the official Nero URDF (`src/nero_kiwi.urdf`). The arms are mounted on the sides of the chest, 0.14 m apart, with their shoulders pointing outwards.

| Joint | Range (rad) | Range (deg) | Home: left / right (rad) |
|---|---|---|---|
| J1 | −2.7053 to 2.7053 | ±155 | 0.2251 / −0.2251 |
| J2 | −1.74 to 1.74 | ±100 | 0.9444 / −0.9444 |
| J3 | −2.75 to 2.75 | ±158 | −1.0935 / 1.0935 |
| J4 | −1.01 to 2.14 | −58 to +123 | 1.9705 / −1.9705 |
| J5 | −2.75 to 2.75 | ±158 | 0.0984 / −0.0984 |
| J6 | −0.733 to 0.8727 | −42 to +50 | −0.3957 / −0.3957 |
| J7 | −1.5708 to 1.5708 | ±90 | −1.0387 / 1.0387 |

- **Control:** each joint has a position servo (`ctrl` = target angle in rad) with kp 250, kv 15 and a ±60 N·m torque limit.
- **Joint properties:** damping 2, armature 0.05, friction loss 0.1.
- **Gravity compensation:** every arm link and the gripper has `gravcomp="1"`, so the arms do not sag and the servos only work against motion and contact.
- **Reach:** about 0.76 m from the J2 axis to the TCP with the arm straight.

## Gripper

![Gripper open and closed](test/sim/robot/robot_info_images/03_gripper_open_closed.png)

Each arm ends in a YUBI parallel-jaw gripper with **2 hinge joints**, one per finger, and **1 actuator**:

- **Joints:** `<side>_jaw_left` (0 to −25°) is driven by the actuator `<side>_gripper`. `<side>_jaw_right` (0 to +25°) follows it through an equality constraint, `jaw_right = −jaw_left`. The constraint is soft, so the two can differ slightly when the fingers are pushed.
- **Control:** `ctrl` −0.4363 rad means fully open (finger pads about 88 mm apart), and 0 means closed (pads about 18 mm apart). The servo uses kp 60, kv 1 and a ±20 N·m limit (the jaws are hinges).
- **Contact:** each finger has a slim tip pad (box collider, `condim=4`, friction 1.5) and a wider body collider behind it.
- **TCP:** the sites `left_tcp` and `right_tcp` sit between the fingertips, 0.145 m along the flange axis. The planner in `test/sim/native/pack_bimanual.py` uses them for IK.

## Height adjustment (lift)

![Lift range](test/sim/robot/robot_info_images/04_lift_range.png)

- **Joint:** one vertical slide joint, `lift`, with a range of 0 to 1 m. The chest, the head camera and both arms all ride on it.
- **Control:** a position servo (`ctrl` = target height in m) with kp 20000 N/m, kv 2000 and a ±2000 N limit. The joint has damping 200 and armature 5, so it moves smoothly and slowly.
- **Shoulder height:** shoulder height ≈ 0.576 m + `lift`, so the shoulders move from 0.58 m to 1.58 m above the floor.
- **Values in use:** the `home` keyframe sets `lift` = 0.82 (shoulders at 1.40 m). `pack_bimanual.py` lowers it to 0.62 for the packing task (shoulders at 1.20 m), because the box is low on the table.
- **Real robot:** the lift is the LinearBot linear rail (motor id 9 on the base's CAN chain).

## Base and wheels

![Base motion and casters](test/sim/robot/robot_info_images/05_base_wheels.png)

**In the simulation**, the base is a holonomic planar body. It is moved directly, not by spinning wheels:

| Joint | Actuator | Control range | Gains |
|---|---|---|---|
| `base_x` (slide) | `base_vx`, velocity | ±0.8 m/s | kv 2000, ±3000 N, damping 50 |
| `base_y` (slide) | `base_vy`, velocity | ±0.8 m/s | kv 2000, ±3000 N, damping 50 |
| `base_yaw` (hinge about z) | `base_wz`, velocity | ±1.2 rad/s | kv 800, ±1500 N·m, damping 30 |

- **`base_vx` and `base_vy` are world-frame velocities, not robot-frame.** With the robot turned 90°, `base_x` still moves along world X. To drive in the robot's own frame (vx forward, vy left), rotate the command by the current yaw:
  `vx_world = cos(yaw)·vx − sin(yaw)·vy` and `vy_world = sin(yaw)·vx + cos(yaw)·vy`.
- **Start pose:** in `scene.xml` the `home` keyframe puts the base at `base_x` −0.10, `base_y` −1.05 and `base_yaw` −90°, so the robot faces world −Y, towards the packing table. At that yaw, world +X is the robot's left.
- **No wheel joints:** the 4 caster wheels are fixed visual meshes and do not turn. The base has no vertical, roll or pitch freedom, so it cannot tip over. Its collider is a 0.54 × 0.52 × 0.29 m box.
- **Not used for packing:** `pack_bimanual.py` leaves the base still (all base controls at 0).

**On the real robot** (i2rt Flow Base, see `test/sim/robot/ref_src/i2rt/i2rt/flow_base/`):

- **Wheels:** 4 swerve casters at (±0.2, ±0.2) m from the base centre, wheel radius 0.05 m.
- **Motors:** each caster has a steering motor (DM4310V) and a drive motor, so the base has 8 motors.
- **Commands:** the base takes the same 3 values, `(vx, vy, wz)`, in either its own frame or a global odometry frame.
- **Speed limits:** the default limits are 0.5 m/s, 0.5 m/s and 1.57 rad/s, with accelerations of 0.25, 0.25 and 0.79. The sim allows 0.8 m/s, which is faster than the real default.

## Cameras

![Camera mounts](test/sim/robot/robot_info_images/06_camera_mounts.png)

| Camera | Mounted on | fovy | Where it looks |
|---|---|---|---|
| `head_cam` | `torso`, on a post 0.27 m above the chest origin | 80° | Forward and down at the work area (aimed 0.62 m ahead, 0.30 m below the chest). Moves with the lift. |
| `left_wrist_cam` | `left_flange`, offset 0.088 m to the side of the gripper | 75° | The left fingertips. Moves with the arm. |
| `right_wrist_cam` | `right_flange`, same offset | 75° | The right fingertips. |

`scene.xml` also has 6 fixed scene cameras: `table_overview`, `robot_front34`, `robot_back`, `table_side`, `wide` and `factory_main`.

What the robot cameras see at the `home` pose, with the scene camera `robot_front34` for comparison:

![Camera views](test/sim/robot/robot_info_images/07_camera_views.jpg)

- **Resolution:** the model does not fix a camera resolution; you choose it when rendering (`pack_bimanual.py` uses 960 × 540 per camera).
- **Depth and segmentation:** there are no depth sensors, but `mujoco.Renderer` can render depth and segmentation from any camera.
- **Clipping:** the scene uses `znear` 0.004 and statistic extent 4 so that the wrist cameras don't clip close objects.

```python
r = mujoco.Renderer(m, 540, 960)
r.update_scene(d, camera="head_cam")
rgb = r.render()                  # (540, 960, 3) uint8
r.enable_depth_rendering(); depth = r.render(); r.disable_depth_rendering()
```

## Controlling the robot

### In the interactive viewer

```bash
cd test/sim/native
../../../.venv/bin/python -m mujoco.viewer --mjcf=scene.xml
```

1. **Load the start pose.** The viewer starts every joint at 0: base at the world origin, lift down, arms straight. To get the start pose, load keyframe 0 (`home`) from the **Simulation** section of the left panel. This also sets the controls to hold that pose.
2. **Move the robot.** The **Control** section of the right panel has one slider per actuator, in the order listed in [All joints and their controls](#all-joints-and-their-controls).
3. **Look through a robot camera.** Choose `head_cam` or a wrist camera in the **Rendering** section, or press `]` / `[` to cycle through the cameras. Press `Esc` to return to the free camera.
4. **Show colliders.** Press `3` to show geom group 3, the collision shapes (drawn in orange).

### From Python

This snippet runs as written and the robot touches nothing during the 2 s:

```python
import mujoco

m = mujoco.MjModel.from_xml_path("scene.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)       # robot at its start pose, ctrl = hold that pose

d.ctrl[m.actuator("left_gripper").id] = -0.4363           # open the left gripper (0 = closed)
d.ctrl[m.actuator("lift").id] = 0.90                      # raise the lift to 0.90 m
d.ctrl[m.actuator("base_vx").id] = 0.2                    # drive 0.2 m/s along WORLD +X (the robot's left here)

for _ in range(1000):                                     # 1000 x 2 ms = 2 s
    mujoco.mj_step(m, d)

q = lambda name: d.qpos[m.jnt_qposadr[m.joint(name).id]]
print(q("lift"), q("left_jaw_left"), q("base_x"))         # about 0.895, -0.436, +0.29
```

Arm joints work the same way: set `d.ctrl[m.actuator("left_joint4").id]` to a target angle in radians.

## Gotchas

- **Load `robot2.xml` through a scene, not on its own.** The file stores joint ranges in radians but has no `<compiler angle="radian"/>`, so MuJoCo reads them as degrees (J1 becomes ±2.7° instead of ±155°). `scene.xml`, `lean_scene*.xml` and `train_scene*.xml` all set radians. If you load `robot2.xml` by itself, add the compiler line or set `spec.compiler.degree = False`.
- **The gripper sign is easy to get backwards:** −0.4363 is open and 0 is closed.
- **Base commands are in the world frame.** See [Base and wheels](#base-and-wheels).
- **Watch where the open jaws go.** Lowering the lift or driving towards the table from the `home` pose makes them hit the table and the shoes.
- **The `home` keyframe's right arm is invalid.** It sets `right_joint4` to −1.97 rad, outside the joint's −1.01 to 2.14 range (the left arm's angles were mirrored, but both arms share one asymmetric J4 limit). When you load `home`, the right elbow snaps to its limit and the right gripper drops onto the packing table. The SDK simulator (`test/sim/sdk_bridge/`) works around this with a valid right-arm start pose, `RIGHT_ARM_START`; the keyframe in `build_scene.py` / `scene.xml` is unchanged.

To control this robot from your own programs (arm, gripper, base and lift topics over DDS), see [robot_sdk_python/README.md](robot_sdk_python/README.md).

## Files

| File | What it is |
|---|---|
| `build_robot_v2.py` → `robot2.xml` | Builds the current robot: LinearBot base and lift, chest, both arms. Also writes `robot2_home.json`. |
| `build_robot.py` | Generates the Nero + YUBI arms and their actuators; `build_robot_v2.py` calls it. |
| `src/nero_kiwi.urdf`, `src/model.json` | Nero joint frames, limits and inertias. |
| `ref_src/i2rt/` | i2rt LinearBot model and Flow Base driver (MIT). Source for the base and lift meshes and the real-robot facts above. |
| `chest/` | Chest and base-detail meshes. |
| `make_robot_info_images.py` | Regenerates the figures in `robot_info_images/`. Run `MUJOCO_GL=egl ../../../.venv/bin/python make_robot_info_images.py` from this folder. |
