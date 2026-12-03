# ROKAE AR5 arms for the shoe-packaging sim

This folder adds a MuJoCo model (built with 3.10, runs on 4.1) of the ROKAE Humanoid Force-Controlled Arm AR, 5 kg version (AR5), as a single arm and as
a dual-arm LinearBot variant that replaces the two Nero arms. It is self-contained. Nothing outside this folder was modified:
the existing robot, the scene, collect*/ and /mnt/drive2 data are only read.

Python: `/home/deepansh/sudhir/shoe_factory/.venv/bin/python`. Use `MUJOCO_GL=egl` for renders.

## Files
| file | purpose |
|---|---|
| `src/` | ROKAE `rokae_description` 0.0.5 URDF + STL meshes, unmodified, Apache-2.0. Provenance is in `src/SOURCE.md`, checksums in `src/SHA256SUMS` |
| `fit_colliders.py` → `colliders.json` | fits the primitive colliders (capsule / cylinder / box) to each link mesh, see below |
| `ar5.py` | URDF → MJCF pieces, datasheet table, simulation parameters. `python ar5.py` writes `build/ar5_{08,07}_{L,R}.xml` (single arm on a 0.745 m pedestal next to a table) |
| `test_ar5.py` | single-arm tests: load, gravity hold, joint sweeps, self-collision, table reach, render |
| `build_robot_rokae.py` → `build/scene_rokae.xml` (+ `.json`) | the shoe-packaging scene with two AR5 arms on the LinearBot chest, generated from `../build/room_dr_final/scene.xml` |
| `make_fixed_base.py` → `build/scene_rokae_fixed.xml` | **fixed-base dual-arm scene (current default for the sim):** base and lift welded at the home pose. Also run automatically by `build_robot_rokae.py` |
| `test_rokae_scene.py` | dual-arm tests, plus a reach comparison against the Nero scene |
| `renders/` | `ar5_*`: single arm (visual left, colliders right); `scene_rokae_home.png`; `scene_rokae_colliders.png`; `compare_nero_vs_rokae.png` (top row Nero, bottom row AR5) |

```bash
cd umi_env/sim/robot_rokae; PY=/home/deepansh/sudhir/shoe_factory/.venv/bin/python
$PY ar5.py                                        # single-arm MJCFs
MUJOCO_GL=egl $PY test_ar5.py --variant 08 --side R
$PY build_robot_rokae.py                          # options: --variant 07, --limits datasheet|urdf|safe
MUJOCO_GL=egl $PY test_rokae_scene.py
```

## Which arm: AR5-5_08 (default) vs AR5-5_07
ROKAE publishes two AR5 descriptions. Their lengths each match one official figure exactly:
- **AR5-5_08{L,R}-W4C1C5**: 0.332 + 0.278 + 0.090 = **0.700 m**. This matches the brochure ("ROKAE Embodied Intelligence Products", updated 2026-09-24, p.5: AR5 operating radius 700 mm).
- **AR5-5_07{L,R}-W4C4A2**: 0.314 + 0.272 + 0.097 = **0.683 m**. This matches the product web page (AR5 operating radius 683 mm).

The default is 08. It matches the newer document, and it is the geometry used by the public dual-arm descriptions that have a real-hardware driver.
**Please confirm the exact model code on the ROKAE quote.** Switch with `--variant 07`.

## Datasheet values (quoted)
Sources: [product page](https://www.rokae.com/en/product/show/595/Humanoid-Force-Controlled-Arm-AR.html) and brochure p.5.
- Rated load 5 kg, weight 10 kg, 7 DoF.
- Operating radius 683 mm (web) / 700 mm (brochure).
- Repeatability ±0.05 mm (web) / ±0.1 mm (brochure); absolute accuracy ±1 mm; TCP max speed ≥2 m/s.
- Ranges: A1 ±178°, A2 ±120°, A3 ±178°, A4 −60°…+145°, A5 ±178°, A6 ±60°, A7 ±90°.
- Joint torque sensors standard; 48 V DC; EtherCAT 1 ms; IP54; joint hollow aperture 9 mm.
- **Not published:** per-joint max speed, per-joint torque, link lengths, rotor inertia, joint friction.

## Parameters used in the model
| | j1 | j2 | j3 | j4 | j5 | j6 | j7 | source |
|---|---|---|---|---|---|---|---|---|
| range used (deg) | ±178 | ±120 | ±178 | −60…145 | ±178 | **±50** | **±50** | `safe` = datasheet ∩ URDF |
| datasheet range (deg) | ±178 | ±120 | ±178 | −60…145 | ±178 | ±60 | ±90 | web + brochure |
| torque limit (N·m) | 108 | 108 | 66 | 66 | 19 | 19 | 19 | ROKAE URDF `effort` (not datasheet) |
| speed limit (°/s) | 175 | 175 | 270 | 300 | 240 | 240 | 240 | ROKAE URDF `velocity` (not datasheet); not enforced by MuJoCo, use it in the planner |
| link mass (kg) | 2.683 | 2.300 | 1.862 | 1.234 | 1.328 | 0.930 | 0.332 | ROKAE URDF (sum 10.669 kg vs 10 kg datasheet) |
| kp / kv | 900 / 48.4 | 900 / 48.8 | 500 / 23.1 | 500 / 24.4 | 120 / 3.86 | 120 / 3.85 | 120 / 3.93 | assumed; kv = critical damping at the home pose |
| armature | 0.12 | 0.12 | 0.06 | 0.06 | 0.02 | 0.02 | 0.02 | assumed |

- **Wrist limits.** ROKAE's own URDF for AR5-5_08 limits j6/j7 to ±50° (the CCS V2 description uses ±48.7°), but the datasheet says ±60°/±90°.
  The default takes the tighter values, so that sim plans should also run on the real arm.
  `--limits datasheet` gives ±60/±90 and noticeably more reach (single arm on the table plane: 0.525 m → 0.60 m).
  **Ask ROKAE which is correct for the delivered arm.**
- **Gravity compensation.** Arm bodies have `gravcomp="1"` and the joints have `actuatorgravcomp="true"`. This mimics the controller's gravity compensation, and the compensation torque counts against the torque limit (`actuatorfrcrange`).
- **Actuators.** Position actuators named `<side>_joint1..7`, with `forcerange` = the URDF torque limits.

## Colliders
Each link mesh is covered by 1–4 primitives: capsule, cylinder or box, axis-aligned in the link frame or along the PCA axes.
The part around a link's own joint is a cylinder on the joint axis, so it does not sweep into the link two steps up the chain when the joint turns.
- Every mesh vertex is inside a collider (100 % coverage).
- Collider volume is 0.6–1.4× the mesh's convex-hull volume.

Contact excludes, besides parent/child pairs:
- link5–link7: j6 and j7 intersect, so these two bodies are only one tiny body apart.
- base–link2: the real meshes stay ≥1.7 mm apart over the whole j1 × j2 range, but the primitives overlap near |j2| = 120°.

## Dual-arm scene (`build/scene_rokae.xml`)
- Same room, table, objects, LinearBot base and lift, chest, head camera, YUBI grippers and wrist cameras as `room_dr_final`.
  The robot pose is the same too: base (0, −0.66), yaw 90°, lift 0.569, shoulders at 1.145 m.
- **Wrist cameras** (`wrist_cam_mount.py`, 2026-11-28): each `<side>_wrist_cam` sits on a camera mount on the back of the YUBI gripper base, like the real robot (base plate on the gripper's back face, short standoff, camera housing with lens), instead of a box floating 5 cm off the palm. Camera 7 cm behind the gripper axis, 5 cm up the flange, tilted 26° towards the fingertips, fovy 108. The unused camera mount of the YUBI mesh on the front of the gripper (plate on a stem + camera body) is removed, so each gripper has one mount: `src/meshes/yubi_base_{0,2}_trim.obj` are the base meshes cut at y = 0.034, `yubi_base_3` is dropped. The script patches scene files in place; it was applied to `build/scene_rokae*.xml` and the `physics_v2` scenes.
- **Names are unchanged.** Bodies `<side>_base_link`, `<side>_link1..7`, `<side>_flange`, `<side>_jaw_left/right`; joints/actuators `<side>_joint1..7`, `<side>_gripper`; site `<side>_tcp`; cameras `<side>_wrist_cam`.
  nq = 113 and nu = 20 with the same actuator order, so collect2-style code can address the arms the same way. Kinematics, ranges and gains differ.
- **Mounting.** Each AR5 base sits on the Nero chest mount frame. The AR5 shoulder (j2) is 0.1745 m from the mount face vs 0.138 m for Nero, so the shoulders are 3.65 cm further out on each side (j2 at x = ±0.245 m).
- **Gripper.** The YUBI attaches directly to the AR5 flange face. **No adapter plate was designed for the real ROKAE flange bolt pattern.**
- **Home keyframe.** IK puts each TCP at the same world pose as the Nero home (residual < 0.5 mm), with no contacts.

## Fixed-base dual-arm scene (`build/scene_rokae_fixed.xml`): use this one for now
Sudhir's instruction (2026-11-20): a dual-arm setup with a fixed base for now; this will change later.
- **What is welded.** The LinearBot base is welded at x 0, y −0.66, yaw 90°, and the lift at 0.569 (shoulders at 1.145 m, 0.40 m above the table).
  Every body is at exactly its home-keyframe position (0.000 mm change).
- **What was removed.** Joints `base_x`, `base_y`, `base_yaw` and `lift`, and actuators `base_vx`, `base_vy`, `base_wz` and `lift`.
  This gives **nq 109, nu 16**. Actuator order: `left_joint1..7`, `left_gripper`, `right_joint1..7`, `right_gripper`.
- **What code must drop.** Anything reading those joints (e.g. `base_xy_yaw` / `base_cmd` / `lift` logging in `collect2/episode_v2.py`) must stop reading them or log constants.
- **Rebuild:** `build_robot_rokae.py` writes both scenes; `make_fixed_base.py <in> <out>` converts any scene.
- **Tests:**
  - loads with no contacts at home
  - holds home for 3 s with zero drift
  - a step command on `left_joint2` is tracked (0.3 rad commanded → 0.3000 rad)
  - reach map is the same as the mobile scene (left 52 %, right 51 % of table cells at TCP +3 cm)
  - render: `renders/scene_rokae_fixed_home.png`

## Test results (2026-11-20)
**Single arm**, AR5-5_08 R, `safe` limits (L and 07 R are the same or similar; logs in `build/test_ar5_*`):
- **Load.** The model loads: 7 DoF, 36 geoms, link mass 10.669 kg.
- **Gravity hold, 3 s.** With gravity compensation the drift is 0.0000 rad at every pose. With the 5 kg payload on top it is ≤0.049 rad (worst case: arm horizontal, j2 78/108 N·m).
  Static torque for 5 kg at the flange with the arm horizontal: j2 63.4 N·m (59 % of 108), j4 26.6 N·m (40 %), j6 6.1 N·m (32 %).
- **Joint sweeps.** Each joint was swept over its full range at 80 % of its URDF speed: every range was reached, no joint saturated, and nothing self-collided.
  Peak torques were j1 45, j2 86, j3 32, j4 39 and j5–7 under 5 N·m. Tracking lag was ≤0.18 rad on a velocity step without an acceleration ramp.
- **Self-collision.** None at the zero pose. Of 20 000 random configurations, 1.5 % self-collide, mostly link2–link5 with the elbow folded beyond about 120°, which is real.
- **Table reach.** With the arm standing on the table, the TCP 3 cm above the table and the gripper pointing down, every direction is reachable from 0.20 to 0.525 m from the base axis (0.60 m with datasheet limits).

**Dual-arm scene:**
- **Home pose.** Loads with no contacts at home; holds home for 3 s with drift < 1e-6 rad.
- **Reach map.** Table grid 16 × 15 cells at 4 cm, 8 hand yaws, collision-checked against the table, the robot and the other arm. Percentage of table cells reachable with at least one yaw:

| TCP height | AR5 left | AR5 right | AR5 both arms | Nero left | Nero right | Nero both arms |
|---|---|---|---|---|---|---|
| table + 3 cm | 52 % | 51 % | **75 %** | 40 % | 40 % | **62 %** |
| table + 15 cm | 46 % | 48 % | **70 %** | 38 % | 38 % | **61 %** |

## Not done / open
- **Physics rebuild on the new robot** (Shoe factory agent): `widen_jaws`, pad friction, planner margins, `reachdb.npz`, lean model, and episode tuning for the new joint limits and gains.
- **Gripper.** The current YUBI parallel-jaw gripper is kept. Which gripper goes on the ROKAE arm is open (Sudhir).
- **To request from ROKAE:**
  - which variant code is being supplied (AR5-5_07 or AR5-5_08)
  - the true A6/A7 ranges
  - per-joint rated/peak torque and max speed
  - link masses, inertias and the flange drawing (ISO 9409 pattern?)
  - official STEP/URDF for the delivered variant
