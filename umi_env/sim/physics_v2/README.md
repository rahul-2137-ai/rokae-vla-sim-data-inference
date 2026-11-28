# physics_v2: rebuilt physics for the shoe-packaging scene (ROKAE AR5 version)

Built 2026-11-20. Input `../robot_rokae/build/scene_rokae.xml` (not modified). Output `build/scene.xml`.
Nothing outside this folder is changed. No data was generated with it yet; the collection code (`collect*/`) still targets the old Nero scene.

```bash
PY=/home/deepansh/sudhir/shoe_factory/.venv/bin/python
$PY build_phys.py                 # options: --jaw-shut 0.08 --grip-torque 3 --shoe-solid hull|box --dt 0.002 --solref 0.004
MUJOCO_GL=egl $PY test_phys.py    # -> build/test_report.json
MUJOCO_GL=egl $PY render_cmp.py   # -> build/colliders_*.jpg (before / after)
```

## What changed
| Part | Before | Now |
|---|---|---|
| Box flaps (brown box, box v1) | no colliders | 8 hinged flap bodies: 3 mm plate collider, crease spring, joint limits from "flat over the opening" to "hanging down the wall" |
| Gripper jaws | 2 boxes per jaw, pad collider 45 mm of an 83 mm pad | pad box = full pad; 7 convex pieces per jaw fitted to the finger meshes |
| Gripper palm, wrist camera | 1 box + 1 cylinder, camera none | 9 convex pieces + camera housing box |
| Torso, head camera, boom | 1 box, cameras none | 13 convex pieces + camera / boom colliders |
| Shoes | 23 axis-aligned boxes, capped at 8 cm | 20 convex pieces (sole and closed forefoot, per slice) + 9 oriented wall boxes that follow the collar outline and height |
| Contacts | MuJoCo default stiffness (solref 0.02), set at run time by the episode script | solref 0.004, solimp 0.95-0.99, elliptic cone, impratio 10, noslip 4, all in the MJCF |
| Friction | 1.0 almost everywhere | cardboard 0.45, shoe sole 0.9, shoe upper 0.6, pads 1.2, metal 0.4 (assumed, see below) |
| Jaw stroke | stock stop leaves the pads 17 mm apart; the episode script let them close 0.12 rad further, which lets the pads pass through each other | jaws stop at 0.08 rad, where the pad tips meet |
| Grip torque limit | 20 N.m (about 300 N at the pad) | 3 N.m (about 45 N at the pad centre) |

Model size: nq 113 -> 121 (8 flap hinges), nu 20 unchanged, actuator order unchanged. The `home` keyframe is rebuilt by joint name.
Shoe collider names kept where they still exist: `<shoe>_c<i>` (sole slices, now meshes), `<shoe>_u<i>` (forefoot), `<shoe>_w<i>p/n` (walls, boxes with a yaw), `<shoe>_heel`, plus new `<shoe>_heel_p/n`.

## Test results (build/test_report.json)
- Collider fit, share of the visible surface more than 3 mm outside every collider: jaws 50% -> 0%, torso 58% -> 0%, shoes 13-24% -> 0% (worst point 38 mm -> 3 mm), flap boxes 32% -> 8% (worst point 118 mm -> 6 mm; the rest is where flap edges were trimmed so neighbours and the table do not jam).
- Collider overshoot, share of collider surface more than 10 mm away from the visible surface: shoes 22% -> 1%, jaws 12% -> 0-7% (the convex pieces fill small concave gaps).
- Home pose: no robot contacts, 0.0 mm penetration. After 3 s: objects move <= 1.0 mm, flaps stay at their modelled angle.
- Flaps: a shoe dropped from 6 cm on each flap is stopped (penetration <= 1.9 mm), the flap bends up to 60 deg and comes back to within 4 deg.
- Pinch on the collar wall, then hold against gravity for 2.5 s: held, 2.8 mm slip, 0.07 mm pad penetration, 11 N. Old scene with the old jaw widening: held, 14 mm slip, 2.7 mm penetration.
- Speed: 3.5x real time with one shoe pair and one box active (old colliders: 8.7x), single thread, full scene. Convex shoe pieces cost most of this; `--shoe-solid box` is the faster fallback.

## Assumed, not measured (need real numbers)
- Jaw stroke and grip force of the real YUBI gripper. Both `--jaw-shut` and `--grip-torque` are guesses.
- Flap crease: stiffness 0.08 N.m/rad, damping 0.004, friction 0.008 N.m, board 0.6 kg/m2.
- All friction values; shoe mass (0.18 kg, same for every size) and box mass are unchanged from before.
- Arm gains, joint friction and armature are the ROKAE agent's assumptions (see `../robot_rokae/README.md`).

## Not done yet
- Collection code is not ported: planner margins, grasp geometry (`shoe_geo`, `grasp_options`), `lean.py`, `reachdb.npz`, speed limits of the AR5.
- Per-episode check that fails an episode on interpenetration (the fit above makes a collider-level check meaningful; the check itself is not written).
- Deformables: shoe collar, laces, cardboard walls are still rigid. Flaps are rigid plates on a spring hinge.
- Control delay, sensor noise, backlash. Real-vs-sim replay test.
- Box walls are 3 mm plates; safe up to about 1.5 m/s relative speed at this time step.
- ~~The wrist camera housing is drawn as a box floating about 5 cm from the gripper palm (inherited from the robot model); its collider follows that drawing.~~ Fixed 2026-11-28: `../robot_rokae/wrist_cam_mount.py` puts each wrist camera on a camera mount on the back of the YUBI gripper base (plate, standoff, camera housing with lens; colliders `<side>_flange_cam0..3`); the camera moved from 8.8 cm to 7 cm behind the gripper axis, same tilt and fovy. The unused camera mount the YUBI mesh carried on the front of the gripper (plate on a stem + camera body, mesh `yubi_base_3` and the parts of `yubi_base_0/2` beyond y = 0.034) is removed: trimmed mesh copies `../robot_rokae/src/meshes/yubi_base_{0,2}_trim.obj`, hulls `<side>_flange_h7/h8` dropped, `h3` clipped at the cut. Applied in place to `build/scene.xml`, `build_fixed/scene*.xml` and `../robot_rokae/build/scene_rokae*.xml`; a rebuild with `build_phys.py` keeps it (the mount parts are primitive visuals in the flange body, which get colliders automatically; hulls are refitted to the trimmed meshes).

## Fixed-base scene and ported collection code (added later on 2026-11-20)
- `build_fixed/scene.xml`: same rebuild applied to `../robot_rokae/build/scene_rokae_fixed.xml` (no base or lift joints; nq 117, nu 16).
  `python build_phys.py --src ../robot_rokae/build/scene_rokae_fixed.xml --out build_fixed`. `scene.json` and the room `mjcf/` files are symlinked from `../build/room_dr_final` by hand (the renderer's recolouring needs them); `reachdb.npz` is next to the scene (12.5 min on 16 workers).
- `../collect4/` = copy of `collect3/` ported to this scene. Changes in `episode_v2.py`: base / lift code and logging removed; no run-time jaw widening or solver overrides; shoe landmarks read from the new colliders (walls are oriented, side pinch closes along the wall normal); flaps are planner obstacles and flap contact is logged; AR5 joint speed limits enforced on every played trajectory (80%); heel pinch always puts the narrow pad inside; hand roll limited to 0 / +-12 deg (24 deg does not fit the true finger shape); held-jaw angles and grip_extra retuned. `dr_sample.py`: layouts must be feasible with roll <= 12 deg. `dr_config.json`: grip_extra 0.04-0.06.
- Test (small, physics only, seeds 0-23): 4 of 24 successful, wall 15-30 s per episode. All successes with zero robot contact on box / table, peak joint speed 0.71-0.80 of the limit. 0 of 10 with flap boxes. Two episodes rendered (6 videos each) to check the renderer.
  Data: `/mnt/drive2/shoe_factory_data/test_rokae/t4`.
- data.npz no longer has `base_xy_yaw`, `base_cmd`, `lift`. meta.json adds `flap_contact` and `peak_joint_speed_fraction`.
- Open: flap boxes (planner), failed grasps on side walls, sampling uses nominal grasp points that differ from the new wall positions, head camera view is largely covered by the AR5 forearm.

## Physics pass 2 (2026-11-20, later)
- `audit_static.py`: every visible static surface within arm reach has a collider within 15 mm. The only uncovered area in the checked volume is the window pane behind the table (y = 0.65 m), which the arms cannot reach.
- Materials (build_phys.py): shoe collar / upper and finger pads are slightly compliant (solref 0.008 / 0.006), everything else stiff. Shoe mass follows size: 0.30 kg for a 25.8 cm shoe, scaled with length cubed (was 0.18 kg for all). Box mass from board area at 0.6 kg/m2. All assumed.
- Episode script (collect4): command latency of 0-2 control steps (20 ms each) per episode; flap crease stiffness x0.5-2; per-episode flap angles (60% folded down, 20% half open, 20% as modelled) with the spring pre-loaded so each flap rests where it is put; mass scales instead of absolute masses; table friction 0.4-0.9.
- Interpenetration check: deepest contact per pair is logged in meta.json (`max_penetration_mm`); an episode fails above 2 mm for robot contacts and 3 mm for pad-shoe, shoe-box, shoe-table, shoe-flap.
- Layout sampler keeps shoes clear of the flaps (uses build_report.json next to the scene).
- Test, 48 attempts physics only (`test_rokae/t8`): 10 successful. Deepest contacts in a 24-attempt run: pad-shoe median 0.46 mm (old scenes 1.6-1.7 mm), shoe-table 0.70 mm, shoe-box 0.39 mm.
- Flap boxes: only 4 of 48 sampled layouts used one and none succeeded; with flaps the carton leaves too little reachable table for two shoes. Needs a decision (bigger table area / flaps folded in the real setup?) and planner work.

## Physics pass 3 (2026-11-20, evening): what would break on the real robot
- Failed grasps: the true finger body landed on the shoe's tongue (the grasp check ignored gripper-shoe contact). New `grasp_clear()` rejects grasp poses where any gripper part sits in the shoe. Failed grasps 40 -> 9 per 48 attempts.
- Set-down: toe gap to the box end wall 3 mm -> 7-16 mm, side gap 4 -> 5-9 mm (the toe caught the wall and lifted the box under small physics changes).
- Shoe mass split 62% sole / 38% upper (assumed). Randomised per episode: grip torque x0.7-1.5, arm stiffness x0.7-1.4.
- Episode fails if any joint falls more than 0.2 rad behind its (delayed) target. Typical: median 0.08 rad, which is lag (33-66 ms) times speed.
- `collect4/robust.py`: replays a successful episode's commands open loop under changed physics. Commands are now saved at 50 Hz as `cmd50` in data.npz.
  Last run (17 episodes, `test_rokae/rob3`): same physics 16/17, 1 ms time step 17, friction x0.7 14, x1.3 17, shoe +30% 16, -30% 14, grip force x0.6 17, x1.6 17, arm stiffness x0.6 17, +1 delay step 17, box +50% 17.
  Replays are not bit-identical to the recording (solver warm start differs), so one borderline episode can flip.
- Latest test: 15 of 64 attempts succeed (`test_rokae/t13`). Remaining failures are reach / path planning with the AR5 wrist limits (+-50 deg), not contact physics.

## Physics pass 4 (2026-11-20, night)
- Compliant collar (`--collar spring`, default): each collar wall and heel piece is a child body on a slide joint along its normal (3000 N/m, 12 N.s/m, armature 0.02 kg, +-6 mm; assumed). Sibling pieces are excluded from each other. nq 117 -> 189 (fixed scene). Stiffness randomised x0.5-2 per episode. Pinch test: 0.65 mm give at 6.5 N, shoe held, 3.3 mm slip.
  Collection code treats a shoe as its body plus child bodies (`kids()`).
- Flap boxes tested alone (`collect4/flaptest.py`, 24 seeds): 4 no layout, 3 of 20 succeed; failures are reach / path planning, same as plain boxes.
- Test with the compliant collar (`test_rokae/t14`): 9 of 64 succeed; robustness replay (`rob4`, 9 episodes): 9/9 for every change except friction x0.7 (8/9).
- Still not possible from sim: measured gripper stroke / force, friction, weights, arm tracking; real-vs-sim replay. Laces, tongue and box walls are rigid.

## Gripper facts from the published YUBI hardware (looked up 2026-11-20)
Sources: https://github.com/Toyota/yubi-hw (BOM `docs/BOM/YUBI Gripper_DYNAMIXEL_BOM.md`), paper https://arxiv.org/html/2606.10244.
- Motor: one DYNAMIXEL XM430-W350-R drives both jaws through two 30-tooth spur gears (1:1). Stall torque about 4.1 N.m at 12 V is from my memory of the ROBOTIS datasheet, not re-checked. `--grip-torque` default is now 2.5 N.m (about 60% of stall), randomised x0.6-1.5 per episode.
- Pads: 3D-printed PLA finger pads in two widths (t30 left / right, t20 reversible), which matches the 30 mm and 20 mm pad boxes in the model; the BOM also lists rubber sheets (Hyper V sheet) for left and right. Pad friction 1.2 (rubber on shoe) stays an assumption.
- Not published: jaw opening range, closed aperture, gripper mass, control mode. The paper shows the fingertips pinching a nut, so the jaws do close further than the model's stock zero (pads 17 mm apart). At `--jaw-shut 0.08` the visible fingers are still 4 mm apart at the tip, so they never pass through each other.
- Drop from 15 to 9 of 64 after the compliant collar: same 64 layouts; 7 episodes flipped to fail (3 by the rejection rules: box lifted, 3.3 mm finger-shoe overlap, robot touched table; 4 by planning: set-down or pick), 1 flipped to success.

## Sourced values and final checks (2026-11-20, late)
- XM430-W350-R stall torque 4.1 N.m at 12 V confirmed (ROBOTIS e-manual). Grip limit 2.5 N.m stays.
- Shoe reference mass 0.25 kg at 26.8 cm (product listings: about 250 g per size-42 leather sneaker), randomised x0.8-1.5. Box mass randomised x1.2-3.0 (general sources: 225-450 g per empty shoe box).
- Friction from reference tables (rubber on cardboard 0.5-0.8, cardboard 0.43, leather 0.3-0.6): sole 0.7, upper 0.5, pad 0.9, cardboard 0.45. MuJoCo uses the larger value of the two surfaces in contact.
- Box walls and flaps: slightly compliant contact (solref 0.006) as a stand-in for wall flex.
- Tests on this scene: 13 of 96 attempts succeed (`test_rokae/t15`); robustness replay 12-13 of 13 under every change (`rob5`); flap boxes alone 6 of 40 feasible layouts, 8 of 48 seeds with no layout (`f2`), which is the same rate as plain boxes.

## Jaw closing limit from the published geometry (`jaw_touch.py`)
The two fingers of the published YUBI meshes first cross in front of the gear housing at about 0.11 rad past the model's zero (near 18 mm back from the tip). So the physical closing limit is about 0.11 rad; the model stops at 0.08 rad, 4 mm before the fingers touch.
The grasps in this task hold at 0.00-0.045 rad (15 mm heel counter, 8 mm collar wall), so they do not depend on where exactly between 0.08 and 0.11 rad the real stop is. They do depend on the real gripper closing below the 17 mm pad gap of the model's zero pose, which the YUBI paper's nut pinch shows it does.

## Flap angles follow the real clips
The UMI and teleop recordings show the carton with its flaps spread open. `dr_sample.sample_flaps` now uses: 50% as modelled (+-15 deg), 30% half open, 20% folded down. Flap-box-only test `test_rokae/f3` (48 seeds): see the numbers in the task notes. The teleop clips also close the flaps over the shoes at the end; that step is not part of the sim task.

## Physics pass 5 (2026-11-20/21): contact-routine fault, flexing walls, no box colliders on moving objects
- Fault found: MuJoCo's box-box routine reported a 0.6 m overlap between the resting box floor and the table (one step, after 16 s at rest) and launched the box. Same three layouts in every test since pass 3; hidden by earlier failure reasons.
- Box walls bend: each wall is a child body hinged at its bottom crease (20 N.m/rad, damping 0.25, armature 2e-3, +-0.2 rad; assumed). Flaps hang on their wall. `--box-walls rigid` restores the rigid box. The first, lightly damped version was unstable; `stab_test.py` checks idle stability with random taps at 2 ms and 1 ms.
- 105 box colliders on moving objects (pads, collar walls, heel, carton floors and walls, flaps) are 8-corner convex meshes. Pads, collar walls and heel keep a non-colliding marker box with the old name (the collection code reads its size and orientation); the colliding mesh is `<name>m`. Robot links still have box colliders.
- Episode guard: any contact deeper than 15 mm fails the episode as "simulation contact fault".
- Cardboard contact stiff again (solref 0.004); the hinges carry the wall flex.
- Tests (`test_rokae/t20`, `rob10`, `f7`): 15 of 96 attempts succeed; robustness 14-15 of 15 for every change; flap boxes 3 of 35 feasible layouts; 311 runs scanned: no thrown box, no contact fault; finger-shoe overlap above 3 mm in 5 of 311 runs (all rejected), 0.86 mm median in successes; 13 s compute per successful episode.
- Deep finger-shoe overlaps traced: the injected "missed grasp" skipped `grasp_clear`, so the pad came down on the heel counter with about 100 N (contact normal vertical, heel piece pushed past its 6 mm travel). The check now applies to missed grasps too. Test `test_rokae/t21`: 16 of 96 succeed; overlaps above 3 mm in 1 of 96 (3.6 mm, a failed set-down with four release retries, rejected). Side effect: only 1 missed-grasp event in 96 attempts (was about 5), because most offset grasp points are now rejected; the miss offset needs to move the hand clear of the shoe (diversity work).

## Diversity additions (collect4, 2026-11-20 night)
- Colourways: `texrand.recolour_objects` + `appearance.objects` in dr_config.json / spec. Light unsaturated texels take a "light" colour, near-black texels a "dark" colour, saturated texels get a hue rotation, then tint and gain. Masks come from the UVs of `mjcf/dyn_<name>.obj`. Shoes of a pair share one colourway; 30% keep the original.
- Missed grasp: the offset now moves the hand along the closing axis to outside the shoe (heel: behind the heel), so both pads close on air. Test `test_rokae/t22` (96 attempts): 16 succeed, 5 missed-grasp events, no overlap above 3 mm, two episodes rendered with colourways.
- Shape / size variants: `EXTRA_SHOES` (v4-v7) and `EXTRA_BOXES` (umi_box_v4-v6) in build_phys.py are scaled copies of baked objects (mesh `scale`, same texture), added before collider fitting so each gets its own colliders, collar springs and mass. They are parked at x = 40 m and up on small support plates. `collect4/variants.json` lists all 8 shoe pairs and 7 boxes (collect4 no longer reads `../variants.json`). The insole height is read from the sole colliders per shoe. The build now links scene.json and the baked mjcf files itself. nq 205 -> 366; speed with one pair and one box active 4.6x -> 2.5x real time.
  Test `test_rokae/t23` (96 attempts): 20 succeed; successes per shoe v0 3, v1 0, v2 2, v3 1, v4 5, v5 1, v6 3, v7 5; per box v2 4, v3 3, v4 5, v5 5, v6 3, v1 0 of 5, brown box not sampled; no overlap above 3 mm, no contact fault.
- Flaps are no longer planner obstacles (`robot.flaps_as_obstacles` / env FLAPS_OBST restores it): moves may brush a flap, the simulation decides. Flap-carton-only test `test_rokae/f8` (48 seeds, all 8 shoe variants): 16 no layout, 6 of 32 succeed (was 3 of 35); one success pushed a flap by 36 deg. New rejection: any robot-robot contact fails the episode.
- 27 cm shoe (v1) tested alone with plain boxes (`test_rokae/v1a`, 40 seeds, `ONLY_SHOES` / `ONLY_BOXES` env of flaptest.py): 5 succeed. It is not broken, only less often reachable; first failing step is mostly "next step not feasible" (no reachable place pose for that grasp) and "gripper in shoe" (finger body against the tongue).
- Self-contact rule re-tested (`test_rokae/t24`, 96 attempts): 18 succeed, 4 episodes rejected as "robot touched itself", no overlap above 3 mm.
- Heel pinch tested alone (`test_rokae/heel1`, 32 seeds, `ONLY_STYLES=heel`): 3 succeed. It is rare because (a) it allows one hand orientation only (narrow pad inside the heel cup), which the AR5 wrist (+-50 deg) often cannot reach, and (b) on some shoe variants even the 20 mm pad touches the curved corner pieces of the heel cup. Left as an available but rare style.

## Wrist-limit comparison (2026-11-21)
`build_fixed_ds/` = same physics build on `../robot_rokae/build/scene_rokae_ds_fixed.xml` (new files, made with `build_robot_rokae.py --limits datasheet --out build/scene_rokae_ds.xml`: j6 +-60 deg, j7 +-90 deg instead of +-50 / +-50), with its own reach table.
Same 96 seeds (the sampler uses the reach table, so layouts differ): datasheet limits 27 succeed (`test_rokae/ds1`), conservative limits 18 (`t24`). Flap-carton successes 5 vs 0; the 27 cm shoe v1 1 vs 0; heel pinches 10 vs 8.
Reach table with datasheet limits: 34% (left) / 42% (right) of hand poses reachable at both heights.
Which limits apply to the delivered arm is still a question for ROKAE; collect4 keeps using `build_fixed/` (conservative) until that is known.

## Spring-mounted tongue (2026-11-21)
- The two closed slices in front of the opening (`u<i>`, tongue and first laces) are child bodies on a vertical slide joint: 700 N/m, 6 N.s/m, armature 0.02 kg, 18 mm travel (assumed). Measured: 7.3 mm at 5 N, 14.5 mm at 10 N, 0.17 mm sag, returns on release.
- Planner: finger-tongue overlap up to 4 mm is allowed at the grasp pose and on paths (`TONGUE_MAX`). Episode rule: tongue pressed more than 12 mm fails the episode; `tongue_pressed_mm` is logged.
- History: allowing any tongue contact gave 22 of 96 successes but 10 failed episodes with the pad crushing the tongue (23 mm, pad-shoe overlap 3-7 mm). With the 4 mm allowance and the 12 mm rule (`test_rokae/t27`): 18 of 96 succeed, no overlap above 3 mm in any episode, tongue pressed 0.5 mm at the median and 2.1 mm at most in successes.
- Robustness replay on the 22-success run (`rob11`): 20-22 of 22 for every change except friction x0.7 (17 of 22).
- Set-down margin: the side gap to the box wall is now 25-40% of the spare width (2 x inner half width - 2 shoe widths), clamped 4-20 mm (`SIDE_F`), instead of a fixed 5-9 mm. Traced cause of the low-friction replay failures: the second shoe's sole pressed on a side wall (about 8 N per contact) and lifted the box. Test `test_rokae/t28` / `rob12`: 16 of 96 succeed, no overlap above 3 mm; robustness 14-16 of 16 for every change, friction x0.7 14 of 16 (was 17 of 22), no box lifted in any replay; the remaining replay failures are "final check failed" (shoe not flat or not fully inside).
- Head-camera coverage by the robot (collision silhouette, pinhole view of `umi_head_cam`, 6 successful episodes of `t28`, every 15th frame): mean 18%, median 16%, 90th percentile 28%, peaks 35-42% while an arm reaches across. Render check of the final scene: 2 episodes, 6 videos each, 25-30 s per episode.
- Remaining replay failures in `rob12` looked at: 3 of the 5 are one episode (ep00092): under lower friction, weaker grip or a heavier shoe the shoe slipped in the grip, the finger pressed the tongue 8 mm and the shoe ended tilted 42-67 deg. In the recorded run itself the tongue was pressed under 1 mm (all 16 successes: 0.2-0.9 mm), so the recording gave no sign that this grasp was marginal. The tongue rule is tightened from 12 mm to 5 mm anyway; it would not have removed this episode. The other two: a pick that slipped under low friction (shoe stayed on the table) and a 0.0 mm brush of the box or table for 25+ steps with the softer arm.
- `collect.py --robust`: an episode that passes all checks is replayed twice with no feedback (friction x0.7; grip torque x0.6) and kept only if both replays also succeed. `robust_check` is written to meta.json. Test `test_rokae/t29` (96 attempts, tongue rule at 5 mm): 16 pass the normal checks, 2 are dropped by the filter (both in the low-friction replay, one of them the fragile grasp found earlier), 14 kept; no overlap above 3 mm; tongue pressed at most 0.9 mm in kept episodes; one episode rejected for the tongue pressed 34 mm. The filter adds two physics passes per passing episode (326 s vs about 260 s for the 96 attempts).

## 300-layout confirmation and stiff end stops (2026-11-21)
- `test_rokae/big1`: 300 fresh seeds (1000-1299), physics only, `--robust`. 69 kept (23%); robustness filter dropped 2; no thrown box or contact fault; 1 episode with overlap above 3 mm (4.0 mm, rejected). Kept episodes: all 8 shoe pairs (5-12 each), all 7 boxes (flap cartons 3 in total), 121 side and 17 heel pinches; tongue pressed at most 1.4 mm; finger-shoe overlap 0.85 mm median; 27 s compute per kept episode including the two replays.
- Fault found there: three rejected episodes had the tongue 34-55 mm down (travel 18 mm): the slide joint's end stop was soft and a pad pressing with 30-40 N drove the piece through the sole. All spring joints (tongue, collar, box walls, flaps) now have `solreflimit="0.004 1"`. Tongue under 40 N: 18.5 mm, under 100 N: 18.7 mm.
- Planner tongue allowance removed (`TONGUE_MAX = 0`): with 4 mm allowed, some approaches pressed the tongue to its end stop (18 mm) and the pad overlapped it by 3-3.5 mm (4 of 96 in `t30`, all rejected). Same 96 seeds without the allowance (`test_rokae/t31`, `--robust`): 26 kept, no overlap above 3 mm in any episode, tongue pressed at most 1.2 mm in any episode. The tongue stays spring-mounted in the physics.

## Human-like motion, first round (collect5, experimental; 2026-11-21)
- `collect4/motion_stats.py <dataset>`: hand tilt, vertical share of travel, wrist-turn timing, both-arms-moving share. Baseline (`t31`): carried shoe tilt 11.5 deg median / 12.8 p90, 37% of travel vertical, both arms moving 0%, nothing moving 29%.
- Hand spin about its own axis per move (reach / transport / back), baseline `big1`: above 90 deg in 22% / 23% / 18% of moves.
- `collect5/mmotion.py`: mink (1.3.0, daqp) follower on a robot-only model (nv 18): FrameTask (position cost 30, orientation cost varies along the path), PostureTask pulled to the goal posture towards the end, DampingTask; limits: ConfigurationLimit, VelocityLimit (AR5 x0.8), CollisionAvoidanceLimit between the arms (3 cm). 1-3 ms per step. Used for hand paths in `plan_reach`; falls back to the joint-space spline when it cannot follow.
- Tried and not effective: tilted carry via the follower (gives up with wrist joints 5-7 at their limits on 27 of 56 paths at +-50 deg and 75 of 119 with datasheet limits; carried tilt stays about 12 deg); hand leans of 24-36 deg at the grasp (fingers close fine, placing in the box is rarely feasible).
- Effective so far: grasp direction chosen for least twist of the hand from its current pose, box slot for least turn of the shoe, approach along the hand's own axis, shorter lift and lower hover. `test_rokae/h9` (96 attempts): 22 kept; spin above 90 deg in 16% / 12% / 13% of reach / transport / back moves.
- Not done: both arms moving at once, grip pre-shaping tied to the reach, in-air hand-over, retiring without re-orienting the hand.
- Round 1b (`test_rokae/h10`, 96 attempts, 26 kept): retiring keeps the hand's posture (position-only IK to the rest point from the current pose): spins above 90 deg on the way back 13% -> 3%. `anticipate()`: the free hand drifts to a hover point above the second shoe while the first arm reaches (background queue `BG` played in `tick()`); it happened in 14 of 26 kept episodes, but both arms move at once only 1% of the moving time, because it is one short move per episode. Overall spins above 90 deg: 11% of moves (reach 13%, transport 16%, back 3%).
- In-air hand-over (`air_handover`, `need_air` in collect5): implemented, attempted 9 times in `test_rokae/h12` (96 attempts), never completed: 7 times the second hand found no grasp on the held shoe, 2 times the first hand had no path to the hand-over point; each time the shoe was put back on the table. Reason: both grasp styles put one finger inside the foot opening, and the opening (about 52 mm inside) does not take two finger bodies at once. A hand-over needs a second grasp type that stays outside the opening (for example the toe end between the fingers, top and bottom), which does not exist yet. `h12` otherwise: 27 kept, spins above 90 deg in 11% of moves, both arms moving 2% of the moving time.
- Across-heel grasp (style "across", both fingers outside): 32 executed, 20 failed, none kept (`test_rokae/ac2`): the jaws open as a V, so on a 7 cm heel the pads touch only at their tips at a steep angle. Left in the code, not in the default styles. `V2_STYLES` env forces the grasp styles of an episode.
- In-air hand-over with heel + collar pairing (`test_rokae/h13`, 96 attempts): 8 attempts, none completed (5: second hand has no grasp that also reaches the box; 3: no path to the hand-over point); the shoe goes back on the table each time. 27 kept, same as without it. The code stays as a first try before the table hand-over.
- Mounting-height study (kinematics only, 20 table points x 8 hand directions, either arm, conservative wrist limits): share of hand poses reachable at hand leans of 0 / 30 / 45 / 60 deg from vertical. Shoulders 0.40 m above the table (current): 60 / 49 / 41 / 35%. 0.30 m: 51 / 50 / 44 / 33%. 0.20 m: 31 / 48 / 46 / 35%. 0.10 m: 2 / 33 / 42 / 40%. Lowering the arms does not make leaned poses much more reachable and costs the vertical ones, so mounting height is not what keeps the hand pointing down; the grasp and set-down geometry is (finger body against shoe and box walls).
- Overlap of the arms (`start_second` in collect5): while the first arm carries its shoe, the second arm plays its reach to the second shoe in the background and waits above the grasp. First version (`h14`): triggered in 41 of 96 episodes, both arms moving 5% of the moving time, but kept fell 27 -> 19 (arm could not follow 7, box disturbed 3, self-contact 2 among the triggered ones). Tightened to shoes at least 8 cm on the arm's own side and 25 cm from the box (`h15`): numbers in the task notes.

## Arm self-collision: planner gap found and fixed (2026-11-21)
- "arm could not follow its command" was not servo lag or wrist speed: the forearm (link5) was pressing on the upper arm (link2) with the elbow folded past about 140 deg, and the planner's `collides()` only compared an arm with other bodies. Trace: constraint torque 19-39 N.m on joints 3-5, wrist motor at its 19 N.m limit, commanded speed low.
- Fix in `collides()` (collect5 and collect4): contacts between two bodies of the same arm (jaws excluded) closer than 4 mm fail the pose; arm link and flange colliders get a 6 mm contact margin in the planning model so the approach is seen before touching.
- collect5 `test_rokae/h18` (96 attempts): 33 kept (19-21 before), 0 rejected for not following (14-15 before), tracking error in kept episodes 0.019 rad median / 0.036 max (0.10 / 0.19 before); the check rejected 97 planned poses, all link2-link5. This run also has two other changes in collect5: wrist joints held to 55% of their speed limit, and velocity feed-forward in the servo model (`servo_feedforward`, 0.7-1.0 per episode), so the tracking gain is not attributed.
- collect4 (stable) with only the self-collision check, `--robust`: see `test_rokae/t32`.
  Result `t32` (96 attempts, seeds 1000-1095, `--robust`): 31 kept (26 on the same seeds before the fix), no episode rejected for not following, no overlap above 3 mm, tracking error in kept episodes 0.071 rad median / 0.113 max. So the self-collision check gives the kept episodes; the tighter tracking in collect5 (0.019 rad) comes from the velocity feed-forward. Previous collect4 episode script: /dev/shm/collect4_episode.bak (temporary).

## Correction: the carried shoe IS tilted in collect5 (2026-11-21)
My earlier measure ("hand tilt while carrying", median about 12 deg) mixed in the grasp's own roll and the vertical lift and set-down, and hid the effect. Measured on the shoe itself, as the largest tilt from level during each carry:
- collect4 (`big1`, 138 carries): median 2 deg, p90 40 deg, 14% of carries tilted more than 15 deg.
- collect5 (`h18`, 66 carries): median 17 deg, p75 23, p90 27, 62% of carries tilted more than 15 deg.
- collect5 with the extra tilted via-point in joint-space moves (`h19`): median 16 deg, 56% above 15 deg, 33 of 96 kept: no further gain; the change is harmless and stays.
So the tilted carry has been working since the mink follower went in; the statements above that it was "not achieved" are wrong.

## collect5 validation (2026-11-21): `test_rokae/h20`, 150 fresh seeds (2000-2149), physics only, `--robust`
53 kept (35%). No overlap above 3 mm in any episode, no thrown box or contact fault. Robustness filter dropped 1. Kept episodes: all 8 shoe pairs (4-13 each), 6 of 7 boxes (flap cartons: 1), 88 side and 18 heel pinches; second hand reached during the carry in 20, free hand moved ahead in 19; finger-shoe overlap 0.91 mm median / 1.51 max; tongue pressed at most 1.5 mm; tracking error 0.019 rad median / 0.048 max.
Rejections: no plan for a pick or set-down 86, robot touched box or table 5, correction failed 3, self-contact 1, final check 1, not robust 1.
