# UMI table scene: bake -> MuJoCo -> web viewer

Same pipeline as `test/sim` (see `HANDOFF.md`), for the UMI table scene. Nothing under `test/` is modified; the
factory scripts are called unchanged where possible and adapted copies live in `scripts/`.

## One command

```bash
cd /home/deepansh/sudhir/shoe_factory/umi_env
sim/run_pipeline.sh build/umi_start.blend <name> preview      # or: final
```

Output: `sim/build/<name>/` (`mjcf/factory.xml`, `scene.xml` with the robot and keyframe `home`, `renders/*.png`,
`verify.json`, `timings.txt`, logs) and the static viewer in `sim/web/dist/`. Exit code is non-zero if the settle
check or the headless page check fails. `sim/build/<name>/` is deleted and rebuilt on each run.

View the result: `cd sim/web && PATH=/home/deepansh/et-agents/bin/node/bin:$PATH npx vite preview` (127.0.0.1:8790).

Options (environment): `UMI_BASE="x,y,yaw_deg"` (default `0,-0.90,90`), `UMI_LIFT`, `UMI_FOVY` (default 100),
`UMI_HAND_DX / UMI_HAND_FWD / UMI_HAND_DZ` (arm home pose), `UMI_ARM_IK=0`, `TASK_DENS` (px/m of the task atlas,
default 1200), `BAKE_CPU=1`, `FORCE_GPU=1`, `BAKE_TIMEOUT` (s; default 1200 preview, 7200 final), `SKIP_WEB=1`,
`UMI_PORT`.

## Steps (what the script runs)

| step | command | pilot time |
|---|---|---|
| prep | `blender -b <blend> --python scripts/prep_blend.py -- build/<name>_packed.blend build/<name>`: packed private copy, `src_objects.json` (dynamic objects' poses and props), convention warnings | <1 s |
| bake | `TABLE_KEEP=<dynamic names> NOSHADOW_KEEP=1 BAKE_GPU=1 blender -b <packed> --python test/sim/scripts/bake_export.py -- build/<name> <quality>` (unchanged) | 39 s (preview, GPU) |
| collision | `blender -b <packed> --python test/sim/scripts/collision.py -- build/<name>` (unchanged) | <1 s |
| mjcf | `blender -b --python scripts/make_mjcf_umi.py -- build/<name>` (adapted copy) | 2 s |
| scene | `python scripts/build_scene_umi.py build/<name>`: robot + cameras + keyframe, `viewer.json` | 2 s |
| verify | `MUJOCO_GL=egl python scripts/verify_render.py build/<name>`: 2 s of simulation, checks, PNGs, `episode.json` | 3 s |
| publish | `scripts/publish_umi.sh build/<name>`: KTX2 + meshopt, robot GLB, `vite build` | 15 s |
| webcheck | serves `web/` on 127.0.0.1, `node shot.mjs .../dist/` with system Chrome, stops the server | 6 s |

Whole pilot run: 67 s (preview, 1024 px atlases, 24 samples, RTX PRO 6000 idle). `npm ci` in `web/`: 6 s (once).
`final` quality has not been run.

## Conventions the scene must follow

- **`sim` custom property** on every object: `static` (baked + box colliders), `dynamic` (free body), `visual`
  (baked, no collider). Missing = static (prep prints `PREP-WARN`).
- **Dynamic objects** are found by `sim == "dynamic"`; no name list to maintain. They need: a mesh object, unit scale,
  no parent, a unique name of `[A-Za-z0-9_]` only (no `.001`). The object origin and rotation become the MuJoCo body
  frame. Collider is chosen from custom props:
  - `size_m = [L, W, H]` -> hollow box of five 2.5 mm walls. Origin must be at the bottom centre, L along local x.
    Open side is detected from the mesh; override with `open = "top" | "bottom"`.
  - `asset = "sneaker"` (or `collider = "boxes5"`) -> 5 flat-bottomed boxes along the long axis, capped at 5.5 cm
    (`collider_height`).
  - otherwise (or `collider = "hull"`) -> convex hull of the visual mesh.
  - mass: `mass` prop in kg, else by `asset` (sneaker 0.18, carton_box 0.12, printed_lid 0.08), else 0.05.
- **Dynamic objects must start resting on their support and not intersect anything.** A static collider that starts
  more than 4 mm inside a dynamic object is switched off with a WARNING in the `scene` step.
- **Frame**: Z up, metres, table top at z = 0.745 (`TABLE_Z` in `build_scene_umi.py`), robot on the -Y side.
- **Images**: keep the .blend where its relative image paths resolve (the script opens it in place and packs a copy).
  Copying the .blend to another folder depth breaks `//../tex/...` paths.
- **UVs / materials / modifiers**: no bake UVs needed. The bake creates its own `bake` UV map (smart project) and
  applies all modifiers and converts curves/text to meshes. Materials may use any nodes, image textures through a UV
  map, or object/generated coordinates. Zero-area faces are removed. Objects with `hide_render` are skipped. Lights
  and emission are baked in; there is no real-time lighting of the scene (the robot is lit by MuJoCo lights / an
  environment probe).
- **Texture sizes**: atlases are power-of-two, at most 1024 px (preview) or 4096 px (final), 80 / 300 px per metre for
  the scene, 1200 px per metre for dynamic objects. Source images of any size are fine; more than the atlas density
  is wasted. The viewer ships a "hi" set as baked and a "lo" set capped at 2048 px.
- Optional: objects named `wall_*`, `ceiling*`, `floor` are treated as the room shell by the bake (half the texel
  density, faces not visible from inside are culled). `umi_*` names are all treated as props, which works but
  spends 4 atlases on the floor, ceiling and two walls.
- **Cameras** in the .blend become view presets in the viewer. `umi_head_cam` in MuJoCo comes from `../cam.json`,
  not from the .blend camera.

## Robot placement

Base at (0, -0.90), yaw 90 deg (facing +Y), lift 0.669 m -> shoulders 1.245 m, 0.50 m above the table. The chest is
about 10 cm behind `umi_head_cam`. Arm home pose is solved by IK: both gripper tips 16 cm above the table at
x = +-0.24, y = -0.25, pointing forward-down. Cameras in `scene.xml`: `umi_head_cam` (world-fixed, cam.json pose,
fovy 100), `ext34`, `ext_side`, `table_top`, `ext_wide`, plus the robot's `head_cam`, `left_wrist_cam`,
`right_wrist_cam`.

## Problems hit

1. `make_mjcf.py` hard-codes the factory packing-table region to pick free bodies and keys hollow-box colliders on
   `shoebox` names -> adapted copy `make_mjcf_umi.py`.
2. The bake applies transforms and re-centres each object, so free bodies came out world-aligned at the bbox centre
   and custom props were lost. `prep_blend.py` now saves the source poses/props and the MJCF uses them. The viewer
   pose file is converted back to the glTF node frames (`mjcf/dyn_frames.json`).
3. Sneakers as a convex hull never came to rest (rocker sole: about 0.15 rad/s jitter, slow creep) -> 5-box compound.
4. `umi_black_item_1` (random clutter on the black table) pokes 34 mm into `umi_printed_lid`; the lid jumped 19 mm
   and tilted 8 deg. Its collider is disabled automatically for now. Fix in the .blend: keep the random items clear
   of the lid.
5. Robot: with the reference arm pose the hands hang 0.43 m below the shoulders, so at a low lift they were inside
   the table. Placing the robot so its own head camera coincides with cam.json (lift 0.44) is not workable for that
   reason. Current placement: higher lift, standing further back, arm pose by IK.
6. The right arm's joint ranges are not mirrored (`right_joint4` range is -1.01..2.14, the reference pose has -1.97),
   so the mirrored reference pose is outside the limits and gets pushed in simulation. The IK picks an in-range
   right-arm configuration, so the two arms are not mirror images of each other. This is in `test/sim/robot`
   (`build_robot.py`) and affects the factory scene too; not changed here.
7. Robot generator scripts write next to themselves. To keep `test/` untouched they are copied to `sim/robot/` on
   each run, with symlinks to their inputs. Mesh paths in `scene.xml` are relative (`../../../../test/sim/robot/...`).
8. The .blend stores relative image paths; a copy in another folder lost all textures (see conventions).
9. Playwright's chromium is not installed; `web/shot.mjs` falls back to `/usr/bin/google-chrome` (swiftshader,
   about 13 fps at 1280x800).
10. Viewer had factory-specific constants (start view, robot blocker box, light-probe position, task button). They
    now come from `scene/viewer.json`; the task button is hidden when `episode.json` has a single frame.

## Not done / not verified

- `final` quality bake, the CPU fallback path and the busy-GPU branch of `run_pipeline.sh` were not exercised.
- The brown box's open flaps are visual only (collider = the 5 box walls).
- No task planner or episode for this scene; `episode.json` only holds the settled pose so the viewer can place the
  robot.
- Fisheye post-process (`../scripts/cam_model.py`) was not applied to the `umi_head_cam` render or compared with
  the reference frames.
- Viewer checked only by headless screenshot of the start view (and once the `umi_head_cam` view); walking
  collision and touch controls were not exercised. `?q=lo` not checked.
- Running Blender wrote `__pycache__/*.pyc` files inside `test/tools/blender-3.6.23-linux-x64/` (bytecode only).
