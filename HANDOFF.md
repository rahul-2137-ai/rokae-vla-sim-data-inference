## Shoe-factory simulation: handoff

**Goal:** a realistic MuJoCo simulation of a small shoe factory. A bimanual mobile robot packs a pair of kids' sneakers into a shoebox heel-to-toe. The work comes in three stages:
1. Scripted demonstrations and videos.
2. RL or imitation training, using MuJoCo Warp on GPU.
3. A browser viewer for walking the factory and replaying episodes.

**Layout**
- `factory/`: reference footage of the real factory.
- `test/factory_scene.blend`: source scene. It is built by `test/scripts/build_scene.py`; the packing assets come from `test/scripts/packing_v2.py`.
- `test/sim/`: everything for the simulation.
  - `scripts/`: bake pipeline.
  - `native/`: MuJoCo scenes and planner.
  - `robot/`: robot model.
  - `build/`: bake and recording output.
  - `web/`: three.js viewer.

**Pipeline**
1. **Bake:** `test/sim/scripts/bake_export.py`, run inside Blender 3.6.23. It Cycles-bakes the static scene into lightmap atlases (OIDN denoise, hable tonemap) and writes `factory.glb` and `scene.json`.
   - The 4 task objects get their own high-density atlas, named "task".
   - Atlases are joined, then split back by a unique face attribute `_bk_src`.
   - Environment-variable options:
     - `TABLE_KEEP`: objects to keep separate.
     - `MOVE=name:x,y`: start-position override.
     - `NOSHADOW_KEEP=1`: stops the kept objects from leaving baked shadows.
     - `BAKE_GPU=1`.
2. **Colliders:** `collision.py` builds box colliders from the source scene.
3. **MuJoCo export:** `make_mjcf.py`, run in Blender, writes `build/<name>/mjcf/factory.xml`.
   - Static atlas meshes are unlit: emission 1, headlight off.
   - Table items become free bodies.
   - Box walls are 2.5 mm thick.
4. **Robot:** `test/sim/robot/build_robot_v2.py` builds `robot2.xml`.
   - The LinearBot base and lift come from i2rt (MIT, `robot/ref_src/i2rt`), with a lift slide joint (0–1 m, position actuator).
   - The chest and base-detail meshes are in `robot/chest`.
   - Two AgileX Nero arms with YUBI grippers come from `build_robot.py`: gravity compensation, jaw kp 60, force range 20, condim-4 finger pads.
   - Cameras: `head_cam`, `left_wrist_cam`, `right_wrist_cam`.
5. **Scenes:** in `test/sim/native/`.
   - `build_scene.py <bake>` builds `scene.xml`: factory plus robot. It sets lift 0.82 in the keyframe, statistic extent 4 and znear 0.004 so the robot cameras don't clip.
   - `build_train_scene.py [--no-visual]` builds `train_scene*.xml`: only task colliders, hulls capped at 32 vertices, and sneakers as 5-box compound colliders capped at 5.5 cm high.
   - `build_lean_scene.py` builds `lean_scene*.xml`: robot, table and the 4 task objects only.
6. **Planner:** `pack_bimanual.py`.
   - Joint grasp and place planning: IK by damped least squares with restarts, plus backtracking.
   - Placement is re-planned live from each shoe's measured footprint in the hand. The second shoe is fitted into the remaining space ("nesting").
   - Each shoe is lowered until it touches the box floor or the box moves.
   - Peel-off release: open slightly, lift slowly, and open more only if the shoe starts to rise.
   - Output: a 2×2 video (external, head, both wrists), an external-only video, and `<out>_poses.json`.
7. **Web viewer:** `test/sim/web/`, three.js with baked unlit materials.
   - Textures are KTX2 UASTC and meshes meshopt-compressed (hi 4K / lo 2K) via gltf-transform.
   - Walking uses a capsule collider in the MuJoCo WASM build (`@mujoco/mujoco` 4.0.1).
   - The robot (`public/robot/robot.glb`, one node per MuJoCo body) replays `public/scene/episode.json` (30 fps, poses of 31 bodies).
   - UI:
     - **▶ Packing task** button and a "packing table" view.
     - "Reverse drag" checkbox, on by default ("drag the world").
     - Walk/Fly modes.
     - Collider overlay.
   - `?cine=1` turns on deterministic offline rendering (`cine.mjs`) for fly-through videos.

**Commands** (run from `test/` unless noted)
```bash
# Requirements:
#   Blender 3.6.23 in tools/blender-3.6.23-linux-x64/
#   KTX-Software 4.4.2 in tools/ktx/KTX-Software-4.4.2-Linux-x86_64/
#   Python 3 with mujoco 4.1 (Python >= 3.11) and numpy 2.x; ffmpeg; Node 22
#   Playwright chromium in ~/.cache/ms-playwright (for screenshots and cine)

# Full static-scene bake (preview|medium|final) and publish to the viewer
sim/scripts/build_all.sh final v28

# Packing-task bake, step by step (sim/scripts/task_pipeline.sh <name> runs all of this plus the scenes and the episode)
B=tools/blender-3.6.23-linux-x64/blender
cp factory_scene.blend .sim_snapshot.blend
$B -b .sim_snapshot.blend --python sim/scripts/pack_blend.py -- sim/build/factory_packed.blend
export TABLE_KEEP=shoebox_001_base,shoebox_001_lid,sneaker_mint_L_001,sneaker_mint_R_001
export MOVE=sneaker_mint_L_001:0.30,-1.50 NOSHADOW_KEEP=1 BAKE_GPU=1
$B -b sim/build/factory_packed.blend --python sim/scripts/bake_export.py -- sim/build/v27_task final
$B -b sim/build/factory_packed.blend --python sim/scripts/collision.py -- sim/build/v27_task
$B -b --python sim/scripts/make_mjcf.py -- sim/build/v27_task

# Robot and scenes (regenerate the absolute-path files first)
cd sim/robot && python3 assemble_ref.py && cd ../native
python3 build_scene.py v27_task && python3 build_train_scene.py && python3 build_train_scene.py --no-visual
python3 build_lean_scene.py train_scene.xml lean_scene_vis.xml && python3 build_lean_scene.py

# Scripted packing episode: prints SUCCESS/FAILED and writes 2x2 + external videos + poses.json
MUJOCO_GL=egl python3 -u pack_bimanual.py lean_scene_vis.xml ../build/pack_v27_task_2x2.mp4

# Web viewer
cd ../web && npm ci
../scripts/publish.sh ../build/v27_task      # KTX2/meshopt -> public/scene, then vite build
python3 ../native/export_robot_visuals.py    # writes native/robot_visuals.json
../../tools/blender-3.6.23-linux-x64/blender -b --python ../native/build_robot_glb.py -- \
  ../native/robot_visuals.json ../build/robot_web_raw.glb
npx gltf-transform optimize ../build/robot_web_raw.glb public/robot/robot.glb --compress meshopt \
  --texture-compress false --simplify false --join false --instance false --flatten false
npx vite build && npx vite preview           # serves dist on 127.0.0.1:8790
node shot.mjs http://127.0.0.1:8790/ out.png                          # headless screenshot
node cine.mjs /tmp/frames 1920 1080   # 900-frame fly-through (shot list at top of file), then:
ffmpeg -framerate 30 -i /tmp/frames/f%04d.jpg -c:v libx264 -crf 18 -pix_fmt yuv420p flythrough.mp4
```
`episode.json` is the body poses from the `_poses.json` of a successful run: per frame, `[x,y,z,qw,qx,qy,qz]` per body in the MuJoCo world frame. To refresh it, regenerate it from that file.

**MuJoCo Warp (RL)**
- Install: create a plain `python3.11 -m venv .venv`, then `pip install mujoco==4.1.0 mujoco-warp warp-lang`. (Use a plain venv; do not rely on the uv snap.)
- Throughput: about 3M steps/s on the lean scene.
- The batch renderer needs `refit_bvh()` before rendering, and `get_rgb` takes the index among the *active* cameras.

**Current state**
- **Works:**
  - v2.7 factory bake with the packing bay, packing table, printed shoebox, lid and mint knit sneakers.
  - Native MuJoCo scene with the robot.
  - Scripted bimanual heel-to-toe packing: SUCCESS. Both shoes end up inside, soles about 1.5 mm above the box floor, opposite orientation.
  - 2×2 and external videos.
  - Web viewer with the robot, episode replay and walking collision.
  - Cinematic fly-through renderer.
- **Unfinished:**
  - The second shoe is released about 5 cm above the floor and drops into place; there is only about 1 mm of slack.
  - `nudge_to_wall` in `pack_bimanual.py`, which pushes the first shoe tight to its wall, is disabled: its approach lands at the shoe's end instead of its side. Fixing it would allow a gentle second set-down.
  - There is only one scripted episode, from fixed start poses. Randomised starts and a robustness check are still to do, as is demo generation for training.
  - The RL task (mjlab or Warp env, reward, resets) has not been built.
  - The browser only replays a recorded episode; it doesn't simulate the robot live.

**Known problems and gotchas**
- If a split bake leaves objects in the wrong place, check the face-less-vertex delete in `split_atlas`, plus `parent_clear(KEEP_TRANSFORM)` before the join.
- `make_mjcf.py` must declare atlases used only by dynamic objects ("material not found" otherwise).
- Robot cameras clip unless the scene has statistic extent 4 and znear 0.004, because the factory extent is about 57 m.
- Shoe colliders must stay capped at 5.5 cm. A tall collar wedges between the fingers and lifts the shoe on release.
- Never let two runs write the same mp4.
- `pkill -f <pattern>` can kill your own shell. Use the `[x]yz` bracket trick.
- On swiftshader the viewer is slow (about 1 s per 1080p frame); `cine.mjs` is offline, so that's fine.

**Standing constraints from Sudhir**
- Use only assets made for this project or openly licensed ones (i2rt is MIT, the textures and models in `test/assets` are CC0). Do not bring in robot or scene assets from other projects. The robot base is the i2rt LinearBot.
- Don't reuse API keys from elsewhere. Asset generation with the image model needs a key Sudhir provides; none is included.
- If an input (robot part, asset, reference) is missing, ask Sudhir; don't hunt through other projects.
- Use only this machine for the work unless Sudhir approves another one. It is a shared GPU workstation: check `nvidia-smi` before long bakes or training, and do not disturb other people's jobs.
- Native MuJoCo comes first; recorded videos are the verification medium.
- Fingers may touch the box and the other shoe. This is not an obstacle-avoidance task.
- Packing standard: two shoes in the box, heel-to-toe, lying flat.
- Viewer default is "drag the world" (reversed drag).

**State of this copy**
- This folder was copied in complete enough to continue: sources, scripts, the current bake (`test/sim/build/v27_task`), the
  RL and render packages, the final recordings and the published viewer assets. Old bakes, debug output, logs, backups
  and `node_modules` were left out on purpose.
- Tools are in place: Blender 3.6.23 in `test/tools/blender-3.6.23-linux-x64/` and KTX-Software 4.4.2 in `test/tools/ktx/`.
- Not set up yet: a Python environment (mujoco 4.1 on Python >= 3.11, numpy 2.x; plus mujoco-warp and warp-lang for RL), Node 22 with
  `npm ci` in `test/sim/web`, Playwright chromium for `shot.mjs` / `cine.mjs`, ffmpeg.
- `test/sim/robot/robot_abs.xml` and `ref_assembly.xml` are generated files that were not copied: run
  `python3 assemble_ref.py` in `test/sim/robot` before `build_scene.py`.
- `test/sim/native/robot_visuals.json` holds absolute mesh paths (already pointing at this folder); regenerate it with
  `export_robot_visuals.py` if the folder moves.
- No API key is included. `test/scripts/gen_textures.py`, `test/sim/robot/gen_refs.py` and `edit_refs.py` read
  `test/sim/.secrets/gemini_api_key` and stop without it; ask Sudhir if new generated textures or reference images are needed.
- `test/sim/rl_bench/` has the MuJoCo Warp physics and batch-render benchmark scripts; they run against `test/sim/build/rl_pkg`.
