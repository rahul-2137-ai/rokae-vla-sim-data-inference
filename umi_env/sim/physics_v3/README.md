# physics_v3 in this repo: the default AR5 scene (the team's real shoe box)

`./rokae_sim.sh` loads `build_fixed_real_seg_min/scene.xml` by default, and `--box-type max` loads `build_fixed_real_seg_max/scene.xml`.

**Where it comes from.** The builders, box textures (`boxes/`) and `../../../params/` were copied from `sim_tests` (gunashekhar-et/sim_tests, commit `383beff`, `rokae_sim/umi_env/sim/physics_v3`).

**How the scenes were built.** They were built here from this repo's `physics_v2/build_fixed/scene.xml`, so they keep this repo's robot, including the wrist camera mount and its gripper colliders. Copying the stored scenes from `sim_tests` would have lost them. Rebuild with:
```bash
cd umi_env/sim/physics_v3
../../../.venv/bin/python build_v3.py --box real_seg --open min    # -> build_fixed_real_seg_min/
../../../.venv/bin/python build_v3.py --box real_seg --open max    # -> build_fixed_real_seg_max/
```
Rebuild after any change to `physics_v2/build_fixed/scene.xml`.

**Changes from `sim_tests`:**
- One line in `build_v3.py` used an f-string form that needs Python 3.12. This sim runs Python 3.11, so it was rewritten.
- MuJoCo 4.1 instead of 4.0.1. The segmented box has no flex, so 4.1's flex changes do not touch it. The one-sheet `--crease sheet` box does not load on 4.1, because 4.1 removed `solmix`. Its scenes were not built here; `--box shell` (`../real_box/`) is this repo's one-sheet box for 4.1.

**Placement.** The build places the box at the team's spot clear of the robot (T015: -0.108, 0.0945, yaw 3°), which is what `--layout original` uses. The default bimanual layout moves the box at load time, together with its 1 g name holder `umi_brown_box`, to the middle back of the table, lengthwise (`sim_bridge._place_seg_box`).

**Solver settings.** Kept as the team set them: integrator `discrete`, Newton, elliptic cones, impratio 10, 60 iterations, noslip 0, multiccd on.

**Viewer.** Ctrl + right-drag on the box pulls it like a hand holding the whole box (`grab.py`). `--normal-grab` gives MuJoCo's own pull.

---

# physics_v3: the ROKAE scene on `discrete`, with a shell-cardboard brown box (T008)

Built from `physics_v2/build_fixed/scene.xml` by `build_v3.py`. Nothing in `physics_v2/` is changed. Report: `reports/T008-brown-box-shell.md`.

| Folder | Scene |
|---|---|
| `build_fixed/` | v2 scene with `integrator="discrete"`, noslip 0, dt 2 ms; brown box = today's hinge-plate box |
| `build_fixed_shell/` | same, brown box = one shell-cardboard flex (floor, walls, flaps), material from `params/cards/cardboard_TEMPLATE.json` |
| `build_fixed_tierT/` | same as `build_fixed/`, hinge creases from `params/cards/cardboard_tierT_brown_box.json` (fitted to the shell box) |

## Build
```bash
cd rokae_sim/umi_env/sim/physics_v3
../../../.venv/bin/python build_v3.py --box hinge
../../../.venv/bin/python build_v3.py --box shell
../../../.venv/bin/python build_v3.py --box hinge --tierT-card ../../../../params/cards/cardboard_tierT_brown_box.json --out build_fixed_tierT
# shell box with other flap angles / pose / card / mesh:
../../../.venv/bin/python build_v3.py --box shell --flap-angles '{"umi_brown_box_flap0": 1.4}' --box-pose -0.19 -0.06 93 --card ../../../../params/cards/cardboard_<grade>.json --out build_fixed_shell_x
```
Inputs: box geometry `params/boxes/umi_brown_box.json`; cardboard card `params/cards/cardboard_*.json`. Flap angles use the hinge-joint convention of the episode specs (rad).

## View
```bash
cd rokae_sim
.venv/bin/python -m mujoco.viewer --mjcf=umi_env/sim/physics_v3/build_fixed/scene.xml          # hinge box
.venv/bin/python -m mujoco.viewer --mjcf=umi_env/sim/physics_v3/build_fixed_shell/scene.xml    # shell box
.venv/bin/python -m mujoco.viewer --mjcf=umi_env/sim/physics_v3/build_fixed_tierT/scene.xml    # fitted hinge box
```
In the viewer, load the "home" keyframe (Simulation panel, Key 0, "Load key") so the robot stands in its start pose. The shell box is drawn as a plain brown surface. The shell scene runs at about 0.3x real time.

## Things to know about the shell box
- It is one free flex in world coordinates. Its pose and flap angles are part of its rest shape, so they are set at build time, not by moving a joint.
- The body `umi_brown_box` and its old walls/flaps are still in the model as a collision-free "name holder" (1 g) that follows the shell floor. Code that reads the box pose or looks parts up by name keeps working; forces on it do nothing useful.
- Mesh 25 mm. A material card is only valid with the mesh it was fitted on (T006, T008).
- No self-collision: a flap can pass through a wall or another flap.
- A crease has the same material as the board (no weaker scored line).

## Tier T jointed shoe (T007)
```bash
../../../.venv/bin/python build_v3.py --box hinge --shoe tierT        # -> build_fixed_shoeT/scene.xml
../../../.venv/bin/python build_v3.py --box hinge --shoe tierT --shoe-card ../../../../params/cards/shoe_<model>.json --out build_fixed_shoeX
```
The table shoes (`umi_sneaker_L/R`) become a rear sole + forefoot on a hinge, a spring-mounted toe box, and today's heel, collar and tongue pieces, with every mass and spring value read from the shoe card. The repaired visual meshes are in `shoes/`. Report: `reports/T007-shoe-asset-audit.md`.
