# The real shoe box in the ROKAE sim

`./rokae_sim.sh --box shell` uses this version of the real shoe box (box 1, an Aaptus tuck-top mailer). The default is the
segmented box in [`../physics_v3`](../physics_v3/README.md). This one is one bendable cardboard shell,
a MuJoCo flex. The lid, tuck flap and dust flaps fold, hold a bend and spring back. The model was built and tested alone in
[`sim_tests/box_standalone`](../../../sim_tests/box_standalone/), and this is that model brought into the robot scene.

| File | What |
|---|---|
| [`test/sim/sdk_bridge/real_box.py`](../../../test/sim/sdk_bridge/real_box.py) | Builds the shell and adds it to the scene. `sim_bridge.load_sim(box="shell")` swaps it in for the rigid `umi_brown_box` |
| `atlas_box1.png` | The box's face photos as one texture |
| `make_atlas.py` | Rebuilds the texture from `sim_tests/box_standalone/data/box1/` |
| `measurements.json` | Size and face masses, weighed on site |

## Model
- **Size and mass:** 30.5 × 18 × 11.5 cm, board 2.5 mm, 148 g. Each face gets its weighed mass.
- **Open shape (estimated from photos):** lid open 30° past upright, dust flaps 15° outward.
- **Material:** Young's modulus 1.39 GPa, Poisson's ratio 0.25, bending yield 0.004, damping 0.001 s. These come from the literature or are assumed; see `sim_tests`.
- **Placement:** the layout puts it where the rigid box was. The bimanual layout stands it lengthwise at the back of the table, with the lid hinged on the robot-left long wall.

## What it changes in the scene
| | `--box shell` | `--box old` |
|---|---|---|
| Integrator | `discrete` (MuJoCo 4.1 needs it for flex elasticity) | `implicitfast` |
| noslip | off (`discrete` does not support it with a flex) | 4 iterations |
| Step cost, box asleep / touched | ~0.7 / ~2.2 ms per 2 ms step | ~0.05 ms |

## Changes from `sim_tests` (MuJoCo 4.0.1 → 4.1)
- **`solmix` is gone from flex `<contact>`.** Without it the box crept on the table: it slid at 0.37 N instead of tipping at 0.95 N. `priority="1"` brings back the 4.0.1 results exactly (tips at 0.945 N, slides at 0.687 N).
- **Friction 1.0.** With priority, the box's own friction applies to every contact. It is set to 1.0, the table's value, which is what 4.0.1 used (the larger of the two). The box's own 0.45 is assumed, not measured.
- **Mesh 40 mm instead of 20 mm**, to stay near real time. Folding at 40 mm is about 20 % stiffer:

  | Trial | 20 mm (tested) | 40 mm (default) |
  |---|---|---|
  | Dust flap folded 90° | 1.46 N·m, spring-back 10.1° | 1.79 N·m, 12.1° |
  | Lid 60° | 1.67 N·m, 14.3° | 1.66 N·m, 15.6° |
  | Lid closed | 2.42 N·m, 17.2° | 3.03 N·m, 19.2° |

  Use `--box-mesh 20` for the tested accuracy (about 0.2× real time while the box is touched).

## Known limits
- **Grasping is not checked yet.** noslip is off, so a shoe may creep in the gripper more than before. If it does, use `--box old`.
- **No self-collision.** Panels can pass through each other, so closing the box is not simulated.
- **The photo shows on the inside too.** The inside of the board should be plain kraft.
- **The open angles, the crease strength and the box's friction are not measured yet.**
