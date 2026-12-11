# rokae-vla-sim-data-inference

MuJoCo simulation of the ROKAE AR5 dual-arm robot in the UMI shoe-packaging scene, PICO VR teleoperation for
collecting LeRobot v2.1 datasets, and pi0.5 (openpi) policy inference against the sim.

```
sim (rokae_sim.sh)  ──DDS domain 1 / zmq cams──►  teleop + recording (data_collection_ws/tele_op.sh --data)
                                                 replay (data_collection_ws/replay.sh)
                                                 pi0.5 inference (data_collection_ws/inference_on_sim/run_inference.sh)
```

## Clone

The ROKAE scene loads a few lift meshes from the [i2rt](https://github.com/i2rt-robotics/i2rt) repo, which is a submodule:

```bash
git clone --recursive https://github.com/rahul-2137-ai/rokae-vla-sim-data-inference.git
# or, after a plain clone:
git submodule update --init
```

## Setup

The simulation runs MuJoCo 4.1 on Python 3.11. The data collection / inference environment stays on Python 3.10.

```bash
# simulation environment (MuJoCo 4 needs Python >= 3.11)
tools/build_cyclonedds_wheel.sh     # once: cyclonedds 0.10.2 for Python 3.11, written to .wheels/ (see the script)
python3.11 -m venv .venv
.venv/bin/pip install .wheels/cyclonedds-0.10.2-*.whl
.venv/bin/pip install mujoco==4.1.0 pyzmq numpy scipy opencv-python-headless pillow pytest
.venv/bin/pip install -e robot_sdk_python

# data collection / inference environment (tele_op.sh, replay.sh, run_inference.sh install the rest on first run)
python3.10 -m venv data_collection_ws/.venv
```

### MuJoCo 4 migration

The sim moved from MuJoCo 3.10 (Python 3.10) to MuJoCo 4.1 (Python 3.11). No simulation code or MJCF changes were
needed: the APIs the sim uses (`mj_step`, `mj_forward`, `mjv_updateScene`, `mjr_render`, `Renderer`, ...) behave the same.

- **Why the cyclonedds wheel:** MuJoCo 4 needs Python >= 3.11, but cyclonedds 0.10.2 (the version robot_sdk and all
  clients speak) has no wheel for 3.11, and cyclonedds 11 does not talk to 0.10.x. `tools/build_cyclonedds_wheel.sh`
  builds 0.10.2 from source with type/topic discovery on, and bundles its own `libddsc` so a system copy is not loaded.
- **Checked on 4.1:** `umi_env/sim/robot_rokae/test_ar5.py` and `test_rokae_scene.py` run cleanly (home-hold drift ~8e-7),
  and `robot_sdk_python` tests pass. The same 2000-step rollout of `scene_rokae.xml` matches 3.10 (same contact count,
  joint drift within 0.1 %), and runs about 2.5x faster (~6.2k vs ~2.3k steps/s).
- **Rolling back:** keep a MuJoCo 3 environment next to the new one (`.venv-*/` is git-ignored), e.g.
  `python3.10 -m venv .venv-py310-mujoco3 && .venv-py310-mujoco3/bin/pip install mujoco==3.10.0 cyclonedds==0.10.2 ...`
- The data collection / inference environment (`data_collection_ws/.venv`) is unchanged and still runs Python 3.10.

Teleop also needs the XRoboToolkit PC service (`/opt/apps/roboticsservice`) and `ffmpeg` for `--data`; see
[data_collection_ws/pico_vr_teleop/README.md](data_collection_ws/pico_vr_teleop/README.md).

## Run

```bash
./rokae_sim.sh                      # sim with viewer (fixed base), DDS domain 1, cameras on tcp://127.0.0.1:5555
./rokae_sim.sh --headless           # no window
./rokae_sim.sh --mobile             # moving base + lift
./rokae_sim.sh --box-type max      # the worn real box (lid and flaps flat) instead of the new one
./rokae_sim.sh --box shell         # the real box as one bendable cardboard shell
./rokae_sim.sh --box old           # the earlier rigid box
./rokae_sim.sh --table-width 66     # the table at its built width (default 86 cm: 10 cm wider on each side)

cd data_collection_ws
./tele_op.sh                        # PICO VR teleop
./tele_op.sh --data --task "pick up the shoe"   # record LeRobot v2.1 episodes to output/<date_time>/
./replay.sh --path output/<date_time>           # replay a recorded dataset in the sim

cd inference_on_sim
./run_inference.sh --prompt "pick up the shoe"  # needs an openpi policy server (default localhost:8017)
```

## Layout

| Path | What |
|---|---|
| `rokae_sim.sh` | Starts the ROKAE sim through the SDK bridge |
| `test/sim/sdk_bridge/` | MuJoCo ↔ robot_sdk bridge (DDS state/commands, zmq camera server) |
| `umi_env/sim/physics_v2/` | ROKAE scene source: `build_fixed/` (robot and room; `physics_v3` is built from it), `build/` (mobile), build + physics tests |
| `umi_env/sim/robot_rokae/` | AR5 arm model (URDF/meshes, colliders, builder) |
| `umi_env/sim/physics_v3/`, `params/` | The default AR5 scene: the real shoe box, segmented (the team's box from `sim_tests`), and the deformable shoe v1.1 (ID 59, jointed, from `sim_tests` `shoe-v1.1`), built from `physics_v2` by `build_v3.py`; material cards and box geometry in `params/` ([README](umi_env/sim/physics_v3/README.md)) |
| `umi_env/sim/real_box/`, `test/sim/sdk_bridge/real_box.py` | The real shoe box as one bendable cardboard shell, `--box shell` ([README](umi_env/sim/real_box/README.md)) |
| `umi_env/sim/build/room_dr_final/mjcf/` | Room, props, shoe and box meshes/textures used by the scene (only the files it loads) |
| `umi_env/sim/collect*/`, `umi_env/scripts/` | Scripted episode generation and scene-building scripts |
| `test/sim/native/`, `test/sim/robot/` | Earlier Nero-arm factory scene and robot model sources |
| `robot_sdk_python/` | robot_sdk used by the sim environment |
| `data_collection_ws/robot_sdk_python/` | robot_sdk copy used by teleop / inference (has diverged from the one above) |
| `data_collection_ws/pico_vr_teleop/` | PICO VR teleop, LeRobot dataset recorder, replay, accuracy analysis |
| `data_collection_ws/teleop/` | Keyboard teleop |
| `data_collection_ws/inference_on_sim/` | pi0.5 inference client (+ vendored `openpi-client`) |
| `HANDOFF.md`, `robot_info.md` | Project notes |

## Not in this repo

Kept out because of size or because they are generated: recorded datasets (`data_collection_ws/output/`),
debug logs, raw videos (`real_videos/`, `factory/`), Blender files (`*.blend`), the bundled Blender binary
(`test/tools/`), Poly Haven source assets (`test/assets/`), full scene build outputs (`test/sim/build/`,
`umi_env/sim/build/`, apart from the meshes the ROKAE scene loads), web viewer assets, and virtualenvs.
The Nero factory scene (`test/sim/native/scene.xml`) needs `test/sim/build/v27_task/`, which is not included.
