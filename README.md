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

## Setup (Python 3.10)

```bash
# simulation environment
python3.10 -m venv .venv
.venv/bin/pip install mujoco==3.10.0 cyclonedds==0.10.2 pyzmq numpy scipy opencv-python-headless pillow pytest
.venv/bin/pip install -e robot_sdk_python

# data collection / inference environment (tele_op.sh, replay.sh, run_inference.sh install the rest on first run)
python3.10 -m venv data_collection_ws/.venv
```

Teleop also needs the XRoboToolkit PC service (`/opt/apps/roboticsservice`) and `ffmpeg` for `--data`; see
[data_collection_ws/pico_vr_teleop/README.md](data_collection_ws/pico_vr_teleop/README.md).

## Run

```bash
./rokae_sim.sh                      # sim with viewer (fixed base), DDS domain 1, cameras on tcp://127.0.0.1:5555
./rokae_sim.sh --headless           # no window
./rokae_sim.sh --mobile             # moving base + lift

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
| `umi_env/sim/physics_v2/` | ROKAE scene: `build_fixed/` (data-collection scene), `build/` (mobile), build + physics tests |
| `umi_env/sim/robot_rokae/` | AR5 arm model (URDF/meshes, colliders, builder) |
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
