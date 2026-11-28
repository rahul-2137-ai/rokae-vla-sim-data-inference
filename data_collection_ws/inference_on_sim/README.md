# pi0.5 inference on the Rokae robot (sim)

`run_inference.sh` runs a pi0.5 model on the Rokae AR5 dual-arm robot. The model was trained on a dataset recorded
with `../tele_op.sh --data` (here `output/20261123_175545`, task "pick up the shoe"). The model runs in openpi's
policy server. This script is the robot side: it sends the server the camera images, the joint state and the prompt,
and drives the robot with the actions it gets back. It talks to the server with the openpi client in
[openpi-client/](openpi-client/).

```
sim (../../rokae_sim.sh)  --cameras + joints-->  run_inference.sh  --websocket-->  policy server (pi0.5, GPU)
                          <--joint commands----                     <--50 actions--
```

## Run it

1. Start the sim (it may already run): `cd /mnt/drive2/shoe_factory_simulation && ./rokae_sim.sh --mobile`
2. Start the policy server (it may already run). In the openpi folder
   (`/mnt/drive2/vla_traning_ws/pravink_pi0/openpi`, in its docker image):
   ```bash
   uv run scripts/serve_policy.py --port 8017 policy:checkpoint \
       --policy.config=pi05_rokae_shoe_lora --policy.dir=/app/checkpoints/pi05_rokae_shoe_lora/shoe_v1/999
   ```
3. Stop `./tele_op.sh` and `./replay.sh` if they run (two programs commanding the robot would fight; the script
   refuses to start then).
4. Run:
   ```bash
   cd /mnt/drive2/shoe_factory_simulation/data_collection_ws/inference_on_sim
   ./run_inference.sh                                # the default prompt, server localhost:8017
   ```

The terminal shows:

```
[pi0.5] cameras: umi_head_cam, left_hand_cam, right_hand_cam (640x480)
[pi0.5] policy server ws://localhost:8017 connected
[pi0.5] first inference (the server compiles the model on its first one: up to a minute) ...
[pi0.5]   answered in 95 ms
[pi0.5] run 1: moved to the start pose (3.0 s robot time) - the sim runs at 0.33x real time
[pi0.5] run 1: "pick up the shoe and place it inside the cardboard box" - the policy drives the robot until you press Ctrl+C; Ctrl+C stops it
[pi0.5]    12.3 s | 25 chunks, 92 ms each | sim 0.33x real time | grippers L open R closed
```

- The policy keeps running until you press **Ctrl+C**; then the robot holds its pose. Press **Enter** to run again
  from the start pose (put the objects back first: **Backspace** in the sim window resets the scene), or **q** to quit.
- `--max-seconds S` makes each run stop by itself after S s of robot time instead (the training episodes were
  6-40 s long).

## Options

| Option | Default | What it does |
|---|---|---|
| `--prompt "..."` | `pick up the shoe and place it inside the cardboard box` | the task for the model: use the one it was trained on (the model trained on `output/20261123_175545` knows only "pick up the shoe") |
| `--host`, `--port` | `localhost`, `8017` | where the policy server is |
| `--max-seconds S` | `0` (no limit) | each run stops after S s of robot time; 0 = runs until Ctrl+C |
| `--replan N` | `15` | send the next observation after N of the chunk's 50 actions (15 = 0.5 s). Smaller = reacts faster |
| `--blend S` | `0.15` | a new chunk takes over from the last one over S s (smooth, no jumps) |
| `--max-speed R` | `4.0` | no arm joint is commanded faster than R rad/s (a safety limit; the dataset's fastest is ~3.6) |
| `--dataset PATH` | `output/20261123_175545` | the training dataset: its episodes' first pose is the start pose, its fps the action rate |
| `--no-start-pose` | off | start the policy from wherever the robot is |
| `--domain`, `--interface` | `1`, `lo` | the robot's DDS domain and network interface |
| `--cam-host`, `--cam-port` | `127.0.0.1`, `5555` | the camera stream |
| `--log-dir PATH` | `inference_log` (in this folder) | each run is recorded to `PATH/inference_<N>/` (see below) |
| `--no-log` | off | do not record the runs |

## What it sends and gets back

These match the training config `pi05_rokae_shoe_lora` (openpi: `src/openpi/policies/rokae_dual_policy.py`):

| Key sent | What | From the dataset column |
|---|---|---|
| `observation/image` | `umi_head_cam`, 480x640x3 RGB uint8 | `observation.images.umi_head_cam` |
| `observation/left_wrist_image` | `left_hand_cam` | `observation.images.left_hand_cam` |
| `observation/right_wrist_image` | `right_hand_cam` | `observation.images.right_hand_cam` |
| `observation/state` | 16 measured joints: left J1-J7, left gripper, right J1-J7, right gripper (rad) | `observation.state` |
| `prompt` | `"pick up the shoe and place it inside the cardboard box"` | the task |

The server sends back `actions`: 50 x 16, absolute joint targets in the same order, one per 1/30 s (1.67 s). The
server turns the model's arm deltas into absolute targets itself.

## How the actions are played

- The chunk's actions are played at 100 Hz along a smooth curve through them, with speed feed-forward, the same way
  the teleop and `../replay.sh` send their commands.
- Action k of a chunk belongs to robot time (observation time + k/30 s). Time is the **robot's clock** (the tick in
  its state), not the wall clock. Your sim often runs at only 0.2-0.4x real time (other jobs use the CPU), and the
  robot still gets every action at the right robot time; a run just takes longer in real time.
- After `--replan` actions the next observation goes to the server **while the robot keeps moving**. The new chunk
  is blended in over `--blend` s, so the arms never stop between chunks. The time the server took is skipped in the
  new chunk, so there is no lag. A chunk that comes back after more than half of it is already over is not used.
- Arm joints are kept inside their limits and below `--max-speed`; grippers between open and closed.

## Every run is recorded (`inference_log/`)

Each run (start pose -> the policy drives the robot -> time is up / Ctrl+C / an error) is saved to its own folder,
`inference_log/inference_1`, `inference_2`, ... (the number keeps counting across sessions). The terminal shows
`[pi0.5] run 1: recording to inference_log/inference_1/`; saving at the end takes a few seconds (the videos).

| File | What |
|---|---|
| `summary.txt` | the prompt, how the run ended, robot / real time, inferences asked / used / too late, latency, how closely the robot followed, the largest motor torque |
| `meta.json` | the same numbers, plus every setting, the policy server's metadata, the cameras, the joint names, what each file holds |
| `steps.npz` | every control tick (100 Hz): `t` (robot s since the start), `wall`, measured `state` / `velocity` / `torque` (n x 16), the command sent `action` and its `action_velocity` (n x 16), `speed_limited`, `chunk` (the chunk being followed, -1 = none yet) |
| `chunks.npz` | every inference: `t_obs`, `t_answered`, `latency`, `used` (1 played, 0 too late, -1 no answer), the `state` sent, the camera `frame_id` / `image_t`, all `actions` (k x 50 x 16) |
| `observations/` | the 3 images each inference got: `<chunk>_<camera>.jpg` |
| `videos/` | `umi_head_cam.mp4`, `left_hand_cam.mp4`, `right_hand_cam.mp4`: the whole run at 30 fps of robot time; `frames.npz`: each video frame's camera `frame_id` and robot time |

The 16 joints are in the model's order (left J1-J7, left gripper, right J1-J7, right gripper). The torque is the
motor torque the sim reports, gravity compensation included. To look at a run in Python:

```python
import numpy as np
s = np.load("inference_log/inference_1/steps.npz")        # s["t"], s["state"], s["action"], s["torque"], ...
c = np.load("inference_log/inference_1/chunks.npz")       # c["actions"][k] = the 50 actions of inference k
k = s["chunk"][500]                                         # the chunk the robot followed at tick 500 ...
print(c["t_obs"][k], c["actions"][k][:, 0])                 # ... when it was asked, its left J1 targets
```

`inference_log/` is not in git. Delete old runs by hand when you no longer need them (a minute of robot time takes
about 35 MB: 15 MB of videos, 18 MB of observation images, 2 MB of joints).

## Check it without the robot

```bash
cd /mnt/drive2/shoe_factory_simulation/data_collection_ws
.venv/bin/python -m pytest -q inference_on_sim/tests        # a fake robot, cameras, policy and server
```

## Files

| File | What |
|---|---|
| `run_inference.sh` | installs what is missing into `../.venv`, then runs `pi05_inference.py` |
| `pi05_inference.py` | the script: policy client, observations, action playing, start pose |
| `inference_log.py` | the recording of each run (`inference_log/inference_<N>/`) |
| `tests/test_pi05_inference.py`, `tests/test_inference_log.py` | tests |
| `inference_log/` | the recorded runs (not in git) |
| `openpi-client/` | openpi's client library (installed with `--no-deps`: it pins numpy<2, which the teleop's environment does not use) |

## Troubleshooting

| You see | Do this |
|---|---|
| `waiting for the policy server at ws://localhost:8017` | the server is not up yet (it takes a minute to load the checkpoint); after 2 minutes the script gives up. Check `--host` / `--port` |
| the first inference takes long | normal: the server compiles the model on its first inference (up to a minute) |
| `something else is sending commands to the robot` | stop `./tele_op.sh` or `./replay.sh` first |
| `no rt/low_state / rt/gripper_state from the robot within 5 s` | the sim is not running, or on another DDS domain (`--domain`) |
| `no images from camera(s)` | the sim was started with `--no-cameras`, or on another camera port (`--cam-port`) |
| `the policy server sent actions of shape ...` | the server runs a model for another robot: serve `pi05_rokae_shoe_lora` |
| `late chunk(s) not used` | the server is slow (a busy GPU); the robot keeps going on the last chunk. Try a larger `--replan` |
| the robot does not finish the task | the model was trained on only 6 episodes: reset the scene and run again, or record more episodes (`../tele_op.sh --data`, add them to the same dataset) and train again |
