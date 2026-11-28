# PICO VR teleop for the ROKAE AR5 robot

Control both robot arms and grippers with a PICO VR headset and its two controllers. It uses **XRoboToolkit** (the PICO app + the PC service) to read your hands, and **robot_sdk** to drive the robot. Each robot gripper follows your hand: move your hand 10 cm forward and the gripper moves 10 cm forward; turn your hand and the gripper turns the same way; pull the trigger and the gripper closes.

![How it fits together](docs/images/setup_overview.svg)

## What you need

- A **PICO 4 / PICO 4 Ultra** headset with both controllers, and the **XRoboToolkit** app installed on it (one-time setup: see [the end of this page](#one-time-setup)).
- This PC (Ubuntu 22.04) with the **XRoboToolkit PC service** in `/opt/apps/roboticsservice` (already installed here) and the Python environment `data_collection_ws/.venv`.
- The PICO and this PC on the **same network** (the same Wi-Fi, or Wi-Fi and cable on the same router).

## Start the teleop, step by step

### Step 1: start the robot

Terminal 1, from the project root (`shoe_factory_simulation/`):

```bash
./rokae_sim.sh              # the robot in simulation (MuJoCo window)
./rokae_sim.sh --mobile     # or: the version where the base and lift can move
```

On the table: the box lengthwise at the back (its long side pointing at the robot, flaps folded down), the left shoe
in front of it on the robot's left, the right shoe in front of it on its right, both lying crosswise, so each arm
picks up the shoe on its side and puts it into its half of the box. `--layout original` gives the
earlier table (the box on the left, both shoes together right of the middle), on which the datasets before
2026-11-27 were recorded.

**The shoes start somewhere a little different every time**, so the recorded episodes vary: at launch and at every
**Backspace** in the sim window (the reset between episodes), each shoe lands up to 3 cm from its spot in any
direction, turned as far as fits (in front of the box there are 23 cm of table, so a shoe lies crosswise, toe left
or toe right, turned up to about 30 degrees either way), and half of the time the two shoes are swapped (the left
shoe on the right spot and the right one on the left). The box does not move. The sim's terminal says what each
table is, e.g. `shoes swapped (L on the right), L shoe at (+17.4, -18.2) cm turned +163 deg, R shoe at ...`. Options:
`./rokae_sim.sh --no-randomize` (always the exact spots), `--seed 7` (the same tables again), `--shoe-jitter 2
--shoe-yaw 20 --no-swap` (smaller changes: turns within 20 degrees).

### Step 2: run `./tele_op.sh`

Terminal 2:

```bash
cd data_collection_ws
./tele_op.sh
```

- The first time, it installs what is missing (this takes a minute).
- It starts the XRoboToolkit PC service if it is not running.
- **The robot moves to its start pose** (about 3 seconds) and opens both grippers.
- It prints **this PC's IP address** (the yellow line). You type it into the PICO in step 3.

![Terminal after ./tele_op.sh](docs/images/terminal_tele_op.png)

The robot's start pose: both grippers in front of the chest, pointing forward and down.

![Robot start pose](docs/images/robot_start_pose.png)

### Step 3: connect the PICO

1. Put on the headset. Open the control center (bottom right of the menu bar) and check that the PICO's **WLAN** is the same network as the PC.

   ![PICO control center: WLAN and Library](docs/images/pico_control_center.png)

2. Open **Library** and start the **XRoboToolkit** app (it is in the *Unknown* section of the library).
3. In **Network**, press **Enter** next to **PC Service** and type the IP address from step 2 (for this PC: `192.168.123.208`). When it is connected, **Status** shows **WORKING**.
4. In **Tracking**, tick **Head** and **Controller**.
5. In **Data & Control**, tick **Send**. Leave **Switch w/ A Button** unticked.

   ![XRoboToolkit app: Status WORKING, Head + Controller ticked, Send ticked](docs/images/pico_app_connected.png)

   (*PICO Motion Tracker*, *Remote Vision* and *Data Collection* are not needed.)

The terminal now shows `[ready] PICO connected - hold your hands like the robot, press the combo`.

### Step 4: take the start pose

Stand facing the direction you want to be the robot's *forward*. Hold your hands like the robot's grippers in the start pose: forearms forward, hands at waist height, controllers tipped forward and down.

![Operator start pose](docs/images/operator_start_pose.svg)

**Once (first time, or for a new operator): calibrate your reach.** A person's arm and the robot's arm do not reach equally far: from its start pose the robot's grippers can go 43 cm forward. While the terminal shows `[ready]`:

1. hold **B** (right controller),
2. push both hands straight forward as far as you can, and back,
3. release **B**.

The terminal shows e.g. `forward scale 1.35: your reach 32 cm -> robot reach 43 cm`, and from then on your forward motion is stretched by that factor, so when you stretch your arms out fully the robot stretches out fully too (sideways and up/down stay 1:1). The scale is saved in `teleop_calibration.json` and used every time; calibrate again any time in `[ready]`, or set it by hand with `./tele_op.sh --scale-forward 1.3`.

### Step 5: start: hold **LEFT MENU**, then pull the **RIGHT TRIGGER**

![Controller buttons: LEFT MENU + RIGHT TRIGGER start and stop the teleop](docs/images/controller_buttons.svg)

1. Press and hold the **MENU (≡)** button on the **left** controller.
2. While holding it, pull the **trigger** of the **right** controller (more than half way).
3. Let go of both.

The terminal shows `[active] teleop running`. Now:

| You do | The robot does |
|---|---|
| move a hand (forward, sideways, up, down) | that gripper moves the same way, the same distance |
| turn a hand | that gripper turns the same way |
| pull a trigger | that gripper closes (half pulled = half closed); release to open |
| push the **left stick** | the base drives that way (forward/back, sideways), up to 0.5 m/s |
| push the **right stick** left/right | the base turns, up to 1 rad/s |
| hold **Y** / **X** (left controller) | the lift goes up / down, 0.2 m/s |

The sticks and X/Y work only while the teleop runs, and only the mobile sim (`./rokae_sim.sh --mobile`) has a base and lift that move. Motion is smoothed twice, so the arms do not vibrate: the hand poses (tracking noise and tremor never reach the robot) and the joint commands (no jerks; steady moves are followed without delay, very fast ones a little behind).

Nothing jumps when you start: each gripper moves *relative to where it was* when you pressed the buttons.

The right trigger also closes the right gripper, so the teleop keeps the two jobs apart:

- **While LEFT MENU is held, the right trigger does not move the right gripper.** Pulling it for the combo never closes the gripper.
- **After a start, each gripper stays as it is until you move its trigger to it.** An open gripper follows as soon as you let go of the trigger. A gripper that was closed when you stopped stays closed until you squeeze its trigger fully again, so restarting while holding an object does not drop it.

### Step 6: stop: **LEFT MENU + RIGHT TRIGGER** again

Hold **LEFT MENU** and pull the **RIGHT TRIGGER**, as in step 5. If you are already holding something with the right trigger, just press **LEFT MENU**: the trigger is already pulled, so the teleop stops right away and the gripper keeps holding.

**The arms go back to the start pose** (the terminal shows `[returning_to_start]`, then `[ready] back at the start pose`); the grippers stay as they are, so a held object is not dropped. Press the combo again to start from there, with your hands wherever they are now.

If you prefer the robot to stop and hold where it is (and continue from there), set `STOP_ACTION = "hold"` in `pico_teleop/config.py`. If the PICO stops sending or a controller loses tracking, the robot always just holds (moving it then would be unsafe).

### Step 7: quit

Press **Ctrl+C** in the terminal. The robot keeps holding its last pose. Running `./tele_op.sh` again moves it back to the start pose.

## Collect a dataset for a VLA model (`--data`)

The teleop can record what you do as a dataset in the **LeRobot v2.1** format, which LeRobot (up to 0.3), openpi (π0) and NVIDIA GR00T N1.x train on. You start and stop each recording (an episode) with the **A** button; every episode gets the task prompt you type, the robot's three cameras, its joints and grippers, and the commands it got.

1. Start the robot (step 1). The dataset takes the sim's three cameras (`umi_head_cam`, `left_hand_cam`, `right_hand_cam`, 640x480 at 30 fps), which the sim streams by default.
2. Start the teleop with `--data` and answer the two questions:

   ```text
   ./tele_op.sh --data
   Task prompt - what the robot does in these episodes (e.g. pick up the shoe and place it inside the cardboard box):
   > pick up the shoe and place it inside the cardboard box
   Add the episodes to an existing dataset? Enter its folder (e.g. output/20261123_160512),
   or press Enter for a new dataset:
   >
   ```

   - **Enter**: a new dataset in `output/<date_time>/` (in `data_collection_ws`).
   - **The folder of a dataset**, e.g. `output/20261123_171741`: the new episodes come after its last one, with the new prompt. A dataset can hold several tasks; every episode keeps its own prompt.
   - **A folder that does not exist yet**, e.g. `output/shoe_box`: after a yes, a new dataset there.

   The terminal shows where it records, how many episodes are already there and the buttons.
3. Connect the PICO and take the start pose (steps 3 and 4).
4. Start the teleop as usual (**LEFT MENU + RIGHT TRIGGER**, step 5). Nothing is recorded yet: get ready for the task.
5. Record an episode with the **A** button (right controller):

   ![A starts and stops the recording, B throws it away](docs/images/controller_buttons.svg)

   | You do | What happens | The terminal shows |
   |---|---|---|
   | press **A** | the recording starts | `[data] START RECORDING episode 3: "pick up the shoe and place it inside the cardboard box"` |
   | do the task | 30 times a second, the three camera images are recorded with the robot's joints and the command sent | bottom line: `REC episode 3  12.4 s (A = stop)` |
   | press **A** again | the recording stops and the episode is saved | `[data] STOP RECORDING episode 3: 412 frames (13.7 s) - saving ...` then `[data] episode 3 saved: 412 frames (13.7 s) - the dataset has 4 episodes (output/20261123_171741)` |
   | press **B** while recording | the episode is thrown away (the next recording gets its number again) | `[data] episode 3 DISCARDED (B pressed): 6.2 s thrown away - press A to record episode 3 again` |
   | **LEFT MENU + RIGHT TRIGGER** while recording | the teleop stops (the arms go back to the start pose); the recording stops and the episode is saved | `[data] STOP RECORDING episode 3 (the teleop was stopped): ...` |
   | **Ctrl+C** while recording | quit; the episode being recorded is thrown away | `[data] episode 3 was still recording at Ctrl+C - discarded ...` |

   The teleop keeps running after **A**: press **A** again for the next episode. To put the shoe and the box back between episodes, stop the teleop (combo) and press **Backspace** in the sim window while the terminal shows `[ready]`: it resets the objects and the robot.

   - **A** before the teleop runs records nothing: `[data] not recording: start the teleop first (LEFT MENU + RIGHT TRIGGER), then press A`.
   - Recordings shorter than 1 s are not saved (**A** pressed twice by mistake): `STOP RECORDING episode 3: too short (0.4 s < 1 s) - not saved`.
   - If the PICO loses tracking while recording, the robot holds and the recording goes on; the combo continues the teleop, **A** still stops the recording.
   - **B** throws a recording away only while recording; in `[ready]` it is still the reach calibration (step 4).
6. To add more later, maybe with another prompt: `./tele_op.sh --data`, type the prompt, enter the same folder. Or without the questions:

   ```bash
   ./tele_op.sh --data --task "pick up the shoe and place it inside the cardboard box" --dataset output/20261123_171741
   ```

### What is in the dataset

```text
output/20261123_171741/
  meta/info.json              fps (30), the columns, totals
  meta/tasks.jsonl            the prompts:  {"task_index": 0, "task": "pick up the shoe and place it ..."}
  meta/episodes.jsonl         per episode: its prompt and number of frames
  meta/episodes_stats.jsonl   per episode: min / max / mean / std of every column (LeRobot v2.1)
  meta/modality.json          for GR00T: which part of state and action is which arm, gripper, ...
  data/chunk-000/episode_000000.parquet                                 one row per frame
  videos/chunk-000/observation.images.umi_head_cam/episode_000000.mp4   one H.264 video per camera
```

| Column | Size | What |
|---|---|---|
| `observation.state` | 16 | measured joints: left J1-J7, left gripper, right J1-J7, right gripper (rad) |
| `observation.eef_state` | 14 | measured gripper tips (forward kinematics) in the torso frame (x right, y forward, z up): left x y z (m), left quaternion w x y z, then the right |
| `action` | 16 | the command sent to the robot, in the order of `observation.state` |
| `action.eef` | 14 | the commanded gripper tips, like `observation.eef_state` |
| `action.base` | 4 | base vx, vy (m/s), wz (rad/s) and lift height (m); they change only in the `--mobile` sim |
| `observation.images.<camera>` | 480x640x3 | `umi_head_cam`, `left_hand_cam`, `right_hand_cam` (the videos) |
| `timestamp`, `frame_index`, `episode_index`, `index`, `task_index` | 1 each | as in every LeRobot dataset; `timestamp` = `frame_index` / 30 |

A minute of recording takes about 23 MB (mostly the videos).

### Train on it

- **LeRobot up to 0.3, openpi (π0)**: a local dataset: `LeRobotDataset("local/shoe_box", root="output/20261123_171741")`. LeRobot 0.4 and newer read v3.0 datasets: convert a copy first with LeRobot's `lerobot/datasets/v30/convert_dataset_v21_to_v30.py --repo-id=local/shoe_box --root=<copy>`.
- **GR00T N1.7**: `meta/modality.json` names the parts: state and action `left_arm`, `left_gripper`, `right_arm`, `right_gripper`, `left_eef_pos`, `left_eef_quat`, `right_eef_pos`, `right_eef_quat`; action also `base_velocity`, `lift_height`; video `umi_head_cam`, `left_hand_cam`, `right_hand_cam`; language `annotation.human.task_description` (the same key as in `upperbody_4cam_modality.py`). GR00T computes `meta/stats.json` when training starts; adding episodes deletes it, so it is computed again for the new data.

How it was checked: two `--data` sessions, a recorded PICO session (real hand motions) replayed against the sim, gave a dataset that loads in LeRobot v2.1 (both video decoders, 50-step action chunks) and in GR00T 1.7's episode loader and statistics. The camera images are in step with the robot state: in every episode, the wrist camera's image motion matches its arm's measured motion best at 0 frames lag. The control loop stayed at 100 Hz while recording and saving (longest gap between commands 15 ms).

## Replay a dataset on the robot (`./replay.sh`)

`replay.sh` plays a recorded dataset back on the robot: every episode's recorded commands (arm joints and grippers), in order, at the recorded speed. Use it to check a dataset before training, or to show what was recorded.

1. Start the robot (step 1), and stop `./tele_op.sh` (two programs commanding the robot would fight; the replay refuses to start while another one sends commands).
2. From `data_collection_ws`:

   ```bash
   ./replay.sh --path output/20261123_175545
   ```

   (a full path works too, e.g. `--path /mnt/drive2/shoe_factory_simulation/data_collection_ws/output/20261123_175545`)

For each episode the terminal shows:

```text
[replay] episode 0 (1/6): "pick up the shoe" - 1122 frames, 37.4 s
[replay]   moved to its first pose (3.0 s robot time); playing ...
[replay]   episode 0 done: the robot's joints were 0.3 mrad from the recorded ones on average (max 30 mrad), grippers within 0.02 rad
[replay]   episode 1 starts in 5 s - press Backspace in the sim window now to put the objects back
```

- Before each episode the arms move smoothly (3 s or more) from where they are to the episode's first pose; then the recorded commands are played at their recorded times (the 30 recorded commands per second are smoothly interpolated to the robot's 100 per second).
- The times are the **robot's** times (the clock in its state messages), as in the dataset. A sim running slower than real time (busy computer) gets every command at the same robot time as when it was recorded; the replay then just takes longer, and the terminal says so: `the robot (sim) runs at 0.37x real time: the replay follows its clock, so this episode takes ~101 s`.
- **The objects are not put back by the replay.** The recorded episodes each started with the shoe on the table, so press **Backspace** in the sim window between episodes: during the 5 s pause, or use `--wait` to have the replay wait for Enter before each episode.
- The last line of each episode says how closely the robot followed: the measured joints against the joints recorded at the same moment. A few mrad on average means the replay did what was recorded; large numbers mean the arm hit something that was not there (or not in the same place) when recording.
- The base and the lift move only if the episode drove them (`--mobile` sim); `--no-base` never moves them.
- **Ctrl+C** stops; the robot holds its last command.

Options:

```bash
./replay.sh --path output/20261123_175545 --episodes 0,2-4   # only these episodes
./replay.sh --path output/20261123_175545 --wait             # wait for Enter before each episode (reset the scene first)
./replay.sh --path output/20261123_175545 --speed 0.5        # half speed (0.05 to 4)
./replay.sh --path output/20261123_175545 --pause 10         # 10 s between episodes (default 5)
./replay.sh --path output/20261123_175545 --domain 11        # a robot on another DDS domain (default 1, the sim)
```

Checked: episode 0 of `output/20261123_175545` replayed on a freshly started `--mobile` sim followed the recorded joints within 0.3 mrad on average, and the head camera's last image matched the recording's last frame (the shoes ended up in the box in the same place).

## What the terminal shows

| State | Meaning |
|---|---|
| `[moving_to_start]` | the robot is moving to the start pose; buttons are ignored |
| `[waiting_for_pico]` | at the start pose; no data from the PICO yet (do step 3) |
| `[ready]` | PICO connected; press the combo to start (or hold B to calibrate your reach) |
| `[returning_to_start]` | stopped by the combo; the arms go back to the start pose |
| `[active]` | teleop running; the grippers follow your hands |
| `[paused]` | the PICO or a controller's tracking was lost: the robot holds; press the combo to continue |

The bottom line updates live: PICO and robot connection, which combo buttons are pressed, and both trigger values.

## Safety

- The teleop **stops by itself** (robot holds) if the PICO sends no data for 0.3 s, or if a controller loses tracking. It does not start while a controller is not tracked.
- No arm joint moves faster than 3 rad/s (the AR5's own limits are 3.05 to 5.24 rad/s), so a tracking glitch cannot make the arm jump.
- Every joint stays 0.02 rad inside its limits, and the shoulder and upper-arm rotations (J1, J3, J5) stay within 1.5 rad of the start pose, so an arm cannot flip into another shoulder/elbow configuration. If you reach further than the arm can, it goes as close as it can and waits.
- The arms stay out of the robot's own body: the elbow folds no further than 2.40 rad (beyond, the forearm hits the upper arm), and each elbow stays at least 0.12 m to its side of the torso centre and no more than 6 cm behind it (behind, it hits the column). When your hands go where the robot would hit itself, the gripper stops at the edge instead. Objects and the table are not avoided.
- Starting or stopping never opens or closes a gripper, and restarting while holding an object does not drop it (see step 5).
- Before starting, check that the robot has room to move: going to the start pose moves the elbows.

## Options

```bash
./tele_op.sh --check-buttons            # only show what the PICO sends: buttons, triggers, positions
./tele_op.sh --data                     # record episodes for VLA training (LeRobot v2.1): see "Collect a dataset"
./tele_op.sh --data --task "..." --dataset output/<date_time>   # the same without the questions
./replay.sh --path output/<date_time>   # play a recorded dataset back on the robot: see "Replay a dataset"
./tele_op.sh --record                   # teleop + record everything for debugging (A = marker)
./tele_op.sh --analyze debug_logs/<date_time>   # analyse a recording
./tele_op.sh --accuracy debug_logs/<date_time>  # accuracy report: debug_logs/<date_time>/analysis/README.md + plots
./tele_op.sh --buttons left_menu,A      # another start/stop combo (default: left_menu,right_trigger)
./tele_op.sh --scale 0.5                # gripper moves half as far as your hand (finer work)
./tele_op.sh --scale-forward 1.3        # forward motion stretched 1.3x (instead of the reach calibration)
./tele_op.sh --domain 0 --interface eth0   # a robot on another machine (real robot)
./tele_op.sh --help                     # all options
```

Button names for `--buttons`: `left_menu`, `right_menu`, `A`, `B` (right controller), `X`, `Y` (left controller), `left_axis_click`, `right_axis_click` (press a stick), `left_grip`, `right_grip`, `left_trigger`, `right_trigger` (grips and triggers count as pressed when pulled more than half way).

## Debugging: record a session and find where it goes wrong

When the robot arm does not follow your hand correctly, record a session. The recording keeps everything, 100 times a second: the raw PICO data (headset, controllers, triggers, buttons), what the teleop computed (the anchors of each start, the gripper targets, the IK solution and how far it missed, the joint speed limit), what was sent to the robot and what the robot reported.

1. Start the robot (step 1) and the teleop **with recording**:

   ```bash
   ./tele_op.sh --record
   ```

   The terminal shows `RECORDING to debug_logs/<date_time>/`.
2. Connect and start as usual (steps 3 to 5). Before each test motion, press **A** on the right controller: it adds a numbered marker (`[record] marker 1`, `marker 2`, ...) so we know which motion is which. A useful set of tests, one marker each, slowly, and back to where you started:
   1. both hands 15 cm **forward**
   2. both hands 15 cm **left**
   3. both hands 15 cm **up**
   4. **turn** the hands left and right about 45° (like turning a door knob held upright)
   5. **tilt** the hands up and down about 45°
   6. **roll** the hands about 45°
   7. the real task motion that goes wrong
3. Press **Ctrl+C**. The terminal shows where the recording is.
4. Analyse it:

   ```bash
   ./tele_op.sh --analyze debug_logs/<date_time>
   ```

   It prints a summary (also saved as `summary.txt` and `report.json`) and saves plots next to the recording: `left_arm.png`, `right_arm.png` (hand vs gripper target vs real gripper, forward/left/up, with the markers), `left_joints.png`, `right_joints.png` (every joint against its limits), `grippers_timing.png`.

How to read the summary, for each arm (only the time the teleop was active counts):

| Line | What it tells | Good |
|---|---|---|
| `mapping_target` | how the gripper **target** moves per hand motion: rows gripper forward/left/up, columns hand forward/left/up | identity (1 on the diagonal, 0 elsewhere). Anything else: the PICO axes or the heading are wrong |
| `mapping_robot` | the same for where the real gripper went | identity. If only this one is off: the arm cannot get there |
| `ik_pos_mm`, `ik_rot_deg` | how far the IK solution is from the target | a few mm / degrees. Large: the target is out of reach or a joint is at its limit |
| `lag_mm` | target vs commanded pose (IK + joint speed limit) | close to `ik_pos_mm` |
| `track_mm` | commanded vs measured pose: does the robot follow its commands | a few mm |
| `near a joint limit` | share of the time each joint was within 0.05 rad of a limit | small |
| `vibration` | joint speed above 8 Hz (a hand hardly moves that fast), for the commands and for the measured robot | below ~0.3 rad/s. Robot far above its commands: contacts or an unstable sim |
| `follow_mm` | how far the real gripper's motion is from the raw hand's motion: everything together | a few mm when the targets are reachable |

The **Hints** at the end name the likely cause. Send the whole recording folder (or `summary.txt` and the PNGs) for help.

**Accuracy report.** `./tele_op.sh --accuracy debug_logs/<date_time>` writes `debug_logs/<date_time>/analysis/`: a README with the accuracy in numbers (how far the real gripper was from where the hand said, per stage, by hand speed, with the delay, and the events that were not the teleop) and its plots.

**Replay a recording through the current code.** The recorded PICO data (including every start, stop and marker) can be fed through the teleop again, to try a change on the same hand motions:

```bash
.venv/bin/python -m pico_teleop.replay debug_logs/<date_time>                      # offline: the IK alone (no robot), a few seconds
.venv/bin/python -m pico_teleop.replay debug_logs/<date_time> --sim --domain 11    # real time, against a sim on DDS domain 11
```

The result is recorded to `debug_logs/<date_time>_replay_<now>/` and analysed like a recording. For `--sim`, start a separate sim on its own domain first (`../test/sim/sdk_bridge/run_sim.py --robot rokae --headless --domain 11`), so the replay does not move the robot you are using.

**What the first real session (`debug_logs/20261123_122805`) showed, and what changed:**

- The mapping was right: `mapping_target` was the identity for both arms, so the PICO axes and the heading were fine.
- The old IK (damped least squares, angle and position weighed the same) was the problem: when your hand turned further than the AR5 wrist can (J7 sat at its ±50° limit 63% of the time) it gave up position, jumped between solutions and flipped the arm into other configurations. The gripper missed the hand by 191 mm (left, 95% of the time under) and up to 478 mm.
- The IK is now Pinocchio + pink end-effector tracking (see *How it works*). Replaying the same session through it:

| | old IK | new IK |
|---|---|---|
| left gripper position miss: mean / 95% / max | 48 / 191 / 393 mm | **3 / 11 / 39 mm** |
| right gripper position miss: mean / 95% / max | 29 / 142 / 478 mm | **2.6 / 7 / 67 mm** |
| where the real gripper went per hand motion (`mapping_robot`) | far off (cross terms up to 0.6) | **identity within 0.06** |
| arm flips to another configuration | yes | **none** |

- The gripper's angle now follows less (95% of the time within 53 to 67°): the AR5's wrist simply cannot turn as far as a human wrist, and the gripper keeps your hand's position instead.
- Replayed against the simulator, a third of the commanded poses put an elbow into the robot's torso or folded an arm onto itself; the arm stopped against its body and lagged its command by up to 0.3 m.

**The next sessions (`debug_logs/20261123_125115`, `..._125254`): the arm vibrated.** Two causes, both measured:

1. *Noise passed straight through.* A hand cannot move at 20-50 Hz, yet 10-16% of the recorded hand motion was there: PICO tracking noise, plus a stutter because the PICO sends ~88 frames/s into the 100 Hz loop. The IK followed every frame exactly, so up to 31% of the joint commands' motion was at 20-50 Hz.
2. *The arms ran into the robot's own body* (in 29-45% of the commanded poses: elbow into the torso, forearm onto the upper arm, upper arm into the column). With stiff joint controllers the arm chattered against itself, and in one session MuJoCo's physics went unstable and reset every joint to 0 three times (the violent jumps).

The fixes, and what they did on the same hand motions:

| `vibration` (joint speed above 8 Hz, left / right arm) | as recorded | same hand motions, new code (live replay on a fresh sim) |
|---|---|---|
| session 125115, commands | 0.91 / 1.39 rad/s | **0.26 / 0.32 rad/s** |
| session 125115, robot | 1.37 / 1.36 rad/s | **0.48 / 0.44 rad/s** |
| session 125254, commands | 0.35 / 1.46 rad/s | **0.10 / 0.29 rad/s** |
| session 125254, robot | 5.23 / 6.36 rad/s (3 physics resets) | **0.22 / 0.48 rad/s** (none) |
| commanded poses inside the robot's body (125115 / 125254) | 45% / 29% | **13% / 2%** |

- **Hand smoothing**: a One-Euro filter on the hand poses (`filters.py`): strong when the hand is still, light when it moves fast.
- **Body avoidance**: the elbow fold limit and the elbow walls (see *Safety*), found by checking every commanded pose of the sessions in the full sim scene.
- **Levenberg-Marquardt damping** on the gripper tasks (as in NVIDIA GR00T's teleop): unreachable targets no longer make the arm thrash.
- Replaying the same commands on a freshly started sim gave 10x less shake than in your running sim, which had probably been left with a shoe or box stuck at a gripper by earlier sessions: **restart the sim between sessions**.

**Sessions `debug_logs/20261123_141245`, `..._141905`: a little vibration left, and slower tracking than wanted.** Measured:

- The robot shook mostly during fast moves, and twice as hard as its commands, because the speed sent with each command was the difference between consecutive commands, which passes every ripple on. Sending no speed at all made the robot shake *less* than its commands, but then it lags.
- Fix: the joint commands now follow the IK through a critically damped filter (8 Hz) that also gets the IK's own speed, smoothed at 3 Hz: the robot gets continuous commands and a smooth speed, and steady moves are followed without the filter's delay. On the fast session 141905: command vibration 0.49 / 0.54 -> 0.27 / 0.30 rad/s, robot 1.02 / 1.15 -> 0.62 / 0.70 rad/s (live on the simulator). In the calmer session 125254 the gripper also follows closer than before (95% within 9 mm instead of 27 mm on the left).
- The elbow wall behind the torso moved from 6 to 3 cm behind its centre: at 6 cm the upper arm still hit the column (in 13% of the commanded poses of one session, 6% now).
- Stopping now sends the arms back to the start pose, and the forward reach calibration lets a fully stretched human arm give a fully stretched robot arm.
- Tried and not kept: tracking the gripper's angle in a separate, strictly lower-priority step (better for the right arm in one session, much worse for the left, more vibration).

## Troubleshooting

| Problem | What to do |
|---|---|
| LEFT MENU + RIGHT TRIGGER does nothing | Pull the trigger more than half way while MENU is held. Run `./tele_op.sh --check-buttons`: `left_menu` and `right_trigger` must show up when pressed. If one never does, use another combo, e.g. `./tele_op.sh --buttons left_menu,A`. (The right controller's top button is the PICO system Home button; the teleop does not use it.) |
| The teleop starts and stops again at once | You let go of the trigger and pulled it again while still holding MENU: that is a second combo. Pull the trigger once, then let go of MENU. |
| After a restart the right gripper does not follow the trigger | It was closed when you stopped: squeeze the trigger fully once, then it follows again (step 5). |
| The app never shows **WORKING** | Check that the PICO and the PC are on the same network and that you typed the IP from the terminal. Check the PC service runs: `pgrep -af RoboticsServiceProcess`. If the PC has a firewall, allow the service's port: `sudo ufw allow 63901/tcp`. |
| Terminal stays at `[waiting_for_pico]` with the app WORKING | In the app, tick **Head**, **Controller** and **Send** (step 3). |
| `no rt/low_state ... from the robot` or `NO ROBOT STATE` | Start the robot first (step 1). A robot on another machine needs `--domain` and `--interface`. |
| The robot moves the wrong way (e.g. sideways when you move forward) | You were not facing forward when you pressed the combo. Stop, face forward, start again. |
| The arm stops following although you move | It reached the edge of what it can reach, a joint limit, or the edge of where it would hit the robot's body. Move back toward the start pose. |
| The robot arm shakes or jumps | Restart the sim (`./rokae_sim.sh`): objects stuck at a gripper make its physics unstable. If it persists, record a session (`--record`) and analyse it: the summary's `vibration` line says whether the commands shake or the robot shakes more than its commands. |
| A line `selected interface "lo" is not multicast-capable` | Normal for the simulator; ignore it. |
| `--data`: `no images from camera(s) ...` | The sim does not stream its cameras: start it without `--no-cameras`. If it streams on another port, add `--cam-port <port>`. |
| `--data`: `cannot add episodes to ...: it has ...` | That dataset was recorded with other cameras, image size or fps: record into a new folder. |
| `--data`: `WARNING: no camera images for 1 s` | The sim stopped or hangs: nothing is recorded meanwhile. Throw the episode away (B) once it is back. |
| `replay.sh`: `something else is sending commands to the robot` | Stop `./tele_op.sh` (or another replay) first. |
| `replay.sh`: large numbers in `episode N done: ... mrad from the recorded ones` | The scene was not as when recording: put the objects back between episodes (Backspace in the sim window, or `--wait`). If it stays large, restart the sim (objects stuck at a gripper make it unstable). |
| `--data`: A does not start a recording | The teleop must run first (`[active]`): press LEFT MENU + RIGHT TRIGGER, then A. |
| `--data`: `... camera frame(s) missed` after a save | The sim could not render every frame (GPU busy): close other GPU programs, or run the sim with `--headless`. |

Logs: `data_collection_ws/logs/xrobotoolkit_sdk.log` (XRoboToolkit SDK messages) and `data_collection_ws/logs/xrobotoolkit_service.log` (the PC service, when `tele_op.sh` started it).

## One-time setup

Already done on this PC; needed on a new PC or a new headset.

**PC service** (Ubuntu 22.04, x86_64):

```bash
wget https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases/download/v1.0.0/XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
sudo dpkg -i XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
```

**PICO app**: on the PICO, turn on *Developer Mode* (Settings → Developer). Open the PICO browser, go to <https://github.com/XR-Robotics/XRoboToolkit-Unity-Client/releases>, download the `XRoboToolkit-PICO-*.apk`, open it from the browser's downloads and press **Install**. The app appears in the *Unknown* section of the Library.

**Python environment** (from `data_collection_ws`):

```bash
python3 -m venv .venv          # Python 3.10
./tele_op.sh                   # installs robot_sdk, pico_teleop and xrobotoolkit_sdk on the first run
```

## How it works

- `tele_op.sh` installs what is missing, starts the PC service and runs `python -m pico_teleop`.
- Every 10 ms (100 Hz): read the PICO (`xrobotoolkit_sdk`) → turn each hand's motion since the combo press into a gripper target in the robot's torso frame → move both arms toward their gripper targets with one end-effector tracking step (below) → send the 14 arm joints and 2 grippers through `robot_sdk` (`rt/low_cmd`, `rt/gripper_cmd`).
- "Forward" is the direction your headset faced when you pressed the combo.
- **End-effector tracking** (`kinematics.py`): the arm model is loaded into **Pinocchio**, and every tick **pink** (inverse kinematics on Pinocchio) solves one small quadratic program for both arms together:
  - a task per gripper tip: reach the target position (cost 1 per metre) and angle (cost 0.05 per radian: far lower, so when the wrist cannot turn as far as your hand, the gripper still goes where your hand is and turns as far as it can);
  - hard limits: joint ranges (minus 0.02 rad), the J1/J3/J5 windows, and 3 rad/s per joint, so the command is smooth and never jumps;
  - Levenberg-Marquardt damping (as in NVIDIA GR00T's teleop): steps shrink when a target is far out of reach, so the arm does not thrash;
  - barriers keep the elbows beside the torso and in front of the column, and the elbow folds no further than 2.40 rad;
  - then a second small QP (quadprog) pulls the arms back toward the start pose using only motion that leaves both grippers where the first QP put them (the elbow's swing around the shoulder-wrist line): natural elbows, without costing gripper accuracy.
  - The settings are in `config.py` (`EE_POS_COST`, `EE_ROT_COST`, `EE_LM_DAMPING`, `POSTURE_GAIN`, `JOINT_WINDOW`, `JOINT_MAX`, `ELBOW_MIN_SIDE`, `ELBOW_MIN_Y`, `JOINT_SPEED`, `FILTER_*`); they were tuned by replaying real sessions.
- **Hand smoothing** (`filters.py`): before the hand poses become gripper targets, a One-Euro filter smooths them: a still hand at ~0.5 Hz (no tremor or tracking noise), a fast one at ~8 Hz (about 1 cm behind at 0.5 m/s).
- **Joint command smoothing** (`teleop.py`): the command sent to the robot follows the IK through a critically damped 8 Hz filter with the IK's speed (smoothed at 3 Hz) fed forward, and the filter's own smooth speed is sent as the velocity feed-forward: no jerks or ripple for the robot's stiff joint controllers to shake at (`JOINT_SMOOTH_HZ`, `JOINT_SMOOTH_FF_HZ`).
- **Forward reach scale**: hand motion along the direction you faced at start is multiplied by the forward scale (reach calibration, `teleop_calibration.json`); sideways and up/down stay 1:1.
- **What was taken from NVIDIA GR00T's PICO teleop** (and what was not): the Levenberg-Marquardt damping, smoothing instead of following every frame, and the joystick base / X-Y lift control were added. Its other parts already match this teleop (Y-up to Z-up conversion, edge-triggered LEFT MENU + RIGHT TRIGGER, gripper ignoring the trigger while MENU is held, position cost above orientation cost, a posture term for the spare degree of freedom). Two were left out on purpose: GR00T re-reads the head's heading every frame (turning your head then swings both arms; here *forward* is fixed when you press start), and it maps the pose at start to "robot arms hanging down" (here the arms continue from wherever they are, so nothing jumps).

| File | What it is |
|---|---|
| `../tele_op.sh` | the one command to start everything |
| `pico_teleop/cli.py` | the program: banner, main loop, options |
| `pico_teleop/teleop.py` | the states: start pose, waiting, ready, active, paused |
| `pico_teleop/frames.py` | PICO poses → robot frame, the relative hand → gripper mapping |
| `pico_teleop/kinematics.py` | Pinocchio kinematics and the end-effector tracking (pink + quadprog), body avoidance |
| `pico_teleop/filters.py` | One-Euro smoothing of the hand poses |
| `pico_teleop/xr.py` | reading the PICO, the start/stop combo |
| `pico_teleop/robot.py` | robot state in, commands out (robot_sdk) |
| `pico_teleop/check_buttons.py` | the `--check-buttons` tool |
| `pico_teleop/record.py` | `--record`: everything from the PICO to the robot, every tick |
| `pico_teleop/dataset.py` | `--data`: episodes as a LeRobot v2.1 dataset (parquet, videos through ffmpeg, meta files) |
| `../replay.sh`, `pico_teleop/dataset_replay.py` | play a recorded dataset back on the robot |
| `pico_teleop/analyze.py` | `--analyze`: summary, hints and plots of a recording |
| `pico_teleop/accuracy.py` | `--accuracy`: how accurate the teleop was (error per stage, delay, hand speed, events), as `analysis/README.md` with plots |
| `pico_teleop/replay.py` | feed a recording through the current code again (offline or against a sim) |
| `pico_teleop/config.py` | start pose, speeds, frames, IK settings |
| `pico_teleop/models/ar5_arms.xml` | the arms' kinematics, cut from the simulator's model by `tools/make_kinematic_model.py` |
| `third_party/` | the prebuilt XRoboToolkit Python SDK (MIT) and its install script |
| `tests/` | `pytest` from `data_collection_ws` runs them |

## Credits

- XRoboToolkit and its Python SDK: [XR-Robotics](https://github.com/XR-Robotics) (MIT license).
- The two PICO screenshots (`docs/images/pico_control_center.png`, `docs/images/pico_app_connected.png`) are from the PICO setup guide of [NVIDIA GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) (Apache-2.0).
