# Keyboard teleop

Drive the robot's two arms, grippers, base and lift from the keyboard through `robot_sdk` (ROKAE AR5 arms by default).

## Run

Terminal 1, the robot (from the project root):

```bash
./rokae_sim.sh            # base and lift fixed; add --mobile to drive them too
```

Terminal 2, the teleop (from `data_collection_ws`):

```bash
.venv/bin/python teleop/keyboard_teleop.py                  # ROKAE AR5
.venv/bin/python teleop/keyboard_teleop.py --robot nero     # Nero arms (run_sim.py)
```

Options: `--step` (rad per key press, default 0.02), `--speed` (max joint speed, rad/s, default 1.0), `--domain` and `--interface` (default: the sim's, 1 and `lo`).

## Keys

| Key | Does |
|---|---|
| `q w e r t y u` | joint 1–7 of the active arm + |
| `a s d f g h j` | joint 1–7 of the active arm − |
| `Tab` | switch active arm (left ↔ right) |
| `x` / `z` | close / open the active gripper a step |
| `c` | toggle the active gripper fully open / closed |
| `-` / `=` | halve / double the step size |
| `Space` | stop: arms hold where they are, base stops |
| `0` | go back to the pose the teleop started in |
| arrow keys | base forward / back / turn left / turn right |
| `,` / `.` | base strafe left / right |
| `PgUp` / `PgDn` | lift up / down |
| `Esc` or `Ctrl+C` | quit (the robot keeps holding the last command) |

Hold a key to keep moving. The arms start by holding their current pose. Each joint moves smoothly at no more than `--speed` and stops 0.01 rad short of its limits. The base keeps driving for 0.6 s after the last key repeat.

## Files

- `keyboard_teleop.py`: the program (DDS wiring with `robot_sdk`, the terminal screen).
- `teleop_core.py`: what each key does, with no DDS or terminal (tested on its own).
- `tests/`: `pytest` from `data_collection_ws` runs these and the SDK tests.
