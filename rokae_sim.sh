#!/usr/bin/env bash
# ROKAE AR5 dual-arm robot in the UMI table room (umi_env/sim/physics_v2), driven through robot_sdk:
#   publishes rt/low_state, rt/gripper_state, rt/base_state (250 Hz) on DDS domain 1, interface lo
#   listens to rt/low_cmd, rt/gripper_cmd (and rt/cmd_vel, rt/control_height with --mobile)
#   streams umi_head_cam (the UMI head camera), left_hand_cam, right_hand_cam at 640x480, 30 fps on zmq
#   tcp://127.0.0.1:5555
#
#   ./rokae_sim.sh               # with the MuJoCo viewer; base and lift fixed (the scene used for data collection)
#                                # table: the box lengthwise at the back, the left shoe in front of it on the left, the
#                                # right shoe on the right (each arm picks up the shoe on its side, puts it in the box)
#                                # every launch and every Backspace in the viewer gives a new random table: each shoe
#                                # up to 3 cm from its spot, turned as far as fits (crosswise +-30 deg, toe left or
#                                # right), the two shoes swapped half the time
#   ./rokae_sim.sh --no-randomize      # the shoes always exactly at their spots
#   ./rokae_sim.sh --seed 7            # the same sequence of random tables every time
#   ./rokae_sim.sh --shoe-jitter 2 --shoe-yaw 20 --no-swap   # smaller changes (turns within 20 deg), no swapping
#   ./rokae_sim.sh --layout original   # the earlier table: the box on the left, both shoes right of the middle
#   ./rokae_sim.sh --headless    # no window
#   ./rokae_sim.sh --mobile      # AR5 version with a moving base and lift
#   ./rokae_sim.sh --show-ui     # viewer with MuJoCo's option panels (or press Tab / Shift+Tab in the window)
#   ./rokae_sim.sh --help        # every option (camera port, DDS domain, ...)
#
# Clients: robot_sdk_python/example/*.py --robot rokae, and example/cam_client.py for the cameras.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/.venv/bin/python" "$ROOT/test/sim/sdk_bridge/run_sim.py" --robot rokae "$@"
