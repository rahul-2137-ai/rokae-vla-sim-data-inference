#!/usr/bin/env bash
# ROKAE AR5 dual-arm robot in the UMI table room (umi_env/sim/physics_v3, built from physics_v2), driven through robot_sdk:
#   publishes rt/low_state, rt/gripper_state, rt/base_state (250 Hz) on DDS domain 1, interface lo
#   listens to rt/low_cmd, rt/gripper_cmd (and rt/cmd_vel, rt/control_height with --mobile)
#   streams umi_head_cam (the UMI head camera), left_hand_cam, right_hand_cam at 640x480, 30 fps on zmq
#   tcp://127.0.0.1:5555
#
#   ./rokae_sim.sh               # with the MuJoCo viewer; base and lift fixed (the scene used for data collection)
#                                # table: 86 cm wide (the built 66 cm table widened 10 cm on each side); the box on the
#                                # left, lengthwise (long side pointing at the robot, lid on its outer side) close to the
#                                # robot, both shoes on the right; everything always starts at the same spots
#                                # (Backspace in the viewer puts everything back there)
#                                # the box is the real shoe box (30.5 x 18 x 11.5 cm, 148 g, photo print), segmented:
#                                # rigid strips on fitted spring hinges (the team's box from sim_tests, umi_env/sim/physics_v3);
#                                # the shoes are shoe v1.1 (ID 59, 280 x 100 x 100 mm, L 275 g, R 280 g, from sim_tests shoe-v1.1):
#                                # deformable, 26 parts on 33 springs (sole bends and twists, toe box, side walls and lace area
#                                # squeeze, heel and collar give); every fixed-base box option uses it (--mobile keeps the old shoe)
#                                # real time; the scene runs integrator discrete, no noslip. Ctrl + right-drag on the box in
#                                # the viewer pulls it like a hand
#   ./rokae_sim.sh --table-width 66    # the table at its built width (any width in cm)
#   ./rokae_sim.sh --box-type max      # the worn box: lid and flaps lie flat (the back flap reaches past the table edge)
#   ./rokae_sim.sh --box shell         # the real box as one bendable cardboard shell (umi_env/sim/real_box)
#   ./rokae_sim.sh --box shell --box-mesh 20 --time-scale 0.2   # ... at the mesh tested in sim_tests, in slow motion
#   ./rokae_sim.sh --box old           # the earlier box: rigid walls on hinges, flaps folded down (noslip grasping)
#   ./rokae_sim.sh --randomize         # random shoe starts: each shoe up to 3 cm from its spot, turned as far as
#                                      # fits, the two swapped half the time; a new table at every Backspace
#   ./rokae_sim.sh --randomize --seed 7   # the same sequence of random tables every time
#   ./rokae_sim.sh --randomize --shoe-jitter 2 --shoe-yaw 20 --no-swap   # smaller changes, no swapping
#   ./rokae_sim.sh --layout bimanual   # the box lengthwise in the middle at the back, one shoe on each side
#   ./rokae_sim.sh --layout original   # the box at the back on the left, across the table
#   ./rokae_sim.sh --headless    # no window
#   ./rokae_sim.sh --mobile      # AR5 version with a moving base and lift (earlier box, or --box shell)
#   ./rokae_sim.sh --show-ui     # viewer with MuJoCo's option panels (or press Tab / Shift+Tab in the window)
#   ./rokae_sim.sh --help        # every option (camera port, DDS domain, ...)
#
# Clients: robot_sdk_python/example/*.py --robot rokae, and example/cam_client.py for the cameras.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/.venv/bin/python" "$ROOT/test/sim/sdk_bridge/run_sim.py" --robot rokae "$@"
