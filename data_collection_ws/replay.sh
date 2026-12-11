#!/usr/bin/env bash
# Replay a dataset recorded with ./tele_op.sh --data on the robot (the sim must already run: ../rokae_sim.sh).
# Guide: pico_vr_teleop/README.md, "Replay a dataset on the robot".
#
#   ./replay.sh --path output/20261123_175545                    every episode, in order
#   ./replay.sh --path output/20261123_175545 --episodes 0,2-4   only these episodes
#   ./replay.sh --path output/20261123_175545 --wait             Enter before each episode (reset the scene first:
#                                                                Backspace in the sim window)
#   ./replay.sh --path output/20261123_175545 --speed 0.5        at half speed
#   ./replay.sh --help                                           all options (--pause, --no-base, --domain, ...)
#
# Stop ./tele_op.sh first: two programs commanding the robot at once would fight (the replay refuses to start then).
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$WS/.venv/bin/python"

[ -x "$PY" ] || { echo "no Python environment at $WS/.venv - create it first: python3 -m venv $WS/.venv" >&2; exit 1; }
"$PY" -c "import robot_sdk, zmq, PIL" 2>/dev/null || "$PY" -m pip install -e "$WS/robot_sdk_python[camera]"
"$PY" -c "import pico_teleop, pink, quadprog" 2>/dev/null || "$PY" -m pip install -e "$WS/pico_vr_teleop"
"$PY" -c "import pyarrow" 2>/dev/null || "$PY" -m pip install -q pyarrow

exec "$PY" -m pico_teleop.dataset_replay "$@"
