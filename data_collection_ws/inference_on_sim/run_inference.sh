#!/usr/bin/env bash
# Run the pi0.5 policy on the Rokae robot (the sim must already run: ../../rokae_sim.sh, and the policy server:
# openpi scripts/serve_policy.py --port 8017 policy:checkpoint --policy.config=pi05_rokae_shoe_lora ...).
# Guide: README.md in this folder.
#
#   ./run_inference.sh                                  the default prompt, server localhost:8017
#   ./run_inference.sh --prompt "pick up the shoe"      another prompt
#   ./run_inference.sh --host 192.168.1.20              a policy server on another computer
#   ./run_inference.sh --max-seconds 90                 stop each run after 90 s of robot time (default: runs until Ctrl+C)
#   ./run_inference.sh --help                           all options (--replan, --blend, --no-start-pose, ...)
#
# Stop ./tele_op.sh and ./replay.sh first: two programs commanding the robot at once would fight (this refuses to
# start then).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$HERE")"
PY="$WS/.venv/bin/python"

[ -x "$PY" ] || { echo "no Python environment at $WS/.venv - create it first: python3 -m venv $WS/.venv" >&2; exit 1; }
"$PY" -c "import robot_sdk, zmq, PIL" 2>/dev/null || "$PY" -m pip install -e "$WS/robot_sdk_python[camera]"
"$PY" -c "import pico_teleop, pink, quadprog" 2>/dev/null || "$PY" -m pip install -e "$WS/pico_vr_teleop"
"$PY" -c "import pyarrow, websockets, msgpack" 2>/dev/null || "$PY" -m pip install -q pyarrow websockets msgpack
# the openpi client from ./openpi-client (--no-deps: it pins numpy<2, which the teleop's environment does not use)
"$PY" -c "import openpi_client" 2>/dev/null || "$PY" -m pip install -q --no-deps -e "$HERE/openpi-client"

exec "$PY" "$HERE/pi05_inference.py" "$@"
