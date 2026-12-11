#!/usr/bin/env bash
# PICO VR teleop for the ROKAE AR5 robot (XRoboToolkit). Guide: pico_vr_teleop/README.md
#
#   ./tele_op.sh                          # start the teleop (the robot sim must already run: ../rokae_sim.sh)
#   ./tele_op.sh --buttons A,X            # another start/stop combo
#   ./tele_op.sh --check-buttons          # only show what the PICO sends (buttons, triggers, positions)
#   ./tele_op.sh --data                   # record episodes for VLA training (LeRobot v2.1): asks for the task prompt and
#                                         # the dataset folder (Enter = new output/<date_time>/, or an existing one to add to);
#                                         # while the teleop runs: A = start / stop recording an episode, B = throw it away
#   ./tele_op.sh --data --task "pick up the shoe and place it inside the cardboard box" --dataset output/<date_time>
#   ./tele_op.sh --record                 # teleop + record everything to debug_logs/<date_time>/ (A = marker)
#   ./tele_op.sh --analyze debug_logs/<date_time>   # where does the gripper stop following the hand?
#   ./tele_op.sh --accuracy debug_logs/<date_time>  # accuracy report: analysis/README.md + plots
#   ./tele_op.sh --help                   # all options
#
# On the first run it installs what is missing into data_collection_ws/.venv: robot_sdk, pico_teleop, xrobotoolkit_sdk.
# It starts the XRoboToolkit PC service if it is not running (the PICO app connects to it) and leaves it running.
set -euo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$WS/.venv/bin/python"
SERVICE_DIR="/opt/apps/roboticsservice"
LOG_DIR="$WS/logs"

[ -x "$PY" ] || { echo "no Python environment at $WS/.venv - create it first: python3 -m venv $WS/.venv" >&2; exit 1; }

# ---- 1. Python packages (first run only) -------------------------------------------------------------------------------
"$PY" -c "import robot_sdk, zmq, PIL" 2>/dev/null || "$PY" -m pip install -e "$WS/robot_sdk_python[camera]"
"$PY" -c "import pico_teleop, pink, quadprog" 2>/dev/null || "$PY" -m pip install -e "$WS/pico_vr_teleop"
"$PY" -c "import xrobotoolkit_sdk" 2>/dev/null || bash "$WS/pico_vr_teleop/third_party/install_xrobotoolkit_sdk.sh" "$PY"
if [[ " $* " == *" --data "* ]]; then                         # dataset recording: parquet files and mp4 videos
    "$PY" -c "import pyarrow" 2>/dev/null || "$PY" -m pip install -q pyarrow
    command -v ffmpeg >/dev/null || { echo "--data needs ffmpeg: sudo apt install ffmpeg" >&2; exit 1; }
fi

# ---- 2. XRoboToolkit PC service ----------------------------------------------------------------------------------------
if ! pgrep -f RoboticsServiceProcess >/dev/null; then
    if [ ! -x "$SERVICE_DIR/RoboticsServiceProcess" ]; then
        echo "The XRoboToolkit PC service is not installed in $SERVICE_DIR." >&2
        echo "Install it from https://github.com/XR-Robotics/XRoboToolkit-PC-Service/releases (Ubuntu 22.04 .deb)." >&2
        exit 1
    fi
    mkdir -p "$LOG_DIR"
    echo "starting the XRoboToolkit PC service (log: $LOG_DIR/xrobotoolkit_service.log)"
    (cd "$SERVICE_DIR" && nohup bash runService.sh >"$LOG_DIR/xrobotoolkit_service.log" 2>&1 &)
    for _ in $(seq 20); do pgrep -f RoboticsServiceProcess >/dev/null && break; sleep 0.25; done
    sleep 1
fi

# ---- 3. teleop -----------------------------------------------------------------------------------------------------------
cd "$WS"
if [ "${1:-}" = "--check-buttons" ]; then
    exec "$PY" -m pico_teleop.check_buttons
fi
if [ "${1:-}" = "--accuracy" ]; then
    "$PY" -c "import matplotlib" 2>/dev/null || "$PY" -m pip install -q matplotlib
    exec "$PY" -m pico_teleop.accuracy "${@:2}"
fi
if [ "${1:-}" = "--analyze" ]; then
    "$PY" -c "import matplotlib" 2>/dev/null || "$PY" -m pip install -q matplotlib
    exec "$PY" -m pico_teleop.analyze "${@:2}"
fi
exec "$PY" -m pico_teleop "$@"
