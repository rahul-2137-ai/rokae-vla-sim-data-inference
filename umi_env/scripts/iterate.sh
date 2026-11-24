#!/bin/bash
# iterate.sh <stage> [samples]: build the scene, render the pinhole view with Cycles, apply the fisheye model
set -e; cd "$(dirname "$0")/.."; B=../test/tools/blender-3.6.23-linux-x64/blender; S=${1:-start}
$B -b --python scripts/build_umi_scene.py -- build/umi_$S.blend $S 2>&1 | grep -E "Error|Traceback|line |saved" || true
$B -b build/umi_$S.blend --python scripts/render_cycles.py -- "$PWD/out/pin_$S.png" ${2:-48} 2>&1 | grep -E "Error|Saved" || true
../.venv/bin/python scripts/cam_model.py out/pin_$S.png out/fish_${S}_clean.jpg clean 2>/dev/null
