#!/bin/bash
# Renders every camera and publishes each PNG into site/ as soon as it is done.
cd "$(dirname "$0")/.." || exit 1
B=./tools/blender-3.6.23-linux-x64/blender
one() { # cam pct samples
  $B -b factory_scene.blend --python scripts/render.py -- "$PWD/renders" "$2" "$3" 1.0 "$1" 2>&1 | grep -E "RENDERED|Error|Traceback"
  python3 scripts/tonemap.py renders 1.0 "$1" && cp "renders/$1.png" "site/$1.png" && rm -f "renders/$1.raw" "renders/$1.exr"
}
one cam_main 60 128
for c in cam_packing_table cam_packing_bay cam_packing_bay2 cam_table cam_machines cam_back cam_front cam_side_room cam_overview; do one $c 40 64; done
echo ALL_DONE
