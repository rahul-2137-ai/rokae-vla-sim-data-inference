#!/bin/bash
# Full pipeline: snapshot factory_scene.blend -> bake (Cycles) -> collision -> native MJCF -> publish to live viewer
#   sim/scripts/build_all.sh preview|medium|final [name]
set -e
Q=${1:-preview}; NAME=${2:-$(date +%m%d_%H%M)_$Q}
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
B=./tools/blender-3.6.23-linux-x64/blender; OUT=sim/build/$NAME
cp factory_scene.blend .sim_snapshot.blend      # same folder so relative texture paths still resolve
rm -rf "$OUT"
$B -b .sim_snapshot.blend --python sim/scripts/bake_export.py -- "$OUT" "$Q" > "$OUT.log" 2>&1
$B -b .sim_snapshot.blend --python sim/scripts/collision.py -- "$OUT" >> "$OUT.log" 2>&1
$B -b --python sim/scripts/make_mjcf.py -- "$OUT" >> "$OUT.log" 2>&1
sim/scripts/publish.sh "$OUT" >> "$OUT.log" 2>&1
grep -E "^\[bake.*(baked|DONE)|^\[collision|wrote" "$OUT.log"
