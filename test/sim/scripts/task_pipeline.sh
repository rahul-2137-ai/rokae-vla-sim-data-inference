#!/bin/bash
# Packing-task pipeline, all on this machine: snapshot+pack scene -> GPU bake + collision -> MJCF ->
# scene/train/lean scenes -> scripted bimanual packing recording (2x2 video).   sim/scripts/task_pipeline.sh <name>
set -e
NAME=${1:-v_task}; ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"; B=./tools/blender-3.6.23-linux-x64/blender
export TABLE_KEEP="shoebox_001_base,shoebox_001_lid,sneaker_mint_L_001,sneaker_mint_R_001" MOVE="sneaker_mint_L_001:0.30,-1.50"
export NOSHADOW_KEEP=1 BAKE_GPU=1
cp factory_scene.blend .sim_snapshot.blend
$B -b .sim_snapshot.blend --python sim/scripts/pack_blend.py -- sim/build/factory_packed.blend 2>&1 | grep PACKED
rm -rf sim/build/$NAME
$B -b sim/build/factory_packed.blend --python sim/scripts/bake_export.py -- sim/build/$NAME final > sim/build/$NAME.log 2>&1
$B -b sim/build/factory_packed.blend --python sim/scripts/collision.py -- sim/build/$NAME >> sim/build/$NAME.log 2>&1
grep -E 'baked|DONE|collision|Traceback' sim/build/$NAME.log | tail -4
$B -b --python sim/scripts/make_mjcf.py -- sim/build/$NAME 2>&1 | grep -E "MJCF (dynamic|wrote)"
cd sim/robot && python3 assemble_ref.py && cd ../native
python3 build_scene.py $NAME && python3 build_train_scene.py && python3 build_train_scene.py --no-visual && \
  python3 build_lean_scene.py train_scene.xml lean_scene_vis.xml && python3 build_lean_scene.py
MUJOCO_GL=egl python3 -u pack_bimanual.py lean_scene_vis.xml ../build/pack_${NAME}_2x2.mp4 > ../build/pack_$NAME.log 2>&1 || true
grep -E "SUCCESS|FAILED|no joint plan|Traceback" ../build/pack_$NAME.log | tail -2
