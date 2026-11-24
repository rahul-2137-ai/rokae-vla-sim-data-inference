#!/bin/bash
# Publish a bake folder to the UMI viewer (adapted copy of test/sim/scripts/publish.sh):
#   scripts/publish_umi.sh <bake_dir>
# scene: KTX2 UASTC textures + meshopt (hi = as baked, lo = max 2K) -> web/public/scene ; robot.glb -> web/public/robot ;
# then vite build -> web/dist (relative base, works from any sub-path).
set -e
SRC=$(realpath "$1"); SIM=$(cd "$(dirname "$0")/.." && pwd); ROOT=$(cd "$SIM/../.." && pwd)
export PATH=/home/deepansh/et-agents/bin/node/bin:$PATH
K=$ROOT/test/tools/ktx/KTX-Software-4.4.2-Linux-x86_64
export PATH=$K/bin:$PATH LD_LIBRARY_PATH=$K/lib
B=$ROOT/test/tools/blender-3.6.23-linux-x64/blender; PY=${PY:-$ROOT/.venv/bin/python}
cd "$SIM/web"
[ -d node_modules ] || npm ci
mkdir -p public/scene public/basis public/robot; cp node_modules/three/examples/jsm/libs/basis/basis_transcoder.* public/basis/
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
G="npx gltf-transform"
OPT="--compress meshopt --texture-compress false --simplify false --join false --instance false --flatten false --palette false"
$G uastc "$SRC/factory.glb" $T/hi.glb --level 2 --rdo --zstd 18 >/dev/null
$G optimize $T/hi.glb $T/hi2.glb $OPT >/dev/null
$G resize "$SRC/factory.glb" $T/lo0.glb --width 2048 --height 2048 >/dev/null
$G uastc $T/lo0.glb $T/lo.glb --level 2 --rdo --zstd 18 >/dev/null
$G optimize $T/lo.glb $T/lo2.glb $OPT >/dev/null
$G etc1s $T/lo0.glb $T/fast.glb --quality 180 >/dev/null 2>&1
$G optimize $T/fast.glb $T/fast2.glb $OPT >/dev/null      # small default for slow links (viewer: ?q=hi for the 4K one)
mv $T/hi2.glb public/scene/factory.glb; mv $T/lo2.glb public/scene/factory_lo.glb; mv $T/fast2.glb public/scene/factory_fast.glb
cp "$SRC/scene.json" public/scene/scene.json
for f in episode.json viewer.json; do [ -f "$SRC/$f" ] && cp "$SRC/$f" public/scene/$f || rm -f public/scene/$f; done
# robot visual model (one node per MuJoCo body), posed in the viewer from episode.json
if [ -f "$SRC/scene.xml" ]; then
  $PY "$SIM/scripts/export_robot_visuals_umi.py" "$SRC"
  $B -b --python "$ROOT/test/sim/native/build_robot_glb.py" -- "$SRC/robot_visuals.json" $T/robot_raw.glb 2>&1 | grep -E "ROBOT_GLB|Traceback|Error" || true
  $G optimize $T/robot_raw.glb public/robot/robot.glb --compress meshopt --texture-compress false --simplify false --join false --instance false --flatten false >/dev/null
fi
rm -rf dist
npx vite build 2>&1 | grep -E "built|error" || true
[ -f dist/index.html ] || { echo "vite build failed"; exit 1; }
ls -la public/scene public/robot; du -sh dist
