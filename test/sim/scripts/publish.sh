#!/bin/bash
# publish a bake folder to the live viewer:  sim/scripts/publish.sh sim/build/<name>
# hi = 4K UASTC (desktop), lo = 2K UASTC (phones / ?q=lo). KTX2 keeps textures compressed in GPU memory.
set -e
SRC=$(realpath "$1"); cd "$(dirname "$0")/../web"
K=$(realpath ../../tools/ktx/KTX-Software-4.4.2-Linux-x86_64)
export PATH=$K/bin:$PATH LD_LIBRARY_PATH=$K/lib
mkdir -p public/scene public/basis; cp node_modules/three/examples/jsm/libs/basis/basis_transcoder.* public/basis/
T=$(mktemp -d)
G="npx gltf-transform"
$G uastc "$SRC/factory.glb" $T/hi.glb --level 2 --rdo --zstd 18 >/dev/null
$G optimize $T/hi.glb $T/hi2.glb --compress meshopt --texture-compress false --simplify false --join false --instance false --flatten false --palette false >/dev/null
$G resize "$SRC/factory.glb" $T/lo0.glb --width 2048 --height 2048 >/dev/null
$G uastc $T/lo0.glb $T/lo.glb --level 2 --rdo --zstd 18 >/dev/null
$G optimize $T/lo.glb $T/lo2.glb --compress meshopt --texture-compress false --simplify false --join false --instance false --flatten false --palette false >/dev/null
mv $T/hi2.glb public/scene/factory.glb; mv $T/lo2.glb public/scene/factory_lo.glb; rm -rf $T
cp "$SRC/scene.json" public/scene/scene.json
npx vite build 2>&1 | grep -E "built|error" || true
ls -la public/scene
