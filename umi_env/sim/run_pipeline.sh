#!/bin/bash
# UMI table scene: .blend -> Cycles lightmap bake -> MuJoCo MJCF -> scene with robot -> check renders -> web viewer.
#   umi_env/sim/run_pipeline.sh <blend> <name> <preview|final>
# Output: umi_env/sim/build/<name>/  (factory.glb, mjcf/factory.xml, scene.xml, renders/*.png, verify.json, timings.txt)
#         umi_env/sim/web/dist/      (static viewer, relative base)
# The source .blend is only read (opened in place so its relative image paths resolve, then saved packed elsewhere).
# Env knobs: UMI_BASE="x,y,yaw_deg" UMI_LIFT=<m> UMI_FOVY=<deg> (see scripts/build_scene_umi.py), TASK_DENS=<px/m>,
#            BAKE_CPU=1 (force CPU), FORCE_GPU=1 (bake on the GPU even if it looks busy), BAKE_TIMEOUT=<s>,
#            SKIP_WEB=1, UMI_PORT=<port for the headless check, default 8793>
set -eo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <blend> <name> <preview|final>"; exit 2; }
BLEND=$(realpath "$1"); NAME=$2; Q=${3:-preview}
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad name: $NAME"; exit 2; }
[[ "$Q" =~ ^(preview|medium|final)$ ]] || { echo "quality must be preview|medium|final"; exit 2; }
[ -f "$BLEND" ] || { echo "no such blend: $BLEND"; exit 2; }
SIM=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$SIM/../.." && pwd)
B=$ROOT/test/tools/blender-3.6.23-linux-x64/blender; PY=${PY:-$ROOT/.venv/bin/python}; TS=$ROOT/test/sim/scripts
export PATH=/home/deepansh/et-agents/bin/node/bin:$PATH
OUT=$SIM/build/$NAME; PACKED=$SIM/build/${NAME}_packed.blend
rm -rf "$OUT"; mkdir -p "$OUT"; LOG=$OUT/pipeline.log; TIM=$OUT/timings.txt; : > "$TIM"
T_ALL=$SECONDS
step() { local n=$1; shift; local t0=$SECONDS; echo "== $n"; "$@"; local dt=$((SECONDS - t0)); echo "   ($n: ${dt}s)"; echo "$n ${dt}s" >> "$TIM"; }

# ---- shared workstation: only bake on the GPU if nobody else is using it
GPU=1
if [ -n "$BAKE_CPU" ]; then GPU=0; echo "BAKE_CPU set: CPU bake"
elif ! command -v nvidia-smi >/dev/null; then GPU=0; echo "no nvidia-smi: CPU bake"
else
  read -r UTIL USED TOTAL < <(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | head -1 | tr -d ',')
  echo "GPU: ${UTIL}% util, ${USED}/${TOTAL} MiB used"
  if [ -z "$FORCE_GPU" ] && { [ "$UTIL" -gt 50 ] || [ $((TOTAL - USED)) -lt 8000 ]; }; then
    GPU=0; echo "GPU is busy (another job): baking on the CPU instead. This is slow; use preview, or FORCE_GPU=1 once it is free."
  fi
fi
[ $GPU = 1 ] && export BAKE_GPU=1 || unset BAKE_GPU
BAKE_TIMEOUT=${BAKE_TIMEOUT:-$([ "$Q" = preview ] && echo 1200 || echo 7200)}

# ---- 0. packed private copy + dynamic object list / poses / props
prep() { "$B" -b "$BLEND" --python "$SIM/scripts/prep_blend.py" -- "$PACKED" "$OUT" > "$OUT/prep.log" 2>&1 || { tail -20 "$OUT/prep.log"; return 1; }
         grep -E "^PREP" "$OUT/prep.log" || true; }
step prep prep
DYN=$(grep "^PREP dynamic:" "$OUT/prep.log" | sed 's/^PREP dynamic: *//')
[ -n "$DYN" ] || echo "WARNING: no objects tagged sim=dynamic"
export TABLE_KEEP="$DYN" NOSHADOW_KEEP=1

# ---- 1. bake (unchanged factory script) + colliders + MJCF
bake() { timeout "$BAKE_TIMEOUT" "$B" -b "$PACKED" --python "$TS/bake_export.py" -- "$OUT" "$Q" > "$OUT/bake.log" 2>&1 || {
           echo "bake failed or exceeded ${BAKE_TIMEOUT}s (see $OUT/bake.log)"; grep -E "\[bake|Error|Traceback" "$OUT/bake.log" | tail -8; return 1; }
         grep -E "sizes|GPU bake|DONE" "$OUT/bake.log" | cut -c1-400; grep -q "DONE" "$OUT/bake.log"; }
step bake bake
collide() { "$B" -b "$PACKED" --python "$TS/collision.py" -- "$OUT" 2>&1 | grep -E "^\[collision|Traceback|Error" | cut -c1-300; }
step collision collide
mjcf() { "$B" -b --python "$SIM/scripts/make_mjcf_umi.py" -- "$OUT" > "$OUT/mjcf.log" 2>&1 || { tail -20 "$OUT/mjcf.log"; return 1; }
         grep -E "^MJCF (body|dynamic|wrote|WARN)" "$OUT/mjcf.log"; }
step mjcf mjcf
rm -f "$OUT/_dn.exr"

# ---- 2. robot in the scene   3. simulate 2 s + check renders
step scene "$PY" "$SIM/scripts/build_scene_umi.py" "$OUT"
VERIFY=0
verify() { MUJOCO_GL=egl "$PY" "$SIM/scripts/verify_render.py" "$OUT" > "$OUT/verify.log" 2>&1 || VERIFY=1
           "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); [print('   %-18s moved %6.2f mm  rot %5.2f deg' % (k, v['moved_mm'], v['rot_deg'])) for k, v in r['objects'].items()]; [print('   PROBLEM:', p) for p in r['problems']]" "$OUT/verify.json" || tail -20 "$OUT/verify.log"
           tail -1 "$OUT/verify.log"; }
step verify verify

# ---- 4. web viewer: publish + build + headless check (server on 127.0.0.1 only, stopped afterwards)
WEB=0
if [ -z "$SKIP_WEB" ]; then
  step publish "$SIM/scripts/publish_umi.sh" "$OUT"
  webcheck() {
    local port=${UMI_PORT:-8793} pid
    python3 -m http.server "$port" --bind 127.0.0.1 --directory "$SIM/web" > "$OUT/http.log" 2>&1 & pid=$!
    sleep 1
    # served from the /dist/ sub-path on purpose: proves the build is base-relative
    (cd "$SIM/web" && node shot.mjs "http://127.0.0.1:$port/dist/" "$OUT/renders/web_start.png") > "$OUT/webcheck.log" 2>&1 || WEB=1
    kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
    grep -E "pageerror|\[404\]|console\] error|load timeout|stats:|SHOT" "$OUT/webcheck.log" || tail -5 "$OUT/webcheck.log"; }
  step webcheck webcheck
fi
echo "total $((SECONDS - T_ALL))s" >> "$TIM"
echo "== done in $((SECONDS - T_ALL))s"
echo "   MJCF      $OUT/mjcf/factory.xml"
echo "   scene     $OUT/scene.xml   (keyframe 'home')"
echo "   renders   $OUT/renders/"
[ -z "$SKIP_WEB" ] && echo "   viewer    $SIM/web/dist/   (serve with: cd $SIM/web && npx vite preview   -> http://127.0.0.1:8790/)"
[ $VERIFY = 0 ] || echo "   VERIFY reported problems: see $OUT/verify.json"
[ $WEB = 0 ] || echo "   WEB CHECK failed: see $OUT/webcheck.log"
exit $((VERIFY + WEB > 0))
