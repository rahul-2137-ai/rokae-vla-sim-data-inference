#!/bin/bash
# light_try.sh: rebuild the blend with the lighting env vars currently exported, preview-bake, print region stats
cd "$(dirname "$0")/.."; export PATH=/home/deepansh/et-agents/bin/node/bin:$PATH
../test/tools/blender-3.6.23-linux-x64/blender -b --python scripts/build_umi_scene.py -- build/umi_start.blend start 2>&1 | grep -E "Error|Traceback"
SKIP_WEB=1 sim/run_pipeline.sh build/umi_start.blend room_prev preview 2>&1 | grep -E "PROBLEM|FAILED"
../.venv/bin/python scripts/region_stats.py ref/R_t001.jpg sim/build/room_prev/renders/umi_head_cam_fish.jpg
