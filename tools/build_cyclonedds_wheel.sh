#!/usr/bin/env bash
# Builds a self-contained cyclonedds==0.10.2 wheel for Python 3.11 into .wheels/.
#
# Why: MuJoCo 4 needs Python >= 3.11, but cyclonedds 0.10.2 (the version robot_sdk and every client speak) only ships
# wheels up to Python 3.10, and cyclonedds 11 does not interoperate with 0.10.x. So we build 0.10.2 from source.
#
# Two pitfalls this script handles:
#   - the C library must be built with type/topic discovery (XTypes), or the bindings fail to import
#   - a source build writes in_wheel = False into cyclonedds/__library__.py, so at runtime the bindings
#     find_library("ddsc") and may load an unrelated system libddsc (e.g. /usr/local/lib, 11.x): topic creation then
#     fails with DDS_RETCODE_PRECONDITION_NOT_MET. We write the official wheel's __library__.py instead.
#
#   tools/build_cyclonedds_wheel.sh            # needs python3.11, cmake, gcc, git
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3.11}"
VER=0.10.2
OUT="$ROOT/.wheels"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

git clone -q --depth 1 -b "$VER" https://github.com/eclipse-cyclonedds/cyclonedds.git "$WORK/src"
cmake -S "$WORK/src" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/install" \
      -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_IDLC=ON -DENABLE_SSL=OFF -DENABLE_SECURITY=OFF \
      -DENABLE_TYPE_DISCOVERY=ON -DENABLE_TOPIC_DISCOVERY=ON >/dev/null
cmake --build "$WORK/build" -j"$(nproc)" --target install >/dev/null

"$PY" -m venv "$WORK/tools"
"$WORK/tools/bin/pip" install -q --disable-pip-version-check auditwheel patchelf wheel
CYCLONEDDS_HOME="$WORK/install" "$WORK/tools/bin/pip" wheel -q --no-cache-dir --no-deps --no-binary cyclonedds \
      "cyclonedds==$VER" -w "$WORK/raw"
# LD_LIBRARY_PATH: bundle our libddsc, not whatever ldconfig knows as libddsc.so.0
LD_LIBRARY_PATH="$WORK/install/lib" PATH="$WORK/tools/bin:$PATH" \
      "$WORK/tools/bin/auditwheel" repair --plat manylinux_2_35_x86_64 -w "$WORK/repaired" "$WORK"/raw/*.whl >/dev/null 2>&1

"$WORK/tools/bin/wheel" unpack -d "$WORK/unpacked" "$WORK"/repaired/*.whl >/dev/null
cat > "$WORK/unpacked/cyclonedds-$VER/cyclonedds/__library__.py" <<'EOF'
from pathlib import Path
import platform

in_wheel = True

dir = Path(__file__).parent.resolve()

if platform.system() == "Darwin":
    library_path = list((dir / ".dylibs").glob("libddsc*"))[0]
elif platform.system() == "Windows":
    library_path = list((dir / ".." / "cyclonedds.libs").glob("ddsc*"))[0]
else:
    library_path = list((dir / ".." / "cyclonedds.libs").glob("libddsc*"))[0]
EOF
mkdir -p "$OUT"
"$WORK/tools/bin/wheel" pack -d "$OUT" "$WORK/unpacked/cyclonedds-$VER" >/dev/null
ls "$OUT"/cyclonedds-$VER-*.whl
