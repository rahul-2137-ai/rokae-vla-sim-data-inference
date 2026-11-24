#!/usr/bin/env bash
# Install the prebuilt XRoboToolkit Python SDK (xrobotoolkit_sdk, MIT, github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind)
# into a Python 3.10 environment:
#     bash install_xrobotoolkit_sdk.sh /path/to/python
# Copies the module and libPXREARobotSDK.so into site-packages and points the module at the library next to it
# ($ORIGIN), so it no longer depends on the folder it was built in.
set -euo pipefail
PY="${1:?usage: install_xrobotoolkit_sdk.sh /path/to/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH="$(uname -m)"
SRC="$HERE/xrobotoolkit_sdk/$ARCH"
[ -d "$SRC" ] || { echo "no prebuilt xrobotoolkit_sdk for $ARCH (have: $(ls "$HERE/xrobotoolkit_sdk"))" >&2; exit 1; }
PYVER="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
[ "$PYVER" = "3.10" ] || { echo "xrobotoolkit_sdk is built for Python 3.10, this is $PYVER" >&2; exit 1; }
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cp "$SRC"/xrobotoolkit_sdk.cpython-310-*.so "$SRC/libPXREARobotSDK.so" "$SITE/"
PATCHELF="$(command -v patchelf || true)"
if [ -z "$PATCHELF" ]; then
    "$PY" -m pip install -q patchelf
    PATCHELF="$(dirname "$PY")/patchelf"
fi
"$PATCHELF" --set-rpath '$ORIGIN' "$SITE"/xrobotoolkit_sdk.cpython-310-*.so
"$PY" -c "import xrobotoolkit_sdk" && echo "xrobotoolkit_sdk installed in $SITE"
