import os
import subprocess
import sys
import threading
import time

import numpy as np
import zmq

from robot_sdk.camera import encode_frame

CAM_CLIENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "example", "cam_client.py")


def test_cam_client_without_gui_reports_each_camera_and_exits():
    ctx = zmq.Context(); sock = ctx.socket(zmq.PUB); sock.bind("tcp://127.0.0.1:*")
    port = sock.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1]
    img = np.zeros((480, 640, 3), np.uint8)
    stop = threading.Event()

    def publish():
        k = 0
        while not stop.is_set():
            for name in ("head_cam", "left_hand_cam", "right_hand_cam"):
                sock.send_multipart(encode_frame(name, img, frame_id=k, tick=k * 33))
            k += 1
            time.sleep(1 / 30)
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    try:
        r = subprocess.run([sys.executable, CAM_CLIENT, "--port", port, "--no-gui", "--seconds", "3"],
                           capture_output=True, text=True, timeout=60)
    finally:
        stop.set(); publisher.join(timeout=5.0)       # the thread must be done sending before the socket closes
        sock.close(0); ctx.term()
    assert r.returncode == 0, r.stderr[-800:]
    last = [line for line in r.stdout.splitlines() if "head_cam" in line][-1]
    for name in ("head_cam", "left_hand_cam", "right_hand_cam"):
        assert name in last
    fps = [float(tok) for tok in last.split() if tok.replace(".", "", 1).isdigit() and "." in tok]
    assert len(fps) == 3 and all(20 < f < 40 for f in fps), last          # ~30 fps each
    assert "640x480" in last
