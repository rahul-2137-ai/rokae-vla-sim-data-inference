import threading
import time
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import zmq

from robot_sdk.camera.protocol import CAMERA_NAMES, DEFAULT_HOST, DEFAULT_PORT, decode_frame

Frame = Tuple[np.ndarray, dict]       # (rgb image height x width x 3, header)


class CameraClient:
    """Receives the camera stream in the background and keeps the newest frame of each camera.

        client = CameraClient()                       # 127.0.0.1:5555, the Nero sim's three cameras
        client = CameraClient(cameras=rokae_config.CAMERA_NAMES)    # the AR5 sim's: umi_head_cam, left/right_hand_cam
        img, header = client.get("umi_head_cam", timeout=1.0)
        frames = client.get_all(timeout=1.0)          # {"umi_head_cam": (img, header), ...}
    """

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, cameras: Iterable[str] = CAMERA_NAMES):
        self.cameras = tuple(cameras)
        self._latest: Dict[str, Frame] = {}
        self._times: Dict[str, list] = {name: [] for name in self.cameras}
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.SUB)
        self._sock.setsockopt(zmq.RCVHWM, 4)        # do not queue up old frames
        self._sock.setsockopt(zmq.LINGER, 0)
        for name in self.cameras:
            self._sock.setsockopt(zmq.SUBSCRIBE, name.encode())
        self._sock.connect(f"tcp://{host}:{port}")
        self._thread = threading.Thread(target=self._receive, name="robot_sdk:camera", daemon=True)
        self._thread.start()

    def get(self, name: str, timeout: Optional[float] = None) -> Optional[Frame]:
        """Newest frame of camera `name`, waiting up to `timeout` s for the first one (None = forever)."""
        with self._cond:
            self._cond.wait_for(lambda: name in self._latest or self._stop.is_set(), timeout)
            return self._latest.get(name)

    def get_all(self, timeout: Optional[float] = None) -> Dict[str, Frame]:
        """Newest frame of every camera, waiting up to `timeout` s until each has sent one."""
        with self._cond:
            self._cond.wait_for(lambda: all(n in self._latest for n in self.cameras) or self._stop.is_set(), timeout)
            return dict(self._latest)

    def fps(self, name: str) -> float:
        """Frames per second received from camera `name` over the last 2 s."""
        with self._cond:
            t = [x for x in self._times.get(name, []) if x > time.monotonic() - 2.0]
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close(0)
        self._ctx.term()
        with self._cond:
            self._cond.notify_all()

    def _receive(self):
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        while not self._stop.is_set():
            if not poller.poll(100):
                continue
            parts = self._sock.recv_multipart()
            name = parts[0].decode(errors="replace")
            if name not in self._times:              # SUBSCRIBE matches prefixes: drop e.g. "head_cam_debug"
                continue
            frame = decode_frame(parts)
            now = time.monotonic()
            with self._cond:
                self._latest[name] = frame
                times = self._times[name]
                times.append(now)
                if len(times) > 120:
                    del times[:-120]
                self._cond.notify_all()
