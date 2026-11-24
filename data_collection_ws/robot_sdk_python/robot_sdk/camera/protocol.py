"""Camera stream wire format (ZeroMQ PUB/SUB).

Every frame is one multipart message of three parts:
    [camera name (utf-8), header (JSON), image]
header = {"name", "frame_id", "tick", "stamp", "width", "height", "encoding"}
    frame_id  capture number; the cameras captured at the same instant share it
    tick      robot time of the capture [ms], the same clock as LowState_.tick
    stamp     wall-clock time the frame was encoded [s since the epoch]
    encoding  "jpeg" (default) or "raw" (height x width x 3 RGB bytes, row-major)
"""
import io
import json
import time

import numpy as np
from PIL import Image

CAMERA_NAMES = ("head_cam", "left_hand_cam", "right_hand_cam")
WIDTH, HEIGHT = 640, 480
FPS = 30
DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 5555


def encode_frame(name: str, rgb: np.ndarray, frame_id: int, tick: int, encoding: str = "jpeg", quality: int = 90):
    """Build the multipart message for one RGB frame (uint8 array of shape height x width x 3)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if encoding == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        payload = buf.getvalue()
    elif encoding == "raw":
        payload = rgb.tobytes()
    else:
        raise ValueError(f"unknown encoding {encoding!r} (use 'jpeg' or 'raw')")
    header = {"name": name, "frame_id": int(frame_id), "tick": int(tick), "stamp": time.time(),
              "width": w, "height": h, "encoding": encoding}
    return [name.encode(), json.dumps(header).encode(), payload]


def decode_frame(parts):
    """Inverse of encode_frame: returns (rgb uint8 array of shape height x width x 3, header dict)."""
    header = json.loads(parts[1])
    if header["encoding"] == "jpeg":
        rgb = np.asarray(Image.open(io.BytesIO(parts[2])).convert("RGB"))
    elif header["encoding"] == "raw":
        rgb = np.frombuffer(parts[2], dtype=np.uint8).reshape(header["height"], header["width"], 3)
    else:
        raise ValueError(f"unknown encoding {header['encoding']!r}")
    return rgb, header
