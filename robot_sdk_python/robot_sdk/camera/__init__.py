"""Robot camera stream over ZeroMQ: three cameras at 640x480, 30 fps. Names per robot: the robot config's
CAMERA_NAMES (Nero: head_cam, left_hand_cam, right_hand_cam; ROKAE AR5: umi_head_cam, left_hand_cam, right_hand_cam).
CAMERA_NAMES here is the Nero set, CameraClient's default."""
from robot_sdk.camera.client import CameraClient
from robot_sdk.camera.protocol import (CAMERA_NAMES, DEFAULT_HOST, DEFAULT_PORT, FPS, HEIGHT, WIDTH, decode_frame,
                                       encode_frame)

__all__ = ["CameraClient", "CAMERA_NAMES", "DEFAULT_HOST", "DEFAULT_PORT", "FPS", "HEIGHT", "WIDTH",
           "decode_frame", "encode_frame"]
