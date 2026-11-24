import threading
import time

import numpy as np
import pytest
import zmq

from robot_sdk.camera import CameraClient, decode_frame, encode_frame


def gradient_image():
    """640x480 RGB with a different gradient in each channel, so a channel swap is obvious."""
    y, x = np.mgrid[0:480, 0:640]
    return np.stack([x * 255 // 639, y * 255 // 479, np.full_like(x, 60)], -1).astype(np.uint8)


def test_raw_frame_round_trip_is_exact():
    img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    out, hdr = decode_frame(encode_frame("head_cam", img, frame_id=7, tick=1234, encoding="raw"))
    assert np.array_equal(out, img)
    assert (hdr["name"], hdr["frame_id"], hdr["tick"], hdr["width"], hdr["height"]) == ("head_cam", 7, 1234, 640, 480)


def test_jpeg_frame_round_trip_keeps_size_and_colour_channels():
    img = gradient_image()
    parts = encode_frame("left_hand_cam", img, frame_id=1, tick=33, encoding="jpeg", quality=90)
    out, hdr = decode_frame(parts)
    assert out.shape == (480, 640, 3) and out.dtype == np.uint8
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 3
    assert len(parts[2]) < img.nbytes / 10                       # actually compressed
    assert hdr["encoding"] == "jpeg"


@pytest.fixture
def publisher():
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.bind("tcp://127.0.0.1:*")
    port = int(sock.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1])
    yield sock, port
    sock.close(0); ctx.term()


def _publish_until(sock, frames, stop):
    """PUB drops messages until the subscriber has connected, so keep publishing."""
    k = 0
    while not stop.is_set():
        for name, img in frames:
            sock.send_multipart(encode_frame(name, img, frame_id=k, tick=k * 33, encoding="raw"))
        k += 1
        time.sleep(0.01)


def _start_publishing(sock, frames):
    """Publish in the background. The returned stop() also waits for the thread to finish, so the socket can be
    closed afterwards without the thread sending on a closed socket."""
    ev = threading.Event()
    t = threading.Thread(target=_publish_until, args=(sock, frames, ev), daemon=True)
    t.start()

    def stop():
        ev.set()
        t.join(timeout=5.0)
    return stop


def test_client_returns_the_latest_frame_of_each_camera(publisher):
    sock, port = publisher
    frames = [(n, np.full((480, 640, 3), v, np.uint8)) for n, v in (("head_cam", 10), ("left_hand_cam", 20), ("right_hand_cam", 30))]
    client = CameraClient(port=port)
    stop = _start_publishing(sock, frames)
    try:
        got = client.get_all(timeout=5.0)
        time.sleep(0.1)
        later = client.get("head_cam", timeout=1.0)
    finally:
        stop(); client.close()
    assert {n: int(img[0, 0, 0]) for n, (img, _) in got.items()} == {"head_cam": 10, "left_hand_cam": 20, "right_hand_cam": 30}
    assert later[1]["frame_id"] > got["head_cam"][1]["frame_id"]


def test_client_only_receives_the_cameras_it_asked_for(publisher):
    sock, port = publisher
    frames = [(n, np.zeros((480, 640, 3), np.uint8)) for n in ("head_cam", "head_cam_debug", "left_hand_cam")]
    client = CameraClient(port=port, cameras=["head_cam"])
    stop = _start_publishing(sock, frames)
    try:
        assert client.get("head_cam", timeout=5.0) is not None
        time.sleep(0.1)
        assert client.get("left_hand_cam", timeout=0.0) is None
        assert client.get("head_cam_debug", timeout=0.0) is None
    finally:
        stop(); client.close()


def test_client_get_returns_none_when_no_frame_arrives(publisher):
    _, port = publisher
    client = CameraClient(port=port)
    try:
        t0 = time.time()
        assert client.get("head_cam", timeout=0.2) is None
        assert time.time() - t0 < 1.0
    finally:
        client.close()

