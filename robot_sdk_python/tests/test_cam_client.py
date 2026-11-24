import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import zmq

from robot_sdk.camera import encode_frame

CAM_CLIENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "example", "cam_client.py")
NERO_CAMS = ("head_cam", "left_hand_cam", "right_hand_cam")
AR5_CAMS = ("umi_head_cam", "left_hand_cam", "right_hand_cam")


@contextlib.contextmanager
def fake_camera_server(names, colors=None):
    """Streams a solid image per camera name at 30 fps on a free port; yields the port."""
    ctx = zmq.Context(); sock = ctx.socket(zmq.PUB); sock.bind("tcp://127.0.0.1:*")
    port = sock.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1]
    colors = colors or {n: (0, 0, 0) for n in names}
    imgs = {n: np.full((480, 640, 3), colors[n], np.uint8) for n in names}
    stop = threading.Event()

    def publish():
        k = 0
        while not stop.is_set():
            for name in names:
                sock.send_multipart(encode_frame(name, imgs[name], frame_id=k, tick=k * 33))
            k += 1
            time.sleep(1 / 30)
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    try:
        yield port
    finally:
        stop.set(); publisher.join(timeout=5.0)       # the thread must be done sending before the socket closes
        sock.close(0); ctx.term()


def _run_cam_client(names, *args):
    """Run cam_client.py --no-gui against a fake server that streams `names`; returns its last status line."""
    with fake_camera_server(names) as port:
        r = subprocess.run([sys.executable, CAM_CLIENT, "--port", port, "--no-gui", "--seconds", "3", *args],
                           capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-800:]
    return [line for line in r.stdout.splitlines() if "fps" in line][-1]


def _cams_in(line):
    return [part.split()[0] for part in line.split(" | ")]


def test_cam_client_without_gui_reports_each_camera_and_exits():
    last = _run_cam_client(NERO_CAMS)
    assert _cams_in(last) == list(NERO_CAMS)
    fps = [float(tok) for tok in last.split() if tok.replace(".", "", 1).isdigit() and "." in tok]
    assert len(fps) == 3 and all(20 < f < 40 for f in fps), last          # ~30 fps each
    assert "640x480" in last


def test_cam_client_without_options_shows_the_cameras_the_ar5_sim_sends():
    # the AR5 sim sends umi_head_cam instead of head_cam: the default must not wait for a camera that never comes
    last = _run_cam_client(AR5_CAMS)
    assert _cams_in(last) == list(AR5_CAMS)
    assert "waiting" not in last, last


def test_cam_client_for_the_rokae_sim_shows_the_umi_head_camera():
    last = _run_cam_client(AR5_CAMS, "--robot", "rokae")
    assert _cams_in(last) == list(AR5_CAMS)
    assert "waiting" not in last, last


def test_cam_client_with_a_robot_shows_a_missing_camera_as_waiting():
    last = _run_cam_client(AR5_CAMS[1:], "--robot", "rokae")
    assert _cams_in(last) == list(AR5_CAMS) and "umi_head_cam waiting" in last


needs_xvfb = pytest.mark.skipif(os.environ.get("ROBOT_SDK_VIEWER_TESTS") != "1" or not shutil.which("Xvfb"),
                                reason="opens a window on a private Xvfb display: set ROBOT_SDK_VIEWER_TESTS=1")
COLORS = {"umi_head_cam": (230, 40, 40), "left_hand_cam": (40, 230, 40), "right_hand_cam": (40, 40, 230)}


@contextlib.contextmanager
def private_display(width, height):
    """An Xvfb display of the given size, so the window never opens on the user's desktop; yields ':N'."""
    n = next(k for k in range(90, 200)
             if not os.path.exists(f"/tmp/.X11-unix/X{k}") and not os.path.exists(f"/tmp/.X{k}-lock"))
    xvfb = subprocess.Popen(["Xvfb", f":{n}", "-screen", "0", f"{width}x{height}x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if os.path.exists(f"/tmp/.X11-unix/X{n}"):
                break
            time.sleep(0.1)
        yield f":{n}"
    finally:
        xvfb.terminate(); xvfb.wait(timeout=10)            # SIGTERM: Xvfb removes its socket and lock file


def _window_shot(screen, *args):
    """Screenshot of cam_client's window showing the fake AR5 cameras on a private display of size `screen`."""
    from PIL import ImageGrab
    proc = None
    with private_display(*screen) as display, fake_camera_server(AR5_CAMS, COLORS) as port:
        try:
            proc = subprocess.Popen([sys.executable, CAM_CLIENT, "--port", port, *args],
                                    env=dict(os.environ, DISPLAY=display),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            time.sleep(5.0)
            shot = np.asarray(ImageGrab.grab(xdisplay=display).convert("RGB"))
            assert proc.poll() is None, proc.communicate()[1][-800:]
        finally:
            if proc is not None:
                proc.kill(); proc.wait(timeout=10)
    return shot


def _image_boxes(shot):
    """{camera: (x0, y0, x1, y1)} of each fake camera's colour on screen."""
    boxes = {}
    for name, c in COLORS.items():
        ys, xs = np.nonzero(np.all(np.abs(shot.astype(int) - c) <= 8, axis=-1))    # JPEG shifts colours a little
        boxes[name] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, 0, 0)
    return boxes


@needs_xvfb
@pytest.mark.parametrize("robot_args", [(), ("--robot", "rokae")], ids=["default", "robot-rokae"])
def test_cam_client_window_shows_the_three_ar5_images_side_by_side(robot_args):
    # an empty panel used to be sized in text characters (640 x 480 characters): the screen filled with one grey
    # "waiting" panel and pushed the camera images out of sight
    shot = _window_shot((2400, 900), *robot_args)                       # room for three full-size images
    ys, xs = np.nonzero(shot.sum(axis=-1))                              # the window: everything not black
    assert xs.max() < 3 * 660 and ys.max() < 540, (xs.max(), ys.max())  # three 640 x 480 panels and a title row
    for name, (x0, y0, x1, y1) in _image_boxes(shot).items():
        assert (x1 - x0, y1 - y0) == (640, 480), f"{name} shown at {x1 - x0}x{y1 - y0}"


@needs_xvfb
def test_cam_client_window_fits_a_1680_wide_screen_with_every_image_whole():
    # three 640 px images do not fit 1680 px side by side: the right camera was cut off
    shot = _window_shot((1680, 1050))
    boxes = _image_boxes(shot)
    sizes = {name: (x1 - x0, y1 - y0) for name, (x0, y0, x1, y1) in boxes.items()}
    assert len(set(sizes.values())) == 1, sizes                         # all three the same size: none cut off
    (w, h), = set(sizes.values())
    assert 480 <= w < 640 and abs(w / h - 4 / 3) < 0.02, sizes          # scaled down, 4:3 kept
    assert max(x1 for _, _, x1, _ in boxes.values()) <= 1680 - 20       # with room to spare for window borders


def test_fit_scale():
    sys.path.insert(0, os.path.dirname(CAM_CLIENT))
    from cam_client import fit_scale
    assert fit_scale(2400, 900, 3) == 1.0                               # never enlarged
    assert 0.8 < fit_scale(1680, 1050, 3) < 0.87                        # 1680 px wide: about 540 x 405 each
    assert fit_scale(1680, 1050, 1) == 1.0
    assert fit_scale(1366, 768, 3) < fit_scale(1680, 1050, 3)


@needs_xvfb
def test_ctrl_c_closes_the_window_without_a_traceback():
    # Ctrl+C used to land inside the window's refresh callback: Tk printed the KeyboardInterrupt and kept running
    with private_display(1680, 1050) as display, fake_camera_server(AR5_CAMS, COLORS) as port:
        proc = subprocess.Popen([sys.executable, CAM_CLIENT, "--port", port], env=dict(os.environ, DISPLAY=display),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            time.sleep(4.0)
            proc.send_signal(signal.SIGINT)
            out, err = proc.communicate(timeout=5)
        finally:
            proc.kill(); proc.wait(timeout=10)
    assert proc.returncode == 0, err[-800:]
    assert "Traceback" not in err, err[-800:]
