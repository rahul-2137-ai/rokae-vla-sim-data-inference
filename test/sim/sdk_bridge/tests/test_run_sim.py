import os
import shutil
import signal
import subprocess
import sys

import pytest

from robot_sdk import robot_config as rc
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from robot_sdk.idl.robot_msgs.msg.dds_ import LowState_

RUN_SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "run_sim.py")


def free_port():
    """A free TCP port for the camera stream: the default 5555 may belong to a sim the user is running."""
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_headless_sim_process_publishes_low_state_and_exits_cleanly():
    ChannelFactoryInitialize(57, "lo")
    sub = ChannelSubscriber(rc.TOPIC_LOW_STATE, LowState_); sub.Init()
    proc = subprocess.Popen([sys.executable, RUN_SIM, "--headless", "--duration", "4", "--domain", "57", "--interface", "lo",
                             "--cam-port", str(free_port())],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        msg = sub.Read(timeout=15.0)
        out, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
        sub.Close()
    assert proc.returncode == 0, err[-1000:]
    assert msg is not None and msg.tick > 0
    assert "robot sim stopped" in out




def test_headless_sim_process_streams_the_three_cameras():
    import socket
    from robot_sdk.camera import CameraClient
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    client = CameraClient(port=port)
    proc = subprocess.Popen([sys.executable, RUN_SIM, "--headless", "--duration", "10", "--domain", "57",
                             "--interface", "lo", "--cam-port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        frames = client.get_all(timeout=60.0)
        out, err = proc.communicate(timeout=90)
    finally:
        proc.kill()
        client.close()
    assert proc.returncode == 0, err[-1000:]
    assert set(frames) == {"head_cam", "left_hand_cam", "right_hand_cam"}
    assert all(img.shape == (480, 640, 3) for img, _ in frames.values())


ROKAE_SH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "rokae_sim.sh")


def test_rokae_sim_script_publishes_ar5_state_and_streams_the_umi_head_and_wrist_cameras():
    import socket
    import time
    from robot_sdk import rokae_config
    from robot_sdk.camera import CameraClient
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    ChannelFactoryInitialize(57, "lo")
    sub = ChannelSubscriber(rc.TOPIC_LOW_STATE, LowState_); sub.Init()
    client = CameraClient(port=port, cameras=rokae_config.CAMERA_NAMES)
    proc = subprocess.Popen([ROKAE_SH, "--headless", "--duration", "12", "--domain", "57", "--interface", "lo",
                             "--cam-port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        msg = sub.Read(timeout=60.0)
        frames = client.get_all(timeout=60.0)
        time.sleep(4.0)                                     # let the frame-rate estimate settle
        fps = {name: client.fps(name) for name in frames}
        out, err = proc.communicate(timeout=90)
    finally:
        proc.kill()
        client.close()
        sub.Close()
    assert proc.returncode == 0, err[-1000:]
    assert "ROKAE AR5" in out and "robot sim stopped" in out
    assert msg is not None
    q_left_j6 = msg.motor_state[rokae_config.JointIndex.LeftJoint6].q
    lo, hi = rokae_config.JOINT_LIMITS[5]
    assert lo <= q_left_j6 <= hi and abs(q_left_j6 + 0.8427) < 0.01        # the AR5 home pose
    assert set(frames) == {"umi_head_cam", "left_hand_cam", "right_hand_cam"}            # UMI head camera
    assert "umi_head_cam, left_hand_cam, right_hand_cam" in out
    assert all(img.shape == (480, 640, 3) for img, _ in frames.values())
    assert all(f > 20 for f in fps.values()), fps                            # 30 fps target; loose on a shared machine


needs_xvfb = pytest.mark.skipif(os.environ.get("ROBOT_SDK_VIEWER_TESTS") != "1" or not shutil.which("Xvfb"),
                                reason="opens a viewer on a private Xvfb display: set ROBOT_SDK_VIEWER_TESTS=1 (needs Xvfb)")


@pytest.fixture
def xvfb_display():
    """A private X display: the viewer window and the fake key presses never reach the user's desktop."""
    import time
    n = next(k for k in range(90, 200)
             if not os.path.exists(f"/tmp/.X11-unix/X{k}") and not os.path.exists(f"/tmp/.X{k}-lock"))
    xvfb = subprocess.Popen(["Xvfb", f":{n}", "-screen", "0", "1280x800x24", "+extension", "GLX", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        if os.path.exists(f"/tmp/.X11-unix/X{n}"):
            break
        time.sleep(0.1)
    yield f":{n}"
    xvfb.terminate()                       # not kill(): on SIGTERM Xvfb removes its socket and lock file
    try:
        xvfb.wait(timeout=10)
    except subprocess.TimeoutExpired:
        xvfb.kill()


# the viewer's option panels are drawn in two flat greys that a rendered scene almost never has over a large area
UI_GREYS = ((26, 26, 26), (64, 64, 64))


def ui_fraction(img):
    """Fraction of the pixels of an RGB image (h x w x 3) that are the option panels' greys."""
    import numpy as np
    if not img.size:
        return 0.0
    mask = np.zeros(img.shape[:2], dtype=bool)
    for c in UI_GREYS:
        mask |= np.all(img == c, axis=-1)
    return float(mask.mean())


def grab_window(display):
    """The viewer window from a screenshot of the display (no window manager: it is the only non-black area)."""
    import numpy as np
    from PIL import ImageGrab
    a = np.asarray(ImageGrab.grab(xdisplay=display).convert("RGB"))
    ys, xs = np.nonzero(a.sum(axis=-1))
    return a[:ys.max() + 1, :xs.max() + 1] if len(ys) else a[:0, :0]


@needs_xvfb
def test_the_viewer_shows_only_the_simulation_and_tab_brings_the_option_panels_back(xvfb_display):
    import time
    from x11_keys import press_key
    proc = subprocess.Popen([ROKAE_SH, "--no-cameras", "--duration", "40", "--domain", "57", "--interface", "lo"],
                            env=dict(os.environ, DISPLAY=xvfb_display),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        window, t_end = grab_window(xvfb_display), time.time() + 60
        while window.shape[1] < 400 and time.time() < t_end:       # wait for the window and its first frames
            time.sleep(1.0); window = grab_window(xvfb_display)
        time.sleep(2.0); window = grab_window(xvfb_display)
        assert window.shape[1] >= 400, "no viewer window appeared"
        hidden = ui_fraction(window)
        press_key(xvfb_display, "Tab")                                 # Tab toggles the left panel
        time.sleep(1.5)
        window = grab_window(xvfb_display)
        left_shown = ui_fraction(window[:, :window.shape[1] // 4])
    finally:
        proc.send_signal(signal.SIGINT)                                # Ctrl+C
        out, err = proc.communicate(timeout=60)
    assert hidden < 0.05, f"{hidden:.0%} of the window is option panels"
    assert left_shown > 0.4, f"after Tab only {left_shown:.0%} of the left quarter is the option panel"
    assert "robot sim stopped" in out, err[-1000:]


@needs_xvfb
def test_backspace_in_the_viewer_puts_the_robot_back_at_its_start_pose(xvfb_display):
    # the viewer's own Reset zeroes every joint: the mobile robot then stood at the room origin, inside the table
    import time
    from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_
    from x11_keys import press_key
    display = xvfb_display
    ChannelFactoryInitialize(57, "lo")
    sub = ChannelSubscriber(rc.TOPIC_BASE_STATE, BaseState_); sub.Init()
    proc = None
    try:
        proc = subprocess.Popen([ROKAE_SH, "--mobile", "--no-cameras", "--duration", "25", "--domain", "57",
                                 "--interface", "lo"], env=dict(os.environ, DISPLAY=display),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        start = sub.Read(timeout=60.0)
        assert start is not None
        time.sleep(6.0)                                     # a later reset used to freeze the sim for as long
        tick_before, wall_before = sub.Read(timeout=1.0).tick, time.time()
        press_key(display, "BackSpace")
        seen, t_end = [], time.time() + 5.0
        while time.time() < t_end:
            s = sub.Read(timeout=1.0)
            if s is not None:
                seen.append((s.tick, s.x, s.y, s.yaw, s.height))
                wall_last = time.time()
            time.sleep(0.05)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc is not None:
            proc.kill()
        sub.Close()
    assert "viewer reset" in out, out[-2000:] + err[-1000:]
    assert seen and all(abs(y - start.y) < 0.01 and abs(yaw - start.yaw) < 0.01 and abs(h - start.height) < 0.01
                        for _, _, y, yaw, h in seen), seen[:5]
    ticks = [t for t, *_ in seen]
    assert ticks == sorted(ticks)                                       # the clock never went back
    sim_s, wall_s = (ticks[-1] - tick_before) / 1000, wall_last - wall_before
    assert sim_s > 0.5 * (wall_s - 1.0), (sim_s, wall_s)                # and kept running after the reset


@needs_xvfb
def test_sim_with_viewer_exits_cleanly(xvfb_display):
    for _ in range(2):                                   # the exit crash was a race; run it more than once
        r = subprocess.run([sys.executable, RUN_SIM, "--duration", "2", "--domain", "56", "--interface", "lo",
                            "--cam-port", str(free_port())], env=dict(os.environ, DISPLAY=xvfb_display),
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-1000:]
        assert "robot sim stopped" in r.stdout
