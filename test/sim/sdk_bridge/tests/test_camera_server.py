import socket
import time

import mujoco
import numpy as np
import pytest
import zmq

from robot_sdk.camera import CameraClient
from camera_server import CAMERAS_BY_ROBOT, CameraServer
from sim_bridge import SimBridge, load_sim

NAMES = {"head_cam", "left_hand_cam", "right_hand_cam"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def step(m, d, bridge, server, seconds):
    for _ in range(int(round(seconds / m.opt.timestep))):
        bridge.apply()
        mujoco.mj_step(m, d)
        server.maybe_capture(d)


@pytest.fixture
def running():
    m, d = load_sim()
    bridge = SimBridge(m, d)
    port = free_port()
    server = CameraServer(m, port=port)
    server.start()
    client = CameraClient(port=port)
    yield m, d, bridge, server, client
    server.stop()
    client.close()


def test_server_streams_the_three_cameras_at_640x480(running):
    m, d, bridge, server, client = running
    t_end = time.time() + 60
    frames = {}
    while time.time() < t_end and set(frames) != NAMES:
        step(m, d, bridge, server, 0.034)
        time.sleep(0.03)
        frames = client.get_all(timeout=0.0)
    assert set(frames) == NAMES
    for img, hdr in frames.values():
        assert img.shape == (480, 640, 3) and (hdr["width"], hdr["height"]) == (640, 480)
        assert img.std() > 10                                       # a rendered scene, not a blank frame
    head, left = frames["head_cam"][0].astype(int), frames["left_hand_cam"][0].astype(int)
    assert np.abs(head - left).mean() > 10                          # different viewpoints


def test_frames_are_captured_every_thirtieth_of_a_sim_second_and_share_their_stamp(running):
    m, d, bridge, server, client = running
    step(m, d, bridge, server, 1.0)                                 # sim time 0 -> 1 s
    t_end = time.time() + 60
    frames = {}
    while time.time() < t_end:                                      # wait until the last capture has been sent
        frames = client.get_all(timeout=1.0)
        if set(frames) == NAMES and {h["frame_id"] for _, h in frames.values()} == {30}:
            break
        time.sleep(0.2)
    headers = [h for _, h in frames.values()]
    assert {h["frame_id"] for h in headers} == {30}                 # captures 0..30 in one second: 30 fps
    assert len({h["tick"] for h in headers}) == 1                   # the three images show the same instant
    assert 1000 <= headers[0]["tick"] <= 1002                       # stamped with sim time (2 ms steps)


def test_start_fails_clearly_when_the_port_is_taken():
    m, _ = load_sim()
    ctx = zmq.Context(); sock = ctx.socket(zmq.PUB); port = free_port(); sock.bind(f"tcp://127.0.0.1:{port}")
    try:
        with pytest.raises(zmq.ZMQError):
            CameraServer(m, port=port).start()
    finally:
        sock.close(0); ctx.term()


def test_stopped_server_releases_its_port():
    m, _ = load_sim()
    port = free_port()
    for _ in range(2):
        server = CameraServer(m, port=port)
        server.start()
        server.stop()


def _render(m, d, camera):
    """One 640x480 image of MuJoCo camera `camera`, top row first (as streamed)."""
    from mujoco.egl import GLContext
    gl = GLContext(640, 480); gl.make_current()
    ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
    scn = mujoco.MjvScene(m, maxgeom=10000); scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FIXED; cam.fixedcamid = m.camera(camera).id
    mujoco.mjv_updateScene(m, d, mujoco.MjvOption(), None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    rect = mujoco.MjrRect(0, 0, 640, 480); buf = np.empty((480, 640, 3), np.uint8)
    mujoco.mjr_render(rect, scn, ctx); mujoco.mjr_readPixels(buf, None, rect, ctx)
    ctx.free(); gl.free()
    return buf[::-1]


def test_each_robot_streams_the_cameras_its_config_lists():
    from robot_sdk import load_robot_config
    for robot, cams in CAMERAS_BY_ROBOT.items():
        assert tuple(cams) == load_robot_config(robot).CAMERA_NAMES, robot
    assert CAMERAS_BY_ROBOT["rokae"] == {"umi_head_cam": "umi_head_cam", "left_hand_cam": "left_wrist_cam",
                                         "right_hand_cam": "right_wrist_cam"}


def test_rokae_server_streams_the_umi_head_camera_not_the_old_head_camera():
    from robot_sdk import rokae_config
    m, d = load_sim(robot="rokae")
    bridge = SimBridge(m, d, rokae_config)
    port = free_port()
    server = CameraServer(m, port=port, encoding="raw", cameras=CAMERAS_BY_ROBOT["rokae"])
    server.start()
    client = CameraClient(port=port, cameras=rokae_config.CAMERA_NAMES)
    try:
        t_end, frames = time.time() + 60, {}
        while time.time() < t_end and set(frames) != set(rokae_config.CAMERA_NAMES):
            step(m, d, bridge, server, 0.034)                       # the subscriber misses frames sent before it joined
            time.sleep(0.05)
            frames = client.get_all(timeout=0.0)
        time.sleep(0.5)
        frames = client.get_all(timeout=1.0)                        # the capture of the current pose
    finally:
        server.stop()
        client.close()
    assert set(frames) == {"umi_head_cam", "left_hand_cam", "right_hand_cam"}
    streamed = frames["umi_head_cam"][0].astype(int)
    umi, old = _render(m, d, "umi_head_cam").astype(int), _render(m, d, "head_cam").astype(int)
    assert streamed.std() > 10
    assert np.abs(streamed - umi).mean() < 2.0                      # the scene's umi_head_cam view ...
    assert np.abs(streamed - old).mean() > 10                       # ... not the robot's head_cam
