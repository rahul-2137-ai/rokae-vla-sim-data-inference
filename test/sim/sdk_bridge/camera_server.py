"""Camera server: renders the robot's cameras from the running simulation and streams them over ZeroMQ.

    server = CameraServer(m, port=5555, cameras=CAMERAS_BY_ROBOT["rokae"]); server.start()
    ...  after every mj_step:   server.maybe_capture(d)
    server.stop()

Stream names -> MuJoCo cameras, per robot (CAMERAS_BY_ROBOT; the stream names are the robot config's CAMERA_NAMES):
    nero  (shoe factory):   head_cam -> head_cam
    rokae (UMI table room): umi_head_cam -> umi_head_cam (the UMI head camera)
    both: left_hand_cam -> left_wrist_cam, right_hand_cam -> right_wrist_cam
Captures are taken every 1/fps of *sim* time (frame_id = floor(sim time * fps)); taking one only copies qpos, so the
physics loop is not slowed down. A background thread renders on the GPU through its own EGL context (independent of
the viewer window), encodes and publishes. If rendering falls behind, it skips to the newest capture.
Wire format: robot_sdk.camera.protocol.
"""
import collections
import threading
import time

import mujoco
import numpy as np
import zmq

from robot_sdk.camera import protocol as P

CAMERAS_BY_ROBOT = {
    "nero": {"head_cam": "head_cam", "left_hand_cam": "left_wrist_cam", "right_hand_cam": "right_wrist_cam"},
    # the UMI head camera (the head view of the UMI data collection) instead of the robot's head_cam
    "rokae": {"umi_head_cam": "umi_head_cam", "left_hand_cam": "left_wrist_cam", "right_hand_cam": "right_wrist_cam"},
}
CAMERAS = CAMERAS_BY_ROBOT["nero"]          # default


class CameraServer:
    def __init__(self, m, host: str = P.DEFAULT_HOST, port: int = P.DEFAULT_PORT, fps: float = P.FPS,
                 width: int = P.WIDTH, height: int = P.HEIGHT, encoding: str = "jpeg", quality: int = 90,
                 cameras: dict = CAMERAS, shadows: bool = False):
        # shadows: the factory's lighting and shadows are baked into its textures; live shadows only add the robot's
        # faint shadow but re-render the whole factory into a shadow map per camera (~2x the render time)
        self.m, self.host, self.port, self.fps = m, host, port, fps
        self.width, self.height, self.encoding, self.quality = width, height, encoding, quality
        self.shadows = shadows
        self._cam_ids = {name: m.camera(cam).id for name, cam in cameras.items()}
        self._last_fid = None
        self._snap = None                       # (frame_id, tick, qpos) of the newest capture
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._stop = threading.Event()
        self._sent = collections.deque(maxlen=120)
        self._thread = None

    def start(self):
        """Bind the publisher and start the render thread; raises if the port is taken or rendering cannot start."""
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.SNDHWM, 6)    # a slow viewer drops frames instead of queueing them
        self._sock.setsockopt(zmq.LINGER, 0)
        try:
            self._sock.bind(f"tcp://{self.host}:{self.port}")
        except zmq.ZMQError:
            self._sock.close(0); self._ctx.term()
            raise
        self._ready, self._error = threading.Event(), None
        self._thread = threading.Thread(target=self._run, name="camera_server", daemon=True)
        self._thread.start()
        self._ready.wait(60)
        if self._error is not None:
            self.stop()
            raise RuntimeError(f"camera server: rendering could not start: {self._error!r}")

    def maybe_capture(self, d):
        """Call after every physics step; snapshots the pose when a new 1/fps sim-time slot begins."""
        fid = int(d.time * self.fps + 1e-6)
        if fid == self._last_fid:
            return
        self._last_fid = fid
        with self._lock:
            self._snap = (fid, int(round(d.time * 1000)), d.qpos.copy())
        self._new.set()

    def fps_sent(self) -> float:
        """Capture sets (all cameras) published per second over the last ~3 s."""
        t = [x for x in self._sent if x > time.monotonic() - 3.0]
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None
        if not self._sock.closed:
            self._sock.close(0)
            self._ctx.term()

    def _run(self):
        m, w, h = self.m, self.width, self.height
        try:
            from mujoco.egl import GLContext
            gl = GLContext(w, h)
            gl.make_current()
            ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
            scn = mujoco.MjvScene(m, maxgeom=10000)
            scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = self.shadows
            opt, cam = mujoco.MjvOption(), mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            data = mujoco.MjData(m)
            rect = mujoco.MjrRect(0, 0, w, h)
            buf = np.empty((h, w, 3), dtype=np.uint8)
        except Exception as e:                  # reported by start()
            self._error = e
            self._ready.set()
            return
        self._ready.set()
        try:
            while not self._stop.is_set():
                if not self._new.wait(0.1):
                    continue
                self._new.clear()
                with self._lock:
                    fid, tick, qpos = self._snap
                data.qpos[:] = qpos
                mujoco.mj_kinematics(m, data); mujoco.mj_comPos(m, data); mujoco.mj_camlight(m, data)
                if m.nflex:                     # flex vertices (the real shell box) are not placed by mj_kinematics
                    mujoco.mj_flex(m, data)
                for name, cam_id in self._cam_ids.items():
                    cam.fixedcamid = cam_id
                    mujoco.mjv_updateScene(m, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
                    mujoco.mjr_render(rect, scn, ctx)
                    mujoco.mjr_readPixels(buf, None, rect, ctx)
                    self._sock.send_multipart(P.encode_frame(name, buf[::-1], fid, tick, self.encoding, self.quality))
                self._sent.append(time.monotonic())
        finally:
            ctx.free()
            gl.free()
