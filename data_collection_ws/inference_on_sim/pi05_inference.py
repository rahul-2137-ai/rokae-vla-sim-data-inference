#!/usr/bin/env python3
"""Run the pi0.5 policy on the Rokae AR5 dual-arm robot (the sim: ../../rokae_sim.sh).

The model runs in openpi's policy server (scripts/serve_policy.py, config pi05_rokae_shoe_lora, port 8017), trained
on a dataset recorded with ../tele_op.sh --data. This script is the robot side; it talks to the server with the
openpi client in ./openpi-client:

    ./run_inference.sh                                    the default prompt, server localhost:8017
    ./run_inference.sh --prompt "pick up the shoe"        another prompt
    ./run_inference.sh --host 192.168.1.20 --port 8017    a server on another computer
    ./run_inference.sh --max-seconds 90                   stop each run after 90 s of robot time (default: no limit,
                                                          the policy runs until Ctrl+C)

What it does:
  1. moves the arms to the start pose of the training episodes (the median of their first frames; --no-start-pose
     starts from where the robot is)
  2. sends the server the newest images of the 3 cameras (umi_head_cam, left_hand_cam, right_hand_cam: 640x480
     RGB), the measured joints (16: left arm 1-7, left gripper, right arm 1-7, right gripper) and the prompt
  3. gets back 50 actions = absolute joint targets, 30 per second (1.67 s), and plays them at 100 Hz on the robot's
     clock (a smooth curve with speed feed-forward, as the teleop sends its commands)
  4. after --replan actions it sends the next observation while the robot keeps moving, and blends the new chunk
     in over --blend s, so the arms never stop between chunks

Times are robot times (the tick in the robot state): a sim that runs slower than real time gets the actions at the
same robot times as the recording had them. Ctrl+C stops the policy and the robot holds its pose; then Enter runs
again from the start pose (reset the objects first: Backspace in the sim window) and q quits.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import sys
import time

import numpy as np
import websockets.exceptions
import websockets.sync.client
from openpi_client import msgpack_numpy, websocket_client_policy

from pico_teleop import config as C
from pico_teleop.dataset_replay import Player, find_dataset, hermite, other_commander

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)                                     # data_collection_ws

# The keys the server's RokaeDualInputs reads (openpi: src/openpi/policies/rokae_dual_policy.py) -> our cameras.
CAMERAS = {"observation/image": "umi_head_cam",
           "observation/left_wrist_image": "left_hand_cam",
           "observation/right_wrist_image": "right_hand_cam"}
STATE_DIM = 16                                                 # [L arm 7, L gripper, R arm 7, R gripper]
ARM = [*range(0, 7), *range(8, 15)]                            # the 14 arm joints in the state / action
GRIP = [7, 15]                                                 # the 2 grippers
DEFAULT_PROMPT = "pick up the shoe and place it inside the cardboard box"
DEFAULT_DATASET = "output/20261123_175545"
DEFAULT_FPS = 30.0
DEFAULT_LOG_DIR = os.path.join(HERE, "inference_log")          # inference_log/inference_1, inference_2, ...
STALE = 0.5                  # a chunk that arrives after this part of it is already over is not used
CAMERA_STALL_S = 3.0          # wall s without a new image set -> stop
# what ends a run: lost robot / cameras, a bad answer (RuntimeError), a broken or timed-out server connection
SERVER_ERRORS = (RuntimeError, OSError, websockets.exceptions.ConnectionClosed)


def to_state(arm_q, grip_q):
    """Robot joints (14 arm, 2 grippers) -> the 16-dim state the model was trained on."""
    a, g = np.asarray(arm_q, dtype=float), np.asarray(grip_q, dtype=float)
    return np.concatenate([a[0:7], g[0:1], a[7:14], g[1:2]]).astype(np.float32)


def _show(path):
    """A path as typed from here: relative below the current folder, else absolute."""
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


def grip_word(g, cfg):
    """Gripper position -> 'open' / 'closed' / 'NN%' closed."""
    closed = (g - cfg.GRIPPER_OPEN) / (cfg.GRIPPER_CLOSED - cfg.GRIPPER_OPEN)
    return "open" if closed < 0.1 else "closed" if closed > 0.9 else f"{closed * 100:.0f}%"


# ---- the policy server ---------------------------------------------------------------------------------------------
class PolicyClient(websocket_client_policy.WebsocketClientPolicy):
    """openpi's WebsocketClientPolicy, with two changes:
    - no keepalive pings: the server's first inference compiles the model and does not answer pings meanwhile, so
      the default 20 s ping timeout would drop the connection;
    - waits at most `wait` s for the server to come up, and at most `timeout` s for an answer."""

    def __init__(self, host="localhost", port=8017, wait=120.0, timeout=30.0, out=sys.stdout):
        self._wait, self._timeout, self._out = wait, timeout, out
        self._first = True
        super().__init__(host, port)

    def _wait_for_server(self):
        t0, told = time.monotonic(), False
        while True:
            try:
                conn = websockets.sync.client.connect(self._uri, compression=None, max_size=None, ping_interval=None,
                                                      open_timeout=10)
                return conn, msgpack_numpy.unpackb(conn.recv(timeout=30))
            except (OSError, TimeoutError) as e:          # ConnectionRefusedError is an OSError
                if time.monotonic() - t0 > self._wait:
                    raise ConnectionError(f"no policy server at {self._uri} after {self._wait:g} s ({e}) - start it "
                                          "first (openpi: scripts/serve_policy.py ... --port 8017)") from None
                if not told:
                    print(f"[pi0.5] waiting for the policy server at {self._uri} ...", file=self._out, flush=True)
                    told = True
                time.sleep(2.0)

    def infer(self, obs):
        self._ws.send(self._packer.pack(obs))
        # the first answer may take a minute or more: the server compiles the model then
        response = self._ws.recv(timeout=600.0 if self._first else self._timeout)
        self._first = False
        if isinstance(response, str):
            raise RuntimeError(f"error in the policy server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def close(self):
        self._ws.close()


def check_actions(result):
    """The (n x 16) actions of a server answer. Raises RuntimeError for anything else."""
    if not isinstance(result, dict) or "actions" not in result:
        raise RuntimeError(f"the policy server answered without 'actions' (keys: {list(result)})")
    a = np.asarray(result["actions"], dtype=float)
    if a.ndim != 2 or a.shape[1] != STATE_DIM or len(a) < 1:
        raise RuntimeError(f"the policy server sent actions of shape {a.shape}; this robot needs (n, {STATE_DIM}) - "
                           "is it serving a model trained on the Rokae dataset (config pi05_rokae_shoe_lora)?")
    if not np.all(np.isfinite(a)):
        raise RuntimeError("the policy server sent actions with NaN / inf")
    return a


# ---- what the robot follows ----------------------------------------------------------------------------------------
class Hold:
    """Stay at arm joints q and grippers g."""

    def __init__(self, q, g):
        self.q, self.g = np.asarray(q, dtype=float), np.asarray(g, dtype=float)

    def at(self, t):
        return self.q, np.zeros_like(self.q), self.g


class Chunk:
    """A chunk of actions (n x 16) from the policy: action k is the target at robot time t0 + k / fps.

    at(t) -> arm joints on the cubic Hermite curve through the actions, their speed (rad/s), grippers (linear);
    before t0 the first action, after the last one the last action (speed 0)."""

    def __init__(self, actions, t0, fps):
        A = np.asarray(actions, dtype=float)
        self.P, self.G = A[:, ARM], A[:, GRIP]
        self.M = np.gradient(self.P, axis=0) if len(A) > 1 else np.zeros_like(self.P)
        self.t0, self.fps, self.n = float(t0), float(fps), len(A)

    @property
    def end(self):
        return self.t0 + (self.n - 1) / self.fps

    def at(self, t):
        f = (t - self.t0) * self.fps
        if self.n == 1 or f >= self.n - 1:
            return self.P[-1], np.zeros(self.P.shape[1]), self.G[-1]
        f = max(f, 0.0)
        p, v = hermite(self.P, self.M, f)
        i = int(f)
        g = self.G[i] + (f - i) * (self.G[i + 1] - self.G[i])
        return p, v * self.fps, g


class Blend:
    """From plan a to plan b, cross-faded over robot time [t0, t0 + T]: the position and the speed stay continuous."""

    def __init__(self, a, b, t0, T):
        while isinstance(a, Blend) and t0 >= a.t0 + a.T:      # a finished blend is just its target
            a = a.b
        self.a, self.b, self.t0, self.T = a, b, float(t0), float(T)

    def at(self, t):
        if self.T <= 0 or t >= self.t0 + self.T:
            return self.b.at(t)
        s = min(max((t - self.t0) / self.T, 0.0), 1.0)
        w, dw = s * s * (3 - 2 * s), 6 * s * (1 - s) / self.T
        qa, va, ga = self.a.at(t)
        qb, vb, gb = self.b.at(t)
        return qa + w * (qb - qa), va + w * (vb - va) + dw * (qb - qa), ga + w * (gb - ga)


# ---- the loop ------------------------------------------------------------------------------------------------------
class Runner:
    """Runs the policy on the robot. robot: pico_teleop.robot.RobotIO (or a stand-in with send, arm_q, gripper_q,
    state_age, state_tick); cam: robot_sdk.camera.CameraClient (or a stand-in with get_all(timeout)); policy: has
    infer(obs) -> {"actions": n x 16}; cfg: robot_sdk.rokae_config.

    clock: robot time in s (default: the tick in the robot state); wall / sleep: pace the 100 Hz sends; executor:
    runs the inferences (default: one background thread)."""

    def __init__(self, robot, cam, policy, cfg, prompt=DEFAULT_PROMPT, fps=DEFAULT_FPS, replan=15, blend=0.15,
                 max_speed=4.0, rate=C.RATE, clock=None, wall=time.monotonic, sleep=time.sleep, out=sys.stdout,
                 executor=None):
        self.robot, self.cam, self.policy, self.cfg = robot, cam, policy, cfg
        self.prompt, self.fps, self.replan, self.blend = prompt, float(fps), int(replan), float(blend)
        self.max_speed, self.rate = float(max_speed), float(rate)
        self.clock = clock if clock is not None else (lambda: robot.state_tick() / 1000.0)
        self.wall, self.sleep, self.out = wall, sleep, out
        lim = np.array(cfg.JOINT_LIMITS, dtype=float)
        self.lo, self.hi = lim[:, 0], lim[:, 1]
        self.glo, self.ghi = min(cfg.GRIPPER_LIMITS), max(cfg.GRIPPER_LIMITS)
        self.live = hasattr(out, "isatty") and out.isatty()
        # the inferences run here, so the robot keeps getting commands meanwhile
        self.pool = executor or concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="policy")
        self.q_cmd = self.g_cmd = self.t_cmd = None          # the last command sent
        self.dq_cmd = None
        self._last_fid = -1
        self.last_headers = {}                               # {camera: frame header} of the last observation
        self._pending = None                                 # (future, robot time of its observation, wall, log no.)

    # -- observations
    def observe(self):
        """(observation, its robot time) from the newest image set not sent yet, or None if there is none."""
        frames = self.cam.get_all(timeout=0)
        if any(c not in frames for c in CAMERAS.values()):
            return None
        fid = min(frames[c][1]["frame_id"] for c in CAMERAS.values())
        if fid <= self._last_fid:
            return None
        self._last_fid = fid
        self.last_headers = {cam: frames[cam][1] for cam in CAMERAS.values()}
        obs = {key: np.ascontiguousarray(frames[cam][0], dtype=np.uint8) for key, cam in CAMERAS.items()}
        obs["observation/state"] = to_state(self.robot.arm_q(), self.robot.gripper_q())
        obs["prompt"] = self.prompt
        return obs, self.clock()

    def wait_observation(self, timeout=5.0):
        t0 = self.wall()
        while True:
            o = self.observe()
            if o is not None:
                return o
            if self.wall() - t0 > timeout:
                raise RuntimeError(f"no camera images for {timeout:g} s - is the sim running with its cameras?")
            self.sleep(0.01)

    def warm_up(self):
        """One inference that is not played (the server compiles the model on its first). Returns its seconds."""
        obs, _ = self.wait_observation()
        w0 = self.wall()
        check_actions(self.policy.infer(obs))
        return self.wall() - w0

    # -- commands
    def _send(self, q, dq, g, t):
        q = np.clip(np.asarray(q, dtype=float), self.lo, self.hi)
        limited = False
        if self.q_cmd is not None and self.t_cmd is not None:   # never faster than max_speed (rad/s, robot time)
            step = self.max_speed * max(t - self.t_cmd, 0.0) + 1e-9
            d = q - self.q_cmd
            if np.any(np.abs(d) > step):
                q, limited = self.q_cmd + np.clip(d, -step, step), True
        dq = np.clip(np.asarray(dq, dtype=float), -self.max_speed, self.max_speed)
        g = np.clip(np.asarray(g, dtype=float), self.glo, self.ghi)
        self.robot.send(q, dq, g)
        self.q_cmd, self.dq_cmd, self.g_cmd, self.t_cmd = q, dq, g, t
        return limited

    def hold(self):
        """Stop where the last command was (speed 0)."""
        if self.q_cmd is not None:
            self.robot.send(self.q_cmd, np.zeros_like(self.q_cmd), self.g_cmd)

    def move_to(self, q, g):
        """Smoothly (3 s or more, robot time) from the measured pose to arm joints q, grippers g."""
        player = Player(self.robot, self.cfg, rate=self.rate, clock=self.clock, wall=self.wall, sleep=self.sleep,
                        out=self.out)
        T = player.move_to(q, g)
        self.q_cmd = np.clip(np.asarray(q, dtype=float), self.lo, self.hi)
        self.g_cmd = np.asarray(g, dtype=float)
        self.t_cmd = self.clock()
        return T, player.robot_speed

    def _progress(self, text, end=False):
        if self.live or end:
            print(("\r\033[K" if self.live else "") + text, end="\n" if end else "", file=self.out, flush=True)

    # -- running
    def run(self, seconds=None, log=None):
        """Run the policy for `seconds` of robot time; None or 0 = no limit, until Ctrl+C (KeyboardInterrupt goes
        through). The robot holds its last pose afterwards. Returns {"seconds", "wall", "chunks", "latency_ms",
        "latency_max_ms", "stale", "limited"}. log: an inference_log.InferenceLog that gets every tick, observation
        and answer (the caller closes it)."""
        limit = seconds if seconds and seconds > 0 else None
        of = f" / {limit:g}" if limit else ""
        if self._pending is not None:                          # an answer for an earlier run: not for this one
            concurrent.futures.wait([self._pending[0]], timeout=60)
            self._pending = None
        if self.q_cmd is None:
            self.q_cmd = np.array(self.robot.arm_q(), dtype=float)
            self.g_cmd = np.array(self.robot.gripper_q(), dtype=float)
        plan = Hold(self.q_cmd, self.g_cmd)
        chunk, chunks, stale, limited, lat = None, 0, 0, 0, []
        following = -1                                         # log number of the chunk being followed
        t_start, w_start = self.clock(), self.wall()
        self.t_cmd = t_start
        last_obs_w, last_print, dt = w_start, -1.0, 1.0 / self.rate
        next_w = w_start
        try:
            while True:
                t = self.clock()
                if limit is not None and t - t_start >= limit:
                    break
                if self.robot.state_age() > 0.5:
                    raise RuntimeError("no robot state for 0.5 s - is the sim still running?")
                # a new chunk came back: blend it in
                if self._pending is not None and self._pending[0].done():
                    fut, t_obs, w_sent, k = self._pending
                    self._pending = None
                    actions = check_actions(fut.result())
                    lat.append(self.wall() - w_sent)
                    new = Chunk(actions, t_obs, self.fps)
                    late = t - t_obs > STALE * (new.end - new.t0)
                    if log is not None and k is not None:
                        log.answer(k, actions, t, self.wall(), used=not late)
                    if late:
                        stale += 1
                        if stale == 1 or stale % 10 == 0:
                            self._progress(f"[pi0.5]   the policy answered {t - t_obs:.2f} s (robot time) after its "
                                           f"observation - more than half its chunk is over; not used "
                                           f"({stale} so far)", end=True)
                    else:
                        chunk, chunks = new, chunks + 1
                        plan = Blend(plan, chunk, t, self.blend)
                        following = k if k is not None else following
                # time for the next observation: after `replan` actions of the current chunk
                if self._pending is None and (chunk is None or t - chunk.t0 >= self.replan / self.fps):
                    o = self.observe()
                    if o is not None:
                        last_obs_w = self.wall()
                        k = log.observation(o[0], o[1], last_obs_w, self.last_headers) if log is not None else None
                        self._pending = (self.pool.submit(self.policy.infer, o[0]), o[1], last_obs_w, k)
                    elif self.wall() - last_obs_w > CAMERA_STALL_S:
                        raise RuntimeError(f"no new camera images for {CAMERA_STALL_S:g} s - is the sim running "
                                           "with its cameras?")
                q, dq, g = plan.at(t)
                cut = self._send(q, dq, g, t)
                limited += cut
                if log is not None:
                    log.step(t, self.wall(), self.robot, self.q_cmd, self.dq_cmd, self.g_cmd, cut, following)
                if t - last_print >= 0.25:
                    last_print = t
                    speed = (t - t_start) / max(self.wall() - w_start, 1e-9)
                    ms = f"{np.mean(lat[-20:]) * 1e3:.0f} ms" if lat else "-"
                    self._progress(f"[pi0.5]   {t - t_start:5.1f}{of} s | {chunks} chunks, {ms} each | "
                                   f"sim {speed:.2f}x real time | grippers L {grip_word(self.g_cmd[0], self.cfg)} "
                                   f"R {grip_word(self.g_cmd[1], self.cfg)}")
                next_w += dt
                delay = next_w - self.wall()
                if delay > 0:
                    self.sleep(delay)
                elif delay < -dt:                                # fell behind: do not try to catch up
                    next_w = self.wall()
        finally:
            self.hold()
            if self.live:
                print("\r\033[K", end="", file=self.out, flush=True)
            self.stats = {"seconds": self.clock() - t_start, "wall": self.wall() - w_start, "chunks": chunks,
                          "latency_ms": float(np.mean(lat) * 1e3) if lat else None,
                          "latency_max_ms": float(np.max(lat) * 1e3) if lat else None,
                          "stale": stale, "limited": limited}
        return self.stats

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


# ---- start pose ----------------------------------------------------------------------------------------------------
def start_pose(dataset_root):
    """(arm joints 14, grippers 2, fps, episodes) from the training dataset: the median of its episodes' first
    measured states."""
    import pyarrow.parquet as pq
    with open(os.path.join(dataset_root, "meta", "info.json")) as f:
        info = json.load(f)
    names = info["features"]["observation.state"]["names"]
    want = [f"left_joint{k}" for k in range(1, 8)] + ["left_gripper"] + \
           [f"right_joint{k}" for k in range(1, 8)] + ["right_gripper"]
    if names != want:
        raise ValueError(f"{dataset_root}: its observation.state is {names}, not the Rokae layout")
    files = sorted(glob.glob(os.path.join(dataset_root, "data", "chunk-*", "episode_*.parquet")))
    if not files:
        raise ValueError(f"{dataset_root} has no episodes")
    first = np.array([pq.read_table(p, columns=["observation.state"]).column(0)[0].as_py() for p in files])
    s = np.median(first, axis=0)
    return s[ARM], s[GRIP], float(info["fps"]), len(files)


def open_cameras(host, port, timeout=5.0):
    from robot_sdk.camera import CameraClient
    cam = CameraClient(host, port, cameras=tuple(CAMERAS.values()))
    frames = cam.get_all(timeout=timeout)
    missing = [c for c in CAMERAS.values() if c not in frames]
    if missing:
        cam.close()
        raise SystemExit(f"no images from camera(s) {', '.join(missing)} on tcp://{host}:{port} within {timeout:g} s"
                         " - is the sim (./rokae_sim.sh) running with its cameras?")
    img = frames[CAMERAS["observation/image"]][0]
    return cam, img.shape[0], img.shape[1]


def main(argv=None):
    from robot_sdk import rokae_config
    from robot_sdk.camera import DEFAULT_PORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="the task for the model (default: \"%(default)s\")")
    ap.add_argument("--host", default="localhost", help="policy server host (default %(default)s)")
    ap.add_argument("--port", type=int, default=8017, help="policy server port (default %(default)s)")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="stop each run after this much robot time (default 0 = no limit: the policy runs until "
                         "Ctrl+C)")
    ap.add_argument("--replan", type=int, default=15,
                    help="send the next observation after this many of the chunk's 50 actions "
                         "(default %(default)s = 0.5 s)")
    ap.add_argument("--blend", type=float, default=0.15,
                    help="seconds over which a new chunk takes over from the last (default %(default)s)")
    ap.add_argument("--max-speed", type=float, default=4.0,
                    help="no arm joint is commanded faster than this, rad/s (default %(default)s)")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    help="the training dataset: its episodes' first pose is the start pose, its fps the action rate "
                         "(default %(default)s)")
    ap.add_argument("--no-start-pose", action="store_true", help="start the policy from where the robot is")
    ap.add_argument("--domain", type=int, default=rokae_config.SIM_DOMAIN_ID, help="DDS domain (default %(default)s)")
    ap.add_argument("--interface", default=rokae_config.SIM_INTERFACE, help="network interface (default %(default)s)")
    ap.add_argument("--cam-host", default="127.0.0.1", help="camera stream host (default %(default)s)")
    ap.add_argument("--cam-port", type=int, default=DEFAULT_PORT, help="camera stream port (default %(default)s)")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR,
                    help="each run is recorded to <log-dir>/inference_<N>/ (robot state, commands, every inference "
                         "with its images and actions, the camera videos, the prompt; default %(default)s)")
    ap.add_argument("--no-log", action="store_true", help="do not record the runs")
    args = ap.parse_args(argv)
    if not args.prompt.strip():
        raise SystemExit("--prompt is empty")
    if not 1 <= args.replan <= 50:
        raise SystemExit("--replan must be between 1 and 50 (a chunk has 50 actions)")
    if not 0 <= args.blend <= 1.0:
        raise SystemExit("--blend must be between 0 and 1 s")
    if args.max_seconds < 0:
        raise SystemExit("--max-seconds must be 0 (no limit) or more")

    fps, pose = DEFAULT_FPS, None
    try:
        q0, g0, fps, n = start_pose(find_dataset(args.dataset))
        pose = (q0, g0)
        where = f"the median first pose of its {n} training episodes"
    except (ValueError, OSError) as e:
        where = None
        print(f"[pi0.5] {e}\n[pi0.5]   -> actions at {fps:g} per second", end="")
        if not args.no_start_pose:
            pose = (np.array(C.INIT_POSE, dtype=float), np.full(2, rokae_config.GRIPPER_OPEN))
            print("; start pose: the teleop's (pico_teleop/config.py INIT_POSE)", end="")
        print()

    from robot_sdk.core.channel import ChannelFactoryInitialize
    from pico_teleop.robot import RobotIO
    ChannelFactoryInitialize(args.domain, args.interface)
    if other_commander(rokae_config):
        raise SystemExit("something else is sending commands to the robot (./tele_op.sh or ./replay.sh?) - stop it "
                         "first, then start the inference again")
    robot = RobotIO(rokae_config)
    cam = policy = runner = None
    try:
        print(f"[pi0.5] waiting for the robot state on DDS domain {args.domain} / {args.interface} ...")
        try:
            robot.wait_for_state()
        except TimeoutError as e:
            raise SystemExit(str(e))
        cam, h, w = open_cameras(args.cam_host, args.cam_port)
        print(f"[pi0.5] cameras: {', '.join(CAMERAS.values())} ({w}x{h})")
        try:
            policy = PolicyClient(args.host, args.port)
        except ConnectionError as e:
            raise SystemExit(str(e))
        print(f"[pi0.5] policy server ws://{args.host}:{args.port} connected")
        runner = Runner(robot, cam, policy, rokae_config, prompt=args.prompt, fps=fps, replan=args.replan,
                        blend=args.blend, max_speed=args.max_speed)
        print("[pi0.5] first inference (the server compiles the model on its first one: up to a minute) ...")
        try:
            print(f"[pi0.5]   answered in {runner.warm_up() * 1e3:.0f} ms")
        except SERVER_ERRORS as e:
            raise SystemExit(f"[pi0.5] the first inference failed: {e}")
        print("-" * 78)
        print(f" pi0.5 on the Rokae robot   prompt: \"{args.prompt}\"")
        print(f" 50 actions per chunk at {fps:g}/s; the next observation after {args.replan} "
              f"({args.replan / fps:.2f} s), blended in over {args.blend:g} s")
        if pose is not None and not args.no_start_pose and where:
            print(f" start pose: {where} ({args.dataset})")
        print(" Ctrl+C: stop the policy (the robot holds); then Enter = run again, q = quit")
        print(" Between runs put the objects back: Backspace in the sim window resets the scene.")
        print("-" * 78)
        interactive = sys.stdin.isatty()
        settings = {k: getattr(args, k) for k in ("host", "port", "max_seconds", "replan", "blend", "max_speed",
                                                  "dataset", "no_start_pose", "domain", "interface")}
        settings.update(action_fps=fps, actions_per_chunk_expected=50,
                        start_pose=None if pose is None or args.no_start_pose else
                        {"arm": pose[0], "grippers": pose[1], "from": where or "the teleop's INIT_POSE"},
                        send_rate=C.SEND_RATE, control_rate=C.RATE)
        run = 0
        while True:
            run += 1
            how, ran, failed, log = "time is up", False, False, None
            try:
                if pose is not None and not args.no_start_pose:
                    T, speed = runner.move_to(*pose)
                    slow = f" - the sim runs at {speed:.2f}x real time" if speed and speed < 0.9 else ""
                    print(f"[pi0.5] run {run}: moved to the start pose ({T:.1f} s robot time){slow}")
                span = (f"for up to {args.max_seconds:g} s (robot time)" if args.max_seconds > 0 else
                        "until you press Ctrl+C")
                if not args.no_log:
                    from inference_log import InferenceLog
                    log = InferenceLog(args.log_dir, {"prompt": args.prompt, "session_run": run, "settings": settings,
                                                      "policy_server": policy.get_server_metadata(),
                                                      "image_size": [h, w]},
                                       cam, CAMERAS, runner.clock(), default_fps=fps)
                    print(f"[pi0.5] run {run}: recording to {_show(log.folder)}/")
                print(f"[pi0.5] run {run}: \"{args.prompt}\" - the policy drives the robot {span}; Ctrl+C stops it")
                ran = True
                runner.run(args.max_seconds, log=log)
            except KeyboardInterrupt:
                how = "stopped (Ctrl+C)"
            except SERVER_ERRORS as e:
                print(f"[pi0.5] run {run} stopped: {e}")
                how, failed = f"error: {e}", True
            if log is not None:
                print(f"[pi0.5] run {run}: saving the recording (videos, images, joints) ...")
                log.close(how, getattr(runner, "stats", None) if ran else None)
                print(f"[pi0.5] run {run}: recorded to {_show(log.folder)}/ - "
                      f"see summary.txt there, the data in steps.npz / chunks.npz / videos/")
            if failed:
                break
            if ran:
                s = runner.stats
                lat = (f", {s['latency_ms']:.0f} ms per inference (max {s['latency_max_ms']:.0f})"
                       if s["latency_ms"] is not None else "")
                extra = f"; {s['stale']} late chunk(s) not used" if s["stale"] else ""
                extra += f"; speed limit ({args.max_speed:g} rad/s) hit {s['limited']} times" if s["limited"] else ""
                print(f"[pi0.5] run {run} {how}: {s['seconds']:.1f} s robot time ({s['wall']:.1f} s real), "
                      f"{s['chunks']} chunks{lat}{extra} - the robot holds its pose")
            else:
                print(f"\n[pi0.5] run {run} {how} before the policy started - the robot holds its pose")
            if not interactive:
                break
            try:
                ans = input("[pi0.5] Enter = run again from the start pose (reset the scene first: Backspace in the "
                            "sim window), q = quit: ")
            except (KeyboardInterrupt, EOFError):
                print()
                break
            if ans.strip().lower() in ("q", "quit", "exit"):
                break
    finally:
        if runner is not None:
            runner.hold()
            runner.close()
        if policy is not None:
            policy.close()
        if cam is not None:
            cam.close()
        robot.close()
    print("[pi0.5] done - the robot holds its last pose")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[pi0.5] stopped - the robot holds its last pose")
