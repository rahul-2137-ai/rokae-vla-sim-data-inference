"""Records every run of pi05_inference.py for analysis: inference_log/inference_1, inference_2, ...

One run (start pose -> the policy drives the robot -> time is up / Ctrl+C / an error) is one folder:

    meta.json            the prompt, the settings, the policy server, how the run ended, its numbers, what each file has
    summary.txt          the same in a few readable lines
    steps.npz            every control tick (100 Hz): the measured joints (position, speed, motor torque), the command
                         sent, whether the speed limit cut it, which chunk the robot was following
    chunks.npz           every inference: when it was asked and answered, the state and camera frames it got, its
                         50 x 16 actions, whether they were used
    observations/        the images each inference got: <chunk>_<camera>.jpg (chunk number as in chunks.npz)
    videos/<camera>.mp4  each camera's whole stream during the run, at the camera rate (30 frames per s of robot time)
    videos/frames.npz    for each video frame: the camera frame_id and its robot time

Times are robot time in s since the run started (the clock in the robot state), "wall" times are real s since then.
The joints are in the model's order (meta.json "state_names"): left J1-J7, left gripper, right J1-J7, right gripper.

    import numpy as np
    s = np.load("inference_log/inference_1/steps.npz")
    s["t"], s["state"], s["action"], s["torque"]           # (n,), (n, 16), (n, 16), (n, 16)
"""
import datetime
import json
import os
import queue
import re
import threading

import numpy as np
from PIL import Image

from pico_teleop.dataset import VideoEncoder, camera_fps

STATE_NAMES = [f"left_joint{k}" for k in range(1, 8)] + ["left_gripper"] + \
              [f"right_joint{k}" for k in range(1, 8)] + ["right_gripper"]
ARM = [*range(0, 7), *range(8, 15)]
GRIP = [7, 15]
JPEG_QUALITY = 95             # the sim streams JPEG at 90, so this keeps what the model saw
MAX_FILL = 30                 # at most this many missed camera frames are filled in (the last image repeated)

FILES = {
    "meta.json": "the prompt, the settings, the policy server, how the run ended, its numbers",
    "summary.txt": "the main numbers in a few lines",
    "steps.npz": "every control tick: t (robot s), wall (s), state / velocity / torque (n x 16: measured position "
                 "rad, speed rad/s, motor torque N*m), action (n x 16: the command sent), action_velocity (n x 16: "
                 "its speed feed-forward, 0 for the grippers), speed_limited (n: the speed limit cut the command), "
                 "chunk (n: number of the chunk being followed, -1 = none yet)",
    "chunks.npz": "every inference: t_obs (robot s of the observation), wall_sent, wall_answered, t_answered, "
                  "latency (s), used (1 = played, 0 = came too late, -1 = no answer before the run ended), "
                  "state (k x 16: the state sent), frame_id / image_t (k x 3: the camera frames sent, their robot "
                  "s; cameras in meta 'cameras' order), actions (k x n x 16, NaN where there was no answer), "
                  "n_actions (k)",
    "observations/": "<chunk>_<camera>.jpg: the images each inference got",
    "videos/<camera>.mp4": "each camera's whole stream during the run, at the camera rate",
    "videos/frames.npz": "<camera>_frame_id, <camera>_t: the camera frame and its robot s for each video frame "
                         "(a repeated frame_id = a frame the recorder missed, filled with the one before)",
}


def next_folder(root):
    """root/inference_<N> for the first N above every existing one (created)."""
    os.makedirs(root, exist_ok=True)
    taken = [int(m.group(1)) for m in (re.fullmatch(r"inference_(\d+)", d) for d in os.listdir(root)) if m]
    n = max(taken, default=0) + 1
    while True:
        path = os.path.join(root, f"inference_{n}")
        try:
            os.makedirs(path)
            return path, n
        except FileExistsError:
            n += 1


def measured(robot):
    """(position, speed, torque) of the 16 joints in the model's order. Speed and torque come from the robot's last
    state messages (pico_teleop.robot.RobotIO); NaN for a robot that does not have them."""
    low, grip = getattr(robot, "low_state", None), getattr(robot, "gripper_state", None)
    out = np.full((3, 16), np.nan)
    if low is not None and grip is not None:
        arm = [low.motor_state[i] for i in range(14)]
        grp = [grip.motor_state[g] for g in range(2)]
        for row, field in enumerate(("q", "dq", "tau_est")):
            out[row, ARM] = [getattr(m, field) for m in arm]
            out[row, GRIP] = [getattr(m, field) for m in grp]
    else:
        out[0, ARM] = robot.arm_q()
        out[0, GRIP] = robot.gripper_q()
    return out


def _json_safe(x):
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)


class _Videos(threading.Thread):
    """Takes every new camera frame (polling the camera client) into one mp4 per camera."""

    def __init__(self, cam, cameras, folder, t0, default_fps):
        super().__init__(name="inference_log_videos", daemon=True)
        self.cam, self.cameras, self.folder, self.t0, self.default_fps = cam, list(cameras), folder, t0, default_fps
        self.enc, self.last, self.prev, self.rows, self.fps = {}, {}, {}, {c: [] for c in cameras}, {}
        self.errors = []
        self._quit = threading.Event()

    def run(self):
        while not self._quit.wait(0.005):
            try:
                self.poll()
            except Exception as e:                                # never take the robot loop down with it
                self.errors.append(f"camera recording: {e}")
                return

    def poll(self):
        frames = self.cam.get_all(timeout=0)
        for name in self.cameras:
            if name not in frames:
                continue
            img, h = frames[name]
            fid = int(h["frame_id"])
            if name not in self.enc:
                os.makedirs(self.folder, exist_ok=True)
                self.fps[name] = camera_fps(h, self.default_fps)
                self.enc[name] = VideoEncoder(os.path.join(self.folder, f"{name}.mp4"), img.shape[1], img.shape[0],
                                              self.fps[name])
                self.last[name] = fid - 1
            if fid <= self.last[name]:
                continue
            missed = min(fid - self.last[name] - 1, MAX_FILL)
            if name in self.prev:
                for _ in range(missed):                          # keep frame k of the video at k / fps
                    self.enc[name].put(self.prev[name][0])
                    self.rows[name].append(self.prev[name][1])
            self.enc[name].put(img)
            row = (fid, h.get("tick", 0) / 1000.0 - self.t0)
            self.rows[name].append(row)
            self.prev[name], self.last[name] = (img, row), fid

    def finish(self):
        self._quit.set()
        if self.is_alive():
            self.join(5.0)
        frames = {}
        for name, enc in self.enc.items():
            try:
                enc.finish()
            except RuntimeError as e:
                self.errors.append(f"{name}.mp4: {e}")
            r = np.array(self.rows[name], dtype=float).reshape(-1, 2)
            frames[f"{name}_frame_id"], frames[f"{name}_t"] = r[:, 0].astype(np.int64), r[:, 1]
        if frames:
            np.savez_compressed(os.path.join(self.folder, "frames.npz"), **frames)
        return {name: {"frames": len(self.rows[name]), "fps": self.fps[name]} for name in self.enc}


class InferenceLog:
    """The record of one run. root: the inference_log folder; meta: what to put in meta.json (prompt, settings, ...);
    cam: the camera client (None = no videos); cameras: {observation key: camera name}; t0: the robot time (s) the run
    starts at."""

    def __init__(self, root, meta, cam, cameras, t0, default_fps=30.0):
        self.folder, self.number = next_folder(root)
        self.meta, self.cameras, self.t0 = dict(meta), dict(cameras), float(t0)
        self.meta.update(run_folder=os.path.basename(self.folder), started=datetime.datetime.now().isoformat(
            timespec="seconds"), robot_time_at_start=self.t0, cameras=self.cameras, state_names=STATE_NAMES)
        self.steps = {k: [] for k in ("t", "wall", "state", "velocity", "torque", "action", "action_velocity",
                                      "speed_limited", "chunk")}
        self.chunks = []
        self._w0 = None
        self._images = queue.Queue()
        self._image_errors = []
        self._writer = threading.Thread(target=self._write_images, name="inference_log_images", daemon=True)
        self._writer.start()
        self._videos = None
        if cam is not None:
            self._videos = _Videos(cam, self.cameras.values(), os.path.join(self.folder, "videos"), self.t0,
                                   default_fps)
            self._videos.start()
        self.closed = False

    # -- the runner calls these
    def step(self, t, wall, robot, q_cmd, dq_cmd, g_cmd, limited, chunk):
        if self._w0 is None:
            self._w0 = wall
        m = measured(robot)
        a, av = np.zeros(16), np.zeros(16)
        a[ARM], a[GRIP], av[ARM] = q_cmd, g_cmd, dq_cmd
        s = self.steps
        s["t"].append(t - self.t0); s["wall"].append(wall - self._w0)
        s["state"].append(m[0]); s["velocity"].append(m[1]); s["torque"].append(m[2])
        s["action"].append(a); s["action_velocity"].append(av)
        s["speed_limited"].append(bool(limited)); s["chunk"].append(int(chunk))

    def observation(self, obs, t_obs, wall, headers):
        """An observation sent to the policy (headers: {camera: frame header}). Returns its chunk number."""
        k = len(self.chunks)
        cams = list(self.cameras.items())
        self.chunks.append({"t_obs": t_obs - self.t0, "wall_sent": self._wall(wall), "wall_answered": np.nan,
                            "t_answered": np.nan, "used": -1, "state": np.asarray(obs["observation/state"], float),
                            "frame_id": [headers.get(c, {}).get("frame_id", -1) for _, c in cams],
                            "image_t": [headers.get(c, {}).get("tick", np.nan) / 1000.0 - self.t0 for _, c in cams],
                            "actions": None})
        for key, name in cams:
            self._images.put((os.path.join(self.folder, "observations", f"{k:04d}_{name}.jpg"), obs[key]))
        return k

    def answer(self, k, actions, t, wall, used):
        c = self.chunks[k]
        c.update(actions=np.asarray(actions, dtype=float), t_answered=t - self.t0, wall_answered=self._wall(wall),
                 used=1 if used else 0)

    def _wall(self, wall):
        if self._w0 is None:
            self._w0 = wall
        return wall - self._w0

    def _write_images(self):
        while True:
            item = self._images.get()
            if item is None:
                return
            path, img = item
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path, format="JPEG", quality=JPEG_QUALITY)
            except Exception as e:
                self._image_errors.append(f"{os.path.basename(path)}: {e}")

    # -- the end of the run
    def close(self, ended_by, stats=None):
        """Write everything. ended_by: 'time is up', 'stopped (Ctrl+C)', 'error: ...'. Returns the summary text."""
        if self.closed:
            return None
        self.closed = True
        videos = self._videos.finish() if self._videos is not None else {}
        self._images.put(None)
        self._writer.join(120.0)
        s = self.steps
        n = len(s["t"])
        steps = {k: np.array(v, dtype=float).reshape(n, 16) for k, v in s.items()
                 if k in ("state", "velocity", "torque", "action", "action_velocity")}
        steps.update(t=np.array(s["t"], dtype=float), wall=np.array(s["wall"], dtype=float),
                     speed_limited=np.array(s["speed_limited"], dtype=bool), chunk=np.array(s["chunk"], dtype=np.int64))
        np.savez_compressed(os.path.join(self.folder, "steps.npz"), **steps)
        chunks = self._chunk_arrays()
        np.savez_compressed(os.path.join(self.folder, "chunks.npz"), **chunks)
        numbers = self._numbers(steps, chunks, stats)
        errors = (self._videos.errors if self._videos is not None else []) + self._image_errors
        self.meta.update(ended=datetime.datetime.now().isoformat(timespec="seconds"), ended_by=ended_by,
                         numbers=numbers, videos=videos, errors=errors, files=FILES)
        with open(os.path.join(self.folder, "meta.json"), "w") as f:
            json.dump(_json_safe(self.meta), f, indent=2)
        text = self._summary(numbers, ended_by, errors)
        with open(os.path.join(self.folder, "summary.txt"), "w") as f:
            f.write(text + "\n")
        return text

    def _chunk_arrays(self):
        k = len(self.chunks)
        n = max([len(c["actions"]) for c in self.chunks if c["actions"] is not None], default=0)
        actions = np.full((k, n, 16), np.nan)
        for i, c in enumerate(self.chunks):
            if c["actions"] is not None:
                actions[i, :len(c["actions"])] = c["actions"]
        col = lambda key, dtype=float: np.array([c[key] for c in self.chunks], dtype=dtype)
        return {"t_obs": col("t_obs"), "wall_sent": col("wall_sent"), "wall_answered": col("wall_answered"),
                "t_answered": col("t_answered"), "latency": col("wall_answered") - col("wall_sent"),
                "used": col("used", np.int8), "state": col("state").reshape(k, 16),
                "frame_id": col("frame_id", np.int64).reshape(k, len(self.cameras)),
                "image_t": col("image_t").reshape(k, len(self.cameras)), "actions": actions,
                "n_actions": np.array([0 if c["actions"] is None else len(c["actions"]) for c in self.chunks])}

    @staticmethod
    def _numbers(steps, chunks, stats):
        t, lat = steps["t"], chunks["latency"][np.isfinite(chunks["latency"])]
        err = np.abs(steps["action"] - steps["state"]) if len(t) else np.zeros((0, 16))
        num = {"robot_seconds": float(t[-1]) if len(t) else 0.0,
               "wall_seconds": float(steps["wall"][-1]) if len(t) else 0.0,
               "ticks": int(len(t)),
               "inferences": int(len(chunks["used"])), "chunks_used": int((chunks["used"] == 1).sum()),
               "chunks_late": int((chunks["used"] == 0).sum()), "unanswered": int((chunks["used"] == -1).sum()),
               "latency_ms": {"mean": float(lat.mean() * 1e3), "p95": float(np.percentile(lat, 95) * 1e3),
                              "max": float(lat.max() * 1e3)} if len(lat) else None,
               "speed_limited_ticks": int(steps["speed_limited"].sum()),
               "follow_error_rad": {"arm_mean": float(err[:, ARM].mean()), "arm_max": float(err[:, ARM].max()),
                                    "gripper_mean": float(err[:, GRIP].mean())} if len(t) else None,
               "max_torque_nm": float(np.nanmax(np.abs(steps["torque"][:, ARM]))) if len(t) and
               np.isfinite(steps["torque"]).any() else None,
               "final_state": steps["state"][-1].tolist() if len(t) else None}
        if num["robot_seconds"] > 0 and num["wall_seconds"] > 0:
            num["sim_speed"] = num["robot_seconds"] / num["wall_seconds"]
        if stats:
            num["runner"] = stats
        return num

    def _summary(self, num, ended_by, errors):
        m = self.meta
        L = [f"{self.meta['run_folder']}: \"{m.get('prompt', '')}\"",
             f"  started {m['started']}, ended {m['ended']} - {ended_by}",
             f"  {num['robot_seconds']:.1f} s robot time, {num['wall_seconds']:.1f} s real"
             + (f" (sim at {num['sim_speed']:.2f}x real time)" if "sim_speed" in num else ""),
             f"  inferences: {num['inferences']} asked, {num['chunks_used']} used, {num['chunks_late']} too late, "
             f"{num['unanswered']} unanswered"]
        if num["latency_ms"]:
            lm = num["latency_ms"]
            L.append(f"  latency: mean {lm['mean']:.0f} ms, p95 {lm['p95']:.0f} ms, max {lm['max']:.0f} ms")
        if num["follow_error_rad"]:
            fe = num["follow_error_rad"]
            L.append(f"  robot vs command: arm mean {fe['arm_mean']:.3f} rad (max {fe['arm_max']:.3f}), "
                     f"grippers mean {fe['gripper_mean']:.3f} rad")
        if num["max_torque_nm"] is not None:
            L.append(f"  largest arm motor torque: {num['max_torque_nm']:.1f} N*m")
        if num["speed_limited_ticks"]:
            L.append(f"  speed limit cut the command on {num['speed_limited_ticks']} ticks")
        for name, v in (m.get("videos") or {}).items():
            L.append(f"  video {name}: {v['frames']} frames at {v['fps']} fps")
        for e in errors:
            L.append(f"  ERROR {e}")
        return "\n".join(L)
