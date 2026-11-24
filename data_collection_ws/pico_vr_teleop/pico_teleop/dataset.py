"""Record teleop episodes as a LeRobot v2.1 dataset, to train VLA models (LeRobot <= 0.3, openpi pi0, NVIDIA GR00T N1.x).

    ./tele_op.sh --data
        Task prompt: pick up the shoe and place it inside the cardboard box
        Dataset folder to add the episodes to (Enter = a new one): output/20261123_160512

LEFT MENU + RIGHT TRIGGER starts and stops the teleop as usual. While it runs, A (right controller) starts recording an
episode and A again stops it and saves it; B throws the episode being recorded away. Stopping the teleop while
recording also stops and saves the episode; Ctrl+C throws an episode still recording away. A
frame is recorded for every new set of camera images from the robot (30 per second of robot time), together with the
robot state and the command sent at that moment. The videos are encoded while recording (ffmpeg, a thread per camera)
and episodes are saved by a background thread, so the 100 Hz control loop never waits.

Dataset layout (LeRobot v2.1, plus meta/modality.json for GR00T):
    meta/info.json                 fps, features, totals
    meta/tasks.jsonl               {"task_index": 0, "task": "pick up the shoe ..."}     one line per distinct prompt
    meta/episodes.jsonl            {"episode_index": 0, "tasks": ["pick up the shoe ..."], "length": 412}
    meta/episodes_stats.jsonl      per episode and feature: min, max, mean, std, count
    meta/modality.json             GR00T: the arm / gripper / end-effector parts of state and action, the cameras
    data/chunk-000/episode_000000.parquet                                one row per frame
    videos/chunk-000/observation.images.<camera>/episode_000000.mp4      H.264, yuv420p, one per camera

One row:
    observation.state      [16] measured: left J1..J7, left gripper, right J1..J7, right gripper (rad)
    observation.eef_state  [14] measured gripper tips (forward kinematics) in the torso frame (x right, y forward,
                                z up): left x y z (m), left quaternion w x y z, then the same for the right
    action                 [16] commanded, same order as observation.state
    action.eef             [14] commanded gripper tips (forward kinematics of the command)
    action.base            [4]  base velocity vx, vy (m/s), wz (rad/s) and lift height target (m) (--mobile sim only)
    timestamp (= frame_index / fps), frame_index, episode_index, index (over the whole dataset), task_index
"""
import datetime
import fcntl
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid

import numpy as np

from pico_teleop import config as C

CODEBASE_VERSION = "v2.1"
CHUNKS_SIZE = 1000
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
TMP_DIR = ".recording"                 # videos being encoded (inside the dataset: same file system, so moved for free)
GROOT_CACHES = ("stats.json", "relative_stats.json")   # GR00T caches these and does not notice new episodes
IMAGE_STATS_EVERY = 5                  # every 5th frame (downsampled) goes into the image statistics ...
IMAGE_STATS_STEP = 4                   # ... every 4th pixel: 640x480 -> 160x120 (as LeRobot's auto_downsample)

SIDES = ("left", "right")
JOINT_NAMES = [f"{s}_{j}" for s in SIDES for j in [f"joint{k}" for k in range(1, 8)] + ["gripper"]]
EEF_NAMES = [f"{s}_{a}" for s in SIDES for a in ("x", "y", "z", "qw", "qx", "qy", "qz")]
BASE_NAMES = ["base_vx", "base_vy", "base_wz", "lift_height"]
LOWDIM = {"observation.state": JOINT_NAMES, "observation.eef_state": EEF_NAMES,
          "action": JOINT_NAMES, "action.eef": EEF_NAMES, "action.base": BASE_NAMES}
INDEX_COLUMNS = ("frame_index", "episode_index", "index", "task_index")


def video_key(camera):
    return f"observation.images.{camera}"


def make_features(cameras, height, width, fps):
    """info.json "features": every column of the parquet files, and the videos."""
    f = {key: {"dtype": "float32", "shape": [len(names)], "names": list(names)} for key, names in LOWDIM.items()}
    for cam in cameras:
        f[video_key(cam)] = {
            "dtype": "video", "shape": [height, width, 3], "names": ["height", "width", "channel"],
            "info": {"video.height": height, "video.width": width, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                     "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}}
    f["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    for k in INDEX_COLUMNS:
        f[k] = {"dtype": "int64", "shape": [1], "names": None}
    return f


def make_modality(cameras):
    """meta/modality.json for GR00T: names for the slices of state and action, the cameras and the task prompt."""
    def joints():
        return {"left_arm": {"start": 0, "end": 7}, "left_gripper": {"start": 7, "end": 8},
                "right_arm": {"start": 8, "end": 15}, "right_gripper": {"start": 15, "end": 16}}

    def eef(key):
        out = {}
        for k, side in enumerate(SIDES):
            out[f"{side}_eef_pos"] = {"start": 7 * k, "end": 7 * k + 3, "original_key": key}
            out[f"{side}_eef_quat"] = {"start": 7 * k + 3, "end": 7 * k + 7, "original_key": key,
                                       "rotation_type": "quaternion"}
        return out

    return {
        "state": {**joints(), **eef("observation.eef_state")},
        "action": {**joints(), **eef("action.eef"),
                   "base_velocity": {"start": 0, "end": 3, "original_key": "action.base"},
                   "lift_height": {"start": 3, "end": 4, "original_key": "action.base"}},
        "video": {cam: {"original_key": video_key(cam)} for cam in cameras},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def quat_wxyz(R):
    """Unit quaternion [w, x, y, z] of a rotation matrix."""
    m = np.asarray(R, dtype=float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def eef_vector(kin, q14, prev=None):
    """[left xyz, left quat wxyz, right xyz, right quat wxyz] of the gripper tips for 14 arm joints. The quaternion
    sign follows `prev` (the previous frame's vector) so it does not flip within an episode; the first has w >= 0."""
    q14 = np.asarray(q14, dtype=float)
    out = []
    for k, side in enumerate(SIDES):
        p, R = kin.fk(side, q14[7 * k:7 * k + 7])
        quat = quat_wxyz(R)
        ref = None if prev is None else prev[7 * k + 3:7 * k + 7]
        if (ref is None and quat[0] < 0) or (ref is not None and np.dot(quat, ref) < 0):
            quat = -quat
        out += [*p, *quat]
    return np.array(out)


def _feature_stats(a):
    """LeRobot's per-episode statistics of one low-dimensional column: (n,) or (n, d) -> lists of length 1 or d."""
    a = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(), "std": a.std(0).tolist(),
            "count": [len(a)]}


def _image_stats(samples):
    """LeRobot's per-episode image statistics: per channel over sampled, downsampled frames, in 0..1, shape (3, 1, 1)."""
    a = np.stack(samples).astype(np.float64) / 255.0               # (n, h, w, 3)
    per = {"min": a.min((0, 1, 2)), "max": a.max((0, 1, 2)), "mean": a.mean((0, 1, 2)), "std": a.std((0, 1, 2))}
    return {**{k: [[[float(x)]] for x in v] for k, v in per.items()}, "count": [len(samples)]}


def _n(count, word):
    """'1 episode', '2 episodes'."""
    return f"{count} {word}{'' if count == 1 else 's'}"


def _write_json(path, data, indent=4):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=indent)
    os.replace(tmp, path)


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def _append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def write_parquet(path, columns, features):
    """One episode's columns as a parquet file, with the Hugging Face `datasets` schema LeRobot writes."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    types = {"float32": pa.float32(), "float64": pa.float64(), "int64": pa.int64()}
    arrays, fields, hf = [], [], {}
    for key, ft in features.items():
        if ft["dtype"] == "video":
            continue
        t = types[ft["dtype"]]
        values = np.asarray(columns[key])
        if ft["shape"] == [1]:
            arr = pa.array(values.reshape(-1), type=t)
            hf[key] = {"dtype": ft["dtype"], "_type": "Value"}
        else:
            arr = pa.FixedSizeListArray.from_arrays(pa.array(values.reshape(-1), type=t), ft["shape"][0])
            hf[key] = {"feature": {"dtype": ft["dtype"], "_type": "Value"}, "length": ft["shape"][0],
                       "_type": "Sequence"}
        arrays.append(arr)
        fields.append(pa.field(key, arr.type))
    schema = pa.schema(fields, metadata={"huggingface": json.dumps({"info": {"features": hf}})})
    tmp = f"{path}.tmp"
    pq.write_table(pa.Table.from_arrays(arrays, schema=schema), tmp)
    os.replace(tmp, path)


class VideoEncoder:
    """Streams RGB frames into ffmpeg (H.264 mp4) from a background thread, so the caller never waits for it."""

    def __init__(self, path, width, height, fps):
        self.path, self.frames = path, 0
        self._cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                     "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
                     "-an", "-c:v", C.VIDEO_CODEC, "-preset", C.VIDEO_PRESET, "-crf", str(C.VIDEO_CRF),
                     "-g", str(C.VIDEO_GOP), "-bf", "0",       # no B-frames: frame k is at exactly k / fps from 0
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", path]
        self._q, self._aborted, self.error = queue.Queue(), False, None
        self._thread = threading.Thread(target=self._run, name="video_encoder", daemon=True)
        self._thread.start()

    def put(self, rgb):
        self._q.put(rgb)
        self.frames += 1

    def _run(self):
        log = f"{self.path}.log"
        try:
            with open(log, "wb") as err:
                # own session: Ctrl+C in the terminal must not kill an encoder that is still finishing a saved episode
                proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err,
                                        start_new_session=True)
                broken = False
                try:
                    while True:
                        img = self._q.get()
                        if img is None or self._aborted:
                            break
                        if broken:
                            continue                       # keep emptying the queue: frames must not pile up
                        try:
                            proc.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
                        except (BrokenPipeError, OSError):
                            broken = True                  # ffmpeg died: its exit code and log tell why
                finally:
                    if self._aborted:
                        proc.kill()
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    code = proc.wait()
            if code != 0 and not self._aborted:
                with open(log, errors="replace") as f:
                    self.error = f"ffmpeg failed ({code}): {f.read().strip()[-500:]}"
        except OSError as e:                               # e.g. ffmpeg not installed
            self.error = f"cannot run ffmpeg: {e}"
        finally:
            if os.path.exists(log) and self.error is None:
                os.remove(log)

    def finish(self, timeout=120.0):
        """Wait until every frame is encoded; raises RuntimeError if ffmpeg failed."""
        self._q.put(None)
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise RuntimeError(f"ffmpeg did not finish {self.path} within {timeout:g} s")
        if self.error:
            raise RuntimeError(self.error)

    def abort(self):
        """Stop encoding and delete the file."""
        self._aborted = True
        self._q.put(None)
        self._thread.join(10.0)
        for p in (self.path, f"{self.path}.log"):
            if os.path.exists(p):
                os.remove(p)


class Episode:
    """The frames of one episode while it records: low-dimensional columns in memory, images straight to ffmpeg."""

    def __init__(self, task, cameras, height, width, fps, tmp_dir):
        self.task, self.fps, self.cameras = task, fps, tuple(cameras)
        self.columns = {key: [] for key in LOWDIM}
        tag = uuid.uuid4().hex[:8]
        self.videos = {cam: VideoEncoder(os.path.join(tmp_dir, f"{tag}_{cam}.mp4"), width, height, fps)
                       for cam in self.cameras}
        self.image_samples = {cam: [] for cam in self.cameras}
        self.dropped = 0                                   # camera frame sets that never arrived (frame_id gaps)

    def __len__(self):
        return len(self.columns["action"])

    @property
    def seconds(self):
        return len(self) / self.fps

    def add(self, row, images):
        """row: {column: values} for every LOWDIM column; images: {camera: RGB uint8 array (height x width x 3)}."""
        k = len(self)
        for key in LOWDIM:
            self.columns[key].append(np.asarray(row[key], dtype=np.float32))
        for cam in self.cameras:
            self.videos[cam].put(images[cam])
            if k % IMAGE_STATS_EVERY == 0:
                self.image_samples[cam].append(np.ascontiguousarray(images[cam][::IMAGE_STATS_STEP, ::IMAGE_STATS_STEP]))

    def abort(self):
        for v in self.videos.values():
            v.abort()


class DatasetError(Exception):
    pass


class DatasetWriter:
    """A LeRobot v2.1 dataset on disk that episodes are added to: a new one, or one this module made before.

    Files are written so an interrupted save never leaves a broken dataset: the parquet file and the videos first,
    then the meta files, info.json last. Only what info.json counts is part of the dataset."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.meta = os.path.join(self.root, "meta")
        self.info, self.tasks, self._lock_file = None, {}, None
        self._created = False                          # prepare() made it now (removed again if nothing is saved)
        if os.path.exists(os.path.join(self.meta, "info.json")):
            with open(os.path.join(self.meta, "info.json")) as f:
                self.info = json.load(f)
            self._repair()
            self.tasks = {row["task"]: row["task_index"] for row in _read_jsonl(os.path.join(self.meta, "tasks.jsonl"))}

    @staticmethod
    def is_dataset(root):
        return os.path.isfile(os.path.join(root, "meta", "info.json"))

    @property
    def exists(self):
        return self.info is not None

    @property
    def total_episodes(self):
        return 0 if self.info is None else int(self.info["total_episodes"])

    @property
    def total_frames(self):
        return 0 if self.info is None else int(self.info["total_frames"])

    @property
    def tmp_dir(self):
        return os.path.join(self.root, TMP_DIR)

    def describe(self):
        if self.info is None:
            return "new dataset"
        fps = self.info["fps"]
        minutes = self.total_frames / fps / 60
        return (f"{_n(self.total_episodes, 'episode')}, {self.total_frames} frames ({minutes:.1f} min at {fps} fps), "
                f"{len(self.tasks)} task(s)")

    def _repair(self):
        """Drop meta lines of an episode whose save was interrupted (info.json did not count it yet)."""
        n = self.total_episodes
        for name in ("episodes.jsonl", "episodes_stats.jsonl"):
            path = os.path.join(self.meta, name)
            rows = _read_jsonl(path)
            keep = [r for r in rows if r["episode_index"] < n]
            if len(keep) != len(rows):
                _write_jsonl(path, keep)

    def lock(self):
        """Hold this dataset for this process: two teleops writing the same dataset would mix up the episodes."""
        os.makedirs(self.root, exist_ok=True)
        self._lock_file = open(os.path.join(self.root, ".lock"), "w")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock_file.close()
            self._lock_file = None
            raise DatasetError(f"{self.root} is being recorded to by another teleop")

    def prepare(self, cameras, height, width, fps, robot_type=C.ROBOT_TYPE):
        """Create the dataset, or check that the existing one has the same cameras, image size, fps and columns."""
        features = make_features(cameras, height, width, fps)
        if self.info is None:
            os.makedirs(self.meta, exist_ok=True)
            self._created = True
            self.info = {"codebase_version": CODEBASE_VERSION, "robot_type": robot_type, "total_episodes": 0,
                         "total_frames": 0, "total_tasks": 0, "total_videos": 0, "total_chunks": 0,
                         "chunks_size": CHUNKS_SIZE, "fps": fps, "splits": {}, "data_path": DATA_PATH,
                         "video_path": VIDEO_PATH, "features": features}
            for name in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
                open(os.path.join(self.meta, name), "a").close()
            _write_json(os.path.join(self.meta, "modality.json"), make_modality(cameras))
            _write_json(os.path.join(self.meta, "info.json"), self.info)
        else:
            problems = []
            if self.info.get("codebase_version") != CODEBASE_VERSION:
                problems.append(f"format {self.info.get('codebase_version')} (not {CODEBASE_VERSION})")
            if self.info.get("fps") != fps:
                problems.append(f"{self.info.get('fps')} fps (the cameras now give {fps})")
            old = {k: (v["dtype"], tuple(v["shape"])) for k, v in self.info.get("features", {}).items()}
            new = {k: (v["dtype"], tuple(v["shape"])) for k, v in features.items()}
            if old != new:
                diff = sorted(set(old.items()) ^ set(new.items()), key=str)
                problems.append("other columns or cameras: " + ", ".join(f"{k} {d} {s}" for k, (d, s) in diff[:6]))
            if problems:
                raise DatasetError(f"cannot add episodes to {self.root}: it has " + "; ".join(problems) +
                                   ". Record into a new dataset instead.")
        shutil.rmtree(self.tmp_dir, ignore_errors=True)            # leftovers of an interrupted recording
        os.makedirs(self.tmp_dir, exist_ok=True)

    def save_episode(self, ep):
        """Add a finished episode (waits for its videos). Returns its episode_index."""
        n = len(ep)
        if n == 0:
            raise DatasetError("the episode has no frames")
        info, features = self.info, self.info["features"]
        ep_index, start = self.total_episodes, self.total_frames
        chunk = ep_index // CHUNKS_SIZE
        task_index = self.tasks.get(ep.task)
        new_task = task_index is None
        if new_task:
            task_index = max(self.tasks.values(), default=-1) + 1
        cols = {key: np.stack(v) for key, v in ep.columns.items()}
        cols["timestamp"] = (np.arange(n) / info["fps"]).astype(np.float32)
        cols["frame_index"] = np.arange(n, dtype=np.int64)
        cols["episode_index"] = np.full(n, ep_index, dtype=np.int64)
        cols["index"] = np.arange(start, start + n, dtype=np.int64)
        cols["task_index"] = np.full(n, task_index, dtype=np.int64)

        for cam, enc in ep.videos.items():                         # 1. videos
            enc.finish()
            if enc.frames != n:
                raise DatasetError(f"{cam}: {enc.frames} video frames for {n} rows")
            dst = os.path.join(self.root, VIDEO_PATH.format(episode_chunk=chunk, video_key=video_key(cam),
                                                            episode_index=ep_index))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.replace(enc.path, dst)
        path = os.path.join(self.root, DATA_PATH.format(episode_chunk=chunk, episode_index=ep_index))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_parquet(path, cols, features)                        # 2. the frames

        stats = {key: _feature_stats(cols[key]) for key in (*LOWDIM, "timestamp", *INDEX_COLUMNS)}
        for cam, samples in ep.image_samples.items():
            stats[video_key(cam)] = _image_stats(samples)
        if new_task:                                               # 3. meta, info.json last
            _append_jsonl(os.path.join(self.meta, "tasks.jsonl"), {"task_index": task_index, "task": ep.task})
            self.tasks[ep.task] = task_index
        _append_jsonl(os.path.join(self.meta, "episodes.jsonl"),
                      {"episode_index": ep_index, "tasks": [ep.task], "length": n})
        _append_jsonl(os.path.join(self.meta, "episodes_stats.jsonl"), {"episode_index": ep_index, "stats": stats})
        info.update(total_episodes=ep_index + 1, total_frames=start + n, total_tasks=len(self.tasks),
                    total_videos=int(info["total_videos"]) + len(ep.videos),
                    total_chunks=max(int(info["total_chunks"]), chunk + 1), splits={"train": f"0:{ep_index + 1}"})
        _write_json(os.path.join(self.meta, "info.json"), info)
        for name in GROOT_CACHES:                                  # recomputed by GR00T on its next run
            p = os.path.join(self.meta, name)
            if os.path.exists(p):
                os.remove(p)
        return ep_index

    def close(self):
        """Release the dataset. One made by this writer that got no episode is removed again (only its own files)."""
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None
            try:
                os.remove(os.path.join(self.root, ".lock"))
            except OSError:
                pass
        if os.path.isdir(self.tmp_dir) and not os.listdir(self.tmp_dir):
            os.rmdir(self.tmp_dir)
        if self._created and self.total_episodes == 0:
            for name in ("info.json", "modality.json", "tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
                p = os.path.join(self.meta, name)
                if os.path.exists(p):
                    os.remove(p)
            for d in ("data", "videos"):                   # the folder was empty before: only a failed save's files
                shutil.rmtree(os.path.join(self.root, d), ignore_errors=True)
            for d in (self.meta, self.root):
                try:
                    os.rmdir(d)                            # only if nothing else is in it
                except OSError:
                    pass
            self.info, self._created = None, False


def default_dataset_folder(root=C.DATA_ROOT):
    return os.path.join(root, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))


def camera_fps(header, default):
    """The camera rate from a frame header: frame_id = floor(robot time * fps) and tick = robot time in ms."""
    if header.get("tick", 0) < 2000:
        return default
    est = header["frame_id"] * 1000.0 / header["tick"]
    return int(round(est)) if abs(est - round(est)) < 0.05 * est else default


class DataCollector:
    """Turns teleop runs into dataset episodes. Call tick() every control tick, after the command was sent.

    cam: a robot_sdk.camera.CameraClient (or a stand-in with .cameras and .get_all(timeout)); kin: ArmKinematics."""

    STALL_S = 1.0                                          # warn when no camera images came for this long

    def __init__(self, dataset, task, cam, kin, fps, height, width, record_button=C.DATA_RECORD_BUTTON,
                 discard_button=C.DATA_DISCARD_BUTTON, min_seconds=C.DATA_MIN_EPISODE_S):
        self.dataset, self.task, self.cam, self.kin = dataset, task, cam, kin
        self.fps, self.height, self.width = fps, height, width
        self.cameras = tuple(cam.cameras)
        self.record_button, self.discard_button, self.min_seconds = record_button, discard_button, min_seconds
        self.episode, self.saved = None, 0
        self._index = None                               # number of the episode being recorded
        self._stops = None
        self._down = {}                                  # button -> held at the last tick (press = rising edge)
        self._last_fid, self._last_frame_t, self._stalled = -1, None, False
        self._eef_prev = {}
        self._in_flight, self._count_lock = 0, threading.Lock()
        self._messages, self._jobs = queue.Queue(), queue.Queue()
        self._saver = threading.Thread(target=self._save_worker, name="episode_saver", daemon=True)
        self._saver.start()

    # ---- what the operator sees --------------------------------------------------------------------------------------
    @property
    def next_index(self):
        with self._count_lock:
            return self.dataset.total_episodes + self._in_flight

    @property
    def saving(self):
        """True while finished episodes are still being saved."""
        with self._count_lock:
            return self._in_flight > 0

    @property
    def recording(self):
        return self.episode is not None

    def status(self):
        if self.episode is not None:
            return f"REC episode {self._index} {self.episode.seconds:5.1f} s ({self.record_button} = stop)"
        with self._count_lock:
            saving = " (saving)" if self._in_flight else ""
        return (f"not recording ({self.record_button} = start) | "
                f"dataset: {_n(self.dataset.total_episodes, 'episode')}{saving}")

    # ---- every control tick ------------------------------------------------------------------------------------------
    def _pressed(self, frame, button):
        """True once per press of `button` (its rising edge)."""
        down = bool(frame is not None and frame.buttons.get(button, False))
        was, self._down[button] = self._down.get(button, False), down
        return down and not was

    def tick(self, now, frame, teleop, q, grip, robot):
        """Start / record / stop / discard episodes. Returns messages for the terminal."""
        msgs = self._drain()
        if self._stops is None:
            self._stops = teleop.stop_count
        if self.episode is not None:
            self._record(now, teleop, q, grip, robot, msgs)
        record, discard = self._pressed(frame, self.record_button), self._pressed(frame, self.discard_button)
        if record and self.episode is None:
            if teleop.state == "active":
                msgs.append(self._start(now))
            else:
                combo = " + ".join(b.replace("_", " ").upper() for b in teleop.combo.buttons)
                msgs.append(f"not recording: start the teleop first ({combo}), then press {self.record_button}")
        elif record:
            msgs.append(self._finish())
        elif discard and self.episode is not None:
            msgs.append(self._discard(f"DISCARDED ({self.discard_button} pressed)"))
        if teleop.stop_count != self._stops:                   # the combo stopped the teleop while recording
            self._stops = teleop.stop_count
            if self.episode is not None:
                msgs.append(self._finish(why=" (the teleop was stopped)"))
        return msgs

    def _start(self, now):
        self._index = self.next_index
        self.episode = Episode(self.task, self.cameras, self.height, self.width, self.fps, self.dataset.tmp_dir)
        frames = self.cam.get_all(timeout=0)                   # record only image sets captured from now on
        self._last_fid = max((h["frame_id"] for _, h in frames.values()), default=-1)
        self._last_frame_t, self._stalled, self._eef_prev = now, False, {}
        return (f"START RECORDING episode {self._index}: \"{self.task}\"   "
                f"({self.record_button} = stop and save, {self.discard_button} = discard)")

    def _record(self, now, teleop, q, grip, robot, msgs):
        frames = self.cam.get_all(timeout=0)
        if len(frames) == len(self.cameras):
            fid = min(h["frame_id"] for _, h in frames.values())   # the newest set every camera has sent
            if fid > self._last_fid:
                if len(self.episode) and fid > self._last_fid + 1:
                    self.episode.dropped += fid - self._last_fid - 1
                self._last_fid, self._last_frame_t, self._stalled = fid, now, False
                self.episode.add(self._row(teleop, q, grip, robot), {c: frames[c][0] for c in self.cameras})
                return
        if not self._stalled and now - self._last_frame_t > self.STALL_S:
            self._stalled = True
            msgs.append(f"WARNING: no camera images for {self.STALL_S:g} s - nothing is recorded meanwhile "
                        "(is the sim still running?)")

    def _row(self, teleop, q, grip, robot):
        qm, gm = np.asarray(robot.arm_q(), dtype=float), np.asarray(robot.gripper_q(), dtype=float)
        q, grip = np.asarray(q, dtype=float), np.asarray(grip, dtype=float)
        joint = lambda a, g: np.concatenate([a[0:7], g[0:1], a[7:14], g[1:2]])
        self._eef_prev["state"] = eef_vector(self.kin, qm, self._eef_prev.get("state"))
        self._eef_prev["action"] = eef_vector(self.kin, q, self._eef_prev.get("action"))
        height = teleop.lift_target
        if height is None:
            height = robot.base_height() if hasattr(robot, "base_height") else None
        return {"observation.state": joint(qm, gm), "observation.eef_state": self._eef_prev["state"],
                "action": joint(q, grip), "action.eef": self._eef_prev["action"],
                "action.base": [*teleop.base_cmd, 0.0 if height is None else height]}

    def _discard(self, why):
        ep, self.episode = self.episode, None
        ep.abort()
        return (f"episode {self._index} {why}: {ep.seconds:.1f} s thrown away - press {self.record_button} "
                f"to record episode {self._index} again")

    def _finish(self, why=""):
        ep, self.episode = self.episode, None
        if ep.seconds < self.min_seconds:
            ep.abort()
            return (f"STOP RECORDING episode {self._index}{why}: too short ({ep.seconds:.1f} s < "
                    f"{self.min_seconds:g} s) - not saved")
        with self._count_lock:
            self._in_flight += 1
        self._jobs.put(ep)
        return f"STOP RECORDING episode {self._index}{why}: {len(ep)} frames ({ep.seconds:.1f} s) - saving ..."

    # ---- background saving -------------------------------------------------------------------------------------------
    def _save_worker(self):
        while True:
            ep = self._jobs.get()
            if ep is None:
                return
            try:
                idx = self.dataset.save_episode(ep)
                self.saved += 1
                note = f", {ep.dropped} camera frame(s) missed" if ep.dropped else ""
                where = os.path.relpath(self.dataset.root)
                where = self.dataset.root if where.startswith("..") else where
                msg = (f"episode {idx} saved: {len(ep)} frames ({ep.seconds:.1f} s){note} - "
                       f"the dataset has {_n(self.dataset.total_episodes, 'episode')} ({where})")
            except Exception as e:                             # keep recording; this episode is lost
                ep.abort()
                msg = f"ERROR: the episode could not be saved: {e}"
            with self._count_lock:
                self._in_flight -= 1
            self._messages.put(msg)

    def _drain(self):
        out = []
        while True:
            try:
                out.append(self._messages.get_nowait())
            except queue.Empty:
                return out

    def close(self):
        """Discard an unfinished episode, wait for the saves. Returns the messages for the terminal."""
        msgs = []
        if self.episode is not None:
            ep, self.episode = self.episode, None
            ep.abort()
            msgs.append(f"episode {self._index} was still recording at Ctrl+C - discarded ({ep.seconds:.1f} s; "
                        f"stop a recording with {self.record_button} to save it)")
        self._jobs.put(None)
        self._saver.join()
        msgs += self._drain()
        self.dataset.close()
        return msgs
