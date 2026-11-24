"""Dataset recording (--data): LeRobot v2.1 episodes from simulated teleop sessions. Made-up PICO frames, a robot that
reaches every command at once, and a fake camera stream (small images, 30 fps of session time); ffmpeg is real."""
import json
import math
import os
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop import dataset as D
from pico_teleop.cli import ask_task_and_dataset
from pico_teleop.frames import quat_to_mat
from pico_teleop.kinematics import ArmKinematics
from pico_teleop.teleop import Teleop
from pico_teleop.xr import BUTTONS, XrFrame

DT = 1.0 / C.RATE
FPS = 30
H, W = 48, 64
CAMS = ("umi_head_cam", "left_hand_cam", "right_hand_cam")
INIT = np.array(C.INIT_POSE)
OPEN = rc.GRIPPER_OPEN
LEFT_HAND, RIGHT_HAND = np.array([-0.2, 1.0, -0.3]), np.array([0.2, 1.0, -0.3])
TASK = "pick up the shoe and place it inside the cardboard box"


@pytest.fixture(scope="module")
def kin():
    return ArmKinematics()


class EchoRobot:
    def __init__(self):
        self.q, self.g = list(INIT), [OPEN, OPEN]

    def send(self, q, dq, grip):
        self.q, self.g = list(q), list(grip)

    def arm_q(self):
        return self.q

    def gripper_q(self):
        return self.g

    def base_height(self):
        return 0.42


class FakeCameras:
    """The camera stream: a new set of images every 1/FPS s of session time, frame_id = floor(t * FPS). Each image
    is filled with its frame_id (mod 256), so a decoded video frame tells which set it was."""

    def __init__(self, drop=()):
        self.cameras, self.now, self.drop = CAMS, 0.0, set(drop)
        self._sent = {}

    def get_all(self, timeout=None):
        fid = int(self.now * FPS + 1e-9)
        if fid not in self.drop:
            for c in self.cameras:
                if self._sent.get(c, (None,))[0] != fid:
                    img = np.full((H, W, 3), fid % 256, dtype=np.uint8)
                    self._sent[c] = (fid, (img, {"frame_id": fid, "tick": int(self.now * 1000)}))
        return {c: v[1] for c, v in self._sent.items()}


def frame(stamp, left, right, combo=False, press=()):
    b = {k: False for k in BUTTONS}
    b["left_menu"] = b["right_trigger"] = combo
    for name in press:
        b[name] = True
    return XrFrame(stamp, [0, 1.6, 0, 0, 0, 0, 1], list(left) + [0, 0, 0, 1], list(right) + [0, 0, 0, 1],
                   0.0, 1.0 if combo else 0.0, b)


class Session:
    """A teleop + DataCollector driven tick by tick, as run_loop does."""

    def __init__(self, kin, writer, task=TASK, drop=()):
        self.cam = FakeCameras(drop)
        writer.prepare(CAMS, H, W, FPS)
        self.writer = writer
        self.t = Teleop(kin, INIT, [OPEN, OPEN], now=0.0)
        self.robot = EchoRobot()
        self.col = D.DataCollector(writer, task, self.cam, kin, FPS, H, W)
        self.now, self.stamp, self.msgs = 0.0, 0, []
        self.hand = LEFT_HAND.copy()

    def tick(self, f):
        self.now += DT
        self.cam.now = self.now
        q, dq, g = self.t.step(self.now, f)
        self.robot.send(q, dq, g)
        self.msgs += self.col.tick(self.now, f, self.t, q, g, self.robot)

    def pico(self, combo=False, press=()):
        self.stamp += 1
        self.tick(frame(self.stamp, self.hand, RIGHT_HAND, combo=combo, press=press))

    def hold(self):
        """The PICO sends nothing new (its reader keeps returning the last frame)."""
        self.tick(frame(self.stamp, self.hand, RIGHT_HAND))

    def to_ready(self):
        """Until the combo can start the teleop: at the start pose with the PICO connected (or paused)."""
        while self.t.state not in ("ready", "paused"):
            self.pico() if self.now > C.INIT_MOVE_MIN_TIME else self.tick(None)

    def teleop_on(self):
        if self.t.state != "active":
            self.to_ready()
            self.pico(combo=True)
            self.pico()                                            # let go of the combo
        assert self.t.state == "active"

    def episode(self, seconds=2.0, end="A"):
        """Teleop on, A (start recording), move the left hand 10 cm forward and back for `seconds`, then end the
        recording: "A" (stop and save), "B" (discard), "combo" (stop the teleop), None (still recording)."""
        self.teleop_on()
        self.pico(press=["A"])
        n = int(seconds / DT)
        for k in range(n):
            self.hand = LEFT_HAND + np.array([0, 0, -0.1]) * math.sin(math.pi * k / n)
            self.pico()
        if end == "combo":
            self.pico(combo=True)
        elif end in ("A", "B"):
            self.pico(press=[end])
        self.pico()                                                # let go of the button

    def wait_saved(self):
        """Let the background saver finish (the control loop would keep ticking meanwhile)."""
        for _ in range(3000):
            if not self.col.saving:
                break
            self.hold()
            time.sleep(0.001)
        self.msgs += self.col._drain()

    def close(self):
        self.msgs += self.col.close()


def meta(root, name):
    p = os.path.join(root, "meta", name)
    if name.endswith(".jsonl"):
        with open(p) as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(p) as f:
        return json.load(f)


def read_parquet(path):
    """(table, {column: numpy array}) without pandas."""
    t = pq.read_table(path)
    return t, {name: np.array(t.column(name).to_pylist()) for name in t.column_names}


def video_frames(path):
    """The decoded frames of an mp4 (gray value of each), via ffmpeg."""
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3)[:, H // 2, W // 2, 0].astype(int)


def video_pts(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v",
                          "-show_entries", "frame=best_effort_timestamp_time",
                          "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout
    return [float(x) for x in out.split()]


# ---- small pieces ----------------------------------------------------------------------------------------------------
def test_quaternions_are_wxyz_and_round_trip():
    rng = np.random.default_rng(0)
    for q in list(rng.normal(size=(200, 4))) + [np.array([0.0, 1, 0, 0]), np.array([0.0, 0, 1, 1e-9])]:
        q = q / np.linalg.norm(q)                                  # [x, y, z, w] for frames.quat_to_mat
        wxyz = D.quat_wxyz(quat_to_mat(q))
        assert abs(np.dot(wxyz, [q[3], q[0], q[1], q[2]])) == pytest.approx(1.0, abs=1e-9)


def test_end_effector_vector_matches_forward_kinematics_and_keeps_the_quaternion_sign(kin):
    v = D.eef_vector(kin, INIT)
    p, R = kin.fk("right", INIT[7:])
    assert v[7:10] == pytest.approx(p)
    assert quat_to_mat([*v[11:14], v[10]]) == pytest.approx(R, abs=1e-9)
    assert v[3] >= 0 and v[10] >= 0
    flipped = v.copy()
    flipped[3:7] *= -1
    assert np.dot(D.eef_vector(kin, INIT, prev=flipped)[3:7], flipped[3:7]) > 0


def test_features_and_modality_describe_the_same_columns():
    f = D.make_features(CAMS, H, W, FPS)
    m = D.make_modality(CAMS)
    for part, default in (("state", "observation.state"), ("action", "action")):
        for name, s in m[part].items():
            key = s.get("original_key", default)
            assert 0 <= s["start"] < s["end"] <= f[key]["shape"][0], (part, name)
    assert {v["original_key"] for v in m["video"].values()} == {f"observation.images.{c}" for c in CAMS}
    assert f["observation.state"]["names"][7] == "left_gripper" and f["action"]["names"][15] == "right_gripper"


# ---- recording sessions ----------------------------------------------------------------------------------------------
def test_an_episode_is_saved_as_lerobot_v21(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=2.0)
    s.wait_saved()
    s.close()
    assert [m.split(":")[0] for m in s.msgs] == ["START RECORDING episode 0", "STOP RECORDING episode 0",
                                                  "episode 0 saved"], s.msgs
    assert s.t.state == "active"                                   # A only records: the teleop keeps running
    info = meta(root, "info.json")
    n = info["total_frames"]
    assert info["codebase_version"] == "v2.1" and info["fps"] == FPS
    assert info["total_episodes"] == 1 and info["total_tasks"] == 1 and info["total_videos"] == 3
    assert info["splits"] == {"train": "0:1"}
    assert 2.0 * FPS - 2 <= n <= 2.0 * FPS + 2                    # 2 s at 30 fps
    assert meta(root, "tasks.jsonl") == [{"task_index": 0, "task": TASK}]
    assert meta(root, "episodes.jsonl") == [{"episode_index": 0, "tasks": [TASK], "length": n}]
    assert meta(root, "modality.json") == D.make_modality(CAMS)

    t, df = read_parquet(os.path.join(root, "data/chunk-000/episode_000000.parquet"))
    hf = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]
    assert hf["observation.state"] == {"feature": {"dtype": "float32", "_type": "Value"}, "length": 16,
                                       "_type": "Sequence"}
    assert hf["timestamp"] == {"dtype": "float32", "_type": "Value"}
    assert t.column_names == [k for k, v in info["features"].items() if v["dtype"] != "video"]
    assert df["timestamp"] == pytest.approx(np.arange(n) / FPS, abs=1e-6)
    assert df["index"].tolist() == list(range(n)) and df["frame_index"].tolist() == list(range(n))
    assert set(df["episode_index"]) == {0} and set(df["task_index"]) == {0}
    state, action = np.stack(df["observation.state"]), np.stack(df["action"])
    assert state.shape == (n, 16) and action.shape == (n, 16)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    assert state[0] == pytest.approx(action[0], abs=1e-6)           # the echo robot is where it was commanded
    left_fwd = np.stack(df["action.eef"])[:, 1]                     # torso y = forward: the left gripper went 10 cm
    assert left_fwd.max() - left_fwd[0] > 0.05 and abs(left_fwd[-1] - left_fwd[0]) < 0.02   # forward and back
    assert np.stack(df["action.base"])[:, 3] == pytest.approx(0.42)   # lift height: the measured one

    for cam in CAMS:
        mp4 = os.path.join(root, f"videos/chunk-000/observation.images.{cam}/episode_000000.mp4")
        gray = video_frames(mp4)
        assert len(gray) == n
        assert np.all(np.diff(gray) >= 0) and gray[-1] - gray[0] == pytest.approx(n - 1, abs=3)   # consecutive sets
        assert video_pts(mp4) == pytest.approx(np.arange(n) / FPS, abs=1e-3)   # frame k at k / fps
    assert not os.path.exists(os.path.join(root, D.TMP_DIR)) and not os.path.exists(os.path.join(root, ".lock"))

    st = meta(root, "episodes_stats.jsonl")[0]["stats"]
    assert st["observation.state"]["count"] == [n] and len(st["observation.state"]["mean"]) == 16
    assert st["timestamp"]["max"] == pytest.approx([(n - 1) / FPS], abs=1e-5)
    img = st[f"observation.images.{CAMS[0]}"]
    assert np.array(img["mean"]).shape == (3, 1, 1) and 0.0 <= img["min"][0][0][0] <= img["max"][0][0][0] <= 1.0


def test_adding_to_an_existing_dataset_continues_its_episodes_with_the_new_task(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5)
    s.wait_saved()
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    first = meta(root, "info.json")["total_frames"]

    other = "put the shoe back on the table"
    s = Session(kin, D.DatasetWriter(root), task=other)         # a later run: ./tele_op.sh --data, same folder
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    info = meta(root, "info.json")
    assert info["total_episodes"] == 3 and info["total_tasks"] == 2 and info["total_videos"] == 9
    assert info["splits"] == {"train": "0:3"}
    assert meta(root, "tasks.jsonl") == [{"task_index": 0, "task": TASK}, {"task_index": 1, "task": other}]
    eps = meta(root, "episodes.jsonl")
    assert [e["episode_index"] for e in eps] == [0, 1, 2] and eps[2]["tasks"] == [other]
    _, df = read_parquet(os.path.join(root, "data/chunk-000/episode_000002.parquet"))
    assert df["index"][0] == first and set(df["task_index"]) == {1} and set(df["episode_index"]) == {2}
    assert info["total_frames"] == first + len(df["index"])
    assert [e["episode_index"] for e in meta(root, "episodes_stats.jsonl")] == [0, 1, 2]


def test_adding_episodes_removes_the_stale_gr00t_statistics(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5)
    s.wait_saved()
    for name in D.GROOT_CACHES:                                    # as GR00T leaves them after training
        with open(os.path.join(root, "meta", name), "w") as f:
            f.write("{}")
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    assert not any(os.path.exists(os.path.join(root, "meta", n)) for n in D.GROOT_CACHES)


def test_B_discards_the_recording_and_the_next_one_gets_its_number(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5)
    s.wait_saved()
    s.episode(seconds=1.5, end="B")
    assert s.t.state == "active" and not s.col.recording
    assert any(m.startswith("episode 1 DISCARDED (B pressed)") for m in s.msgs), s.msgs
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    assert [m for m in s.msgs if m.startswith("START RECORDING")] == \
        [f'START RECORDING episode {k}: "{TASK}"   (A = stop and save, B = discard)' for k in (0, 1, 1)]
    assert any(m.startswith("episode 1 saved") for m in s.msgs)
    assert meta(root, "info.json")["total_episodes"] == 2
    assert [e["episode_index"] for e in meta(root, "episodes.jsonl")] == [0, 1]
    assert len(os.listdir(os.path.join(root, "videos/chunk-000", f"observation.images.{CAMS[0]}"))) == 2


def test_a_short_episode_and_an_unfinished_one_are_not_saved(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=0.3)                                         # A pressed twice by mistake
    assert any(m.startswith("STOP RECORDING episode 0: too short") for m in s.msgs), s.msgs
    s.episode(seconds=1.5)
    s.wait_saved()
    s.episode(seconds=1.5, end=None)                               # still recording at Ctrl+C
    s.close()
    assert any(m.startswith("episode 1 was still recording at Ctrl+C - discarded") for m in s.msgs), s.msgs
    assert meta(root, "info.json")["total_episodes"] == 1
    assert not os.path.exists(os.path.join(root, D.TMP_DIR))


def test_a_new_dataset_without_episodes_is_removed_again(tmp_path, kin):
    root = tmp_path / "output" / "20261123_160000"
    w = D.DatasetWriter(str(root))
    w.lock()
    s = Session(kin, w)
    s.episode(seconds=1.5, end="B")
    s.close()
    assert not root.exists() and (tmp_path / "output").exists()


def test_A_does_nothing_until_the_teleop_runs(tmp_path, kin):
    s = Session(kin, D.DatasetWriter(str(tmp_path / "ds")))
    s.to_ready()
    s.pico(press=["A"])
    s.close()
    assert not s.col.recording and s.t.state == "ready"
    assert s.msgs == ["not recording: start the teleop first (LEFT MENU + RIGHT TRIGGER), then press A"]


def test_stopping_the_teleop_while_recording_stops_and_saves_the_episode(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5, end="combo")
    assert s.t.state == "returning_to_start" and not s.col.recording
    s.wait_saved()
    s.close()
    assert any(m.startswith("STOP RECORDING episode 0 (the teleop was stopped): ") for m in s.msgs), s.msgs
    assert meta(root, "info.json")["total_episodes"] == 1


def test_tracking_loss_keeps_recording_and_the_combo_continues(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.teleop_on()
    s.pico(press=["A"])
    for _ in range(100):
        s.pico()
    for _ in range(50):                                            # the PICO stops sending: paused, robot holds
        s.hold()
    assert s.t.state == "paused" and s.col.recording
    s.pico(combo=True)                                             # continue
    assert s.t.state == "active" and s.col.recording
    for _ in range(100):
        s.pico()
    s.pico(press=["A"])
    s.wait_saved()
    s.close()
    info = meta(root, "info.json")
    assert info["total_episodes"] == 1 and info["total_frames"] == pytest.approx(2.5 * FPS, abs=3)


def test_missing_camera_frames_are_counted(tmp_path, kin):
    s = Session(kin, D.DatasetWriter(str(tmp_path / "ds")), drop=range(120, 123))
    s.episode(seconds=2.0)
    s.wait_saved()
    s.close()
    assert any("3 camera frame(s) missed" in m for m in s.msgs), s.msgs


def test_a_dataset_with_other_cameras_or_fps_is_refused(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    with pytest.raises(D.DatasetError, match="fps"):
        D.DatasetWriter(root).prepare(CAMS, H, W, 20)
    with pytest.raises(D.DatasetError, match="columns or cameras"):
        D.DatasetWriter(root).prepare(CAMS[:2], H, W, FPS)


def test_an_interrupted_save_is_dropped_when_the_dataset_is_opened(tmp_path, kin):
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    for name in ("episodes.jsonl", "episodes_stats.jsonl"):        # meta written, info.json not yet: a crash
        with open(os.path.join(root, "meta", name), "a") as f:
            f.write(json.dumps({"episode_index": 1, "tasks": [TASK], "length": 5, "stats": {}}) + "\n")
    D.DatasetWriter(root)
    assert [e["episode_index"] for e in meta(root, "episodes.jsonl")] == [0]
    assert [e["episode_index"] for e in meta(root, "episodes_stats.jsonl")] == [0]


def test_two_teleops_cannot_record_into_the_same_dataset(tmp_path):
    a, b = D.DatasetWriter(str(tmp_path / "ds")), D.DatasetWriter(str(tmp_path / "ds"))
    a.lock()
    with pytest.raises(D.DatasetError, match="another teleop"):
        b.lock()
    a.close()
    b.lock()
    b.close()


# ---- the questions at start ------------------------------------------------------------------------------------------
def answers(*replies):
    it = iter(replies)
    return lambda prompt="": next(it)


def test_the_task_is_asked_until_given_and_enter_makes_a_new_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task, w = ask_task_and_dataset(ask=answers("", f"  \"{TASK}\" ", ""))
    assert task == TASK
    assert os.path.dirname(w.root) == str(tmp_path / C.DATA_ROOT) and not w.exists


def test_an_existing_dataset_folder_is_opened(tmp_path, kin, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = Session(kin, D.DatasetWriter("output/old"))
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    os.makedirs("notes")
    open("notes/a.txt", "w").close()
    out = []
    task, w = ask_task_and_dataset(TASK, ask=answers("notes", "output/old"),
                                   out=type("O", (), {"write": lambda self, x: out.append(x), "flush": lambda self: 0})())
    assert "not a dataset" in "".join(out)
    assert w.exists and w.total_episodes == 1 and w.root == str(tmp_path / "output/old")


def test_a_new_folder_name_becomes_a_new_dataset_after_a_yes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, w = ask_task_and_dataset(TASK, ask=answers("output/shoe_box", "n", "output/shoe_box", "y"))
    assert w.root == str(tmp_path / "output/shoe_box") and not w.exists


def test_a_failing_video_encoder_is_reported_and_does_not_hang(tmp_path, kin, monkeypatch):
    monkeypatch.setattr(C, "VIDEO_CODEC", "no_such_codec")         # ffmpeg exits at once
    root = str(tmp_path / "ds")
    s = Session(kin, D.DatasetWriter(root))
    s.episode(seconds=1.5)
    s.wait_saved()
    s.close()
    assert any("ERROR: the episode could not be saved" in m and "ffmpeg failed" in m for m in s.msgs), s.msgs
    assert not os.path.exists(root)                                # nothing saved: the new dataset is removed
