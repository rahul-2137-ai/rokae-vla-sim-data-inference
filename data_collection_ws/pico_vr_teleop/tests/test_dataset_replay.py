"""Replaying a recorded dataset on the robot (./replay.sh): small datasets written here (no videos needed), a robot
that reaches every command at once, and a fake clock (no waiting)."""
import json
import os
import threading
import time

import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop import dataset as D
from pico_teleop import dataset_replay as R

FPS = 30
INIT = np.array(C.INIT_POSE)
OPEN, CLOSED = rc.GRIPPER_OPEN, rc.GRIPPER_CLOSED


def action_row(q14, g2):
    """The dataset's order: left J1..J7, left gripper, right J1..J7, right gripper."""
    return np.concatenate([q14[:7], g2[:1], q14[7:], g2[1:]])


def make_dataset(root, episodes, task="pick up the shoe"):
    """episodes: list of (q (n x 14), grip (n x 2), base (n x 4) or None). Writes parquet files and meta only."""
    features = D.make_features(("umi_head_cam",), 48, 64, FPS)
    os.makedirs(os.path.join(root, "meta"))
    total = 0
    with open(os.path.join(root, "meta", "episodes.jsonl"), "w") as f:
        for k, (q, g, base) in enumerate(episodes):
            n = len(q)
            action = np.stack([action_row(q[i], g[i]) for i in range(n)])
            cols = {"observation.state": action, "observation.eef_state": np.zeros((n, 14)), "action": action,
                    "action.eef": np.zeros((n, 14)),
                    "action.base": base if base is not None else np.tile([0, 0, 0, 0.57], (n, 1)),
                    "timestamp": (np.arange(n) / FPS).astype(np.float32), "frame_index": np.arange(n),
                    "episode_index": np.full(n, k), "index": np.arange(total, total + n), "task_index": np.zeros(n)}
            path = os.path.join(root, D.DATA_PATH.format(episode_chunk=0, episode_index=k))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            D.write_parquet(path, cols, features)
            f.write(json.dumps({"episode_index": k, "tasks": [task], "length": n}) + "\n")
            total += n
    info = {"codebase_version": "v2.1", "fps": FPS, "chunks_size": 1000, "total_episodes": len(episodes),
            "total_frames": total, "data_path": D.DATA_PATH, "video_path": D.VIDEO_PATH, "features": features}
    with open(os.path.join(root, "meta", "info.json"), "w") as f:
        json.dump(info, f)
    return root


def wave(seconds=2.0, amp=0.2):
    """A smooth motion of the right arm's J1 and J4 from the start pose and back, and a right gripper close-open."""
    n = int(seconds * FPS) + 1
    t = np.arange(n) / FPS
    q = np.tile(INIT, (n, 1))
    s = np.sin(np.pi * t / seconds)
    q[:, 7] += amp * s
    q[:, 10] -= amp * s
    g = np.tile([OPEN, OPEN], (n, 1)).astype(float)
    g[:, 1] = OPEN + (CLOSED - OPEN) * s
    return q, g


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, d):
        self.t += d


class EchoRobot:
    """Reaches every command at once; remembers what was sent and when."""

    def __init__(self, clock, q=INIT, g=(OPEN, OPEN)):
        self.clock, self.q, self.g = clock, np.array(q, dtype=float), np.array(g, dtype=float)
        self.sent, self.base, self.height, self.age = [], [], [], 0.0

    def send(self, q, dq, grip):
        self.q, self.g = np.array(q), np.array(grip)
        self.sent.append((self.clock(), self.q.copy(), np.array(dq), self.g.copy()))

    def arm_q(self):
        return self.q

    def gripper_q(self):
        return self.g

    def state_age(self):
        return self.age

    def send_base(self, vx, vy, wz):
        self.base.append((vx, vy, wz))

    def send_height(self, h):
        self.height.append(h)


@pytest.fixture
def setup(tmp_path):
    clock = Clock()
    robot = EchoRobot(clock)
    return clock, robot, R.Player(robot, rc, clock=clock, wall=clock, sleep=clock.sleep)


# ---- the dataset -----------------------------------------------------------------------------------------------------
def test_episode_lists():
    assert R.parse_episodes(None, 4) == [0, 1, 2, 3]
    assert R.parse_episodes("2, 0-1,1", 4) == [2, 0, 1]
    with pytest.raises(ValueError, match="0 to 3"):
        R.parse_episodes("3-4", 4)


def test_the_commands_are_read_in_the_robot_s_joint_order(tmp_path):
    q = np.tile(np.arange(14, dtype=float), (3, 1))
    g = np.tile([0.1, 0.2], (3, 1))
    ds = R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, None)]))
    ep = ds.load(0)
    assert ep["q"][0] == pytest.approx(np.arange(14)) and ep["grip"][0] == pytest.approx([0.1, 0.2])
    assert ep["q_rec"] == pytest.approx(ep["q"]) and ep["task"] == "pick up the shoe" and ds.fps == FPS


def test_a_folder_that_is_not_a_dataset_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a dataset"):
        R.main(["--path", str(tmp_path)])


# ---- playing ---------------------------------------------------------------------------------------------------------
def test_an_episode_is_played_at_100_hz_through_every_recorded_command(setup, tmp_path):
    clock, robot, player = setup
    q, g = wave(2.0)
    ep = R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, None)])).load(0)
    r = player.play(ep, FPS)
    times = np.array([s[0] for s in robot.sent])
    assert len(robot.sent) == pytest.approx(2.0 * C.RATE + 1, abs=2) and np.diff(times).max() < 0.0101
    for t_s, q_s, _, g_s in robot.sent:
        k = t_s * FPS
        if abs(k - round(k)) < 1e-6:                               # on a recorded frame: exactly its command
            assert q_s == pytest.approx(q[int(round(k))], abs=1e-6) and g_s == pytest.approx(g[int(round(k))])   # float32
    assert robot.sent[-1][1] == pytest.approx(q[-1], abs=1e-6) and robot.sent[-1][2] == pytest.approx(np.zeros(14))
    dq = np.array([s[2] for s in robot.sent[1:-1]])[:, 7]          # right J1: 0.2 sin(pi t / 2) -> 0.1 pi cos(...)
    expect = 0.1 * np.pi * np.cos(np.pi * times[1:-1] / 2.0)
    assert dq == pytest.approx(expect, abs=0.01)                   # the speed is smooth and right
    assert np.abs(np.diff(dq)).max() < 0.01                        # no steps at the 30 Hz frames
    assert r["seconds"] == pytest.approx(2.0) and r["mean_mrad"] < 1.0 and not r["base"] and not r["lift"]


def test_speed_changes_the_duration(setup, tmp_path):
    clock, robot, player = setup
    q, g = wave(2.0)
    ep = R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, None)])).load(0)
    assert player.play(ep, FPS, speed=2.0)["seconds"] == pytest.approx(1.0)
    assert clock.t == pytest.approx(1.0, abs=0.011)


def test_the_move_to_the_first_pose_starts_where_the_robot_is_and_is_slow(setup):
    clock, robot, player = setup
    robot.q = INIT.copy()
    robot.q[7] += 0.8                                              # the robot is somewhere else
    target = INIT.copy()
    T = player.move_to(target, [OPEN, CLOSED])
    qs = np.array([s[1] for s in robot.sent])
    assert T == pytest.approx(max(C.INIT_MOVE_MIN_TIME, 0.8 / C.INIT_MOVE_SPEED))
    assert qs[0] == pytest.approx(INIT + np.eye(14)[7] * 0.8) and qs[-1] == pytest.approx(target)
    assert robot.sent[-1][3] == pytest.approx([OPEN, CLOSED])
    assert np.abs(np.diff(qs, axis=0)).max() / 0.01 <= C.INIT_MOVE_SPEED * np.pi / 2 * 1.01   # no jump


def test_the_base_and_lift_are_driven_only_when_the_episode_commanded_them(setup, tmp_path):
    clock, robot, player = setup
    q, g = wave(1.0)
    n = len(q)
    measured = np.tile([0, 0, 0, 0.57], (n, 1)) + np.c_[np.zeros((n, 3)), 0.005 * np.sin(np.arange(n))]
    driven = np.tile([0.3, 0.0, 0.1, 0.5], (n, 1))
    driven[:, 3] = np.linspace(0.5, 0.6, n)
    ds = R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, measured), (q, g, driven)]))
    r = player.play(ds.load(0), FPS)
    assert not r["base"] and not r["lift"] and robot.base == [] and robot.height == []
    r = player.play(ds.load(1), FPS)
    assert r["base"] and r["lift"]
    assert robot.base[0] == pytest.approx((0.3, 0.0, 0.1)) and robot.base[-1] == (0.0, 0.0, 0.0)
    assert robot.height[0] == pytest.approx(0.5) and robot.height[-1] == pytest.approx(0.6)
    robot.base.clear()
    player.play(ds.load(1), FPS, base=False)
    assert robot.base == []


def test_commands_stay_inside_the_joint_limits(setup, tmp_path):
    clock, robot, player = setup
    q, g = wave(1.0)
    hi = rc.JOINT_LIMITS[7][1]
    q[:, 7] = np.minimum(hi, hi - 0.3 + 0.6 * np.sin(np.pi * np.arange(len(q)) / (len(q) - 1)))   # flat at the limit
    player.play(R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, None)])).load(0), FPS)
    assert max(s[1][7] for s in robot.sent) <= hi


def test_a_lost_robot_stops_the_replay(setup, tmp_path):
    clock, robot, player = setup
    q, g = wave(1.0)
    robot.age = 1.0
    with pytest.raises(RuntimeError, match="no robot state"):
        player.play(R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, None)])).load(0), FPS)


def test_a_sim_slower_than_real_time_gets_the_episode_on_its_own_clock(tmp_path):
    """The default timeline is the robot's tick: at 0.37x real time the episode takes 1 / 0.37 as long (wall), and
    every command still comes at its recorded robot time."""
    wall = Clock()

    class SlowSim(EchoRobot):
        def state_tick(self):
            return int(0.37 * wall.t * 1000)                       # ms of robot time

    robot = SlowSim(wall)
    player = R.Player(robot, rc, wall=wall, sleep=wall.sleep)
    q, g = wave(1.0)
    r = player.play(R.Dataset(make_dataset(str(tmp_path / "ds"), [(q, g, None)])).load(0), FPS)
    assert wall.t == pytest.approx(1.0 / 0.37, abs=0.02) and player.robot_speed == pytest.approx(0.37, abs=0.01)
    assert len(robot.sent) == pytest.approx(C.RATE / 0.37 + 1, abs=3)
    for t_wall, q_s, _, _ in robot.sent:                           # the command at robot time t is the recorded one
        k = int(0.37 * t_wall * 1000) / 1000 * FPS
        if abs(k - round(k)) < 1e-9:
            assert q_s == pytest.approx(q[int(round(k))], abs=1e-6)
    assert r["mean_mrad"] < 1.0


# ---- not fighting another program ------------------------------------------------------------------------------------
def test_another_program_commanding_the_robot_is_noticed():
    from robot_sdk.core.channel import ChannelPublisher
    from robot_sdk.idl.robot_msgs.msg.dds_ import LowCmd_
    assert not R.other_commander(rc, seconds=0.3)
    pub = ChannelPublisher(rc.TOPIC_LOW_CMD, LowCmd_)
    pub.Init()
    stop = threading.Event()

    def teleop():
        msg = LowCmd_()
        while not stop.is_set():
            pub.Write(msg)
            time.sleep(0.01)

    th = threading.Thread(target=teleop, daemon=True)
    th.start()
    try:
        assert R.other_commander(rc, seconds=0.3)
    finally:
        stop.set()
        th.join()
        pub.Close()
