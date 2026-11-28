"""The pi0.5 inference script (pi05_inference.py): a robot that reaches every command at once, cameras that send an
image set per 1/30 s of robot time, a fake policy, and a fake clock (no waiting). The client part talks to a small
local websocket server that speaks the openpi protocol."""
import concurrent.futures
import io
import json
import os
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pi05_inference as P                                     # noqa: E402
from openpi_client import msgpack_numpy                       # noqa: E402
from robot_sdk import rokae_config as rc                      # noqa: E402
from pico_teleop import config as C                           # noqa: E402

FPS = 30.0
INIT = np.array(C.INIT_POSE)
OPEN, CLOSED = rc.GRIPPER_OPEN, rc.GRIPPER_CLOSED


class Clock:
    """Wall time moves only in sleep(); robot time = wall time x speed (a slow sim has speed < 1)."""

    def __init__(self, speed=1.0):
        self.w, self.speed, self.hooks = 0.0, speed, []

    def wall(self):
        return self.w

    def robot(self):
        return self.w * self.speed

    def sleep(self, s):
        self.w += max(s, 0.0)
        for h in self.hooks:
            h()


class EchoRobot:
    """Reaches every command at once. Records (robot time, q, dq, grip) of every send."""

    def __init__(self, clock, q=INIT, g=(OPEN, OPEN)):
        self.clock, self.q, self.g = clock, np.array(q, dtype=float), np.array(g, dtype=float)
        self.sent, self.age = [], 0.0

    def send(self, q, dq, g):
        self.sent.append((self.clock.robot(), np.array(q), np.array(dq), np.array(g)))
        self.q, self.g = np.array(q, dtype=float), np.array(g, dtype=float)

    def arm_q(self):
        return list(self.q)

    def gripper_q(self):
        return list(self.g)

    def state_age(self):
        return self.age

    def state_tick(self):
        return int(round(self.clock.robot() * 1000))


class Cameras:
    """An image set every 1/30 s of robot time (frame_id = floor(robot time x 30)); stalls if `stalled`."""

    def __init__(self, clock, h=48, w=64):
        self.clock, self.h, self.w, self.stalled, self.fid = clock, h, w, False, -1

    def get_all(self, timeout=None):
        if not self.stalled:
            self.fid = int(self.clock.robot() * FPS + 1e-9)
        img = np.full((self.h, self.w, 3), self.fid % 256, dtype=np.uint8)
        return {c: (img, {"frame_id": self.fid, "tick": int(self.fid * 1000 / FPS)}) for c in P.CAMERAS.values()}


class RampPolicy:
    """Every arm joint follows INIT + speed * (robot time) (the actions of a chunk lie on that line from the time of
    its observation), the grippers go to `grip`. Keeps the observations it got."""

    def __init__(self, clock, speed=0.1, grip=-0.2, n=50):
        self.clock, self.speed, self.grip, self.n, self.obs = clock, speed, grip, n, []

    def infer(self, obs):
        self.obs.append(obs)
        a = np.zeros((self.n, 16))
        t = self.clock.robot() + np.arange(self.n) / FPS
        a[:, P.ARM] = INIT + self.speed * t[:, None]
        a[:, P.GRIP] = self.grip
        return {"actions": a.astype(np.float32)}


class SyncExecutor:
    """Runs each inference at once (the answer is there at the next control tick)."""

    def submit(self, fn, *args):
        f = concurrent.futures.Future()
        f.set_result(fn(*args))
        return f

    def shutdown(self, **kw):
        pass


class DelayedExecutor(SyncExecutor):
    """The answer arrives `delay` s of robot time after the request."""

    def __init__(self, clock, delay):
        self.clock, self.delay, self.waiting = clock, delay, []
        clock.hooks.append(self._tick)

    def submit(self, fn, *args):
        f = concurrent.futures.Future()
        self.waiting.append((self.clock.robot() + self.delay, f, fn(*args)))
        return f

    def _tick(self):
        for item in list(self.waiting):
            if self.clock.robot() >= item[0]:
                self.waiting.remove(item)
                item[1].set_result(item[2])


def make(speed=1.0, policy=None, delay=None, robot_q=INIT, **kw):
    """delay: the answers come this many s (robot time) after their observation (default: at the next tick)."""
    clock = Clock(speed)
    robot = EchoRobot(clock, q=robot_q)
    cam = Cameras(clock)
    policy = policy or RampPolicy(clock)
    runner = P.Runner(robot, cam, policy, rc, fps=FPS, clock=clock.robot, wall=clock.wall, sleep=clock.sleep,
                      out=io.StringIO(), executor=DelayedExecutor(clock, delay) if delay else SyncExecutor(), **kw)
    return runner, robot, cam, policy, clock


def sent(robot):
    """Times, arm commands, speed feed-forward, grippers of every command."""
    return (np.array([s[0] for s in robot.sent]), np.array([s[1] for s in robot.sent]),
            np.array([s[2] for s in robot.sent]), np.array([s[3] for s in robot.sent]))


# ---- pieces ----------------------------------------------------------------------------------------------------------
def test_state_is_in_the_training_order():
    arm, grip = np.arange(14) * 0.1, [-0.4, 0.05]
    s = P.to_state(arm, grip)
    assert s.dtype == np.float32 and s.shape == (16,)
    np.testing.assert_allclose(s, [0, .1, .2, .3, .4, .5, .6, -0.4, .7, .8, .9, 1., 1.1, 1.2, 1.3, 0.05], atol=1e-6)


def test_chunk_goes_through_its_actions_and_then_holds():
    a = np.zeros((50, 16))
    a[:, P.ARM] = np.linspace(0, 1, 50)[:, None]
    a[:, P.GRIP] = np.linspace(OPEN, CLOSED, 50)[:, None]
    ch = P.Chunk(a, t0=2.0, fps=FPS)
    for k in (0, 10, 49):
        q, dq, g = ch.at(2.0 + k / FPS)
        np.testing.assert_allclose(q, a[k, P.ARM], atol=1e-9)
        np.testing.assert_allclose(g, a[k, P.GRIP], atol=1e-9)
    _, dq, _ = ch.at(2.5)
    np.testing.assert_allclose(dq, 30 / 49, rtol=1e-6)                  # 1 rad over 49 frames at 30 fps
    q, dq, g = ch.at(10.0)                                             # after the end: the last action, still
    np.testing.assert_allclose(q, 1.0)
    assert not dq.any()
    q, _, _ = ch.at(1.0)                                               # before t0: the first action
    np.testing.assert_allclose(q, 0.0)


def test_blend_keeps_position_and_speed_continuous():
    old = P.Chunk(np.tile(np.linspace(0, 1, 50)[:, None], (1, 16)), 0.0, FPS)     # moving up
    new = P.Chunk(np.tile(np.linspace(0.6, 0.2, 50)[:, None], (1, 16)), 0.3, FPS)  # elsewhere, moving down
    b = P.Blend(old, new, 0.5, 0.15)
    e = 1e-6
    for t in (0.5, 0.65):                                              # both ends of the cross-fade
        q0, v0, _ = b.at(t - e)
        q1, v1, _ = b.at(t + e)
        np.testing.assert_allclose(q0, q1, atol=1e-4)
        np.testing.assert_allclose(v0, v1, atol=1e-2)
    np.testing.assert_allclose(b.at(0.5)[0], old.at(0.5)[0])
    np.testing.assert_allclose(b.at(0.7)[0], new.at(0.7)[0])
    # a finished blend is not kept around
    assert P.Blend(b, old, 1.0, 0.15).a is new


def test_check_actions():
    a = np.zeros((50, 16))
    assert P.check_actions({"actions": a}).shape == (50, 16)
    with pytest.raises(RuntimeError, match="shape"):
        P.check_actions({"actions": np.zeros((50, 14))})
    with pytest.raises(RuntimeError, match="NaN"):
        P.check_actions({"actions": np.full((50, 16), np.nan)})
    with pytest.raises(RuntimeError, match="without 'actions'"):
        P.check_actions({"error": "x"})


# ---- the loop --------------------------------------------------------------------------------------------------------
def test_observation_has_the_keys_the_server_reads():
    runner, robot, _, policy, _ = make()
    runner.run(0.2)
    o = policy.obs[0]
    assert set(o) == {"observation/image", "observation/left_wrist_image", "observation/right_wrist_image",
                      "observation/state", "prompt"}
    assert o["prompt"] == P.DEFAULT_PROMPT
    for k in P.CAMERAS:
        assert o[k].dtype == np.uint8 and o[k].shape == (48, 64, 3)
    np.testing.assert_allclose(o["observation/state"], P.to_state(INIT, [OPEN, OPEN]), atol=1e-6)


def test_runs_the_policy_and_follows_it_smoothly():
    runner, robot, _, policy, _ = make(replan=15)
    stats = runner.run(3.0)
    # a new observation every 15 actions (0.5 s): 3 s -> 6 chunks
    assert stats["chunks"] == 6 and len(policy.obs) == 6
    assert stats["stale"] == 0 and stats["limited"] == 0
    assert 2.99 <= stats["seconds"] <= 3.02
    t, q, dq, g = sent(robot)
    # it starts still (no jump from the pose it held), then catches up with the policy within the first blend
    assert np.abs(q[0] - INIT).max() < 1e-3
    on = t > 0.2
    np.testing.assert_allclose(q[on][:-1], INIT + 0.1 * t[on][:-1, None], atol=1e-6)
    np.testing.assert_allclose(dq[on][:-1], 0.1, atol=1e-4)            # the speed feed-forward matches (float32)
    np.testing.assert_allclose(g[-1], -0.2, atol=1e-6)                 # the grippers went to the policy's -0.2
    assert not dq[-1].any()                                            # at the end: hold (speed 0)


def test_follows_the_robot_clock_when_the_sim_is_slow():
    runner, robot, _, policy, clock = make(speed=0.3)
    stats = runner.run(1.0)                                            # 1 s of robot time
    assert stats["seconds"] == pytest.approx(1.0, abs=0.02)
    assert stats["wall"] == pytest.approx(1.0 / 0.3, abs=0.05)
    assert stats["chunks"] == 2
    t, q, _, _ = sent(robot)
    np.testing.assert_allclose(q[-2], INIT + 0.1 * t[-2], atol=1e-5)  # on the line of robot time (q[-1]: the hold)


def test_latency_is_made_up_for():
    """An answer that comes 0.2 s after its observation is played from 0.2 s into its chunk: no lag."""
    runner, robot, _, policy, _ = make(delay=0.2)
    stats = runner.run(2.0)
    assert stats["chunks"] >= 3 and stats["stale"] == 0
    t, q, _, _ = sent(robot)
    assert np.abs(q[t < 0.19] - INIT).max() < 1e-9                    # it holds until the first answer
    on = t > 0.4
    np.testing.assert_allclose(q[on][:-1], INIT + 0.1 * t[on][:-1, None], atol=1e-6)


def test_late_chunks_are_not_used():
    runner, robot, _, policy, _ = make(delay=1.0)                      # more than half of a 1.63 s chunk
    stats = runner.run(3.5)
    assert stats["chunks"] == 0 and stats["stale"] >= 2
    assert np.abs(robot.q - INIT).max() < 1e-9                          # it held where it was


def test_speed_limit_and_joint_limits():
    class Jump:
        def infer(self, obs):
            a = np.tile(P.to_state(INIT, [OPEN, OPEN]).astype(float), (50, 1))
            a[:, 0] += 1.0                                             # left J1 1 rad away at once
            a[:, 5] = 5.0                                              # left J6 beyond its limit (0.87 rad)
            a[:, 7] = 3.0                                              # left gripper beyond closed
            return {"actions": a}
    runner, robot, _, _, _ = make(policy=Jump(), max_speed=2.0, blend=0.0)
    stats = runner.run(1.0)
    assert stats["limited"] > 0
    t, q, dq, g = sent(robot)
    v = np.abs(np.diff(q, axis=0)) / np.maximum(np.diff(t), 1e-9)[:, None]
    assert v.max() <= 2.0 + 1e-6 and np.abs(dq).max() <= 2.0
    np.testing.assert_allclose(q[-1, 0], INIT[0] + 1.0, atol=1e-6)     # got there at 2 rad/s (in 0.5 s)
    assert q[:, 5].max() <= rc.JOINT_LIMITS[5][1] + 1e-9
    assert g[:, 0].max() <= CLOSED + 1e-9


def test_lost_robot_or_cameras_stop_the_run_and_hold():
    runner, robot, cam, _, clock = make()
    clock.hooks.append(lambda: setattr(robot, "age", 1.0) if clock.robot() > 0.5 else None)
    with pytest.raises(RuntimeError, match="no robot state"):
        runner.run(2.0)
    assert not robot.sent[-1][2].any()                                 # the last command: hold

    runner, robot, cam, _, clock = make()
    clock.hooks.append(lambda: setattr(cam, "stalled", True) if clock.robot() > 0.4 else None)
    with pytest.raises(RuntimeError, match="no new camera images"):
        runner.run(10.0)


@pytest.mark.parametrize("seconds", [None, 0])
def test_without_a_time_limit_the_run_goes_on_until_ctrl_c(seconds):
    runner, robot, _, _, clock = make()

    def ctrl_c():
        if clock.robot() > 120.0:                                        # long past the old 60 s default
            raise KeyboardInterrupt
    clock.hooks.append(ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        runner.run(seconds)
    assert runner.stats["seconds"] > 120.0
    assert not robot.sent[-1][2].any()                                 # the last command: hold


def test_warm_up_sends_no_command_and_runs_continue_from_the_last_command():
    runner, robot, _, policy, _ = make()
    runner.warm_up()
    assert len(policy.obs) == 1 and not robot.sent
    runner.run(0.5)
    q_end = robot.q.copy()
    n = len(robot.sent)
    runner.run(0.5)                                                     # the next run starts where this one ended
    np.testing.assert_allclose(robot.sent[n][1], q_end, atol=1e-3)


def test_move_to_the_start_pose():
    runner, robot, _, _, _ = make(robot_q=INIT + 0.2)
    T, speed = runner.move_to(INIT, [OPEN, OPEN])
    assert T >= C.INIT_MOVE_MIN_TIME and speed == pytest.approx(1.0, abs=0.02)
    np.testing.assert_allclose(robot.q, INIT, atol=1e-9)
    np.testing.assert_allclose(runner.q_cmd, INIT)


# ---- start pose from the dataset ---------------------------------------------------------------------------------------
def write_dataset(root, firsts, names=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    names = names or [f"left_joint{k}" for k in range(1, 8)] + ["left_gripper"] + \
        [f"right_joint{k}" for k in range(1, 8)] + ["right_gripper"]
    os.makedirs(os.path.join(root, "meta"))
    os.makedirs(os.path.join(root, "data", "chunk-000"))
    with open(os.path.join(root, "meta", "info.json"), "w") as f:
        json.dump({"fps": 30, "features": {"observation.state": {"shape": [16], "names": names}}}, f)
    for i, s in enumerate(firsts):
        rows = [list(map(float, s)), list(map(float, np.asarray(s) + 1))]
        pq.write_table(pa.table({"observation.state": rows}),
                       os.path.join(root, "data", "chunk-000", f"episode_{i:06d}.parquet"))


def test_start_pose_is_the_median_first_state(tmp_path):
    firsts = [P.to_state(INIT + d, [OPEN, OPEN]) for d in (-0.1, 0.0, 0.3)]
    write_dataset(str(tmp_path / "ds"), firsts)
    q, g, fps, n = P.start_pose(str(tmp_path / "ds"))
    np.testing.assert_allclose(q, INIT, atol=1e-6)
    np.testing.assert_allclose(g, [OPEN, OPEN], atol=1e-6)
    assert fps == 30 and n == 3
    write_dataset(str(tmp_path / "other"), firsts, names=[f"j{k}" for k in range(16)])
    with pytest.raises(ValueError, match="not the Rokae layout"):
        P.start_pose(str(tmp_path / "other"))


# ---- the client against a server that speaks openpi's protocol ---------------------------------------------------------
@pytest.fixture
def server():
    from websockets.sync.server import serve
    got = []

    def handler(ws):
        ws.send(msgpack_numpy.packb({"note": "fake"}))               # openpi sends its metadata first
        for msg in ws:
            obs = msgpack_numpy.unpackb(msg)
            got.append(obs)
            if obs.get("prompt") == "fail":
                ws.send("Traceback: something broke")                # openpi sends errors as text
            else:
                ws.send(msgpack_numpy.packb({"actions": np.ones((50, 16), np.float32), "server_timing": {}}))

    srv = serve(handler, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.socket.getsockname()[1], got
    srv.shutdown()


def test_client_round_trip(server):
    port, got = server
    c = P.PolicyClient("127.0.0.1", port)
    assert c.get_server_metadata() == {"note": "fake"}
    img = np.zeros((480, 640, 3), np.uint8)
    out = c.infer({"observation/image": img, "observation/state": np.zeros(16, np.float32), "prompt": "pick up"})
    assert P.check_actions(out).shape == (50, 16)
    assert got[0]["observation/image"].shape == (480, 640, 3) and got[0]["prompt"] == "pick up"
    with pytest.raises(RuntimeError, match="something broke"):
        c.infer({"prompt": "fail"})
    c.close()


def test_client_gives_up_when_there_is_no_server():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                                         # nothing listens there now
    out = io.StringIO()
    with pytest.raises(ConnectionError, match="no policy server"):
        P.PolicyClient("127.0.0.1", port, wait=0.1, out=out)
    assert "waiting for the policy server" in out.getvalue()
