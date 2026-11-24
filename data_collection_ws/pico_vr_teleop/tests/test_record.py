"""Debug recording of a teleop session, and its analysis. Sessions are simulated: made-up PICO frames, a robot that
reaches every command exactly (so the measured pose is the commanded one)."""
import json
import math

import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop import config as C
from pico_teleop.analyze import analyze, load
from pico_teleop.kinematics import ArmKinematics
from pico_teleop.record import Recorder
from pico_teleop.teleop import Teleop
from pico_teleop.xr import BUTTONS, XrFrame

DT = 1.0 / C.RATE
INIT = np.array(C.INIT_POSE)
OPEN = rc.GRIPPER_OPEN
LEFT_HAND, RIGHT_HAND = np.array([-0.2, 1.0, -0.3]), np.array([0.2, 1.0, -0.3])
FWD, LEFT, UP = np.array([0, 0, -0.1]), np.array([-0.1, 0, 0]), np.array([0, 0.1, 0])   # 10 cm, in PICO axes


@pytest.fixture(scope="module")
def kin():
    return ArmKinematics()


class EchoRobot:
    """Reaches every command at once."""

    def __init__(self):
        self.q, self.g, self.ms = list(INIT), [OPEN, OPEN], 0

    def send(self, q, dq, grip):
        self.q, self.g = list(q), list(grip)

    def arm_q(self):
        return self.q

    def gripper_q(self):
        return self.g

    def state_age(self):
        return 0.0

    def state_tick(self):
        self.ms += 10
        return self.ms


def frame(stamp, left, right, combo=False, A=False):
    b = {k: False for k in BUTTONS}
    b["left_menu"] = b["right_trigger"] = combo
    b["A"] = A
    return XrFrame(stamp, [0, 1.6, 0, 0, 0, 0, 1], list(left) + [0, 0, 0, 1], list(right) + [0, 0, 0, 1],
                   0.0, 1.0 if combo else 0.0, b)


def left_path(moves, seconds_each=1.0):
    """Left hand positions (one per tick): ease along each move in turn, holding 0.3 s after each."""
    out, p = [], LEFT_HAND.copy()
    for m in moves:
        n = int(seconds_each / DT)
        out += [p + (0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)) * np.asarray(m) for k in range(n)]
        p = p + m
        out += [p.copy()] * int(0.3 / DT)
    return out


def record_session(folder, kin, path, mark_at=None, forward_scale=1.0):
    """Start pose -> PICO connects -> combo -> left hand follows `path` -> combo (stop). Returns the folder."""
    rec = Recorder(folder, meta={"robot": "rokae"})
    t, robot = Teleop(kin, INIT, [OPEN, OPEN], now=0.0, forward_scale=forward_scale), EchoRobot()
    now, stamp = 0.0, 0

    def tick(f):
        nonlocal now
        now += DT
        q, dq, g = t.step(now, f)
        robot.send(q, dq, g)
        rec.tick(now, f, t, q, dq, g, robot, step_ms=0.5)

    for _ in range(int(C.INIT_MOVE_MIN_TIME / DT) + 1):
        tick(None)
    for i in range(10):
        stamp += 1; tick(frame(stamp, LEFT_HAND, RIGHT_HAND))
    stamp += 1; tick(frame(stamp, LEFT_HAND, RIGHT_HAND, combo=True))
    for i, p in enumerate(path):
        stamp += 1; tick(frame(stamp, p, RIGHT_HAND, A=(mark_at is not None and i == mark_at)))
    stamp += 1; tick(frame(stamp, path[-1], RIGHT_HAND, combo=True))
    rec.close()
    return folder


def read_rows(folder):
    with open(folder / "ticks.jsonl") as f:
        return [json.loads(line) for line in f]


# ---- recording -------------------------------------------------------------------------------------------------------
def test_recording_writes_meta_and_one_row_per_tick(tmp_path, kin):
    path = left_path([FWD])
    folder = record_session(tmp_path / "s", kin, path)
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["robot"] == "rokae"
    assert meta["config"]["START_BUTTONS"] == list(C.START_BUTTONS)
    assert meta["config"]["INIT_POSE"] == pytest.approx(C.INIT_POSE)
    ticks = [r for r in read_rows(folder) if r["k"] == "tick"]
    assert len(ticks) == int(C.INIT_MOVE_MIN_TIME / DT) + 1 + 10 + 1 + len(path) + 1
    row = ticks[-5]
    assert row["state"] == "active"
    assert len(row["xr"]["l"]) == 7 and len(row["cmd"]["q"]) == 14 and len(row["meas"]["q"]) == 14
    assert set(row["dbg"]["left"]) >= {"target_p", "target_R", "q_ik", "ik_pos", "ik_rot", "limited"}


def test_recording_keeps_the_events_in_order(tmp_path, kin):
    folder = record_session(tmp_path / "s", kin, left_path([FWD]), mark_at=50)
    events = [r for r in read_rows(folder) if r["k"] == "event"]
    states = [e["state"] for e in events if e["event"] == "state"]
    assert states == ["moving_to_start", "waiting_for_pico", "ready", "active", "returning_to_start"]
    engage = [e for e in events if e["event"] == "engage"]
    assert len(engage) == 1
    assert engage[0]["heading"] == pytest.approx(0.0)
    assert engage[0]["left"]["hand_p"] == pytest.approx([0.3, 0.2, 1.0])   # PICO (-0.2, 1.0, -0.3) in operator axes
    assert [e["n"] for e in events if e["event"] == "marker"] == [1]


# ---- analysis --------------------------------------------------------------------------------------------------------
def test_a_correct_session_shows_hand_motion_equal_to_gripper_motion(tmp_path, kin):
    folder = record_session(tmp_path / "s", kin, left_path([FWD, LEFT, UP, -FWD - LEFT - UP]))
    report = analyze(folder)
    left = report["left"]
    assert np.array(left["mapping_target"]) == pytest.approx(np.eye(3), abs=0.05)   # (smoothing blurs it a little)
    assert np.array(left["mapping_robot"]) == pytest.approx(np.eye(3), abs=0.08)    # (smoothing delay blurs it)
    assert left["ik_pos_mm"]["p95"] < 2.0
    assert left["track_mm"]["max"] < 1e-3                   # the echo robot reaches every command
    assert not [h for h in report["hints"] if "axis" in h or "reach" in h]


def test_analysis_spots_hand_axes_that_go_to_the_wrong_robot_axes(tmp_path, kin):
    folder = record_session(tmp_path / "s", kin, left_path([FWD, LEFT, UP, -FWD - LEFT - UP]))
    rows = read_rows(folder)
    with open(folder / "ticks.jsonl", "w") as f:                       # pretend the hand moved left when it moved
        for r in rows:                                                  # forward and the other way round
            if r["k"] == "tick" and r["xr"] is not None:
                x, y, z = r["xr"]["l"][:3]
                r["xr"]["l"][:3] = [-(z - LEFT_HAND[2]) + LEFT_HAND[0], y, -(x - LEFT_HAND[0]) + LEFT_HAND[2]]
            f.write(json.dumps(r) + "\n")
    report = analyze(folder)
    m = np.array(report["left"]["mapping_robot"])
    assert abs(m[0, 1]) > 0.8 and abs(m[1, 0]) > 0.8                  # forward <-> left
    assert any("axis" in h for h in report["hints"])


def test_analysis_spots_targets_the_arm_cannot_reach(tmp_path, kin):
    folder = record_session(tmp_path / "s", kin, left_path([FWD * 6]))   # 60 cm forward: beyond the arm's reach
    report = analyze(folder)
    assert report["left"]["ik_pos_mm"]["max"] > 50
    assert any("reach" in h for h in report["hints"])


def test_load_returns_arrays_per_field(tmp_path, kin):
    folder = record_session(tmp_path / "s", kin, left_path([FWD]))
    data = load(folder)
    n = len(data["t"])
    assert data["cmd_q"].shape == (n, 14) and data["meas_q"].shape == (n, 14)
    assert data["xr_l"].shape == (n, 7)
    assert list(data["state"][:1]) == ["moving_to_start"]


def test_plots_are_written(tmp_path, kin):
    pytest.importorskip("matplotlib")
    from pico_teleop.analyze import plot
    folder = record_session(tmp_path / "s", kin, left_path([FWD]), mark_at=20)
    written = plot(folder, kin)
    assert sorted(p.split("/")[-1] for p in written) == ["grippers_timing.png", "left_arm.png", "left_joints.png",
                                                       "right_arm.png", "right_joints.png"]


# ---- replay ----------------------------------------------------------------------------------------------------------
def test_replaying_a_recording_offline_reproduces_it(tmp_path, kin):
    from pico_teleop.replay import replay_offline
    src = record_session(tmp_path / "s", kin, left_path([FWD, LEFT]), mark_at=30)
    out = replay_offline(src, tmp_path / "replay", kin)
    a, b = load(src), load(out)
    assert list(a["state"]) == list(b["state"])
    assert b["cmd_q"] == pytest.approx(a["cmd_q"], abs=1e-5)          # same code and input: same commands (the
    #                                                                   recording keeps 6 decimals)
    assert [e["n"] for e in b["events"] if e["event"] == "marker"] == [1]


def test_replay_source_plays_frames_at_their_recorded_times(tmp_path, kin):
    from pico_teleop.replay import ReplaySource
    src = record_session(tmp_path / "s", kin, left_path([FWD]))
    d = load(src)
    first = int(np.argmax(d["xr_stamp"] > 0))
    clock = [0.0]
    source = ReplaySource(src, clock=lambda: clock[0])
    assert source.read().stamp_ns == 0                                  # recording start: no PICO yet
    clock[0] = d["t"][first] - d["t"][0] + 1e-6
    assert source.read().stamp_ns == d["xr_stamp"][first]
    clock[0] = 1e6
    assert source.read().stamp_ns == d["xr_stamp"][-1]                  # past the end: the last frame


# ---- vibration and follow metrics ------------------------------------------------------------------------------------
def test_analysis_reports_more_jitter_for_a_shaking_hand(tmp_path, kin, monkeypatch):
    from pico_teleop import config as C
    monkeypatch.setattr(C, "FILTER_MIN_CUTOFF", 1e6)                 # no hand smoothing: test the metric itself
    monkeypatch.setattr(C, "FILTER_ROT_MIN_CUTOFF", 1e6)
    smooth = left_path([FWD, LEFT, UP, -FWD - LEFT - UP])
    rng = np.random.default_rng(0)
    shaky = [p + rng.normal(0, 0.004, 3) for p in smooth]          # 4 mm of tracking noise / tremor
    a = analyze(record_session(tmp_path / "a", kin, smooth))["left"]
    b = analyze(record_session(tmp_path / "b", kin, shaky))["left"]
    assert a["vibration_cmd"] < 0.05                                 # rad/s of joint speed above 8 Hz
    assert b["vibration_cmd"] > 5 * a["vibration_cmd"]
    assert "vibration_meas" in b


def test_analysis_reports_how_far_the_gripper_is_from_the_raw_hand(tmp_path, kin):
    r = analyze(record_session(tmp_path / "s", kin, left_path([FWD, LEFT, UP])))["left"]
    assert r["follow_mm"]["p95"] < 12.0                              # with the hand (smoothing: ~30 ms behind)


def test_analysis_compares_the_gripper_with_the_scaled_hand(tmp_path, kin):
    folder = record_session(tmp_path / "s", kin, left_path([FWD, LEFT, UP, -FWD - LEFT - UP]), forward_scale=1.5)
    events = [r for r in read_rows(folder) if r["k"] == "event" and r["event"] == "engage"]
    assert events[0]["forward_scale"] == pytest.approx(1.5)
    left = analyze(folder)["left"]
    assert np.array(left["mapping_target"]) == pytest.approx(np.eye(3), abs=0.05)
    assert left["follow_mm"]["p95"] < 15.0


def test_measured_joints_are_retimed_on_the_robot_clock():
    """The robot reports state at 250 Hz and the loop reads it at 100 Hz: readings are 4-16 ms apart, not 10. Taken
    as 10 ms apart, a smooth motion looks like vibration; on the robot's own clock it does not."""
    from pico_teleop.analyze import _vibration, retime
    rng = np.random.default_rng(0)
    n = 1000
    our_t = np.arange(n) * 0.01
    robot_t = np.floor((our_t - rng.uniform(0, 0.004, n)) / 0.004) * 0.004     # last 250 Hz state before each tick
    q = np.sin(2.0 * robot_t)[:, None] * np.ones((1, 14))                       # a smooth 0.3 Hz motion
    tick = np.round(robot_t * 1000)
    idx = np.arange(n)
    naive = _vibration(q, idx)
    assert naive > 0.5                                                         # looks like shaking ...
    assert _vibration(retime(q, tick, idx), idx) < 0.15 * naive                # ... but is mostly not (what is left:
    #                                                                            linear interpolation between readings)
