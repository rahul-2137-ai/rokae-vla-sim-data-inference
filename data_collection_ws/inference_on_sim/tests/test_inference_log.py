"""The run recording (inference_log.py): a run of the policy with the fakes of test_pi05_inference.py, recorded and
read back."""
import json
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import inference_log as L                                      # noqa: E402
import pi05_inference as P                                     # noqa: E402
from test_pi05_inference import FPS, INIT, Cameras, Clock, make  # noqa: E402


def recorded_run(tmp_path, seconds=3.0, cam=False, **kw):
    runner, robot, cams, policy, clock = make(**kw)
    log = L.InferenceLog(str(tmp_path / "inference_log"), {"prompt": "pick up the shoe"}, cams if cam else None,
                         P.CAMERAS, runner.clock())
    stats = runner.run(seconds, log=log)
    log.close("time is up", stats)
    return log.folder, runner, robot, policy


def test_each_run_gets_the_next_numbered_folder(tmp_path):
    root = str(tmp_path / "inference_log")
    assert L.next_folder(root) == (os.path.join(root, "inference_1"), 1)
    assert L.next_folder(root)[1] == 2
    os.makedirs(os.path.join(root, "inference_7"))
    os.makedirs(os.path.join(root, "notes"))
    assert L.next_folder(root) == (os.path.join(root, "inference_8"), 8)


def test_a_run_is_recorded_tick_by_tick_with_every_inference(tmp_path):
    folder, runner, robot, policy = recorded_run(tmp_path, replan=15)
    assert os.path.basename(folder) == "inference_1"
    s = np.load(os.path.join(folder, "steps.npz"))
    ticks = robot.sent[:-1]                                                   # the last send: the hold at the end
    n = len(ticks)
    assert len(s["t"]) == n and s["state"].shape == s["action"].shape == (n, 16)
    assert s["t"][0] == pytest.approx(0.0) and s["t"][-1] == pytest.approx(3.0, abs=0.02)
    sent_q = np.array([x[1] for x in ticks])
    np.testing.assert_allclose(s["action"][:, P.ARM], sent_q, atol=1e-12)     # the command as sent
    np.testing.assert_allclose(s["action"][:, P.GRIP], [x[3] for x in ticks], atol=1e-12)
    np.testing.assert_allclose(s["action_velocity"][:, P.ARM], [x[2] for x in ticks], atol=1e-12)
    np.testing.assert_allclose(s["state"][:, P.ARM], sent_q, atol=1e-12)      # echo robot: it is where it was sent
    assert np.isnan(s["torque"]).all()                                        # the fake robot reports no torque
    assert s["chunk"][0] == -1 and s["chunk"][-1] == 5 and np.all(np.diff(s["chunk"]) >= 0)

    c = np.load(os.path.join(folder, "chunks.npz"))
    assert len(c["t_obs"]) == len(policy.obs) == 6 and list(c["used"]) == [1] * 6
    assert c["actions"].shape == (6, 50, 16) and list(c["n_actions"]) == [50] * 6
    for k, obs in enumerate(policy.obs):
        np.testing.assert_allclose(c["state"][k], obs["observation/state"], atol=1e-6)
        np.testing.assert_allclose(c["actions"][k, 0, P.ARM], INIT + 0.1 * (c["t_obs"][k]), atol=1e-5)
    assert np.all(c["t_answered"] >= c["t_obs"]) and np.all(c["frame_id"] >= 0)
    np.testing.assert_allclose(c["image_t"][:, 0], c["frame_id"][:, 0] / FPS, atol=2e-3)
    imgs = os.listdir(os.path.join(folder, "observations"))
    assert len(imgs) == 18 and {f"0005_{c}.jpg" for c in P.CAMERAS.values()} <= set(imgs)
    from PIL import Image
    saved = np.asarray(Image.open(os.path.join(folder, "observations", "0003_left_hand_cam.jpg")))
    sent = policy.obs[3]["observation/left_wrist_image"]                     # what the model got
    assert saved.shape == sent.shape and np.abs(saved.astype(int) - sent).max() <= 2

    meta = json.load(open(os.path.join(folder, "meta.json")))
    assert meta["prompt"] == "pick up the shoe" and meta["ended_by"] == "time is up"
    assert meta["state_names"][7] == "left_gripper" and meta["cameras"] == P.CAMERAS
    assert meta["numbers"]["inferences"] == 6 and meta["numbers"]["chunks_used"] == 6
    assert meta["numbers"]["runner"]["chunks"] == 6
    text = open(os.path.join(folder, "summary.txt")).read()
    assert "pick up the shoe" in text and "6 asked, 6 used" in text


def test_late_and_unanswered_chunks_are_marked(tmp_path):
    folder, *_ = recorded_run(tmp_path, seconds=3.5, delay=1.0)        # answers come after half their chunk
    c = np.load(os.path.join(folder, "chunks.npz"))
    assert (c["used"] == 0).sum() >= 2 and 1 not in c["used"]
    assert c["used"][-1] == -1 and np.isnan(c["actions"][-1]).all()     # asked, no answer before the end
    assert np.all(c["latency"][c["used"] == 0] == pytest.approx(1.0, abs=0.02))
    s = np.load(os.path.join(folder, "steps.npz"))
    assert np.all(s["chunk"] == -1)                                     # never followed a chunk


def test_measured_speed_and_torque_come_from_the_robot_state():
    ms = lambda i: types.SimpleNamespace(q=0.1 * i, dq=1.0 + i, tau_est=-2.0 * i)
    robot = types.SimpleNamespace(low_state=types.SimpleNamespace(motor_state=[ms(i) for i in range(14)]),
                                  gripper_state=types.SimpleNamespace(motor_state=[ms(20), ms(21)]))
    q, dq, tau = L.measured(robot)
    assert q[:7] == pytest.approx([0.1 * i for i in range(7)]) and q[7] == pytest.approx(2.0)
    assert dq[8:15] == pytest.approx([1.0 + i for i in range(7, 14)]) and dq[15] == pytest.approx(22.0)
    assert tau[15] == pytest.approx(-42.0)


def test_the_video_recorder_runs_and_stops_as_a_thread(tmp_path):
    import time
    clock = Clock()
    v = L._Videos(Cameras(clock), P.CAMERAS.values(), str(tmp_path / "videos"), t0=0.0, default_fps=FPS)
    v.start()
    for _ in range(5):                                                  # new frames while the thread polls
        clock.sleep(1 / FPS)
        time.sleep(0.02)
    info = v.finish()
    assert not v.is_alive() and not v.errors
    assert info["umi_head_cam"]["frames"] >= 3


def test_videos_have_every_camera_frame_in_order(tmp_path):
    clock = Clock()
    cams = Cameras(clock)
    v = L._Videos(cams, P.CAMERAS.values(), str(tmp_path / "videos"), t0=0.0, default_fps=FPS)
    for k in range(20):                                                 # one poll per camera frame ...
        if k != 7:                                                      # ... but frame 7 is missed
            v.poll()
        clock.sleep(1 / FPS)
    info = v.finish()
    assert set(info) == set(P.CAMERAS.values())
    f = np.load(str(tmp_path / "videos" / "frames.npz"))
    ids = f["umi_head_cam_frame_id"]
    assert len(ids) == 20 and list(ids[:7]) == list(range(7)) and ids[7] == 6 and ids[8] == 8   # 7 filled with 6
    np.testing.assert_allclose(f["umi_head_cam_t"][8], 8 / FPS, atol=2e-3)
    assert os.path.getsize(str(tmp_path / "videos" / "umi_head_cam.mp4")) > 0
