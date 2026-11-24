"""The accuracy report of a recorded session (analysis/ folder: README.md, accuracy.json, plots)."""
import json

import numpy as np
import pytest

from pico_teleop.accuracy import accuracy_report
from test_record import FWD, LEFT, UP, left_path, record_session


@pytest.fixture(scope="module")
def kin():
    from pico_teleop.kinematics import ArmKinematics
    return ArmKinematics()


@pytest.fixture(scope="module")
def report(tmp_path_factory, kin):
    path = left_path([FWD, LEFT, UP, -FWD - LEFT - UP])
    path += [path[-1]] * 100                                          # and 1 s with the hand held still
    folder = record_session(tmp_path_factory.mktemp("s") / "s", kin, path)
    return folder, accuracy_report(folder, kin)


def test_the_report_folder_has_a_readme_numbers_and_plots(report):
    folder, r = report
    out = folder / "analysis"
    assert (out / "README.md").exists()
    assert json.loads((out / "accuracy.json").read_text())["left"]["position_mm"]["total"]["p95"] == \
        pytest.approx(r["left"]["position_mm"]["total"]["p95"])
    pngs = sorted(p.name for p in out.glob("*.png"))
    assert len(pngs) >= 5
    readme = (out / "README.md").read_text()
    for png in pngs:
        assert png in readme                                          # every plot is shown in the README


def test_a_robot_that_reaches_every_command_has_no_robot_tracking_error(report):
    _, r = report
    assert r["left"]["position_mm"]["robot"]["max"] < 1e-6


def test_smooth_reachable_hand_motion_is_followed_within_a_few_mm(report):
    _, r = report
    left = r["left"]
    assert left["position_mm"]["total"]["p95"] < 12.0
    assert left["position_mm"]["total"]["median"] < 5.0
    assert left["reachable_share"] > 0.99
    assert left["held_still_mm"]["median"] < 1.0                     # hand held still: the gripper settles on it


def test_the_delay_estimate_is_positive_and_small(report):
    _, r = report
    assert 0 <= r["left"]["delay_ms"] <= 150


def test_the_stage_errors_are_all_reported(report):
    _, r = report
    assert set(r["left"]["position_mm"]) >= {"hand_smoothing", "ik", "joint_smoothing", "robot", "total"}
    assert set(r["left"]["angle_deg"]) >= {"ik", "total"}
