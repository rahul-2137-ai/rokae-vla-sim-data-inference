"""One-Euro smoothing of the hand poses: strong when the hand is still (tremor, tracking noise), light when it moves."""
import math

import numpy as np
import pytest

from pico_teleop.filters import PoseFilter
from pico_teleop.frames import rotvec

DT = 0.01


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_a_still_hand_comes_out_unchanged():
    f = PoseFilter(np.array([0.3, 0.1, 1.0]), rot_z(0.4))
    for _ in range(50):
        p, R = f(np.array([0.3, 0.1, 1.0]), rot_z(0.4), DT)
    assert p == pytest.approx([0.3, 0.1, 1.0])
    assert R == pytest.approx(rot_z(0.4))


def test_tracking_noise_on_a_still_hand_is_mostly_removed():
    rng = np.random.default_rng(0)
    p0 = np.array([0.3, 0.1, 1.0])
    f = PoseFilter(p0, np.eye(3))
    out = []
    for _ in range(500):
        noisy_p = p0 + rng.normal(0, 0.002, 3)                          # 2 mm of noise
        noisy_R = rot_z(rng.normal(0, 0.02))                            # ~1 deg of noise
        p, R = f(noisy_p, noisy_R, DT)
        out.append((p, np.linalg.norm(rotvec(R))))
    pos_err = np.array([np.linalg.norm(p - p0) for p, _ in out[100:]])
    rot_err = np.array([a for _, a in out[100:]])
    assert np.sqrt(np.mean(pos_err ** 2)) < 0.0007                     # ~ a third of the 3.5 mm noise norm
    assert np.sqrt(np.mean(rot_err ** 2)) < 0.006


def test_a_fast_hand_is_followed_with_little_delay():
    f = PoseFilter(np.zeros(3), np.eye(3))
    v = 0.5                                                             # 0.5 m/s, a brisk hand motion
    for k in range(1, 101):
        p, _ = f(np.array([v * k * DT, 0, 0]), np.eye(3), DT)
    assert v * 100 * DT - p[0] < 0.015                                  # less than 1.5 cm (30 ms) behind


def test_a_turning_hand_is_followed():
    f = PoseFilter(np.zeros(3), np.eye(3))
    for k in range(1, 101):
        _, R = f(np.zeros(3), rot_z(2.0 * k * DT), DT)                  # 2 rad/s
    assert np.linalg.norm(rotvec(R.T @ rot_z(2.0))) < 0.08


def test_a_repeated_frame_does_not_make_the_output_stall_and_jump():
    """The PICO sends ~88 frames/s into a 100 Hz loop: some ticks see the same frame twice."""
    f = PoseFilter(np.zeros(3), np.eye(3))
    xs = []
    for k in range(1, 201):
        sample = (k - k // 8) * DT * 0.3                                # every 8th tick repeats the last frame
        p, _ = f(np.array([sample, 0, 0]), np.eye(3), DT)
        xs.append(p[0])
    steps = np.diff(xs[100:])
    assert steps.min() > 0.3 * steps.mean()                             # it keeps moving through the repeats
