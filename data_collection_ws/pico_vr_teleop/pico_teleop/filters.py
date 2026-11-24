"""Smoothing of the hand poses before they drive the arms: a One-Euro filter (Casiez et al., CHI 2012), the usual
choice for VR hand tracking.

It is a low-pass filter whose cut-off rises with the hand's speed: a still or slow hand is smoothed strongly (no
tremor, tracking noise or frame-timing stutter reaches the robot), a fast hand only lightly (little delay). The PICO
sends ~88 frames/s into the 100 Hz control loop, so some ticks repeat a frame; the filter runs every tick and keeps
the output moving smoothly through those repeats.
"""
import math

import numpy as np

from pico_teleop import config as C
from pico_teleop.frames import rotvec


def _alpha(cutoff_hz, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


def rot_exp(v):
    """Rotation matrix of a rotation vector (axis * angle)."""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class PoseFilter:
    """One-Euro filter for a pose (position + rotation matrix), started at a given pose."""

    def __init__(self, p0, R0, min_cutoff=None, beta=None, rot_min_cutoff=None, rot_beta=None, d_cutoff=None):
        """Settings default to config.FILTER_* (read now, so they can be changed at run time)."""
        pick = lambda v, name: getattr(C, name) if v is None else v
        self.p, self.R = np.array(p0, dtype=float), np.array(R0, dtype=float)
        self.v, self.w = np.zeros(3), np.zeros(3)                     # filtered linear / angular speed
        self.min_cutoff, self.beta = pick(min_cutoff, "FILTER_MIN_CUTOFF"), pick(beta, "FILTER_BETA")
        self.rot_min_cutoff = pick(rot_min_cutoff, "FILTER_ROT_MIN_CUTOFF")
        self.rot_beta, self.d_cutoff = pick(rot_beta, "FILTER_ROT_BETA"), pick(d_cutoff, "FILTER_D_CUTOFF")

    def __call__(self, p, R, dt):
        """Filtered (position, rotation) after a new sample taken dt seconds after the last one."""
        dt = max(dt, 1e-4)
        a_d = _alpha(self.d_cutoff, dt)
        dp = np.asarray(p, dtype=float) - self.p
        self.v += a_d * (dp / dt - self.v)
        self.p = self.p + _alpha(self.min_cutoff + self.beta * np.linalg.norm(self.v), dt) * dp
        dr = rotvec(self.R.T @ np.asarray(R, dtype=float))             # turn from the filtered to the new pose
        self.w += a_d * (dr / dt - self.w)
        self.R = self.R @ rot_exp(_alpha(self.rot_min_cutoff + self.rot_beta * np.linalg.norm(self.w), dt) * dr)
        return self.p.copy(), self.R.copy()
