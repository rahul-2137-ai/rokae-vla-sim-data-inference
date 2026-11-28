"""Interpolation of the joint commands between control ticks, the idea of NVIDIA GR00T's G1 control loop
(gr00t_wbc InterpolationPolicy): each new command is reached one tick later, along a smooth path that is sent at the
robot's own control rate, so the robot's servo loop never sees the command jump.

The teleop computes a command every 10 ms (100 Hz); the robot's PD loop runs every 2 ms (500 Hz in the sim). Held as a
step, every command change kicks the motors, 100 times a second. Here, between two commands the robot gets a cubic
Hermite curve from where the command is now (position and speed) to the new command (its position and speed): the
position and the speed sent are both continuous. (G1 joins the commands with straight lines, which leaves the speed
jumping; our commands carry a smooth speed from the joint filter, so the curve can use it.) The price is one tick of
delay (10 ms).

Measured in the full sim scene on two recorded sessions, against holding each command: motor torque ripple above
30 Hz -65 % / -29 %, joint vibration above 8 Hz -5 % / -6 %; the gripper follows the commands 0.4 mm later on average.
"""
import numpy as np


class CommandInterpolator:
    """push(t, q, dq, grip) each control tick; at(t) any time in between gives the command to send now."""

    def __init__(self, period, lo=None, hi=None, min_period=0.002, max_period=0.1, smooth=0.1, grace=0.5):
        """period: expected time between push() calls (s); it then follows the measured time between them.
        lo / hi: joint limits the arm command is kept within (optional).
        grace: when the next command is late, the command goes on at its last speed for this many periods, then holds.
        """
        self.period = float(period)
        self.min_period, self.max_period, self.smooth, self.grace = min_period, max_period, smooth, grace
        self.lo = None if lo is None else np.asarray(lo, dtype=float)
        self.hi = None if hi is None else np.asarray(hi, dtype=float)
        self._t_push = None                    # time of the last push()
        self.t0 = None                         # the current segment: from (q0, v0, g0) at t0 ...
        self.T = self.period                   # ... to (q1, v1, g1) at t0 + T

    @property
    def started(self):
        return self.t0 is not None

    def push(self, t, q, dq, grip):
        """A new command at time t: it is reached one period after t, starting from the command at t."""
        q, dq, grip = (np.array(x, dtype=float) for x in (q, dq, grip))
        if self.t0 is None:                    # the first command: sent as it is
            self.q0, self.v0, self.g0 = q, np.zeros_like(q), grip
            self.q1, self.v1, self.g1 = q, np.zeros_like(q), grip
            self.t0 = self._t_push = t
            return
        gap = t - self._t_push
        self._t_push = t
        if self.min_period <= gap <= self.max_period:
            self.period += self.smooth * (gap - self.period)
        self.q0, self.v0, self.g0 = self._eval(t)
        self.q1, self.v1, self.g1 = q, dq, grip
        self.t0, self.T = t, self.period

    def at(self, t):
        """(q, dq, grip) to send at time t."""
        q, v, g = self._eval(t)
        if self.lo is not None:
            q = np.clip(q, self.lo, self.hi)
        return q, v, g

    def _eval(self, t):
        T = self.T
        s = (t - self.t0) / T
        if s <= 0.0:
            return self.q0.copy(), self.v0.copy(), self.g0.copy()
        if s >= 1.0:                           # the next command is late: go on at its speed for a moment, then hold
            tau = t - self.t0 - T
            if tau <= self.grace * T:
                return self.q1 + self.v1 * tau, self.v1.copy(), self.g1.copy()
            return self.q1 + self.v1 * (self.grace * T), np.zeros_like(self.v1), self.g1.copy()
        s2, s3 = s * s, s * s * s
        q = ((2 * s3 - 3 * s2 + 1) * self.q0 + (s3 - 2 * s2 + s) * T * self.v0
             + (-2 * s3 + 3 * s2) * self.q1 + (s3 - s2) * T * self.v1)
        v = ((6 * s2 - 6 * s) * (self.q0 - self.q1) / T + (3 * s2 - 4 * s + 1) * self.v0
             + (3 * s2 - 2 * s) * self.v1)
        return q, v, self.g0 + s * (self.g1 - self.g0)
