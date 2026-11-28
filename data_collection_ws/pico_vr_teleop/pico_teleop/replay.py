"""Replay a recorded teleop session (record.py) through the current teleop code, and record the result.

    python -m pico_teleop.replay debug_logs/<date_time>                    offline: no robot (it reaches every command),
                                                                           shows what the current IK makes of the hands
    python -m pico_teleop.replay debug_logs/<date_time> --sim --domain 11  live: against a running sim, in real time

The recorded PICO frames (poses, triggers, buttons - so also every start/stop and marker) are fed in at their recorded
times. The result goes to <recording>_replay_<date_time>/ (or --out) and is analysed like a recording.
"""
import argparse
import bisect
import datetime
import json
import os
import sys
import time

import numpy as np

from pico_teleop import config as C
from pico_teleop.xr import BUTTONS, XrFrame


def _ticks(folder):
    rows = []
    with open(os.path.join(str(folder), "ticks.jsonl")) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    events = [r for r in rows if r["k"] == "event"]
    return [r for r in rows if r["k"] == "tick"], events


def _frame(xr):
    if xr is None:
        return None
    pressed = set(xr["btn"])
    return XrFrame(stamp_ns=xr["stamp"], head_pose=xr["h"], left_pose=xr["l"], right_pose=xr["r"],
                   left_trigger=xr["lt"], right_trigger=xr["rt"], buttons={b: b in pressed for b in BUTTONS},
                   left_axis=xr.get("la", [0.0, 0.0]), right_axis=xr.get("ra", [0.0, 0.0]))


class ReplaySource:
    """Stands in for XrSource: read() returns the recorded frame for the time since the first read()."""

    def __init__(self, folder, clock=time.monotonic):
        ticks, _ = _ticks(folder)
        self.times = [r["t"] for r in ticks]
        self.frames = [_frame(r["xr"]) for r in ticks]
        self.duration = self.times[-1] if self.times else 0.0
        self.clock, self._t0 = clock, None

    def read(self):
        now = self.clock()
        if self._t0 is None:
            self._t0 = now
        i = max(0, bisect.bisect_right(self.times, now - self._t0) - 1)
        return self.frames[i] if self.frames[i] is not None else XrFrame()

    def close(self):
        pass


class EchoRobot:
    """A robot that reaches every command at once: replay results then show the IK alone."""

    def __init__(self, q, g):
        self.q, self.g = list(q), list(g)

    def send(self, q, dq, grip):
        self.q, self.g = list(q), list(grip)

    def arm_q(self):
        return self.q

    def gripper_q(self):
        return self.g

    def state_age(self):
        return 0.0


def _out_folder(folder, out):
    if out:
        return str(out)
    return f"{str(folder).rstrip('/')}_replay_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"


def replay_offline(folder, out=None, kin=None):
    """Feed the recording through Teleop as fast as possible (no robot). Returns the output folder."""
    from pico_teleop.kinematics import ArmKinematics
    from pico_teleop.record import Recorder
    from pico_teleop.teleop import Teleop

    ticks, events = _ticks(folder)
    kin = kin or ArmKinematics()
    start = next((e for e in events if e["event"] == "start"), None)
    offset = start["teleop_t0"] if start else 0.0
    q0, g0 = ticks[0]["meas"]["q"], ticks[0]["meas"]["g"]
    teleop = Teleop(kin, q0, g0, now=offset)
    robot = EchoRobot(q0, g0)
    out = _out_folder(folder, out)
    rec = Recorder(out, meta={"replay_of": str(folder), "mode": "offline"})
    for r in ticks:
        frame = _frame(r["xr"])
        t0 = time.perf_counter()
        q, dq, g = teleop.step(r["t"], frame)
        step_ms = (time.perf_counter() - t0) * 1e3
        robot.send(q, dq, g)
        rec.tick(r["t"], frame, teleop, q, dq, g, robot, step_ms)
    rec.close()
    return out


def replay_sim(folder, out, domain, interface, send_rate=None):
    """Feed the recording in real time to a running robot (sim) through the normal control loop.
    send_rate: as RobotIO's (default config.SEND_RATE; 0 = no interpolation between ticks)."""
    from robot_sdk import rokae_config
    from robot_sdk.core.channel import ChannelFactoryInitialize
    from pico_teleop.cli import run_loop
    from pico_teleop.kinematics import ArmKinematics
    from pico_teleop.record import Recorder
    from pico_teleop.robot import RobotIO
    from pico_teleop.teleop import Teleop

    ChannelFactoryInitialize(domain, interface)
    robot = RobotIO(rokae_config, send_rate=send_rate)
    q, g = robot.wait_for_state()
    source = ReplaySource(folder)
    teleop = Teleop(ArmKinematics(), q, g, now=time.monotonic())
    out = _out_folder(folder, out)
    rec = Recorder(out, meta={"replay_of": str(folder), "mode": "sim", "domain": domain, "interface": interface,
                              "send_rate": C.SEND_RATE if send_rate is None else send_rate})
    try:
        run_loop(robot, source, teleop, duration=source.duration + 1.0, recorder=rec)
    finally:
        rec.close()
        robot.close()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--out", default=None, help="output folder (default: <recording>_replay_<date_time>)")
    ap.add_argument("--sim", action="store_true", help="replay in real time against a running robot (sim)")
    ap.add_argument("--domain", type=int, default=11, help="--sim: DDS domain of the robot (default %(default)s)")
    ap.add_argument("--interface", default="lo", help="--sim: network interface (default %(default)s)")
    ap.add_argument("--send-rate", type=float, default=None,
                    help=f"--sim: commands sent per second, interpolated (default {C.SEND_RATE:g}; 0 = off)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    out = replay_sim(args.recording, args.out, args.domain, args.interface, args.send_rate) if args.sim else \
        replay_offline(args.recording, args.out)
    print(f"replay recorded to {out}/\n")
    from pico_teleop import analyze
    analyze.main([out] + (["--no-plots"] if args.no_plots else []))


if __name__ == "__main__":
    sys.exit(main())
