"""Record a teleop session for debugging: everything from the PICO to the robot, every control tick.

    ./tele_op.sh --record            -> debug_logs/<date_time>/meta.json + ticks.jsonl
    ./tele_op.sh --analyze debug_logs/<date_time>

ticks.jsonl has one JSON object per line, in time order:
  {"k": "tick", "t": s since start, "state": ..., "step_ms": ...,
   "xr":   {"stamp", "h", "l", "r": [x y z qx qy qz qw] raw PICO poses, "lt", "rt": triggers, "btn": [pressed]} or null,
   "cmd":  {"q": [14], "dq": [14], "g": [2]}                      what was sent to the robot
   "meas": {"q": [14], "g": [2], "tick": robot ms, "age": s}      what the robot reported
   "dbg":  {"left"/"right": {"target_p", "target_R" (9, row major), "q_ik", "ik_pos" m, "ik_rot" rad, "limited"},
            "grip": {...}}                                         only while the teleop is active
  {"k": "event", "t": ..., "event": "state" | "engage" | "marker", ...}
     engage: the anchors of a start: heading (rad) and per arm hand_p, hand_R (operator frame), ee_p, ee_R (torso frame)
     marker: the A button was pressed (number them while you test: "1 = forward, 2 = sideways, ...")
"""
import datetime
import json
import os
import time

import numpy as np

from pico_teleop import __version__
from pico_teleop import config as C


def _r(x):
    """JSON-ready value: numbers rounded to 6 decimals, arrays as (flat) lists."""
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)) and any(isinstance(v, str) for v in x):
        return list(x)
    if isinstance(x, (np.ndarray, list, tuple)):
        a = np.asarray(x)
        if a.dtype == bool:
            return a.ravel().tolist()
        return [round(float(v), 6) for v in a.ravel()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (float, np.floating, int, np.integer)):
        return round(float(x), 6)
    return x


def default_folder(root="debug_logs"):
    return os.path.join(root, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))


class Recorder:
    def __init__(self, folder, meta=None):
        self.folder = str(folder)
        os.makedirs(self.folder, exist_ok=True)
        config = {k: _r(getattr(C, k)) if not isinstance(getattr(C, k), str) else getattr(C, k)
                  for k in dir(C) if k.isupper()}
        config["START_BUTTONS"] = list(C.START_BUTTONS)
        info = {"created": datetime.datetime.now().isoformat(timespec="seconds"), "pico_teleop": __version__,
                "config": config, **(meta or {})}
        with open(os.path.join(self.folder, "meta.json"), "w") as f:
            json.dump(info, f, indent=1)
        self._f = open(os.path.join(self.folder, "ticks.jsonl"), "w", buffering=1 << 20)
        self._t0 = None
        self._state, self._engages, self._a_down, self.markers = None, 0, False, 0
        self._flushed = time.monotonic()

    def _write(self, obj):
        self._f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def _event(self, t, kind, **data):
        self._write({"k": "event", "t": round(t, 6), "event": kind, **_r(data)})

    def tick(self, now, frame, teleop, q, dq, grip, robot, step_ms=None):
        """Record one control tick. Returns messages worth showing (markers)."""
        shown = []
        if self._t0 is None:
            self._t0 = now
            self._event(0.0, "start", teleop_t0=getattr(teleop, "_t0", now) - now)   # for replay.py
        t = now - self._t0
        if teleop.state != self._state:
            self._state = teleop.state
            self._event(t, "state", state=teleop.state, message=teleop.message)
        if teleop.engage_count != self._engages:
            self._engages = teleop.engage_count
            info = teleop.engage_info
            self._event(t, "engage", heading=info["heading"], forward_scale=info.get("forward_scale", 1.0),
                        **{side: {k: (np.asarray(v).ravel()) for k, v in info[side].items()} for side in ("left", "right")})
        a_down = bool(frame is not None and frame.buttons.get("A", False))
        if a_down and not self._a_down:
            self.markers += 1
            self._event(t, "marker", n=self.markers)
            shown.append(f"marker {self.markers}")
        self._a_down = a_down

        xr = None
        if frame is not None:
            xr = {"stamp": int(frame.stamp_ns), "h": _r(frame.head_pose), "l": _r(frame.left_pose),
                  "r": _r(frame.right_pose), "lt": _r(frame.left_trigger), "rt": _r(frame.right_trigger),
                  "btn": [b for b, v in frame.buttons.items() if v],
                  "la": _r(frame.left_axis), "ra": _r(frame.right_axis)}
        tick_fn = getattr(robot, "state_tick", None)
        meas = {"q": _r(robot.arm_q()), "g": _r(robot.gripper_q()), "tick": tick_fn() if tick_fn else None,
                "age": _r(min(robot.state_age(), 1e6))}
        dbg = None
        if teleop.debug:
            dbg = {}
            for side in ("left", "right"):
                d = teleop.debug.get(side)
                if d is not None:
                    dbg[side] = {"target_p": _r(d["target_p"]), "target_R": _r(d["target_R"]), "q_ik": _r(d["q_ik"]),
                                 "ik_pos": _r(d["ik_pos"]), "ik_rot": _r(d["ik_rot"]), "limited": _r(d["limited"])}
            if "grip" in teleop.debug:
                dbg["grip"] = teleop.debug["grip"]
        self._write({"k": "tick", "t": round(t, 6), "state": teleop.state,
                     "step_ms": None if step_ms is None else round(step_ms, 3), "xr": xr,
                     "cmd": {"q": _r(q), "dq": _r(dq), "g": _r(grip)}, "meas": meas, "dbg": dbg})
        if now - self._flushed > 1.0:
            self._f.flush()
            self._flushed = now
        return shown

    def close(self):
        if not self._f.closed:
            self._f.close()
