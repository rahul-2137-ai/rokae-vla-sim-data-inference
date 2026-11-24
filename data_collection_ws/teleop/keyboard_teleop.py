"""Keyboard teleop for the bimanual robot (ROKAE AR5 arms by default) through robot_sdk.

Terminal 1, the robot (from the project root):   ./rokae_sim.sh            (or --mobile for a moving base and lift)
Terminal 2, this program (from data_collection_ws):
    .venv/bin/python teleop/keyboard_teleop.py                  # ROKAE AR5
    .venv/bin/python teleop/keyboard_teleop.py --robot nero     # Nero arms (run_sim.py)

Keys (shown on screen too):
    q w e r t y u / a s d f g h j   joint 1..7 + / -  of the active arm      Tab  switch arm
    x / z  close / open gripper a step     c  toggle gripper open / closed
    - / =  smaller / bigger step           Space  stop      0  back to the start pose
    arrows  base forward/back/turn         , .  strafe      PgUp / PgDn  lift      Esc  quit

The arms start by holding the pose they are in. Every joint target moves smoothly (at most --speed rad/s) and stays
inside the joint limits. After you quit, the robot keeps holding the last command.
"""
import argparse
import curses
import math
import os
import threading
import time

from robot_sdk import ROBOTS, load_robot_config
from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import (BaseState_, GripperCmd_, GripperState_, HeightCmd_, LowCmd_,
                                               LowState_)
from robot_sdk.utils.thread import RecurrentThread
from teleop_core import ARM_NAMES, MINUS_KEYS, PLUS_KEYS, TeleopCore

BASE_DT = 0.05            # s: rt/cmd_vel and rt/control_height at 20 Hz (the base stops after 0.5 s without cmd_vel)
STALE_STATE = 0.5         # s without robot state before the screen warns


class TeleopNode:
    """robot_sdk side: reads the robot state, runs TeleopCore in a control loop and publishes the commands."""

    def __init__(self, cfg, rate=200.0, step=0.02, joint_speed=1.0):
        self.cfg, self.rate, self.step, self.joint_speed = cfg, rate, step, joint_speed
        self.core = None
        self.lock = threading.Lock()                   # guards core: keys arrive on the UI thread
        self.low_state = self.gripper_state = self.base_state = None
        self.state_time = None                         # time.monotonic() of the last rt/low_state
        self._loops, self._closed = [], False
        self._subs = []
        for topic, typ, handler in ((cfg.TOPIC_LOW_STATE, LowState_, self._on_low_state),
                                    (cfg.TOPIC_GRIPPER_STATE, GripperState_, self._on_gripper_state),
                                    (cfg.TOPIC_BASE_STATE, BaseState_, self._on_base_state)):
            sub = ChannelSubscriber(topic, typ); sub.Init(handler); self._subs.append(sub)
        self._pub_low = ChannelPublisher(cfg.TOPIC_LOW_CMD, LowCmd_); self._pub_low.Init()
        self._pub_grip = ChannelPublisher(cfg.TOPIC_GRIPPER_CMD, GripperCmd_); self._pub_grip.Init()
        self._pub_vel = ChannelPublisher(cfg.TOPIC_CMD_VEL, Twist_); self._pub_vel.Init()
        self._pub_height = ChannelPublisher(cfg.TOPIC_CONTROL_HEIGHT, HeightCmd_); self._pub_height.Init()
        self._low_cmd, self._grip_cmd = LowCmd_(), GripperCmd_()
        self._twist, self._height_cmd = Twist_(), HeightCmd_()

    # ---- state -------------------------------------------------------------------------------------------------------
    def _on_low_state(self, msg):
        self.low_state, self.state_time = msg, time.monotonic()

    def _on_gripper_state(self, msg):
        self.gripper_state = msg

    def _on_base_state(self, msg):
        self.base_state = msg

    def wait_for_state(self, timeout=5.0):
        """Wait for the arm and gripper state, then start the teleop from that pose. Raises TimeoutError."""
        t0 = time.monotonic()
        while self.low_state is None or self.gripper_state is None:
            if time.monotonic() - t0 > timeout:
                missing = [t for t, s in ((self.cfg.TOPIC_LOW_STATE, self.low_state),
                                          (self.cfg.TOPIC_GRIPPER_STATE, self.gripper_state)) if s is None]
                raise TimeoutError(f"no {' / '.join(missing)} from the robot within {timeout:g} s - is the robot "
                                   f"(./rokae_sim.sh or run_sim.py) running on the same DDS domain and interface?")
            time.sleep(0.01)
        q = [self.low_state.motor_state[i].q for i in range(self.cfg.NUM_MOTOR)]
        grip = [self.gripper_state.motor_state[g].q for g in range(self.cfg.NUM_GRIPPER)]
        self.core = TeleopCore(self.cfg, q, grip, step=self.step, joint_speed=self.joint_speed)

    # ---- commands ----------------------------------------------------------------------------------------------------
    def start(self):
        self._last = time.monotonic()
        self._loops = [RecurrentThread(interval=1.0 / self.rate, target=self._control_step, name="teleop_arms"),
                       RecurrentThread(interval=BASE_DT, target=self._base_step, name="teleop_base")]
        for loop in self._loops:
            loop.Start()

    def press(self, key):
        """Apply one key press (a character, or a curses key name such as 'KEY_UP')."""
        with self.lock:
            if self.base_state is not None:
                self.core.measured_height = self.base_state.height
            return self.core.handle_key(key, time.monotonic())

    def _control_step(self):
        now = time.monotonic()
        dt, self._last = min(max(now - self._last, 1e-4), 0.05), now
        with self.lock:
            q, dq, grip = self.core.step(dt)
        cfg = self.cfg
        for i, c in enumerate(self._low_cmd.motor_cmd):
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, q[i], dq[i], 0.0, cfg.JOINT_KP[i], cfg.JOINT_KD[i]
        for g, c in enumerate(self._grip_cmd.motor_cmd):
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, grip[g], 0.0, 0.0, cfg.GRIPPER_KP, cfg.GRIPPER_KD
        self._pub_low.Write(self._low_cmd)
        self._pub_grip.Write(self._grip_cmd)

    def _base_step(self):
        with self.lock:
            active, v, h = self.core.base_active, self.core.base_velocity(time.monotonic()), self.core.height_goal
        if active:                                     # the fixed-base AR5 sim ignores cmd_vel: stay quiet until used
            self._write_twist(*v)
        if h is not None:
            self._height_cmd.height = h
            self._pub_height.Write(self._height_cmd)

    def _write_twist(self, vx, vy, wz):
        self._twist.linear.x, self._twist.linear.y, self._twist.angular.z = vx, vy, wz
        self._pub_vel.Write(self._twist)

    def close(self):
        """Stop the loops and the base. The arms keep holding the last command."""
        if self._closed:
            return
        self._closed = True
        for loop in self._loops:
            loop.Shutdown()
        if self.core is not None and self.core.base_active:
            for _ in range(3):
                self._write_twist(0.0, 0.0, 0.0)
                time.sleep(0.01)
        for ch in self._subs + [self._pub_low, self._pub_grip, self._pub_vel, self._pub_height]:
            ch.Close()


# ---- terminal UI -----------------------------------------------------------------------------------------------------
HELP = [
    "q w e r t y u / a s d f g h j  joint + / -     Tab  switch arm      - / =  step size",
    "x / z  close / open gripper    c  toggle gripper     Space  stop     0  start pose",
    "arrows  base drive / turn      , .  strafe     PgUp / PgDn  lift     Esc  quit",
]


def draw(scr, node):
    cfg, core = node.cfg, node.core
    with node.lock:
        goal, grip_goal, arm = list(core.goal_q), list(core.grip_goal), core.arm
        step, msg, h_goal = core.step_size, core.message, core.height_goal
        v = core.base_velocity(time.monotonic())
    low, grip, base = node.low_state, node.gripper_state, node.base_state
    rows, cols = scr.getmaxyx()

    def put(y, x, text, attr=0):
        if 0 <= y < rows and x < cols - 1:
            try:
                scr.addnstr(y, x, text, cols - 1 - x, attr)
            except curses.error:
                pass

    scr.erase()
    put(0, 1, f"Keyboard teleop - {cfg.ROBOT_NAME}", curses.A_BOLD)
    put(0, 34, f"active arm: {ARM_NAMES[arm].upper()}   step {step:.3f} rad", curses.A_BOLD)
    put(2, 1, "joint  keys")
    for a, x in ((0, 15), (1, 39)):
        put(2, x, f"{ARM_NAMES[a].upper():<5} goal / now", curses.A_REVERSE if a == arm else curses.A_UNDERLINE)
    put(2, 63, "range [rad]")
    for k in range(7):
        y = 3 + k
        put(y, 1, f"J{k + 1}     {PLUS_KEYS[k]} / {MINUS_KEYS[k]}")
        for a, x in ((0, 15), (1, 39)):
            i = a * 7 + k
            now = f"{low.motor_state[i].q:+.3f}" if low else "  ?   "
            put(y, x, f"{goal[i]:+.3f} / {now}", curses.A_BOLD if a == arm else 0)
        lo, hi = cfg.JOINT_LIMITS[k]
        put(y, 63, f"{lo:+.2f} .. {hi:+.2f}")
    y = 11
    put(y, 1, "grip   x / z")
    for a, x in ((0, 15), (1, 39)):
        now = f"{grip.motor_state[a].q:+.3f}" if grip else "  ?   "
        put(y, x, f"{grip_goal[a]:+.3f} / {now}", curses.A_BOLD if a == arm else 0)
    put(y, 63, f"open {cfg.GRIPPER_OPEN:+.2f} .. {cfg.GRIPPER_CLOSED:+.2f}")
    if base:
        put(13, 1, f"base   x {base.x:+.2f}  y {base.y:+.2f}  yaw {math.degrees(base.yaw):+.0f} deg   "
                   f"cmd vx {v[0]:+.2f} vy {v[1]:+.2f} wz {v[2]:+.2f}")
        put(14, 1, f"lift   {base.height:.3f} m" + (f"   goal {h_goal:.3f} m" if h_goal is not None else ""))
    if cfg.ROBOT_NAME == "rokae":
        put(15, 1, "(base and lift move only in the mobile sim: ./rokae_sim.sh --mobile)", curses.A_DIM)
    for n, line in enumerate(HELP):
        put(17 + n, 1, line)
    stale = node.state_time is None or time.monotonic() - node.state_time > STALE_STATE
    if stale:
        put(21, 1, "NO ROBOT STATE - is the sim still running?", curses.A_REVERSE | curses.A_BOLD)
    else:
        put(21, 1, msg)
    scr.refresh()


ESCAPE_KEYS = {"A": "KEY_UP", "B": "KEY_DOWN", "C": "KEY_RIGHT", "D": "KEY_LEFT", "H": "KEY_HOME"}


def decode_escape(seq):
    """Key for the characters that followed an Esc which curses did not turn into a key itself (terminals that send
    arrows as 'Esc [ A' although curses expects 'Esc O A'). '' = the Esc key alone; None = ignore (Alt+key, F-keys),
    so an unknown sequence never quits the teleop."""
    if seq == "":
        return "\x1b"
    if len(seq) == 2 and seq[0] in "[O" and seq[1] in ESCAPE_KEYS:
        return ESCAPE_KEYS[seq[1]]
    return {"[5~": "KEY_PPAGE", "[6~": "KEY_NPAGE", "[Z": "KEY_BTAB"}.get(seq)


def read_key(scr):
    """Next key as a character or a curses key name ('KEY_UP'), None if no key within the timeout."""
    try:
        ch = scr.get_wch()
    except curses.error:
        return None
    if not isinstance(ch, str):
        return curses.keyname(ch).decode(errors="replace")
    if ch != "\x1b":
        return ch
    seq = ""                                           # the rest of an escape sequence arrives together with the Esc
    scr.nodelay(True)
    try:
        while len(seq) < 8:
            try:
                nxt = scr.get_wch()
            except curses.error:
                break
            seq += nxt if isinstance(nxt, str) else ""
    finally:
        scr.timeout(50)
    return decode_escape(seq)


def run_ui(scr, node):
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    scr.keypad(True)
    scr.timeout(50)                                    # redraw at least 20 times a second
    while not node.core.quit:
        draw(scr, node)
        key = read_key(scr)
        if key is not None:
            node.press(key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", choices=ROBOTS, default="rokae", help="which arms (default %(default)s)")
    ap.add_argument("--domain", type=int, default=None, help="DDS domain (default: the sim's, 1)")
    ap.add_argument("--interface", default=None, help="network interface (default: the sim's, lo)")
    ap.add_argument("--step", type=float, default=0.02, help="joint step per key press, rad (default %(default)s)")
    ap.add_argument("--speed", type=float, default=1.0, help="max joint speed, rad/s (default %(default)s)")
    ap.add_argument("--rate", type=float, default=200.0, help="arm command rate, Hz (default %(default)s)")
    args = ap.parse_args()
    cfg = load_robot_config(args.robot)
    domain = cfg.SIM_DOMAIN_ID if args.domain is None else args.domain
    interface = cfg.SIM_INTERFACE if args.interface is None else args.interface

    ChannelFactoryInitialize(domain, interface)
    node = TeleopNode(cfg, rate=args.rate, step=args.step, joint_speed=args.speed)
    print(f"waiting for the {cfg.ROBOT_NAME} robot state on DDS domain {domain} / {interface} ...")
    try:
        node.wait_for_state()
    except TimeoutError as e:
        node.close()
        raise SystemExit(str(e))
    node.start()
    os.environ.setdefault("ESCDELAY", "25")            # Esc quits at once instead of after curses' 1 s wait
    try:
        curses.wrapper(run_ui, node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
    print("teleop stopped - the robot keeps holding the last command")


if __name__ == "__main__":
    main()
