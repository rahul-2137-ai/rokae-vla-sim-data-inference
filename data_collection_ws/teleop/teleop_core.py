"""Keyboard teleop logic for the bimanual robot: keys -> joint, gripper, base and lift targets.

No DDS and no terminal here, so it can be tested on its own; keyboard_teleop.py wires it to robot_sdk and curses.

How a key press moves an arm:
  - each press moves the *goal* of one joint by `step` rad (holding a key repeats it, about 30 times a second);
  - step(dt), called by the control loop, moves the *command* toward the goal at no more than `joint_speed` rad/s
    and reports that speed as velocity feed-forward, so the arm moves smoothly instead of jumping;
  - goals stay `LIMIT_MARGIN` inside the joint limits, and at most `MAX_LEAD` ahead of the command, so the arm stops
    soon after a key is released even if it was lagging.

Keys (letters work with caps lock too):
    q w e r t y u    joint 1..7 +   of the active arm
    a s d f g h j    joint 1..7 -
    Tab              switch active arm (left <-> right)
    x / z            close / open the active gripper a step;  c  toggle it fully open / closed
    - / =            halve / double the step size
    Space            stop: arms hold where they are, base stops
    0                go back to the start pose (both arms and grippers)
    arrow keys       base forward / back / turn left / turn right;  , and .  strafe left / right
    PgUp / PgDn      lift up / down
    Esc              quit
"""

PLUS_KEYS = "qwertyu"
MINUS_KEYS = "asdfghj"

LIMIT_MARGIN = 0.01                 # rad kept clear of each joint limit
MAX_LEAD = 0.25                     # rad the goal may run ahead of the command
STEP_MIN, STEP_MAX = 0.005, 0.2     # rad, bounds of the joint step size
GRIP_STEP = 0.04                    # rad per gripper key press
BASE_LINEAR, BASE_ANGULAR = 0.25, 0.5    # m/s and rad/s while a base key is held
BASE_HOLD = 0.6                     # s a base key keeps driving (covers the keyboard's auto-repeat delay)
LIFT_STEP = 0.02                    # m per lift key press

BASE_KEYS = {
    "KEY_UP": (BASE_LINEAR, 0.0, 0.0), "KEY_DOWN": (-BASE_LINEAR, 0.0, 0.0),
    "KEY_LEFT": (0.0, 0.0, BASE_ANGULAR), "KEY_RIGHT": (0.0, 0.0, -BASE_ANGULAR),
    ",": (0.0, BASE_LINEAR, 0.0), ".": (0.0, -BASE_LINEAR, 0.0),
}
ARM_NAMES = ("left", "right")


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class TeleopCore:
    def __init__(self, cfg, q_start, grip_start, step=0.02, joint_speed=1.0, grip_speed=2.0):
        """cfg: robot_sdk.robot_config or rokae_config. q_start: the 14 measured arm joints, grip_start: the 2 grippers."""
        self.cfg = cfg
        self.joint_speed, self.grip_speed = joint_speed, grip_speed
        self.step_size = step
        self.q_start, self.grip_start = list(q_start), list(grip_start)
        self.goal_q, self.cmd_q = list(q_start), list(q_start)
        self.grip_goal, self.grip_cmd = list(grip_start), list(grip_start)
        self.arm = 0                                    # 0 = left, 1 = right
        self.measured_height = None                     # set from rt/base_state by the caller
        self.height_goal = None                         # None until a lift key is pressed
        self.base_active = False                        # True once a base key was pressed
        self._base_vel, self._base_t = (0.0, 0.0, 0.0), float("-inf")
        self.quit = False
        self.message = ""

    # ---- keys --------------------------------------------------------------------------------------------------------
    def handle_key(self, key, now):
        """Apply one key press at time `now` (s). Returns False for keys that do nothing."""
        if len(key) == 1 and key.isalpha():
            key = key.lower()
        if key in PLUS_KEYS or key in MINUS_KEYS:
            if key in PLUS_KEYS:
                self._move_joint(PLUS_KEYS.index(key), +1)
            else:
                self._move_joint(MINUS_KEYS.index(key), -1)
        elif key in ("\t", "KEY_BTAB"):
            self.arm = 1 - self.arm
            self.message = f"active arm: {ARM_NAMES[self.arm]}"
        elif key in ("x", "z"):
            g = self.arm
            self.grip_goal[g] = self._clip_grip(self.grip_goal[g] + (GRIP_STEP if key == "x" else -GRIP_STEP))
        elif key == "c":
            g, lo, hi = self.arm, self.cfg.GRIPPER_OPEN, self.cfg.GRIPPER_CLOSED
            self.grip_goal[g] = lo if self.grip_goal[g] > (lo + hi) / 2 else hi
        elif key in ("-", "_"):
            self.step_size = max(STEP_MIN, self.step_size / 2)
        elif key in ("=", "+"):
            self.step_size = min(STEP_MAX, self.step_size * 2)
        elif key == " ":
            self.goal_q, self.grip_goal = list(self.cmd_q), list(self.grip_cmd)
            self._base_vel = (0.0, 0.0, 0.0)
            self.message = "stopped"
        elif key in ("0", "KEY_HOME"):
            self.goal_q, self.grip_goal = list(self.q_start), list(self.grip_start)
            self.message = "going back to the start pose"
        elif key in BASE_KEYS:
            self._base_vel, self._base_t, self.base_active = BASE_KEYS[key], now, True
        elif key in ("KEY_PPAGE", "KEY_NPAGE"):
            self._move_lift(LIFT_STEP if key == "KEY_PPAGE" else -LIFT_STEP)
        elif key == "\x1b":
            self.quit = True
        else:
            return False
        return True

    def _move_joint(self, k, sign):
        i = self.arm * 7 + k
        lo, hi = self.cfg.JOINT_LIMITS[i]
        lo, hi = lo + LIMIT_MARGIN, hi - LIMIT_MARGIN
        goal = _clip(self.goal_q[i] + sign * self.step_size, self.cmd_q[i] - MAX_LEAD, self.cmd_q[i] + MAX_LEAD)
        self.goal_q[i] = _clip(goal, lo, hi)
        self.message = f"{ARM_NAMES[self.arm]} J{k + 1} at its limit" if goal != self.goal_q[i] else ""

    def _clip_grip(self, q):
        return _clip(q, self.cfg.GRIPPER_OPEN, self.cfg.GRIPPER_CLOSED)

    def _move_lift(self, dh):
        start = self.height_goal if self.height_goal is not None else self.measured_height
        if start is None:
            self.message = "lift: no rt/base_state yet"
            return
        self.height_goal = _clip(start + dh, self.cfg.HEIGHT_MIN, self.cfg.HEIGHT_MAX)

    # ---- control loop ------------------------------------------------------------------------------------------------
    def step(self, dt):
        """Advance the commands by dt seconds. Returns (arm q[14], arm dq[14], gripper q[2])."""
        dq = []
        for i in range(len(self.cmd_q)):
            d = _clip(self.goal_q[i] - self.cmd_q[i], -self.joint_speed * dt, self.joint_speed * dt)
            self.cmd_q[i] += d
            dq.append(d / dt)
        for g in range(len(self.grip_cmd)):
            self.grip_cmd[g] += _clip(self.grip_goal[g] - self.grip_cmd[g], -self.grip_speed * dt, self.grip_speed * dt)
        return list(self.cmd_q), dq, list(self.grip_cmd)

    def base_velocity(self, now):
        """(vx, vy, wz) for rt/cmd_vel: the last base key's velocity while it keeps repeating, else zero."""
        return self._base_vel if now - self._base_t <= BASE_HOLD else (0.0, 0.0, 0.0)
