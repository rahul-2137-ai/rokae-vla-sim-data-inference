"""The teleop state machine: start pose -> wait for the PICO -> ready <-> active (hands drive the grippers) <-> paused.

    moving_to_start   the arms move smoothly to config.INIT_POSE, the grippers open (buttons are ignored)
    returning_to_start  after the stop combo (STOP_ACTION "home"): back to the start pose, grippers unchanged
    waiting_for_pico  holding the start pose until the PICO sends data
    ready             holding; press the start combo (LEFT MENU + RIGHT TRIGGER) to begin
    active            each gripper follows its hand's motion since the combo press (IK), the triggers close the grippers
    paused            holding where the arms are; the combo starts again from there (no jump)

The right trigger is both in the combo and the right gripper's control, so: while the combo's other button (LEFT MENU)
is held, that trigger leaves its gripper alone; and after every start each gripper holds until its trigger reaches its
position (or passes it) - for the right trigger, only after the pull that started the teleop has been let go. Starting
or stopping therefore never opens or closes a gripper, and restarting while holding an object does not drop it.

Teleop is pure logic: step(now, xr_frame) returns the joint commands; cli.py feeds it from the PICO and the robot.
"""
import math

import numpy as np

from robot_sdk import rokae_config
from pico_teleop import config as C
from pico_teleop.filters import PoseFilter
from pico_teleop.frames import RelativeMapper, rot_z, rotvec, xr_pose_to_op, yaw_of
from pico_teleop.xr import ComboToggle

SIDES = (("left", slice(0, 7)), ("right", slice(7, 14)))


def _hands_tracked(xr):
    """Both controller poses are real: the SDK reports all zeros (no valid quaternion) for a controller without one."""
    return all(sum(v * v for v in pose[3:7]) > 0.5 for pose in (xr.left_pose, xr.right_pose))


class Teleop:
    def __init__(self, kin, q_now, grip_now, now, cfg=rokae_config, start_buttons=C.START_BUTTONS,
                 scale=C.POS_SCALE, forward_scale=1.0):
        """kin: ArmKinematics. q_now / grip_now: the measured 14 arm joints and 2 grippers. now: time in s."""
        self.kin, self.cfg = kin, cfg
        self.q = np.array(q_now, dtype=float)
        self.grip = np.array(grip_now, dtype=float)
        self._last = now
        self._plan_move(now, np.full(2, cfg.GRIPPER_OPEN))
        self.combo = ComboToggle(start_buttons)
        self.mappers = {side: RelativeMapper(scale) for side, _ in SIDES}
        self.filters = {}
        self.forward_scale = forward_scale             # extra scale on the operator's forward (reach calibration)
        self.calibrated, self.calibration_count = False, 0
        self._cal = None                               # a reach calibration in progress (B held)
        self._stamp, self._stamp_time = 0, None
        self.state, self.message = "moving_to_start", f"moving to the start pose ({self._T:.1f} s)"
        self.debug = {}                                # what the last step computed (for record.py)
        self.base_cmd = (0.0, 0.0, 0.0)                # (vx, vy, wz) for rt/cmd_vel, from the joysticks
        self.base_used = False                         # True once a joystick moved the base
        self.measured_height = None                    # lift height from rt/base_state (set by the caller)
        self.lift_target = None                        # rt/control_height, None until Y or X is pressed
        self.engage_count, self.engage_info = 0, None  # anchors of the last start (for record.py)
        self.stop_count = 0                            # stops by the combo or stop() (not by a lost PICO; dataset.py)

    def _pico_fresh(self, now, xr):
        if xr is not None and xr.stamp_ns > 0 and xr.stamp_ns != self._stamp:
            self._stamp, self._stamp_time = xr.stamp_ns, now
        return self._stamp_time is not None and now - self._stamp_time <= C.XR_STALE

    def step(self, now, xr):
        """Advance to time `now` with the latest PICO frame (or None). Returns (q[14], dq[14], gripper q[2])."""
        dt = max(now - self._last, 1e-6)
        self._last = now
        fresh = self._pico_fresh(now, xr)
        pressed = self.combo.update(xr.buttons) if (xr is not None and fresh) else False
        q_prev = self.q.copy()
        dq = None
        self.debug = {}
        if self.state in ("moving_to_start", "returning_to_start"):
            dq = self._move_to_start(now, fresh)
        elif self.state in ("waiting_for_pico", "ready", "paused"):
            if not fresh:
                if self.state == "ready":
                    self.state, self.message = "waiting_for_pico", "waiting for the PICO (no data from it)"
                elif self.state == "paused":
                    self.message = "stopped: lost the PICO (no new data) - holding"
            elif self.state == "waiting_for_pico":
                self.state, self.message = "ready", "PICO connected - hold your hands like the robot, press the combo"
            elif pressed and not _hands_tracked(xr):
                self.message = "cannot start: a controller is not tracked - wake both controllers, press again"
            elif pressed:
                self._engage(xr)
                self.state, self.message = "active", "teleop running - press the combo again to stop"
            elif "lost" in self.message:
                self.message = "PICO back - holding; press the combo to continue"
            else:
                self._calibrate_reach(xr)
        elif self.state == "active":
            if not fresh:
                self.state, self.message = "paused", "stopped: lost the PICO (no new data) - holding"
            elif pressed:
                self.stop(now)
            elif not _hands_tracked(xr):
                self.state, self.message = "paused", "stopped: lost a controller's tracking - holding"
            else:
                self._follow(xr, dt)
                dq = self._v_cmd.copy()
        if dq is None:
            dq = (self.q - q_prev) / dt
        self._base_and_lift(xr if self.state == "active" else None, dt)
        return self.q.copy(), dq, self.grip.copy()

    def stop(self, now, reason="stopped"):
        """Stop the running teleop as the combo does: back to the start pose (STOP_ACTION "home", grippers unchanged)
        or hold. Does nothing unless the teleop is active."""
        if self.state != "active":
            return
        self.stop_count += 1
        if C.STOP_ACTION == "home":
            self._plan_move(now, self.grip)                            # the grippers stay as they are
            self.state, self.message = "returning_to_start", f"{reason} - going back to the start pose ({self._T:.1f} s)"
        else:
            self.state, self.message = "paused", f"{reason} - holding; press the combo to continue"

    def _base_and_lift(self, xr, dt):
        """Joysticks -> base velocity, Y / X -> lift up / down; all still while the teleop is not running."""
        if xr is None:
            self.base_cmd = (0.0, 0.0, 0.0)
            return
        def dz(v):
            return 0.0 if abs(v) < C.BASE_DEADZONE else math.copysign((abs(v) - C.BASE_DEADZONE) / (1 - C.BASE_DEADZONE), v)
        lx, ly = (xr.left_axis + [0.0, 0.0])[:2]
        rx = (xr.right_axis + [0.0])[0]
        self.base_cmd = (dz(ly) * C.BASE_MAX_LINEAR, dz(-lx) * C.BASE_MAX_LINEAR, dz(-rx) * C.BASE_MAX_ANGULAR)
        self.base_used = self.base_used or any(self.base_cmd)
        up, down = xr.buttons.get("Y", False), xr.buttons.get("X", False)
        start = self.lift_target if self.lift_target is not None else self.measured_height
        if (up != down) and start is not None:
            h = start + (C.LIFT_SPEED if up else -C.LIFT_SPEED) * dt
            self.lift_target = min(max(h, self.cfg.HEIGHT_MIN), self.cfg.HEIGHT_MAX)

    def _plan_move(self, now, grip_to):
        """A smooth joint move from the current command to the start pose (and the grippers to grip_to)."""
        self._q_from, self._grip_from = self.q.copy(), self.grip.copy()
        self._q_to, self._grip_to = np.array(C.INIT_POSE, dtype=float), np.array(grip_to, dtype=float)
        self._t0 = now
        self._T = max(C.INIT_MOVE_MIN_TIME, float(np.max(np.abs(self._q_to - self._q_from))) / C.INIT_MOVE_SPEED)

    def _move_to_start(self, now, fresh):
        s = min(1.0, (now - self._t0) / self._T + 1e-9)            # (+1e-9: round-off, e.g. in replay.py)
        a = 0.5 - 0.5 * math.cos(math.pi * s)                      # smooth start and stop
        da = 0.5 * math.pi * math.sin(math.pi * s) / self._T
        self.q = self._q_from + a * (self._q_to - self._q_from)
        self.grip = self._grip_from + a * (self._grip_to - self._grip_from)
        if s >= 1.0:
            self.q, self.grip = self._q_to.copy(), self._grip_to.copy()
            back = self.state == "returning_to_start"
            if fresh:
                self.state, self.message = "ready", ("back at the start pose - press the combo to start again" if back
                                                     else "at the start pose - hold your hands like the robot, press the combo")
            else:
                self.state, self.message = "waiting_for_pico", "at the start pose - waiting for the PICO to connect"
        return da * (self._q_to - self._q_from)

    def _engage(self, xr):
        _, R_head = xr_pose_to_op(xr.head_pose)
        heading = yaw_of(R_head)
        anchors = {}
        for (side, cols), pose in zip(SIDES, (xr.left_pose, xr.right_pose)):
            hand_p, hand_R = xr_pose_to_op(pose)
            ee_p, ee_R = self.kin.fk(side, self.q[cols])
            self.mappers[side].forward_scale = self.forward_scale
            self.mappers[side].engage(hand_p, hand_R, heading, ee_p, ee_R)
            anchors[side] = {"hand_p": hand_p, "hand_R": hand_R, "ee_p": ee_p, "ee_R": ee_R}
            self.filters[side] = PoseFilter(hand_p, hand_R)            # smoothing starts at the hand: no jump
        self._q_ik = self.q.copy()                     # the IK's own state; self.q is the smoothed command
        self._v_cmd = np.zeros_like(self.q)            # velocity of the smoothed command (sent as feed-forward)
        self._u_prev, self._u_dot = self.q.copy(), np.zeros_like(self.q)   # the IK's speed, low-passed
        self.engage_count += 1
        self.engage_info = {"heading": heading, "forward_scale": self.forward_scale, **anchors}
        self._grip_live = [False, False]               # each gripper waits for its trigger to reach it ...
        self._grip_prev_target = [None, None]
        self._grip_wait_release = [f"{side}_trigger" in self.combo.buttons for side, _ in SIDES]   # ... after the
        #                                                    combo's own trigger pull has been let go

    def _calibrate_reach(self, xr):
        """Hold CALIBRATE_BUTTON, push both hands straight forward as far as you can, release: the forward scale
        becomes the robot's forward reach divided by yours, so your full reach is the robot's full reach."""
        held = xr.buttons.get(C.CALIBRATE_BUTTON, False)
        if held and self._cal is None:
            heading = yaw_of(xr_pose_to_op(xr.head_pose)[1])
            self._cal = {"H": rot_z(-heading), "p0": [xr_pose_to_op(p)[0] for p in (xr.left_pose, xr.right_pose)],
                         "max": [0.0, 0.0]}
            self.message = "reach calibration: push both hands straight forward as far as you can, then release"
        elif held:
            for k, pose in enumerate((xr.left_pose, xr.right_pose)):
                fwd = (self._cal["H"] @ (xr_pose_to_op(pose)[0] - self._cal["p0"][k]))[0]
                self._cal["max"][k] = max(self._cal["max"][k], fwd)
        elif self._cal is not None:
            human = float(np.mean(self._cal["max"]))
            self._cal = None
            if human < C.CALIBRATE_MIN_REACH:
                self.message = f"reach calibration ignored: hands went only {human * 100:.0f} cm forward - try again"
                return
            robot = self.kin.forward_reach()
            self.forward_scale = float(np.clip(robot / human, 0.5, 3.0))
            self.calibrated, self.calibration_count = True, self.calibration_count + 1
            self.message = (f"forward scale {self.forward_scale:.2f}: your reach {human * 100:.0f} cm -> robot reach "
                            f"{robot * 100:.0f} cm. Press the combo to start")

    def _follow(self, xr, dt):
        """Gripper targets from the (smoothed) hands, then one end-effector tracking step (Pinocchio + pink)."""
        targets = {side: self.mappers[side].target(*self.filters[side](*xr_pose_to_op(pose), dt))
                   for (side, _), pose in zip(SIDES, (xr.left_pose, xr.right_pose))}
        q_new = self.kin.track(self._q_ik, targets, dt)
        max_step = C.JOINT_SPEED * dt
        step = np.clip(q_new - self._q_ik, -max_step, max_step)      # the QP already keeps to this; a safety net
        self._q_ik = self._q_ik + step
        for side, cols in SIDES:
            p_t, R_t = targets[side]
            p_new, R_new = self.kin.fk(side, self._q_ik[cols])
            self.debug[side] = {"target_p": p_t, "target_R": R_t, "q_ik": self._q_ik[cols].copy(),
                                "ik_pos": float(np.linalg.norm(p_t - p_new)),
                                "ik_rot": float(np.linalg.norm(rotvec(R_t @ R_new.T))),
                                "limited": np.abs(step[cols]) >= 0.999 * max_step}
        self._smooth_command(dt)
        self._grippers(xr, dt)

    def _smooth_command(self, dt):
        """The command follows the IK through a critically damped 2nd-order filter (JOINT_SMOOTH_HZ): continuous
        speed, no jerks for the robot to shake at, and a smooth speed to send as feed-forward (finite differences of
        the command would pass every ripple on). The IK's own speed, low-passed at JOINT_SMOOTH_FF_HZ, is fed forward
        so steady moves are followed without the filter's delay, while the jitter above it is still removed. Its
        speed is kept within JOINT_SPEED."""
        if C.JOINT_SMOOTH_HZ <= 0:
            self._v_cmd = (self._q_ik - self.q) / dt
            self.q = self._q_ik.copy()
            return
        raw = (self._q_ik - self._u_prev) / dt                         # the IK's speed this tick ...
        self._u_prev = self._q_ik.copy()
        if C.JOINT_SMOOTH_FF_HZ > 0:                                    # ... low-passed: the steady part of a move
            a = 1.0 / (1.0 + 1.0 / (2 * math.pi * C.JOINT_SMOOTH_FF_HZ * dt))
            self._u_dot = self._u_dot + a * (raw - self._u_dot)
        else:
            self._u_dot = np.zeros_like(raw)
        w, n = 2 * math.pi * C.JOINT_SMOOTH_HZ, 4
        h = dt / n
        for _ in range(n):                                             # x'' = w^2 (u - x) + 2 w (u'_slow - x')
            self._v_cmd = self._v_cmd + h * (w * w * (self._q_ik - self.q) + 2 * w * (self._u_dot - self._v_cmd))
            self._v_cmd = np.clip(self._v_cmd, -C.JOINT_SPEED, C.JOINT_SPEED)
            self.q = self.q + h * self._v_cmd

    def _grippers(self, xr, dt):
        """Trigger -> gripper (released = open, pulled = closed), with the two rules in the module docstring."""
        lo, hi = self.cfg.GRIPPER_OPEN, self.cfg.GRIPPER_CLOSED
        g_step, pickup = C.GRIP_SPEED * dt, C.GRIP_PICKUP * abs(hi - lo)
        for g, (side, trig) in enumerate((("left", xr.left_trigger), ("right", xr.right_trigger))):
            if self._trigger_used_by_combo(side, xr.buttons):
                continue
            if self._grip_wait_release[g]:
                if xr.buttons.get(f"{side}_trigger", False):
                    continue                           # still the pull that started the teleop
                self._grip_wait_release[g] = False
            target = lo + min(max(trig, 0.0), 1.0) * (hi - lo)
            if not self._grip_live[g]:
                prev, self._grip_prev_target[g] = self._grip_prev_target[g], target
                crossed = prev is not None and (prev - self.grip[g]) * (target - self.grip[g]) <= 0
                if abs(target - self.grip[g]) > pickup and not crossed:
                    continue                           # trigger not at the gripper yet: hold
                self._grip_live[g] = True
            self.grip[g] += np.clip(target - self.grip[g], -g_step, g_step)
        self.debug["grip"] = {"live": list(self._grip_live), "wait_release": list(self._grip_wait_release)}

    def _trigger_used_by_combo(self, side, buttons):
        """True while this side's trigger is part of the combo and the combo's other buttons are held."""
        name = f"{side}_trigger"
        others = [b for b in self.combo.buttons if b != name]
        return name in self.combo.buttons and bool(others) and any(buttons.get(b, False) for b in others)
