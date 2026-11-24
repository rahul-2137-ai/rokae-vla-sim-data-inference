"""Kinematics of the two AR5 arms with Pinocchio, and end-effector tracking with pink (Pinocchio-based IK).

models/ar5_arms.xml is the simulator's robot model reduced to kinematics (tools/make_kinematic_model.py); Pinocchio
reads it directly. Its 14 joints are in rt/low_cmd order, left_tcp / right_tcp are the gripper tips, and the world
frame is the robot's torso (x right, y forward, z up).

track() is the teleop's IK: one small quadratic program per control tick (pink + quadprog) that moves the joints
toward both gripper targets at once, with
  - a frame task per gripper tip: position cost EE_POS_COST, orientation cost EE_ROT_COST (lower: when the AR5's
    wrist cannot turn as far as the hand, the gripper still goes where the hand is);
  - then a second small QP (quadprog) pulls toward the start pose using only the motion that leaves both grippers'
    motion unchanged (the elbow swivel): natural elbows that never cost gripper accuracy;
  - hard limits: every joint stays LIMIT_MARGIN inside its range, J1/J3/J5 within JOINT_WINDOW of the start pose
    (so the arm cannot flip to another shoulder/elbow configuration), and no joint moves faster than JOINT_SPEED;
  - the arms stay out of the robot's own body: the elbow J4 folds no further than JOINT_MAX (beyond, the forearm
    hits the upper arm) and barriers keep each elbow beside the torso and in front of the column.
So the command never jumps and never leaves the joint ranges, whatever the hand does.
"""
import os

import numpy as np
import pinocchio as pin
import pink
import quadprog
from pink import solve_ik
from pink.barriers import PositionBarrier
from pink.limits import ConfigurationLimit, VelocityLimit
from pink.tasks import FrameTask, PostureTask

from pico_teleop import config as C
from pico_teleop.frames import rotvec

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "ar5_arms.xml")
SIDES = {"left": 0, "right": 1}


class ArmKinematics:
    def __init__(self, model_path=MODEL_PATH, rest_pose=C.INIT_POSE):
        self.model = pin.buildModelFromMJCF(model_path)
        self.model.lowerPositionLimit = self.model.lowerPositionLimit + C.LIMIT_MARGIN
        self.model.upperPositionLimit = self.model.upperPositionLimit - C.LIMIT_MARGIN
        rest = np.asarray(rest_pose, dtype=float)
        for j in range(self.model.nq):                                  # windows around the start pose (no flips)
            w = C.JOINT_WINDOW.get(j % 7 + 1)
            if w is not None:
                self.model.lowerPositionLimit[j] = max(self.model.lowerPositionLimit[j], rest[j] - w)
                self.model.upperPositionLimit[j] = min(self.model.upperPositionLimit[j], rest[j] + w)
            top = C.JOINT_MAX.get(j % 7 + 1)                            # e.g. the elbow: no folding into itself
            if top is not None:
                self.model.upperPositionLimit[j] = min(self.model.upperPositionLimit[j], top)
        self.model.velocityLimit = np.full(self.model.nv, C.JOINT_SPEED)
        self.data = self.model.createData()
        self.lo, self.hi = self.model.lowerPositionLimit.copy(), self.model.upperPositionLimit.copy()
        self.rest = np.asarray(rest_pose, dtype=float)
        self.frame = {s: self.model.getFrameId(f"{s}_tcp") for s in SIDES}
        self.tasks = {s: FrameTask(f"{s}_tcp", position_cost=C.EE_POS_COST, orientation_cost=C.EE_ROT_COST,
                                   lm_damping=C.EE_LM_DAMPING) for s in SIDES}
        self.posture = PostureTask(cost=C.POSTURE_COST)
        self.posture.set_target(self.rest)
        self.limits = [ConfigurationLimit(self.model), VelocityLimit(self.model)]
        # elbows: x <= -ELBOW_MIN_SIDE (left) / >= +ELBOW_MIN_SIDE (right), y >= ELBOW_MIN_Y, as (frame, axis, sign,
        # bound) with sign * coordinate <= bound
        self.elbow_walls = [("left_link4", 0, 1.0, -C.ELBOW_MIN_SIDE), ("right_link4", 0, -1.0, -C.ELBOW_MIN_SIDE),
                            ("left_link4", 1, -1.0, -C.ELBOW_MIN_Y), ("right_link4", 1, -1.0, -C.ELBOW_MIN_Y)]
        self.barriers = [PositionBarrier(f, indices=[axis], gain=C.ELBOW_WALL_GAIN,
                                         **({"p_max": np.array([b])} if sign > 0 else {"p_min": np.array([-b])}))
                         for f, axis, sign, b in self.elbow_walls]

    @staticmethod
    def _cols(side):
        k = SIDES[side] * 7
        return slice(k, k + 7)

    def fk(self, side, q):
        """Gripper tip (position, rotation matrix) of one arm for its 7 joint angles."""
        q14 = self.rest.copy()
        q14[self._cols(side)] = q
        pin.framesForwardKinematics(self.model, self.data, q14)
        T = self.data.oMf[self.frame[side]]
        return T.translation.copy(), T.rotation.copy()

    def track(self, q, targets, dt):
        """One control tick: the 14 joints after moving for dt toward targets {side: (position, rotation)}."""
        q = np.clip(np.asarray(q, dtype=float), self.lo, self.hi)
        conf = pink.Configuration(self.model, self.data, q)
        for side, (p, R) in targets.items():
            self.tasks[side].set_target(pin.SE3(np.asarray(R, dtype=float), np.asarray(p, dtype=float)))
        tasks = [self.tasks[s] for s in targets] + [self.posture]
        v = solve_ik(conf, tasks, dt, solver=C.IK_SOLVER, limits=self.limits, barriers=self.barriers,
                     safety_break=False)
        v = self._posture_in_null_space(q, v, list(targets), dt)
        v = np.clip(v, -C.JOINT_SPEED, C.JOINT_SPEED)                    # guard against solver round-off
        return np.clip(q + v * dt, self.lo, self.hi)

    def _posture_in_null_space(self, q, v1, sides, dt):
        """Second QP: the joint velocity closest to POSTURE_GAIN * (start pose - q) that moves the tracked grippers
        exactly as v1 does (J v = J v1) and keeps every limit. v1 itself satisfies all of that, so it always has a
        solution; if the solver still fails (a singular pose), v1 is kept."""
        if not sides or C.POSTURE_GAIN <= 0:
            return v1
        pin.computeJointJacobians(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        J = np.vstack([pin.getFrameJacobian(self.model, self.data, self.frame[s], pin.LOCAL) for s in sides])
        v_lo = np.maximum(-C.JOINT_SPEED, (self.lo - q) / dt)
        v_hi = np.minimum(C.JOINT_SPEED, (self.hi - q) / dt)
        v_lo, v_hi = np.minimum(v_lo, v1), np.maximum(v_hi, v1)        # v1 stays feasible despite round-off
        v_post = C.POSTURE_GAIN * (self.rest - q)
        n = len(q)
        rows, bounds = [], []                                           # elbow walls: never worse than v1
        for f, axis, sign, b in self.elbow_walls:
            fid = self.model.getFrameId(f)
            Jf = pin.getFrameJacobian(self.model, self.data, fid, pin.LOCAL_WORLD_ALIGNED)[axis]
            x = self.data.oMf[fid].translation[axis]
            limit = max((b - sign * x) / dt, sign * Jf @ v1)             # sign * (x + Jf v dt) <= b, or as v1 does
            rows.append(-sign * Jf)
            bounds.append(-limit)
        walls = np.array(rows).reshape(-1, n)                           # (0, n) when there are no walls
        Cmat = np.hstack([J.T, np.eye(n), -np.eye(n), walls.T])
        bvec = np.concatenate([J @ v1, v_lo, -v_hi, bounds])
        try:
            return quadprog.solve_qp(np.eye(n), v_post, Cmat, bvec, meq=J.shape[0])[0]
        except ValueError:
            return v1

    def forward_reach(self):
        """How far (m) the gripper tips can move straight forward from the start pose (mean of both arms; computed
        once): the robot's side of the forward reach calibration."""
        if getattr(self, "_forward_reach", None) is None:
            q, reach = self.rest.copy(), []
            starts = {s: self.fk(s, q[self._cols(s)]) for s in SIDES}
            targets = {s: (p + np.array([0.0, 1.0, 0.0]), R) for s, (p, R) in starts.items()}
            for _ in range(500):
                q = self.track(q, targets, 1.0 / C.RATE)
            self._forward_reach = float(np.mean([self.fk(s, q[self._cols(s)])[0][1] - starts[s][0][1] for s in SIDES]))
        return self._forward_reach

    def ik(self, side, q_seed, p_target, R_target, max_steps=C.IK_MAX_STEPS):
        """7 joint angles that put one gripper tip at (p_target, R_target), starting from q_seed (repeated track()
        steps until it converges; the other arm stays at the start pose). For an unreachable target: the closest."""
        q = self.rest.copy()
        cols = self._cols(side)
        q[cols] = q_seed
        other = "right" if side == "left" else "left"
        targets = {side: (p_target, R_target), other: self.fk(other, q[self._cols(other)])}
        for _ in range(max_steps):
            q = self.track(q, targets, 1.0 / C.RATE)
            p, R = self.fk(side, q[cols])
            if np.linalg.norm(p_target - p) < C.IK_TOL_POS and np.linalg.norm(rotvec(R_target @ R.T)) < C.IK_TOL_ROT:
                break
        return q[cols].copy()
