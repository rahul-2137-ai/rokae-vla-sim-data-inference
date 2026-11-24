"""PICO poses in robot terms, and the relative hand -> gripper mapping.

Frames: XR (PICO tracking space) x right, y up, z backward | operator: x forward, y left, z up |
torso (robot, IK frame): x right, y forward, z up.
"""
import math

import numpy as np

from pico_teleop.config import POS_SCALE, R_OP_TO_TORSO, R_XR_TO_OP


def quat_to_mat(q):
    """Rotation matrix of a unit quaternion given as [qx, qy, qz, qw]."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec(R):
    """Rotation vector (axis * angle, rad) of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    angle = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-6:
        return v / 2.0
    if math.pi - angle < 1e-4:                         # near 180 deg: take the axis from the symmetric part
        axis = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        k = int(np.argmax(axis))
        axis = (R[:, k] + np.eye(3)[:, k]) / 2.0
        return angle * axis / np.linalg.norm(axis)
    return angle * v / (2.0 * math.sin(angle))


def xr_pose_to_op(pose):
    """XRoboToolkit pose [x, y, z, qx, qy, qz, qw] -> (position, rotation) in the operator frame."""
    p = R_XR_TO_OP @ np.asarray(pose[:3], dtype=float)
    R = R_XR_TO_OP @ quat_to_mat(pose[3:7]) @ R_XR_TO_OP.T
    return p, R


def yaw_of(R):
    """Heading (rad, about up) of the forward axis of an operator-frame rotation, e.g. the headset's."""
    f = R[:, 0]
    return math.atan2(f[1], f[0])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class RelativeMapper:
    """Moves a gripper the way a hand moved since teleop started.

    engage() stores the hand pose, the gripper pose and the operator's heading at that moment; target() then turns the
    hand's motion since then into a gripper target. 'Forward' is the direction the operator faced at engage(), so it
    does not matter which way they stand in the room.
    """

    def __init__(self, scale=POS_SCALE, forward_scale=1.0):
        self.scale, self.forward_scale = scale, forward_scale     # forward_scale: extra, on the operator's forward

    def engage(self, hand_p, hand_R, heading, ee_p, ee_R):
        self.hand_p0, self.hand_R0 = np.array(hand_p, dtype=float), np.array(hand_R, dtype=float)
        self.ee_p0, self.ee_R0 = np.array(ee_p, dtype=float), np.array(ee_R, dtype=float)
        self.H = rot_z(-heading)                       # operator frame -> turned to the operator's heading
        self.A = R_OP_TO_TORSO @ self.H                # ... -> torso frame

    def target(self, hand_p, hand_R):
        """Gripper target (position, rotation) in the torso frame."""
        d = self.H @ (np.asarray(hand_p) - self.hand_p0)               # forward / left / up as the operator faces
        d[0] *= self.forward_scale
        p = self.ee_p0 + self.scale * (R_OP_TO_TORSO @ d)
        turn = self.A @ (np.asarray(hand_R) @ self.hand_R0.T) @ self.A.T
        return p, turn @ self.ee_R0
