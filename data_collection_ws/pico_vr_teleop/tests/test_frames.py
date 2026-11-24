"""PICO pose conversion and the relative hand -> gripper mapping. Expected values worked out by hand.

Frames: XR (PICO/OpenXR) x right, y up, z backward | operator: x forward, y left, z up | torso: x right, y forward, z up.
"""
import math

import numpy as np
import pytest

from pico_teleop.frames import RelativeMapper, quat_to_mat, rotvec, xr_pose_to_op, yaw_of

S45 = math.sqrt(0.5)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def test_quat_to_mat_reads_xyzw():
    assert quat_to_mat([0, 0, 0, 1]) == pytest.approx(np.eye(3))
    assert quat_to_mat([0, 0, S45, S45]) == pytest.approx(rot_z(math.pi / 2))


def test_rotvec_gives_axis_times_angle():
    assert rotvec(rot_x(0.3)) == pytest.approx([0.3, 0, 0])
    assert rotvec(np.eye(3)) == pytest.approx([0, 0, 0])
    assert np.linalg.norm(rotvec(rot_y(math.pi - 1e-9))) == pytest.approx(math.pi, abs=1e-6)


def test_xr_position_becomes_forward_left_up():
    p, _ = xr_pose_to_op([0.2, 1.5, -0.4, 0, 0, 0, 1])     # 0.2 right, 1.5 up, 0.4 forward
    assert p == pytest.approx([0.4, -0.2, 1.5])


def test_turning_left_in_xr_is_a_turn_about_up_in_the_operator_frame():
    _, R = xr_pose_to_op([0, 0, 0, 0, S45, 0, S45])          # +90 deg about XR y (up): forward turns to the left
    assert R == pytest.approx(rot_z(math.pi / 2))


def test_headset_yaw_is_the_heading_of_its_forward_axis():
    _, R = xr_pose_to_op([0, 1.6, 0, 0, S45, 0, S45])
    assert yaw_of(R) == pytest.approx(math.pi / 2)
    assert yaw_of(rot_y(-0.5)) == pytest.approx(0.0)        # looking up or down keeps the heading


EE_P = np.array([-0.24, 0.40, -0.19])
EE_R = rot_x(2.0)                                          # any gripper orientation


def engaged(yaw=0.0, scale=1.0):
    m = RelativeMapper(scale=scale)
    m.engage(np.array([0.3, 0.1, 1.0]), np.eye(3), yaw, EE_P, EE_R)
    return m


def test_an_unmoved_hand_keeps_the_gripper_where_it_was():
    p, R = engaged().target(np.array([0.3, 0.1, 1.0]), np.eye(3))
    assert p == pytest.approx(EE_P)
    assert R == pytest.approx(EE_R)


@pytest.mark.parametrize("hand_move, gripper_move", [
    ([0.1, 0, 0], [0, 0.1, 0]),        # hand forward -> gripper forward (torso +y)
    ([0, 0.1, 0], [-0.1, 0, 0]),       # hand left    -> gripper left    (torso -x)
    ([0, 0, 0.1], [0, 0, 0.1]),        # hand up      -> gripper up
])
def test_hand_moves_become_the_same_gripper_moves_in_the_robot_frame(hand_move, gripper_move):
    p, _ = engaged().target(np.array([0.3, 0.1, 1.0]) + hand_move, np.eye(3))
    assert p - EE_P == pytest.approx(gripper_move)


def test_forward_is_where_the_operator_faces_when_teleop_starts():
    m = engaged(yaw=math.pi / 2)                           # operator faces the room's left (operator +y)
    p, _ = m.target(np.array([0.3, 0.2, 1.0]), np.eye(3))  # hand 0.1 m in the direction they face
    assert p - EE_P == pytest.approx([0, 0.1, 0])


def test_scale_shrinks_the_gripper_motion():
    p, _ = engaged(scale=0.5).target(np.array([0.5, 0.1, 1.0]), np.eye(3))
    assert p - EE_P == pytest.approx([0, 0.1, 0])


def test_turning_the_hand_left_turns_the_gripper_left():
    _, R = engaged().target(np.array([0.3, 0.1, 1.0]), rot_z(0.5))
    assert R == pytest.approx(rot_z(0.5) @ EE_R)


def test_rolling_the_hand_about_forward_rolls_the_gripper_about_robot_forward():
    _, R = engaged().target(np.array([0.3, 0.1, 1.0]), rot_x(0.3))
    assert R == pytest.approx(rot_y(0.3) @ EE_R)          # robot forward is torso +y


def test_the_hand_turn_is_measured_from_its_pose_at_start():
    m = RelativeMapper()
    m.engage(np.zeros(3), rot_x(1.0), 0.0, EE_P, EE_R)     # hand held tilted at start
    _, R = m.target(np.zeros(3), rot_z(0.4) @ rot_x(1.0))  # then turned left by 0.4
    assert R == pytest.approx(rot_z(0.4) @ EE_R)


def test_the_forward_scale_stretches_only_the_operators_forward_axis():
    m = RelativeMapper(scale=1.0, forward_scale=1.5)
    m.engage(np.zeros(3), np.eye(3), 0.0, EE_P, EE_R)
    p, _ = m.target(np.array([0.1, 0.1, 0.1]), np.eye(3))  # 10 cm forward, left and up
    assert p - EE_P == pytest.approx([-0.1, 0.15, 0.1])     # torso: x right, y forward, z up


def test_the_forward_scale_follows_the_direction_the_operator_faced():
    m = RelativeMapper(scale=1.0, forward_scale=1.5)
    m.engage(np.zeros(3), np.eye(3), math.pi / 2, EE_P, EE_R)   # facing the room's left
    p, _ = m.target(np.array([0.0, 0.1, 0.0]), np.eye(3))  # 10 cm in the direction faced
    assert p - EE_P == pytest.approx([0.0, 0.15, 0.0])
