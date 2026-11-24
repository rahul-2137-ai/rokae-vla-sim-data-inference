"""FK and IK of the AR5 arms in the torso frame (x right, y forward, z up)."""
import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop.config import INIT_POSE
from pico_teleop.frames import rotvec
from pico_teleop.kinematics import ArmKinematics

SIDES = ("left", "right")


@pytest.fixture(scope="module")
def kin():
    return ArmKinematics()


def arm(q14, side):
    return np.array(q14[:7] if side == "left" else q14[7:])


def limits(side):
    lim = np.array(rc.JOINT_LIMITS[:7] if side == "left" else rc.JOINT_LIMITS[7:])
    return lim[:, 0], lim[:, 1]


def test_straight_arms_reach_sideways_from_the_shoulders(kin):
    p, _ = kin.fk("left", np.zeros(7))
    assert p == pytest.approx([-1.09, 0.01, 0.05], abs=0.005)
    p, _ = kin.fk("right", np.zeros(7))
    assert p == pytest.approx([1.09, 0.01, 0.05], abs=0.005)


def test_start_pose_puts_the_grippers_in_front_below_the_chest(kin):
    p, R = kin.fk("left", arm(INIT_POSE, "left"))
    assert p == pytest.approx([-0.239, 0.40, -0.19], abs=0.005)
    assert R[:, 2] == pytest.approx([0.0, 0.41, -0.91], abs=0.02)      # gripper points forward and down
    p, _ = kin.fk("right", arm(INIT_POSE, "right"))
    assert p == pytest.approx([0.239, 0.40, -0.19], abs=0.005)


@pytest.mark.parametrize("side", SIDES)
def test_ik_reaches_a_reachable_target(kin, side):
    rng = np.random.default_rng(1)
    q0 = arm(INIT_POSE, side)
    q_true = q0 + rng.uniform(-0.3, 0.3, 7)
    lo, hi = limits(side)
    q_true = np.clip(q_true, lo + 0.05, hi - 0.05)
    p_t, R_t = kin.fk(side, q_true)
    q = kin.ik(side, q0, p_t, R_t)
    p, R = kin.fk(side, q)
    assert np.linalg.norm(p - p_t) < 1e-3
    assert np.linalg.norm(rotvec(R_t @ R.T)) < 0.01


@pytest.mark.parametrize("side", SIDES)
def test_ik_follows_a_small_move_with_a_small_joint_change(kin, side):
    q0 = arm(INIT_POSE, side)
    p0, R0 = kin.fk(side, q0)
    q = kin.ik(side, q0, p0 + [0.0, 0.005, 0.0], R0)
    assert np.max(np.abs(q - q0)) < 0.05
    assert kin.fk(side, q)[0] - p0 == pytest.approx([0, 0.005, 0], abs=1e-3)


@pytest.mark.parametrize("side", SIDES)
def test_ik_stays_inside_the_joint_limits_for_an_unreachable_target(kin, side):
    q0 = arm(INIT_POSE, side)
    _, R0 = kin.fk(side, q0)
    q = kin.ik(side, q0, np.array([0.0, 3.0, 2.0]), R0)
    lo, hi = limits(side)
    assert np.all(np.isfinite(q))
    assert np.all(q >= lo) and np.all(q <= hi)


def test_ik_does_not_change_the_seed_array(kin):
    q0 = arm(INIT_POSE, "left")
    before = q0.copy()
    p0, R0 = kin.fk("left", q0)
    kin.ik("left", q0, p0 + [0, 0, 0.05], R0)
    assert q0 == pytest.approx(before)


# ---- end-effector tracking (Pinocchio + pink, one QP per control tick) -----------------------------------------------
from pico_teleop import config as C  # noqa: E402

DT = 1.0 / C.RATE


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def targets_at(kin, q14, left=None, right=None):
    out = {side: kin.fk(side, q14[:7] if side == "left" else q14[7:]) for side in SIDES}
    if left is not None:
        out["left"] = left
    if right is not None:
        out["right"] = right
    return out


def test_one_tracking_step_moves_no_joint_faster_than_the_speed_limit(kin):
    q0 = np.array(INIT_POSE)
    p0, R0 = kin.fk("left", q0[:7])
    q1 = kin.track(q0, targets_at(kin, q0, left=(p0 + [0, 0.10, 0], R0)), DT)
    assert np.max(np.abs(q1 - q0)) <= C.JOINT_SPEED * DT + 1e-9
    assert np.max(np.abs(q1 - q0)) > 0.5 * C.JOINT_SPEED * DT        # and it does move, at full speed


def test_tracking_reaches_a_reachable_target(kin):
    q = np.array(INIT_POSE)
    p0, R0 = kin.fk("left", q[:7])
    target = (p0 + [0.03, 0.08, 0.05], R0)
    for _ in range(150):
        q = kin.track(q, targets_at(kin, np.array(INIT_POSE), left=target), DT)
    p, R = kin.fk("left", q[:7])
    assert np.linalg.norm(p - target[0]) < 1e-3
    assert np.linalg.norm(rotvec(R0 @ R.T)) < 0.01


def test_tracking_one_arm_leaves_the_other_where_it_is(kin):
    q = np.array(INIT_POSE)
    p0, R0 = kin.fk("left", q[:7])
    pr0, _ = kin.fk("right", q[7:])
    for _ in range(100):
        q = kin.track(q, targets_at(kin, np.array(INIT_POSE), left=(p0 + [0, 0.1, 0], R0)), DT)
    assert kin.fk("right", q[7:])[0] == pytest.approx(pr0, abs=1e-4)


def test_tracking_stays_inside_the_joint_limits(kin):
    q = np.array(INIT_POSE)
    _, R0 = kin.fk("left", q[:7])
    for _ in range(300):
        q = kin.track(q, targets_at(kin, np.array(INIT_POSE), left=(np.array([0.0, 3.0, 2.0]), R0)), DT)
    lo, hi = np.array(rc.JOINT_LIMITS).T
    assert np.all(q >= lo) and np.all(q <= hi)


def test_position_wins_when_the_wrist_cannot_turn_that_far(kin):
    q = np.array(INIT_POSE)
    p0, R0 = kin.fk("left", q[:7])
    tilted = rot_x(1.6) @ R0                                         # ~90 deg tilt: beyond the AR5 wrist
    for _ in range(300):
        q = kin.track(q, targets_at(kin, np.array(INIT_POSE), left=(p0, tilted)), DT)
    p, R = kin.fk("left", q[:7])
    assert np.linalg.norm(p - p0) < 0.01                             # the gripper stays where the hand is
    assert np.linalg.norm(rotvec(R0 @ R.T)) > 0.3                    # and turns as far as it can toward the tilt


def test_shoulder_and_upper_arm_rotations_stay_near_the_start_pose(kin):
    """J1, J3 and J5 stay within their window around the start pose, so the arm cannot flip to another
    elbow/shoulder configuration (as it did in a real session) whatever the hand does."""
    q = np.array(INIT_POSE)
    _, R0 = kin.fk("left", q[:7])
    for target in (np.array([0.6, -0.3, 0.3]), np.array([-0.2, -0.5, 0.6]), np.array([0.4, 0.2, -0.6])):
        for _ in range(300):
            q = kin.track(q, targets_at(kin, np.array(INIT_POSE), left=(target, rot_x(2.5) @ R0)), DT)
        for j in (0, 2, 4):
            assert abs(q[j] - INIT_POSE[j]) <= C.JOINT_WINDOW[j + 1] + 1e-9


def test_the_elbow_settles_toward_the_start_pose_without_moving_the_grippers(kin, monkeypatch):
    init = np.array(INIT_POSE)
    targets = targets_at(kin, init)                                  # the grippers where the start pose has them
    monkeypatch.setattr(C, "POSTURE_GAIN", 0.0)                      # same grippers, elbows swung away:
    seed = init.copy()
    seed[[2, 9]] += 0.4
    q0 = np.concatenate([kin.ik("left", seed[:7], *targets["left"]), kin.ik("right", seed[7:], *targets["right"])])
    monkeypatch.undo()
    assert np.linalg.norm(q0 - init) > 0.2
    q = q0.copy()
    for _ in range(300):
        q = kin.track(q, targets, DT)
    for side in SIDES:
        p, R = kin.fk(side, q[:7] if side == "left" else q[7:])
        assert np.linalg.norm(p - targets[side][0]) < 5e-4
        assert np.linalg.norm(rotvec(targets[side][1] @ R.T)) < 5e-3
    assert np.linalg.norm(q - init) < 0.3 * np.linalg.norm(q0 - init)


# ---- keeping the arms out of the robot's own body ------------------------------------------------------------------
def elbow(kin, side, q14):
    import pinocchio as pin
    pin.framesForwardKinematics(kin.model, kin.data, q14)
    return kin.data.oMf[kin.model.getFrameId(f"{side}_link4")].translation.copy()


def drive(kin, left_target_p, steps=400):
    q = np.array(INIT_POSE)
    _, R0 = kin.fk("left", q[:7])
    worst = {"j4": -9.0, "x": -9.0, "y": 9.0}
    for _ in range(steps):
        q = kin.track(q, targets_at(kin, np.array(INIT_POSE), left=(np.asarray(left_target_p), R0)), DT)
        e = elbow(kin, "left", q)
        worst = {"j4": max(worst["j4"], q[3]), "x": max(worst["x"], e[0]), "y": min(worst["y"], e[1])}
    return q, worst


def test_the_elbow_never_folds_into_the_arm_itself(kin):
    _, worst = drive(kin, [-0.25, 0.05, 0.25])                         # gripper pulled up to the shoulder
    assert worst["j4"] <= C.JOINT_MAX[4] + 1e-6


def test_the_elbows_stay_out_of_the_torso(kin):
    _, worst = drive(kin, [0.05, 0.15, 0.0])                           # left gripper reaching across the chest
    assert worst["x"] <= -C.ELBOW_MIN_SIDE + 0.005


def test_the_elbows_do_not_swing_behind_the_torso(kin):
    _, worst = drive(kin, [-0.30, -0.25, -0.30])                       # gripper far back and down
    assert worst["y"] >= C.ELBOW_MIN_Y - 0.005


def test_the_robot_reaches_about_43_cm_forward_from_the_start_pose(kin):
    assert kin.forward_reach() == pytest.approx(0.425, abs=0.02)
