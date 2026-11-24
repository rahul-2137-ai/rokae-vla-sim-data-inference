import math
import threading
import time

import mujoco
import numpy as np
import pytest

from robot_sdk import robot_config as rc
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import GripperCmd_, HeightCmd_, LowCmd_
from sim_bridge import SimBridge, load_sim

HOME_ARM = {"left_joint1": 0.2251, "left_joint4": 1.9705, "right_joint1": -2.0444, "right_joint7": 0.7507}


@pytest.fixture
def sim():
    m, d = load_sim()
    return m, d, SimBridge(m, d)


def run(m, d, bridge, seconds):
    for _ in range(int(round(seconds / m.opt.timestep))):
        bridge.apply()
        mujoco.mj_step(m, d)


def qpos(m, d, joint):
    return d.qpos[m.jnt_qposadr[m.joint(joint).id]]


def set_qpos(m, d, joint, value):
    d.qpos[m.jnt_qposadr[m.joint(joint).id]] = value


def set_qvel(m, d, joint, value):
    d.qvel[m.jnt_dofadr[m.joint(joint).id]] = value


def qfrc_actuator(m, d, joint):
    return d.qfrc_actuator[m.jnt_dofadr[m.joint(joint).id]]


def hold_cmd(m, d):
    """LowCmd_ that holds every arm joint where it is now, with the default gains."""
    cmd = LowCmd_()
    for i, name in enumerate(rc.JOINT_NAMES):
        c = cmd.motor_cmd[i]
        c.mode, c.q, c.kp, c.kd = 1, float(qpos(m, d, name)), rc.ARM_KP, rc.ARM_KD
    return cmd


# ---- start pose -------------------------------------------------------------------------------------------------
def test_start_pose_is_within_joint_limits_and_touches_nothing():
    m, d = load_sim()
    for j in range(m.njnt):
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            assert lo <= d.qpos[m.jnt_qposadr[j]] <= hi, m.joint(j).name
    robot = {b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id}
    touching = [(m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name) for c in d.contact[:d.ncon]
                if m.geom_bodyid[c.geom1] in robot or m.geom_bodyid[c.geom2] in robot]
    assert touching == []


# ---- arms -------------------------------------------------------------------------------------------------------
def test_arm_and_gripper_return_to_home_pose_when_no_command_was_received(sim):
    m, d, bridge = sim
    set_qvel(m, d, "left_joint1", 1.0); set_qvel(m, d, "right_joint4", -1.0); set_qvel(m, d, "left_jaw_left", 1.0)
    run(m, d, bridge, 1.5)
    for joint, home in HOME_ARM.items():
        assert qpos(m, d, joint) == pytest.approx(home, abs=0.01), joint
    assert qpos(m, d, "left_jaw_left") == pytest.approx(-0.15, abs=0.01)


def test_low_cmd_applies_pd_plus_feedforward_torque(sim):
    m, d, bridge = sim
    set_qpos(m, d, "right_joint3", 0.2); set_qvel(m, d, "right_joint3", 0.1); mujoco.mj_forward(m, d)
    cmd = hold_cmd(m, d)
    c = cmd.motor_cmd[9]                                    # right arm J3
    c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, 0.5, 0.0, 1.5, 100.0, 2.0
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    assert qfrc_actuator(m, d, "right_joint3") == pytest.approx(1.5 + 100 * 0.3 + 2 * (0 - 0.1), abs=1e-4)   # 31.3


def test_low_cmd_torque_is_clipped_to_the_arm_torque_limit(sim):
    m, d, bridge = sim
    cmd = hold_cmd(m, d)
    c = cmd.motor_cmd[2]                                    # left arm J3
    c.q, c.kp = c.q + 1.0, 1000.0
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    assert qfrc_actuator(m, d, "left_joint3") == pytest.approx(60.0, abs=1e-6)


def test_disabled_motor_applies_no_torque(sim):
    m, d, bridge = sim
    cmd = hold_cmd(m, d)
    c = cmd.motor_cmd[5]                                    # left arm J6
    c.mode, c.q, c.tau = 0, c.q + 0.5, 5.0
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    assert qfrc_actuator(m, d, "left_joint6") == 0.0


def test_low_cmd_position_target_moves_left_arm_joint1(sim):
    m, d, bridge = sim
    cmd = hold_cmd(m, d)
    cmd.motor_cmd[0].q = 0.2251 + 0.3
    bridge.on_low_cmd(cmd)
    run(m, d, bridge, 1.5)
    assert qpos(m, d, "left_joint1") == pytest.approx(0.5251, abs=0.01)
    assert qpos(m, d, "right_joint1") == pytest.approx(-2.0444, abs=0.01)


def test_low_state_lists_left_arm_then_right_arm(sim):
    m, d, bridge = sim
    set_qpos(m, d, "left_joint1", 0.11); set_qpos(m, d, "right_joint1", -0.22); set_qpos(m, d, "right_joint7", 0.77)
    set_qvel(m, d, "left_joint4", 0.5)
    mujoco.mj_forward(m, d)
    s = bridge.low_state()
    assert [round(s.motor_state[i].q, 4) for i in (0, 7, 13)] == [0.11, -0.22, 0.77]
    assert s.motor_state[3].dq == pytest.approx(0.5)


def test_low_state_reports_applied_torque_and_time(sim):
    m, d, bridge = sim
    run(m, d, bridge, 0.5)
    cmd = hold_cmd(m, d)
    cmd.motor_cmd[9].tau = 4.0                              # q target = current q, so torque = 4 - kd * dq
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    s = bridge.low_state()
    dq = d.qvel[m.jnt_dofadr[m.joint("right_joint3").id]]
    assert s.motor_state[9].tau_est == pytest.approx(4.0 - rc.ARM_KD * dq, abs=1e-3)
    assert s.motor_state[9].mode == 1
    assert s.tick == 500


def test_non_finite_low_cmd_is_ignored(sim):
    m, d, bridge = sim
    cmd = hold_cmd(m, d)
    cmd.motor_cmd[0].q = float("nan")
    bridge.on_low_cmd(cmd)
    run(m, d, bridge, 0.5)
    assert np.all(np.isfinite(d.qpos))
    assert qpos(m, d, "left_joint1") == pytest.approx(0.2251, abs=0.01)


# ---- grippers ---------------------------------------------------------------------------------------------------
def test_gripper_cmd_opens_left_and_closes_right(sim):
    m, d, bridge = sim
    cmd = GripperCmd_()
    for i, q in ((0, rc.GRIPPER_OPEN), (1, rc.GRIPPER_CLOSED)):
        c = cmd.motor_cmd[i]
        c.mode, c.q, c.kp, c.kd = 1, q, rc.GRIPPER_KP, rc.GRIPPER_KD
    bridge.on_gripper_cmd(cmd)
    run(m, d, bridge, 1.0)
    assert qpos(m, d, "left_jaw_left") == pytest.approx(-0.4363, abs=0.01)
    assert qpos(m, d, "left_jaw_right") == pytest.approx(0.4363, abs=0.01)
    assert qpos(m, d, "right_jaw_left") == pytest.approx(0.0, abs=0.01)


def test_gripper_state_lists_left_then_right(sim):
    m, d, bridge = sim
    set_qpos(m, d, "left_jaw_left", -0.3); set_qpos(m, d, "right_jaw_left", -0.1); mujoco.mj_forward(m, d)
    s = bridge.gripper_state()
    assert [round(s.motor_state[i].q, 4) for i in (0, 1)] == [-0.3, -0.1]


# ---- base -------------------------------------------------------------------------------------------------------
def twist(vx=0.0, vy=0.0, wz=0.0):
    t = Twist_(); t.linear.x, t.linear.y, t.angular.z = vx, vy, wz
    return t


def test_cmd_vel_backward_moves_robot_opposite_its_heading(sim):
    m, d, bridge = sim                                      # home heading is -90 deg: robot front = world -Y
    x0, y0 = qpos(m, d, "base_x"), qpos(m, d, "base_y")
    for _ in range(4):
        bridge.on_cmd_vel(twist(vx=-0.2)); run(m, d, bridge, 0.25)
    assert qpos(m, d, "base_y") - y0 == pytest.approx(0.2, abs=0.03)
    assert qpos(m, d, "base_x") - x0 == pytest.approx(0.0, abs=0.005)


def test_cmd_vel_left_moves_robot_to_its_left(sim):
    m, d, bridge = sim                                      # robot left = world +X at the home heading
    x0, y0 = qpos(m, d, "base_x"), qpos(m, d, "base_y")
    for _ in range(4):
        bridge.on_cmd_vel(twist(vy=0.2)); run(m, d, bridge, 0.25)
    assert qpos(m, d, "base_x") - x0 == pytest.approx(0.2, abs=0.03)
    assert qpos(m, d, "base_y") - y0 == pytest.approx(0.0, abs=0.005)


def test_cmd_vel_turn_increases_yaw(sim):
    m, d, bridge = sim
    yaw0 = qpos(m, d, "base_yaw")
    bridge.on_cmd_vel(twist(wz=0.4)); run(m, d, bridge, 0.25)
    assert qpos(m, d, "base_yaw") - yaw0 == pytest.approx(0.1, abs=0.02)


def test_cmd_vel_is_limited_to_max_speeds(sim):
    m, d, bridge = sim
    bridge.on_cmd_vel(twist(vx=-3.0, vy=3.0)); run(m, d, bridge, 0.3)
    s = bridge.base_state()
    assert math.hypot(s.vx, s.vy) == pytest.approx(0.8, abs=0.03)
    assert s.vx == pytest.approx(-s.vy, abs=0.03)          # direction kept: equal parts back and left
    bridge.on_cmd_vel(twist(wz=5.0)); run(m, d, bridge, 0.1)
    assert bridge.base_state().wz == pytest.approx(1.2, abs=0.05)


def test_base_stops_when_cmd_vel_stops_arriving(sim):
    m, d, bridge = sim
    bridge.on_cmd_vel(twist(vy=0.3))
    run(m, d, bridge, 0.4)
    assert bridge.base_state().vy == pytest.approx(0.3, abs=0.03)
    run(m, d, bridge, 0.6)
    s = bridge.base_state()
    assert abs(s.vx) < 0.01 and abs(s.vy) < 0.01


def test_base_state_reports_pose_and_robot_frame_velocity(sim):
    m, d, bridge = sim
    set_qpos(m, d, "base_x", 0.5); set_qpos(m, d, "base_y", -1.0); set_qpos(m, d, "base_yaw", 0.3)
    set_qvel(m, d, "base_x", 0.2 * math.cos(0.3)); set_qvel(m, d, "base_y", 0.2 * math.sin(0.3))   # 0.2 m/s forward
    set_qvel(m, d, "base_yaw", 0.1); set_qpos(m, d, "lift", 0.7); set_qvel(m, d, "lift", -0.05)
    mujoco.mj_forward(m, d)
    s = bridge.base_state()
    got = [s.x, s.y, s.yaw, s.vx, s.vy, s.wz, s.height, s.dheight]
    assert got == pytest.approx([0.5, -1.0, 0.3, 0.2, 0.0, 0.1, 0.7, -0.05], abs=1e-5)


# ---- lift -------------------------------------------------------------------------------------------------------
def test_control_height_moves_lift(sim):
    m, d, bridge = sim
    bridge.on_height(HeightCmd_(height=0.95))
    run(m, d, bridge, 3.0)
    assert qpos(m, d, "lift") == pytest.approx(0.95, abs=0.002)       # the chest's weight must not make it sag


def test_lift_holds_its_start_height_without_sagging(sim):
    m, d, bridge = sim
    run(m, d, bridge, 2.0)
    assert qpos(m, d, "lift") == pytest.approx(0.82, abs=0.002)


def test_non_finite_height_is_ignored(sim):
    m, d, bridge = sim
    bridge.on_height(HeightCmd_(height=float("nan")))
    run(m, d, bridge, 0.5)
    assert qpos(m, d, "lift") == pytest.approx(0.82, abs=0.01)


# ---- the SDK constants must describe the simulated robot ---------------------------------------------------------
def test_robot_config_matches_the_model():
    m, _ = load_sim()
    for name, (lo, hi) in zip(rc.JOINT_NAMES, rc.JOINT_LIMITS):
        assert tuple(m.jnt_range[m.joint(name).id]) == pytest.approx((lo, hi), abs=1e-5), name
    for name in rc.GRIPPER_JOINT_NAMES:
        assert tuple(m.jnt_range[m.joint(name).id]) == pytest.approx(rc.GRIPPER_LIMITS, abs=1e-5), name
    assert tuple(m.actuator_forcerange[m.actuator("left_joint1").id]) == (-rc.ARM_TAU_MAX, rc.ARM_TAU_MAX)
    assert tuple(m.actuator_forcerange[m.actuator("left_gripper").id]) == (-rc.GRIPPER_TAU_MAX, rc.GRIPPER_TAU_MAX)
    assert tuple(m.jnt_range[m.joint("lift").id]) == (rc.HEIGHT_MIN, rc.HEIGHT_MAX)
    assert m.actuator_ctrlrange[m.actuator("base_vx").id][1] == pytest.approx(rc.MAX_LINEAR_SPEED)
    assert m.actuator_ctrlrange[m.actuator("base_wz").id][1] == pytest.approx(rc.MAX_ANGULAR_SPEED)


# ---- end to end over DDS ------------------------------------------------------------------------------------------
def test_all_topics_work_over_dds():
    from robot_sdk.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from robot_sdk.idl.robot_msgs.msg.dds_ import BaseState_, GripperState_, LowState_
    ChannelFactoryInitialize(57, "lo")
    m, d = load_sim()
    bridge = SimBridge(m, d); bridge.start_dds()

    subs = {}
    for topic, typ in ((rc.TOPIC_LOW_STATE, LowState_), (rc.TOPIC_GRIPPER_STATE, GripperState_),
                       (rc.TOPIC_BASE_STATE, BaseState_)):
        subs[topic] = ChannelSubscriber(topic, typ); subs[topic].Init()
    low = hold_cmd(m, d); low.motor_cmd[7].q = -2.0444 + 0.3          # right arm J1
    grip = GripperCmd_()
    for c in grip.motor_cmd:
        c.mode, c.q, c.kp, c.kd = 1, rc.GRIPPER_OPEN, rc.GRIPPER_KP, rc.GRIPPER_KD
    cmds = [(ChannelPublisher(rc.TOPIC_LOW_CMD, LowCmd_), low), (ChannelPublisher(rc.TOPIC_GRIPPER_CMD, GripperCmd_), grip),
            (ChannelPublisher(rc.TOPIC_CMD_VEL, Twist_), twist(vy=0.1)),
            (ChannelPublisher(rc.TOPIC_CONTROL_HEIGHT, HeightCmd_), HeightCmd_(height=0.9))]
    for pub, _ in cmds:
        pub.Init()
    stop = threading.Event()

    def client():
        while not stop.is_set():
            for pub, msg in cmds:
                pub.Write(msg)
            time.sleep(0.02)
    threading.Thread(target=client, daemon=True).start()
    try:
        t_end = time.time() + 2.5
        while time.time() < t_end:                          # roughly real time, so cmd_vel never times out
            run(m, d, bridge, 0.01); bridge.publish(); time.sleep(0.008)
    finally:
        stop.set()
    low_s, grip_s, base_s = (subs[t].Read(timeout=1.0) for t in (rc.TOPIC_LOW_STATE, rc.TOPIC_GRIPPER_STATE, rc.TOPIC_BASE_STATE))
    assert low_s.motor_state[7].q == pytest.approx(-1.7444, abs=0.02)
    assert [s.q for s in grip_s.motor_state] == pytest.approx([rc.GRIPPER_OPEN] * 2, abs=0.02)
    assert base_s.vy == pytest.approx(0.1, abs=0.02)
    assert base_s.height > 0.85


# ---- reset (the viewer's Backspace / Reset button) -----------------------------------------------------------------
def test_reset_returns_the_nero_robot_to_its_start_pose_not_the_zero_pose(sim):
    m, d, bridge = sim
    start_qpos = d.qpos.copy()
    bridge.on_cmd_vel(twist(vx=-0.3)); run(m, d, bridge, 0.3)
    t = d.time
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)                # the viewer's Reset: every joint to 0
    bridge.reset(time=t)
    assert np.array_equal(d.qpos, start_qpos) and d.time == t
    run(m, d, bridge, 1.0)
    assert qpos(m, d, "right_joint1") == pytest.approx(-2.0444, abs=0.01)    # RIGHT_ARM_START, not the keyframe
    assert qpos(m, d, "base_y") == pytest.approx(start_qpos[m.jnt_qposadr[m.joint("base_y").id]], abs=0.002)
