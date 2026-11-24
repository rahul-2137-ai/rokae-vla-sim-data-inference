"""The ROKAE AR5 simulation (umi_env/sim/physics_v2) behind the robot_sdk topics."""
import copy
import math

import mujoco
import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import GripperCmd_, HeightCmd_, LowCmd_
from sim_bridge import ROKAE_MOBILE_SCENE, ROKAE_SCENE, SimBridge, load_sim


@pytest.fixture(scope="module")
def loaded():
    return load_sim(robot="rokae")


@pytest.fixture
def sim(loaded):
    m, d = copy.deepcopy(loaded[0]), copy.deepcopy(loaded[1])      # loading + settling takes a few seconds
    return m, d, SimBridge(m, d, rc)


def run(m, d, bridge, seconds, before_step=None):
    for _ in range(int(round(seconds / m.opt.timestep))):
        if before_step:
            before_step()
        bridge.apply()
        mujoco.mj_step(m, d)


def qpos(m, d, joint):
    return d.qpos[m.jnt_qposadr[m.joint(joint).id]]


def set_qpos(m, d, joint, value):
    d.qpos[m.jnt_qposadr[m.joint(joint).id]] = value


def set_qvel(m, d, joint, value):
    d.qvel[m.jnt_dofadr[m.joint(joint).id]] = value


def motor_torque(m, d, joint):
    """Torque the motor applies (the controller's gravity compensation comes on top of it)."""
    return d.actuator_force[m.actuator(joint).id]


def home(m, joint):
    return m.key("home").qpos[m.jnt_qposadr[m.joint(joint).id]]


def hold_cmd(m, d):
    cmd = LowCmd_()
    for i, name in enumerate(rc.JOINT_NAMES):
        c = cmd.motor_cmd[i]
        c.mode, c.q, c.kp, c.kd = 1, float(qpos(m, d, name)), rc.JOINT_KP[i], rc.JOINT_KD[i]
    return cmd


def twist(vx=0.0, vy=0.0, wz=0.0):
    t = Twist_(); t.linear.x, t.linear.y, t.angular.z = vx, vy, wz
    return t


# ---- the SDK constants must describe the simulated robot ---------------------------------------------------------
@pytest.mark.parametrize("scene", [ROKAE_SCENE, ROKAE_MOBILE_SCENE], ids=["fixed", "mobile"])
def test_rokae_config_matches_the_ar5_scenes(scene):
    m = mujoco.MjModel.from_xml_path(scene)
    for i, name in enumerate(rc.JOINT_NAMES):
        j, a = m.joint(name).id, m.actuator(name).id
        assert tuple(m.jnt_range[j]) == pytest.approx(rc.JOINT_LIMITS[i], abs=1e-5), name
        assert tuple(m.actuator_forcerange[a]) == (-rc.JOINT_TAU_MAX[i], rc.JOINT_TAU_MAX[i]), name
        assert m.actuator_gainprm[a][0] == pytest.approx(rc.JOINT_KP[i]), name
        assert -m.actuator_biasprm[a][2] == pytest.approx(rc.JOINT_KD[i]), name
    for name, act in zip(rc.GRIPPER_JOINT_NAMES, ("left_gripper", "right_gripper")):
        assert tuple(m.jnt_range[m.joint(name).id]) == pytest.approx(rc.GRIPPER_LIMITS, abs=1e-6), name
        a = m.actuator(act).id
        assert tuple(m.actuator_forcerange[a]) == (-rc.GRIPPER_TAU_MAX, rc.GRIPPER_TAU_MAX)
        assert (m.actuator_gainprm[a][0], -m.actuator_biasprm[a][2]) == (rc.GRIPPER_KP, rc.GRIPPER_KD)
    if scene == ROKAE_MOBILE_SCENE:
        assert tuple(m.jnt_range[m.joint("lift").id]) == (rc.HEIGHT_MIN, rc.HEIGHT_MAX)
        assert m.actuator_ctrlrange[m.actuator("base_vx").id][1] == pytest.approx(rc.MAX_LINEAR_SPEED)
        assert m.actuator_ctrlrange[m.actuator("base_wz").id][1] == pytest.approx(rc.MAX_ANGULAR_SPEED)


# ---- start --------------------------------------------------------------------------------------------------------
def test_starts_at_the_home_pose_within_limits_with_the_robot_touching_nothing(loaded):
    m, d = loaded
    for name in rc.JOINT_NAMES + rc.GRIPPER_JOINT_NAMES:
        assert qpos(m, d, name) == pytest.approx(home(m, name), abs=0.01), name
    for j in range(m.njnt):
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            assert lo - 1e-6 <= d.qpos[m.jnt_qposadr[j]] <= hi + 1e-6, m.joint(j).name
    robot = {b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id}
    touching = [(m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name) for c in d.contact[:d.ncon]
                if m.geom_bodyid[c.geom1] in robot or m.geom_bodyid[c.geom2] in robot]
    assert touching == []


def test_objects_have_settled_and_sleep_so_the_sim_runs_faster_than_real_time(loaded):
    # 24 loose objects (18 of them spare variants parked far away) in ~600 resting contacts cost ~6 ms per 2 ms step;
    # asleep they cost nothing until something touches them
    m, d = loaded
    assert m.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP
    assert d.ntree_awake == 2                     # only the two arms are simulated
    assert d.time == 0.0                          # the clock (state tick, camera frames) starts after settling


def test_a_new_mjdata_like_the_camera_thread_uses_sees_every_object_where_the_sim_has_it(loaded):
    m, d = loaded
    cam = mujoco.MjData(m)
    cam.qpos[:] = d.qpos
    mujoco.mj_kinematics(m, cam)
    assert np.abs(cam.geom_xpos - d.geom_xpos).max() < 1e-9


# ---- arms ---------------------------------------------------------------------------------------------------------
def test_arms_and_grippers_return_to_home_when_no_command_was_received(sim):
    m, d, bridge = sim
    set_qvel(m, d, "left_joint1", 1.0); set_qvel(m, d, "right_joint4", -1.0); set_qvel(m, d, "left_jaw_left", 1.0)
    run(m, d, bridge, 1.5)
    for name in rc.JOINT_NAMES + rc.GRIPPER_JOINT_NAMES:
        assert qpos(m, d, name) == pytest.approx(home(m, name), abs=0.01), name


def test_low_cmd_applies_pd_plus_feedforward_torque(sim):
    m, d, bridge = sim
    set_qpos(m, d, "right_joint3", -0.6); set_qvel(m, d, "right_joint3", 0.1); mujoco.mj_forward(m, d)
    cmd = hold_cmd(m, d)
    c = cmd.motor_cmd[9]                                    # right arm J3
    c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, -0.3, 0.0, 1.5, 100.0, 2.0
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    assert motor_torque(m, d, "right_joint3") == pytest.approx(1.5 + 100 * 0.3 + 2 * (0 - 0.1), abs=1e-4)   # 31.3


@pytest.mark.parametrize("index,joint,limit", [(1, "left_joint2", 108.0), (3, "left_joint4", 66.0),
                                               (11, "right_joint5", 19.0)])
def test_low_cmd_torque_is_clipped_to_each_joints_own_limit(sim, index, joint, limit):
    m, d, bridge = sim
    cmd = hold_cmd(m, d)
    c = cmd.motor_cmd[index]
    c.q, c.kp = c.q - 1.0, 1000.0
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    assert motor_torque(m, d, joint) == pytest.approx(-limit, abs=1e-6)


def test_low_cmd_position_target_moves_left_arm_joint1(sim):
    m, d, bridge = sim
    cmd = hold_cmd(m, d)
    cmd.motor_cmd[0].q = home(m, "left_joint1") + 0.3
    bridge.on_low_cmd(cmd)
    run(m, d, bridge, 1.5)
    assert qpos(m, d, "left_joint1") == pytest.approx(home(m, "left_joint1") + 0.3, abs=0.01)
    assert qpos(m, d, "right_joint1") == pytest.approx(home(m, "right_joint1"), abs=0.01)


def test_low_state_lists_left_arm_then_right_arm_with_the_motor_torque(sim):
    m, d, bridge = sim
    run(m, d, bridge, 0.2)
    cmd = hold_cmd(m, d)
    cmd.motor_cmd[13].tau = 1.0
    bridge.on_low_cmd(cmd); bridge.apply(); mujoco.mj_forward(m, d)
    s = bridge.low_state()
    assert [s.motor_state[i].q for i in range(14)] == pytest.approx([qpos(m, d, n) for n in rc.JOINT_NAMES], abs=1e-6)
    assert s.motor_state[13].tau_est == pytest.approx(motor_torque(m, d, "right_joint7"), abs=1e-6)
    assert s.tick == 200


# ---- grippers -----------------------------------------------------------------------------------------------------
def test_gripper_cmd_opens_left_and_closes_right(sim):
    m, d, bridge = sim
    cmd = GripperCmd_()
    for i, q in ((0, rc.GRIPPER_OPEN), (1, rc.GRIPPER_CLOSED)):
        c = cmd.motor_cmd[i]
        c.mode, c.q, c.kp, c.kd = 1, q, rc.GRIPPER_KP, rc.GRIPPER_KD
    bridge.on_gripper_cmd(cmd)
    run(m, d, bridge, 1.0)
    assert qpos(m, d, "left_jaw_left") == pytest.approx(rc.GRIPPER_OPEN, abs=0.01)
    assert qpos(m, d, "left_jaw_right") == pytest.approx(-rc.GRIPPER_OPEN, abs=0.01)
    assert qpos(m, d, "right_jaw_left") == pytest.approx(rc.GRIPPER_CLOSED, abs=0.01)
    s = bridge.gripper_state()
    assert [s.motor_state[0].q, s.motor_state[1].q] == pytest.approx([rc.GRIPPER_OPEN, rc.GRIPPER_CLOSED], abs=0.01)


# ---- fixed base ---------------------------------------------------------------------------------------------------
def test_fixed_base_reports_its_pose_and_ignores_cmd_vel_and_height(sim, capsys):
    m, d, bridge = sim
    s = bridge.base_state()
    assert [s.x, s.y, s.yaw, s.vx, s.vy, s.wz, s.height, s.dheight] == pytest.approx(
        [0.0, -0.66, math.pi / 2, 0, 0, 0, 0.569, 0], abs=1e-4)
    chest = d.xpos[m.body("lift").id].copy()
    for _ in range(3):
        bridge.on_cmd_vel(twist(vx=0.3)); bridge.on_height(HeightCmd_(height=0.8))
    run(m, d, bridge, 0.3)
    assert np.allclose(d.xpos[m.body("lift").id], chest)
    out = capsys.readouterr().out
    assert out.count("rt/cmd_vel") == 1 and out.count("rt/control_height") == 1    # said once, not every message
    assert "--mobile" in out


# ---- sleeping objects wake when the robot touches them ----------------------------------------------------------
def test_gripper_pushing_the_sleeping_box_wakes_it_and_moves_it(sim):
    m, d, bridge = sim
    box = m.body("umi_brown_box").id
    assert d.tree_asleep[m.body_treeid[box]] >= 0
    p0 = d.xpos[box].copy()
    site = m.site("left_tcp").id
    dofs = [m.jnt_dofadr[m.joint(n).id] for n in rc.JOINT_NAMES[:7]]
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in rc.JOINT_NAMES[:7]]
    kin = mujoco.MjData(m)
    start, R0 = d.site_xpos[site].copy(), d.site_xmat[site].reshape(3, 3).copy()
    cmd, q_t, step = hold_cmd(m, d), d.qpos[qadr].copy(), [0]

    def ik_step():                                 # tcp: 10 cm down in 0.5 s, then 30 cm along +x (into the box wall)
        k = step[0]; step[0] += 1
        target = start + [0.30 * min(max(k - 250, 0) / 500, 1.0), 0, -0.10 * min(k / 250, 1.0)]
        kin.qpos[:] = d.qpos; kin.qpos[qadr] = q_t
        mujoco.mj_kinematics(m, kin); mujoco.mj_comPos(m, kin)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, kin, jp, jr, site)
        J = np.vstack([jp[:, dofs], jr[:, dofs]]); R = kin.site_xmat[site].reshape(3, 3)
        e = np.concatenate([target - kin.site_xpos[site], 0.5 * sum(np.cross(R[:, i], R0[:, i]) for i in range(3))])
        q_t[:] += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        for i in range(7):
            cmd.motor_cmd[i].q = float(q_t[i])
        bridge.on_low_cmd(cmd)

    run(m, d, bridge, 1.8, before_step=ik_step)
    assert d.tree_asleep[m.body_treeid[box]] < 0
    assert np.linalg.norm(d.xpos[box] - p0) > 0.02


# ---- the AR5 version with the moving base and lift (--mobile) ---------------------------------------------------
@pytest.fixture(scope="module")
def mobile_loaded():
    return load_sim(ROKAE_MOBILE_SCENE, robot="rokae")


def test_mobile_ar5_drives_its_base_and_moves_its_lift(mobile_loaded):
    m, d = copy.deepcopy(mobile_loaded[0]), copy.deepcopy(mobile_loaded[1])
    bridge = SimBridge(m, d, rc)
    assert bridge.base_state().height == pytest.approx(0.569, abs=0.002)
    for _ in range(3):
        bridge.on_cmd_vel(twist(vy=0.2)); run(m, d, bridge, 0.2)
    assert bridge.base_state().vy == pytest.approx(0.2, abs=0.03)
    bridge.on_height(HeightCmd_(height=0.65))
    run(m, d, bridge, 3.0)
    assert qpos(m, d, "lift") == pytest.approx(0.65, abs=0.002)


# ---- reset (the viewer's Backspace / Reset button) -----------------------------------------------------------------
def viewer_reset(m, d):
    """What the MuJoCo viewer's Reset does: every joint to 0 (robot inside the table), clock to 0."""
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)


def test_reset_puts_the_robot_and_objects_back_at_the_start_and_holds_the_start_pose(sim):
    m, d, bridge = sim
    start_qpos = d.qpos.copy()
    box = m.body("umi_brown_box").id
    cmd = hold_cmd(m, d); cmd.motor_cmd[0].q += 0.4                  # a command that is still active at the reset
    bridge.on_low_cmd(cmd)
    d.qvel[m.jnt_dofadr[m.body_jntadr[box]]] = 0.5                     # shove the box (wakes it)
    run(m, d, bridge, 1.0)
    assert np.abs(d.qpos - start_qpos).max() > 0.1
    t = d.time
    viewer_reset(m, d)
    bridge.reset(time=t)
    assert np.array_equal(d.qpos, start_qpos)
    assert d.time == t                                                 # the clock keeps counting: ticks never go back
    assert d.ntree_awake == 2                                          # objects asleep again, as at the start
    run(m, d, bridge, 1.0)                                             # the old command is gone: hold the start pose
    for name in rc.JOINT_NAMES + rc.GRIPPER_JOINT_NAMES:
        assert qpos(m, d, name) == pytest.approx(home(m, name), abs=0.01), name
    adr = m.jnt_qposadr[m.body_jntadr[box]]
    assert np.abs(d.qpos[adr:adr + 7] - start_qpos[adr:adr + 7]).max() < 1e-6      # the box is back where it was


def test_reset_of_the_mobile_ar5_returns_base_and_lift_and_drops_old_commands(mobile_loaded):
    m, d = copy.deepcopy(mobile_loaded[0]), copy.deepcopy(mobile_loaded[1])
    bridge = SimBridge(m, d, rc)
    s0 = bridge.base_state()
    for _ in range(3):
        bridge.on_cmd_vel(twist(vx=-0.2)); run(m, d, bridge, 0.2)
    bridge.on_height(HeightCmd_(height=0.7)); bridge.on_cmd_vel(twist(vx=-0.2)); run(m, d, bridge, 0.1)
    t = d.time
    viewer_reset(m, d)
    assert bridge.base_state().y == pytest.approx(0.0, abs=1e-6)       # what the user saw: robot at the room origin
    bridge.reset(time=t)
    run(m, d, bridge, 1.0)
    s = bridge.base_state()
    assert [s.x, s.y, s.yaw, s.height] == pytest.approx([s0.x, s0.y, s0.yaw, s0.height], abs=0.002)
    assert abs(s.vx) < 1e-3 and abs(s.vy) < 1e-3
