"""The ROKAE AR5 simulation (umi_env/sim/physics_v2) behind the robot_sdk topics."""
import copy
import itertools
import math

import mujoco
import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from robot_sdk.idl.geometry_msgs.msg.dds_ import Twist_
from robot_sdk.idl.robot_msgs.msg.dds_ import GripperCmd_, HeightCmd_, LowCmd_
import real_box
from sim_bridge import (BOX_FLAPS_FOLDED, ROKAE_LAYOUTS, ROKAE_MOBILE_SCENE, ROKAE_SCENE, SEG_ROOT, ShoeRandomizer,
                        SimBridge, load_sim, rokae_box_scene)


@pytest.fixture(scope="module")
def loaded():
    return load_sim(robot="rokae", layout="bimanual")


@pytest.fixture
def sim(loaded):
    m, d = copy.deepcopy(loaded[0]), copy.deepcopy(loaded[1])      # loading + settling takes a few seconds
    return m, d, SimBridge(m, d, rc)


@pytest.fixture(scope="module", params=["seg", "shell", "old"])
def original_loaded(request):
    return load_sim(robot="rokae", layout="original", box=request.param)


@pytest.fixture
def original_sim(original_loaded):
    m, d = copy.deepcopy(original_loaded[0]), copy.deepcopy(original_loaded[1])
    return m, d, SimBridge(m, d, rc)


@pytest.fixture(scope="module")
def rigid_loaded():
    return load_sim(robot="rokae", layout="bimanual", box="old")


@pytest.fixture
def rigid_sim(rigid_loaded):
    m, d = copy.deepcopy(rigid_loaded[0]), copy.deepcopy(rigid_loaded[1])
    return m, d, SimBridge(m, d, rc)


@pytest.fixture(scope="module")
def shell_loaded():
    return load_sim(robot="rokae", layout="bimanual", box="shell")


@pytest.fixture
def shell_sim(shell_loaded):
    m, d = copy.deepcopy(shell_loaded[0]), copy.deepcopy(shell_loaded[1])
    return m, d, SimBridge(m, d, rc)


# ---- the box: segmented real box (default), the one-sheet shell (box="shell") or the earlier rigid box (box="old") -----
def is_shell(m):
    return real_box.flex_id(m) >= 0


def is_seg(m):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, SEG_ROOT) >= 0


def box_xy(m, d):
    """Where the box stands: the middle of its bottom."""
    if is_shell(m):
        p = real_box.points(m, d)
        return p[p[:, 2] < p[:, 2].min() + 0.005][:, :2].mean(axis=0)
    return d.xpos[m.body(SEG_ROOT if is_seg(m) else "umi_brown_box").id][:2]


def box_trees(m):
    if is_shell(m):
        return {m.body_treeid[b] for b in real_box.bodies(m)}
    trees = {m.body_treeid[m.body("umi_brown_box").id]}
    if is_seg(m):
        trees.add(m.body_treeid[m.body(SEG_ROOT).id])
    return trees


def box_asleep(m, d):
    return all(d.tree_asleep[t] >= 0 for t in box_trees(m))


def box_awake(m, d):
    return any(d.tree_asleep[t] < 0 for t in box_trees(m))


def shove_box(m, d, speed):
    """Give the box a sideways speed (+x), which wakes it."""
    if is_shell(m):
        bodies = real_box.bodies(m)                              # each vertex: slide joints x, y, z
    elif is_seg(m):
        bodies = [m.body(SEG_ROOT).id, m.body("umi_brown_box").id]   # root (slide x first) and its name holder
    else:
        bodies = [m.body("umi_brown_box").id]
    for b in bodies:
        d.qvel[m.jnt_dofadr[m.body_jntadr[b]]] = speed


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


def test_the_camera_thread_also_sees_the_shell_box_where_the_sim_has_it(shell_loaded):
    m, d = shell_loaded
    cam = mujoco.MjData(m)
    cam.qpos[:] = d.qpos
    mujoco.mj_kinematics(m, cam)
    assert np.abs(cam.flexvert_xpos - d.flexvert_xpos).max() > 0.1      # the shell is not placed by kinematics ...
    mujoco.mj_flex(m, cam)                                               # ... until mj_flex (camera_server.py does it)
    assert np.abs(cam.flexvert_xpos - d.flexvert_xpos).max() < 1e-9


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
    cmd.motor_cmd[0].q = home(m, "left_joint1") - 0.3              # (+0.3 lowers the gripper onto the left shoe)
    bridge.on_low_cmd(cmd)
    run(m, d, bridge, 1.5)
    assert qpos(m, d, "left_joint1") == pytest.approx(home(m, "left_joint1") - 0.3, abs=0.01)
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
def test_gripper_pushing_the_sleeping_box_wakes_it_and_moves_it(original_sim):
    m, d, bridge = original_sim                    # the original layout: the box right under the left gripper
    assert box_asleep(m, d)
    p0 = box_xy(m, d).copy()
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
    assert box_awake(m, d)
    assert np.linalg.norm(box_xy(m, d) - p0) > 0.02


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
    box0 = box_xy(m, d).copy()
    cmd = hold_cmd(m, d); cmd.motor_cmd[0].q += 0.4                  # a command that is still active at the reset
    bridge.on_low_cmd(cmd)
    shove_box(m, d, 0.5)                                               # (wakes it)
    run(m, d, bridge, 1.0)
    assert np.linalg.norm(box_xy(m, d) - box0) > 0.01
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
    assert np.abs(box_xy(m, d) - box0).max() < 1e-6                      # the box is back where it was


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


# ---- where the objects start (run_sim.py --layout) -----------------------------------------------------------------
TABLE_X, TABLE_Y, TABLE_Z = 0.43, 0.31, 0.745                           # table top (widened): x +-0.43, y +-0.31, z 0.745


def _below(m, b, root):
    while b != 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def collision_bounds(m, d, body):
    """World axis-aligned bounds of a body's collision geoms, its child bodies (the box's walls and flaps) included;
    for the real shell box, of its vertices (grown by half the board thickness)."""
    if body == real_box.NAME and is_shell(m):
        p = real_box.points(m, d)
        return p.min(axis=0) - real_box.T / 2, p.max(axis=0) + real_box.T / 2
    if body == real_box.NAME and is_seg(m):
        body = SEG_ROOT                       # the name holder only carries collision-free copies of the old box
    root, pts = m.body(body).id, []
    for g in range(m.ngeom):
        if _below(m, m.geom_bodyid[g], root) and (m.geom_contype[g] or m.geom_conaffinity[g]):
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            pts += [p + R @ (c + np.array(s) * h) for s in itertools.product((-1, 1), repeat=3)]
    return np.min(pts, axis=0), np.max(pts, axis=0)


def check_bimanual_layout(m, d):
    for body, (x, y, yaw) in ROKAE_LAYOUTS["bimanual"].items():
        lo, hi = collision_bounds(m, d, body)
        assert -TABLE_X < lo[0] and hi[0] < TABLE_X and -TABLE_Y < lo[1] and hi[1] < TABLE_Y   # on the table
        assert lo[2] == pytest.approx(TABLE_Z, abs=0.01)
        if body == real_box.NAME and (is_shell(m) or is_seg(m)):
            assert box_xy(m, d) == pytest.approx([x, y], abs=0.005)            # it settled where it was put
            assert box_asleep(m, d)
            continue
        b = m.body(body).id
        R = d.xmat[b].reshape(3, 3)
        assert d.xpos[b][:2] == pytest.approx([x, y], abs=0.005)              # it settled where it was put ...
        assert math.degrees(math.acos(min(R[2, 2], 1.0))) < 2.0             # ... flat ...
        d_yaw = (math.degrees(math.atan2(R[1, 0], R[0, 0])) - yaw + 180) % 360 - 180
        assert abs(d_yaw) < 2.0                                              # (180 and -180 are the same turn)
        assert d.tree_asleep[m.body_treeid[b]] >= 0                           # ... and at rest
    box, left, right = (collision_bounds(m, d, n) for n in ("umi_brown_box", "umi_sneaker_L", "umi_sneaker_R"))
    assert box[0][0] < 0 < box[1][0]                                         # the box in the middle, at the back, ...
    assert box[1][1] > TABLE_Y - 0.03
    assert box[1][1] - box[0][1] > box[1][0] - box[0][0]                     # ... lengthwise (long side toward the robot)
    assert left[1][0] < 0 < right[0][0]                                      # the left shoe on robot-left (-x) ...
    assert left[1][1] < box[0][1] - 0.015 and right[1][1] < box[0][1] - 0.015   # ... both in front of the box
    return box


def test_the_default_box_is_the_segmented_real_box_on_the_team_settings(loaded):
    m, d = loaded
    assert is_seg(m) and not is_shell(m)
    seg, holder = m.body(SEG_ROOT).id, m.body("umi_brown_box").id
    assert m.body_subtreemass[seg] + m.body_subtreemass[holder] == pytest.approx(0.148, abs=1e-6)   # weighed 148 g
    assert m.body_subtreemass[holder] < 0.002                               # the name holder is a 1 g ghost
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE and m.opt.noslip_iterations == 0
    assert m.nskin > 0                                                      # the photo skin


def test_bimanual_layout_has_the_segmented_box_in_the_middle_and_a_shoe_on_each_side(loaded):
    m, d = loaded
    box = check_bimanual_layout(m, d)
    seg, holder = m.body(SEG_ROOT).id, m.body("umi_brown_box").id
    R = d.xmat[seg].reshape(3, 3)
    assert math.degrees(math.atan2(R[1, 0], R[0, 0])) == pytest.approx(90.0, abs=1.0)   # long side toward the robot
    assert math.degrees(math.acos(min(R[2, 2], 1.0))) < 1.0                             # flat
    assert np.linalg.norm(d.xpos[holder][:2] - d.xpos[seg][:2]) < 0.002                 # the holder moved with it
    assert box[1][2] > TABLE_Z + 0.25                                       # the new box's lid stands up (80 deg)


def test_the_worn_box_type_lies_its_lid_and_flaps_flat():
    m, d = load_sim(rokae_box_scene("seg", "max"), robot="rokae", layout="bimanual")
    lo, hi = collision_bounds(m, d, "umi_brown_box")
    assert hi[2] < TABLE_Z + 0.14                                           # nothing stands above the walls
    assert box_asleep(m, d) and d.ntree_awake == 2


def test_the_shell_box_is_the_measured_box_and_the_scene_runs_what_it_needs(shell_loaded):
    m, d = shell_loaded
    assert m.body_mass[real_box.bodies(m)].sum() == pytest.approx(0.148, abs=1e-6)   # the weighed faces
    f = real_box.flex_id(m)
    assert m.flex_priority[f] == 1 and m.flex_friction[f][0] == pytest.approx(real_box.FRICTION)
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE and m.opt.noslip_iterations == 0
    assert m.ntex > 0 and m.mat_texid[m.flex_matid[f]].max() >= 0                     # the photo texture is on it
    check_bimanual_layout(m, d)
    p = real_box.points(m, d)
    bottom = p[p[:, 2] < TABLE_Z + 0.005]
    span = bottom.max(axis=0) - bottom.min(axis=0)
    assert span[1] == pytest.approx(real_box.L - real_box.T, abs=0.003)      # 30.5 cm along y (toward the robot) ...
    assert span[0] == pytest.approx(real_box.B - real_box.T, abs=0.003)      # ... 18 cm across


def test_the_rigid_box_is_still_there_on_request_with_its_flaps_folded(rigid_loaded):
    m, d = rigid_loaded
    assert not is_shell(m) and not is_seg(m)
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST and m.opt.noslip_iterations == 4
    box = check_bimanual_layout(m, d)
    assert box[1][2] < TABLE_Z + 0.11                                        # flaps folded: nothing above the walls
    for joint, (_, rest) in BOX_FLAPS_FOLDED.items():
        assert m.qpos_spring[m.jnt_qposadr[m.joint(joint).id]] == rest


def test_the_original_layout_is_the_scene_as_built(original_loaded):
    m, d = original_loaded
    # the segmented box's scene stands it where the team placed it clear of the robot (T015); the others as built
    assert box_xy(m, d) == pytest.approx([-0.108, 0.0945] if is_seg(m) else [-0.19, -0.06], abs=0.01)
    assert d.xpos[m.body("umi_sneaker_L").id][:2] == pytest.approx([0.045, -0.145], abs=0.01)
    assert d.xpos[m.body("umi_sneaker_R").id][:2] == pytest.approx([0.165, -0.145], abs=0.01)
    assert collision_bounds(m, d, "umi_brown_box")[1][2] > TABLE_Z + 0.2   # its far flap / lid stands up, as built


@pytest.mark.parametrize("box", ["seg", "shell", "old"])
def test_by_default_the_box_stands_lengthwise_on_the_left_and_both_shoes_on_the_right(box):
    from sim_bridge import DEFAULT_LAYOUT
    assert DEFAULT_LAYOUT == "box_left"
    m, d = load_sim(robot="rokae", box=box)
    bx, left, right = (collision_bounds(m, d, n) for n in ("umi_brown_box", "umi_sneaker_L", "umi_sneaker_R"))
    assert box_xy(m, d) == pytest.approx({"seg": [-0.09, -0.10], "old": [-0.18, 0.05], "shell": [-0.16, 0.06]}[box],
                                         abs=0.005)                          # the box on the left ...
    assert box_asleep(m, d) and d.ntree_awake == 2                           # ... settled, at rest
    assert left[0][0] > -0.01 and right[0][0] > left[1][0]                  # both shoes right of the middle
    for n, x in (("umi_sneaker_L", 0.075), ("umi_sneaker_R", 0.195)):          # 3 cm right of where they are built
        assert d.xpos[m.body(n).id][:2] == pytest.approx([x, -0.145], abs=0.005)
    assert -TABLE_X < bx[0][0] and bx[1][1] < TABLE_Y and -TABLE_Y < bx[0][1]   # on the table
    robot = {b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id}
    assert not [c for c in d.contact[:d.ncon] if m.geom_bodyid[c.geom1] in robot or m.geom_bodyid[c.geom2] in robot]
    if box != "old":                                                         # (the old box is 30 x 22.5 cm)
        foot = real_box.points(m, d) if is_shell(m) else None
        R = d.xmat[m.body(SEG_ROOT).id].reshape(3, 3) if is_seg(m) else None
        if is_seg(m):                                                        # lengthwise: long side along y ...
            assert R[1, 0] == pytest.approx(1.0, abs=0.01)                  # ... lid (+y in the box) on robot-left
            lid = [b for b in range(m.nbody) if m.body(b).name.startswith("rbox_lid")]
            assert max(d.xpos[b][0] for b in lid) < box_xy(m, d)[0]            # the open side faces the shoes
        else:
            bottom = foot[foot[:, 2] < TABLE_Z + 0.005]
            span = bottom.max(axis=0) - bottom.min(axis=0)
            assert span[1] > span[0] + 0.1


def test_the_default_box_is_clear_of_the_robot_and_the_shoes():
    m, d = load_sim(robot="rokae")
    fr = np.zeros(6)

    def colliders(*roots):
        out = []
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_contype[g] == 128:
                continue                                                     # (128: the name holder's ghosts)
            b = m.geom_bodyid[g]
            while b and m.body(b).name not in roots:
                b = m.body_parentid[b]
            if b:
                out.append(g)
        return out

    box, robot, shoes = colliders(SEG_ROOT), colliders("robot"), colliders("umi_sneaker_L", "umi_sneaker_R")
    gap = lambda A, B: min(mujoco.mj_geomDistance(m, d, a, b, 0.3, fr) for a in A for b in B)
    assert gap(box, robot) > 0.025 and gap(box, shoes) > 0.02               # the team's T015 rule


def test_the_table_is_widened_to_both_sides_and_its_look_follows():
    from sim_bridge import TABLE_TOP, TABLE_WIDTH, TABLE_WIDTH_BUILT
    built, m, d = load_sim(robot="rokae", table_width=TABLE_WIDTH_BUILT), *load_sim(robot="rokae")
    m0, d0 = built
    assert 2 * m.geom(TABLE_TOP).size[0] == pytest.approx(TABLE_WIDTH)
    assert 2 * m0.geom(TABLE_TOP).size[0] == pytest.approx(TABLE_WIDTH_BUILT, abs=1e-6)
    assert m.geom(TABLE_TOP).size[1] == pytest.approx(m0.geom(TABLE_TOP).size[1])          # front to back stays
    grow = (TABLE_WIDTH - TABLE_WIDTH_BUILT) / 2
    for name in ("col_umi_table_frame_0", "col_umi_table_frame_7"):                       # legs move out
        assert abs(m.geom(name).pos[0]) == pytest.approx(abs(m0.geom(name).pos[0]) + grow, abs=1e-6)
    def drawn_x(model, data):                                                           # the table in the room mesh
        xs = []
        for g in range(model.ngeom):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_contype[g] or model.geom_bodyid[g]:
                continue
            mid = model.geom_dataid[g]
            V = model.mesh_vert[model.mesh_vertadr[mid]:][:model.mesh_vertnum[mid]]
            W = V @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            top = W[(np.abs(W[:, 1]) < 0.3) & (np.abs(W[:, 2] - TABLE_Z) < 0.005) & (np.abs(W[:, 0]) < 0.6)]
            xs += list(top[:, 0])
        return min(xs), max(xs)
    lo, hi = drawn_x(m, d)
    assert lo == pytest.approx(-TABLE_WIDTH / 2, abs=0.005) and hi == pytest.approx(TABLE_WIDTH / 2, abs=0.005)
    lo0, hi0 = drawn_x(m0, d0)
    assert hi0 == pytest.approx(TABLE_WIDTH_BUILT / 2, abs=0.005)


def test_an_unknown_layout_is_refused():
    with pytest.raises(ValueError, match="layout"):
        load_sim(robot="rokae", layout="sideways")


# ---- random shoe starts (run_sim.py: at launch and on Backspace) ----------------------------------------------------
SHOES = ShoeRandomizer.SHOES


def shoe_contacts(m, d):
    """Contacts of a shoe with anything but the table (world) and itself."""
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if (b1.startswith("umi_sneaker") or b2.startswith("umi_sneaker")) and "world" not in (b1, b2) \
                and b1[:13] != b2[:13]:
            out.append((b1, b2))
    return out


def test_random_shoe_starts_stay_near_their_spots_on_the_table_clear_of_the_box_and_swap_half_the_time(sim):
    m, d, bridge = sim
    r = bridge.randomize_shoes(jitter=0.03, yaw=20.0, seed=5)
    swaps, turns = 0, []
    for _ in range(40):
        bridge.reset()
        swapped, poses = bridge.last_reset
        swaps += swapped
        slots = r.slots[::-1] if swapped else r.slots
        for n, (x0, y0, yaw0) in zip(SHOES, slots):
            x, y, yaw = poses[n]
            assert abs(x - x0) <= 0.03 + 1e-9 and abs(y - y0) <= 0.03 + 1e-9
            turn = math.degrees((yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
            assert abs(turn) <= 20.0 + 1e-9
            turns.append(abs(turn))
            b = m.body(n).id
            assert d.xpos[b][:2] == pytest.approx([x, y], abs=1e-6)       # placed there, awake, flat, on the table
            assert d.tree_asleep[m.body_treeid[b]] < 0
            lo, hi = collision_bounds(m, d, n)
            assert -TABLE_X < lo[0] and hi[0] < TABLE_X and -TABLE_Y < lo[1] and hi[1] < TABLE_Y
        assert not shoe_contacts(m, d)                                     # not in the box, not in each other
    assert 10 <= swaps <= 30                                               # half of the time
    assert max(turns) > 10 and np.mean(turns) > 3                          # the turns are used, not all tiny


def test_by_default_the_shoes_start_turned_as_far_as_fits_in_front_of_the_rigid_box(rigid_sim):
    m, d, bridge = rigid_sim
    r = bridge.randomize_shoes(seed=9)
    assert r.yaw == pytest.approx(math.pi)
    turns = []
    for _ in range(40):
        bridge.reset()
        swapped, poses = bridge.last_reset
        for n, (_, _, yaw0) in zip(SHOES, r.slots[::-1] if swapped else r.slots):
            turns.append(abs(math.degrees((poses[n][2] - yaw0 + math.pi) % (2 * math.pi) - math.pi)))
        assert not shoe_contacts(m, d)
        for n in SHOES:
            lo, hi = collision_bounds(m, d, n)
            assert -TABLE_X < lo[0] and hi[0] < TABLE_X and -TABLE_Y < lo[1] and hi[1] < TABLE_Y
    turns = np.array(turns)
    # in front of the lengthwise box a shoe fits crosswise, turned up to ~30 deg either way, or the same the other
    # way round (toe left / toe right): both ways come up, and the turns are used
    assert np.all((turns <= 48) | (turns >= 132))
    assert (turns >= 132).sum() >= 15 and (turns <= 48).sum() >= 15
    assert np.sum((turns > 10) & (turns < 170)) >= 20


def test_by_default_the_shoes_start_turned_as_far_as_fits_beside_the_real_box(sim):
    # the real box is narrower than the old one with its flaps folded out (it reaches x +0.09 instead of +0.14), so
    # beside it a shoe has room to turn further; every start still fits on the table and touches nothing
    m, d, bridge = sim
    bridge.randomize_shoes(seed=9)
    turns = []
    for _ in range(40):
        bridge.reset()
        swapped, poses = bridge.last_reset
        for n, (_, _, yaw0) in zip(SHOES, bridge.randomizer.slots[::-1] if swapped else bridge.randomizer.slots):
            turns.append(abs(math.degrees((poses[n][2] - yaw0 + math.pi) % (2 * math.pi) - math.pi)))
        assert not shoe_contacts(m, d)
        for n in SHOES:
            lo, hi = collision_bounds(m, d, n)
            assert -TABLE_X < lo[0] and hi[0] < TABLE_X and -TABLE_Y < lo[1] and hi[1] < TABLE_Y
    turns = np.array(turns)
    assert (turns >= 132).sum() >= 15 and (turns <= 48).sum() >= 15      # toe left and toe right both come up
    assert np.sum((turns > 10) & (turns < 170)) >= 20


def test_random_shoes_settle_where_they_were_put_and_fall_asleep(sim):
    m, d, bridge = sim
    bridge.randomize_shoes(seed=7)
    bridge.reset()
    swapped, poses = bridge.last_reset
    robot_q = d.qpos[bridge._qadr].copy()
    run(m, d, bridge, 1.5)
    for n in SHOES:
        b = m.body(n).id
        assert d.xpos[b][:2] == pytest.approx(poses[n][:2], abs=0.003)     # it did not slide or tip
        assert d.xpos[b][2] == pytest.approx(TABLE_Z, abs=0.005)
        assert d.tree_asleep[m.body_treeid[b]] >= 0                        # asleep again: costs nothing
    assert not shoe_contacts(m, d)
    assert d.qpos[bridge._qadr] == pytest.approx(robot_q, abs=0.01)         # the robot held its start pose


def test_the_same_seed_gives_the_same_tables_and_swapping_can_be_turned_off(loaded):
    m, d = loaded
    a = ShoeRandomizer(m, d, seed=11)
    b = ShoeRandomizer(m, d, seed=11)
    draws_a = [a.draw() for _ in range(5)]
    draws_b = [b.draw() for _ in range(5)]
    for (sa, pa), (sb, pb) in zip(draws_a, draws_b):
        assert sa == sb and all(pa[n] == pb[n] for n in SHOES)
    assert any(s for s, _ in draws_a) or any(s for s, _ in [a.draw() for _ in range(20)])
    c = ShoeRandomizer(m, d, swap=False, seed=11)
    assert not any(c.draw()[0] for _ in range(30))
    assert "swapped" in a.describe(draws_a[0]) and "cm" in a.describe(draws_a[0])


def test_an_impossible_randomization_falls_back_to_the_layout_spots(loaded):
    m, d = loaded
    r = ShoeRandomizer(m, d, jitter=0.5, yaw=90.0, seed=1)                 # nothing fits: the shoes would leave the table
    r.TRIES = 20
    swapped, poses = r.draw()
    assert not swapped and all(poses[n] == slot for n, slot in zip(SHOES, r.slots))


def test_a_plain_reset_still_puts_the_shoes_back_exactly(sim):
    m, d, bridge = sim
    start = d.qpos.copy()
    bridge.reset()
    assert bridge.last_reset is None and np.array_equal(d.qpos, start)


def test_the_real_box_always_glows_as_bright_as_when_selected():
    # without it the box looked dark brown in the dim room and only bright while clicked in the viewer
    from sim_bridge import BOX_EMISSION, _box_materials
    for box in ("seg", "shell"):
        m, _ = load_sim(rokae_box_scene("old" if box == "shell" else box), robot="rokae", box="shell" if box == "shell" else None)
        mats = _box_materials(m)
        assert mats and all(m.mat_emission[k] == pytest.approx(BOX_EMISSION) for k in mats), box
        assert BOX_EMISSION == pytest.approx(m.vis.global_.glow)
