"""The packaged arms-only model (models/ar5_arms.xml) against the robot model the simulator uses."""
import os

import mujoco
import numpy as np
import pytest

from robot_sdk import rokae_config as rc
from pico_teleop.kinematics import MODEL_PATH

SIM_MODEL = os.path.join(os.path.dirname(__file__), "../../../umi_env/sim/physics_v2/build_fixed/scene_lean_robot.xml")


def test_model_has_the_14_arm_joints_in_low_cmd_order_with_the_sdk_limits():
    m = mujoco.MjModel.from_xml_path(MODEL_PATH)
    assert m.nq == 14
    assert [m.joint(i).name for i in range(m.njnt)] == rc.JOINT_NAMES
    assert m.jnt_range.ravel().tolist() == pytest.approx([x for r in rc.JOINT_LIMITS for x in r])


def _torso_relative_tcps(model, data, q):
    for i, name in enumerate(rc.JOINT_NAMES):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = q[i]
    mujoco.mj_kinematics(model, data)
    tb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    Rt, pt = data.xmat[tb].reshape(3, 3), data.xpos[tb]
    out = []
    for site in ("left_tcp", "right_tcp"):
        s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        out += [Rt.T @ (data.site_xpos[s] - pt), Rt.T @ data.site_xmat[s].reshape(3, 3)]
    return out


@pytest.mark.skipif(not os.path.exists(SIM_MODEL), reason="simulator model not found next to data_collection_ws")
def test_gripper_tips_match_the_simulator_model_in_any_pose():
    ours = mujoco.MjModel.from_xml_path(MODEL_PATH)
    sim = mujoco.MjModel.from_xml_path(SIM_MODEL)
    d_ours, d_sim = mujoco.MjData(ours), mujoco.MjData(sim)
    rng = np.random.default_rng(0)
    lo, hi = np.array(rc.JOINT_LIMITS).T
    for _ in range(25):
        q = rng.uniform(lo, hi)
        for a, b in zip(_torso_relative_tcps(ours, d_ours, q), _torso_relative_tcps(sim, d_sim, q)):
            assert a == pytest.approx(b, abs=1e-9)
