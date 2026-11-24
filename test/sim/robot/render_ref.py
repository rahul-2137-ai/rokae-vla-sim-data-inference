"""Render the true-geometry reference assembly from several angles (MuJoCo, EGL). -> refs_v2/base/*.png"""
import mujoco, numpy as np, json
from PIL import Image
x = open("ref_assembly.xml").read().replace("<worldbody>", '<worldbody><light pos="2.5 -1.5 3.5" dir="-0.6 0.35 -1" diffuse=".75 .75 .75" specular=".3 .3 .3"/><light pos="1.5 2.5 3" dir="-0.4 -0.6 -1" diffuse=".45 .45 .45" castshadow="false"/><light pos="-2 0 2.5" dir="1 0 -0.6" diffuse=".3 .3 .3" castshadow="false"/><geom type="plane" size="8 8 .1" rgba=".78 .78 .79 1"/>', 1)
x = x.replace("<asset>", '<asset><texture name="sky" type="skybox" builtin="gradient" rgb1=".86 .86 .87" rgb2=".66 .66 .68" width="512" height="512"/>', 1)
x = x.replace('<visual>', '<visual><headlight ambient=".25 .25 .25" diffuse=".2 .2 .2" specular="0 0 0"/>', 1)
m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m)
d.joint("linear_rail").qpos = 0.774
def ik(side, target, axis):
    s = m.site(f"{side}_tcp").id; js = [m.joint(f"{side}_joint{k}").id for k in range(1, 8)]
    qa = [m.jnt_qposadr[j] for j in js]; va = [m.jnt_dofadr[j] for j in js]; lo, hi = m.jnt_range[js].T
    a = np.array(axis, float); a /= np.linalg.norm(a)
    for _ in range(500):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jp, jr, s)
        e = np.concatenate([np.array(target) - d.site_xpos[s], 0.4 * np.cross(d.site_xmat[s].reshape(3, 3)[:, 2], a)])
        J = np.vstack([jp[:, va], jr[:, va]]); dq = J.T @ np.linalg.solve(J @ J.T + 2e-3 * np.eye(6), e)
        d.qpos[qa] = np.clip(d.qpos[qa] + 0.4 * dq, lo, hi)
    return np.linalg.norm(e[:3])
import itertools
best_l = None     # choose the IK branch with the lowest elbow (upper arm hanging down, human-like)
for j1 in (-1.2, 0, 1.2):
    for j2 in (-1.5, -0.8, 0.8, 1.5):
        for j4 in (0.8, 1.6):
            for k, v in enumerate([j1, j2, 0, j4, 0, 0, 0]): d.joint(f"left_joint{k+1}").qpos = v
            e = ik("left", (0.50, 0.24, 0.92), (0.5, 0, -1))
            mujoco.mj_kinematics(m, d); ez = d.body("left_link4").xpos[2]; ey = d.body("left_link4").xpos[1]
            score = ez + 0.5 * abs(ey - 0.24) + (10 if e > 0.005 else 0)
            if best_l is None or score < best_l[0]: best_l = (score, [d.joint(f"left_joint{k}").qpos[0] for k in range(1, 8)], e)
for k, v in enumerate(best_l[1]): d.joint(f"left_joint{k+1}").qpos = v
print("left ik err", round(float(best_l[2]), 4), "elbow score", round(float(best_l[0]), 3))
ql = np.array([d.joint(f"left_joint{k}").qpos[0] for k in range(1, 8)])
mujoco.mj_kinematics(m, d); tl = d.site("left_tcp").xpos.copy(); Rl = d.site("left_tcp").xmat.reshape(3, 3).copy()
best = None
for sg in itertools.product((1, -1), repeat=7):       # right arm = mirror of left about the x-z plane
    for k in range(7): d.joint(f"right_joint{k+1}").qpos = sg[k] * ql[k]
    mujoco.mj_kinematics(m, d); tr = d.site("right_tcp").xpos
    err = np.linalg.norm(tr - tl * np.array([1, -1, 1]))
    if best is None or err < best[0]: best = (err, sg)
for k in range(7): d.joint(f"right_joint{k+1}").qpos = best[1][k] * ql[k]
print("mirror err", round(float(best[0]), 4), best[1])
for side in ("left", "right"):
    d.joint(f"{side}_jaw_left").qpos = -0.25; d.joint(f"{side}_jaw_right").qpos = 0.25
mujoco.mj_forward(m, d)
json.dump({"q": d.qpos.tolist()}, open("refs_v2/pose.json", "w"))
r = mujoco.Renderer(m, 1500, 2000); cam = mujoco.MjvCamera()
views = {"01_front34": (205, -10, 2.5, (0.1, 0, 0.88)), "02_front": (180, -6, 2.4, (0.1, 0, 0.88)), "03_side": (90, -5, 2.4, (0.05, 0, 0.88)),
         "04_rear34": (330, -12, 2.5, (0.05, 0, 0.88)), "05_chest_close": (210, -14, 1.15, (0.25, 0, 1.25)), "06_carriage_close": (300, -10, 1.0, (0.12, 0, 1.15)),
         "07_base_close": (210, -20, 1.4, (0.05, 0, 0.3)), "08_low": (200, 14, 2.2, (0.1, 0, 0.9)), "09_high": (220, -48, 2.5, (0.2, 0, 0.8)), "10_wrist_close": (230, -20, 0.7, (0.56, 0.2, 1.02))}
for n, (az, el, dist, la) in views.items():
    cam.azimuth, cam.elevation, cam.distance = az, el, dist; cam.lookat[:] = la
    r.update_scene(d, cam); Image.fromarray(r.render()).save(f"refs_v2/base/{n}.png")
print("rendered", len(views))
