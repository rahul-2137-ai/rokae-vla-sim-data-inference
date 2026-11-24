"""Reach of both arms for a robot that stands still: for each table cell, can the hand get there gripper-down (any yaw,
tilt up to 20 deg) at grasp height and at carry height?  python reach_fixed.py scene.xml base_y lift"""
import sys, numpy as np, mujoco
m = mujoco.MjModel.from_xml_path(sys.argv[1]); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); by, lift = float(sys.argv[2]), float(sys.argv[3])
d.qpos[m.jnt_qposadr[m.joint("base_y").id]] = by; d.qpos[m.jnt_qposadr[m.joint("lift").id]] = lift; d.qpos[m.jnt_qposadr[m.joint("base_x").id]] = 0.0
rng = np.random.default_rng(0)
def setup(side):
    jn = [f"{side}_joint{k}" for k in range(1, 8)]; qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn]); va = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
    lo, hi = m.jnt_range[[m.joint(n).id for n in jn]].T; return qa, va, lo, hi, m.site(f"{side}_tcp").id, d.qpos[qa].copy()
def ik(S, pos, R, seed):
    qa, va, lo, hi, site, _ = S; d.qpos[qa] = seed
    for _ in range(120):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); Rc = d.site_xmat[site].reshape(3, 3); ep = pos - d.site_xpos[site]; er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        if np.linalg.norm(ep) < 1.5e-3 and np.linalg.norm(er) < 1.5e-2: return True
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, va], jr[:, va]]); d.qpos[qa] = np.clip(d.qpos[qa] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er])), lo + 0.02, hi - 0.02)
    return False
def Rdown(yaw, tilt, tdir):
    z = np.array([np.sin(tilt) * np.cos(tdir), np.sin(tilt) * np.sin(tdir), -np.cos(tilt)]); x = np.array([np.cos(yaw), np.sin(yaw), 0.0]); x = x - z * (x @ z); x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])
xs = np.arange(-0.30, 0.301, 0.05); ys = np.arange(0.28, -0.301, -0.04)
ORI = [(yw, 0.0, 0.0) for yw in np.radians([0, 45, 90, 135, 180, 225, 270, 315])] + [(yw, np.radians(20), td) for yw in np.radians([0, 90, 180, 270]) for td in np.radians([90, 270])]
for side in ("left", "right"):
    S = setup(side); print(f"\n{side} arm, base y {by}, lift {lift}: number of gripper-down orientations (of {len(ORI)}) reachable at BOTH z=0.78 and z=1.00; columns x = -0.30 .. 0.30 (5 cm), rows y = +0.28 (far) .. -0.30 (near)")
    for y in ys:
        row = ""
        for x in xs:
            n = 0
            for yw, tl, td in ORI:
                R = Rdown(yw, tl, td); ok = True
                for z in (0.78, 1.00):
                    if not any(ik(S, np.array([x, y, z]), R, S[5] if k == 0 else rng.uniform(S[2], S[3])) for k in range(4)): ok = False; break
                n += ok
            row += "%2d " % n
        print(f"  y={y:+.2f}  {row}")
