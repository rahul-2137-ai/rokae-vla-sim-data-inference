"""Reachability of one arm with a top-down gripper over the table, for several base positions / lift heights."""
import sys, numpy as np, mujoco
m = mujoco.MjModel.from_xml_path(sys.argv[1]); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
side = sys.argv[2] if len(sys.argv) > 2 else "left"
jn = [f"{side}_joint{k}" for k in range(1, 8)]; qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn]); va = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
lo, hi = m.jnt_range[[m.joint(n).id for n in jn]].T; site = m.site(f"{side}_tcp").id; rng = np.random.default_rng(0)
q_home = d.qpos[qa].copy()
def ik(pos, R, seed):
    d.qpos[qa] = seed
    for _ in range(150):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        Rc = d.site_xmat[site].reshape(3, 3); ep = pos - d.site_xpos[site]; er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 1e-2: return True
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jp, jr, site)
        J = np.vstack([jp[:, va], jr[:, va]]); d.qpos[qa] = np.clip(d.qpos[qa] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er])), lo + 0.02, hi - 0.02)
    return False
def Rdown(yaw, tilt=0.0):
    z = np.array([np.sin(tilt) * 0, np.sin(tilt), -np.cos(tilt)]); x = np.array([np.cos(yaw), np.sin(yaw), 0.0]); x = x - z * (x @ z); x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])
bxq, byq, lq = (m.jnt_qposadr[m.joint(n).id] for n in ("base_x", "base_y", "lift"))
xs = np.arange(-0.30, 0.31, 0.06); ys = np.arange(-0.30, 0.16, 0.06)
for by in (-0.80, -0.70, -0.62):
    for lift in (0.569, 0.47, 0.37):
        d.qpos[byq] = by; d.qpos[lq] = lift; d.qpos[bxq] = 0.0
        print(f"\\nbase y {by} lift {lift} (shoulders {0.745 + 0.40 - (0.569 - lift):.2f} m): rows y from +0.12 (far) to -0.30 (near); cols x -0.30..0.30 relative to the base; digit = number of yaws (0,90,180,270) reachable at z=0.78")
        for y in ys[::-1]:
            row = ""
            for x in xs:
                n = 0
                for yaw in (0, np.pi / 2, np.pi, -np.pi / 2):
                    ok = False
                    for k in range(6):
                        if ik(np.array([x, y, 0.78]), Rdown(yaw), q_home if k == 0 else rng.uniform(lo, hi)): ok = True; break
                    n += ok
                row += str(n)
            print(f"  y={y:+.2f}  {row}")
