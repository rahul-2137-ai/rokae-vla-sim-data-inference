"""Reach table for the standing robot: for each arm, hand position (grid over the table, two heights), hand yaw and roll,
is there a joint solution, and which.   python reachdb.py <scene.xml> [workers]   -> <bake>/reachdb.npz
Hand orientation = gripper pointing down, closing direction at angle yaw in the table plane, rolled about the closing axis."""
import sys, os, numpy as np, mujoco, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lean import lean_xml
XS = np.round(np.arange(-0.32, 0.3201, 0.02), 3); YS = np.round(np.arange(-0.28, 0.2601, 0.02), 3); ZS = np.array([0.775, 1.015])
YAWS = np.radians(np.arange(0, 360, 15)); ROLLS = np.radians([0, 12, -12, 24, -24])
def hand_R(ax, yaw, roll):
    c0 = np.array([np.cos(yaw), np.sin(yaw), 0.0]); u2 = np.cross([0, 0, 1.0], c0); z = np.cos(roll) * np.array([0, 0, -1.0]) + np.sin(roll) * u2
    x, y = (c0, np.cross(z, c0)) if ax == 0 else (np.cross(c0, z), c0); return np.column_stack([x, y, z])
def work(args):
    scene, side, ix = args; m = mujoco.MjModel.from_xml_path(lean_xml(scene)); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    jn = [f"{side}_joint{k}" for k in range(1, 8)]; qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn]); va = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
    lo, hi = m.jnt_range[[m.joint(n).id for n in jn]].T; site = m.site(f"{side}_tcp").id; rng = np.random.default_rng(abs(ix) + 7)
    Rs = d.site_xmat[site].reshape(3, 3); jaw = d.body(f"{side}_jaw_right").xpos - d.body(f"{side}_jaw_left").xpos; ax = int(np.argmax(np.abs((Rs.T @ jaw)[:2]))); q_home = d.qpos[qa].copy()
    def ik(pos, R, seed, qref=None, post=12):
        d.qpos[qa] = seed; best = None; left = post
        for it in range(100 + post):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); Rc = d.site_xmat[site].reshape(3, 3); ep = pos - d.site_xpos[site]; er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if it == 40 and best is None and (np.linalg.norm(ep) > 0.05 or np.linalg.norm(er) > 0.5): return None      # not getting there
            if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 1e-2:
                q = d.qpos[qa].copy()
                if np.minimum(q - lo, hi - q).min() > 0.015: best = q
                if left <= 0 or qref is None: break
                left -= 1
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jp, jr, site)
            J = np.vstack([jp[:, va], jr[:, va]]); Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6)); dq = Jp @ np.concatenate([ep, er])
            if qref is not None: dq = dq + (np.eye(7) - Jp @ J) @ (0.15 * (qref - d.qpos[qa]))
            d.qpos[qa] = np.clip(d.qpos[qa] + dq, lo + 0.02, hi - 0.02)
        return best
    # reference posture: hand hovering over the arm's own half of the table, gripper down, closing across the table
    sg = -1 if side == "left" else 1; by = float(d.qpos[m.jnt_qposadr[m.joint("base_y").id]]); rr = np.random.default_rng(5); cands = []
    for k in range(400):                                    # of many solutions for a central hand pose take the one furthest from all joint limits
        q = ik(np.array([sg * 0.20, by + 0.62, 0.90]), hand_R(ax, 0.0, 0.0), q_home if k == 0 else rr.uniform(lo, hi), None, 0)
        if q is not None: cands.append((float(np.min(np.minimum(q - lo, hi - q) / (hi - lo))), q))
    q_ready = max(cands, key=lambda c: c[0])[1] if cands else q_home
    if ix < 0: return q_ready
    ok = np.zeros((len(YS), len(ZS), len(YAWS), len(ROLLS)), bool); Q = np.zeros(ok.shape + (7,), np.float32)
    for iy, y in enumerate(YS):
        for iz, z in enumerate(ZS):
            last = None
            for iw, yaw in enumerate(YAWS):
                for ir, roll in enumerate(ROLLS):
                    R = hand_R(ax, yaw, roll); seeds = ([last] if last is not None else []) + ([Q[iy, 0, iw, ir]] if iz and ok[iy, 0, iw, ir] else []) + [q_ready] + [np.clip(q_ready + rng.normal(0, 0.5, 7), lo, hi) for _ in range(2)]
                    for sd in seeds:
                        q = ik(np.array([XS[ix], y, z]), R, sd, q_ready)
                        if q is not None: ok[iy, iz, iw, ir] = True; Q[iy, iz, iw, ir] = q; last = q; break
    return side, ix, ok, Q, ax
if __name__ == "__main__":
    scene = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 12; t0 = time.time()
    m = mujoco.MjModel.from_xml_path(lean_xml(scene)); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
    base = [float(d.qpos[m.jnt_qposadr[m.joint(n).id]]) for n in ("base_x", "base_y", "base_yaw", "lift")]
    out = {}; jobs = [(scene, s, ix) for s in ("left", "right") for ix in range(len(XS))]
    with Pool(nw) as pool:
        for side, ix, ok, Q, ax in pool.imap_unordered(work, jobs):
            out.setdefault(side, (np.zeros((len(XS),) + ok.shape, bool), np.zeros((len(XS),) + Q.shape, np.float32), ax)); out[side][0][ix] = ok; out[side][1][ix] = Q
    ready = {s_: work((scene, s_, -1)) for s_ in ("left", "right")}
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(scene)), "reachdb.npz"), xs=XS, ys=YS, zs=ZS, yaws=YAWS, rolls=ROLLS, base=np.array(base), ready_left=ready["left"], ready_right=ready["right"],
                        ok_left=out["left"][0], q_left=out["left"][1], ax_left=out["left"][2], ok_right=out["right"][0], q_right=out["right"][1], ax_right=out["right"][2])
    for s in ("left", "right"):
        both = out[s][0].all(axis=2); print(s, "arm: %.1f%% of (cell, yaw, roll) reachable at both heights; cells with any orientation: %d of %d" % (100 * both.mean(), both.any(axis=(2, 3)).sum(), both.shape[0] * both.shape[1]))
    print("reach table built in %.0f s" % (time.time() - t0))
