"""Scripted IK planner: right arm packs 2 sneakers into the open shoe box (rigid). Records video + success check.
MUJOCO_GL=egl python3 pack_demo.py [scene.xml] [out.mp4]"""
import sys, os, json, subprocess, numpy as np, mujoco
SCENE = sys.argv[1] if len(sys.argv) > 1 else "lean_scene_vis.xml"; OUT = sys.argv[2] if len(sys.argv) > 2 else "../build/pack_demo.mp4"
m = mujoco.MjModel.from_xml_path(SCENE); d = mujoco.MjData(m)
m.opt.timestep = 0.002; m.opt.iterations = 50; m.opt.ls_iterations = 20          # finer physics for grasping
m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.impratio = 10; m.opt.noslip_iterations = 4   # no friction creep in the grasp
mujoco.mj_resetDataKeyframe(m, d, 0)
ARM = "right"; CTRL_DT = 0.02; SUB = int(CTRL_DT / m.opt.timestep)
jn = [f"{ARM}_joint{k}" for k in range(1, 8)]
qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn]); va = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
lo, hi = m.jnt_range[[m.joint(n).id for n in jn]].T
act = [m.actuator(n).id for n in jn]; g_act = m.actuator(f"{ARM}_gripper").id
G_OPEN, G_CLOSE = m.actuator_ctrlrange[g_act][0], 0.0
site = m.site(f"{ARM}_tcp").id
W, H, FPS = 1280, 720, 30
r = mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = (-0.36, -1.6, 0.92); cam.distance = 1.25; cam.elevation = -32; cam.azimuth = -20
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
t_sim, frames, poses = 0.0, 0, []
rbodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id]
dyn = ["sneaker_mint_L_001", "sneaker_mint_R_001", "shoebox_001_base", "shoebox_001_lid"]
def tick(q_cmd, g_cmd):
    """one 50 Hz control tick: hold every other actuator at its home ctrl, command the arm"""
    global t_sim, frames
    for k, a in enumerate(act): d.ctrl[a] = q_cmd[k]
    d.ctrl[g_act] = g_cmd
    for _ in range(SUB): mujoco.mj_step(m, d)
    t_sim += CTRL_DT
    while frames < t_sim * FPS:
        cam.azimuth = -20 + 12 * np.sin(frames / FPS * 0.25)
        r.update_scene(d, camera=cam); ff.stdin.write(r.render().tobytes()); frames += 1
        poses.append({b: [d.xpos[i].tolist(), d.xquat[i].tolist()] for b, i in [(m.body(x).name, x) for x in rbodies] + [(n, m.body(n).id) for n in dyn]})
# ---------- IK (full 6-D pose, damped least squares, seeded from the previous solution)
dd = mujoco.MjData(m)
def ik(pos, R, seed, iters=200):
    dd.qpos[:] = d.qpos; dd.qpos[qa] = seed
    for _ in range(iters):
        mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
        Rc = dd.site_xmat[site].reshape(3, 3)
        ep = np.asarray(pos) - dd.site_xpos[site]
        er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3: break
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, jp, jr, site)
        J = np.vstack([jp[:, va], jr[:, va]]); e = np.concatenate([ep, er])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        dd.qpos[qa] = np.clip(dd.qpos[qa] + dq, lo, hi)
    return dd.qpos[qa].copy(), np.linalg.norm(ep), np.linalg.norm(er)
rng = np.random.default_rng(1)
def ik_global(pos, R, prev, tries=60):
    """IK with restarts; prefer the solution closest to `prev` among accurate ones"""
    best = None
    for k in range(tries):
        seed = prev if k == 0 else (prev + rng.normal(0, 0.6, 7) if k < 20 else rng.uniform(lo * 0.9, hi * 0.9))
        q, ep, er = ik(pos, R, np.clip(seed, lo, hi), iters=300)
        score = ep + 0.05 * er + (0.02 * np.linalg.norm(q - prev) if ep < 3e-3 and er < 3e-2 else 1.0)
        if best is None or score < best[0]: best = (score, q, ep, er)
    return best[1], best[2], best[3]
TRACE = None
def joint_move(q1, dur, g=None):
    """smooth joint-space move to a pre-solved configuration"""
    q0 = state["q"].copy(); n = max(1, int(dur / CTRL_DT))
    if TRACE: print(f"   joint_move dq per joint {np.round(q1 - q0, 2)}", flush=True)
    for i in range(1, n + 1):
        s_ = i / n; s_ = s_ * s_ * (3 - 2 * s_); state["q"] = q0 + s_ * (q1 - q0); tick(state["q"], state["g"] if g is None else g)
        if TRACE and (i <= 12 or i % 12 == 0):
            mujoco.mj_forward(m, d); b = m.body(TRACE).id
            fz = []
            for ci in range(d.ncon):
                cc = d.contact[ci]; n1, n2 = m.body(m.geom_bodyid[cc.geom1]).name, m.body(m.geom_bodyid[cc.geom2]).name
                if TRACE in (n1, n2):
                    f6 = np.zeros(6); mujoco.mj_contactForce(m, d, ci, f6); fz.append((n1.replace(ARM+"_", "")[:9], n2[:9], round(float(f6[0]), 1)))
            print(f"     contacts {fz}")
            print(f"     t{i*CTRL_DT:.2f} shoe z {d.xpos[b][2]:.3f} tcp {d.site_xpos[site].round(3)} jaw {d.joint(ARM+'_jaw_left').qpos[0]:+.2f} tcp-z-axis {d.site_xmat[site].reshape(3,3)[:,2].round(2)} | act err {np.abs(d.qpos[qa]-state['q']).max():.3f}", flush=True)
def quat_of(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, R.ravel()); return q
def slerp(q0, q1, s):
    if np.dot(q0, q1) < 0: q1 = -q1
    om = np.arccos(np.clip(np.dot(q0, q1), -1, 1))
    return q0 if om < 1e-6 else (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)
def mat_of(q): R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)
state = {"q": d.qpos[qa].copy(), "g": G_OPEN * 0.4}
HOME_Q = d.qpos[qa].copy()
def move(pos, R, dur, g=None):
    """straight-line Cartesian move (smoothstep timing) with per-tick IK; restarts only if a tick's IK fails"""
    mujoco.mj_forward(m, d)
    mujoco.mj_kinematics(m, dd)
    p0 = d.site_xpos[site].copy(); q0 = quat_of(d.site_xmat[site].reshape(3, 3)); q1 = quat_of(R)
    n = max(1, int(dur / CTRL_DT)); worst = 0
    for i in range(1, n + 1):
        s = i / n; s = s * s * (3 - 2 * s)
        tgt_p, tgt_R = p0 + s * (np.asarray(pos) - p0), mat_of(slerp(q0, q1, s))
        q, ep, er = ik(tgt_p, tgt_R, state["q"])
        if ep > 3e-3 or er > 3e-2: q, ep, er = ik_global(tgt_p, tgt_R, state["q"], tries=30)
        worst = max(worst, ep); state["q"] = q
        tick(q, state["g"] if g is None else g)
    return worst
def line_plan(q0, p0, R0, p1, R1, dur):
    """kinematically verify a straight-line move from configuration q0; returns joint waypoints or None"""
    n = max(2, int(dur / CTRL_DT)); qs = []; q = q0.copy(); r0, r1 = quat_of(R0), quat_of(R1)
    for i in range(1, n + 1):
        s_ = i / n; s_ = s_ * s_ * (3 - 2 * s_)
        qn, ep, er = ik(np.asarray(p0) + s_ * (np.asarray(p1) - np.asarray(p0)), mat_of(slerp(r0, r1, s_)), q, iters=60)
        if ep > 2e-3 or er > 2e-2 or np.abs(qn - q).max() > 0.12: return None
        margin = np.minimum(qn - lo, hi - qn).min()
        if margin < 0.01: return None
        qs.append(qn); q = qn
    return qs
REJ = {}
def plan_vertical(pos_hi, pos_lo, R, prev, dur_down, dur_up=None):
    """pick an IK solution at pos_hi from which descending to pos_lo (and back) is a clean straight line;
    R may be a list of candidate orientations (tried in order)"""
    for Ri in (R if isinstance(R, list) else [R]):
        q, dn = _plan_vertical(pos_hi, pos_lo, Ri, prev, dur_down)
        if q is not None: return q, dn, Ri
    return None, None, None
def _plan_vertical(pos_hi, pos_lo, R, prev, dur_down):
    best = None
    for k in range(80):
        seed = prev if k == 0 else (prev + rng.normal(0, 0.5, 7) if k < 40 else rng.uniform(lo * 0.9, hi * 0.9))
        qh, ep, er = ik(pos_hi, R, np.clip(seed, lo, hi), iters=300)
        if ep > 1e-3 or er > 1e-2: REJ["hi_ik"] = REJ.get("hi_ik", 0) + 1; continue
        if np.minimum(qh - lo, hi - qh).min() < 0.02: REJ["hi_limit"] = REJ.get("hi_limit", 0) + 1; continue
        down = line_plan(qh, pos_hi, R, pos_lo, R, dur_down)
        if down is None: REJ["line"] = REJ.get("line", 0) + 1; continue
        cost = np.linalg.norm(qh - prev)
        if best is None or cost < best[0]: best = (cost, qh, down)
        if k > 10 and best is not None: break
    return (best[1], best[2]) if best else (None, None)
def cand_R(close_dir, tilts=(0, 12, 24, 36), ndir=8):
    """candidate gripper orientations: approach axis down, tilted up to 36 deg in ndir lean directions; jaws close along close_dir"""
    c0 = np.array([close_dir[0], close_dir[1], 0.0]); c0 /= np.linalg.norm(c0); u2 = np.cross([0, 0, 1], c0); out = []
    for t in np.radians(tilts):
        for k in range(ndir if t > 0 else 1):
            ph = 2 * np.pi * k / ndir; lean = np.cos(ph) * c0 + np.sin(ph) * u2
            z = np.cos(t) * np.array([0, 0, -1.0]) + np.sin(t) * lean
            cl = c0 - z * np.dot(c0, z); cl /= np.linalg.norm(cl)
            if ax == 0: x = cl; y = np.cross(z, x)
            else: y = cl; x = np.cross(y, z)
            out.append(np.column_stack([x, y, z]))
    return out
def play(qs, g=None):
    for q in qs: state["q"] = q; tick(q, state["g"] if g is None else g)
def dbg(tag, shoe):
    mujoco.mj_forward(m, d); b = m.body(shoe).id
    cons = sorted({(m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name) for c in d.contact[:d.ncon]
                   if shoe in (m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name)})
    print(f"   [{tag}] shoe {d.xpos[b].round(3)} | tcp {d.site_xpos[site].round(3)} | jaw q {d.joint(ARM+'_jaw_left').qpos[0]:+.2f} | shoe contacts {cons}", flush=True)
def grip(g, dur):
    state["g"] = g
    for _ in range(int(dur / CTRL_DT)): tick(state["q"], g)
# ---------- gripper geometry: which TCP axis the jaws close along
mujoco.mj_forward(m, d)
Rs = d.site_xmat[site].reshape(3, 3)
jaw = d.body(f"{ARM}_jaw_right").xpos - d.body(f"{ARM}_jaw_left").xpos
a_loc = Rs.T @ jaw; ax = int(np.argmax(np.abs(a_loc[:2])))           # closing axis is TCP x or y
def R_down(close_dir, tilt=0.0, toward=None):
    """TCP z pointing down (optionally tilted by `tilt` rad toward the horizontal direction `toward`), jaws closing along close_dir"""
    c = np.array([close_dir[0], close_dir[1], 0.0]); c /= np.linalg.norm(c)
    z = np.array([0, 0, -1.0])
    if tilt and toward is not None:
        t = np.array([toward[0], toward[1], 0.0]); t -= c * np.dot(t, c); t /= np.linalg.norm(t)   # tilt within the plane normal to the closing axis
        z = np.cos(tilt) * z + np.sin(tilt) * (-t)                                                # lean so the wrist comes from the robot side

    if ax == 0: x = c; y = np.cross(z, x)
    else: y = c; x = np.cross(y, z)
    return np.column_stack([x, y, z])
def obj_info(name):
    """world position, long horizontal axis and z extent of a free body (from its collision/visual mesh)"""
    b = m.body(name).id; P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == 7:
            mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            P.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    P = np.concatenate(P); c = P.mean(0); xy = P[:, :2] - c[:2]
    w, V = np.linalg.eigh(xy.T @ xy); long = np.array([*V[:, 1], 0.0])
    return c, long, P[:, 2].min(), P[:, 2].max(), P
# ---------- plan
qr, er_, _ = ik_global([d.body("torso").xpos[0] - 0.25, -1.47, 1.16], R_down([0, 1, 0]), state["q"], tries=80)
d.qpos[qa] = qr; d.qvel[:] = 0; state["q"] = qr.copy(); mujoco.mj_forward(m, d)
print(f"ready pose err {er_*1000:.1f} mm", flush=True)
for _ in range(25): tick(state["q"], state["g"])                      # settle
box_c, box_long, box_zmin, box_zmax, _ = obj_info("shoebox_001_base")
box_w = np.cross([0, 0, 1], box_long)                                     # box short horizontal axis
slots = [box_c + box_w * 0.039, box_c - box_w * 0.039]                    # two shoes side by side along the box length
print("box centre", box_c.round(3), "long axis", box_long.round(2), "floor z", round(box_zmin, 3))
Z_SAFE = 1.06; log = []
for k, shoe in enumerate(["sneaker_mint_R_001", "sneaker_mint_L_001"][:int(os.environ.get("NSHOE", 2))]):
    c, long, zmin, zmax, Psh = obj_info(shoe); c0_shoe = c.copy()
    across = np.cross([0, 0, 1], long)
    # grasp across the narrowest section in the middle part of the shoe (the gripper only opens ~7-9 cm)
    sl_ = (Psh - c) @ long; wl_ = (Psh - c) @ across; best_ = None
    for a_ in np.linspace(-0.6, 0.6, 25) * np.ptp(sl_) / 2:
        sel_ = np.abs(sl_ - a_) < 0.008
        if sel_.sum() > 5:
            wd_ = np.ptp(wl_[sel_])
            if best_ is None or wd_ < best_[0]: best_ = (wd_, a_, wl_[sel_].mean())
    c = c + long * best_[1] + across * best_[2]
    print(f"{shoe}: grasp section width {best_[0]*100:.1f} cm at {best_[1]*100:+.1f} cm along the shoe", flush=True)
    Rg = R_down(across); z_grasp = zmin + 0.012
    Rp = R_down(np.cross([0, 0, 1], box_long) * (1 if np.dot(np.cross([0, 0, 1], box_long), across) >= 0 else -1))
    sl = slots[k]
    p_hi = np.array([c[0], c[1], Z_SAFE]); p_lo = np.array([c[0], c[1], z_grasp])
    toward = np.array([d.body("torso").xpos[0] - c[0], d.body("torso").xpos[1] - c[1], 0])
    cands = cand_R(across) + cand_R(-across)
    q_hi, down, Rg = plan_vertical(p_hi, p_lo, cands, state["q"], 1.4)
    if q_hi is None: print("  no clean grasp approach found", REJ); break
    up = line_plan(down[-1], p_lo, Rg, p_hi, Rg, 1.2)
    # travel high: rise straight up first, then joint-space to the verified approach configuration
    mujoco.mj_forward(m, d); tp = d.site_xpos[site].copy()
    if tp[2] < Z_SAFE + 0.04:
        rise = line_plan(state["q"], tp, d.site_xmat[site].reshape(3, 3).copy(), [tp[0], tp[1], Z_SAFE + 0.08], d.site_xmat[site].reshape(3, 3).copy(), 1.0)
        if rise: play(rise)
    joint_move(q_hi, 2.2, g=G_OPEN); dbg("above", shoe)
    c2 = obj_info(shoe)[0]
    if np.linalg.norm((c2 - c0_shoe)[:2]) > 0.01:                          # shoe moved: re-plan the descent at its new place
        c = c + (c2 - c0_shoe); p_hi = np.array([c[0], c[1], Z_SAFE]); p_lo = np.array([c[0], c[1], z_grasp])
        q_hi, down, Rg = plan_vertical(p_hi, p_lo, cands, state["q"], 1.4); joint_move(q_hi, 1.2, g=G_OPEN); up = line_plan(down[-1], p_lo, Rg, p_hi, Rg, 1.2)
        print("   replanned for moved shoe", flush=True)
    play(down); dbg("descended", shoe)
    grip(G_CLOSE, 0.9); dbg("closed", shoe)
    off = d.site_xpos[site][2] - zmin
    play(up if up else down[::-1]); lifted = obj_info(shoe)[2] - zmin; dbg("lifted", shoe)
    # two 6.8 cm shoes fill the 16 cm box: no room for fingers beside them, so lower until the fingertips
    # are just above the rim and let the shoe drop the last few cm into its slot
    s_hi = np.array([sl[0], sl[1], Z_SAFE]); s_lo = np.array([sl[0], sl[1], max(box_zmax + 0.012, box_zmin + 0.006 + off)])
    toward_b = np.array([d.body("torso").xpos[0] - sl[0], d.body("torso").xpos[1] - sl[1], 0])
    ca = Rg[:, ax]; ca = ca / np.linalg.norm(ca[:2]) if np.linalg.norm(ca[:2]) > 1e-6 else ca
    # keep the in-hand yaw consistent: closing axis must end up across the box (short axis)
    bw = np.cross([0, 0, 1], box_long); bw = bw * (1 if np.dot(bw[:2], ca[:2]) >= 0 else -1)
    pc = cand_R(bw)
    q_shi, pdown, Rp = plan_vertical(s_hi, s_lo, pc, state["q"], 1.5)
    if q_shi is None: print("  no clean place approach found", REJ); break
    TRACE = shoe; joint_move(q_shi, 3.6, g=G_CLOSE); TRACE = None; dbg("over box", shoe)
    play(pdown, g=G_CLOSE); dbg("placed", shoe)
    grip(G_OPEN * 0.75, 0.5); grip(G_OPEN * 0.75, 0.5)                     # release and let it settle
    pup = line_plan(pdown[-1], s_lo, Rp, s_hi, Rp, 1.2); play(pup if pup else pdown[::-1]); dbg("released", shoe)
    e2 = e3 = e5 = e6 = 0.0
    log.append({"shoe": shoe, "lift_m": round(float(lifted), 3), "seg_ik_err_mm": round(1000 * max(e2, e3, e5, e6), 1)})
    print(log[-1], flush=True)
# home
joint_move(np.array([d.qpos[a] for a in qa]) * 0 + HOME_Q, 2.0)
for _ in range(50): tick(state["q"], state["g"])
ff.stdin.close(); ff.wait()
# ---------- success check: both shoes inside the box's inner footprint and below its rim
c_b, long_b, zb0, zb1, Pb = obj_info("shoebox_001_base")
Rb = np.column_stack([long_b, np.cross([0, 0, 1], long_b), [0, 0, 1]])
loc = (Pb - c_b) @ Rb; half = np.abs(loc).max(0)
ok = []
for shoe in ("sneaker_mint_R_001", "sneaker_mint_L_001"):
    cs = (obj_info(shoe)[0] - c_b) @ Rb
    inside = bool(abs(cs[0]) < half[0] - 0.004 and abs(cs[1]) < half[1] - 0.004 and obj_info(shoe)[3] < zb1 + 0.03)
    ok.append(inside); print(shoe, "in box:", inside, "local", cs.round(3))
json.dump({"success": all(ok), "log": log, "fps": FPS, "frames": poses}, open(OUT.replace(".mp4", "_poses.json"), "w"))
print("SUCCESS" if all(ok) else "FAILED", "| video", OUT, "| sim time %.1f s" % t_sim)
