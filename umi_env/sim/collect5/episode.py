"""One randomised scripted shoe-packing episode in the UMI room (heel-pinch grasp, mobile base, one arm).
  MUJOCO_GL=egl python episode.py <scene.xml> <episode_dir> <spec.json>
The spec (written by collect.py from dr_config.json) fixes everything that is randomised: which shoe pair and box, start
poses, masses and friction, order and slots, speed, camera pose / lens / image effects, scene colours and light level.
Physics and planning only (about 15 s): writes <episode_dir>/data.npz (30 Hz: full qpos, states, actions, phase labels)
and meta.json (spec + result). Videos are rendered afterwards from data.npz by render.py."""
import sys, os, json, subprocess, time, numpy as np, mujoco, cv2
SCENE = sys.argv[1]; EDIR = sys.argv[2]; SPEC = json.load(open(sys.argv[3])); SEED = int(SPEC["seed"])
os.makedirs(EDIR, exist_ok=True); OUT = os.path.join(EDIR, "grid.mp4"); T_WALL = time.time()
BOX_NAME, SHOES = SPEC["box"], {"right": SPEC["shoes"]["right"], "left": SPEC["shoes"]["left"]}
SPEED = float(SPEC.get("speed", 1.0)); BAKE = os.path.dirname(os.path.abspath(SCENE))

CJ = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cam.json")))
CJ["fisheye_f_px"] *= float(SPEC.get("camera", {}).get("focal_scale", 1.0))
JAW_OPEN = float(os.environ.get("JAW_OPEN", 0.436))         # heel pinch: the stock jaw range is enough          # rad; the stock jaw opens 0.436 rad (88 mm), too little margin for a 76 mm shoe waist
JAW_SHUT = float(os.environ.get("JAW_SHUT", 0.12))          # the stock jaws stop 18 mm apart at angle 0; let them close on a 12 mm heel wall
def widen_jaws(mdl):
    for sd in ("left", "right"):
        for jn_ in ("_jaw_left", "_jaw_right"):
            j = mdl.joint(sd + jn_).id; lo_, hi_ = mdl.jnt_range[j]
            mdl.jnt_range[j] = (-JAW_OPEN, JAW_SHUT) if lo_ < -0.1 else (-JAW_SHUT, JAW_OPEN)
        mdl.actuator_ctrlrange[mdl.actuator(sd + "_gripper").id] = (-JAW_OPEN, JAW_SHUT)
m = mujoco.MjModel.from_xml_path(SCENE); widen_jaws(m)
# park every free object this episode does not use (other shoe / box variants): out of sight, no gravity, no contacts
ACTIVE = {BOX_NAME, *SHOES.values(), *SPEC.get("keep", ["umi_printed_lid"])}; _pk = 0
for j_ in range(m.njnt):
    if m.jnt_type[j_] != mujoco.mjtJoint.mjJNT_FREE: continue
    b_ = m.jnt_bodyid[j_]
    if m.body(b_).name in ACTIVE: continue
    m.body_gravcomp[b_] = 1.0; m.qpos0[m.jnt_qposadr[j_]:m.jnt_qposadr[j_] + 3] = (6.0 + 0.6 * _pk, 6.0, -3.0); _pk += 1
    for g_ in range(m.ngeom):
        if m.geom_bodyid[g_] == b_: m.geom_contype[g_] = 0; m.geom_conaffinity[g_] = 0
for ci, cn in enumerate(("umi_head_cam",)):                     # head camera mount tolerance
    cj = SPEC.get("camera", {}); cid = m.camera(cn).id; m.cam_pos[cid] += np.array(cj.get("head_dpos", [0, 0, 0]))
    rv = np.radians(np.array(cj.get("head_drot_deg", [0, 0, 0]), float)); qd = np.zeros(4); ang = np.linalg.norm(rv)
    if ang > 1e-9:
        mujoco.mju_axisAngle2Quat(qd, rv / ang, ang); qn = np.zeros(4); mujoco.mju_mulQuat(qn, m.cam_quat[cid], qd); m.cam_quat[cid] = qn
d = mujoco.MjData(m)
m.opt.timestep = 0.002; m.opt.iterations = 50; m.opt.ls_iterations = 20
m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.impratio = 10; m.opt.noslip_iterations = 4
mujoco.mj_resetDataKeyframe(m, d, 0)
for j_ in range(m.njnt):                                    # parked objects: the keyframe holds their built poses, move them away
    if m.jnt_type[j_] == mujoco.mjtJoint.mjJNT_FREE and m.body(m.jnt_bodyid[j_]).name not in ACTIVE:
        a_ = m.jnt_qposadr[j_]; d.qpos[a_:a_ + 3] = m.qpos0[a_:a_ + 3]
PH = SPEC.get("physics", {})
for g in range(m.ngeom):                                    # empty shoe box ~0.25 kg, rubbery cardboard-on-ply friction
    if m.body(m.geom_bodyid[g]).name == BOX_NAME and m.geom_type[g] == 6:
        m.geom_friction[g][0] = 1.0 if m.geom(g).name.endswith("_w0") else 0.35      # grippy underside, smooth board walls (fingers slide along them)
bb = m.body(BOX_NAME).id; scale = float(PH.get("box_mass", 0.25)) / m.body_mass[bb] if m.body_mass[bb] > 0 else 1.0
m.body_mass[bb] *= scale; m.body_inertia[bb] *= scale
for sn_ in SHOES.values():                                  # shoe mass and friction
    sb_ = m.body(sn_).id; sc_ = float(PH.get("shoe_mass", 0.18)) / m.body_mass[sb_]; m.body_mass[sb_] *= sc_; m.body_inertia[sb_] *= sc_
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == sb_ and m.geom_contype[g]: m.geom_friction[g][0] = float(PH.get("shoe_friction", 1.0))
for g in range(m.ngeom):
    if m.geom(g).name.startswith("col_umi_table_top"): m.geom_friction[g][0] = float(PH.get("table_friction", 1.0))
for g in range(m.ngeom):                                    # soft finger pads resist the shoe pivoting about the grip axis
    if "jaw" in m.body(m.geom_bodyid[g]).name and m.geom_contype[g]:
        m.geom_friction[g][1] = 0.06; m.geom_condim[g] = max(m.geom_condim[g], 4); m.geom_friction[g][0] *= float(PH.get("pad_friction_scale", 1.0))
CTRL_DT = 0.02; SUB = int(CTRL_DT / m.opt.timestep); rng = np.random.default_rng(1000 + SEED)
# planning copy of the model: contact margins on the box and shoes so plans keep >= 3 mm clearance from them
mp = mujoco.MjModel.from_xml_path(SCENE); widen_jaws(mp)
CLEAR_BODIES = {mp.body(n).id for n in (BOX_NAME, *SHOES.values())}
for g in range(mp.ngeom):
    if mp.geom_bodyid[g] in CLEAR_BODIES and mp.geom_contype[g]: mp.geom_margin[g] = 0.004
dd = mujoco.MjData(mp)
CLEAR_TOL = 0.002
def subtree(b0):
    out = set(); stack = [b0]
    while stack:
        b = stack.pop(); out.add(b); stack += [c for c in range(m.nbody) if m.body_parentid[c] == b and c != b]
    return out
class Arm:
    def __init__(self, side):
        self.side = side; jn = [f"{side}_joint{k}" for k in range(1, 8)]
        self.qa = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn]); self.va = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
        self.lo, self.hi = m.jnt_range[[m.joint(n).id for n in jn]].T
        self.act = [m.actuator(n).id for n in jn]; self.g_act = m.actuator(f"{side}_gripper").id
        self.site = m.site(f"{side}_tcp").id; self.bodies = subtree(m.body(f"{side}_mount").id)
        self.G_OPEN = m.actuator_ctrlrange[self.g_act][0]; self.G_CLOSE = m.actuator_ctrlrange[self.g_act][1]
        self.q = d.qpos[self.qa].copy(); self.g = self.G_OPEN * 0.4
ARMS = {s: Arm(s) for s in ("right", "left")}
PACK_ARM = os.environ.get("PACK_ARM", "left")             # one arm packs both shoes (as one hand does in the UMI clips)
arms = {"right": ARMS[PACK_ARM], "left": ARMS[PACK_ARM]}  # job key -> the arm that does it
dyn = [SHOES["left"], SHOES["right"], BOX_NAME, "umi_printed_lid"]
# ---------- no rendering here: this pass only simulates and logs; render.py replays the logged qpos (see collect.py)
FPS = 30; t_sim, frames, poses, LOG = 0.0, 0, [], []
PHASE = ["start"]
rbodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id]
def render_grid(): pass
def log_state():
    row = {"t": t_sim, "phase": PHASE[0], "qpos": d.qpos.astype(np.float32).copy(), "base_xy_yaw": np.array([d.qpos[BXQ], d.qpos[BYQ], d.qpos[BWQ]]), "base_cmd": np.array([BASE["x"], BASE["y"], BASE["yaw"]]),
           "lift": float(d.qpos[m.jnt_qposadr[m.joint("lift").id]])}
    for a in ARMS.values():
        row[a.side + "_q"] = d.qpos[a.qa].copy(); row[a.side + "_q_cmd"] = a.q.copy(); row[a.side + "_grip_cmd"] = a.g
        row[a.side + "_jaw"] = float(d.joint(a.side + "_jaw_left").qpos[0])
        row[a.side + "_tcp_pos"] = d.site_xpos[a.site].copy(); row[a.side + "_tcp_quat"] = quat_of(d.site_xmat[a.site].reshape(3, 3))
    for n in dyn:
        b = m.body(n).id; row[n + "_pos"] = d.xpos[b].copy(); row[n + "_quat"] = d.xquat[b].copy()
    LOG.append(row)
BXQ, BYQ, BWQ = (m.jnt_qposadr[m.joint(n).id] for n in ("base_x", "base_y", "base_yaw"))
AVX, AVY, AWZ = (m.actuator(n).id for n in ("base_vx", "base_vy", "base_wz"))
BASE = {"x": float(d.qpos[BXQ]), "y": float(d.qpos[BYQ]), "yaw": float(d.qpos[BWQ])}; BASE_OVR = [None]
def tick():
    global t_sim, frames
    d.ctrl[AVX] = np.clip(6.0 * (BASE["x"] - d.qpos[BXQ]), -0.3, 0.3); d.ctrl[AVY] = np.clip(6.0 * (BASE["y"] - d.qpos[BYQ]), -0.3, 0.3)
    d.ctrl[AWZ] = np.clip(6.0 * (BASE["yaw"] - d.qpos[BWQ]), -0.5, 0.5)
    for a in ARMS.values():
        for k, ai in enumerate(a.act): d.ctrl[ai] = a.q[k]
        d.ctrl[a.g_act] = a.g
    for _ in range(SUB): mujoco.mj_step(m, d)
    t_sim += CTRL_DT
    while frames < t_sim * FPS:
        render_grid(); log_state(); frames += 1
        poses.append({m.body(b).name: [d.xpos[b].round(5).tolist(), d.xquat[b].round(6).tolist()] for b in rbodies + [m.body(n).id for n in dyn]})
def move_base(x, y, speed=0.12 * SPEED):
    """slide the mobile base to (x, y) with a smooth profile; arms hold their pose"""
    x0, y0 = BASE["x"], BASE["y"]; dist = float(np.hypot(x - x0, y - y0)); n = max(10, int(dist / speed / CTRL_DT))
    for i in range(1, n + 1):
        s_ = i / n; s_ = s_ * s_ * (3 - 2 * s_); BASE["x"], BASE["y"] = x0 + s_ * (x - x0), y0 + s_ * (y - y0); tick()
    wait(0.4)
def wait(sec):
    for _ in range(int(sec / CTRL_DT)): tick()
# ---------- kinematics
def quat_of(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R).ravel()); return q
def mat_of(q): R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)
def slerp(q0, q1, s):
    if np.dot(q0, q1) < 0: q1 = -q1
    om = np.arccos(np.clip(np.dot(q0, q1), -1, 1)); return q0 if om < 1e-6 else (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)
def ik(a, pos, R, seed, iters=200):
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = seed
    if BASE_OVR[0] is not None: dd.qpos[BXQ], dd.qpos[BYQ] = BASE_OVR[0]
    for _ in range(iters):
        mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
        Rc = dd.site_xmat[a.site].reshape(3, 3); ep = np.asarray(pos) - dd.site_xpos[a.site]
        er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3: break
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, jp, jr, a.site)
        J = np.vstack([jp[:, a.va], jr[:, a.va]]); e = np.concatenate([ep, er])
        dd.qpos[a.qa] = np.clip(dd.qpos[a.qa] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), a.lo, a.hi)
    return dd.qpos[a.qa].copy(), np.linalg.norm(ep), np.linalg.norm(er)
def ik_global(a, pos, R, prev, tries=60):
    best = None
    for k in range(tries):
        seed = prev if k == 0 else (prev + rng.normal(0, 0.6, 7) if k < 20 else rng.uniform(a.lo * 0.9, a.hi * 0.9))
        q, ep, er = ik(a, pos, R, np.clip(seed, a.lo, a.hi), 300)
        sc = ep + 0.05 * er + (0.02 * np.linalg.norm(q - prev) if ep < 3e-3 and er < 3e-2 else 1.0)
        if best is None or sc < best[0]: best = (sc, q, ep, er)
    return best[1:]
def tcp_pose(data, a): return data.site_xpos[a.site].copy(), data.site_xmat[a.site].reshape(3, 3).copy()
def collides(a, q, ignore=(), carried=None):
    """kinematic collision check for arm `a` at q (other robot parts / objects as in the live sim); `carried`=(body, T)"""
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = q
    if BASE_OVR[0] is not None: dd.qpos[BXQ], dd.qpos[BYQ] = BASE_OVR[0]
    if carried:
        mujoco.mj_kinematics(m, dd); p, R = tcp_pose(dd, a); b = m.body(carried[0]).id; jq = m.jnt_qposadr[m.body_jntadr[b]]
        pr, Rr = carried[1]; dd.qpos[jq:jq + 3] = p + R @ pr; dd.qpos[jq + 3:jq + 7] = quat_of(R @ Rr)
    mujoco.mj_forward(mp, dd)
    inv = set(a.bodies) | ({m.body(carried[0]).id} if carried else set()); ign = {m.body(n).id for n in ignore}
    for c in dd.contact[:dd.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        near = (b1 in CLEAR_BODIES) or (b2 in CLEAR_BODIES)
        if c.dist > (CLEAR_TOL if near else -0.0015): continue    # CLEAR_TOL > 0: keep clearance; < 0: light contact allowed
        if (b1 in inv) != (b2 in inv):
            other = b2 if b1 in inv else b1; mine = b1 if b1 in inv else b2
            if other not in ign: return m.body(other).name + "|" + m.body(mine).name + "|" + (m.geom(c.geom1).name if b1 == other else m.geom(c.geom2).name)
    return None
WHY = {}
def line_plan(a, q0, p0, R0, p1, R1, dur, ignore=(), carried=None, check=True):
    n = max(2, int(dur / SPEED / CTRL_DT)); qs = []; q = q0.copy(); r0, r1 = quat_of(R0), quat_of(R1)
    for i in range(1, n + 1):
        s = i / n; s = s * s * (3 - 2 * s)
        qn, ep, er = ik(a, np.asarray(p0) + s * (np.asarray(p1) - np.asarray(p0)), mat_of(slerp(r0, r1, s)), q, 60)
        if ep > 2e-3 or er > 2e-2: WHY["ik"] = WHY.get("ik", 0) + 1; return None
        if np.abs(qn - q).max() > 0.12 * max(1.0, SPEED): WHY["jump"] = WHY.get("jump", 0) + 1; return None
        if np.minimum(qn - a.lo, a.hi - qn).min() < 0.01: WHY["limit"] = WHY.get("limit", 0) + 1; return None
        if check and (i % 2 == 0 or i == n):
            h = collides(a, qn, ignore, carried)
            if h: WHY[f"col:{h}@{i}/{n}"] = WHY.get(f"col:{h}@{i}/{n}", 0) + 1; return None
        qs.append(qn); q = qn
    return qs
def cand_R(a, close_dir, tilts=(0, 12, 24, 36), ndir=8):
    c0 = np.array([close_dir[0], close_dir[1], 0.0]); c0 /= np.linalg.norm(c0); u2 = np.cross([0, 0, 1], c0); out = []
    for t in np.radians(tilts):
        for k in range(ndir if t > 0 else 1):
            ph = 2 * np.pi * k / ndir; z = np.cos(t) * np.array([0, 0, -1.0]) + np.sin(t) * (np.cos(ph) * c0 + np.sin(ph) * u2)
            cl = c0 - z * np.dot(c0, z); cl /= np.linalg.norm(cl)
            x, y = (cl, np.cross(z, cl)) if a.ax == 0 else (np.cross(cl, z), cl)
            out.append(np.column_stack([x, y, z]))
    return out
def plan_vertical(a, p_hi, p_lo, Rs, prev, dur, ignore=(), carried=None):
    for R in Rs:
        best = None
        for k in range(60):
            seed = prev if k == 0 else (prev + rng.normal(0, 0.5, 7) if k < 30 else rng.uniform(a.lo * 0.9, a.hi * 0.9))
            qh, ep, er = ik(a, p_hi, R, np.clip(seed, a.lo, a.hi), 300)
            if ep > 1e-3 or er > 1e-2 or np.minimum(qh - a.lo, a.hi - qh).min() < 0.02: continue
            if collides(a, qh, ignore, carried): continue
            dn = line_plan(a, qh, p_hi, R, p_lo, R, dur, ignore, carried)
            if dn is None: continue
            cost = np.linalg.norm(qh - prev)
            if best is None or cost < best[0]: best = (cost, qh, dn)
            if k > 8: break
        if best: return best[1], best[2], R
    return None, None, None
def joint_move(targets, dur):
    """move several arms together in joint space (each: (arm, q_target, gripper or None))"""
    q0 = {a.side: a.q.copy() for a, _, _ in targets}; n = max(1, int(dur / SPEED / CTRL_DT))
    for i in range(1, n + 1):
        s = i / n; s = s * s * (3 - 2 * s)
        for a, q1, g in targets:
            a.q = q0[a.side] + s * (q1 - q0[a.side]); a.g = a.g if g is None else g
        tick()
MO = SPEC.get("motion", {}); EVENTS = []; MOSTAT = {}
def catmull(P, n):
    """n samples of a C1 piecewise-cubic Hermite spline through control points P (Catmull-Rom tangents, chord-length knots)"""
    P = np.asarray(P, float); k = len(P); t = np.concatenate([[0], np.cumsum(np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-6))]); t /= t[-1]
    M = np.zeros_like(P)
    for i in range(k):
        a_, b_ = max(i - 1, 0), min(i + 1, k - 1); M[i] = (P[b_] - P[a_]) / max(t[b_] - t[a_], 1e-9)
    M[0] *= 0.5; M[-1] *= 0.5                                  # soft start / arrival
    out = []
    for u in np.linspace(0, 1, n):
        i = min(np.searchsorted(t, u, side="right") - 1, k - 2); h = t[i + 1] - t[i]; x = (u - t[i]) / h
        out.append((2 * x**3 - 3 * x**2 + 1) * P[i] + (x**3 - 2 * x**2 + x) * h * M[i] + (-2 * x**3 + 3 * x**2) * P[i + 1] + (x**3 - x**2) * h * M[i + 1])
    return np.array(out)
def time_warp(n):
    """monotone 0..1 progress with a bell-shaped (minimum-jerk) speed profile and slow random speed wobble"""
    u = np.linspace(0, 1, n); base = 30 * u**2 * (1 - u)**2                  # min-jerk speed
    wob = 1 + float(MO.get("speed_wobble", 0.15)) * np.sin(2 * np.pi * (rng.uniform(0.6, 1.8) * u + rng.uniform())) * np.sin(np.pi * u)
    v = np.maximum(base * wob, 1e-4); s_ = np.cumsum(v); return (s_ - s_[0]) / (s_[-1] - s_[0])
def reach(a, p1, R1, q_goal=None, ignore=(), carried=None, label=""):
    """free-space move of the hand to joint goal q_goal (hand pose p1, R1) along a random curved path: a C1 Hermite spline in
    joint space through 1-2 via configurations obtained by IK of randomly displaced Cartesian via points"""
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = a.q; mujoco.mj_kinematics(m, dd); p0, R0 = tcp_pose(dd, a); p1 = np.asarray(p1, float)
    if q_goal is None:
        q_goal, ep_, er_ = ik_global(a, p1, R1, a.q, 20)
    q0 = a.q.copy(); dist = float(np.linalg.norm(p1 - p0)); r0, r1 = quat_of(R0), quat_of(R1); done_ = False
    for attempt in range(3):
        k = 1 if dist < 0.30 else int(rng.integers(1, 3)); ctrl = [q0]; dirv = (p1 - p0) / max(dist, 1e-6); side_ = np.cross(dirv, [0, 0, 1.0]); side_ = side_ / max(np.linalg.norm(side_), 1e-6)
        cv_ = float(MO.get("curvature", 0.12)) * (0.5 ** attempt)
        for i in range(1, k + 1):
            f_ = float(np.clip(i / (k + 1) + rng.uniform(-0.08, 0.08), 0.15, 0.85)); c_ = p0 + f_ * (p1 - p0) + side_ * rng.normal(0, cv_ * dist) + np.array([0, 0, abs(rng.normal(0, cv_ * dist * 0.6))])
            c_[2] = max(c_[2], min(p0[2], p1[2])); seed_ = q0 + f_ * (q_goal - q0)
            qv, ep, er = ik(a, c_, mat_of(slerp(r0, r1, f_)), seed_, 60)
            ctrl.append(qv if (ep < 5e-3 and np.abs(qv - seed_).max() < 0.6) else seed_ + rng.normal(0, 0.03 * (0.5 ** attempt), 7))
        ctrl.append(q_goal); jd = float(np.abs(q_goal - q0).max()); v_ = rng.uniform(*MO.get("hand_speed", [0.22, 0.42])) * SPEED
        n = max(12, int(max(0.7, dist / v_ * 1.9, jd / (1.2 * SPEED)) / CTRL_DT)); qs_ = catmull(ctrl, n)[np.clip((time_warp(n) * (n - 1)).round().astype(int), 0, n - 1)]
        qs_ = np.clip(qs_, a.lo + 0.005, a.hi - 0.005); ok = True
        for i in range(0, n, 4):
            h_ = collides(a, qs_[i], ignore, carried)
            if h_: MOSTAT["col:" + h_[:40]] = MOSTAT.get("col:" + h_[:40], 0) + 1; ok = False; break
        if not ok: continue
        qs = list(qs_) + [q_goal]; hz = MO.get("hesitation", {})
        if rng.random() < float(hz.get("probability", 0.0)) and n > 40:        # hesitate: stop part-way, back off a little, go on
            c_ = int(n * rng.uniform(0.45, 0.75)); back = int(rng.integers(6, 16)); play([(a, qs[:c_])]); wait(rng.uniform(*hz.get("pause_s", [0.2, 0.7])))
            play([(a, qs[c_ - back:c_][::-1])]); wait(rng.uniform(0.1, 0.4)); play([(a, qs[c_ - back:])]); EVENTS.append({"t": round(t_sim, 2), "event": "hesitation", "phase": label})
        else: play([(a, qs)])
        done_ = True; MOSTAT["spline ok"] = MOSTAT.get("spline ok", 0) + 1; break
    if not done_:
        MOSTAT["fallback"] = MOSTAT.get("fallback", 0) + 1; joint_move([(a, q_goal, None)], 2.0)
    return done_
def pause(lo=0.0, hi=None):
    r_ = MO.get("pause_s", [0.0, 0.35]); wait(rng.uniform(lo if hi is not None else r_[0], hi if hi is not None else r_[1]))
def play(seqs):
    """play several precomputed joint trajectories in parallel: [(arm, qs)]"""
    for i in range(max(len(qs) for _, qs in seqs)):
        for a, qs in seqs: a.q = qs[min(i, len(qs) - 1)]
        tick()
def grip(vals, dur):
    for a, g in vals: a.g = g
    wait(dur)
def obj_pts(name):
    b = m.body(name).id; P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == 7:
            mid = m.geom_dataid[g]; v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            P.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(P)
TOE_LOCAL = {}
def shoe_frame(name):
    c, L, A, sole, P = _shoe_frame(name); b = m.body(name).id; Rb = d.xmat[b].reshape(3, 3)
    TOE_LOCAL[name] = np.array([1.0, 0.0, 0.0])                         # the shoe model's local +x is heel -> toe
    L2 = Rb @ TOE_LOCAL[name]; L2[2] = 0; L2 /= np.linalg.norm(L2); A2 = np.cross([0, 0, 1], L2)
    return c, L2, A2, sole, P
def _shoe_frame(name):
    """centroid, toe direction (unit, horizontal), across direction, sole z, points"""
    mujoco.mj_forward(m, d); P = obj_pts(name); c = P.mean(0); xy = P[:, :2] - c[:2]
    w, V = np.linalg.eigh(xy.T @ xy); L = np.array([*V[:, 1], 0.0]); A = np.cross([0, 0, 1], L)
    s = (P - c) @ L; wd = (P - c) @ A; h = np.ptp(s) / 2
    wp, wn = np.ptp(wd[(s > 0.3 * h) & (s < 0.8 * h)]), np.ptp(wd[(s < -0.3 * h) & (s > -0.8 * h)])
    if wn > wp: L, A = -L, -A                                  # toe = the end with the wide forefoot
    return c, L, A, P[:, 2].min(), P
# ---------- gripper closing axis in the TCP frame
mujoco.mj_forward(m, d)
for a in arms.values():
    Rs = d.site_xmat[a.site].reshape(3, 3); jaw = d.body(f"{a.side}_jaw_right").xpos - d.body(f"{a.side}_jaw_left").xpos
    a.ax = int(np.argmax(np.abs((Rs.T @ jaw)[:2])))
# ---------- start: robot at its home keyframe; small random changes of the object start poses (seed 0 = as built)
for a in ARMS.values(): a.q_home = a.q.copy(); a.g = a.G_OPEN
START = {}
def set_pose(name, xy, yaw_deg):
    """place a free object on its support: x, y and yaw from the spec, height and tilt as built"""
    b = m.body(name).id; jq = m.jnt_qposadr[m.body_jntadr[b]]; d.qpos[jq:jq + 2] = xy; y_ = np.radians(yaw_deg)
    d.qpos[jq + 2] = TABLE_Z_BUILD; d.qpos[jq + 3:jq + 7] = (np.cos(y_ / 2), 0, 0, np.sin(y_ / 2)); START[name] = d.qpos[jq:jq + 7].round(5).tolist()
TABLE_Z_BUILD = 0.745
for nm_, ps_ in SPEC["poses"].items(): set_pose(nm_, ps_["xy"], ps_["yaw_deg"])
BASE["x"] += float(SPEC.get("robot", {}).get("base_dxy", [0, 0])[0]); BASE["y"] += float(SPEC.get("robot", {}).get("base_dxy", [0, 0])[1])
d.qpos[BXQ], d.qpos[BYQ] = BASE["x"], BASE["y"]
d.qvel[:] = 0; mujoco.mj_forward(m, d); wait(0.6)
TABLE_Z = 0.745; Z_SAFE = TABLE_Z + 0.27
box = BOX_NAME
def box_corners(name):
    """world corners of a body's box colliders (its physical footprint)"""
    b = m.body(name).id; P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == 6 and m.geom_contype[g]:
            h = m.geom_size[g]; Rg_ = d.geom_xmat[g].reshape(3, 3)
            C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
            P.append(C @ Rg_.T + d.geom_xpos[g])
    return np.concatenate(P)
Pb = box_corners(box); bc = Pb.mean(0); xy = Pb[:, :2] - bc[:2]; _, V = np.linalg.eigh(xy.T @ xy)        # colliders only: the visual mesh has flaps
BL = np.array([*V[:, 1], 0.0]); BW = np.cross([0, 0, 1], BL); half_w = np.ptp((Pb - bc) @ BW) / 2; floor_z = Pb[:, 2].min() + 0.004; rim_z = Pb[:, 2].max()
print(f"box centre {bc.round(3)} long {BL.round(2)} inner half-width {half_w-0.004:.3f} floor {floor_z:.3f} rim {rim_z:.3f}", flush=True)
jobs = dict(SHOES)
# ---------- 1) joint grasp+place planning per arm: a grasp orientation whose yaw-rotated copy is reachable low in the box
def Rz(t): c_, s_ = np.cos(t), np.sin(t); return np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]])
DBG = {}
def plan_arm(side, shoe, slot_opts, toe_opts):
    r_ = _plan_arm(side, shoe, slot_opts, toe_opts)
    if r_ is None: print(f"  {side}: no plan (slot {slot_opts}, toe {np.round(toe_opts[0][:2], 2)}); gp/why:", {k: v for k, v in DBG.items() if not k.startswith('grasp_col')}, dict(sorted(WHY.items(), key=lambda kv: -kv[1])[:4]), flush=True)
    DBG.clear(); WHY.clear(); return r_
def _plan_arm(side, shoe, slot_opts, toe_opts):
    a = arms[side]; c, L, A, sole, P = shoe_frame(shoe); b = m.body(shoe).id
    s_ = (P - c) @ L; wd = (P - c) @ A; best = None
    for t in np.linspace(-0.5, 0.4, 19) * np.ptp(s_) / 2:
        sel = np.abs(s_ - t) < 0.008
        if sel.sum() > 5 and (best is None or np.ptp(wd[sel]) < best[0]): best = (np.ptp(wd[sel]), t, wd[sel].mean())
    gp = c + L * best[1] + A * best[2]; half_sw = np.ptp(wd) / 2
    g_hi, g_lo = np.array([gp[0], gp[1], Z_SAFE]), np.array([gp[0], gp[1], sole + 0.012])
    DBG["grasp_xyz"] = 0; print(f"  {side}: grasp point {g_lo.round(3)} shoe width there {best[0]*1000:.0f} mm, toe dir {L.round(2)}", flush=True)
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    for Rg in sorted(cand_R(a, A) + cand_R(a, -A), key=lambda R: -R[2, 2] * -1):
        qg, ep, er = ik_global(a, g_lo, Rg, a.q, 10)
        if ep > 1.5e-3 or er > 1.5e-2: DBG["grasp_ik"] = DBG.get("grasp_ik", 0) + 1; DBG["grasp_ik_best_mm"] = min(DBG.get("grasp_ik_best_mm", 1e9), round(ep * 1000, 1)); continue
        h_ = collides(a, qg, ignore=(shoe,))
        if h_: DBG["grasp_col:" + h_] = DBG.get("grasp_col:" + h_, 0) + 1; continue
        DBG["grasp_ok"] = DBG.get("grasp_ok", 0) + 1
        T = (Rg.T @ (pb - g_lo), Rg.T @ Rb)                                 # shoe in the TCP frame (no slip)
        for dz in (0.004, 0.012, 0.025, 0.035, 0.045):
            for ss in slot_opts:
                lat = ss * (half_w - 0.004 - half_sw - 0.005)
                for td in toe_opts:
                    psi = np.arctan2(td[1], td[0]) - np.arctan2(L[1], L[0]); Rp = Rz(psi) @ Rg
                    off = Rp @ T[0]; xy = (bc + BW * lat)[:2] - off[:2]
                    p_lo = np.array([xy[0], xy[1], floor_z + dz + (pb[2] - sole) - off[2]])   # body origin is the bbox centre, not the sole
                    qp, ep2, er2 = ik_global(a, p_lo, Rp, qg, 10)
                    if ep2 > 1.5e-3 or er2 > 1.5e-2:
                        DBG["place_ik"] = DBG.get("place_ik", 0) + 1
                        if ep2 < DBG.get("place_best_mm", 1e9): DBG["place_best_mm"] = round(float(ep2) * 1000, 1); DBG["place_best_rot"] = round(float(er2), 3); DBG["place_best_p"] = str(p_lo.round(3))
                        continue
                    h_ = collides(a, qp, carried=(shoe, T))
                    if h_: DBG["place_col:" + h_] = DBG.get("place_col:" + h_, 0) + 1; continue
                    # full checks: grasp descent and set-down descent as clean straight lines
                    q_hi, dn, _ = plan_vertical(a, g_hi, g_lo, [Rg], a.q, 1.4, ignore=(shoe,))
                    if q_hi is None: DBG["grasp_descent"] = DBG.get("grasp_descent", 0) + 1; break
                    p_hi = np.array([p_lo[0], p_lo[1], Z_SAFE])
                    up = line_plan(a, dn[-1], g_lo, Rg, g_hi, Rg, 1.2, check=False)
                    qp_hi, pdn, _ = plan_vertical(a, p_hi, p_lo, [Rp], up[-1] if up else q_hi, 1.6, carried=(shoe, T))
                    if qp_hi is None: DBG["place_descent"] = DBG.get("place_descent", 0) + 1; continue
                    tilt = np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1)))
                    print(f"{side}: plan found - grasp tilt {tilt:.0f} deg, set-down {dz*1000:.0f} mm above floor, slot {ss:+d}, toe {np.round(td[:2],2)}", flush=True)
                    return dict(shoe=shoe, sole=sole, q_hi=q_hi, dn=dn, up=up, Rg=Rg, g_lo=g_lo, g_hi=g_hi, T=T, Rp=Rp, p_lo=p_lo, p_hi=p_hi,
                                qp_hi=qp_hi, pdn=pdn, slot=ss, toe=td, dz=dz)
    return None
REACH_DX, REACH_DY = 0.12, 0.64          # the packing arm works best about 12 cm to the side of the base centre and 64 cm ahead of it
def station(p):
    sgn = 1 if PACK_ARM == "left" else -1
    return (float(p[0] + sgn * REACH_DX), float(min(p[1] - REACH_DY, -0.66)))
def plan_grasp(side, shoe, opts, place_base):
    """grasp for `shoe` from the current base position such that a set-down in the box (slot, toe from opts) is reachable
    from place_base. Returns the plan dict without the place motion (planned later from the measured footprint)."""
    a = arms[side]; c, L, A, sole, P = shoe_frame(shoe); b = m.body(shoe).id
    # grasp across the waist, centred on the shoe's own collider boxes (exact for any yaw); the waist just behind the
    # middle is the only part narrow enough for the 88 mm jaw opening
    Rb0 = d.xmat[b].reshape(3, 3); cols = [(m.geom_pos[g], m.geom_size[g]) for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == 6 and m.geom_contype[g]]
    XG = float(os.environ.get("GRASP_X", -0.045)); near = sorted(cols, key=lambda cs: abs(cs[0][0] - XG))[:2]
    yg = float(np.mean([cs[0][1] for cs in near])); wg = 2 * max(cs[1][1] for cs in near)
    gp = d.xpos[b] + Rb0 @ np.array([XG, yg, 0.0]); A = Rb0[:, 1].copy(); A[2] = 0; A /= np.linalg.norm(A); best = (wg,)
    wd = (P - c) @ A; half_sw = max(cs[1][1] for cs in cols)
    g_hi, g_lo = np.array([gp[0], gp[1], Z_SAFE]), np.array([gp[0], gp[1], sole + 0.012])
    print(f"  {side}: grasp point {g_lo.round(3)}, shoe width there {best[0]*1000:.0f} mm", flush=True)
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(); why = {}
    for Rg in cand_R(a, A) + cand_R(a, -A):
        qg, ep, er = ik_global(a, g_lo, Rg, a.q, 10)
        if ep > 1.5e-3 or er > 1.5e-2: why["grasp ik"] = why.get("grasp ik", 0) + 1; continue
        if collides(a, qg, ignore=(shoe,)): why["grasp collision"] = why.get("grasp collision", 0) + 1; continue
        T = (Rg.T @ (pb - g_lo), Rg.T @ Rb)
        for ss, td in opts:
            lat = ss * (half_w - 0.004 - half_sw - 0.005)
            psi = np.arctan2(td[1], td[0]) - np.arctan2(L[1], L[0]); Rp = Rz(psi) @ Rg
            off = Rp @ T[0]; xy_ = (bc + BW * lat)[:2] - off[:2]; ok = True
            BASE_OVR[0] = place_base
            for zz in (floor_z + 0.03 - off[2], Z_SAFE):
                qp, ep2, er2 = ik_global(a, np.array([xy_[0], xy_[1], zz]), Rp, qg, 12)
                if ep2 > 1.5e-3 or er2 > 1.5e-2: ok = False; break
            BASE_OVR[0] = None
            if not ok: why["place unreachable"] = why.get("place unreachable", 0) + 1; continue
            q_hi, dn, _ = plan_vertical(a, g_hi, g_lo, [Rg], a.q, 1.4, ignore=(shoe,))
            if q_hi is None: why["grasp descent"] = why.get("grasp descent", 0) + 1; break
            up = line_plan(a, dn[-1], g_lo, Rg, g_hi, Rg, 1.2, check=False)
            if up is None: why["lift"] = why.get("lift", 0) + 1; break
            tilt = np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1)))
            print(f"  {side}: grasp plan found - tilt {tilt:.0f} deg, slot {ss:+d}, toe {np.round(td[:2], 2)}", flush=True)
            return dict(shoe=shoe, sole=sole, q_hi=q_hi, dn=dn, up=up, Rg=Rg, g_lo=g_lo, g_hi=g_hi, T=T, slot=ss, toe=td)
    print(f"  {side}: no grasp plan; rejections {why} {dict(sorted(WHY.items(), key=lambda kv: -kv[1])[:3])}", flush=True); WHY.clear(); return None
# ====================== heel pinch: one pad inside the foot opening, the other behind the heel =========================
G_APP, PAD_CLEAR = float(SPEC.get("robot", {}).get("approach_jaw", -0.22)), float(SPEC.get("robot", {}).get("pad_clear", 0.004))            # jaw angle for the approach; pad bottom this far above the insole
def shoe_geo(shoe):
    """heel-wall collider and sole extents in the shoe frame (+x = toe)"""
    b = m.body(shoe).id; hg = m.geom(shoe + "_heel").id; xs, ys = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == 6 and m.geom(g).name.startswith(shoe + "_c"):
            xs += [m.geom_pos[g][0] - m.geom_size[g][0], m.geom_pos[g][0] + m.geom_size[g][0]]; ys.append(abs(m.geom_pos[g][1]) + m.geom_size[g][1])
    return dict(heel=m.geom_pos[hg].copy(), heel_size=m.geom_size[hg].copy(), x0=min(xs), x1=max(xs), half_w=max(ys), insole=0.031)
def pad_drop(a, R, qjaw):
    """how far the pads reach beyond the TCP along the tool axis (negative: they end above it) at jaw angle qjaw"""
    dd.qpos[:] = d.qpos; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_left").id]] = qjaw; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_right").id]] = -qjaw
    mujoco.mj_kinematics(m, dd); p0 = dd.site_xpos[a.site]; zt = dd.site_xmat[a.site].reshape(3, 3)[:, 2]; ext = -1e9
    for jb in ("_jaw_left", "_jaw_right"):
        g = next(g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == a.side + jb and m.geom_contype[g])
        h = m.geom_size[g]; Rg_ = dd.geom_xmat[g].reshape(3, 3)
        for cx in (-1, 1):
            for cy in (-1, 1):
                for cz in (-1, 1): ext = max(ext, float((dd.geom_xpos[g] + Rg_ @ (np.array([cx, cy, cz]) * h) - p0) @ zt))
    return ext
LAT_SCALE = [1.0]
def place_target(shoe, ss, td, dz=0.006):
    """world pose target of the shoe origin in the box: against side wall `ss`, toe towards td, toe 6 mm from the end wall"""
    G = shoe_geo(shoe); Pb_ = box_corners(box); hl = np.ptp((Pb_ - bc) @ BL) / 2 - 0.0026; hw = half_w - 0.0026
    td = np.asarray(td, float) / np.linalg.norm(td); Lsh = G["x1"] - G["x0"]
    lon = hl - 0.003 - G["x1"]                               # shoe origin so that the toe end sits 3 mm from the wall it points at (room for the pad behind the heel)
    c = bc + td * lon + BW * ss * (hw - G["half_w"] - 0.004) * LAT_SCALE[0]; c[2] = floor_z - 0.0014 + dz
    return c, td
def plan_grasp(side, shoe, opts, place_base, miss=None, g_app=None):
    """miss = lateral offset (m) for a deliberately missed grasp; g_app = approach jaw angle override (tight spaces)"""
    a = arms[side]; b = m.body(shoe).id; mujoco.mj_forward(m, d); G = shoe_geo(shoe); g_app = G_APP if g_app is None else g_app
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(); L = Rb[:, 0].copy(); L[2] = 0; L /= np.linalg.norm(L)
    wall = pb + Rb @ np.array([G["heel"][0], G["heel"][1] + (miss or 0.0), 0.0]); why = {}
    cands = cand_R(a, L, tilts=(0, 10, 20)) + cand_R(a, -L, tilts=(0, 10, 20))
    for Rg in cands:
        drop = max(pad_drop(a, Rg, g_app), pad_drop(a, Rg, -0.05))
        g_lo = np.array([wall[0], wall[1], pb[2] + G["insole"] + PAD_CLEAR + drop]); g_hi = np.array([wall[0], wall[1], Z_SAFE])
        qg, ep, er = ik_global(a, g_lo, Rg, a.q, 10)
        if ep > 1.5e-3 or er > 1.5e-2: why["grasp ik"] = why.get("grasp ik", 0) + 1; continue
        if collides(a, qg, ignore=(shoe,)): why["grasp collision"] = why.get("grasp collision", 0) + 1; continue
        T = (Rg.T @ (pb - g_lo), Rg.T @ Rb)
        for ss, td in opts:
            ct, tdn = place_target(shoe, ss, td); psi = np.arctan2(tdn[1], tdn[0]) - np.arctan2(L[1], L[0]); Rp = Rz(psi) @ Rg
            p_lo = ct - Rp @ T[0]; ok = True; pbase = station(p_lo); BASE_OVR[0] = pbase      # the base parks where the hand's set-down point is easy to reach
            for zz in (p_lo[2] + 0.02, Z_SAFE):
                qp, ep2, er2 = ik_global(a, np.array([p_lo[0], p_lo[1], zz]), Rp, qg, 12)
                if ep2 > 1.5e-3 or er2 > 1.5e-2: ok = False; break
            BASE_OVR[0] = None
            if not ok: why["place unreachable"] = why.get("place unreachable", 0) + 1; continue
            q_hi, dn, _ = plan_vertical(a, g_hi, g_lo, [Rg], a.q, 1.4, ignore=(shoe,))
            if q_hi is None: why["grasp descent"] = why.get("grasp descent", 0) + 1; break
            up = line_plan(a, dn[-1], g_lo, Rg, g_hi, Rg, 1.4, check=False)
            if up is None: why["lift"] = why.get("lift", 0) + 1; break
            print(f"  {side}: heel-pinch plan - tcp {g_lo.round(3)}, tilt {np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1))):.0f} deg, slot {ss:+d}, toe {np.round(tdn[:2], 2)}", flush=True)
            return dict(shoe=shoe, sole=pb[2], q_hi=q_hi, dn=dn, up=up, Rg=Rg, g_lo=g_lo, g_hi=g_hi, T=T, slot=ss, toe=tdn, g_app=g_app, place_base=pbase)
    print(f"  {side}: no grasp plan; rejections {why} {dict(sorted(WHY.items(), key=lambda kv: -kv[1])[:3])}", flush=True); WHY.clear(); return None
def _replan_place_pinch(side):
    """set-down target from the shoe pose measured in the hand: against its side wall, toe 6 mm from the end wall"""
    WHY.clear(); box_frame(); a = arms[side]; pl = plans[side]; shoe = pl["shoe"]; mujoco.mj_forward(m, d); b = m.body(shoe).id
    p, Rh = tcp_pose(d, a); T = (Rh.T @ (d.xpos[b] - p), Rh.T @ d.xmat[b].reshape(3, 3)); Lc = d.xmat[b].reshape(3, 3)[:, 0].copy(); Lc[2] = 0; Lc /= np.linalg.norm(Lc)
    for dz in (0.008, 0.02, 0.035, 0.05):
        for dpsi in (0.0, 0.03, -0.03, 0.07, -0.07):
            ct, tdn = place_target(shoe, pl["slot"], pl["toe"], dz); psi = np.arctan2(tdn[1], tdn[0]) - np.arctan2(Lc[1], Lc[0]) + dpsi; Rp = Rz(psi) @ Rh
            p_lo = ct - Rp @ T[0]; p_hi = np.array([p_lo[0], p_lo[1], Z_SAFE])
            q_hi, dn, _ = plan_vertical(a, p_hi, p_lo, [Rp], a.q, 1.8, carried=(shoe, T))
            if q_hi is not None:
                print(f"{side}: set-down plan: sole {dz*1000:.0f} mm above the box floor, slot {pl['slot']:+d}, toe {np.round(tdn[:2], 2)}, shoe pitch in hand {np.degrees(np.arcsin(np.clip(d.xmat[b].reshape(3,3)[2, 0], -1, 1))):+.1f} deg", flush=True)
                pl.update(qp_hi=q_hi, pdn=dn, Rp=Rp, p_lo=p_lo, p_hi=p_hi); return True
    print(f"{side}: set-down re-plan failed; rejections {sorted(WHY.items(), key=lambda kv: -kv[1])[:4]}", flush=True); return False
plans = {"skip_joint_planning": True}
for ss, td in ():                    # backtrack over the first shoe slot/toe (near-side first)
    pr_ = plan_arm("right", jobs["right"], (ss,), (td,))
    if pr_ is None: continue
    pl_ = plan_arm("left", jobs["left"], (-ss,), (-td,))
    if pl_ is not None: plans = {"right": pr_, "left": pl_}; break
    print(f"  left arm cannot do slot {-ss:+d} toe {np.round(-td[:2],2)}; trying next option", flush=True)
plans = {}
if False:
    json.dump({"seed": SEED, "success": False, "reason": "no plan", "start": START}, open(os.path.join(EDIR, "meta.json"), "w"), indent=1); sys.exit("no joint plan")
# ---------- 2) execution helpers (one arm at a time: pick, place, return home)
def soft_close(a, dur):
    """close until the pads meet resistance, then hold only a little past that point: a hard squeeze sinks the pads into
    the heel wall and the shoe then hangs on a finger at release"""
    jq = m.jnt_qposadr[m.joint(a.side + "_jaw_left").id]; g0 = a.g; n = max(8, int(dur / CTRL_DT)); hit = None
    for i in range(1, n + 1):
        a.g = g0 + (a.G_CLOSE - g0) * i / n; tick()
        if a.g - d.qpos[jq] > 0.03: hit = float(d.qpos[jq]); break
    a.g = min(a.G_CLOSE, (hit if hit is not None else float(d.qpos[jq])) + float(SPEC.get("robot", {}).get("grip_extra", 0.05))); wait(0.35)
def do_pick(side):
    a = arms[side]; pl = plans[side]; PHASE[0] = side + " shoe: reach"
    a.g = pl.get("g_app", a.G_OPEN); reach(a, pl["g_hi"], pl["Rg"], q_goal=pl["q_hi"], label="reach"); pause(); PHASE[0] = side + " shoe: descend"
    if os.environ.get("DEBUG_GRASP"):
        sb_ = m.body(pl["shoe"]).id; seen = set()
        for k_, q_ in enumerate(pl["dn"]):
            a.q = q_; tick()
            if k_ in (0, 20, 40, 55):
                dd.qpos[:] = d.qpos; dd.qpos[a.qa] = q_; mujoco.mj_kinematics(m, dd)
                print(f"     step {k_}: tcp tracking error {np.linalg.norm(dd.site_xpos[a.site] - d.site_xpos[a.site])*1000:.1f} mm, joint error max {np.abs(d.qpos[a.qa] - q_).max():.3f} rad, commanded tcp {dd.site_xpos[a.site].round(3)}, closing axis (world) {dd.site_xmat[a.site].reshape(3,3)[:, a.ax].round(2)}, shoe yaw axis {d.xmat[sb_].reshape(3,3)[:,1].round(2)}", flush=True)
            for c_ in d.contact[:d.ncon]:
                b1, b2 = m.geom_bodyid[c_.geom1], m.geom_bodyid[c_.geom2]
                if sb_ in (b1, b2) and (b1 in a.bodies or b2 in a.bodies):
                    key_ = (m.geom(c_.geom1).name or m.body(b1).name, m.geom(c_.geom2).name or m.body(b2).name)
                    if key_ not in seen: seen.add(key_); print(f"     descent step {k_}/{len(pl['dn'])}: contact {key_} dist {c_.dist*1000:.1f} mm | jaw {d.joint(a.side+'_jaw_left').qpos[0]:+.3f} cmd {a.g:+.3f} | tcp {d.site_xpos[a.site].round(3)} target {pl['g_lo'].round(3)}", flush=True)
        Rs_ = d.xmat[sb_].reshape(3, 3); ps_ = d.xpos[sb_]
        for jb in ("_jaw_left", "_jaw_right"):
            for g_ in range(m.ngeom):
                if m.body(m.geom_bodyid[g_]).name == a.side + jb and m.geom_contype[g_]:
                    print("     ", jb, "collider centre in the shoe frame (x along shoe, y across, z up):", ((d.geom_xpos[g_] - ps_) @ Rs_).round(3), "half-size", m.geom_size[g_].round(3), flush=True)
        print("      tcp in shoe frame", ((d.site_xpos[a.site] - ps_) @ Rs_).round(3), "| jaw closing axis in shoe frame", (Rs_.T @ d.site_xmat[a.site].reshape(3, 3)[:, a.ax]).round(2), "| a.ax", a.ax, flush=True)
        print(f"     end of descent: tcp {d.site_xpos[a.site].round(4)} target {pl['g_lo'].round(4)} jaw {d.joint(a.side+'_jaw_left').qpos[0]:+.3f} shoe {d.xpos[sb_].round(4)}", flush=True)
    else: play([(a, pl["dn"])])
    pause(0.0, 0.25); PHASE[0] = side + " shoe: grasp"; soft_close(a, rng.uniform(0.7, 1.1)); PHASE[0] = side + " shoe: lift"; play([(a, pl["up"])])
    mujoco.mj_forward(m, d); lifted = d.xpos[m.body(pl["shoe"]).id][2] - TABLE_Z
    print(f"{side}: shoe origin {lifted*100:.1f} cm above the table after lift", flush=True); return lifted > 0.08
def sp(tag, pl, a):
    mujoco.mj_forward(m, d); b = m.body(pl["shoe"]).id
    print(f"   [{a.side} {tag}] box {d.xpos[m.body('umi_brown_box').id].round(3)} shoe {d.xpos[b].round(3)} tcp {d.site_xpos[a.site].round(3)} jaw {d.joint(a.side+'_jaw_left').qpos[0]:+.2f}", flush=True)
def box_frame():
    global bc, BL, BW, half_w, floor_z, rim_z
    mujoco.mj_forward(m, d); Pb_ = box_corners(box); bc = Pb_.mean(0); xy_ = Pb_[:, :2] - bc[:2]; _, V_ = np.linalg.eigh(xy_.T @ xy_)
    BL_new = np.array([*V_[:, 1], 0.0]); BL = BL_new if np.dot(BL_new, BL) > 0 else -BL_new; BW = np.cross([0, 0, 1], BL)
    half_w = np.ptp((Pb_ - bc) @ BW) / 2; floor_z = Pb_[:, 2].min() + 0.004; rim_z = Pb_[:, 2].max()
DZS = [0.004, 0.012, 0.025, 0.04, 0.06]
def replan_place(side):
    global CLEAR_TOL
    for tol in (-0.004, -0.008):                              # contact is allowed (fingers may touch walls / the other shoe)
        CLEAR_TOL = tol
        if _replan_place(side): CLEAR_TOL = 0.002; return True
    CLEAR_TOL = 0.002; return False
def _replan_place(side):
    """footprint-based set-down: place the shoe's *measured* collision footprint (as it sits in the hand right now) into
    the free region of the box - against its wall for the first shoe, centred in the remaining gap for the second"""
    WHY.clear(); box_frame(); a = arms[side]; pl = plans[side]; shoe = pl["shoe"]; mujoco.mj_forward(m, d); b = m.body(shoe).id
    p, Rh = tcp_pose(d, a); T = (Rh.T @ (d.xpos[b] - p), Rh.T @ d.xmat[b].reshape(3, 3))
    Ps = (box_corners(shoe) - p) @ Rh; NSH = len(Ps)                     # shoe footprint in the TCP frame
    Pj = []                                                              # + the two finger pads, opened by the release margin: they need room too
    for jn_ in ("_jaw_left", "_jaw_right"):
        C = (box_corners(a.side + jn_) - p) @ Rh; C[:, a.ax] += np.sign(C[:, a.ax].mean()) * 0.015; Pj.append(C)    # room for the jaws to open at release
    Pall = np.concatenate(Pj)                                            # whole jaws: must clear the box walls
    Ph = np.concatenate([Ps] + [C[np.argsort(C[:, 2])[:8]] if False else C[:8] for C in Pj])   # shoe + the two finger pads (first collider of each jaw): must clear the other shoe
    c, L, A, sole, P = shoe_frame(shoe); td, ss = pl["toe"], pl["slot"]
    hw = half_w - 0.0025                                                 # inner half width (2.5 mm board)
    first = not any(pp.get("placed") for pp in plans.values())
    if first: r_lo, r_hi = (hw - 0.004 - 0.25, hw - 0.004) if ss > 0 else (-hw + 0.004, -hw + 0.004 + 0.25)   # fingers are part of the footprint
    else:
        other = next(pp for pp in plans.values() if pp.get("placed")); oc = (box_corners(other["shoe"]) - bc) @ BW
        r_lo, r_hi = (oc.max() + 0.004, hw - 0.002) if ss > 0 else (-hw + 0.002, oc.min() - 0.004)
    print(f"   {side}: target lateral region [{r_lo*1000:+.0f}, {r_hi*1000:+.0f}] mm from box centre ({'hug wall' if first else 'free gap'})", flush=True)
    psi0 = np.arctan2(td[1], td[0]) - np.arctan2(L[1], L[0])
    if not first: Ph = Ps          # second shoe: released with the pads above the first shoe (short drop), so only the shoe itself must fit beside it
    for dz in ((0.006, 0.015, 0.03, 0.05) if first else (0.060, 0.070)):
        for dpsi in (0.0, 0.04, -0.04, 0.08, -0.08):
            Rp = Rz(psi0 + dpsi) @ Rh; W = Ph @ Rp.T                       # footprint offsets from the TCP after rotation
            lat, lon = W @ BW, W @ BL; lat_all = np.concatenate([lat, (Pall @ Rp.T) @ BW]); width = np.ptp(lat_all)
            tl = -(lon[:NSH].min() + lon[:NSH].max()) / 2
            if first:
                if width > r_hi - r_lo + 1e-9: continue
                t = (r_hi - lat_all.max()) if ss > 0 else (r_lo - lat_all.min())
            else:
                # nesting-aware: heel-to-toe shoes interleave, so compare segment by segment along the box length
                ob = box_corners(other["shoe"]) - bc; o_lat, o_lon = ob @ BW, ob @ BL
                t_need = -1e9 if ss > 0 else 1e9
                for i in range(0, len(W), 8):
                    nl, nlon = lat[i:i + 8], lon[i:i + 8] + tl
                    for j in range(0, len(ob), 8):
                        if nlon.max() < o_lon[j:j + 8].min() or nlon.min() > o_lon[j:j + 8].max(): continue   # no longitudinal overlap
                        if ss > 0: t_need = max(t_need, o_lat[j:j + 8].max() + 0.002 - nl.min())
                        else: t_need = min(t_need, o_lat[j:j + 8].min() - 0.002 - nl.max())
                t_wall = (hw - 0.002 - lat_all.max()) if ss > 0 else (-hw + 0.002 - lat_all.min())
                if (ss > 0 and t_need > t_wall + 0.002) or (ss < 0 and t_need < t_wall - 0.002):
                    WHY[f"squeeze {abs(t_need - t_wall)*1000:.0f}mm (shoe {np.ptp(lat[:NSH])*1000:.0f}, with fingers {np.ptp(lat)*1000:.0f})"] = 1; continue   # >3 mm squeeze: no
                t = (t_need + t_wall) / 2 if ((ss > 0 and t_need <= t_wall) or (ss < 0 and t_need >= t_wall)) else t_wall
                width = abs(t_wall - t_need)
            p_lo = bc + BW * t + BL * tl; p_lo[2] = floor_z + dz - W[:NSH, 2].min()
            p_hi = np.array([p_lo[0], p_lo[1], Z_SAFE])
            q_hi, dn, _ = plan_vertical(a, p_hi, p_lo, [Rp], a.q, 1.6, carried=(shoe, T))
            if q_hi is not None:
                print(f"{side}: footprint set-down plan: sole {dz*1000:.0f} mm above floor, yaw corr {dpsi:+.2f}, lateral slack {(r_hi-r_lo-width)*1000 if first else width*1000:.0f} mm", flush=True)
                pl.update(qp_hi=q_hi, pdn=dn, Rp=Rp, p_lo=p_lo, p_hi=p_hi); return True
    print(f"{side}: footprint re-plan failed; rejections {sorted(WHY.items(), key=lambda kv: -kv[1])[:4]}", flush=True); return False
def do_place(side, replan=False):
    a = arms[side]; pl = plans[side]
    if replan and not replan_place(side): return False
    sp("start", pl, a)
    reach(a, pl["p_hi"], pl["Rp"], q_goal=pl["qp_hi"], carried=(pl["shoe"], pl["T"]), label="transport"); pause(); sp("over box", pl, a)
    # lower until touch: stop as soon as the shoe meets the box / other shoe, or the box starts to move
    sb, bxb = m.body(pl["shoe"]).id, m.body(box).id; box0 = d.xpos[bxb].copy(); others = {bxb} | {m.body(n).id for n in jobs.values() if n != pl["shoe"]}
    k_stop = len(pl["pdn"]) - 1
    for k, q in enumerate(pl["pdn"]):
        a.q = q; tick()
        floor_g = {g for g in range(m.ngeom) if m.geom(g).name == box + "_w0"}
        on_floor = any((c.geom1 in floor_g and m.geom_bodyid[c.geom2] == sb) or (c.geom2 in floor_g and m.geom_bodyid[c.geom1] == sb) for c in d.contact[:d.ncon])
        second = any(pp.get("placed") for pp in plans.values())
        if on_floor or np.linalg.norm(d.xpos[bxb] - box0) > 0.006: k_stop = k; break     # light contact with walls/shoe is fine
    pl["pdn"] = pl["pdn"][:k_stop + 1]; pl["p_lo"] = d.site_xpos[a.site].copy()
    sp(f"set down (touch at step {k_stop+1}/{len(plans[side]['pdn']) if False else k_stop+1})", pl, a)
    # release: open the jaws a little (the footprint plan reserved that room), pause, lift 4 cm. If the shoe comes up with
    # the hand (a pad still rubbing the collar), set it back down, open wider, shift a few millimetres and try again.
    qj = d.joint(a.side + "_jaw_left").qpos[0]; sb2 = m.body(pl["shoe"]).id; bx2 = m.body(box).id; g_rel = max(a.G_OPEN, qj - 0.14); released = False
    for rtry in range(4):
        g0 = a.g; n = int(0.5 / CTRL_DT)
        for i in range(1, n + 1): a.g = g0 + (g_rel - g0) * i / n; tick()
        wait(0.4); z_rest = d.xpos[sb2][2] - d.xpos[bx2][2]; p1, R1 = tcp_pose(d, a); dxy = np.zeros(3)
        if rtry: dxy[:2] = rng.uniform(-0.004, 0.004, 2)
        for i in range(1, 21):
            q, ep, er = ik(a, p1 + dxy * min(1.0, i / 5) + np.array([0, 0, 0.002 * i]), R1, a.q, 60)
            if ep < 2e-3: a.q = q
            tick()
        rise = (d.xpos[sb2][2] - d.xpos[bx2][2]) - z_rest
        print(f"   [{a.side}] release try {rtry + 1}: jaw {a.g:+.2f}, shoe rise while lifting 4 cm: {rise*1000:.1f} mm", flush=True)
        if rise < 0.012: released = True; break
        EVENTS.append({"t": round(t_sim, 2), "event": "release retry", "shoe": a.side})
        for i in range(20, -1, -1):                                   # back down, then open wider
            q, ep, er = ik(a, p1 + np.array([0, 0, 0.002 * i]), R1, a.q, 60)
            if ep < 2e-3: a.q = q
            tick()
        g_rel = max(a.G_OPEN, g_rel - 0.05)
    if not released: return False
    pl["placed"] = True; pl["p_lo"] = d.site_xpos[a.site].copy(); sp("released", pl, a)
    pc_, Rc_ = tcp_pose(d, a); p_up = np.array([pc_[0], pc_[1], Z_SAFE])                 # straight up from where the hand is now
    up = line_plan(a, a.q.copy(), pc_, Rc_, p_up, Rc_, 1.3, ignore=(pl["shoe"],)) or line_plan(a, a.q.copy(), pc_, Rc_, p_up, Rc_, 1.3, check=False) or pl["pdn"][::-1]
    play([(a, up)]); sp("retreated", pl, a); return True
def nudge_to_wall(side):
    """packer's adjustment: push the first shoe flat against its wall with the closed gripper, so the second shoe fits"""
    a = arms[side]; pl = plans[side]; shoe = pl["shoe"]; box_frame(); hw = half_w - 0.004
    P = box_corners(shoe) - bc; lat, lon = P @ BW, P @ BL; ss = pl["slot"]
    gap = (lat.min() + hw) if ss < 0 else (hw - lat.max())
    print(f"   [{side}] shoe-to-wall gap before nudge: {gap*1000:.1f} mm", flush=True)
    if gap < 0.002: return
    push = -BW if ss < 0 else BW; inner = lat.max() if ss < 0 else lat.min()
    start_lat = inner - ss * 0.016                                      # 16 mm beside the shoe's inner side (free half of the box)
    sole = P[:, 2].min() + bc[2]
    p0 = bc + BW * start_lat + BL * (lon.min() + lon.max()) / 2; p0[2] = sole + 0.028
    cl = np.array([BL[0], BL[1], 0.0]); z = np.array([0, 0, -1.0])
    Rn = np.column_stack([cl, np.cross(z, cl), z]) if a.ax == 0 else np.column_stack([np.cross(cl, z), cl, z])
    p_hi = p0.copy(); p_hi[2] = Z_SAFE
    q_hi, dn, Rsel = plan_vertical(a, p_hi, p0, cand_R(a, BL, tilts=(0, 10, 20)), a.q, 1.4, ignore=(shoe,))
    if q_hi is None: print(f"   [{side}] no nudge approach found", flush=True); return
    a.g = a.G_CLOSE; joint_move([(a, q_hi, a.G_CLOSE)], 2.0); play([(a, dn)])
    pc = p0.copy()
    for step in range(40):                                              # push in 2 mm steps, re-measuring the gap
        P_ = box_corners(shoe) - bc; l_ = P_ @ BW; g_ = (l_.min() + hw) if ss < 0 else (hw - l_.max())
        if g_ < 0.0015: break
        q, ep, er = ik(a, pc + push * 0.002, Rsel, a.q, 80)
        if ep > 3e-3: break
        pc = pc + push * 0.002
        for _ in range(3): a.q = q; tick()
    pc, Rc = tcp_pose(d, a); up = line_plan(a, a.q.copy(), pc, Rc, [pc[0], pc[1], Z_SAFE], Rc, 1.0, check=False)
    if up: play([(a, up)])
    P2 = box_corners(shoe) - bc; lat2 = P2 @ BW
    print(f"   [{side}] shoe-to-wall gap after nudge: {((lat2.min() + hw) if ss < 0 else (hw - lat2.max()))*1000:.1f} mm", flush=True)
_replan_place = _replan_place_pinch          # the heel-pinch set-down replaces the footprint-nesting one
# ready pose: gripper pointing down, high above the near part of the table (relative to the base, so valid at any station).
# Every reach starts from it, so the arm never sweeps low over the shoes.
_a = ARMS[PACK_ARM]; _sg = 1 if PACK_ARM == "left" else -1
_cl = np.array([1.0, 0, 0]); _z = np.array([0, 0, -1.0]); _R = np.column_stack([_cl, np.cross(_z, _cl), _z]) if _a.ax == 0 else np.column_stack([np.cross(_cl, _z), _cl, _z])
_q, _ep, _er = ik_global(_a, [BASE["x"] - _sg * REACH_DX, BASE["y"] + REACH_DY - 0.10, Z_SAFE + 0.04], _R, _a.q, 60)
READY = _q if _ep < 3e-3 else _a.q_home; print(f"ready pose error {_ep*1000:.1f} mm", flush=True)
PHASE[0] = "arm ready"; joint_move([(_a, READY, _a.G_OPEN)], 2.0)
FAIL = None; FIRST_OPTS = [(-1, -BL), (-1, BL), (+1, BL), (+1, -BL)]; HOME_BASE = (BASE["x"], BASE["y"])
FIRST_OPTS = [FIRST_OPTS[i_] for i_ in SPEC.get("slot_order", [0, 1, 2, 3])]
ORDER = ("right", "left") if SPEC.get("first", "right") == "right" else ("left", "right")
MK = SPEC.get("mistakes", {})
def in_hand(shoe): mujoco.mj_forward(m, d); return d.xpos[m.body(shoe).id][2] - TABLE_Z > 0.08
def put_down_on_table(side):
    """regrasp behaviour: lower the carried shoe back onto the table near where it was, let go, back off"""
    a = arms[side]; pl = plans[side]; shoe = pl["shoe"]; b = m.body(shoe).id; p, Rh = tcp_pose(d, a); T = (Rh.T @ (d.xpos[b] - p), Rh.T @ d.xmat[b].reshape(3, 3))
    tgt = np.array([p[0] + rng.uniform(-0.025, 0.025), p[1] + rng.uniform(-0.02, 0.02), pl["g_lo"][2] + 0.02])
    q_hi, dn, _ = plan_vertical(a, np.array([tgt[0], tgt[1], Z_SAFE]), tgt, [Rh], a.q, 1.5, ignore=(shoe,))
    if q_hi is None: return False
    joint_move([(a, q_hi, None)], 0.8); tg = {g for g in range(m.ngeom) if m.geom(g).name.startswith("col_umi_table_top")}
    for q in dn:
        a.q = q; tick()
        if any((c.geom1 in tg and m.geom_bodyid[c.geom2] == b) or (c.geom2 in tg and m.geom_bodyid[c.geom1] == b) for c in d.contact[:d.ncon]): break
    qj = d.joint(a.side + "_jaw_left").qpos[0]; n = int(0.5 / CTRL_DT)
    for i_ in range(1, n + 1): a.g = qj + (max(a.G_OPEN, qj - 0.13) - qj) * i_ / n; tick()
    wait(0.3); pc, Rc = tcp_pose(d, a); up = line_plan(a, a.q.copy(), pc, Rc, [pc[0], pc[1], Z_SAFE], Rc, 1.2, check=False)
    if up: play([(a, up)])
    return True
for idx, side in enumerate(ORDER):
    shoe = jobs[side]; a = arms[side]; mk = MK.get(side, {}); tries = 0; picked = False
    opts = FIRST_OPTS if idx == 0 else [(-plans[ORDER[0]]["slot"], -plans[ORDER[0]]["toe"])]
    while tries < 4 and not picked:
        _b = m.body(shoe).id; mujoco.mj_forward(m, d)
        PHASE[0] = side + " shoe: drive"; move_base(*station(d.xpos[_b] + d.xmat[_b].reshape(3, 3) @ np.array([shoe_geo(shoe)["heel"][0], 0, 0])))
        box_frame(); place_base = station(bc)
        miss = mk.get("miss_offset") if tries == 0 else None
        pl = plan_grasp(side, shoe, opts, place_base, miss=miss)
        if pl is None and miss is not None: miss = None; pl = plan_grasp(side, shoe, opts, place_base)
        if pl is None: break
        plans[side] = pl; tries += 1
        if do_pick(side) and in_hand(shoe):
            if mk.get("regrasp") and not mk.get("_regrasp_done"):               # put it down again and take a fresh grip
                mk["_regrasp_done"] = True; PHASE[0] = side + " shoe: put down"
                if put_down_on_table(side): EVENTS.append({"t": round(t_sim, 2), "event": "regrasp", "shoe": side}); pause(0.2, 0.8); continue
            picked = True
        else:                                                                   # nothing in the hand: open, back to the ready pose, look again
            EVENTS.append({"t": round(t_sim, 2), "event": "missed grasp" if miss is not None else "failed grasp", "shoe": side})
            PHASE[0] = side + " shoe: recover"; a.g = pl.get("g_app", a.G_OPEN); wait(rng.uniform(0.3, 0.9)); joint_move([(a, READY, None)], 1.2)
    if not picked: FAIL = side + (" shoe: no grasp plan" if tries == 0 or pl is None else " shoe: grasp failed"); break
    PHASE[0] = side + " shoe: drive"; move_base(*pl.get("place_base", place_base))
    wrong = idx == 0 and mk.get("misplace_scale") is not None
    if wrong: LAT_SCALE[0] = float(mk["misplace_scale"])                        # first set it down in the wrong spot (towards the middle)
    PHASE[0] = side + " shoe: place"
    if not do_place(side, replan=True): FAIL = side + " shoe: no set-down plan"; break
    LAT_SCALE[0] = 1.0
    if wrong:                                                                   # notice, pick it up again inside the box, put it where it belongs
        EVENTS.append({"t": round(t_sim, 2), "event": "misplaced, corrected", "shoe": side}); pause(0.3, 1.0)
        pl2 = plan_grasp(side, shoe, [(pl["slot"], pl["toe"])], pl.get("place_base", place_base), g_app=-0.13)
        if pl2 is not None:
            plans[side] = pl2; PHASE[0] = side + " shoe: re-grasp"
            if do_pick(side) and in_hand(shoe):
                PHASE[0] = side + " shoe: place"
                if not do_place(side, replan=True): FAIL = side + " shoe: no set-down plan (correction)"; break
            else: FAIL = side + " shoe: correction grasp failed"; break
    PHASE[0] = side + " shoe: retract"; a.g = a.G_OPEN; joint_move([(a, READY, a.G_OPEN)], rng.uniform(1.3, 1.9))      # from high above the box back to the ready pose
    pause()
PHASE[0] = "drive home"; move_base(*HOME_BASE)
# the arm stays in the ready pose: the home keyframe has the hand low over the table where the box now stands
PHASE[0] = "done"; wait(1.2)


# ---------- success check
mujoco.mj_forward(m, d); res = {}
for side, shoe in jobs.items():
    c, L, A, sole, P = shoe_frame(shoe); loc = c - bc
    inside = abs(loc @ BL) < np.ptp((Pb - bc) @ BL) / 2 - 0.004 and abs(loc @ BW) < half_w - 0.004 and sole < floor_z + 0.02
    res[side] = dict(inside=bool(inside), toe=L.round(2).tolist(), sole_above_floor_mm=round(float((sole - floor_z) * 1000), 1))
opp = float(np.dot(shoe_frame(jobs["right"])[1], shoe_frame(jobs["left"])[1]))
success = all(v["inside"] for v in res.values()) and opp < -0.8
print(json.dumps(res), "toe dot", round(opp, 2))
success = bool(success and FAIL is None)
keys = [k for k in LOG[0] if k != "phase"]
np.savez_compressed(os.path.join(EDIR, "data.npz"), phase=np.array([r_["phase"] for r_ in LOG]), **{k: np.array([r_[k] for r_ in LOG]) for k in keys})
if SPEC.get("save_poses"): json.dump({"fps": FPS, "frames": poses}, open(os.path.join(EDIR, "poses.json"), "w"))
json.dump({"seed": SEED, "success": success, "reason": FAIL, "result": res, "toe_dot": round(opp, 3), "events": EVENTS, "motion_stats": MOSTAT, "start": START, "sim_seconds": round(t_sim, 2), "frames": frames, "fps": FPS,
           "wall_seconds": round(time.time() - T_WALL, 1), "scene": os.path.abspath(SCENE), "spec": SPEC,
           "data_keys": keys, "note": "actions = <side>_q_cmd (7 joint position targets) and <side>_grip_cmd; states = <side>_q, <side>_jaw, tcp and object poses"},
          open(os.path.join(EDIR, "meta.json"), "w"), indent=1)
print("SUCCESS" if success else "FAILED", "| episode", EDIR, "| sim %.1f s | wall %.0f s" % (t_sim, time.time() - T_WALL))
os._exit(0)
