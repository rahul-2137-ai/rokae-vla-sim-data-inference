"""Bimanual scripted packing: each arm picks one sneaker, the shoes go into the box heel-to-toe (opposite), set down
gently (collision-checked descents incl. the carried shoe). MUJOCO_GL=egl python3 pack_bimanual.py <scene.xml> <out.mp4>"""
import sys, os, json, subprocess, numpy as np, mujoco
SCENE = sys.argv[1] if len(sys.argv) > 1 else "lean_scene_vis.xml"; OUT = sys.argv[2] if len(sys.argv) > 2 else "../build/pack_bimanual.mp4"
m = mujoco.MjModel.from_xml_path(SCENE); d = mujoco.MjData(m)
m.opt.timestep = 0.002; m.opt.iterations = 50; m.opt.ls_iterations = 20
m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC; m.opt.impratio = 10; m.opt.noslip_iterations = 4
mujoco.mj_resetDataKeyframe(m, d, 0)
for g in range(m.ngeom):                                    # empty shoe box ~0.25 kg, rubbery cardboard-on-ply friction
    if m.body(m.geom_bodyid[g]).name == "shoebox_001_base" and m.geom_type[g] == 6:
        m.geom_friction[g][0] = 1.0
bb = m.body("shoebox_001_base").id; scale = 0.25 / m.body_mass[bb] if m.body_mass[bb] > 0 else 1.0
m.body_mass[bb] *= scale; m.body_inertia[bb] *= scale
CTRL_DT = 0.02; SUB = int(CTRL_DT / m.opt.timestep); rng = np.random.default_rng(3)
# planning copy of the model: contact margins on the box and shoes so plans keep >= 3 mm clearance from them
mp = mujoco.MjModel.from_xml_path(SCENE)
CLEAR_BODIES = {mp.body(n).id for n in ("shoebox_001_base", "sneaker_mint_L_001", "sneaker_mint_R_001")}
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
        self.G_OPEN = m.actuator_ctrlrange[self.g_act][0]; self.G_CLOSE = 0.0
        self.q = d.qpos[self.qa].copy(); self.g = self.G_OPEN * 0.4
arms = {s: Arm(s) for s in ("right", "left")}
dyn = ["sneaker_mint_L_001", "sneaker_mint_R_001", "shoebox_001_base", "shoebox_001_lid"]
# ---------- video: 2x2 grid (external | head/ego  /  left wrist | right wrist), 1920x1080
from PIL import Image, ImageDraw, ImageFont
TW, TH, FPS = 960, 540, 30
r = mujoco.Renderer(m, TH, TW)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE           # wall-mounted view over the table, slow pan
m.vis.global_.fovy = 74                                                      # wider field of view for the free (external) camera
TILES = [("EXTERNAL", None), ("HEAD / EGO", "head_cam"), ("LEFT WRIST", "left_wrist_cam"), ("RIGHT WRIST", "right_wrist_cam")]
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
except Exception: FONT = ImageFont.load_default()
OUT_EXT = OUT.replace(".mp4", "_external.mp4")
def enc(path, w, h):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
ff = enc(OUT, 2 * TW, 2 * TH); ff_ext = enc(OUT_EXT, TW, TH)
t_sim, frames, poses = 0.0, 0, []
rbodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id]
def render_grid():
    tt = frames / FPS
    # camera high on the front wall (inside the room, right of the switchboard) looking back over the table at the robot
    cam.lookat[:] = (0.08 + 0.02 * np.sin(tt * 0.18), -1.55, 0.93); cam.distance = 0.80
    cam.elevation = -68 + 1.5 * np.sin(tt * 0.13); cam.azimuth = 92 + 3 * np.sin(tt * 0.16)
    grid = Image.new("RGB", (2 * TW, 2 * TH))
    for i, (label, cname) in enumerate(TILES):
        r.update_scene(d, camera=cam if cname is None else cname); im = Image.fromarray(r.render())
        if i == 0: ff_ext.stdin.write(np.asarray(im).tobytes())
        dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 18 + 15 * len(label), 40], fill=(0, 0, 0)); dr.text((10, 6), label, fill=(255, 210, 120), font=FONT)
        grid.paste(im, ((i % 2) * TW, (i // 2) * TH))
    ImageDraw.Draw(grid).text((2 * TW - 260, 2 * TH - 38), f"t = {tt:5.1f} s", fill=(255, 255, 255), font=FONT)
    ff.stdin.write(np.asarray(grid).tobytes())
def tick():
    global t_sim, frames
    for a in arms.values():
        for k, ai in enumerate(a.act): d.ctrl[ai] = a.q[k]
        d.ctrl[a.g_act] = a.g
    for _ in range(SUB): mujoco.mj_step(m, d)
    t_sim += CTRL_DT
    while frames < t_sim * FPS:
        render_grid(); frames += 1
        poses.append({m.body(b).name: [d.xpos[b].round(5).tolist(), d.xquat[b].round(6).tolist()] for b in rbodies + [m.body(n).id for n in dyn]})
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
    n = max(2, int(dur / CTRL_DT)); qs = []; q = q0.copy(); r0, r1 = quat_of(R0), quat_of(R1)
    for i in range(1, n + 1):
        s = i / n; s = s * s * (3 - 2 * s)
        qn, ep, er = ik(a, np.asarray(p0) + s * (np.asarray(p1) - np.asarray(p0)), mat_of(slerp(r0, r1, s)), q, 60)
        if ep > 2e-3 or er > 2e-2: WHY["ik"] = WHY.get("ik", 0) + 1; return None
        if np.abs(qn - q).max() > 0.12: WHY["jump"] = WHY.get("jump", 0) + 1; return None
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
    q0 = {a.side: a.q.copy() for a, _, _ in targets}; n = max(1, int(dur / CTRL_DT))
    for i in range(1, n + 1):
        s = i / n; s = s * s * (3 - 2 * s)
        for a, q1, g in targets:
            a.q = q0[a.side] + s * (q1 - q0[a.side]); a.g = a.g if g is None else g
        tick()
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
    if name not in TOE_LOCAL: TOE_LOCAL[name] = Rb.T @ L                  # decide the toe once, then follow the body frame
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
# ---------- lower the lift for this task (box is low and 0.45 m in front of the shoulders)
LIFT = 0.62; d.qpos[m.jnt_qposadr[m.joint("lift").id]] = LIFT; d.ctrl[m.actuator("lift").id] = LIFT; mujoco.mj_forward(m, d)
# ---------- start in ready poses high above the table (nothing gets knocked), settle
tx = d.body("torso").xpos[0]
for a, dx in ((arms["right"], -0.25), (arms["left"], +0.25)):
    cl = np.array([0, 1.0, 0]); z = np.array([0, 0, -1.0]); x, y = (cl, np.cross(z, cl)) if a.ax == 0 else (np.cross(cl, z), cl)
    q, ep, _ = ik_global(a, [tx + dx, -1.46, 1.10], np.column_stack([x, y, z]), a.q, 80); d.qpos[a.qa] = q; a.q = q.copy()
    print(f"{a.side} ready err {ep*1000:.1f} mm", flush=True)
d.qvel[:] = 0; mujoco.mj_forward(m, d); print("   box at start", d.xpos[m.body("shoebox_001_base").id].round(3)); wait(0.5); print("   box after settle", d.xpos[m.body("shoebox_001_base").id].round(3), flush=True)
Z_SAFE = 1.04
box = "shoebox_001_base"; Pb = obj_pts(box); bc = Pb.mean(0); xy = Pb[:, :2] - bc[:2]; _, V = np.linalg.eigh(xy.T @ xy)
BL = np.array([*V[:, 1], 0.0]); BW = np.cross([0, 0, 1], BL); half_w = np.ptp((Pb - bc) @ BW) / 2; floor_z = Pb[:, 2].min() + 0.004; rim_z = Pb[:, 2].max()
print(f"box centre {bc.round(3)} long {BL.round(2)} inner half-width {half_w-0.004:.3f} floor {floor_z:.3f} rim {rim_z:.3f}", flush=True)
jobs = {"right": "sneaker_mint_R_001", "left": "sneaker_mint_L_001"}
# ---------- 1) joint grasp+place planning per arm: a grasp orientation whose yaw-rotated copy is reachable low in the box
def Rz(t): c_, s_ = np.cos(t), np.sin(t); return np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]])
def plan_arm(side, shoe, slot_opts, toe_opts):
    a = arms[side]; c, L, A, sole, P = shoe_frame(shoe); b = m.body(shoe).id
    s_ = (P - c) @ L; wd = (P - c) @ A; best = None
    for t in np.linspace(-0.5, 0.4, 19) * np.ptp(s_) / 2:
        sel = np.abs(s_ - t) < 0.008
        if sel.sum() > 5 and (best is None or np.ptp(wd[sel]) < best[0]): best = (np.ptp(wd[sel]), t, wd[sel].mean())
    gp = c + L * best[1] + A * best[2]; half_sw = np.ptp(wd) / 2
    g_hi, g_lo = np.array([gp[0], gp[1], Z_SAFE]), np.array([gp[0], gp[1], sole + 0.012])
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    for Rg in sorted(cand_R(a, A) + cand_R(a, -A), key=lambda R: -R[2, 2] * -1):
        qg, ep, er = ik_global(a, g_lo, Rg, a.q, 10)
        if ep > 1.5e-3 or er > 1.5e-2 or collides(a, qg, ignore=(shoe,)): continue
        T = (Rg.T @ (pb - g_lo), Rg.T @ Rb)                                 # shoe in the TCP frame (no slip)
        for dz in (0.004, 0.012, 0.025, 0.035, 0.045):
            for ss in slot_opts:
                lat = ss * (half_w - 0.004 - half_sw - 0.005)
                for td in toe_opts:
                    psi = np.arctan2(td[1], td[0]) - np.arctan2(L[1], L[0]); Rp = Rz(psi) @ Rg
                    off = Rp @ T[0]; xy = (bc + BW * lat)[:2] - off[:2]
                    p_lo = np.array([xy[0], xy[1], floor_z + dz + (pb[2] - sole) - off[2]])   # body origin is the bbox centre, not the sole
                    qp, ep2, er2 = ik_global(a, p_lo, Rp, qg, 10)
                    if ep2 > 1.5e-3 or er2 > 1.5e-2 or collides(a, qp, carried=(shoe, T)): continue
                    # full checks: grasp descent and set-down descent as clean straight lines
                    q_hi, dn, _ = plan_vertical(a, g_hi, g_lo, [Rg], a.q, 1.4, ignore=(shoe,))
                    if q_hi is None: break
                    p_hi = np.array([p_lo[0], p_lo[1], Z_SAFE])
                    up = line_plan(a, dn[-1], g_lo, Rg, g_hi, Rg, 1.2, check=False)
                    qp_hi, pdn, _ = plan_vertical(a, p_hi, p_lo, [Rp], up[-1] if up else q_hi, 1.6, carried=(shoe, T))
                    if qp_hi is None: continue
                    tilt = np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1)))
                    print(f"{side}: plan found - grasp tilt {tilt:.0f} deg, set-down {dz*1000:.0f} mm above floor, slot {ss:+d}, toe {np.round(td[:2],2)}", flush=True)
                    return dict(shoe=shoe, sole=sole, q_hi=q_hi, dn=dn, up=up, Rg=Rg, g_lo=g_lo, g_hi=g_hi, T=T, Rp=Rp, p_lo=p_lo, p_hi=p_hi,
                                qp_hi=qp_hi, pdn=pdn, slot=ss, toe=td, dz=dz)
    return None
plans = {}
for ss, td in ((-1, -BL), (-1, BL), (+1, BL), (+1, -BL)):                    # backtrack over the first shoe slot/toe (near-side first)
    pr_ = plan_arm("right", jobs["right"], (ss,), (td,))
    if pr_ is None: continue
    pl_ = plan_arm("left", jobs["left"], (-ss,), (-td,))
    if pl_ is not None: plans = {"right": pr_, "left": pl_}; break
    print(f"  left arm cannot do slot {-ss:+d} toe {np.round(-td[:2],2)}; trying next option", flush=True)
if not plans: sys.exit("no joint plan")
# ---------- 2) execute: both grasp together, then place one after the other
joint_move([(arms[s], pl["q_hi"], arms[s].G_OPEN) for s, pl in plans.items()], 2.2)
play([(arms[s], pl["dn"]) for s, pl in plans.items()])
grip([(arms[s], arms[s].G_CLOSE) for s in plans], 0.9)
play([(arms[s], pl["up"]) for s, pl in plans.items()])
print("   box after grasp+lift", d.xpos[m.body("shoebox_001_base").id].round(3), flush=True)
for s, pl in plans.items():
    mujoco.mj_forward(m, d); print(f"{s}: lifted {(d.xpos[m.body(pl['shoe']).id][2]-pl['sole'])*100:.1f} cm", flush=True)
def sp(tag, pl, a):
    mujoco.mj_forward(m, d); b = m.body(pl["shoe"]).id
    print(f"   [{a.side} {tag}] box {d.xpos[m.body('shoebox_001_base').id].round(3)} shoe {d.xpos[b].round(3)} tcp {d.site_xpos[a.site].round(3)} jaw {d.joint(a.side+'_jaw_left').qpos[0]:+.2f}", flush=True)
def box_frame():
    global bc, BL, BW, half_w, floor_z, rim_z
    mujoco.mj_forward(m, d); Pb_ = obj_pts(box); bc = Pb_.mean(0); xy_ = Pb_[:, :2] - bc[:2]; _, V_ = np.linalg.eigh(xy_.T @ xy_)
    BL_new = np.array([*V_[:, 1], 0.0]); BL = BL_new if np.dot(BL_new, BL) > 0 else -BL_new; BW = np.cross([0, 0, 1], BL)
    half_w = np.ptp((Pb_ - bc) @ BW) / 2; floor_z = Pb_[:, 2].min() + 0.004; rim_z = Pb_[:, 2].max()
DZS = [0.004, 0.012, 0.025, 0.04, 0.06]
def replan_place(side):
    global CLEAR_TOL
    for tol in (-0.004, -0.008):                              # contact is allowed (fingers may touch walls / the other shoe)
        CLEAR_TOL = tol
        if _replan_place(side): CLEAR_TOL = 0.002; return True
    CLEAR_TOL = 0.002; return False
def box_corners(name):
    """world corners of a body's box colliders (its physical footprint)"""
    b = m.body(name).id; P = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == 6 and m.geom_contype[g]:
            h = m.geom_size[g]; Rg_ = d.geom_xmat[g].reshape(3, 3)
            C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
            P.append(C @ Rg_.T + d.geom_xpos[g])
    return np.concatenate(P)
def _replan_place(side):
    """footprint-based set-down: place the shoe's *measured* collision footprint (as it sits in the hand right now) into
    the free region of the box - against its wall for the first shoe, centred in the remaining gap for the second"""
    WHY.clear(); box_frame(); a = arms[side]; pl = plans[side]; shoe = pl["shoe"]; mujoco.mj_forward(m, d); b = m.body(shoe).id
    p, Rh = tcp_pose(d, a); T = (Rh.T @ (d.xpos[b] - p), Rh.T @ d.xmat[b].reshape(3, 3))
    Ph = (box_corners(shoe) - p) @ Rh                                    # shoe footprint in the TCP frame
    c, L, A, sole, P = shoe_frame(shoe); td, ss = pl["toe"], pl["slot"]
    hw = half_w - 0.0025                                                 # inner half width (2.5 mm board)
    first = not any(pp.get("placed") for pp in plans.values())
    if first: r_lo, r_hi = (hw - 0.012 - 0.2, hw - 0.012) if ss > 0 else (-hw + 0.012, -hw + 0.012 + 0.2)   # finger room at the wall
    else:
        other = next(pp for pp in plans.values() if pp.get("placed")); oc = (box_corners(other["shoe"]) - bc) @ BW
        r_lo, r_hi = (oc.max() + 0.004, hw - 0.002) if ss > 0 else (-hw + 0.002, oc.min() - 0.004)
    print(f"   {side}: target lateral region [{r_lo*1000:+.0f}, {r_hi*1000:+.0f}] mm from box centre ({'hug wall' if first else 'free gap'})", flush=True)
    psi0 = np.arctan2(td[1], td[0]) - np.arctan2(L[1], L[0])
    for dz in (0.006, 0.015, 0.03, 0.05):
        for dpsi in (0.0, 0.04, -0.04, 0.08, -0.08):
            Rp = Rz(psi0 + dpsi) @ Rh; W = Ph @ Rp.T                       # footprint offsets from the TCP after rotation
            lat, lon = W @ BW, W @ BL; width = np.ptp(lat)
            tl = -(lon.min() + lon.max()) / 2
            if first:
                if width > r_hi - r_lo + 1e-9: continue
                t = (r_hi - lat.max()) if ss > 0 else (r_lo - lat.min())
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
                t_wall = (hw - lat.max()) if ss > 0 else (-hw - lat.min())
                if (ss > 0 and t_need > t_wall + 0.003) or (ss < 0 and t_need < t_wall - 0.003): continue   # >3 mm squeeze: no
                t = (t_need + t_wall) / 2 if ((ss > 0 and t_need <= t_wall) or (ss < 0 and t_need >= t_wall)) else t_wall
                width = abs(t_wall - t_need)
            p_lo = bc + BW * t + BL * tl; p_lo[2] = floor_z + dz - W[:, 2].min()
            p_hi = np.array([p_lo[0], p_lo[1], Z_SAFE])
            q_hi, dn, _ = plan_vertical(a, p_hi, p_lo, [Rp], a.q, 1.6, carried=(shoe, T))
            if q_hi is not None:
                print(f"{side}: footprint set-down plan: sole {dz*1000:.0f} mm above floor, yaw corr {dpsi:+.2f}, lateral slack {(r_hi-r_lo-width)*1000 if first else width*1000:.0f} mm", flush=True)
                pl.update(qp_hi=q_hi, pdn=dn, Rp=Rp, p_lo=p_lo, p_hi=p_hi); return True
    print(f"{side}: footprint re-plan failed; rejections {sorted(WHY.items(), key=lambda kv: -kv[1])[:4]}", flush=True); return False
def do_place(side, replan=False):
    a = arms[side]; pl = plans[side]
    if replan: replan_place(side)
    sp("start", pl, a)
    joint_move([(a, pl["qp_hi"], None)], 2.6); sp("over box", pl, a)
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
    # gentle release: open only ~0.07 rad past the grip angle (fingers stay clear of the box walls)
    # release without touching the walls: while the jaws open, slide the hand toward the box centre by the amount the
    # wall-side fingertip swings out (that finger stays put); the second shoe has no free side, so it only opens a little
    qj = d.joint(a.side + "_jaw_left").qpos[0]; first = not any(pp.get("placed") for pp in plans.values())
    dq = 0.06 if first else 0.10; inward = -pl["slot"] * BW
    a.g = qj - 0.035; wait(0.3)                                            # let go first (pads leave the shoe), then slide
    p0, R0 = tcp_pose(d, a); n = int(0.7 / CTRL_DT)
    for i in range(1, n + 1):
        s_ = i / n; shift = 0.0                                          # no slide: the shoe stays where it was set down
        q, ep, er = ik(a, p0 + inward * shift, R0, a.q, 60)
        if ep < 2e-3: a.q = q
        a.g = qj - 0.035 - dq * s_; tick()
    wait(0.3)
    # peel-off release: lift slowly; whenever the shoe starts to come up with the fingers, open a little more and pause
    sb2 = m.body(pl["shoe"]).id; z_rest = d.xpos[sb2][2]; p1, R1 = tcp_pose(d, a); lifted = 0.0
    while lifted < 0.04:
        q, ep, er = ik(a, p1 + np.array([0, 0, lifted + 0.002]), R1, a.q, 60)
        if ep < 2e-3: a.q = q
        tick(); lifted += 0.002
        if d.xpos[sb2][2] - z_rest > 0.003 and a.g > a.G_OPEN * 0.8:
            a.g = max(a.G_OPEN * 0.8, a.g - 0.03); lifted -= 0.004; wait(0.15)
    print(f"   [{a.side}] peel-off release done at jaw {a.g:+.2f}, shoe rise {(d.xpos[sb2][2]-z_rest)*1000:.1f} mm", flush=True)
    pl["placed"] = True; pl["p_lo"] = d.site_xpos[a.site].copy(); sp("released", pl, a)
    pc_, Rc_ = tcp_pose(d, a); p_up = np.array([pc_[0], pc_[1], Z_SAFE])                 # straight up from where the hand is now
    up = line_plan(a, a.q.copy(), pc_, Rc_, p_up, Rc_, 1.3, ignore=(pl["shoe"],)) or line_plan(a, a.q.copy(), pc_, Rc_, p_up, Rc_, 1.3, check=False) or pl["pdn"][::-1]
    play([(a, up)]); sp("retreated", pl, a)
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
do_place("right", replan=True)
# nudge_to_wall("right")   # disabled: approach landed at the shoe end; revisit
qpark, _, _ = ik_global(arms["right"], [tx - 0.42, -1.42, Z_SAFE + 0.05], tcp_pose(d, arms["right"])[1], arms["right"].q)
joint_move([(arms["right"], qpark, None)], 1.8); print("   box after right park", d.xpos[m.body(box).id].round(3), flush=True)
do_place("left", replan=True); wait(1.5)
wait(1.0)
ff.stdin.close(); ff.wait(); ff_ext.stdin.close(); ff_ext.wait()
# ---------- success check
mujoco.mj_forward(m, d); res = {}
for side, shoe in jobs.items():
    c, L, A, sole, P = shoe_frame(shoe); loc = c - bc
    inside = abs(loc @ BL) < np.ptp((Pb - bc) @ BL) / 2 - 0.004 and abs(loc @ BW) < half_w - 0.004 and P[:, 2].max() < rim_z + 0.02
    res[side] = dict(inside=bool(inside), toe=L.round(2).tolist(), sole_above_floor_mm=round(float((sole - floor_z) * 1000), 1))
opp = float(np.dot(shoe_frame(jobs["right"])[1], shoe_frame(jobs["left"])[1]))
success = all(v["inside"] for v in res.values()) and opp < -0.8
print(json.dumps(res), "toe dot", round(opp, 2))
json.dump({"success": success, "result": res, "fps": FPS, "frames": poses}, open(OUT.replace(".mp4", "_poses.json"), "w"))
print("SUCCESS" if success else "FAILED", "| video", OUT, "| sim %.1f s" % t_sim)
