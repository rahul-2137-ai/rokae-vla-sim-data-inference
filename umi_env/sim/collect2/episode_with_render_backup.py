"""One randomised scripted shoe-packing episode in the UMI room (heel-pinch grasp, mobile base, one arm).
  MUJOCO_GL=egl python episode.py <scene.xml> <episode_dir> <spec.json>
The spec (written by collect.py from dr_config.json) fixes everything that is randomised: which shoe pair and box, start
poses, masses and friction, order and slots, speed, camera pose / lens / image effects, scene colours and light level.
Writes <episode_dir>/{head,left_wrist,right_wrist}.mp4 (camera look incl. effects), *_clean.mp4 (same views without
effects), optional external.mp4 and grid.mp4, data.npz (30 Hz states + actions) and meta.json (spec + result)."""
import sys, os, json, subprocess, time, numpy as np, mujoco, cv2
SCENE = sys.argv[1]; EDIR = sys.argv[2]; SPEC = json.load(open(sys.argv[3])); SEED = int(SPEC["seed"])
os.makedirs(EDIR, exist_ok=True); OUT = os.path.join(EDIR, "grid.mp4"); T_WALL = time.time()
BOX_NAME, SHOES = SPEC["box"], {"right": SPEC["shoes"]["right"], "left": SPEC["shoes"]["left"]}
SPEED = float(SPEC.get("speed", 1.0)); BAKE = os.path.dirname(os.path.abspath(SCENE))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import texrand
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
texrand.apply(m, BAKE, SPEC.get("appearance"))               # scene colours / light level, before any renderer exists
for li in range(m.nlight): m.light_diffuse[li] *= float(SPEC.get("appearance", {}).get("gain", 1.0))
m.vis.headlight.ambient[:] *= float(SPEC.get("appearance", {}).get("gain", 1.0))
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
# ---------- recording: the three robot cameras through the fisheye model (clean + with camera effects), optional outside view
from PIL import Image, ImageDraw, ImageFont
VW, VH = SPEC.get("video", {}).get("size", [640, 360]); FPS = 30; TW, TH = 960, 540
SAVE_GRID, SAVE_EXT = bool(SPEC.get("video", {}).get("grid", False)), bool(SPEC.get("video", {}).get("external", False))
rp = mujoco.Renderer(m, 1080, 1920)                                          # pinhole source for the fisheye remap
r = mujoco.Renderer(m, TH, TW) if (SAVE_GRID or SAVE_EXT) else None
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; m.vis.global_.fovy = 60
def _fish_maps(w, h):
    x, y = np.meshgrid((np.arange(w) + 0.5) * (CJ["width"] / w) - CJ["width"] / 2, (np.arange(h) + 0.5) * (CJ["height"] / h) - CJ["height"] / 2)
    rr = np.hypot(x, y); th = rr / CJ["fisheye_f_px"]; sc = np.where(rr > 1e-6, np.tan(np.minimum(th, 1.45)) / np.maximum(rr, 1e-6), 1 / CJ["fisheye_f_px"])
    return ((x * sc / CJ["pin_tan_x"] * 0.5 + 0.5) * 1920 - 0.5).astype(np.float32), ((y * sc / CJ["pin_tan_y"] * 0.5 + 0.5) * 1080 - 0.5).astype(np.float32)
FMX, FMY = _fish_maps(VW, VH)
def fish(cname):
    rp.update_scene(d, camera=cname); return cv2.remap(rp.render(), FMX, FMY, cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
FX = SPEC.get("effects", {}); _yy, _xx = np.mgrid[0:VH, 0:VW]; _rr = (np.hypot(_xx - VW / 2, _yy - VH / 2) / np.hypot(VW / 2, VH / 2)).astype(np.float32)[..., None]
_sm = (np.clip((np.hypot((_xx - VW * 0.55) / (VW * 0.5), (_yy - VH * 0.55) / (VH * 0.6)) - 0.45) / 0.55, 0, 1).astype(np.float32)[..., None] ** 1.5) * float(FX.get("smudge", 0.0))
_frng = np.random.default_rng(77 + SEED); _k = VW / 1920.0
def effects(img):
    """camera look (RGB uint8 in, same out): exposure / white balance, highlight bloom, lens softness, dirty-lens smudge,
    vignette, sensor noise, JPEG artefacts; strengths come from the episode spec"""
    f = (img.astype(np.float32) / 255.0) ** 2.2 * float(FX.get("exposure", 1.0)) * np.array(FX.get("wb", [1, 1, 1]), np.float32)
    if FX.get("bloom", 0) > 0:
        hs = cv2.resize(np.clip(f - 0.62, 0, None) * 5.0, (VW // 8, VH // 8), interpolation=cv2.INTER_AREA)       # glow is low-frequency: do it at 1/8 size
        gl = sum(cv2.GaussianBlur(hs, (0, 0), max(0.5, s_ * _k / 8)) * w_ for s_, w_ in ((12, 0.5), (45, 0.35), (140, 0.3)))
        f = f + float(FX["bloom"]) * cv2.resize(gl, (VW, VH), interpolation=cv2.INTER_LINEAR)
    if FX.get("smudge", 0) > 0:
        fs = cv2.resize(f, (VW // 8, VH // 8), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(0.6 * cv2.GaussianBlur(fs, (0, 0), max(0.5, 22 * _k / 8)) + 0.4 * cv2.GaussianBlur(fs, (0, 0), max(0.5, 120 * _k / 8)), (VW, VH), interpolation=cv2.INTER_LINEAR)
        f = f * (1 - _sm) + (sm + 0.06) * _sm
    if FX.get("blur", 0) > 0: f = cv2.GaussianBlur(f, (0, 0), max(0.3, float(FX["blur"]) * _k))
    f = np.clip(f * (1 - float(FX.get("vignette", 0.0)) * _rr ** 2.5), 0, 1) ** (1 / 2.2)
    c_ = float(FX.get("contrast", 1.0)); f = (f - 0.5) * c_ + 0.5
    if FX.get("noise", 0) > 0: f = f + _frng.normal(0, float(FX["noise"]) / 255.0, f.shape).astype(np.float32)
    out = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if FX.get("jpeg", 0): out = cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(FX["jpeg"])])[1], 1), cv2.COLOR_BGR2RGB)
    return out
CAMS = [("HEAD", "head", "umi_head_cam"), ("LEFT WRIST", "left_wrist", "left_wrist_cam"), ("RIGHT WRIST", "right_wrist", "right_wrist_cam")]
try: FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
except Exception: FONT = ImageFont.load_default()
def enc(path, w, h, crf=23):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                             "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
FFS = {}
for _, k_, _ in CAMS:
    FFS[k_] = enc(os.path.join(EDIR, k_ + ".mp4"), VW, VH); FFS[k_ + "_clean"] = enc(os.path.join(EDIR, k_ + "_clean.mp4"), VW, VH)
if SAVE_EXT: FFS["external"] = enc(os.path.join(EDIR, "external.mp4"), TW, TH)
ff = enc(OUT, 2 * TW, 2 * TH, 26) if SAVE_GRID else None
t_sim, frames, poses, LOG = 0.0, 0, [], []
PHASE = ["start"]
rbodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id]
T_REN = [0.0]
def render_grid():
    _t0 = time.time(); _render_grid(); T_REN[0] += time.time() - _t0
def _render_grid():
    tt = frames / FPS; tiles = []
    if r is not None:
        cam.lookat[:] = (-0.05, -0.10, 0.84); cam.distance = 1.15; cam.elevation = -42; cam.azimuth = -35
        r.update_scene(d, camera=cam); ext = r.render(); tiles.append(("EXTERNAL", ext))
        if SAVE_EXT: FFS["external"].stdin.write(np.ascontiguousarray(ext).tobytes())
    for label, key, cname in CAMS:
        fr = fish(cname); fx = effects(fr)
        FFS[key + "_clean"].stdin.write(np.ascontiguousarray(fr).tobytes()); FFS[key].stdin.write(np.ascontiguousarray(fx).tobytes()); tiles.append((label, fx))
    if ff is not None:
        grid = Image.new("RGB", (2 * TW, 2 * TH))
        for i, (label, fr) in enumerate(tiles):
            im = Image.fromarray(fr).resize((TW, TH)); dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 16 + 13 * len(label), 34], fill=(0, 0, 0)); dr.text((8, 5), label, fill=(255, 210, 120), font=FONT)
            grid.paste(im, ((i % 2) * TW, (i // 2) * TH))
        ImageDraw.Draw(grid).text((2 * TW - 470, 2 * TH - 34), f"ep {SEED:05d}  {PHASE[0][:22]:22s} t={tt:5.1f}s", fill=(255, 255, 255), font=FONT)
        ff.stdin.write(np.asarray(grid).tobytes())
def log_state():
    row = {"t": t_sim, "phase": PHASE[0], "base_xy_yaw": np.array([d.qpos[BXQ], d.qpos[BYQ], d.qpos[BWQ]]), "base_cmd": np.array([BASE["x"], BASE["y"], BASE["yaw"]]),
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
def place_target(shoe, ss, td, dz=0.006):
    """world pose target of the shoe origin in the box: against side wall `ss`, toe towards td, toe 6 mm from the end wall"""
    G = shoe_geo(shoe); Pb_ = box_corners(box); hl = np.ptp((Pb_ - bc) @ BL) / 2 - 0.0026; hw = half_w - 0.0026
    td = np.asarray(td, float) / np.linalg.norm(td); Lsh = G["x1"] - G["x0"]
    lon = hl - 0.006 - G["x1"]                               # shoe origin so that the toe end sits 6 mm from the wall it points at
    c = bc + td * lon + BW * ss * (hw - G["half_w"] - 0.004); c[2] = floor_z - 0.0014 + dz
    return c, td
def plan_grasp(side, shoe, opts, place_base):
    a = arms[side]; b = m.body(shoe).id; mujoco.mj_forward(m, d); G = shoe_geo(shoe)
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy(); L = Rb[:, 0].copy(); L[2] = 0; L /= np.linalg.norm(L)
    wall = pb + Rb @ np.array([G["heel"][0], G["heel"][1], 0.0]); why = {}
    cands = cand_R(a, L, tilts=(0, 10, 20)) + cand_R(a, -L, tilts=(0, 10, 20))
    for Rg in cands:
        drop = max(pad_drop(a, Rg, G_APP), pad_drop(a, Rg, -0.05))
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
            return dict(shoe=shoe, sole=pb[2], q_hi=q_hi, dn=dn, up=up, Rg=Rg, g_lo=g_lo, g_hi=g_hi, T=T, slot=ss, toe=tdn, g_app=G_APP, place_base=pbase)
    print(f"  {side}: no grasp plan; rejections {why} {dict(sorted(WHY.items(), key=lambda kv: -kv[1])[:3])}", flush=True); WHY.clear(); return None
def _replan_place_pinch(side):
    """set-down target from the shoe pose measured in the hand: against its side wall, toe 6 mm from the end wall"""
    WHY.clear(); box_frame(); a = arms[side]; pl = plans[side]; shoe = pl["shoe"]; mujoco.mj_forward(m, d); b = m.body(shoe).id
    p, Rh = tcp_pose(d, a); T = (Rh.T @ (d.xpos[b] - p), Rh.T @ d.xmat[b].reshape(3, 3)); Lc = d.xmat[b].reshape(3, 3)[:, 0].copy(); Lc[2] = 0; Lc /= np.linalg.norm(Lc)
    for dz in (0.008, 0.02, 0.035):
        for dpsi in (0.0, 0.03, -0.03):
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
def do_pick(side):
    a = arms[side]; pl = plans[side]; PHASE[0] = side + " shoe: reach"
    joint_move([(a, pl["q_hi"], pl.get("g_app", a.G_OPEN))], 2.0); wait(0.3); PHASE[0] = side + " shoe: descend"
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
    PHASE[0] = side + " shoe: grasp"; grip([(a, a.G_CLOSE)], 0.9); PHASE[0] = side + " shoe: lift"; play([(a, pl["up"])])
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
    # release: open the jaws by a fixed small amount (the footprint plan reserved that room), pause, then lift straight up
    qj = d.joint(a.side + "_jaw_left").qpos[0]; sb2 = m.body(pl["shoe"]).id
    n = int(0.5 / CTRL_DT)
    g_rel = max(a.G_OPEN, qj - 0.11)                                          # pads about 8 mm clear of the 76 mm waist on each side
    for i in range(1, n + 1): a.g = qj + (g_rel - qj) * i / n; tick()
    wait(0.4); z_rest = d.xpos[sb2][2]; p1, R1 = tcp_pose(d, a)
    for i in range(1, 21):
        q, ep, er = ik(a, p1 + np.array([0, 0, 0.002 * i]), R1, a.q, 60)
        if ep < 2e-3: a.q = q
        tick()
    rise = d.xpos[sb2][2] - z_rest
    cons = [(m.geom(c_.geom1).name or m.body(m.geom_bodyid[c_.geom1]).name, m.geom(c_.geom2).name or m.body(m.geom_bodyid[c_.geom2]).name, round(c_.dist * 1000, 1)) for c_ in d.contact[:d.ncon] if sb2 in (m.geom_bodyid[c_.geom1], m.geom_bodyid[c_.geom2])]
    print(f"   [{a.side}] release: jaw cmd {a.g:+.2f}, actual L {d.joint(a.side + '_jaw_left').qpos[0]:+.3f} R {d.joint(a.side + '_jaw_right').qpos[0]:+.3f}, shoe rise while lifting 4 cm: {rise*1000:.1f} mm, shoe contacts {cons[:6]}", flush=True)
    if rise > 0.012: return False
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
for idx, side in enumerate(ORDER):
    shoe = jobs[side]; a = arms[side]
    _b = m.body(shoe).id; mujoco.mj_forward(m, d)
    PHASE[0] = side + " shoe: drive"; move_base(*station(d.xpos[_b] + d.xmat[_b].reshape(3, 3) @ np.array([shoe_geo(shoe)["heel"][0], 0, 0])))
    box_frame(); place_base = station(bc)
    opts = FIRST_OPTS if idx == 0 else [(-plans[ORDER[0]]["slot"], -plans[ORDER[0]]["toe"])]
    pl = plan_grasp(side, shoe, opts, place_base)
    if pl is None: FAIL = side + " shoe: no grasp plan"; break
    plans[side] = pl
    if not do_pick(side): FAIL = side + " shoe: grasp failed"; break
    PHASE[0] = side + " shoe: drive"; move_base(*pl.get("place_base", place_base))
    PHASE[0] = side + " shoe: place"
    if not do_place(side, replan=True): FAIL = side + " shoe: no set-down plan"; break
    PHASE[0] = side + " shoe: retract"; joint_move([(a, READY, a.G_OPEN)], 1.6)      # from high above the box back to the ready pose
PHASE[0] = "drive home"; move_base(*HOME_BASE)
# the arm stays in the ready pose: the home keyframe has the hand low over the table where the box now stands
PHASE[0] = "done"; wait(1.2)
if ff is not None: ff.stdin.close(); ff.wait()
for p_ in FFS.values(): p_.stdin.close(); p_.wait()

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
json.dump({"seed": SEED, "success": success, "reason": FAIL, "result": res, "toe_dot": round(opp, 3), "start": START, "sim_seconds": round(t_sim, 2), "frames": frames, "fps": FPS,
           "wall_seconds": round(time.time() - T_WALL, 1), "render_seconds": round(T_REN[0], 1), "scene": os.path.abspath(SCENE), "cameras": [k for _, k, _ in CAMS], "video_size": [VW, VH], "spec": SPEC,
           "data_keys": keys, "note": "actions = <side>_q_cmd (7 joint position targets) and <side>_grip_cmd; states = <side>_q, <side>_jaw, tcp and object poses"},
          open(os.path.join(EDIR, "meta.json"), "w"), indent=1)
print("SUCCESS" if success else "FAILED", "| episode", EDIR, "| sim %.1f s | wall %.0f s" % (t_sim, time.time() - T_WALL))
os._exit(0)
