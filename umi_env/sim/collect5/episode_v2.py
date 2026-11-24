"""One randomised scripted shoe-packing episode in the UMI room, version 2: the robot stands still and uses both arms
(the arm on the object's side; a hand-over through the middle of the table when shoe and box are on opposite sides),
several pinch grasp styles, blended curved motions, injected mistakes with recovery.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lean import lean_xml
LEAN = lean_xml(SCENE)                                       # physics-only copy (no textures / visual meshes): 0.25 GB instead of 2.5 GB per worker
m = mujoco.MjModel.from_xml_path(LEAN)                      # jaw stroke, grip torque, contact and solver settings come from the MJCF (physics_v2)
# park every free object this episode does not use (other shoe / box variants): out of sight, no gravity, no contacts
ACTIVE = {BOX_NAME, *SHOES.values(), *SPEC.get("keep", ["umi_printed_lid"])}; _pk = 0
for j_ in range(m.njnt):
    if m.jnt_type[j_] != mujoco.mjtJoint.mjJNT_FREE: continue
    b_ = m.jnt_bodyid[j_]
    if m.body(b_).name in ACTIVE: continue
    m.qpos0[m.jnt_qposadr[j_]:m.jnt_qposadr[j_] + 3] = (6.0 + 0.6 * _pk, 6.0, -3.0); _pk += 1
    sub_ = {b_}                                                  # the body with everything hinged on it (walls, flaps, collar pieces)
    for _i in range(3): sub_ |= {c_ for c_ in range(m.nbody) if m.body_parentid[c_] in sub_}
    for c_ in sub_: m.body_gravcomp[c_] = 1.0
    for g_ in range(m.ngeom):
        if m.geom_bodyid[g_] in sub_: m.geom_contype[g_] = 0; m.geom_conaffinity[g_] = 0
for ci, cn in enumerate(("umi_head_cam",)):                     # head camera mount tolerance
    cj = SPEC.get("camera", {}); cid = m.camera(cn).id; m.cam_pos[cid] += np.array(cj.get("head_dpos", [0, 0, 0]))
    rv = np.radians(np.array(cj.get("head_drot_deg", [0, 0, 0]), float)); qd = np.zeros(4); ang = np.linalg.norm(rv)
    if ang > 1e-9:
        mujoco.mju_axisAngle2Quat(qd, rv / ang, ang); qn = np.zeros(4); mujoco.mju_mulQuat(qn, m.cam_quat[cid], qd); m.cam_quat[cid] = qn
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
for j_ in range(m.njnt):                                    # parked objects: the keyframe holds their built poses, move them away
    if m.jnt_type[j_] == mujoco.mjtJoint.mjJNT_FREE and m.body(m.jnt_bodyid[j_]).name not in ACTIVE:
        a_ = m.jnt_qposadr[j_]; d.qpos[a_:a_ + 3] = m.qpos0[a_:a_ + 3]
def kids(b):
    out = {b}; grew = True
    while grew:
        new_ = {c for c in range(m.nbody) if m.body_parentid[c] in out} - out; grew = bool(new_); out |= new_
    return out       # a body with its spring-mounted pieces (collar walls, flaps)
PH = dict(SPEC.get("physics", {})); PH.update(json.loads(os.environ.get("V2_PH", "{}")))        # V2_PH: physics overrides for robustness replays
REPLAY = np.load(os.environ["V2_REPLAY"]) if os.environ.get("V2_REPLAY") else None; TICKN = [0]; CMD50 = []
if os.environ.get("V2_DT"): m.opt.timestep = float(os.environ["V2_DT"])
for a_i in range(m.nu):                                     # controller stiffness and grip force are not known exactly: scale for robustness tests / randomisation
    nm_ = m.actuator(a_i).name; sc_k = float(PH.get("grip_torque_scale", 1.0)) if nm_.endswith("_gripper") else 1.0
    if nm_.endswith("_gripper"): m.actuator_forcerange[a_i] *= sc_k
    else: k_ = float(PH.get("arm_kp_scale", 1.0)); m.actuator_gainprm[a_i, 0] *= k_; m.actuator_biasprm[a_i, 1] *= k_; m.actuator_biasprm[a_i, 2] *= np.sqrt(k_)
bb = m.body(BOX_NAME).id; scale = float(PH.get("box_mass_scale", 1.0))
for j_ in range(m.njnt):                                    # flap crease stiffness varies a lot between boxes
    if "flap" in m.joint(j_).name: m.jnt_stiffness[j_] *= float(PH.get("flap_stiffness_scale", 1.0))
m.body_mass[bb] *= scale; m.body_inertia[bb] *= scale
for sn_ in SHOES.values():                                  # shoe mass and friction
    sb_ = m.body(sn_).id; sc_ = float(PH.get("shoe_mass_scale", 1.0))
    for c_ in kids(sb_): m.body_mass[c_] *= sc_; m.body_inertia[c_] *= sc_
    for j_ in range(m.njnt):
        if m.jnt_bodyid[j_] in kids(sb_) and m.jnt_type[j_] == 2: m.jnt_stiffness[j_] *= float(PH.get("collar_stiffness_scale", 1.0))       # the MJCF mass already follows the shoe size
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in kids(sb_) and m.geom_contype[g]: m.geom_friction[g][0] *= float(PH.get("shoe_friction", 1.0))      # scales the sole / upper values of the MJCF
for g in range(m.ngeom):
    if m.geom(g).name.startswith("col_umi_table_top"): m.geom_friction[g][0] = float(PH.get("table_friction", 1.0))
for g in range(m.ngeom):                                    # soft finger pads resist the shoe pivoting about the grip axis
    if m.geom(g).name.endswith("_padm") or (m.geom(g).name.endswith("_pad") and m.geom_contype[g]):
        m.geom_friction[g][1] = 0.06; m.geom_friction[g][0] *= float(PH.get("pad_friction_scale", 1.0))
CTRL_DT = 0.02; SUB = int(CTRL_DT / m.opt.timestep); rng = np.random.default_rng(1000 + SEED)
# planning copy of the model: contact margins on the box and shoes so plans keep >= 3 mm clearance from them
mp = mujoco.MjModel.from_xml_path(LEAN)
CLEAR_BODIES = {mp.body(n).id for n in (BOX_NAME, *SHOES.values())}
_boxsub = {mp.body(BOX_NAME).id}
for _i in range(3): _boxsub |= {b for b in range(mp.nbody) if mp.body_parentid[b] in _boxsub}
FLAP_B = {b for b in _boxsub if "flap" in mp.body(b).name}; WALL_B = {b for b in _boxsub if "wall" in mp.body(b).name}; CLEAR_BODIES |= _boxsub
for n_ in SHOES.values(): CLEAR_BODIES |= kids(mp.body(n_).id)
import re as _re
TONGUE_MAX = 0.0      # planner does not plan to touch the tongue: its overlap estimate let 18 mm presses through at 4 mm
TONGUE_B = {b for b in range(mp.nbody) if _re.search(r"sneaker.*_u\d+_b$", mp.body(b).name)}      # hinged flaps are obstacles too
for g in range(mp.ngeom):
    if mp.geom_bodyid[g] in CLEAR_BODIES and mp.geom_contype[g]: mp.geom_margin[g] = 0.004
for g in range(mp.ngeom):                                   # arm links: contacts are reported from 6 mm away, so that an arm folding onto itself is seen before it touches
    bn_ = mp.body(mp.geom_bodyid[g]).name
    if mp.geom_contype[g] and ("_link" in bn_ or "_flange" in bn_) and mp.geom_margin[g] < 0.006: mp.geom_margin[g] = 0.006
dd = mujoco.MjData(mp)
import mmotion
FW = mmotion.Follower(LEAN, speed_fraction=float(os.environ.get("SPEED_FRACTION", 0.8)))       # mink QP follower: hand path -> joint motion within speed limits, arms kept apart
def _rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]); return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
CLEAR_TOL = 0.002; FLAPS_OBST = bool(SPEC.get("robot", {}).get("flaps_as_obstacles", False)) or bool(os.environ.get("FLAPS_OBST"))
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
for a_ in ARMS.values():                                   # arm controllers compensate the arm's own weight (as real ones do): no sag under gravity
    for b_ in a_.bodies: m.body_gravcomp[b_] = 1.0
PACK_ARM = os.environ.get("PACK_ARM", "left")             # one arm packs both shoes (as one hand does in the UMI clips)
arms = {"right": ARMS[PACK_ARM], "left": ARMS[PACK_ARM]}  # job key -> the arm that does it
dyn = [SHOES["left"], SHOES["right"], BOX_NAME, "umi_printed_lid"]
# ---------- no rendering here: this pass only simulates and logs; render.py replays the logged qpos (see collect.py)
FPS = 30; t_sim, frames, poses, LOG = 0.0, 0, [], []
PEN = [0.0, 0]; BOX_B = m.body(BOX_NAME).id; PHASE = ["start"]; DEBUG = bool(os.environ.get("V2_DEBUG")); SEEN = set()
rbodies = [b for b in range(m.nbody) if m.body_rootid[b] == m.body("robot").id]; ROBOT_B = set(rbodies)
def render_grid(): pass
def log_state():
    row = {"t": t_sim, "phase": PHASE[0], "qpos": d.qpos.astype(np.float32).copy()}
    for a in ARMS.values():
        row[a.side + "_q"] = d.qpos[a.qa].copy(); row[a.side + "_q_cmd"] = a.q.copy(); row[a.side + "_grip_cmd"] = a.g
        row[a.side + "_jaw"] = float(d.joint(a.side + "_jaw_left").qpos[0])
        row[a.side + "_tcp_pos"] = d.site_xpos[a.site].copy(); row[a.side + "_tcp_quat"] = quat_of(d.site_xmat[a.site].reshape(3, 3))
    for n in dyn:
        b = m.body(n).id; row[n + "_pos"] = d.xpos[b].copy(); row[n + "_quat"] = d.xquat[b].copy()
    LOG.append(row)
BASE_Y = float(m.body("robot").pos[1])                    # fixed base: no base or lift joints
VFULL = np.radians([175, 175, 270, 300, 240, 240, 240])
VLIM = np.radians([175, 175, 270, 300, 240, 240, 240]) * float(os.environ.get("SPEED_FRACTION", 0.8)) * np.array([1, 1, 1, 1, 0.55, 0.55, 0.55])
# AR5 joint speed limits (ROKAE URDF) with margin. The three wrist joints are held to about half of that: at full speed the command
# delay plus servo lag puts them more than 0.2 rad behind (episode rejected), and a person does not whip the wrist round either.
DELAY = int(round(float(PH.get("delay_steps", 1)))); CMDBUF = []      # command latency in control steps (20 ms each)
PENMAX = {}; GLITCH = []
def _cat(b):
    if b in ROBOT_B: return "pad" if "jaw" in m.body(b).name else "robot"
    if b in FLAP_B: return "flap"
    if b == BOX_B or b in WALL_B: return "box"
    if b == 0: return "table/room"
    return "shoe" if "sneaker" in m.body(b).name else "other"
TONGUE_Q = [m.jnt_qposadr[m.body_jntadr[b]] for b in sorted(TONGUE_B) if any(m.body(b).name.startswith(n_) for n_ in SHOES.values())]; TONGUE_STAT = [0.0]
PREVCMD = {}; CMDQ = {}; FF_GAIN = float(PH.get("servo_feedforward", 0.85)); FFR = {a_.side: np.array([-m.actuator_biasprm[i_, 2] / max(m.actuator_gainprm[i_, 0], 1e-9) for i_ in a_.act]) for a_ in ARMS.values()}
TRK = [0.0]; VPEAK = [0.0]; FLAP_STAT = {"steps": 0, "max_deg": 0.0}
FLAP_Q = [m.jnt_qposadr[m.body_jntadr[b]] for b in sorted(FLAP_B)]; FLAP_Q0 = None
def limit_speed(qs, q_from):
    """stretch a joint trajectory (one sample per control step) wherever a joint would exceed its speed limit"""
    out = []; q = np.asarray(q_from, float)
    for qn in qs:
        k = int(np.ceil(np.max(np.abs(np.asarray(qn) - q) / (VLIM * CTRL_DT)) - 1e-9)); k = max(k, 1)
        if k > 1: MOSTAT["speed-limited steps"] = MOSTAT.get("speed-limited steps", 0) + 1
        out += [q + (np.asarray(qn) - q) * i / k for i in range(1, k + 1)]; q = np.asarray(qn, float)
    return out
BG = {"left": [], "right": []}                              # joint targets the idle arm plays while the other arm works (one per control step)
def tick():
    global t_sim, frames
    if REPLAY is not None:                                     # open-loop replay of a recorded episode's commands
        i_ = min(TICKN[0], len(REPLAY["cmd50"]) - 1); r_ = REPLAY["cmd50"][i_]
        for k_, a in enumerate(ARMS.values()): a.q = r_[8 * k_:8 * k_ + 7].astype(float); a.g = float(r_[8 * k_ + 7])
    TICKN[0] += 1; CMD50.append(np.concatenate([np.r_[a.q, a.g] for a in ARMS.values()]).astype(np.float32))
    for a in ARMS.values():                                      # idle arm: play its background move
        if BG[a.side]: a.q = BG[a.side].pop(0)
    CMDBUF.append({a.side: (a.q.copy(), a.g) for a in ARMS.values()}); cmd = CMDBUF[max(0, len(CMDBUF) - 1 - DELAY)]
    if len(CMDBUF) > 2: VPEAK[0] = max(VPEAK[0], max(float(np.max(np.abs(CMDBUF[-1][s_][0] - CMDBUF[-2][s_][0]) / (VFULL * CTRL_DT))) for s_ in CMDBUF[-1]))
    del CMDBUF[:-8]
    for a in ARMS.values():
        # servo model: position control with velocity feed-forward, as industrial arm controllers have. The MuJoCo position actuator
        # damps against the joint's own speed, which alone makes a moving joint trail its target by kv/kp seconds; leading the target by
        # that much cancels the trail (FF_GAIN = 1: fully cancelled, 0: plain position servo).
        qc_ = cmd[a.side][0]; qp_ = PREVCMD.get(a.side, qc_); PREVCMD[a.side] = qc_.copy(); CMDQ[a.side] = qc_
        for k, ai in enumerate(a.act): d.ctrl[ai] = qc_[k] + FF_GAIN * FFR[a.side][k] * (qc_[k] - qp_[k]) / CTRL_DT
        d.ctrl[a.g_act] = cmd[a.side][1]
    for _ in range(SUB): mujoco.mj_step(m, d)
    if TONGUE_Q: TONGUE_STAT[0] = max(TONGUE_STAT[0], float(np.abs(d.qpos[TONGUE_Q]).max()))
    for a in ARMS.values(): TRK[0] = max(TRK[0], float(np.abs(d.qpos[a.qa] - CMDQ[a.side]).max())) if t_sim > 0.7 else 0.0     # how far any joint falls behind its (delayed) target
    t_sim += CTRL_DT
    for c in d.contact[:d.ncon]:                               # how deep the robot ever presses into the box or the table (clean episodes: not at all)
        b1_, b2_ = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.dist < -0.015 and not GLITCH: GLITCH.append("%s / %s %.0f mm at t=%.2f" % (m.geom(c.geom1).name, m.geom(c.geom2).name, -c.dist * 1000, t_sim))      # no real contact is this deep: contact-routine fault
        if c.dist < -0.0003:
            k_ = "-".join(sorted((_cat(b1_), _cat(b2_))))
            if -c.dist > PENMAX.get(k_, 0.0): PENMAX[k_] = float(-c.dist)
        if (b1_ in ROBOT_B) != (b2_ in ROBOT_B):
            o_ = b2_ if b1_ in ROBOT_B else b1_
            if o_ == 0 or o_ == BOX_B or o_ in WALL_B: PEN[0] = min(PEN[0], float(c.dist)); PEN[1] += 1
            elif o_ in FLAP_B: FLAP_STAT["steps"] += 1
    if FLAP_Q and FLAP_Q0 is not None: FLAP_STAT["max_deg"] = max(FLAP_STAT["max_deg"], float(np.degrees(np.abs(d.qpos[FLAP_Q] - FLAP_Q0).max())))
    if DEBUG:
        for c in d.contact[:d.ncon]:
            n1, n2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            if (m.geom_bodyid[c.geom1] in ROBOT_B) != (m.geom_bodyid[c.geom2] in ROBOT_B):
                k_ = (PHASE[0], n1, n2)
                if k_ not in SEEN: SEEN.add(k_); print(f"    dbg contact t={t_sim:.2f} {PHASE[0]}: {n1} / {n2} ({m.geom(c.geom1).name}, {m.geom(c.geom2).name}) track err { {a_.side: (d.qpos[a_.qa] - a_.q).round(2).tolist() for a_ in ARMS.values()} } tcpz { {a_.side: round(float(d.site_xpos[a_.site][2]), 3) for a_ in ARMS.values()} }", flush=True)
    while frames < t_sim * FPS:
        render_grid(); log_state(); frames += 1
        poses.append({m.body(b).name: [d.xpos[b].round(5).tolist(), d.xquat[b].round(6).tolist()] for b in rbodies + [m.body(n).id for n in dyn]})
def wait(sec):
    for _ in range(int(sec / CTRL_DT)): tick()
# ---------- kinematics
def quat_of(R): q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R).ravel()); return q
def mat_of(q): R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)
def slerp(q0, q1, s):
    if np.dot(q0, q1) < 0: q1 = -q1
    om = np.arccos(np.clip(np.dot(q0, q1), -1, 1)); return q0 if om < 1e-6 else (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)
def ik(a, pos, R, seed, iters=200, post=0, ow=1.0, qref=None):
    """damped least-squares IK from `seed`; the arm's spare degree of freedom is pulled towards its reference posture a.q_ref
    (elbow out, as when the hand hovers over the table), so that solutions all over the table stay in one family and moves
    between them are short. post > 0: keep relaxing towards the posture for that many steps after convergence."""
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = seed; qref = getattr(a, "q_ref", None) if qref is None else qref; best = None; left = post
    for _ in range(iters + post):
        mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
        Rc = dd.site_xmat[a.site].reshape(3, 3); ep = np.asarray(pos) - dd.site_xpos[a.site]
        er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
        if np.linalg.norm(ep) < 5e-4 and ow * np.linalg.norm(er) < 5e-3:
            best = (dd.qpos[a.qa].copy(), np.linalg.norm(ep), ow * np.linalg.norm(er))
            if left <= 0 or qref is None: break
            left -= 1
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, jp, jr, a.site)
        J = np.vstack([jp[:, a.va], ow * jr[:, a.va]]); e = np.concatenate([ep, ow * er]); Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6)); dq = Jp @ e
        if qref is not None: dq = dq + (np.eye(7) - Jp @ J) @ (0.15 * (qref - dd.qpos[a.qa]))
        dd.qpos[a.qa] = np.clip(dd.qpos[a.qa] + dq, a.lo, a.hi)
    return best if best is not None else (dd.qpos[a.qa].copy(), np.linalg.norm(ep), ow * np.linalg.norm(er))
def ik_global(a, pos, R, prev, tries=60):
    best = None; qref = getattr(a, "q_ref", prev)
    for k in range(tries):
        seed = prev if k == 0 else (qref if k == 1 else (prev + rng.normal(0, 0.4, 7) if k < 12 else qref + rng.normal(0, 0.5, 7)))
        q, ep, er = ik(a, pos, R, np.clip(seed, a.lo, a.hi), 120, post=10)
        sc = ep + 0.05 * er + (0.02 * np.linalg.norm(q - prev) + 0.01 * np.linalg.norm(q - qref) if ep < 3e-3 and er < 3e-2 else 1.0)
        if best is None or sc < best[0]: best = (sc, q, ep, er)
        if ep < 1e-3 and er < 1e-2 and k >= 1: break              # good enough: do not burn time on more restarts
    return best[1:]
def tcp_pose(data, a): return data.site_xpos[a.site].copy(), data.site_xmat[a.site].reshape(3, 3).copy()
def collides(a, q, ignore=(), carried=None):
    """kinematic collision check for arm `a` at q (other robot parts / objects as in the live sim); `carried`=(body, T)"""
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = q
    if carried:
        if JAW_OVR[0] is not None:                                # planning before the grasp: jaws as they will be when holding
            dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_left").id]] = JAW_OVR[0]; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_right").id]] = -JAW_OVR[0]
        mujoco.mj_kinematics(m, dd); p, R = tcp_pose(dd, a); b = m.body(carried[0]).id; jq = m.jnt_qposadr[m.body_jntadr[b]]
        pr, Rr = carried[1]; dd.qpos[jq:jq + 3] = p + R @ pr; dd.qpos[jq + 3:jq + 7] = quat_of(R @ Rr)
    mujoco.mj_forward(mp, dd)
    CARRY_SET = kids(m.body(carried[0]).id) if carried else set()
    inv = set(a.bodies) | CARRY_SET; ign = set().union(*[kids(m.body(n).id) for n in ignore]) if ignore else set()
    for c in dd.contact[:dd.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 in a.bodies and b2 in a.bodies and "jaw" not in m.body(b1).name and "jaw" not in m.body(b2).name and c.dist < 0.004: return "self|" + m.body(b1).name + "|" + m.body(b2).name
        near = (b1 in CLEAR_BODIES) or (b2 in CLEAR_BODIES)
        if c.dist > (CLEAR_TOL if near else -0.0015): continue    # CLEAR_TOL > 0: keep clearance; < 0: light contact allowed
        if (b1 in inv) != (b2 in inv):
            other = b2 if b1 in inv else b1; mine = b1 if b1 in inv else b2
            if other in TONGUE_B and mine not in TONGUE_B and b1 not in CARRY_SET and b2 not in CARRY_SET and c.dist > -TONGUE_MAX: continue      # fingers may press the tongue down a little
            if other in FLAP_B and not FLAPS_OBST: continue           # flaps give way: the plan may brush them, the simulation decides what happens
            if other not in ign: return m.body(other).name + "|" + m.body(mine).name + "|" + (m.geom(c.geom1).name if b1 == other else m.geom(c.geom2).name)
    return None
DEBUG = bool(os.environ.get("V2_DEBUG")); WHY = {}; JAW_OVR = [None]; HELD_JAW = {"heel": 0.0, "side": 0.04, "across": -0.2}          # jaw angle while holding a 15 mm heel counter / an 8 mm collar wall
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
            qdb = db_look(a, p_hi, R)[2] if k == 1 else None
            seed = prev if k == 0 else (qdb if qdb is not None else (a.q_ref if k == 2 else (prev + rng.normal(0, 0.4, 7) if k < 30 else a.q_ref + rng.normal(0, 0.5, 7))))
            qh, ep, er = ik(a, p_hi, R, np.clip(seed, a.lo, a.hi), 300, post=10)
            if ep > 1e-3 or er > 1e-2 or np.minimum(qh - a.lo, a.hi - qh).min() < 0.012: continue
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
MO = SPEC.get("motion", {}); EVENTS = []; MOSTAT = {}; FALLBACKS = []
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
WRIST_FREE = float(MO.get("wrist_free", 0.12))
def fk(a, q):
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = q; mujoco.mj_kinematics(m, dd); return tcp_pose(dd, a)
def plan_reach(a, q0, p1, R1, q_hint=None, ignore=(), carried=None, tries=3):
    """free-space move of the hand from joint state q0 to pose (p1, R1): a random curved hand path (C1 Hermite spline through
    1-2 randomly displaced via points, bell-shaped speed with wobble), followed joint by joint with continuous IK and checked
    for collisions at every step. If no such path exists (wrist limits on the way), a spline in joint space, checked the same
    way. Returns the joint trajectory or None - never an unchecked move."""
    p0, R0 = fk(a, q0); p1 = np.asarray(p1, float); dist = float(np.linalg.norm(p1 - p0)); r0, r1 = quat_of(R0), quat_of(R1)
    ang = 2 * np.arccos(np.clip(abs(np.dot(r0, r1)), 0, 1)); dirv = (p1 - p0) / max(dist, 1e-6); side_ = np.cross(dirv, [0, 0, 1.0]); side_ = side_ / max(np.linalg.norm(side_), 1e-6)
    qg0 = q_hint if q_hint is not None else ik_ok(a, p1, R1, np.asarray(q0, float), 6)       # a joint state at the goal: the path's posture drifts towards it
    if qg0 is None: MOSTAT["goal ik"] = MOSTAT.get("goal ik", 0) + 1; return None
    for attempt in range(tries):
        k = 1 if dist < 0.30 else int(rng.integers(1, 3)); cv_ = float(MO.get("curvature", 0.12)) * (0.6 ** attempt); P = [p0]
        for i in range(1, k + 1):
            f_ = float(np.clip(i / (k + 1) + rng.uniform(-0.08, 0.08), 0.15, 0.85)); c_ = p0 + f_ * (p1 - p0) + side_ * rng.normal(0, cv_ * dist) + np.array([0, 0, abs(rng.normal(0, cv_ * dist * 0.6)) + 0.02 * attempt])
            c_[2] = max(c_[2], min(p0[2], p1[2])); P.append(c_)
        P.append(p1); v_ = rng.uniform(*MO.get("hand_speed", [0.22, 0.42])) * SPEED
        n = max(14, int(max(0.6, dist / v_ * 1.9, ang / (1.6 * SPEED)) / CTRL_DT)); w = time_warp(n); X = catmull(P, n)[np.clip((w * (n - 1)).round().astype(int), 0, n - 1)]
        # human-like hand path: the wrist turns all along the way (not at the end), with a random extra tilt in the middle (a carried
        # shoe is not kept level), and the joint motion comes from the mink follower (speed limits, natural posture, arms apart)
        tl = MO.get("carry_tilt_deg", [10, 32]) if carried else MO.get("free_tilt_deg", [0, 18]); amp = np.radians(rng.uniform(*tl)) * rng.choice([-1.0, 1.0]) * (0.6 ** attempt); tax = _rot([0, 0, 1], rng.uniform(0, 2 * np.pi)) @ np.array([1.0, 0, 0])
        Rp = np.array([mat_of(slerp(r0, r1, float(w[i]))) @ _rot(tax, amp * np.sin(np.pi * float(w[i])) ** 2) for i in range(n)]); wf_ = 0.6 if carried else WRIST_FREE                                # carrying: the tilt is the point, so the wrist follows it more closely
        oww = np.array([1.0 - (1.0 - wf_) * np.sin(np.pi * float(w[i])) ** 2 if n > 30 else 1.0 for i in range(n)])
        oth = ARMS["left" if a.side == "right" else "right"]; FW.set_state(*( (np.asarray(q0, float), oth.q) if a.side == "left" else (oth.q, np.asarray(q0, float)) ))
        res, info = FW.follow({a.side: (X, Rp)}, {a.side: qg0, oth.side: oth.q}, {a.side: oww}); qs = []; bad = None
        if res is None:
            bad = "mink " + str(info).split(":")[0][:18] + (" (joint limit)" if "limit [" in str(info) and "limit []" not in str(info) else " (no limit hit)")
            if DEBUG: print("    dbg mink", info, "carried" if carried else "free", "tilt %.0f deg" % np.degrees(amp), flush=True)
        else:
            qs = [np.asarray(q_) for q_ in res[a.side]]
            for i, qn in enumerate(qs):
                if i % 2 == 0 or i == len(qs) - 1:
                    h_ = collides(a, qn, ignore, carried)
                    if h_: bad = "col:" + h_[:40]; break
        if bad is None:
            q = qs[-1]; qe, ep, er = ik(a, p1, R1, q, 60, post=4, qref=qg0)
            if ep < 1.5e-3 and er < 1.5e-2 and np.abs(qe - q).max() < 0.1: MOSTAT["hand path ok"] = MOSTAT.get("hand path ok", 0) + 1; return qs + [qe]
            bad = "end"
        MOSTAT["hand path " + bad] = MOSTAT.get("hand path " + bad, 0) + 1
    qg = qg0
    q0 = np.asarray(q0, float); jd = float(np.abs(qg - q0).max())
    for attempt in range(tries):                                   # joint-space spline through a lifted via configuration
        f_ = rng.uniform(0.35, 0.65); c_ = p0 + f_ * (p1 - p0) + np.array([0, 0, 0.04 + 0.05 * attempt]); c_[2] = max(c_[2], min(p0[2], p1[2]) + 0.03)
        tl2 = MO.get("carry_tilt_deg", [10, 32]) if carried else MO.get("free_tilt_deg", [0, 18]); amp2 = np.radians(rng.uniform(*tl2)) * rng.choice([-1.0, 1.0]) * (0.5 ** attempt)
        Rv_ = mat_of(slerp(r0, r1, f_)) @ _rot(_rot([0, 0, 1], rng.uniform(0, 2 * np.pi)) @ np.array([1.0, 0, 0]), amp2)
        qv, ep, er = ik(a, c_, Rv_, q0 + f_ * (qg - q0), 80)
        if ep > 5e-3 or er > 5e-2: qv, ep, er = ik(a, c_, mat_of(slerp(r0, r1, f_)), q0 + f_ * (qg - q0), 80)
        ctrl = [q0, qv if ep < 5e-3 else q0 + f_ * (qg - q0), qg]
        n = max(14, int(max(0.8, dist / 0.3 * 1.9 / SPEED, jd / (1.1 * SPEED)) / CTRL_DT)); qs_ = np.clip(catmull(ctrl, n)[np.clip((time_warp(n) * (n - 1)).round().astype(int), 0, n - 1)], a.lo + 0.004, a.hi - 0.004)
        h_ = next((h for h in (collides(a, qs_[i], ignore, carried) for i in range(n)) if h), None)
        if h_ is None: MOSTAT["joint path ok"] = MOSTAT.get("joint path ok", 0) + 1; return list(qs_) + [qg]
        MOSTAT["joint path col:" + h_[:40]] = MOSTAT.get("joint path col:" + h_[:40], 0) + 1
    return None
def run_path(a, qs, label="", g_end=None):
    """play a planned move; sometimes hesitate on the way (stop, back off a little, go on); pre-shape the gripper while travelling"""
    qs = limit_speed(qs, a.q); hz = MO.get("hesitation", {}); n = len(qs); g0_ = a.g; n1 = max(1, int(n * rng.uniform(0.5, 0.85)))
    def seg(idx):
        for i_ in idx:
            a.q = qs[i_]
            if g_end is not None: a.g = g0_ + (g_end - g0_) * min(1.0, (i_ + 1) / n1)
            tick()
    if rng.random() < float(hz.get("probability", 0.0)) and n > 40:
        c_ = int(n * rng.uniform(0.45, 0.75)); back = int(rng.integers(6, 16)); seg(range(c_)); wait(rng.uniform(*hz.get("pause_s", [0.2, 0.7])))
        seg(range(c_ - 1, c_ - back, -1)); wait(rng.uniform(0.1, 0.4)); seg(range(c_ - back, n)); EVENTS.append({"t": round(t_sim, 2), "event": "hesitation", "phase": label})
    else: seg(range(n))
    if g_end is not None: a.g = g_end
def reach(a, p1, R1, q_goal=None, ignore=(), carried=None, label="", g_end=None):
    """plan and play a free-space move; if there is no clear path from down here go straight up first; False if none at all"""
    if p1 is None: p1, R1 = fk(a, q_goal)
    for depth in range(2):
        qs = plan_reach(a, a.q.copy(), p1, R1, q_goal, ignore, carried)
        if qs is not None: run_path(a, qs, label, g_end); return True
        p0, R0 = fk(a, a.q)
        if depth == 0 and p0[2] < Z_SAFE - 0.03:
            up_ = line_plan(a, a.q.copy(), p0, R0, [p0[0], p0[1], Z_SAFE], R0, 1.0, ignore, carried, check=False)
            if up_: play([(a, up_)]); MOSTAT["up first"] = MOSTAT.get("up first", 0) + 1; continue
        break
    MOSTAT["no path"] = MOSTAT.get("no path", 0) + 1; FALLBACKS.append(label); return False
def pause(lo=0.0, hi=None):
    r_ = MO.get("pause_s", [0.0, 0.35]); wait(rng.uniform(lo if hi is not None else r_[0], hi if hi is not None else r_[1]))
def play(seqs):
    """play several precomputed joint trajectories in parallel: [(arm, qs)]"""
    seqs = [(a, limit_speed(qs, a.q)) for a, qs in seqs]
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
for a in ARMS.values():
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
# the robot starts with both hands high over its own side (the home keyframe has them low over the table, where objects may be)
READY = {}; _dbp = os.path.join(BAKE, "reachdb.npz"); DB = np.load(_dbp) if os.path.exists(_dbp) else None
for sd in ("left", "right"):
    if DB is not None and "ready_" + sd in DB: ARMS[sd].q_ref = DB["ready_" + sd].astype(float)
def ik_pos(a, pos, seed, iters=150, qref=None, pull=0.05):
    """position-only IK (hand orientation free, posture pulled to the reference): for parking an idle arm"""
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = seed
    for _ in range(iters):
        mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd); ep = np.asarray(pos) - dd.site_xpos[a.site]
        if np.linalg.norm(ep) < 2e-3: break
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, jp, jr, a.site); J = jp[:, a.va]; Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(3))
        dd.qpos[a.qa] = np.clip(dd.qpos[a.qa] + Jp @ ep + (np.eye(7) - Jp @ J) @ (pull * ((a.q_ref if qref is None else qref) - dd.qpos[a.qa])), a.lo + 0.05, a.hi - 0.05)
    return dd.qpos[a.qa].copy(), float(np.linalg.norm(ep))
for sd, sg in (("left", -1), ("right", 1)):                   # idle hands wait beside the table, out of the other arm's way
    a_ = ARMS[sd]
    if not hasattr(a_, "q_ref"): a_.q_ref = a_.q_home.copy()
    READY[sd] = None
    for _k in range(12):
        q_, ep_ = ik_pos(a_, [sg * rng.uniform(0.43, 0.52), BASE_Y + rng.uniform(0.22, 0.38), rng.uniform(0.93, 1.10)], a_.q_ref)
        if ep_ < 4e-3 and not collides(a_, q_): READY[sd] = q_; break
    if READY[sd] is None: print("ready", sd, "fallback", flush=True); READY[sd] = a_.q_ref.copy()
    d.qpos[a_.qa] = READY[sd]; a_.q = READY[sd].copy(); a_.g = a_.G_OPEN * 0.5
for nm_, ps_ in SPEC["poses"].items(): set_pose(nm_, ps_["xy"], ps_["yaw_deg"])
for fn_, fq_ in SPEC.get("flaps", {}).items(): d.qpos[m.jnt_qposadr[m.joint(fn_).id]] = fq_                 # this episode's flap angles
d.qvel[:] = 0; mujoco.mj_forward(m, d)
for b_ in FLAP_B | WALL_B:                                  # each flap (and wall) rests where it is: crease spring pre-loaded by its weight at that angle
    j_ = m.body_jntadr[b_]; m.qpos_spring[m.jnt_qposadr[j_]] = d.qpos[m.jnt_qposadr[j_]] + d.qfrc_bias[m.jnt_dofadr[j_]] / m.jnt_stiffness[j_]
mp.qpos_spring[:] = m.qpos_spring; FLAP_Q0 = d.qpos[FLAP_Q].copy() if FLAP_Q else None; wait(0.6)
TABLE_Z = 0.745; Z_SAFE = TABLE_Z + 0.27
box = BOX_NAME
def box_corners(name):
    """world corners of a body's box colliders (its physical footprint)"""
    b = m.body(name).id; P = []
    for g in range(m.ngeom):
        if (m.geom_bodyid[g] == b or (m.body_parentid[m.geom_bodyid[g]] == b and ("sneaker" in name or "wall" in m.body(m.geom_bodyid[g]).name))) and m.geom_contype[g] and m.geom_type[g] in (6, 7):
            Rg_ = d.geom_xmat[g].reshape(3, 3)
            if m.geom_type[g] == 6: C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
            else: mid_ = m.geom_dataid[g]; C = m.mesh_vert[m.mesh_vertadr[mid_]:m.mesh_vertadr[mid_] + m.mesh_vertnum[mid_]]
            P.append(C @ Rg_.T + d.geom_xpos[g])
    return np.concatenate(P)
Pb = box_corners(box); bc = Pb.mean(0); xy = Pb[:, :2] - bc[:2]; _, V = np.linalg.eigh(xy.T @ xy)        # colliders only: the visual mesh has flaps
BL = np.array([*V[:, 1], 0.0]); BW = np.cross([0, 0, 1], BL); half_w = np.ptp((Pb - bc) @ BW) / 2; floor_z = Pb[:, 2].min() + 0.004; rim_z = Pb[:, 2].max()
print(f"box centre {bc.round(3)} long {BL.round(2)} inner half-width {half_w-0.004:.3f} floor {floor_z:.3f} rim {rim_z:.3f}", flush=True)

# ===================== task logic v2 =====================================================================================
def Rz(t): c_, s_ = np.cos(t), np.sin(t); return np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]])
RB = SPEC.get("robot", {}); G_APP, PAD_CLEAR = float(RB.get("approach_jaw", -0.22)), float(RB.get("pad_clear", 0.004))
MK = SPEC.get("mistakes", {}); WALL = 0.0026; bc = BL = BW = None; half_w = half_l = floor_z = rim_z = 0.0
def box_frame():
    """box centre, long axis, inner half sizes, floor and rim height from the box body and its colliders"""
    global bc, BL, BW, half_w, half_l, floor_z, rim_z
    mujoco.mj_forward(m, d); P = box_corners(box); b = m.body(box).id; BL = d.xmat[b].reshape(3, 3)[:, 0].copy(); BL[2] = 0; BL /= np.linalg.norm(BL); BW = np.cross([0, 0, 1.0], BL)
    bc = np.array([(P[:, 0].min() + P[:, 0].max()) / 2, (P[:, 1].min() + P[:, 1].max()) / 2, P[:, 2].mean()]); bc[:2] = d.xpos[b][:2]
    half_l = np.ptp(P @ BL) / 2 - WALL; half_w = np.ptp(P @ BW) / 2 - WALL; floor_z = P[:, 2].min() + WALL; rim_z = P[:, 2].max()
box_frame(); BOX0 = d.xpos[m.body(box).id].copy()
print(f"box centre {bc.round(3)} long axis {BL.round(2)} inner {2*half_l:.3f} x {2*half_w:.3f} floor {floor_z:.3f} rim {rim_z:.3f}", flush=True)
_SG = {}
def shoe_geo(shoe):
    """collider landmarks in the shoe frame (+x = toe): heel wall, side walls of the opening (centre, half sizes, side, outward normal), extents"""
    if shoe in _SG: return _SG[shoe]
    b = m.body(shoe).id; hg = m.geom(shoe + "_heel").id; P, walls, PN = [], [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b and m.body_parentid[m.geom_bodyid[g]] != b: continue
        nm = m.geom(g).name[len(shoe) + 1:]; Rg_ = mat_of(m.geom_quat[g])
        if m.geom_contype[g]:
            if m.geom_type[g] == 6: C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * m.geom_size[g]
            else: mid_ = m.geom_dataid[g]; C = m.mesh_vert[m.mesh_vertadr[mid_]:m.mesh_vertadr[mid_] + m.mesh_vertnum[mid_]]
            P.append(C @ Rg_.T + m.geom_pos[g]); PN.append(nm)
        if nm.startswith("w") and m.geom_type[g] == 6: nrm = Rg_[:, 1].copy(); sgn = 1 if nm.endswith("p") else -1; walls.append((m.geom_pos[g].copy(), m.geom_size[g].copy(), sgn, nrm * np.sign(nrm[1] * sgn or 1)))
    INS = max(float(P_[:, 2].max()) for P_, n_ in zip(P, PN) if n_.startswith("c"))       # top of the sole pieces = insole height (differs between shoe variants)
    P = np.concatenate(P); yc = (P[:, 1].min() + P[:, 1].max()) / 2
    _SG[shoe] = dict(heel=m.geom_pos[hg].copy(), x0=float(P[:, 0].min()), x1=float(P[:, 0].max()), half_w=float(np.abs(P[:, 1]).max()), insole=INS + 0.0015, walls=walls); return _SG[shoe]
def grasp_options(shoe, styles):
    """(style, point in the shoe frame, closing axis in the shoe frame) candidates, in the given style order"""
    G = shoe_geo(shoe); Lsh = G["x1"] - G["x0"]; out = []
    for st in styles:
        if st == "heel": out.append(("heel", np.array([G["heel"][0], G["heel"][1], 0.0]), np.array([1.0, 0, 0])))
        if st == "side":                                           # collar pinch on a side wall of the opening, one finger inside
            ws = [w for w in G["walls"] if G["x0"] + 0.13 * Lsh < w[0][0] < G["x0"] + 0.36 * Lsh]
            for k in rng.permutation(len(ws)): out.append(("side", np.array([ws[k][0][0], ws[k][0][1], 0.0]), np.array([ws[k][3][0], ws[k][3][1], 0.0])))      # close along the wall's own normal
        if st == "across":                                         # both fingers outside, one on each side of the heel / collar: the foot opening stays free
            ws = sorted([w for w in G["walls"] if w[2] > 0], key=lambda w: w[0][0])
            xs_ = [w[0][0] for w in ws[:2]] + [G["x0"] + 0.09 * Lsh]
            for k in rng.permutation(len(xs_)): out.append(("across", np.array([xs_[k], 0.5 * (G["walls"][0][0][1] + [w for w in G["walls"] if w[2] != G["walls"][0][2]][0][0][1]), 0.0]), np.array([0, 1.0, 0])))
    return out
def pad_drop(a, R, qjaw):
    """how far the pads reach beyond the TCP along the tool axis (negative: they end above it) at jaw angle qjaw"""
    dd.qpos[:] = d.qpos; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_left").id]] = qjaw; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_right").id]] = -qjaw
    mujoco.mj_kinematics(m, dd); p0 = dd.site_xpos[a.site]; zt = dd.site_xmat[a.site].reshape(3, 3)[:, 2]; ext = -1e9
    for jb in ("_jaw_left", "_jaw_right"):
        g = m.geom(a.side + jb + "_pad").id                         # the pad box (a marker when the colliding pad is a mesh)
        h = m.geom_size[g]; Rg_ = dd.geom_xmat[g].reshape(3, 3)
        for cx in (-1, 1):
            for cy in (-1, 1):
                for cz in (-1, 1): ext = max(ext, float((dd.geom_xpos[g] + Rg_ @ (np.array([cx, cy, cz]) * h) - p0) @ zt))
    return ext
# ---------- reach table (reachdb.py): which hand poses each arm can take, with a joint solution to start from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from dr_sample import Reach, shoe_options
RT = Reach(_dbp) if DB is not None else None
def db_look(a, p, R):
    """(known, reachable, joint seed) for hand pose (p, R) from the reach table (nearest grid entry)"""
    if DB is None: return False, True, None
    c = R[:, a.ax]; yaw = np.arctan2(c[1], c[0]) % (2 * np.pi); c0 = np.array([c[0], c[1], 0.0]); c0 /= max(np.linalg.norm(c0), 1e-9); u2 = np.cross([0, 0, 1.0], c0)
    roll = np.arctan2(R[:, 2] @ u2, -R[2, 2]); ix = int(round((p[0] - DB["xs"][0]) / 0.02)); iy = int(round((p[1] - DB["ys"][0]) / 0.02))
    if not (0 <= ix < len(DB["xs"]) and 0 <= iy < len(DB["ys"])): return True, False, None
    iz = 0 if p[2] < 0.9 else 1; iw = int(round(yaw / np.radians(15))) % len(DB["yaws"]); ir = int(np.argmin(np.abs(DB["rolls"] - roll)))
    ok = bool(DB["ok_" + a.side][ix, iy, iz, iw, ir]); return True, ok, (DB["q_" + a.side][ix, iy, iz, iw, ir].astype(float) if ok else None)
def ik_ok(a, p, R, seed, tries=10):
    p = np.asarray(p, float); known, ok, q0 = db_look(a, p, R)
    if known and not ok: return None                                           # the table says no: do not spend time trying
    if q0 is not None:
        q, ep, er = ik(a, p, R, q0, 120)
        if ep < 1.5e-3 and er < 1.5e-2: return q
    q, ep, er = ik_global(a, p, R, seed, tries if not known else 3); return (q if (ep < 1.5e-3 and er < 1.5e-2) else None)
LAT_SCALE = [1.0]; TOE_GAP = float(rng.uniform(0.007, 0.016)); SIDE_F = float(rng.uniform(0.25, 0.4))      # room to the box walls (3-4 mm made the set-down fragile: the toe caught the end wall)
def place_target(shoe, ss, td, dz=0.006):
    """target of the shoe origin in the box: against side wall ss, toe towards td, toe 3 mm from the end wall"""
    G = shoe_geo(shoe); td = np.asarray(td, float) / np.linalg.norm(td)
    free_w = 2 * half_w - 4 * G["half_w"]; side_gap = float(np.clip(SIDE_F * free_w, 0.004, 0.02))       # two shoes side by side: share the free width between the two wall gaps and the middle
    c = bc + td * (half_l - TOE_GAP - G["x1"]) + BW * ss * (half_w - G["half_w"] - side_gap) * LAT_SCALE[0]; c[2] = floor_z + dz; return c, td
def shoe_axis(shoe):
    b = m.body(shoe).id; L = d.xmat[b].reshape(3, 3)[:, 0].copy(); L[2] = 0; return L / np.linalg.norm(L)
def with_tol(tol, fn):
    global CLEAR_TOL
    old = CLEAR_TOL; CLEAR_TOL = tol
    try: return fn()
    finally: CLEAR_TOL = old
NEEDWHY = {}
def need_box(a, shoe, opts):
    """downstream check for a grasp: can this arm, holding the shoe like that, set it down in the box (some slot/toe option)?"""
    def f(Rg, T, qg):
        L = shoe_axis(shoe)
        def _turn(o_):                                               # how far the shoe has to be turned about the vertical for this slot: least turn first
            t_ = np.asarray(o_[1], float); ps_ = np.arctan2(t_[1], t_[0]) - np.arctan2(L[1], L[0]); return abs((ps_ + np.pi) % (2 * np.pi) - np.pi) + rng.normal(0, 0.25)
        for ss, td in (sorted(opts, key=_turn) if RB.get("least_turn_slot", True) else opts):
            for dz in (0.012, 0.022, 0.032):                       # a heel pinch may have to let go a little above the floor: the finger behind the heel needs room at the end wall
                ct, tdn = place_target(shoe, ss, td, dz); psi = np.arctan2(tdn[1], tdn[0]) - np.arctan2(L[1], L[0]); Rp = Rz(psi) @ Rg; p_lo = ct - Rp @ T[0]
                q1 = ik_ok(a, p_lo, Rp, qg, 8)
                if q1 is None or ik_ok(a, [p_lo[0], p_lo[1], Z_SAFE], Rp, q1, 4) is None: NEEDWHY["place ik"] = NEEDWHY.get("place ik", 0) + 1; break
                h_ = with_tol(0.0, lambda: collides(a, q1, carried=(shoe, T)))
                if h_: NEEDWHY["place col:" + h_[:44]] = NEEDWHY.get("place col:" + h_[:44], 0) + 1; continue
                return dict(slot=ss, toe=tdn)
        return None
    return f
def need_table(a, shoe, xy, yaw):
    """downstream check: can this arm set the shoe down on the table at xy with heading yaw?"""
    def f(Rg, T, qg):
        L = shoe_axis(shoe); psi = yaw - np.arctan2(L[1], L[0]); Rp = Rz(psi) @ Rg; p_lo = np.array([xy[0], xy[1], TABLE_Z + 0.012]) - Rp @ T[0]
        q1 = ik_ok(a, p_lo, Rp, qg)
        if q1 is None or ik_ok(a, [p_lo[0], p_lo[1], Z_SAFE], Rp, q1, 6) is None: return None
        return None if with_tol(0.0, lambda: collides(a, q1, carried=(shoe, T))) else dict(table_xy=list(xy), table_yaw=float(yaw))
    return f
def need_air(a, shoe, Ps):
    """downstream check for an in-air hand-over: can this arm hold the shoe out over the middle of the table (some point of Ps,
    turned about the vertical by one of a few angles)?"""
    def f(Rg, T, qg):
        for P in Ps:
            for psi in (0.0, 0.6, -0.6, 1.2, -1.2):
                Rp = Rz(psi) @ Rg; p_ = np.asarray(P) - Rp @ T[0]; q1 = ik_ok(a, p_, Rp, qg, 4)
                if q1 is not None and not with_tol(0.0, lambda: collides(a, q1, carried=(shoe, T))): return dict(air_P=[float(x) for x in P], air_psi=float(psi))
        return None
    return f
def roll_cands(a, cdir, rolls=None):
    """gripper orientations for closing direction cdir: hand vertical or rolled about the closing axis (the pad faces
    stay flat on the wall they pinch; tilting in any other direction makes the pinch unreliable)"""
    rolls = tuple(RB.get("rolls_deg", (0, 12, -12, 24, -24))) if rolls is None else rolls        # leaning the hand: the clearance check throws out the leans where the finger body would sit in the shoe        # 24 deg no longer fits: the real finger body is wider than the pad
    c0 = np.array([cdir[0], cdir[1], 0.0]); c0 /= np.linalg.norm(c0); u2 = np.cross([0, 0, 1.0], c0); out = []
    for t in np.radians(rolls):
        z = np.cos(t) * np.array([0, 0, -1.0]) + np.sin(t) * u2; x, y = (c0, np.cross(z, c0)) if a.ax == 0 else (np.cross(c0, z), c0)
        out.append(np.column_stack([x, y, z]))
    return out
def grasp_clear(a, q, shoe, jaw):
    """at the grasp pose with the jaws at their approach opening: does any part of the gripper (true finger shape) sit in the shoe?
    Returns None when clear, else the pair of collider names."""
    dd.qpos[:] = d.qpos; dd.qpos[a.qa] = q; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_left").id]] = jaw; dd.qpos[m.jnt_qposadr[m.joint(a.side + "_jaw_right").id]] = -jaw
    mujoco.mj_forward(mp, dd); sb = kids(m.body(shoe).id)
    for c in dd.contact[:dd.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if ((b1 in TONGUE_B) or (b2 in TONGUE_B)) and c.dist > -TONGUE_MAX: continue      # the padded tongue yields under a finger, up to about half its travel
        if c.dist < 0.0008 and ((b1 in sb and b2 in a.bodies) or (b2 in sb and b1 in a.bodies)): return m.geom(c.geom1).name[-12:] + "|" + m.geom(c.geom2).name[-12:]
    return None
def plan_pick(arm, shoe, styles, need=None, miss=None, g_app=None):
    """grasp plan for `shoe` with arm `arm`: pre-grasp pose (random offset above), blended descent, short lift"""
    bg_flush(arm); a = ARMS[arm]; b = m.body(shoe).id; mujoco.mj_forward(m, d); G = shoe_geo(shoe); g_app = G_APP if g_app is None else g_app; why = {}
    pb, Rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
    for style, pt, cax in grasp_options(shoe, styles):
        pt = pt.copy()
        if miss is not None and style == "across": continue
        if miss is not None: pt = pt + (-1.0 if style == "heel" else 1.0) * abs(miss) * np.array([cax[0], cax[1], 0.0])       # deliberately off target: both pads come down outside the shoe and close on air
        wpt = pb + Rb @ pt; cdir = Rb @ cax; cands = roll_cands(a, cdir) + (roll_cands(a, -cdir) if style != "heel" else [])      # heel: the narrow, centred pad goes inside the heel cup (the 30 mm pad does not sit flat in it)
        # human-like choice of hand orientation: a person takes the grip direction that needs the least twist of the hand from where
        # it is now (the two opposite closing directions of a parallel gripper are equally good grasps), and leans the hand a little
        # the way the forearm points. Random within about 15 degrees so that the choice still varies.
        _pc, R_now = fk(a, a.q); sh_ = d.xpos[m.body(a.side + "_link2").id]; fv = wpt - sh_; fv /= np.linalg.norm(fv)
        def _twist(R_):
            x1 = R_now.T @ R_[:, 0]; return abs(float(np.degrees(np.arctan2(x1[1], x1[0]))))
        nat = [_twist(R_) + 0.3 * float(np.degrees(np.arccos(np.clip(R_[:, 2] @ fv, -1, 1)))) + rng.normal(0, 15.0) for R_ in cands]
        for k in (np.argsort(nat) if RB.get("natural_grasp_orientation", True) else rng.permutation(len(cands))):
            g_use = g_app if style != "across" else max(a.G_OPEN + 0.004, -0.43)          # across the heel: jaws wide open to straddle the shoe
            Rg = cands[k]; drop = max(pad_drop(a, Rg, g_use), pad_drop(a, Rg, -0.05))
            g_lo = np.array([wpt[0], wpt[1], pb[2] + (G["insole"] if style != "across" else 0.014) + PAD_CLEAR + drop])
            qg = ik_ok(a, g_lo, Rg, a.q, 8)
            if qg is None:
                why["grasp ik"] = why.get("grasp ik", 0) + 1
                if DEBUG: q_, ep_, er_ = ik_global(a, g_lo, Rg, a.q, 30); print("    dbg grasp ik", arm, g_lo.round(3), "yaw %.0f" % np.degrees(np.arctan2(Rg[1, a.ax], Rg[0, a.ax])), "db", db_look(a, g_lo, Rg)[:2], "ik", round(ep_, 4), round(er_, 3), "shoe", pb.round(3), flush=True)
                continue
            if collides(a, qg, ignore=(shoe,)): why["grasp collision"] = why.get("grasp collision", 0) + 1; continue
            h_ = grasp_clear(a, qg, shoe, g_use)                    # also for a deliberately missed grasp: it must close on air, not come down on the collar
            if h_: why["gripper in shoe"] = why.get("gripper in shoe", 0) + 1; NEEDWHY["in shoe:" + h_] = NEEDWHY.get("in shoe:" + h_, 0) + 1; continue
            T = (Rg.T @ (pb - g_lo), Rg.T @ Rb); JAW_OVR[0] = HELD_JAW.get(style, 0.08); extra = need(Rg, T, qg) if need else {}; JAW_OVR[0] = None
            if extra is None: why["next step not feasible"] = why.get("next step not feasible", 0) + 1; continue
            back_ = -Rg[:, 2]                                             # the hand comes in along its own axis (a leaned hand must not come straight down: its fingers would sweep through the collar)
            mid = g_lo + back_ * 0.05; off = rng.uniform(-0.03, 0.03, 2) * float(MO.get("approach_spread", 1.0))
            pre = g_lo + back_ * rng.uniform(0.09, 0.16) + np.array([off[0], off[1], 0.0])
            rp = plan_reach(a, a.q.copy(), pre, Rg, None, tries=2)
            if rp is None: why["reach path"] = why.get("reach path", 0) + 1; continue
            q_pre = rp[-1]
            d1 = line_plan(a, q_pre, pre, Rg, mid, Rg, rng.uniform(0.7, 1.1), ignore=(shoe,))
            d2 = line_plan(a, d1[-1], mid, Rg, g_lo, Rg, rng.uniform(0.6, 0.9), ignore=(shoe,)) if d1 else None
            if not d2: why["approach"] = why.get("approach", 0) + 1; continue
            lift_h = min(Z_SAFE - g_lo[2], rng.uniform(*MO.get("lift_m", [0.05, 0.11])))                # a short lift, then the carry curves away (no stop high above the table)
            up = line_plan(a, d2[-1], g_lo, Rg, g_lo + np.array([0, 0, lift_h]), Rg, rng.uniform(0.5, 0.9), check=False)
            if up is None: why["lift"] = why.get("lift", 0) + 1; continue
            print(f"  {shoe} <- {arm} arm, {style} pinch, tilt {np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1))):.0f} deg {extra if 'slot' in extra else ''}", flush=True)
            return dict(arm=arm, shoe=shoe, style=style, Rg=Rg, g_lo=g_lo, pre=pre, q_pre=q_pre, rp=rp, dn=d1 + d2, up=up, T=T, g_app=g_use, **extra)
    print(f"  {shoe} <- {arm} arm: no grasp plan {why} {dict(sorted(NEEDWHY.items(), key=lambda kv: -kv[1])[:3])} {dict(sorted(WHY.items(), key=lambda kv: -kv[1])[:2])}", flush=True); WHY.clear(); NEEDWHY.clear(); return None
def soft_close(a, dur):
    """close until the pads meet resistance, then hold only a little past that point"""
    jq = m.jnt_qposadr[m.joint(a.side + "_jaw_left").id]; g0 = a.g; n = max(8, int(dur / CTRL_DT)); hit = None
    for i in range(1, n + 1):
        a.g = g0 + (a.G_CLOSE - g0) * i / n; tick()
        if a.g - d.qpos[jq] > 0.03: hit = float(d.qpos[jq]); break
    a.g = min(a.G_CLOSE, (hit if hit is not None else float(d.qpos[jq])) + float(RB.get("grip_extra", 0.05))); wait(0.3)
def shoe_z(shoe): mujoco.mj_forward(m, d); return float(d.xpos[m.body(shoe).id][2])
def do_pick(pl, tag):
    a = ARMS[pl["arm"]]; z0 = shoe_z(pl["shoe"]); PHASE[0] = tag + ": reach"
    run_path(a, pl["rp"], "reach", pl["g_app"])
    if rng.random() < float(MO.get("pre_grasp_pause_probability", 0.3)): pause()
    PHASE[0] = tag + ": approach"; play([(a, pl["dn"])]); PHASE[0] = tag + ": grasp"; soft_close(a, rng.uniform(0.6, 1.0))
    print(f"  held jaw angle {d.joint(a.side + '_jaw_left').qpos[0]:.3f} ({pl['style']})", flush=True)
    PHASE[0] = tag + ": lift"; play([(a, pl["up"])]); return shoe_z(pl["shoe"]) - z0 > 0.035
def measure(pl):
    a = ARMS[pl["arm"]]; b = m.body(pl["shoe"]).id; mujoco.mj_forward(m, d); p, Rh = tcp_pose(d, a)
    return a, b, p, Rh, (Rh.T @ (d.xpos[b] - p), Rh.T @ d.xmat[b].reshape(3, 3))
def release(pl, support_body):
    """open a little, lift 4 cm; if the shoe comes up with the hand set it back, open wider, shift a few mm, retry"""
    a = ARMS[pl["arm"]]; sb = m.body(pl["shoe"]).id; qj = d.joint(a.side + "_jaw_left").qpos[0]; g_rel = max(a.G_OPEN, qj - 0.14)
    for rtry in range(4):
        g0 = a.g; n = int(0.5 / CTRL_DT)
        for i in range(1, n + 1): a.g = g0 + (g_rel - g0) * i / n; tick()
        wait(rng.uniform(0.15, 0.4)); zr = d.xpos[sb][2] - (d.xpos[support_body][2] if support_body is not None else 0.0); p1, R1 = tcp_pose(d, a); dxy = np.zeros(3)
        if rtry: dxy[:2] = rng.uniform(-0.004, 0.004, 2)
        for i in range(1, 21):
            q, ep, er = ik(a, p1 + dxy * min(1.0, i / 5) + np.array([0, 0, 0.002 * i]), R1, a.q, 60)
            if ep < 2e-3: a.q = q
            tick()
        rise = d.xpos[sb][2] - (d.xpos[support_body][2] if support_body is not None else 0.0) - zr
        if rise < 0.012: return True
        EVENTS.append({"t": round(t_sim, 2), "event": "release retry", "shoe": pl["shoe"]})
        for i in range(20, -1, -1):
            q, ep, er = ik(a, p1 + np.array([0, 0, 0.002 * i]), R1, a.q, 60)
            if ep < 2e-3: a.q = q
            tick()
        g_rel = max(a.G_OPEN, g_rel - 0.05)
    return False
HOVER = [0.2]
def set_down(pl, target_fn, touch_geoms, support_body, tols, tag, backs=(0.0,)):
    """carry the held shoe to target_fn(dz) -> (shoe origin target, heading), lower until it touches, release, lift clear"""
    a, b, p, Rh, T = measure(pl); L = shoe_axis(pl["shoe"]); plan = None; memo = {}
    for tol in tols:
        for dz, dpsi, back in [(dz, dpsi, back) for dz in (0.008, 0.02, 0.035) for back in backs for dpsi in (0.0, 0.04, -0.04)]:
            ct, head = target_fn(dz); ct = ct - back * np.array([np.cos(head), np.sin(head), 0.0])       # back: a little away from the wall ahead of the toe
            psi = head - np.arctan2(L[1], L[0]) + dpsi; Rp = Rz(psi) @ Rh; p_lo = ct - Rp @ T[0]; p_hi = np.array([p_lo[0], p_lo[1], min(Z_SAFE, p_lo[2] + HOVER[0])])
            if (dz, dpsi, back, "s") not in memo: memo[(dz, dpsi, back, "s")] = ik_ok(a, p_lo, Rp, a.q, 4)
            q_lo = memo[(dz, dpsi, back, "s")]
            if q_lo is None or with_tol(tol, lambda: collides(a, q_lo, carried=(pl["shoe"], T))): WHY["static"] = WHY.get("static", 0) + 1; continue
            if (dz, dpsi, back) not in memo: memo[(dz, dpsi, back)] = plan_reach(a, a.q.copy(), p_hi, Rp, None, carried=(pl["shoe"], T), tries=2)
            rp = memo[(dz, dpsi, back)]
            if rp is None: WHY["transport path"] = WHY.get("transport path", 0) + 1; continue
            dn = with_tol(tol, lambda: line_plan(a, rp[-1], p_hi, Rp, p_lo, Rp, rng.uniform(1.4, 2.0), carried=(pl["shoe"], T)))
            if dn is not None: plan = (rp, dn, Rp, p_hi); break
        if plan: break
    if plan is None: print(f"  {pl['shoe']}: no set-down plan {sorted(WHY.items(), key=lambda kv: -kv[1])[:3]} {MOSTAT}", flush=True); WHY.clear(); return False
    rp, dn, Rp, p_hi = plan; PHASE[0] = tag + ": transport"; run_path(a, rp, "transport")
    PHASE[0] = tag + ": set down"; sup0 = d.xpos[support_body].copy() if support_body is not None else None
    for q in limit_speed(dn, a.q):
        a.q = q; tick()
        if any((c.geom1 in touch_geoms and m.geom_bodyid[c.geom2] == b) or (c.geom2 in touch_geoms and m.geom_bodyid[c.geom1] == b) for c in d.contact[:d.ncon]): break
        if sup0 is not None and np.linalg.norm(d.xpos[support_body] - sup0) > 0.006: break
    wait(rng.uniform(0.05, 0.3)); PHASE[0] = tag + ": release"
    if not release(pl, support_body): return False
    pc, Rc = tcp_pose(d, a); up = line_plan(a, a.q.copy(), pc, Rc, [pc[0], pc[1], Z_SAFE - rng.uniform(0.0, 0.06)], Rc, rng.uniform(0.9, 1.4), check=False)
    if up: play([(a, up)])
    return True
BOX_FLOOR = {g for g in range(m.ngeom) if m.geom(g).name == box + "_w0"}; TABLE_G = {g for g in range(m.ngeom) if m.geom(g).name.startswith("col_umi_table_top")}
def place_in_box(pl, tag):
    box_frame(); head = float(np.arctan2(pl["toe"][1], pl["toe"][0])); HOVER[0] = (rim_z - floor_z) + (rng.uniform(0.10, 0.14) if FLAP_B else rng.uniform(0.04, 0.09))       # hover just above the rim (higher over flaps)
    return set_down(pl, lambda dz: (place_target(pl["shoe"], pl["slot"], pl["toe"], dz)[0], head), BOX_FLOOR, m.body(box).id, (0.0, -0.002, -0.004), tag, backs=(0.0, 0.004, 0.008))
def place_on_table(pl, xy, yaw, tag):
    HOVER[0] = rng.uniform(0.06, 0.12)
    return set_down(pl, lambda dz: (np.array([xy[0], xy[1], TABLE_Z + dz]), yaw), TABLE_G, None, (0.002, 0.0), tag)
def retire(arm):
    """back to the waiting place beside the table. A person just draws the hand back as it is: the hand goes to the rest position
    with the posture it has now (no re-orienting of the wrist), unless that pose is not clear."""
    a = ARMS[arm]; bg_flush(arm); PHASE[0] = arm + " arm: back"; pr_, _R = fk(a, READY[arm]); goal = READY[arm] + rng.normal(0, 0.03, 7)
    if MO.get("retire_keep_hand", True):
        qk, ek = ik_pos(a, pr_ + rng.normal(0, 0.015, 3), a.q.copy(), qref=a.q.copy(), pull=0.02)
        if ek < 4e-3 and not collides(a, qk): goal = qk
    reach(a, None, None, q_goal=goal, label="retire", g_end=a.G_OPEN * 0.5)
def bg_flush(side):
    """finish the background move of this arm before it is planned for or used"""
    while BG[side]: tick()
def anticipate(busy, shoe2):
    """while one arm goes for the first shoe, the other hand already drifts towards the second one (as a person's free hand does):
    only when the second shoe is on that arm's own side, and to a hover point well clear of the working arm"""
    arm2 = arm_order(shoe2)[0]
    if arm2 == busy or BG[arm2] or rng.random() > float(MO.get("anticipate_probability", 0.7)): return
    b = ARMS[arm2]; p2 = d.xpos[m.body(shoe2).id]; sgn = -1.0 if arm2 == "left" else 1.0
    if sgn * p2[0] < 0.05: return                                   # second shoe is not clearly on this arm's side
    tgt = np.array([p2[0] + sgn * rng.uniform(0.05, 0.13), p2[1] + rng.uniform(-0.08, 0.0), TABLE_Z + rng.uniform(0.12, 0.19)]); qg, eg = ik_pos(b, tgt, b.q.copy(), qref=b.q.copy(), pull=0.03)
    if eg > 5e-3 or collides(b, qg): return
    q0 = b.q.copy(); nn = max(40, int(float(np.abs(qg - q0).max()) / (0.9 * SPEED) / CTRL_DT)); wv = time_warp(nn); path = [q0 + float(w_) * (qg - q0) for w_ in wv]
    if any(collides(b, q_) for q_ in path[::3]): return
    BG[arm2] = [q0.copy()] * int(rng.uniform(0.2, 1.2) / CTRL_DT) + limit_speed(path, q0); EVENTS.append({"t": round(t_sim, 2), "event": "free hand moves ahead", "arm": arm2})
def arm_order(shoe):
    """the arm on the shoe's side first; near the middle the order is random"""
    x = d.xpos[m.body(shoe).id][0]; first = "left" if x < -0.04 else ("right" if x > 0.04 else ("left" if rng.random() < 0.5 else "right")); return [first, "right" if first == "left" else "left"]
def air_handover(shoe, key, tag, opts):
    """as a person does when one hand cannot finish the job: one hand picks the shoe up and holds it out over the middle, the other
    hand takes it by the other side of the collar and packs it. Returns the second hand's grasp (dict), "retry" when the shoe ended
    up back on the table, or None when no arm could even start."""
    for armA, stA, stB in [(a_, sa_, sb_) for sa_, sb_ in ((["heel"], ["side"]), (["side"], ["heel"])) for a_ in arm_order(shoe)]:
        # the two hands must hold different parts: one at the heel (its finger sits at the back of the opening), the other on a
        # collar wall further forward. Two collar pinches at once do not fit in the opening; a grasp across the heel from outside
        # (style "across") holds too poorly with these swinging jaws (20 of 32 such grasps failed in test ac2).
        armB = "left" if armA == "right" else "right"; A_, B_ = ARMS[armA], ARMS[armB]
        Ps = [np.array([rng.uniform(-0.06, 0.06), rng.uniform(-0.02, 0.12), TABLE_Z + rng.uniform(0.16, 0.24)]) for _ in range(3)]
        plA = plan_pick(armA, shoe, stA, need=need_air(A_, shoe, Ps))
        if plA is None: continue
        if not do_pick(plA, tag): EVENTS.append({"t": round(t_sim, 2), "event": "failed grasp", "shoe": key}); A_.g = A_.G_OPEN * 0.5; retire(armA); return "retry"
        a, b, p, Rh, T = measure(plA); Rp = Rz(plA["air_psi"]) @ Rh; p_air = np.array(plA["air_P"]) - Rp @ T[0]; PHASE[0] = tag + ": transport"
        def put_back(why_):
            L_ = shoe_axis(shoe); sp_ = free_spot(shoe, opts); xy_, yaw_ = sp_[0] if sp_ else (d.xpos[m.body(shoe).id][:2].copy(), float(np.arctan2(L_[1], L_[0])))
            if place_on_table(plA, xy_, yaw_, tag + " re-place"): EVENTS.append({"t": round(t_sim, 2), "event": "re-placed on the table", "shoe": key, "arm": armA, "after": why_})
            retire(armA); return "retry"
        if not reach(a, p_air, Rp, carried=(shoe, T), label="to hand-over"): return put_back("no path to the hand-over point")
        pause(0.1, 0.5); bg_flush(armB)
        plB = plan_pick(armB, shoe, stB, need=need_box(B_, shoe, opts))
        if plB is None: return put_back("other hand cannot take it")
        zs = shoe_z(shoe); PHASE[0] = tag + ": hand-over reach"; run_path(B_, plB["rp"], "reach", plB["g_app"]); PHASE[0] = tag + ": hand-over approach"; play([(B_, plB["dn"])])
        PHASE[0] = tag + ": hand-over grasp"; soft_close(B_, rng.uniform(0.6, 1.0)); PHASE[0] = tag + ": hand-over release"
        g0 = A_.g; g1 = max(A_.G_OPEN, float(d.joint(armA + "_jaw_left").qpos[0]) - 0.16); n_ = int(rng.uniform(0.4, 0.7) / CTRL_DT)
        for i in range(1, n_ + 1): A_.g = g0 + (g1 - g0) * i / n_; tick()
        wait(rng.uniform(0.1, 0.3)); pc, Rc = tcp_pose(d, A_); back = line_plan(A_, A_.q.copy(), pc, Rc, pc - Rc[:, 2] * rng.uniform(0.06, 0.10), Rc, rng.uniform(0.6, 0.9), check=False)
        if back: play([(A_, back)])
        if abs(shoe_z(shoe) - zs) > 0.05:                             # it slipped out of the second hand
            EVENTS.append({"t": round(t_sim, 2), "event": "hand-over dropped", "shoe": key}); B_.g = B_.G_OPEN * 0.5; retire(armA); retire(armB); return "retry"
        retire(armA); EVENTS.append({"t": round(t_sim, 2), "event": "hand-over in the air", "shoe": key, "from": armA, "to": armB}); return plB
    return None
def start_second(busy, shoe2, slot1, toe1):
    """while the first hand carries its shoe to the box, the other hand already reaches for the second shoe and stops just above
    its grasp (it closes only when its turn comes). Only when that arm can then also pack it, and only on its own side."""
    arm2 = "left" if busy == "right" else "right"
    if BG[arm2] or rng.random() > float(MO.get("overlap_probability", 0.8)): return
    sgn = -1.0 if arm2 == "left" else 1.0
    p2_ = d.xpos[m.body(shoe2).id]
    if sgn * p2_[0] < 0.08 or np.linalg.norm(p2_[:2] - bc[:2]) < 0.25: return        # only when the second shoe is well on this arm's side and away from the box, where the first arm is about to work
    pl2 = plan_pick(arm2, shoe2, styles_for("second"), need=need_box(ARMS[arm2], shoe2, [(-slot1, -np.asarray(toe1, float))]))
    if pl2 is None: return
    b = ARMS[arm2]; BG[arm2] = [b.q.copy()] * int(rng.uniform(0.1, 0.8) / CTRL_DT) + limit_speed(list(pl2["rp"]), b.q); b.g = pl2["g_app"]
    EVENTS.append({"t": round(t_sim, 2), "event": "second hand reaches during the carry", "arm": arm2})
OPTS4 = [(-1, -1), (-1, 1), (1, 1), (1, -1)]
def free_spot(shoe, opts):
    """a free place on the table from which the shoe can go on into the box (reach table): for hand-overs and re-orienting"""
    others = [box_corners(n)[:, :2] for n in (box, *[s_ for s_ in SHOES.values() if s_ != shoe])]; G = shoe_geo(shoe); Lg, Wg = G["x1"] - G["x0"], 2 * G["half_w"]
    bq_ = d.xmat[m.body(box).id].reshape(3, 3)[:, 0]; byaw = float(np.arctan2(bq_[1], bq_[0])); want = {(int(s_), int(np.sign(t_ @ BL))) for s_, t_ in opts}; out = []
    for _ in range(400):
        xy = np.array([rng.uniform(-0.26, 0.26), rng.uniform(-0.16, 0.20)]); yaw = float(rng.uniform(-np.pi, np.pi)); c_, s__ = np.cos(yaw), np.sin(yaw)
        rect_ = xy + np.array([[Lg / 2, Wg / 2], [Lg / 2, -Wg / 2], [-Lg / 2, -Wg / 2], [-Lg / 2, Wg / 2], [0, Wg / 2], [0, -Wg / 2]]) @ np.array([[c_, s__], [-s__, c_]])
        if any(np.min(np.linalg.norm(o[:, None, :] - rect_[None], axis=2)) < 0.07 for o in others) or np.abs(rect_[:, 0]).max() > 0.31 or np.abs(rect_[:, 1]).max() > 0.29: continue
        if RT is None: return [(xy, yaw)]
        O = shoe_options(RT, xy, yaw, Lg, Wg, bc[:2], byaw, 2 * (half_l + WALL), 2 * (half_w + WALL), OPTS4, tuple(STYLES))
        if any((s2, t2) in want for _, s2, t2 in O): out.append((xy, yaw))
        if len(out) >= 4: break
    return out
STYLES = os.environ["V2_STYLES"].split(",") if os.environ.get("V2_STYLES") else list(RB.get("grasp_styles", ["heel", "side"]))
def styles_for(tag): return [STYLES[i] for i in rng.permutation(len(STYLES))] if RB.get("shuffle_styles", True) else STYLES
if os.environ.get("V2_HOOK"): exec(open(os.environ["V2_HOOK"]).read())
FAIL = None; first_choice = None; USED = []
ORDER = ("right", "left") if SPEC.get("first", "right") == "right" else ("left", "right")
if REPLAY is not None:
    while TICKN[0] < len(REPLAY["cmd50"]): tick()
for idx, key in enumerate(() if REPLAY is not None else ORDER):
    shoe = SHOES[key]; mk = MK.get(key, {}); tag = key + " shoe"; box_frame()
    opts = [(s_, t_ * BL) for s_, t_ in ([OPTS4[i] for i in SPEC.get("slot_order", [0, 1, 2, 3])] if idx == 0 else [(-first_choice[0], -first_choice[1])])]
    if idx == 0 and RT is not None:                                        # prefer slots whose counterpart the other shoe can reach (reach table)
        o_ = SHOES[ORDER[1]]; bo_ = m.body(o_).id; Go_ = shoe_geo(o_); Lo_ = shoe_axis(o_); bq_ = d.xmat[m.body(box).id].reshape(3, 3)[:, 0]
        O2 = shoe_options(RT, d.xpos[bo_][:2], float(np.arctan2(Lo_[1], Lo_[0])), Go_["x1"] - Go_["x0"], 2 * Go_["half_w"], bc[:2], float(np.arctan2(bq_[1], bq_[0])), 2 * (half_l + WALL), 2 * (half_w + WALL), OPTS4, tuple(STYLES))
        good = [(s_, t_) for s_, t_ in opts if any((-s_, -int(np.sign(t_ @ BL))) == (s2, t2) for _, s2, t2 in O2)]
        print(f"  slots with a reachable counterpart: {len(good)} of {len(opts)}", flush=True); opts = good or opts
    pl = None; tries = 0; holder = None; other_ = SHOES[ORDER[1 - idx]]; o0_ = d.xpos[m.body(other_).id].copy()
    while tries < 4:
        tries += 1; miss = mk.get("miss_offset") if tries == 1 else None
        for arm in arm_order(shoe):                                        # one arm does it all, if it reaches both the shoe and its slot
            pl = plan_pick(arm, shoe, styles_for(tag), need=need_box(ARMS[arm], shoe, opts), miss=miss)
            if pl is not None: break
        if pl is None and miss is None and rng.random() < float(MO.get("air_handover_probability", 0.8)):       # first choice: pass it from hand to hand in the air
            ha = air_handover(shoe, key, tag, opts)
            if isinstance(ha, dict): holder = ha; break
            if ha == "retry": continue
        if pl is None and miss is None:                                    # otherwise: hand over through the middle of the table
            done_h = False
            for xy, yaw in free_spot(shoe, opts):
                for arm in arm_order(shoe):
                    plh = plan_pick(arm, shoe, styles_for(tag), need=need_table(ARMS[arm], shoe, xy, yaw))
                    if plh is None: continue
                    done_h = True
                    if not do_pick(plh, tag): EVENTS.append({"t": round(t_sim, 2), "event": "failed grasp", "shoe": key}); ARMS[arm].g = ARMS[arm].G_OPEN * 0.5; retire(arm); break
                    ok_ = place_on_table(plh, plh["table_xy"], plh["table_yaw"], tag + " re-place"); retire(arm)
                    if ok_: EVENTS.append({"t": round(t_sim, 2), "event": "re-placed on the table", "shoe": key, "arm": arm})
                    break
                if done_h: break
            continue
        if pl is None: continue
        if idx == 0 and tries == 1 and miss is None: anticipate(pl["arm"], SHOES[ORDER[1]])
        if do_pick(pl, tag):
            if mk.get("regrasp") and not mk.get("_done"):                   # put it down again nearby and take a fresh grip
                mk["_done"] = True; b_ = m.body(shoe).id; xy_ = d.xpos[b_][:2] + rng.uniform(-0.03, 0.03, 2); L_ = shoe_axis(shoe)
                if place_on_table(pl, xy_, float(np.arctan2(L_[1], L_[0]) + rng.uniform(-0.25, 0.25)), tag + " put down"):
                    EVENTS.append({"t": round(t_sim, 2), "event": "regrasp", "shoe": key}); pause(0.2, 0.7)
                retire(pl["arm"]); pl = None; continue
            holder = pl; break
        EVENTS.append({"t": round(t_sim, 2), "event": "missed grasp" if miss is not None else "failed grasp", "shoe": key})
        PHASE[0] = tag + ": recover"; ARMS[pl["arm"]].g = pl["g_app"]; wait(rng.uniform(0.3, 0.8)); retire(pl["arm"]); pl = None
    if holder is None: FAIL = tag + ": could not be picked"; break
    pl = holder; wrong = idx == 0 and mk.get("misplace_scale") is not None
    if wrong: LAT_SCALE[0] = float(mk["misplace_scale"])
    if idx == 0 and "slot" in pl and MO.get("overlap_arms", True): start_second(pl["arm"], SHOES[ORDER[1]], pl["slot"], pl["toe"])
    ok = place_in_box(pl, tag); LAT_SCALE[0] = 1.0
    if not ok: FAIL = tag + ": set-down failed"; break
    if wrong:                                                              # set down in the wrong spot: take it out again and put it right
        pause(0.3, 0.9); pl2 = plan_pick(pl["arm"], shoe, styles_for(tag), need=need_box(ARMS[pl["arm"]], shoe, [(pl["slot"], pl["toe"])]), g_app=-0.13)
        if pl2 is not None and do_pick(pl2, tag + " correction") and place_in_box(pl2, tag + " correction"): EVENTS.append({"t": round(t_sim, 2), "event": "misplaced, corrected", "shoe": key}); pl = pl2
        else: FAIL = tag + ": correction failed"; break
    if np.linalg.norm(d.xpos[m.body(other_).id][:2] - o0_[:2]) > 0.02: FAIL = tag + ": the other shoe was pushed"; break
    if idx == 0: first_choice = (pl["slot"], float(np.sign(pl["toe"] @ BL)))
    USED.append({"shoe": key, "arm": pl["arm"], "style": pl["style"]})
    if rng.random() < float(MO.get("retire_probability", 0.7)) or idx == 1: retire(pl["arm"])
    pause()
PHASE[0] = "done"; wait(rng.uniform(0.6, 1.2) if REPLAY is None else 1.0)
# ---------- success check
mujoco.mj_forward(m, d); box_frame(); res = {}; bq = m.body(box).id
for key, shoe in SHOES.items():
    b = m.body(shoe).id; loc = d.xpos[b] - bc; G = shoe_geo(shoe); tilt = float(np.degrees(np.arccos(np.clip(d.xmat[b].reshape(3, 3)[2, 2], -1, 1))))
    inside = abs(loc @ BL) < half_l - 0.5 * (G["x1"] - G["x0"]) + 0.01 and abs(loc @ BW) < half_w - G["half_w"] + 0.01 and d.xpos[b][2] - floor_z < 0.012 and tilt < 6
    res[key] = dict(inside=bool(inside), tilt_deg=round(tilt, 1), above_floor_mm=round(float(d.xpos[b][2] - floor_z) * 1000, 1))
opp = float(shoe_axis(SHOES["right"]) @ shoe_axis(SHOES["left"]))
BXP = np.array([r_[box + "_pos"] for r_ in LOG]); box_rise = float((BXP[:, 2] - BOX0[2]).max()); box_shift = float(np.linalg.norm(BXP[-1, :2] - BOX0[:2]))
if FAIL is None and (box_rise > 0.004 or box_shift > 0.02): FAIL = "box disturbed (rise %.0f mm, shift %.0f mm)" % (box_rise * 1000, box_shift * 1000)
_deep = {k: round(v * 1000, 2) for k, v in sorted(PENMAX.items()) if "other" not in k}
_bad = {k: v for k, v in _deep.items() if v > (3.0 if k in ("pad-shoe", "box-shoe", "shoe-table/room", "shoe-shoe", "flap-shoe") else 2.0) and k != "box-table/room" and k != "flap-table/room" and k != "box-flap"}
if GLITCH: FAIL = "simulation contact fault (%s)" % GLITCH[0]                    # overrides everything: the physics of this run cannot be trusted
if FAIL is None and any(k in _deep for k in ("robot-robot", "pad-robot")): FAIL = "robot touched itself"          # never acceptable on the real robot
if FAIL is None and _bad: FAIL = "interpenetration %s" % _bad
if FAIL is None and TONGUE_STAT[0] > 0.005: FAIL = "tongue pressed down %.0f mm" % (TONGUE_STAT[0] * 1000)      # a light press is normal, crushing it is not a clean grasp
if FAIL is None and TRK[0] > 0.2: FAIL = "arm could not follow its command (%.2f rad behind)" % TRK[0]      # a real arm would fault here
if FAIL is None and (PEN[0] < -0.002 or PEN[1] > 25): FAIL = "robot touched the box or table (%.1f mm deep, %d steps)" % (-PEN[0] * 1000, PEN[1])
success = bool(all(v["inside"] for v in res.values()) and opp < -0.8 and FAIL is None)
if not success and FAIL is None: FAIL = "final check failed"
print(json.dumps(res), "toe dot", round(opp, 2), "| box rise %.1f mm shift %.1f mm" % (box_rise * 1000, box_shift * 1000))
keys = [k for k in LOG[0] if k != "phase"]
np.savez_compressed(os.path.join(EDIR, "data.npz"), cmd50=np.array(CMD50), phase=np.array([r_["phase"] for r_ in LOG]), **{k: np.array([r_[k] for r_ in LOG]) for k in keys})
json.dump({"seed": SEED, "success": success, "reason": FAIL, "result": res, "toe_dot": round(opp, 3), "events": EVENTS, "used": USED, "motion_stats": MOSTAT, "fallback_moves": FALLBACKS, "robot_contact": {"deepest_mm": round(-PEN[0] * 1000, 2), "steps": PEN[1]}, "flap_contact": {"robot_steps": FLAP_STAT["steps"], "max_deflection_deg": round(FLAP_STAT["max_deg"], 1)}, "peak_joint_speed_fraction": round(VPEAK[0], 3), "max_tracking_error_rad": round(TRK[0], 3), "tongue_pressed_mm": round(TONGUE_STAT[0] * 1000, 1), "max_penetration_mm": _deep, "delay_steps": DELAY, "start": START,
           "box_rise_mm": round(box_rise * 1000, 1), "box_shift_mm": round(box_shift * 1000, 1), "sim_seconds": round(t_sim, 2), "frames": frames, "fps": FPS,
           "wall_seconds": round(time.time() - T_WALL, 1), "scene": os.path.abspath(SCENE), "spec": SPEC, "data_keys": keys,
           "note": "actions = <side>_q_cmd (7 joint position targets) and <side>_grip_cmd for both arms; states = <side>_q, <side>_jaw, tcp and object poses; qpos = full simulator state"},
          open(os.path.join(EDIR, "meta.json"), "w"), indent=1)
print("SUCCESS" if success else "FAILED (%s)" % FAIL, "| episode", EDIR, "| sim %.1f s | wall %.0f s" % (t_sim, time.time() - T_WALL))
os._exit(0)
