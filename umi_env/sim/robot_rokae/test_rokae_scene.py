"""Tests for the dual-arm ROKAE AR5 scene (build/scene_rokae.xml), with the Nero scene as reference.
  MUJOCO_GL=egl python test_rokae_scene.py [--scene build/scene_rokae.xml] [--ref ../build/room_dr_final/scene.xml]
1 load + contacts at the home keyframe  2 hold the home pose for 3 s (all actuators at the keyframe ctrl)
3 dual-arm self-collision: random arm configurations (arm-arm, arm-torso/base/lift)
4 table reach map, both scenes: TCP 3 cm and 15 cm above the table top (0.745 m), gripper pointing down, 8 hand yaws;
  solutions must be within joint limits and free of contacts with the table, the robot and the other arm (at home)
5 renders (head camera, overview, table top).  Writes build/test_rokae_scene.json and renders/scene_rokae_*.png.
Physics-only ("lean") copies of the scenes are used for 2-4 (same as collect2/lean.py: no textures / visual meshes)."""
import os, re, sys, json, math, argparse, time
import numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--scene", default=os.path.join(H, "build", "scene_rokae.xml"))
ap.add_argument("--ref", default=os.path.join(H, "..", "build", "room_dr_final", "scene.xml")); ap.add_argument("--no-render", action="store_true")
ap.add_argument("--nsamp", type=int, default=5000); ap.add_argument("--no-ref", action="store_true", help="skip the Nero reach map")
ap.add_argument("--tag", default="", help="suffix for the json / render names")
a = ap.parse_args(); TABLE_Z = 0.745; R = {}

def lean(scene, out):
    """Same regexes as collect2/lean.py (copied, so nothing is written next to the original scene)."""
    s = open(scene).read(); base = os.path.dirname(os.path.abspath(scene))
    s = re.sub(r'file="([^"]+)"', lambda m_: f'file="{os.path.normpath(os.path.join(base, m_.group(1)))}"', s)
    s = re.sub(r'<geom[^>]*type="mesh"[^>]*contype="0"[^>]*/>\s*', "", s); s = re.sub(r'<geom[^>]*class="vis"[^>]*/>\s*', "", s)
    s = re.sub(r'<texture[^>]*/>\s*', "", s); s = re.sub(r'\s+texture="[^"]*"', "", s)
    used = set(re.findall(r'mesh="([^"]+)"', s)); s = re.sub(r'<mesh name="([^"]+)"[^>]*/>\s*', lambda m_: m_.group(0) if m_.group(1) in used else "", s)
    open(out, "w").write(s); return out

def arm_bodies(m, side):
    root = m.body(f"{side}_base_link").id; out = set()
    for b in range(m.nbody):
        p = b
        while p > 0 and p != root: p = m.body_parentid[p]
        if p == root: out.add(b)
    return out

def robot_bodies(m):
    root = m.body("robot").id; out = set()
    for b in range(m.nbody):
        p = b
        while p > 0 and p != root: p = m.body_parentid[p]
        if p == root: out.add(b)
    return out

def bad_contacts(m, d, side, free_b, tol=-0.001):
    """contacts of this arm with anything except free task objects (shoes, box, lid)."""
    A = ARM[side]; n = 0; pairs = []
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.dist > tol: continue
        if (b1 in A) == (b2 in A): continue
        other = b2 if b1 in A else b1
        if other in free_b: continue
        n += 1; pairs.append((m.body(b1).name, m.body(b2).name, round(float(c.dist), 4)))
    return n, pairs

def hand_R(yaw):           # gripper pointing down (TCP z = -world z), jaw closing direction at angle yaw in the table plane
    c0 = np.array([math.cos(yaw), math.sin(yaw), 0.0]); z = np.array([0, 0, -1.0]); return np.column_stack([c0, np.cross(z, c0), z])

def reach_map(scene, label):
    lp = lean(scene, os.path.join(H, "build", f"_lean_{label}{a.tag}.xml")); m = mujoco.MjModel.from_xml_path(lp); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); q_home = d.qpos.copy()
    global ARM; ARM = {s: arm_bodies(m, s) for s in ("left", "right")}
    free_b = {m.jnt_bodyid[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
    # park the task objects far away so they do not block reach (reach is about the robot, the table and the other arm)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE: q_home[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 3] += [30, 30, 0]
    XS = np.round(np.arange(-0.30, 0.3001, 0.04), 3); YS = np.round(np.arange(-0.28, 0.2801, 0.04), 3); ZS = [TABLE_Z + 0.03, TABLE_Z + 0.15]
    YAWS = np.radians(np.arange(0, 180, 22.5))        # jaw axis direction: 0..180 covers all (parallel gripper is symmetric)
    out = {}
    for side in ("left", "right"):
        jn = [m.joint(f"{side}_joint{k}").id for k in range(1, 8)]; qa = m.jnt_qposadr[jn]; va = m.jnt_dofadr[jn]
        lo, hi = m.jnt_range[jn, 0], m.jnt_range[jn, 1]; sid = m.site(f"{side}_tcp").id; rng = np.random.default_rng(3)
        # the gripper's closing axis in the tcp frame (from the jaw positions)
        d.qpos[:] = q_home; mujoco.mj_kinematics(m, d)
        jaw = d.xpos[m.body(f"{side}_jaw_right").id] - d.xpos[m.body(f"{side}_jaw_left").id]
        Rs = d.site_xmat[sid].reshape(3, 3); ax = int(np.argmax(np.abs((Rs.T @ jaw)[:2])))
        def ik(p, Rt, seed):
            q = seed.copy()
            for it in range(200):
                d.qpos[:] = q_home; d.qpos[qa] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                Rc = d.site_xmat[sid].reshape(3, 3); ep = p - d.site_xpos[sid]; er = 0.5 * sum(np.cross(Rc[:, i], Rt[:, i]) for i in range(3))
                if np.linalg.norm(ep) < 1e-3 and np.linalg.norm(er) < 1e-2: break
                if it == 60 and np.linalg.norm(ep) > 0.05: return None
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, jp, jr, sid)
                J = np.vstack([jp[:, va], jr[:, va]]); q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er])), lo + 0.01, hi - 0.01)
            else: return None
            mujoco.mj_collision(m, d)
            return q if bad_contacts(m, d, side, free_b)[0] == 0 else None
        ok = np.zeros((len(XS), len(YS), len(ZS), len(YAWS)), bool); qh = q_home[qa].copy()
        for ix, x in enumerate(XS):
            for iy, y in enumerate(YS):
                for iz, z in enumerate(ZS):
                    last = None
                    for iw, yaw in enumerate(YAWS):
                        Rt = hand_R(yaw)
                        if ax == 1: Rt = Rt[:, [1, 0, 2]] * np.array([1, 1, -1]) * np.array([-1, 1, 1])   # closing axis = tcp y
                        seeds = ([last] if last is not None else []) + [qh] + [rng.uniform(lo, hi) for _ in range(4)]
                        for sd in seeds:
                            q = ik(np.array([x, y, z]), Rt, sd)
                            if q is not None: ok[ix, iy, iz, iw] = True; last = q; break
        out[side] = ok
        print(f"4 reach {label} {side}: cells with any yaw: z+3cm {ok[:, :, 0].any(-1).mean() * 100:.0f}%  z+15cm {ok[:, :, 1].any(-1).mean() * 100:.0f}%; "
              f"(cell,yaw) pairs: {ok.mean() * 100:.0f}%", flush=True)
    both = out["left"] | out["right"]
    res = dict(xs=XS.tolist(), ys=YS.tolist(), zs=ZS, yaws_deg=np.degrees(YAWS).tolist(),
               left_any_yaw=[float(out["left"][:, :, k].any(-1).mean()) for k in range(2)], right_any_yaw=[float(out["right"][:, :, k].any(-1).mean()) for k in range(2)],
               union_any_yaw=[float(both[:, :, k].any(-1).mean()) for k in range(2)], left_pairs=float(out["left"].mean()), right_pairs=float(out["right"].mean()),
               map_left_z3=out["left"][:, :, 0].mean(-1).round(2).tolist(), map_right_z3=out["right"][:, :, 0].mean(-1).round(2).tolist())
    os.remove(lp); return res, m

# ---------------------------------------------------------------- 1-3 on the ROKAE scene (lean)
lp = lean(a.scene, os.path.join(H, "build", f"_lean_t{a.tag}.xml")); m = mujoco.MjModel.from_xml_path(lp); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
ARM = {s: arm_bodies(m, s) for s in ("left", "right")}; RB = robot_bodies(m)
free_b = {m.jnt_bodyid[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
home_c = {s: bad_contacts(m, d, s, free_b, tol=0.0)[1] for s in ("left", "right")}
R["load"] = dict(nq=m.nq, nu=m.nu, nbody=m.nbody, contacts_at_home=home_c)
print("1 load:", R["load"])
q0 = d.qpos.copy(); arm_q = {s: [m.jnt_qposadr[m.joint(f"{s}_joint{k}").id] for k in range(1, 8)] for s in ("left", "right")}
peak = np.zeros(m.nu)
for i in range(1500):
    mujoco.mj_step(m, d); peak = np.maximum(peak, np.abs(d.actuator_force))
drift = {s: float(np.abs(d.qpos[arm_q[s]] - q0[arm_q[s]]).max()) for s in ("left", "right")}
R["hold_home_3s"] = dict(max_joint_drift_rad=drift, peak_arm_torque={m.actuator(i).name: round(float(peak[i]), 2) for i in range(m.nu) if "_joint" in m.actuator(i).name})
print("2 hold home 3 s: drift", drift, "peak arm |tau|", [round(float(peak[i]), 1) for i in range(m.nu) if "_joint" in m.actuator(i).name])
# 3 random dual-arm configurations
rng = np.random.default_rng(0); cnt = {}; nbad = 0
jid = {s: [m.joint(f"{s}_joint{k}").id for k in range(1, 8)] for s in ("left", "right")}
for i in range(a.nsamp):
    d.qpos[:] = q0
    for s in ("left", "right"): d.qpos[arm_q[s]] = rng.uniform(m.jnt_range[jid[s], 0], m.jnt_range[jid[s], 1])
    mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d); hit = False
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if c.dist > -0.001 or not (b1 in RB and b2 in RB): continue
        key = "-".join(sorted([("L:" if b in ARM["left"] else "R:" if b in ARM["right"] else "") + m.body(b).name for b in (b1, b2)]))
        cnt[key] = cnt.get(key, 0) + 1; hit = True
    nbad += hit
top = dict(sorted(cnt.items(), key=lambda x: -x[1])[:12])
R["random_dual_arm_selfcol"] = dict(n=a.nsamp, frac=nbad / a.nsamp, top_pairs=top)
print("3 random dual-arm configs with robot self-contact: %.1f %%" % (100 * nbad / a.nsamp), top)
os.remove(lp); del m, d

# ---------------------------------------------------------------- 4 reach maps
t0 = time.time(); R["reach_rokae"], _ = reach_map(a.scene, "rokae"); R["reach_nero_ref"] = None if a.no_ref else reach_map(a.ref, "nero")[0]
print("4 reach done in %.0f s" % (time.time() - t0))
json.dump(R, open(os.path.join(H, "build", f"test_rokae_scene{a.tag}.json"), "w"), indent=1, default=float)

# ---------------------------------------------------------------- 5 renders (full scene with textures)
if not a.no_render:
    from PIL import Image
    m = mujoco.MjModel.from_xml_path(a.scene); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    rd = mujoco.Renderer(m, 720, 1280); os.makedirs(os.path.join(H, "renders"), exist_ok=True); imgs = []
    for cam in ("umi_head_cam", "ext34", "table_top", "ext_side"):
        rd.update_scene(d, cam); imgs.append(rd.render())
    top = np.concatenate(imgs[:2], 1); bot = np.concatenate(imgs[2:], 1)
    Image.fromarray(np.concatenate([top, bot], 0)).save(os.path.join(H, "renders", f"scene_rokae{a.tag}_home.png"))
    opt = mujoco.MjvOption(); opt.geomgroup[2] = 0; opt.geomgroup[3] = 1
    rd.update_scene(d, "ext34", opt); Image.fromarray(rd.render()).save(os.path.join(H, "renders", f"scene_rokae{a.tag}_colliders.png"))
    print(f"5 renders: renders/scene_rokae{a.tag}_home.png, renders/scene_rokae{a.tag}_colliders.png")
