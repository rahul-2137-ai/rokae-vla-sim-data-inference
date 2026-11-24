"""Compose the native MuJoCo scene for the UMI table: baked scene (<bake_dir>/mjcf) + LinearBot/Nero/YUBI robot.
  python build_scene_umi.py <bake_dir>     ->  <bake_dir>/scene.xml  (+ <bake_dir>/viewer.json for the web viewer)
Adapted from test/sim/native/build_scene.py. Nothing under test/ is written: the two robot generator scripts are
copied into umi_env/sim/robot/ (with symlinks to their read-only inputs) and run there.

Robot placement (override with env): UMI_BASE="x,y,yaw_deg"  UMI_LIFT=<m>
Default: base at (0, -0.90), facing +Y, lift so the shoulders are 0.50 m above the table top; arm home pose by IK
(UMI_HAND_DX / UMI_HAND_FWD / UMI_HAND_DZ, UMI_ARM_IK=0 for the plain reference pose).
`umi_head_cam` is fixed in the world at the cam.json pose (fovy UMI_FOVY, default 100).
"""
import os, re, sys, subprocess, json, shutil, math
import numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__)); SIM = os.path.dirname(H); UMI = os.path.dirname(SIM)
TEST_ROBOT = os.path.normpath(os.path.join(UMI, "..", "test", "sim", "robot"))
bake = os.path.abspath(sys.argv[1])
C = json.load(open(os.path.join(UMI, "cam.json")))
TABLE_Z = 0.745

# ---------------------------------------------------------------- robot fragment (generated in umi_env/sim/robot)
RG = os.path.join(SIM, "robot"); os.makedirs(RG, exist_ok=True)
for f in ("build_robot.py", "build_robot_v2.py", "robot_home.json"):
    shutil.copy(os.path.join(TEST_ROBOT, f), os.path.join(RG, f))
for dname in ("src", "vis", "chest", "ref_src"):
    p = os.path.join(RG, dname)
    if not os.path.islink(p): os.symlink(os.path.join(TEST_ROBOT, dname), p)
relrobot = os.path.relpath(TEST_ROBOT, bake) + "/"                  # mesh paths relative to scene.xml
r = subprocess.run([sys.executable, os.path.join(RG, "build_robot_v2.py")], env=dict(os.environ, ROBOT_PREFIX=relrobot, ROBOT_OUT="robot_fragment.xml"),
                   capture_output=True, text=True)
if r.returncode: sys.exit("build_robot_v2 failed:\n" + r.stderr[-3000:])
rb = open(os.path.join(RG, "robot_fragment.xml")).read()
def _wrist(m_):
    side = m_.group(1); cp = np.array([0.0, -0.088, 0.054]); tgt = np.array([0.0, 0.0, 0.235]); fw = (tgt - cp) / np.linalg.norm(tgt - cp)
    zc = -fw; yc = np.array([0.0, -1.0, 0.0]); yc = yc - zc * np.dot(yc, zc); yc /= np.linalg.norm(yc); xc = np.cross(yc, zc)
    v = lambda a: " ".join("%.5f" % t for t in a)
    return f'<camera name="{side}_wrist_cam" pos="{v(cp)}" xyaxes="{v(xc)} {v(yc)}" fovy="WRISTFOVY"/>'
rb, _nw = re.subn(r'<camera name="(left|right)_wrist_cam"[^>]*/>', _wrist, rb); assert _nw == 2, _nw
home2 = json.load(open(os.path.join(RG, "robot2_home.json")))

fx = open(os.path.join(bake, "mjcf", "factory.xml")).read()
sec = lambda s, tag: re.search(rf"<{tag}>(.*?)</{tag}>", s, re.S).group(1)
f_assets = re.sub(r'file="([^"]+)"', lambda m: f'file="mjcf/{m.group(1)}"', sec(fx, "asset"))
f_assets = f_assets.replace('emission="1"', 'emission="0.78"')       # baked light; MuJoCo lights add the rest
f_world = sec(fx, "worldbody").replace('<camera name="main"', '<camera name="scene_main"')

def cam(name, pos, target, fovy=60):
    p, t = np.array(pos, float), np.array(target, float); fwd = (t - p) / np.linalg.norm(t - p)
    x = np.cross(fwd, [0, 0, 1]); x /= np.linalg.norm(x); y = np.cross(x, fwd)
    return f'    <camera name="{name}" pos="{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" xyaxes="{x[0]:.4f} {x[1]:.4f} {x[2]:.4f} {y[0]:.4f} {y[1]:.4f} {y[2]:.4f}" fovy="{fovy}"/>'

# fitted UMI head camera, fixed in the world. cam.json: camera looks toward +Y, pitched down by pitch_deg, yaw about Z,
# roll about the optical axis (same construction as build_umi_scene.py). MuJoCo cameras look along -Z, +Y up.
p_, yw, rl = (math.radians(C[k]) for k in ("pitch_deg", "yaw_deg", "roll_deg"))
d = np.array([math.sin(yw) * math.cos(p_), math.cos(yw) * math.cos(p_), -math.sin(p_)])
x0 = np.cross(d, [0, 0, 1]); x0 /= np.linalg.norm(x0); y0 = np.cross(x0, d)
cx, cy = x0 * math.cos(rl) + y0 * math.sin(rl), -x0 * math.sin(rl) + y0 * math.cos(rl)
UMI_FOVY = float(os.environ.get("UMI_FOVY", round(2 * math.degrees(math.atan(C["pin_tan_y"])), 3)))   # pinhole that covers the fisheye (cam_model.py)
head = (f'    <camera name="umi_head_cam" pos="{C["pos"][0]} {C["pos"][1]} {C["pos"][2]}" '
        f'xyaxes="{cx[0]:.5f} {cx[1]:.5f} {cx[2]:.5f} {cy[0]:.5f} {cy[1]:.5f} {cy[2]:.5f}" fovy="{UMI_FOVY:g}"/>')

# ---------------------------------------------------------------- robot placement
# robot frame: +X = front, origin on the floor at the column; the chest front is ~0.32 m in front of the column axis.
# Default: 0.90 m behind the table centre (chest ~10 cm behind the fitted head camera, so umi_head_cam is not inside
# the robot), shoulders 0.50 m above the table top (the arms need ~0.35-0.45 m of drop to work top-down on the table).
bx, by, byaw = (float(v) for v in os.environ.get("UMI_BASE", "0,-0.80,90").split(",")); byaw = math.radians(byaw)
lift = float(os.environ.get("UMI_LIFT", TABLE_Z + 0.40 - 0.05 - home2["lift_body_z0"]))
lift = min(max(lift, 0.0), 1.0)
shoulder_z = home2["lift_body_z0"] + lift + 0.05
# arm home pose: the reference pose of test/sim/robot/refs_v2/pose.json (as used by test/sim/native/build_scene.py)
ARM = {"left": [0.2251312, 0.9444155, -1.0934549, 1.9705188, 0.0983644, -0.3956726, -1.0386655]}
ARM["right"] = [-ARM["left"][0], -ARM["left"][1], -ARM["left"][2], -ARM["left"][3], -ARM["left"][4], ARM["left"][5], -ARM["left"][6]]
HOME = {"base_x": bx, "base_y": by, "base_yaw": byaw, "lift": lift}
for side in ("left", "right"):
    for k in range(1, 8): HOME[f"{side}_joint{k}"] = ARM[side][k - 1]
    HOME[f"{side}_jaw_left"], HOME[f"{side}_jaw_right"] = -0.15, 0.15

cams = "\n".join([head,
                  cam("ext34", (1.25, -1.75, 1.85), (0.0, -0.30, 0.85)),
                  cam("ext_side", (-1.6, -0.55, 1.35), (0.0, -0.25, 0.9)),
                  cam("table_top", (0.0, -0.05, 2.0), (0.0, -0.049, 0.745), 50),
                  cam("ext_wide", (1.7, -2.9, 2.3), (0.0, 0.0, 0.9), 70)])
rdef = rb[rb.index("<default>") + 9: rb.rindex("</default>")]
rb = rb.replace('WRISTFOVY', '%g' % UMI_FOVY)
xml = f"""<mujoco model="umi_table_robot">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"><flag multiccd="enable"/></option>
  <visual>
    <headlight ambient="0.22 0.22 0.22" diffuse="0.12 0.12 0.12" specular="0.05 0.05 0.05"/>
    <quality shadowsize="4096"/>
    <global offwidth="3840" offheight="2160" fovy="60"/>
    <map znear="0.004" zfar="10"/>
  </visual>
  <statistic extent="4" center="0 -0.3 0.9"/>
  <default><geom contype="1" conaffinity="1"/>{rdef}</default>
  <asset>{f_assets}{sec(rb, "asset")}  </asset>
  <worldbody>
    <light name="ceiling_1" pos="0.1 -0.3 2.8" dir="0 0 -1" diffuse="0.06 0.06 0.06" specular="0.05 0.05 0.05" castshadow="false" cutoff="70" exponent="2"/>
    <light name="ceiling_2" pos="-1.5 -2.0 2.8" dir="0.3 0.4 -1" diffuse="0.05 0.05 0.05" castshadow="false"/>
{cams}
{f_world}
{sec(rb, "worldbody")}
  </worldbody>
  <contact>{sec(rb, "contact")}</contact>
  <equality>{sec(rb, "equality")}</equality>
  <actuator>{sec(rb, "actuator")}</actuator>
  KEYFRAME
</mujoco>
"""
path = os.path.join(bake, "scene.xml")
open(path, "w").write(xml.replace("KEYFRAME", ""))
mdl = mujoco.MjModel.from_xml_path(path)            # full qpos0 (free bodies at rest), then robot joints
q0 = mdl.qpos0.copy()
for n, v in HOME.items(): q0[mdl.jnt_qposadr[mdl.joint(n).id]] = v

# ---- arm home pose: both grippers hovering over the near table edge, pointing forward-down (damped least-squares IK
# on the <side>_tcp sites, seeded from the reference pose; UMI_ARM_IK=0 keeps the plain reference pose)
def ik_arm(side, target, seed, outward, Rt_left=None):
    dd = mujoco.MjData(mdl); sid = mdl.site(f"{side}_tcp").id
    ja = [mdl.joint(f"{side}_joint{k}").id for k in range(1, 8)]; qa = [mdl.jnt_qposadr[j] for j in ja]; da = [mdl.jnt_dofadr[j] for j in ja]
    lo, hi = mdl.jnt_range[ja, 0] + 0.03, mdl.jnt_range[ja, 1] - 0.03
    dd.qpos[:] = q0; dd.qpos[qa] = seed; mujoco.mj_kinematics(mdl, dd)
    Rt = dd.site_xmat[sid].reshape(3, 3).copy()                    # keep the reference gripper orientation (forward-down)
    if os.environ.get("UMI_WRIST_FLIP", "1") == "1": Rt = Rt * np.array([[-1, -1, 1]])     # optional: roll the grippers 180 deg about the approach axis
    if side == "right": Rt = Rt_left * np.array([[1, -1, -1], [-1, 1, 1], [-1, 1, 1]]) if Rt_left is not None else Rt
    rng = np.random.default_rng(0); best = None; elbow = mdl.body(f"{side}_link4").id; sh = mdl.body(f"{side}_link1").id
    for trial in range(80):
        q = np.clip(np.array(seed, float), lo, hi) if trial == 0 else rng.uniform(lo, hi)
        for it in range(300):
            dd.qpos[:] = q0; dd.qpos[qa] = q; mujoco.mj_kinematics(mdl, dd); mujoco.mj_comPos(mdl, dd)
            Rc = dd.site_xmat[sid].reshape(3, 3); ep = np.array(target) - dd.site_xpos[sid]
            Re = Rt @ Rc.T; qe = np.zeros(4); mujoco.mju_mat2Quat(qe, Re.ravel()); eo = np.zeros(3); mujoco.mju_quat2Vel(eo, qe, 1.0)
            err = np.concatenate([ep, 0.3 * eo])
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(eo) < 2e-3: break
            jp, jr = np.zeros((3, mdl.nv)), np.zeros((3, mdl.nv)); mujoco.mj_jacSite(mdl, dd, jp, jr, sid)
            J = np.concatenate([jp[:, da], 0.3 * jr[:, da]]); dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        e = float(np.linalg.norm(ep) + 0.1 * np.linalg.norm(eo))
        # among converged solutions prefer: elbow out to the side and low (human-like, clear of the chest and the
        # head camera's view), away from joint limits
        rel = dd.xpos[elbow] - dd.xpos[sh]; margin = float(np.min(np.minimum(q - lo, hi - q)))
        cost = e * 1000 - 1.0 * float(rel @ outward) + 0.6 * float(rel[2]) - 0.3 * min(margin, 0.3)
        if best is None or cost < best[0]: best = (cost, q.copy(), e, Rt)
    return best[1], best[2], best[3]
if os.environ.get("UMI_ARM_IK", "1") != "0":
    hx = float(os.environ.get("UMI_HAND_DX", 0.24)); hy = float(os.environ.get("UMI_HAND_FWD", 0.65))   # sideways / forward of the column axis
    hz = TABLE_Z + float(os.environ.get("UMI_HAND_DZ", 0.16))
    fwd = np.array([math.cos(byaw), math.sin(byaw), 0.0]); lft = np.array([-fwd[1], fwd[0], 0.0])
    Rl = None
    for side, sgn in (("left", 1), ("right", -1)):
        tgt = np.array([bx, by, hz]) + hy * fwd + sgn * hx * lft
        q, e, Rl = ik_arm(side, tgt, ARM[side], sgn * lft, Rl)
        print("arm home IK", side, "target", tgt.round(3), "residual %.4f" % e, "q", q.round(3))
        if e > 0.01: print("WARNING: arm home IK did not converge for", side, "- check the renders")
        for k in range(7): HOME[f"{side}_joint{k + 1}"] = float(q[k])
    for n, v in HOME.items(): q0[mdl.jnt_qposadr[mdl.joint(n).id]] = v
CTRL = dict(HOME); CTRL.update({"base_vx": 0, "base_vy": 0, "base_wz": 0, "left_gripper": -0.15, "right_gripper": -0.15})
c0 = np.zeros(mdl.nu)
for i in range(mdl.nu): c0[i] = CTRL.get(mdl.actuator(i).name, 0.0)

# ---- static colliders that start inside a dynamic object (scene modelling overlaps) would kick it away: switch them off
dd = mujoco.MjData(mdl); dd.qpos[:] = q0; mujoco.mj_forward(mdl, dd); off = set()
free_b = {mdl.jnt_bodyid[j] for j in range(mdl.njnt) if mdl.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
for i in range(dd.ncon):
    c = dd.contact[i]; g = sorted((c.geom1, c.geom2), key=lambda g_: mdl.geom_bodyid[g_])
    if mdl.geom_bodyid[g[0]] == 0 and mdl.geom_bodyid[g[1]] in free_b and c.dist < -0.004 and os.environ.get("UMI_KEEP_OVERLAPS") != "1":
        if mdl.geom(g[0]).name in off: continue
        off.add(mdl.geom(g[0]).name); print("WARNING: static collider %s starts %.0f mm inside %s -> collider disabled (fix the overlap in the .blend)"
                                            % (mdl.geom(g[0]).name, -1000 * c.dist, mdl.body(mdl.geom_bodyid[g[1]]).name))
for gname in off:
    xml = xml.replace(f'<geom name="{gname}" ', f'<geom name="{gname}" contype="0" conaffinity="0" ')
dd = mujoco.MjData(mdl); dd.qpos[:] = q0; mujoco.mj_forward(mdl, dd)
tb = mdl.body("torso").id; Rt_ = dd.xmat[tb].reshape(3, 3); pt_ = dd.xpos[tb]
CAMP = np.array(C["pos"], float)
if os.environ.get("UMI_CAM_FRONT"):          # robot stands closer than the human operator did: keep height and angles, put the camera just ahead of the chest front
    CAMP[1] = max(CAMP[1], by + 0.32 + float(os.environ["UMI_CAM_FRONT"]))
pc = Rt_.T @ (CAMP - pt_); xl, yl = Rt_.T @ cx, Rt_.T @ cy; zl = np.cross(xl, yl)
v_ = lambda a: " ".join("%.5f" % t for t in a)
mount = (f'<camera name="umi_head_cam" pos="{v_(pc)}" xyaxes="{v_(xl)} {v_(yl)}" fovy="{UMI_FOVY:g}"/>'
         f'<geom name="umi_head_cam_body" class="vis" type="box" size="0.030 0.022 0.016" pos="{v_(pc + zl * 0.020)}" xyaxes="{v_(xl)} {v_(yl)}" rgba="0.06 0.06 0.065 1"/>'
         f'<geom name="umi_head_cam_boom" class="vis" type="capsule" size="0.008" fromto="{v_(pc + zl * 0.036)} {v_(np.array([pc[0], 0.0, pc[2] - 0.02]) if abs(pc[1]) > abs(pc[0]) else np.array([0.0, pc[1], pc[2] - 0.02]))}" rgba="0.1 0.1 0.11 1"/>')
assert head in xml; xml = xml.replace(head, "")
xml, _nt = re.subn(r'(<body name="torso"[^>]*>)', lambda m_: m_.group(1) + mount, xml, count=1); assert _nt == 1
print("umi_head_cam mounted on the torso at", pc.round(3), "(torso frame)")
key = f'<keyframe><key name="home" qpos="{" ".join("%.6f" % v for v in q0)}" ctrl="{" ".join("%.6f" % v for v in c0)}"/></keyframe>'
open(path, "w").write(xml.replace("KEYFRAME", key))
mdl = mujoco.MjModel.from_xml_path(path)
# web viewer config: start view (behind the robot's right shoulder, looking at the table), robot blocker, light probe
vp = np.array([bx + 1.15, by - 1.05, 1.75]); vt = np.array([0.0, -0.25, 0.85]); vd = (vt - vp) / np.linalg.norm(vt - vp)
json.dump({"title": "UMI table", "start": {"name": "robot at table", "pos": vp.round(3).tolist(), "yaw": math.atan2(vd[1], vd[0]), "pitch": math.asin(vd[2])},
           "views": [{"name": "table top", "pos": [0.0, -0.75, 1.75], "yaw": math.pi / 2, "pitch": -1.05},
                     {"name": "front (from window)", "pos": [-0.9, 0.35, 1.6], "yaw": -0.75, "pitch": -0.55}],
           "robot_box": {"pos": [round(bx, 3), round(by, 3), 0.8], "size": [0.30, 0.30, 0.8]},
           "probe": [round(bx, 3), round(by + 0.3, 3), 1.2]},
          open(os.path.join(bake, "viewer.json"), "w"), indent=1)
print("wrote", path, "| base (%.3f, %.3f) yaw %.1f deg | lift %.3f | shoulders %.3f m (%.3f above the table) | nq %d nbody %d ncam %d"
      % (bx, by, math.degrees(byaw), lift, shoulder_z, shoulder_z - TABLE_Z, mdl.nq, mdl.nbody, mdl.ncam))
