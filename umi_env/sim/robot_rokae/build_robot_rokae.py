"""Dual-arm ROKAE AR5 variant of the shoe-packaging scene: the two Nero arms on the LinearBot/chest are replaced by two
ROKAE AR5 arms (left arm = AR5-5_..L, right arm = AR5-5_..R); the YUBI parallel-jaw gripper, wrist cameras, base, lift,
chest, head camera, room and task objects are unchanged.

  python build_robot_rokae.py [--scene ../build/room_dr_final/scene.xml] [--variant 08] [--limits safe] [--out build/scene_rokae.xml]

The input scene is only READ. Output: build/scene_rokae.xml (+ build/scene_rokae.json with the arm parameters and home pose).
Names are kept compatible with the Nero scene: bodies <side>_base_link, <side>_link1..7, <side>_flange, <side>_jaw_left/right;
joints/actuators <side>_joint1..7, <side>_gripper; site <side>_tcp; cameras <side>_wrist_cam. nq / nu / actuator order are
unchanged, so collect2-style code can address the arms the same way (joint ranges, gains and kinematics differ).

Mounting: each AR5 base sits on the same chest mount frame as the Nero base (torso x = +-0.07 m, z = 0.05 m), joint 1
pointing sideways out of the chest. The AR5 shoulder (joint 2) is 0.1745 m from its mounting face vs 0.138 m for Nero,
so the shoulders are 0.0365 m further out on each side. The YUBI adapter is bolted directly onto the AR5 flange face
(an adapter plate for the real ROKAE flange pattern is not designed here). Gripper roll on the flange: jaws close along
the flange x axis (= joint 7 axis); any roll is reachable through joint 5.
Home pose: IK so that each gripper TCP has the same world pose as the Nero home pose of the input scene.
Also writes the fixed-base variant <out>_fixed.xml (make_fixed_base.py: base and lift welded at the home pose)."""
import os, sys, math, json, argparse, copy, re, xml.etree.ElementTree as ET
import numpy as np, mujoco
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import ar5
ap = argparse.ArgumentParser()
ap.add_argument("--scene", default=os.path.join(H, "..", "build", "room_dr_final", "scene.xml"))
ap.add_argument("--variant", default="08", choices=list(ar5.MODELS)); ap.add_argument("--limits", default="safe", choices=["safe", "datasheet", "urdf"])
ap.add_argument("--out", default=os.path.join(H, "build", "scene_rokae.xml"))
ap.add_argument("--elbow-low", type=float, default=2.0, help="home IK: weight on a low elbow (higher = elbows lower, out of the head camera view)")
a = ap.parse_args()
src = os.path.abspath(a.scene); sdir = os.path.dirname(src); out = os.path.abspath(a.out); odir = os.path.dirname(out); os.makedirs(odir, exist_ok=True)
root = ET.parse(src).getroot()

# ---- 1. asset paths relative to the new file
for e in root.iter():
    if "file" in e.attrib and not os.path.isabs(e.get("file")):
        e.set("file", os.path.relpath(os.path.normpath(os.path.join(sdir, e.get("file"))), odir))

# ---- reference: Nero home TCP poses (world) from the input scene's keyframe
m0 = mujoco.MjModel.from_xml_path(src); d0 = mujoco.MjData(m0); mujoco.mj_resetDataKeyframe(m0, d0, 0); mujoco.mj_forward(m0, d0)
REF = {s: (d0.site_xpos[m0.site(f"{s}_tcp").id].copy(), d0.site_xmat[m0.site(f"{s}_tcp").id].reshape(3, 3).copy()) for s in ("left", "right")}

# ---- 2. replace the arm under each mount
mesh_dir = os.path.relpath(os.path.join(H, "src", "meshes"), odir) + "/"
parent = {c: p for p in root.iter() for c in p}
INFO = {}; acts_new = {}; contacts_new = []; assets_new = []
for side in ("left", "right"):
    mount = [b for b in root.iter("body") if b.get("name") == f"{side}_mount"][0]
    fl = [b for b in mount.iter("body") if b.get("name") == f"{side}_flange"][0]
    fl = copy.deepcopy(fl)
    for g in list(fl):
        if g.tag == "geom" and g.get("mesh", "").startswith("nero_"): fl.remove(g)       # Nero flange link visual
        if g.tag == "inertial": fl.remove(g)
    # flange body content: YUBI adapter + base (0.45 kg as in the Nero model), tcp site, wrist camera, jaws
    inner = '<inertial pos="0 0 0.04" mass="0.45" diaginertia="4e-4 4e-4 3e-4"/>' + "".join(ET.tostring(c, encoding="unicode") for c in fl)
    A = ar5.arm_xml(f"{side}_", a.variant, "L" if side == "left" else "R", mesh_dir=mesh_dir, limits=a.limits, flange_xml=inner,
                    kv=[1.0] * 7)          # kv set below from the joint-space inertia at the home pose
    for c in list(mount): mount.remove(c)
    mount.append(ET.fromstring(A["body"]))
    assets_new.append(A["asset"]); contacts_new.append(A["contact"]); acts_new[side] = A["actuator"]; INFO[side] = A["info"]

# ---- 3. assets: add AR5 meshes + material, drop the Nero arm assets that are no longer referenced
asset = root.find("asset")
for blob in assets_new:
    for e in ET.fromstring(f"<a>{blob}</a>"): asset.append(e)
asset.append(ET.fromstring(ar5.MATS))
used_mesh = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}; used_mat = {g.get("material") for g in root.iter("geom") if g.get("material")}
for e in list(asset):
    n = e.get("name", "")
    if e.tag == "mesh" and n not in used_mesh and n.startswith("nero_"): asset.remove(e)
    elif e.tag == "material" and n not in used_mat and (n.startswith("m_nero_") or n == "nero_white"): asset.remove(e)
used_tex = {e.get("texture") for e in asset if e.tag == "material" and e.get("texture")}
for e in list(asset):
    if e.tag == "texture" and e.get("name", "").startswith("t_nero_") and e.get("name") not in used_tex: asset.remove(e)

# ---- 4. contacts: keep the existing excludes, add the AR5 ones (deduplicated)
con = root.find("contact"); have = {(e.get("body1"), e.get("body2")) for e in con}
for blob in contacts_new:
    for e in ET.fromstring(f"<a>{blob}</a>"):
        if (e.get("body1"), e.get("body2")) not in have: con.append(e); have.add((e.get("body1"), e.get("body2")))

# ---- 5. actuators: replace the arm position actuators in place (same order)
act = root.find("actuator"); new = {}
for side in ("left", "right"):
    for e in ET.fromstring(f"<a>{acts_new[side]}</a>"): new[e.get("name")] = e
for i, e in enumerate(list(act)):
    if e.get("name") in new: act.remove(e); act.insert(i, new[e.get("name")])

# ---- 6. keyframe placeholder, compile, IK home pose
kf = root.find("keyframe"); key0 = kf.find("key"); old_qpos = np.array([float(x) for x in key0.get("qpos").split()])
old_ctrl = np.array([float(x) for x in key0.get("ctrl").split()]); root.remove(kf)
root.set("model", "umi_table_robot_rokae_ar5")
xml = ET.tostring(root, encoding="unicode"); open(out, "w").write(xml)
m = mujoco.MjModel.from_xml_path(out); assert m.nq == len(old_qpos) and m.nu == len(old_ctrl), (m.nq, m.nu)
q0 = old_qpos.copy()
def ik(side, p_t, R_t, seeds=60):
    dd = mujoco.MjData(m); sid = m.site(f"{side}_tcp").id
    ja = [m.joint(f"{side}_joint{k}").id for k in range(1, 8)]; qa = [m.jnt_qposadr[j] for j in ja]; da = [m.jnt_dofadr[j] for j in ja]
    lo, hi = m.jnt_range[ja, 0] + 0.03, m.jnt_range[ja, 1] - 0.03; rng = np.random.default_rng(0); best = None
    elbow = m.body(f"{side}_link4").id; sh = m.body(f"{side}_link2").id
    out_dir = np.array([-1.0, 0, 0]) if side == "left" else np.array([1.0, 0, 0])          # world: robot faces +Y, left = -X
    for s in range(seeds):
        q = rng.uniform(lo, hi)
        for it in range(400):
            dd.qpos[:] = q0; dd.qpos[qa] = q; mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd)
            Rc = dd.site_xmat[sid].reshape(3, 3); ep = p_t - dd.site_xpos[sid]
            qe = np.zeros(4); mujoco.mju_mat2Quat(qe, (R_t @ Rc.T).ravel()); eo = np.zeros(3); mujoco.mju_quat2Vel(eo, qe, 1.0)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(eo) < 2e-3: break
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, jp, jr, sid)
            J = np.vstack([jp[:, da], 0.3 * jr[:, da]]); e = np.concatenate([ep, 0.3 * eo])
            q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), -0.2, 0.2), lo, hi)
        err = float(np.linalg.norm(ep) + 0.1 * np.linalg.norm(eo))
        if err > 0.003: continue
        mujoco.mj_collision(m, dd)
        ncol = sum(1 for c in dd.contact[:dd.ncon] if c.dist < 0 and (side in m.body(m.geom_bodyid[c.geom1]).name or side in m.body(m.geom_bodyid[c.geom2]).name))
        rel = dd.xpos[elbow] - dd.xpos[sh]; margin = float(np.min(np.minimum(q - lo, hi - q)))
        cost = 10 * ncol - float(rel @ out_dir) + a.elbow_low * float(rel[2]) - 0.5 * min(margin, 0.3)   # elbow out and low, away from limits
        if best is None or cost < best[0]: best = (cost, q.copy(), err, ncol)
    return best
HOME = {}
for side in ("left", "right"):
    b = ik(side, *REF[side])
    if b is None: sys.exit(f"home IK failed for {side}")
    print(f"home IK {side}: residual {b[2]:.4f}, contacts {b[3]}, q(deg) {np.degrees(b[1]).round(1).tolist()}")
    for k in range(7): q0[m.jnt_qposadr[m.joint(f"{side}_joint{k + 1}").id]] = b[1][k]
    HOME[side] = b[1].tolist()
# kv: critical damping from the joint-space inertia at the home pose (diagonal, incl. armature)
dd = mujoco.MjData(m); dd.qpos[:] = q0; mujoco.mj_forward(m, dd); Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, dd, Mf)
KV = {}
for side in ("left", "right"):
    KV[side] = []
    for k in range(7):
        dof = m.jnt_dofadr[m.joint(f"{side}_joint{k + 1}").id]; kv = 2 * math.sqrt(ar5.SIM["kp"][k] * Mf[dof, dof]); KV[side].append(kv)
# symmetric gains for both arms (mean of the two sides), written back into the XML
kvs = [(KV["left"][k] + KV["right"][k]) / 2 for k in range(7)]
ctrl = old_ctrl.copy()
for i in range(m.nu):
    n = m.actuator(i).name
    if re.fullmatch(r"(left|right)_joint\d", n):
        side, k = n.split("_joint"); k = int(k)
        ctrl[i] = HOME[side][k - 1]
for side in ("left", "right"):
    for k in range(7):
        xml = re.sub(rf'(<position name="{side}_joint{k + 1}" [^>]*kv=")[^"]*"', rf'\g<1>{kvs[k]:.4g}"', xml)
key = f'<keyframe><key name="home" qpos="{" ".join("%.6f" % v for v in q0)}" ctrl="{" ".join("%.6f" % v for v in ctrl)}"/></keyframe>'
xml = xml.replace("</mujoco>", key + "</mujoco>"); open(out, "w").write(xml)
m = mujoco.MjModel.from_xml_path(out); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
for side in ("left", "right"):
    print(f"{side} tcp: AR5 {d.site_xpos[m.site(side + '_tcp').id].round(4)}  Nero ref {REF[side][0].round(4)}"
          f"  shoulder(j2) {d.xpos[m.body(side + '_link2').id].round(3)}")
meta = dict(source_scene=src, variant=a.variant, limits=a.limits, model={s: INFO[s]["model"] for s in INFO},
            joint_range=INFO["left"]["range"], effort=INFO["left"]["effort"], velocity_limit=INFO["left"]["velocity"],
            urdf_range=INFO["left"]["urdf_range"], datasheet_range_deg=ar5.DATASHEET["range_deg"], kp=ar5.SIM["kp"], kv=kvs,
            armature=ar5.SIM["armature"], damping=ar5.SIM["damping"], frictionloss=ar5.SIM["frictionloss"],
            home=HOME, nq=m.nq, nu=m.nu, actuators=[m.actuator(i).name for i in range(m.nu)],
            note="gravcomp=1 on arm bodies with actuatorgravcomp: compensation counts against the joint torque limits")
json.dump(meta, open(out.replace(".xml", ".json"), "w"), indent=1)
print("wrote", out, "| nq", m.nq, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom)
# fixed-base variant (base + lift welded at the home pose): <out>_fixed.xml
import subprocess
subprocess.run([sys.executable, os.path.join(H, "make_fixed_base.py"), out, out.replace(".xml", "_fixed.xml")], check=True)
