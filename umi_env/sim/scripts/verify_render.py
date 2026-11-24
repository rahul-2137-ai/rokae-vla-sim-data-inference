"""Step the composed scene for 2 s, check that everything rests, render the check PNGs, write the viewer pose file.
  MUJOCO_GL=egl python verify_render.py <bake_dir>
-> <bake_dir>/renders/{umi_head_cam,ext34,ext_side,table_top,left_wrist_cam,right_wrist_cam,head_cam}.png (+ *_t0.png
   for the first two, before stepping), <bake_dir>/episode.json (settled poses, one frame, for the web viewer),
   <bake_dir>/verify.json. Exit code 1 if a check fails."""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco
from PIL import Image
bake = os.path.abspath(sys.argv[1]); out = os.path.join(bake, "renders"); os.makedirs(out, exist_ok=True)
SECONDS = float(os.environ.get("VERIFY_SECONDS", 2.0))
m = mujoco.MjModel.from_xml_path(os.path.join(bake, "scene.xml")); d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
free = [m.jnt_bodyid[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
robot_root = m.body("robot").id
is_robot = lambda b: m.body_rootid[b] == m.body_rootid[robot_root]
R = mujoco.Renderer(m, 1080, 1920)
RH = mujoco.Renderer(m, 2160, 3840)        # pinhole source for the fisheye model (umi_env/scripts/cam_model.py)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
def fish(cam, name):
    import cam_model, cv2
    RH.update_scene(d, camera=cam); pin = cv2.cvtColor(RH.render(), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out, name + "_pin.png"), pin); cv2.imwrite(os.path.join(out, name + "_fish.jpg"), cam_model.fisheye(pin), [cv2.IMWRITE_JPEG_QUALITY, 93])
def shot(cam, name):
    R.update_scene(d, camera=cam); Image.fromarray(R.render()).save(os.path.join(out, name + ".png"))
    return name + ".png"

def contacts():
    res = []
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        res.append((m.body(b1).name, m.body(b2).name, m.geom(c.geom1).name, m.geom(c.geom2).name, float(c.dist)))
    return res

problems = []
c0 = contacts()
pen0 = [c for c in c0 if c[4] < -0.004]
for c in pen0: problems.append("initial penetration %.1f mm: %s/%s (%s , %s)" % (-1000 * c[4], c[0], c[1], c[2], c[3]))
rob0 = sorted({(c[0], c[1]) for c in c0 if is_robot(m.body(c[0]).id) != is_robot(m.body(c[1]).id)})
for a, b in rob0: problems.append("robot touches the scene at t=0: %s <-> %s" % (a, b))
p0 = {m.body(b).name: d.xpos[b].copy() for b in free}; q0 = {m.body(b).name: d.xquat[b].copy() for b in free}
shot("umi_head_cam", "umi_head_cam_t0"); shot("ext34", "ext34_t0")
n = int(round(SECONDS / m.opt.timestep)); vmax = wmax = 0.0
fdof = [m.jnt_dofadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
for i in range(n):
    mujoco.mj_step(m, d)
    if i > n - 100:
        for a in fdof: vmax = max(vmax, float(np.linalg.norm(d.qvel[a:a + 3]))); wmax = max(wmax, float(np.linalg.norm(d.qvel[a + 3:a + 6])))
rep = {"seconds": SECONDS, "objects": {}}
for b in free:
    nm = m.body(b).name; dp = d.xpos[b] - p0[nm]
    dq = np.zeros(4); mujoco.mju_mulQuat(dq, d.xquat[b], q0[nm] * np.array([1, -1, -1, -1])); ang = 2 * np.degrees(np.arccos(min(1.0, abs(dq[0]))))
    rep["objects"][nm] = {"start": p0[nm].round(4).tolist(), "end": d.xpos[b].round(4).tolist(), "moved_mm": round(float(np.linalg.norm(dp)) * 1000, 2),
                          "dz_mm": round(float(dp[2]) * 1000, 2), "rot_deg": round(float(ang), 2)}
    if np.linalg.norm(dp) > 0.01 or ang > 3: problems.append("%s moved %.1f mm / %.1f deg while settling" % (nm, 1000 * np.linalg.norm(dp), ang))
    if dp[2] < -0.01: problems.append("%s dropped %.1f mm (fell through its support?)" % (nm, -1000 * dp[2]))
rep["max_speed_last_0.2s"] = {"lin_m_s": round(vmax, 5), "ang_rad_s": round(wmax, 5)}
if vmax > 0.005 or wmax > 0.05: problems.append("objects still moving after %.1f s (%.4f m/s, %.3f rad/s)" % (SECONDS, vmax, wmax))
rob1 = sorted({(c[0], c[1]) for c in contacts() if is_robot(m.body(c[0]).id) != is_robot(m.body(c[1]).id)})
for a, b in rob1:
    if (a, b) not in rob0: problems.append("robot touches the scene after settling: %s <-> %s" % (a, b))
rep["robot"] = {j: round(float(d.qpos[m.jnt_qposadr[m.joint(j).id]]), 4) for j in ("base_x", "base_y", "base_yaw", "lift")}
rep["gripper_tcp_z"] = {s: round(float(d.xpos[m.body(f"{s}_link7").id][2]), 3) for s in ("left", "right")}
imgs = [shot(c, c) for c in ("umi_head_cam", "ext34", "ext_side", "table_top", "left_wrist_cam", "right_wrist_cam", "head_cam", "ext_wide")]
for c_ in ("umi_head_cam", "left_wrist_cam", "right_wrist_cam"): fish(c_, c_)
for f in imgs:                                             # black / missing-texture check
    a = np.asarray(Image.open(os.path.join(out, f)).convert("L"), float)
    rep.setdefault("image_mean_std", {})[f] = [round(a.mean(), 1), round(a.std(), 1)]
    if a.mean() < 12 or a.std() < 6: problems.append("%s looks blank (mean %.1f, std %.1f)" % (f, a.mean(), a.std()))
rep["problems"] = problems
json.dump(rep, open(os.path.join(bake, "verify.json"), "w"), indent=1)

# pose file for the web viewer (same format as the factory viewer's episode.json; one settled frame).
# Robot bodies: MuJoCo body poses. Dynamic objects: the viewer moves glTF nodes whose rest frame is (bbox centre,
# identity), not the MuJoCo body frame, so convert with the rest offsets saved by make_mjcf_umi.py.
fr = json.load(open(os.path.join(bake, "mjcf", "dyn_frames.json")))
def mat(q):
    r = np.zeros(9); mujoco.mju_quat2Mat(r, np.array(q, float)); return r.reshape(3, 3)
bodies, frame = [], []
for b in range(1, m.nbody):
    nm = m.body(b).name
    if is_robot(b):
        p, q = d.xpos[b], d.xquat[b]
    elif nm in fr:
        Rb, R0 = mat(d.xquat[b]), mat(fr[nm]["body_quat"]); Rn = Rb @ R0.T
        p = d.xpos[b] + Rn @ (np.array(fr[nm]["node_pos"]) - np.array(fr[nm]["body_pos"]))
        q = np.zeros(4); mujoco.mju_mat2Quat(q, Rn.ravel()); nm = fr[nm]["node"]
    else: continue
    bodies.append(nm); frame += [round(float(v), 5) for v in (*p, *q)]
json.dump({"fps": 30, "bodies": bodies, "frames": [frame]}, open(os.path.join(bake, "episode.json"), "w"))
print(json.dumps(rep, indent=1))
print("VERIFY", "FAILED" if problems else "OK", "| renders in", out)
sys.exit(1 if problems else 0)
