"""List the robot's visual geoms (mesh file, body, local frame, colour) for the Blender renderer -> robot_visuals.json"""
import mujoco, json, re, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
xml = open(os.path.join(H, "scene.xml")).read()
files = dict(re.findall(r'<mesh name="([^"]+)" file="([^"]+)"', xml))
m = mujoco.MjModel.from_xml_path(os.path.join(H, "scene.xml"))
root = m.body("robot").id; out = []
for g in range(m.ngeom):
    b = m.geom_bodyid[g]
    if m.body_rootid[b] != root or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2: continue
    mid = m.geom_dataid[g]; name = m.mesh(mid).name
    Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); Rg = Rg.reshape(3, 3)
    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, m.mesh_quat[mid]); Rm = Rm.reshape(3, 3)
    Rf = Rg @ Rm.T; pf = m.geom_pos[g] - Rf @ m.mesh_pos[mid]          # undo MuJoCo's mesh re-centring
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rf.ravel())
    rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
    tex = None
    if m.geom_matid[g] >= 0:
        tid = m.mat_texid[m.geom_matid[g]][1] if m.mat_texid.ndim > 1 else m.mat_texid[m.geom_matid[g]]
        if tid >= 0: tex = files.get(name)
    out.append({"body": m.body(b).name, "mesh": name, "file": os.path.normpath(os.path.join(H, files[name])), "pos": pf.round(6).tolist(), "quat": q.round(6).tolist(), "rgba": [round(float(c), 4) for c in rgba]})
json.dump(out, open(os.path.join(H, "robot_visuals.json"), "w"), indent=0)
print("visual geoms", len(out), "bodies", len({o["body"] for o in out}))
