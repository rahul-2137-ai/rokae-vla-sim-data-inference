"""One camera mount per gripper: put the wrist cameras on a simple camera mount on the back of the YUBI gripper (like the
real robot: a small camera on a short bracket on the gripper body, looking down the fingers) and remove the unused
camera mount that the YUBI mesh carried on the front of the gripper (a plate on a short stem, meshes yubi_base_0/2
beyond y = 0.034, with a small camera body on it, mesh yubi_base_3; the sim never used it, its camera was a box
floating about 5 cm off the palm on the other side).

  python wrist_cam_mount.py scene.xml [scene2.xml ...]     # patches the files in place (safe to run again)

In each <side>_flange body (flange frame: z towards the fingertips, the jaws close along x, -y = back of the gripper,
the DYNAMIXEL side):
  base plate   : bolted flat on the back face of the gripper base (face at y = -0.047)
  standoff     : short block from the plate to the camera housing
  housing      : camera body aligned with the camera, lens ring at its front
  camera       : <side>_wrist_cam at the front of the housing, same tilt and fovy as the old floating camera (26 deg
                 towards the gripper axis, fovy 108 = UMI GoPro fisheye); only its position moves: 8.8 cm -> 7 cm
                 behind the gripper axis.
Front mount removal: the yubi_base_0 / yubi_base_2 mesh assets are pointed at trimmed copies (src/meshes/*_trim.obj,
written on first use: vertices beyond y = CUT pulled back to the cut plane, which also caps the cut), the yubi_base_3
visual is dropped, collider hulls entirely beyond the cut are dropped and hulls crossing it are clipped to it.
Every earlier camera housing / mount primitive and its <side>_flange_cam<i> collider is removed; unused mesh and
material assets are dropped. Colliders (class col, <side>_flange_cam<i>, as build_phys.py names them) follow the mount
parts in files that had the old camera-box collider; the visuals in files that had the old camera-box visual."""
import os, sys, numpy as np, xml.etree.ElementTree as ET
H = os.path.dirname(os.path.abspath(__file__)); TRIM_DIR = os.path.join(H, "src", "meshes")
# camera pose in the flange frame (same xyaxes as the old floating camera)
CAM_POS = np.array([0.0, -0.070, 0.050])
CAM_X = np.array([1.0, 0.0, 0.0]); CAM_Y = np.array([0.0, -0.89934, 0.43725]); CAM_Z = np.cross(CAM_X, CAM_Y)   # looks along -CAM_Z
FOVY = "108.064"
F = lambda v: " ".join("%.5f" % x for x in v)
XY = F(CAM_X) + " " + F(CAM_Y)
METAL = "0.4 0.01 0.001"
DARK, BLACK = "0.12 0.12 0.13 1", "0.04 0.04 0.045 1"
CUT = 0.034                      # flange-frame y of the cut through the front mount's stem (the gripper body ends at ~0.033)
TRIM_MESHES = ("yubi_base_0", "yubi_base_2")       # carry the front plate; cut
DROP_MESH = "yubi_base_3"                          # the camera body on the plate; dropped
def parts():
    """(name, attributes) of the mount parts; name order = collider index."""
    housing = CAM_POS + 0.007 * CAM_Z; lens = CAM_POS + 0.001 * CAM_Z
    return [("plate", dict(type="box", size="0.022 0.003 0.018", pos="0 -0.050 0.033", rgba=DARK)),
            ("standoff", dict(type="box", size="0.009 0.0105 0.009", pos="0 -0.0625 0.040", rgba=DARK)),
            ("housing", dict(type="box", size="0.015 0.010 0.007", pos=F(housing), xyaxes=XY, rgba=BLACK)),
            ("lens", dict(type="cylinder", size="0.006 0.002", pos=F(lens), zaxis=F(CAM_Z), rgba="0.02 0.02 0.03 1"))]
def trim_obj(src, dst, cut):
    """Copy of the OBJ with every vertex beyond y = cut (OBJ frame = flange frame here; the geom offset is along z) pulled
    back to the cut plane; faces that collapse to zero area are dropped. The plate's end face lands on the cut and caps it."""
    V, lines = [], []
    for ln in open(src):
        p = ln.split()
        if p and p[0] == "v":
            x, y, z = (float(t) for t in p[1:4]); V.append((x, min(y, cut), z)); lines.append(("v", len(V) - 1))
        else: lines.append(("raw", ln))
    V = np.array(V); out = []; dropped = 0
    for kind, val in lines:
        if kind == "v": out.append("v %.5f %.5f %.5f\n" % tuple(V[val])); continue
        p = val.split()
        if p and p[0] == "f":
            idx = [int(t.split("/")[0]) - 1 for t in p[1:4]]; a, b, c = V[idx]
            if np.linalg.norm(np.cross(b - a, c - a)) < 1e-12: dropped += 1; continue
        out.append(val)
    open(dst, "w").write("".join(out)); return dropped
def patch(path):
    tree = ET.parse(path); root = tree.getroot(); n = 0; sdir = os.path.dirname(os.path.abspath(path))
    asset = root.find("asset"); meshes = {e.get("name"): e for e in asset.findall("mesh")} if asset is not None else {}
    for mn in TRIM_MESHES:                                   # 1. trimmed copies of the meshes that carry the front plate
        e = meshes.get(mn)
        if e is None or "_trim" in os.path.basename(e.get("file", "")): continue
        src = os.path.normpath(os.path.join(sdir, e.get("file"))); dst = os.path.join(TRIM_DIR, mn + "_trim.obj")
        if not os.path.exists(dst): os.makedirs(TRIM_DIR, exist_ok=True); trim_obj(src, dst, CUT)
        e.set("file", os.path.relpath(dst, sdir))
    for body in root.iter("body"):
        name = body.get("name") or ""
        if not name.endswith("_flange"): continue
        side = name[:-len("_flange")]
        cam = body.find(f"camera[@name='{side}_wrist_cam']")
        if cam is None: continue
        had_vis = [g for g in body.findall("geom") if g.get("class") == "vis" and g.get("type") in ("box", "cylinder", "capsule", "sphere")]
        had_col = [g for g in body.findall("geom") if (g.get("name") or "").startswith(name + "_cam")]
        for g in had_vis + had_col: body.remove(g)
        for g in body.findall("geom"):                           # 2. front mount: visual and colliders
            mn = g.get("mesh")
            if mn == DROP_MESH: body.remove(g); continue
            if mn in meshes and meshes[mn].get("vertex"):
                V = np.array([float(x) for x in meshes[mn].get("vertex").split()]).reshape(-1, 3)
                if V[:, 1].min() >= CUT: body.remove(g)
                elif V[:, 1].max() > CUT: V[:, 1] = np.minimum(V[:, 1], CUT); meshes[mn].set("vertex", F(np.unique(V.round(5), axis=0).ravel()))
        cam.set("pos", F(CAM_POS)); cam.set("xyaxes", XY); cam.set("fovy", FOVY)
        at = list(body).index(cam) + 1; new = []
        if had_vis or not had_col:          # visual scene: draw the mount
            for pn, a in parts(): new.append(ET.Element("geom", {"class": "vis", **a, "name": f"{side}_wrist_cam_{pn}"}))
        if had_col:                         # physics scene: collide with it too
            for i, (pn, a) in enumerate(parts()):
                a = dict(a); a.pop("rgba")
                new.append(ET.Element("geom", {"class": "col", **a, "name": f"{name}_cam{i}", "friction": METAL}))
        for i, e in enumerate(new): body.insert(at + i, e)
        n += 1
    if asset is not None:                   # 3. drop mesh / material assets nothing references any more
        used_mesh = {g.get("mesh") for g in root.iter("geom")}; used_mat = {g.get("material") for g in root.iter("geom")}
        for e in list(asset):
            if e.tag == "mesh" and e.get("name") not in used_mesh and (e.get("name") == DROP_MESH or e.get("name", "").startswith("colh_")): asset.remove(e)
            if e.tag == "material" and e.get("name") == "m_" + DROP_MESH and e.get("name") not in used_mat: asset.remove(e)
    tree.write(path); return n
if __name__ == "__main__":
    for p in sys.argv[1:]: print(p, "flanges patched:", patch(p))
