"""Physics rebuild of the shoe-packaging scene (ROKAE AR5 version).

Reads  ../robot_rokae/build/scene_rokae.xml   (never modified)
Writes build/scene.xml + build/mjcf/*.obj + build/build_report.json

What changes (see README.md):
  1. box flaps become hinged bodies with colliders and a crease spring
  2. gripper (jaws, palm, wrist camera), torso and head camera get colliders fitted to the visual meshes
  3. shoes get a finer, oriented hollow collider fitted to the visual mesh (walls follow the outline and the collar height)
  4. contact / solver settings live in the MJCF (stiffer contacts, elliptic cone, noslip), per-material friction
Run:  python build_phys.py [--dt 0.002] [--solref 0.004]
"""
import os, sys, json, argparse, copy, re
import xml.etree.ElementTree as ET
import numpy as np, mujoco
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.join(HERE, "..", "robot_rokae", "build", "scene_rokae.xml"))
ap.add_argument("--out", default=os.path.join(HERE, "build"))
ap.add_argument("--dt", type=float, default=0.002)
ap.add_argument("--solref", type=float, default=0.004)
ap.add_argument("--shoe-slices", type=int, default=12)
ap.add_argument("--shoe-solid", default="hull", choices=["hull", "box"], help="sole and closed forefoot as per-slice convex hulls (follows the outline) or as boxes")
ap.add_argument("--box-walls", default="hinge", choices=["hinge", "rigid"], help="cardboard walls bend about their bottom crease, or rigid box")
ap.add_argument("--collar", default="spring", choices=["spring", "rigid"], help="collar walls and heel counter on short springs (they give a few mm under the fingers) or rigid")
ap.add_argument("--jaw-shut", type=float, default=0.08, help="rad past the stock closed stop; 0.08 = pad tips just touch. ASSUMPTION until the real stroke is known")
ap.add_argument("--grip-torque", type=float, default=2.5, help="jaw actuator torque limit, N.m. The YUBI BOM lists one DYNAMIXEL XM430-W350-R (stall about 4.1 N.m at 12 V) driving both jaws through two 30-tooth gears; 2.5 = about 60% of stall")
A = ap.parse_args()
os.makedirs(os.path.join(A.out, "mjcf"), exist_ok=True)
SRC = os.path.abspath(A.src); SRC_DIR = os.path.dirname(SRC)

# ---------------------------------------------------------------- assumed physical parameters (not measured, see README)
FLAP = dict(areal_density=0.60, stiffness=0.08, damping=0.004, frictionloss=0.008, armature=2e-5)   # kg/m2, N.m/rad, N.m.s/rad, N.m
FRICTION = dict(cardboard="0.45 0.01 0.001", shoe_sole="0.7 0.01 0.001", shoe_upper="0.5 0.01 0.001", pad="0.9 0.05 0.001", metal="0.4 0.01 0.001")      # reference tables: rubber on cardboard 0.5-0.8, cardboard 0.43, leather 0.3-0.6
SOLIMP = "0.95 0.99 0.001 0.5 2"
SOFT = dict(cardboard=("0.004 1", "0.95 0.99 0.001 0.5 2"), shoe_upper=("0.008 1", "0.9 0.97 0.002 0.5 2"), pad=("0.006 1", "0.93 0.98 0.001 0.5 2"))     # padded collar and rubber pads give a little (assumed)
WALL = dict(stiffness=20.0, damping=0.25, armature=2e-3, travel=0.2)      # box wall bending about its bottom crease: about 5 mm at the rim for 5 N (assumed)
TONGUE = dict(stiffness=700.0, damping=6.0, armature=0.02, travel=0.018)       # N/m, N.s/m, kg, m: tongue and lace area sinks about 14 mm under 10 N (assumed)
TONGUE_OF = {}
COLLAR = dict(stiffness=3000.0, damping=12.0, armature=0.02, travel=0.006)      # N/m, N.s/m, kg, m: about 5 mm give at 15 N (assumed)
BOARD = 0.60; SHOE_REF = (0.25, 0.268)                           # kg/m2 of box board; a 25.8 cm sneaker weighs about 0.30 kg (assumed), mass scales with length cubed
REPORT = {"params": {"flap": FLAP, "friction": FRICTION, "dt": A.dt, "solref": A.solref, "solimp": SOLIMP}, "flaps": [], "shoes": {}, "robot": {}}

F = lambda a, n=5: " ".join(("%." + str(n) + "f") % x for x in np.atleast_1d(a))
# ---------------------------------------------------------------- extra shape / size variants (scaled copies of the baked objects)
# (new id, base body, scale x y z). Shoes: x = length, y = width, z = height. They share the base object's texture.
EXTRA_SHOES = [("v4", "", (0.94, 0.93, 0.95)), ("v5", "_v3", (1.06, 1.04, 1.08)), ("v6", "_v2", (1.00, 1.08, 0.92)), ("v7", "_v1", (0.93, 0.95, 1.10))]
EXTRA_BOXES = [("umi_box_v4", "umi_box_v2", (1.07, 1.00, 1.00)), ("umi_box_v5", "umi_box_v3", (0.97, 1.05, 1.15)), ("umi_box_v6", "umi_box_v2", (0.95, 0.97, 0.90))]
m_orig = mujoco.MjModel.from_xml_path(SRC)                          # for the home keyframe
tree = ET.parse(SRC); root = tree.getroot(); asset = root.find("asset"); wbody = root.find("worldbody"); EXTRA = {"shoes": [], "boxes": []}; SOLE_OF = {}
_named = {b.get("name"): b for b in root.iter("body") if b.get("name")}
def _dup(base, new, sc, slot):
    b0 = _named[base]; b1 = copy.deepcopy(b0); b1.set("name", new); p0 = [float(x) for x in b0.get("pos").split()]; b1.set("pos", F([40.0 + 2.0 * slot, p0[1], p0[2]], 4))
    for g in b1.findall("geom"):
        if g.get("type") == "mesh":
            me = next(x for x in asset.findall("mesh") if x.get("name") == g.get("mesh")); mn = "dyn_" + new
            if not any(x.get("name") == mn for x in asset.findall("mesh")): ET.SubElement(asset, "mesh", name=mn, file=me.get("file"), scale=F(sc, 4))
            g.set("mesh", mn)
        else:
            if g.get("name"): g.set("name", g.get("name").replace(base, new))
            gp = np.array([float(x) for x in g.get("pos", "0 0 0").split()]) * sc; gs = np.array([float(x) for x in g.get("size").split()]); gs = np.where(gs < 0.002, gs, gs * sc)
            g.set("pos", F(gp, 4)); g.set("size", F(gs, 4))
    wbody.append(b1); ET.SubElement(wbody, "geom", name="park_" + new, type="box", pos=F([40.0 + 2.0 * slot, p0[1], p0[2] - 0.011], 3), size="0.45 0.45 0.01", group="3", rgba="0.3 0.3 0.3 0.3")
    return b1
_slot = 0
for vid, bsuf, sc in EXTRA_SHOES:
    for side, dx in (("L", -0.08), ("R", 0.08)):
        nb = _dup("umi_sneaker_%s%s" % (side, bsuf), "umi_sneaker_%s_%s" % (side, vid), np.array(sc), _slot); SOLE_OF["umi_sneaker_%s_%s" % (side, vid)] = 0.031 * sc[2]
        nb.set("pos", F([40.0 + 2.0 * _slot + dx, -0.1, 0.745], 4))
    EXTRA["shoes"].append(dict(id=vid, base="v" + (bsuf[2:] or "0"), scale=list(sc))); _slot += 1
for new, base, sc in EXTRA_BOXES: _dup(base, new, np.array(sc), _slot); EXTRA["boxes"].append(dict(name=new, base=base, scale=list(sc))); _slot += 1
_kf = root.find("keyframe"); KEYS = [k.get("name") for k in _kf.findall("key")] if _kf is not None else []
if _kf is not None: root.remove(_kf)
_aug = os.path.join(SRC_DIR, "_aug_tmp.xml"); tree.write(_aug); m0 = mujoco.MjModel.from_xml_path(_aug); d0 = mujoco.MjData(m0); os.remove(_aug)
OB, OG, OM = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_MESH
def q2R(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)
def R2q(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return q
def vis_meshes(bname):
    """visual mesh vertices of a body, in the body frame: [(mesh name, verts, faces)]"""
    b = mujoco.mj_name2id(m0, OB, bname); out = []
    for g in range(m0.ngeom):
        if m0.geom_bodyid[g] == b and m0.geom_type[g] == 7 and not m0.geom_contype[g]:
            mid = m0.geom_dataid[g]; v = m0.mesh_vert[m0.mesh_vertadr[mid]:m0.mesh_vertadr[mid] + m0.mesh_vertnum[mid]]
            f = m0.mesh_face[m0.mesh_faceadr[mid]:m0.mesh_faceadr[mid] + m0.mesh_facenum[mid]]
            out.append((mujoco.mj_id2name(m0, OM, mid), v @ q2R(m0.geom_quat[g]).T + m0.geom_pos[g], f.copy()))
    return out

bodies = {b.get("name"): b for b in root.iter("body") if b.get("name")}

# ---------------------------------------------------------------- 0. solver and contact defaults
for el in root.iter():                                            # asset paths were relative to the source folder
    if el.get("file"): el.set("file", os.path.relpath(os.path.normpath(os.path.join(SRC_DIR, el.get("file"))), A.out))
opt = root.find("option"); opt.set("timestep", str(A.dt)); opt.set("integrator", "implicitfast"); opt.set("cone", "elliptic"); opt.set("impratio", "10")
opt.set("noslip_iterations", "4"); opt.set("iterations", "60"); opt.set("ls_iterations", "20")
dflt = root.find("default"); g0 = dflt.find("geom"); g0.set("solref", "%g 1" % A.solref); g0.set("solimp", SOLIMP)
for g in root.iter("geom"):                                        # room / props / table keep their friction; everything gets the stiffer contact
    if g.get("solref") is not None: g.set("solref", "%g 1" % A.solref)

MESH_N = [0]
def hull_pts(P, grid=0.0015, cap=48):
    P = np.unique(np.round(P / 1e-5).astype(np.int64), axis=0) * 1e-5
    if len(P) < 4: return None
    try: h = ConvexHull(P)
    except Exception: return None
    H = P[h.vertices]
    while len(H) > cap:                                           # thin out: snap outwards-safe (re-hull of a coarser set, then pushed back onto the true hull extent)
        Q = np.unique(np.round(H / grid), axis=0) * grid; H2 = Q[ConvexHull(Q).vertices] if len(Q) >= 4 else Q
        if len(H2) >= len(H): break
        H = H2; grid *= 1.4
    return H
def slab_hulls(V, n=None, target=0.03):
    ext = np.ptp(V, 0); axis = int(np.argmax(ext)); n = n or int(np.clip(round(ext[axis] / target), 1, 5)); edges = np.linspace(V[:, axis].min(), V[:, axis].max(), n + 1); out = []
    for i in range(n):
        pad = 0.0015; S = V[(V[:, axis] >= edges[i] - pad) & (V[:, axis] <= edges[i + 1] + pad)]; S = S.copy(); S[:, axis] = np.clip(S[:, axis], edges[i], edges[i + 1])
        H = hull_pts(S) if len(S) >= 4 else None
        if H is not None and len(H) >= 4: out.append(H)
    return out
def add_hull(body, H, name, friction, extra=None):
    MESH_N[0] += 1; mn = "colh_%s" % name; ET.SubElement(asset, "mesh", name=mn, vertex=F(H.ravel(), 5))
    at = dict(name=name, type="mesh", mesh=mn, group="3", contype="1", conaffinity="1", density="0", rgba="0.9 0.4 0.1 0.4", friction=friction)
    at.update(extra or {}); return ET.SubElement(body, "geom", at)
# ---------------------------------------------------------------- 1. hinged box flaps
def read_soup(path):
    V, VT, Fc = [], [], []
    for ln in open(path):
        p = ln.split()
        if not p: continue
        if p[0] == "v": V.append([float(x) for x in p[1:4]])
        elif p[0] == "vt": VT.append([float(x) for x in p[1:3]])
        elif p[0] == "f": Fc.append([[int(t) if t else 0 for t in (c.split("/") + ["", ""])[:2]] for c in p[1:4]])
    return np.array(V), np.array(VT), np.array(Fc)
def write_soup(path, V, VT, Fc, shift):
    used_v = np.unique(Fc[:, :, 0]); mv = {o: i + 1 for i, o in enumerate(used_v)}; used_t = np.unique(Fc[:, :, 1]); mt = {o: i + 1 for i, o in enumerate(used_t)}
    with open(path, "w") as f:
        for o in used_v: f.write("v %.5f %.5f %.5f\n" % tuple(V[o - 1] - shift))
        for o in used_t: f.write("vt %.5f %.5f\n" % tuple(VT[o - 1]))
        for tri in Fc: f.write("f " + " ".join("%d/%d" % (mv[c[0]], mt[c[1]]) for c in tri) + "\n")
def components(V, Fc):
    key = {}; ids = np.array([key.setdefault(tuple(np.round(v, 4)), len(key)) for v in V]); par = list(range(len(key)))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for tri in Fc:
        a, b, c = (find(ids[t[0] - 1]) for t in tri); par[b] = a; par[find(c)] = a
    return np.array([find(ids[tri[0][0] - 1]) for tri in Fc])

for bname in [n for n in bodies if "box" in n]:
    body = bodies[bname]; vg = next((g for g in body.findall("geom") if g.get("type") == "mesh"), None)
    if vg is None: continue
    me = next(x for x in asset.findall("mesh") if x.get("name") == vg.get("mesh")); path = os.path.normpath(os.path.join(SRC_DIR, me.get("file"))) if not os.path.isabs(me.get("file")) else me.get("file")
    path = os.path.normpath(os.path.join(A.out, me.get("file")))
    V, VT, Fc = read_soup(path); lab = components(V, Fc); labs, counts = np.unique(lab, return_counts=True)
    for g in body.findall("geom"):
        if g.get("type") == "box":
            sz = sorted(float(x) for x in g.get("size").split()); g.set("friction", FRICTION["cardboard"]); g.set("mass", "%.4f" % (4 * sz[1] * sz[2] * BOARD)); g.set("solref", SOFT["cardboard"][0]); g.set("solimp", SOFT["cardboard"][1])
    # MuJoCo's box-box routine can, rarely, report a huge bogus overlap for a thin plate resting on a big box (seen: 0.6 m between the box
    # floor and the table after 16 s at rest, which launched the box). The floor plate is therefore a convex mesh (general convex routine)
    # and the walls end 1 mm above the table, so that no box-box pair is in resting contact.
    for g in [g for g in body.findall("geom") if g.get("type") == "box" and g.get("name", "").endswith("_w0")]:
        gp = np.array([float(x) for x in g.get("pos").split()]); gs = np.array([float(x) for x in g.get("size").split()]); C = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * gs + gp
        body.remove(g); add_hull(body, C, g.get("name"), g.get("friction"), dict(mass=g.get("mass"), rgba="0.2 0.8 1 0.3", solref=g.get("solref"), solimp=g.get("solimp"))).attrib.pop("density")
    for g in [g for g in body.findall("geom") if g.get("type") == "box" and g.get("name", "").split("_w")[-1] in ("1", "2", "3", "4")]:
        gp = [float(x) for x in g.get("pos").split()]; gs = [float(x) for x in g.get("size").split()]; gp[2] += 0.0005; gs[2] -= 0.0005; g.set("pos", F(gp)); g.set("size", F(gs))
    walls = {}; wex = []                                           # cardboard walls bend: each wall is hinged along its bottom edge on a stiff spring
    for g in [g for g in body.findall("geom") if A.box_walls == "hinge" and g.get("type") == "box" and g.get("name", "").split("_w")[-1] in ("1", "2", "3", "4")]:
        gp = np.array([float(x) for x in g.get("pos").split()]); gs = np.array([float(x) for x in g.get("size").split()]); ax_ = [1, 0, 0] if gs[0] > gs[1] else [0, 1, 0]
        wb = ET.SubElement(body, "body", name="%s_wall%s" % (bname, g.get("name")[-1]), pos=F([gp[0], gp[1], gp[2] - gs[2]]))
        ET.SubElement(wb, "joint", name=wb.get("name"), type="hinge", axis=F(ax_, 0), range="%g %g" % (-WALL["travel"], WALL["travel"]), solreflimit="0.004 1", solimplimit="0.95 0.99 0.001", stiffness=str(WALL["stiffness"]), damping=str(WALL["damping"]), armature=str(WALL["armature"]))
        body.remove(g); g.set("pos", F([0, 0, gs[2]])); wb.append(g); walls[wb.get("name")] = (wb, np.array([gp[0], gp[1], gp[2] - gs[2]])); wex.append(wb.get("name"))
    ctx = root.find("contact")
    for i in range(len(wex)):
        for j in range(i + 1, len(wex)): ET.SubElement(ctx, "exclude", body1=wex[i], body2=wex[j])
    if len(labs) < 2: continue
    main = labs[np.argmax(counts)]; Pm = V[np.unique(Fc[lab == main][:, :, 0]) - 1]; hx, hy, ztop = np.abs(Pm[:, 0]).max(), np.abs(Pm[:, 1]).max(), Pm[:, 2].max()
    newfile = os.path.join(A.out, "mjcf", "%s_body.obj" % bname); write_soup(newfile, V, VT, Fc[lab == main], np.zeros(3)); me.set("file", os.path.relpath(newfile, A.out))
    for k, lb in enumerate([l for l in labs if l != main]):
        Ff = Fc[lab == lb]; P = V[np.unique(Ff[:, :, 0]) - 1]; c = (P.max(0) + P.min(0)) / 2; _, _, vt = np.linalg.svd(P - P.mean(0), full_matrices=False); n = vt[2]
        if abs(c[0]) / hx > abs(c[1]) / hy: ax = np.array([0, 1.0, 0]); rim = np.array([np.sign(c[0]) * hx, 0, ztop]); out_dir = np.array([np.sign(c[0]), 0, 0])
        else: ax = np.array([1.0, 0, 0]); rim = np.array([0, np.sign(c[1]) * hy, ztop]); out_dir = np.array([0, np.sign(c[1]), 0])
        n = n - ax * (n @ ax); n /= np.linalg.norm(n); e = np.cross(n, ax); pe = (P - c) @ e; pa = (P - c) @ ax; pn = (P - c) @ n
        ends = [c + e * pe.min(), c + e * pe.max()]; dist = [np.linalg.norm((p - rim) - ax * ((p - rim) @ ax)) for p in ends]; hinge = ends[int(np.argmin(dist))]
        if (c - hinge) @ e < 0: e = -e; n = -n                      # e points from the hinge to the flap tip
        ctr = c - hinge; half = np.array([np.ptp(pa) / 2 - 0.002, np.ptp(pe) / 2 - 0.0015, max(np.ptp(pn) / 2, 0.0015)]); ctr = ctr - e * 0.0  # shrunk a little: neighbours do not jam
        low = (hinge + ctr + e * half[1])[2] - abs(np.cross(ax, e)[2]) * half[2]             # lowest point of the tip edge, box frame (z = 0 is the table)
        if e[2] < -0.05 and low < 0.003: cut = (0.003 - low) / -e[2]; half[1] -= cut / 2; ctr = ctr - e * cut / 2
        Rg = np.stack([ax, e, np.cross(ax, e)], 1)
        alpha = lambda v: np.arctan2(v @ out_dir, v[2])               # 0 = straight up, +90 deg = flat outwards, 180 = hanging down the wall, -90 = flat over the opening
        a0 = alpha(e); c_, s_ = np.cos(0.01), np.sin(0.01); e2 = e * c_ + np.cross(ax, e) * s_; sgn = 1.0 if (alpha(e2) - a0 + np.pi) % (2 * np.pi) - np.pi > 0 else -1.0
        lo, hi = -np.pi / 2 - a0, np.radians(172) - a0; rng = (lo, hi) if sgn > 0 else (-hi, -lo)
        mass = 4 * half[0] * half[1] * FLAP["areal_density"]; fname = "%s_flap%d" % (bname, k); fobj = os.path.join(A.out, "mjcf", fname + ".obj"); write_soup(fobj, V, VT, Ff, hinge)
        ET.SubElement(asset, "mesh", name="dyn_" + fname, file=os.path.relpath(fobj, A.out))
        wn = max(walls, key=lambda k: float(walls[k][1] @ out_dir)) if walls else None; par_, off_ = (walls[wn][0], walls[wn][1]) if wn else (body, np.zeros(3))      # the flap hangs on its own wall
        fb = ET.SubElement(par_, "body", name=fname, pos=F(hinge - off_))
        for o_ in ([bname] + [k for k in walls if k != wn]) if wn else []: ET.SubElement(ctx, "exclude", body1=fname, body2=o_)
        ET.SubElement(fb, "joint", name=fname, type="hinge", axis=F(ax, 3), range=F(rng, 4), solreflimit="0.004 1", solimplimit="0.95 0.99 0.001", stiffness=str(FLAP["stiffness"]), damping=str(FLAP["damping"]), frictionloss=str(FLAP["frictionloss"]), armature=str(FLAP["armature"]))
        ET.SubElement(fb, "geom", type="mesh", mesh="dyn_" + fname, material=vg.get("material"), group="1", contype="0", conaffinity="0", mass="0")
        ET.SubElement(fb, "geom", name=fname + "_col", type="box", pos=F(ctr), quat=F(R2q(Rg), 6), size=F(half), group="3", mass="%.4f" % mass, friction=FRICTION["cardboard"], rgba="0.2 0.8 1 0.3", solref=SOFT["cardboard"][0], solimp=SOFT["cardboard"][1])
        REPORT["flaps"].append(dict(name=fname, sign=sgn, hinge=hinge.round(4).tolist(), axis=ax.tolist(), rest_angle_deg=round(float(np.degrees(a0)), 1), range_deg=np.degrees(rng).round(1).tolist(), size_mm=(half * 2000).round(1).tolist(), mass_g=round(float(mass) * 1000, 1)))

# ---------------------------------------------------------------- 2. robot colliders fitted to the visual meshes
def is_col(g): return g.get("class") == "col" or (g.get("group") == "3")
def strip_cols(body):
    rm = [g for g in body.findall("geom") if is_col(g)]
    for g in rm: body.remove(g)
    return len(rm)

for side in ("left", "right"):
    for jaw, pad_mesh in (("jaw_left", "yubi_left_2"), ("jaw_right", "yubi_right_2")):
        bn = "%s_%s" % (side, jaw); body = bodies[bn]; nrm = strip_cols(body); ms = vis_meshes(bn); n_h = 0
        pad = next(v for n_, v, _ in ms if n_ == pad_mesh); lo, hi = pad.min(0), pad.max(0)
        ET.SubElement(body, "geom", {"name": bn + "_pad", "class": "col", "type": "box", "pos": F((lo + hi) / 2), "size": F((hi - lo) / 2), "friction": FRICTION["pad"], "condim": "4", "solref": SOFT["pad"][0], "solimp": SOFT["pad"][1]})
        for n_, v, _ in ms:
            if n_ == pad_mesh: continue
            for H in slab_hulls(v, target=0.028): add_hull(body, H, "%s_h%d" % (bn, n_h), FRICTION["metal"]); n_h += 1
        REPORT["robot"][bn] = dict(removed=nrm, pad_box_mm=((hi - lo) * 1000).round(1).tolist(), hulls=n_h)
    bn = side + "_flange"; body = bodies[bn]; prim = [g for g in body.findall("geom") if g.get("class") == "vis" and g.get("type") in ("box", "cylinder", "capsule", "sphere")]
    nrm = strip_cols(body); n_h = 0
    for n_, v, _ in vis_meshes(bn):
        for H in slab_hulls(v, target=0.04): add_hull(body, H, "%s_h%d" % (bn, n_h), FRICTION["metal"]); n_h += 1
    for i, g in enumerate(prim):                                  # wrist camera housing
        c = copy.deepcopy(g); c.set("class", "col"); c.set("name", "%s_cam%d" % (bn, i)); c.attrib.pop("rgba", None); c.attrib.pop("material", None); c.set("friction", FRICTION["metal"]); body.append(c)
    REPORT["robot"][bn] = dict(removed=nrm, hulls=n_h, camera_colliders=len(prim))
for j in root.iter("joint"):
    jn = j.get("name") or ""
    if jn.endswith("_jaw_left"): lo, hi = [float(x) for x in j.get("range").split()]; j.set("range", "%.6f %.6f" % (lo, A.jaw_shut))
    if jn.endswith("_jaw_right"): lo, hi = [float(x) for x in j.get("range").split()]; j.set("range", "%.6f %.6f" % (-A.jaw_shut, hi))
for a in root.find("actuator"):
    if (a.get("name") or "").endswith("_gripper"): lo, hi = [float(x) for x in a.get("ctrlrange").split()]; a.set("ctrlrange", "%.6f %.6f" % (lo, A.jaw_shut)); a.set("forcerange", "%g %g" % (-A.grip_torque, A.grip_torque))
REPORT["params"].update(jaw_shut=A.jaw_shut, grip_torque=A.grip_torque)
# torso + head camera + any other robot body that carries primitive visuals without a collider
rb = bodies["robot"]
for body in rb.iter("body"):
    bn = body.get("name") or ""
    if "jaw" in bn or "flange" in bn: continue
    prim = [g for g in body.findall("geom") if g.get("class") == "vis" and g.get("type") in ("box", "cylinder", "capsule", "sphere")]
    for i, g in enumerate(prim):
        c = copy.deepcopy(g); c.set("class", "col"); c.set("name", "%s_pcol%d" % (bn, i)) if not g.get("name") else c.set("name", g.get("name") + "_col")
        c.attrib.pop("rgba", None); c.attrib.pop("material", None); c.set("friction", FRICTION["metal"]); body.append(c)
    if prim: REPORT["robot"].setdefault(bn, {})["primitive_colliders_added"] = len(prim)
bn = "torso"; body = bodies[bn]; old = [g for g in body.findall("geom") if g.get("name") == "chest_col"]; n_h = 0
for g in old: body.remove(g)
for n_, v, _ in vis_meshes(bn):
    for H in slab_hulls(v, target=0.08): add_hull(body, H, "%s_h%d" % (bn, n_h), FRICTION["metal"]); n_h += 1
REPORT["robot"].setdefault(bn, {}).update(removed=len(old), hulls=n_h)

# ---------------------------------------------------------------- 3. shoes: oriented hollow collider fitted to the visual mesh
SOLE = 0.031; WALL_MIN = 0.005; WALLB = {}
def plan_box(S, centre_xy, z0, name):
    """oriented box (yaw only) round the points S; outer face on the outer surface, at least WALL_MIN thick"""
    xy = S[:, :2]; mu = xy.mean(0); w, E = np.linalg.eigh(np.cov((xy - mu).T)); t = E[:, 1]; nr = np.array([-t[1], t[0]])
    if nr @ (mu - centre_xy) < 0: nr = -nr
    pt = (xy - mu) @ t; pn = (xy - mu) @ nr; t0, t1 = np.percentile(pt, [0.5, 99.5]); n1 = np.percentile(pn, 99); n0 = min(np.percentile(pn, 1), n1 - WALL_MIN); z1 = np.percentile(S[:, 2], 99.5)
    c2 = mu + t * (t0 + t1) / 2 + nr * (n0 + n1) / 2; yaw = np.arctan2(t[1], t[0])
    return dict(name=name, pos=[c2[0], c2[1], (z0 + z1) / 2], size=[(t1 - t0) / 2, (n1 - n0) / 2, (z1 - z0) / 2], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], kind="upper")
def fit_shoe(V, NS, SOLE=SOLE):
    x0, x1 = V[:, 0].min(), V[:, 0].max(); edges = np.linspace(x0, x1, NS + 1); parts = []; yc_all = np.median(V[:, 1]); HEEL_X = x0 + 0.034
    covered = []
    for i in range(NS):
        sel = (V[:, 0] >= edges[i]) & (V[:, 0] <= edges[i + 1]); S = V[sel]; xc, hxs = (edges[i] + edges[i + 1]) / 2, (edges[i + 1] - edges[i]) / 2
        low = S[S[:, 2] < SOLE]; y0, y1 = np.percentile(low[:, 1], [1, 99]); zlo = max(0.0, np.percentile(S[:, 2], 0.5)); yc = (y0 + y1) / 2; hw = (y1 - y0) / 2
        Sx = S.copy(); HULL = A.shoe_solid == "hull"
        if HULL: parts.append(dict(name="c%d" % i, hull=hull_pts(Sx[Sx[:, 2] < SOLE + 0.001], cap=40), kind="sole"))
        else: parts.append(dict(name="c%d" % i, pos=[xc, yc, (zlo + SOLE) / 2], size=[hxs, hw, (SOLE - zlo) / 2], kind="sole"))
        up = S[S[:, 2] > SOLE + 0.004]
        if len(up) < 30: covered.append(None); continue
        strip = up[np.abs(up[:, 1] - yc) < 0.3 * hw]; cov = len(strip) > 0.04 * len(up) and xc > x0 + 0.3 * (x1 - x0); covered.append(cov)
        if cov and HULL:
            parts.append(dict(name="u%d" % i, hull=hull_pts(Sx[Sx[:, 2] > SOLE - 0.003], cap=40), kind="upper"))
        elif cov:
            ztop = np.percentile(strip[:, 2], 99); edge = up[np.abs(up[:, 1] - yc) > 0.8 * hw]; zsh = float(np.clip(np.percentile(edge[:, 2], 85) if len(edge) > 10 else (SOLE + ztop) / 2, SOLE + 0.004, ztop - 0.003))
            lowp = up[up[:, 2] <= zsh]; ya, yb = np.percentile(lowp[:, 1], [1, 99]) if len(lowp) > 10 else (y0, y1)
            parts.append(dict(name="u%d" % i, pos=[xc, (ya + yb) / 2, (SOLE + zsh) / 2], size=[hxs, (yb - ya) / 2, (zsh - SOLE) / 2], kind="upper"))
            top = up[up[:, 2] > zsh]
            if len(top) > 20:                                    # crown: narrower, pitched to follow the slope of the upper
                ta, tb = np.percentile(top[:, 1], [4, 96]); hi_ = top[top[:, 2] > np.percentile(top[:, 2], 60)]; sl = np.polyfit(hi_[:, 0], hi_[:, 2], 1)[0] if np.ptp(hi_[:, 0]) > 0.5 * hxs else 0.0
                sl = float(np.clip(sl, -1.2, 1.2)); pitch = -np.arctan(sl); zc_top = np.percentile(top[:, 2], 97); hh = max((zc_top - zsh) / 2, 0.002)
                parts.append(dict(name="t%d" % i, pos=[xc, (ta + tb) / 2, zsh + hh - abs(sl) * hxs * 0.5], size=[hxs / np.cos(pitch), (tb - ta) / 2, hh * np.cos(pitch)], quat=[np.cos(pitch / 2), 0, np.sin(pitch / 2), 0], kind="upper"))
        else:
            for sgn, nm in ((1, "p"), (-1, "n")):
                W = up[(sgn * (up[:, 1] - yc) > 0.35 * hw) & (up[:, 0] >= HEEL_X - 1e-6)]
                if len(W) > 20: parts.append(plan_box(W, np.array([xc, yc]), SOLE - 0.001, "w%d%s" % (i, nm)))
    Hh = V[(V[:, 0] < HEEL_X) & (V[:, 2] > SOLE + 0.004)]; hc = np.array([HEEL_X, np.median(Hh[:, 1])]); ang = np.degrees(np.arctan2(Hh[:, 1] - hc[1], -(Hh[:, 0] - hc[0])))
    for nm, a0, a1 in (("heel_n", -91, -32), ("heel", -32, 32), ("heel_p", 32, 91)):
        S = Hh[(ang >= a0) & (ang < a1)]
        if len(S) > 20: parts.append(plan_box(S, hc + np.array([0.01, 0]), SOLE - 0.001, nm))
    return parts
def box_dist(V, parts):
    dmin = np.full(len(V), 9.0)
    for p in parts:
        R = q2R(p.get("quat", [1, 0, 0, 0])); q = np.abs((V - np.array(p["pos"])) @ R) - np.array(p["size"]); dmin = np.minimum(dmin, np.linalg.norm(np.clip(q, 0, None), axis=1) + np.minimum(q.max(1), 0) * 0)
    return dmin
for bname in [n for n in bodies if "sneaker" in n]:
    body = bodies[bname]; V = np.concatenate([v for _, v, _ in vis_meshes(bname)]); olds = [g for g in body.findall("geom") if g.get("type") == "box"]
    mass = SHOE_REF[0] * (np.ptp(V[:, 0]) / SHOE_REF[1]) ** 3
    for g in olds: body.remove(g)
    parts = [p for p in fit_shoe(V, A.shoe_slices, SOLE_OF.get(bname, SOLE)) if "size" in p or p.get("hull") is not None]; vol = [ConvexHull(p["hull"]).volume if "hull" in p else 8 * np.prod(p["size"]) for p in parts]
    TONGUE_OF[bname] = [p["name"] for p in parts if p["name"].startswith("u") and "hull" in p][:2]      # the two closed slices right in front of the opening: tongue and first laces
    sv_ = sum(v for p, v in zip(parts, vol) if p["kind"] == "sole"); uv_ = sum(vol) - sv_                 # a sneaker carries most of its weight in the rubber sole: 62% sole, 38% upper (assumed)
    vol = [v * (0.62 / sv_ if p["kind"] == "sole" else 0.38 / uv_) for p, v in zip(parts, vol)]
    for p, v in zip(parts, vol):
        if "hull" in p:
            par_h = body
            if A.collar == "spring" and p["name"] in TONGUE_OF.get(bname, ()):                       # the padded tongue gives way downwards under a finger
                par_h = ET.SubElement(body, "body", name="%s_%s_b" % (bname, p["name"]), pos="0 0 0"); WALLB.setdefault(bname, []).append(par_h.get("name"))
                ET.SubElement(par_h, "joint", name="%s_%s_j" % (bname, p["name"]), type="slide", axis="0 0 1", range="%g 0.0005" % -TONGUE["travel"], solreflimit="0.004 1", solimplimit="0.95 0.99 0.001", stiffness=str(TONGUE["stiffness"]), damping=str(TONGUE["damping"]), armature=str(TONGUE["armature"]))
            add_hull(par_h, p["hull"], "%s_%s" % (bname, p["name"]), FRICTION["shoe_sole" if p["kind"] == "sole" else "shoe_upper"], dict(mass="%.5f" % (mass * v / sum(vol)), rgba="0.2 0.8 1 0.3", **({"solref": SOFT["shoe_upper"][0], "solimp": SOFT["shoe_upper"][1]} if p["kind"] == "upper" else {}))).attrib.pop("density"); continue
        at = dict(name="%s_%s" % (bname, p["name"]), type="box", pos=F(p["pos"], 4), size=F(p["size"], 4), group="3", mass="%.5f" % (mass * v / sum(vol)), friction=FRICTION["shoe_sole" if p["kind"] == "sole" else "shoe_upper"], rgba="0.2 0.8 1 0.3")
        if "quat" in p: at["quat"] = F(p["quat"], 6)
        if p["kind"] == "upper": at["solref"], at["solimp"] = SOFT["shoe_upper"]
        par = body
        if A.collar == "spring" and (p["name"].startswith("w") or p["name"].startswith("heel")):       # the padded collar gives: each wall piece slides along its own normal against a spring
            nrm = q2R(p.get("quat", [1, 0, 0, 0]))[:, 1]; par = ET.SubElement(body, "body", name="%s_%s_b" % (bname, p["name"]), pos="0 0 0"); WALLB.setdefault(bname, []).append(par.get("name"))
            ET.SubElement(par, "joint", name="%s_%s_j" % (bname, p["name"]), type="slide", axis=F(nrm, 4), range="%g %g" % (-COLLAR["travel"], COLLAR["travel"]), solreflimit="0.004 1", solimplimit="0.95 0.99 0.001", stiffness=str(COLLAR["stiffness"]), damping=str(COLLAR["damping"]), armature=str(COLLAR["armature"]))
        ET.SubElement(par, "geom", at)
    dm = box_dist(V, [p for p in parts if "size" in p]); REPORT["shoes"][bname] = dict(pieces=len(parts), hulls=sum("hull" in p for p in parts), mass=round(mass, 4), boxes_only_out3=round(float((dm > .003).mean() * 100), 1), out10=round(float((dm > .01).mean() * 100), 1), max_mm=round(float(dm.max() * 1000), 1))

ct = root.find("contact")
for bname, ws in WALLB.items():                                    # neighbouring collar pieces overlap by design: no contacts among them
    for i in range(len(ws)):
        for j in range(i + 1, len(ws)): ET.SubElement(ct, "exclude", body1=ws[i], body2=ws[j])
REPORT["params"]["collar"] = dict(COLLAR, mode=A.collar)
# ---------------------------------------------------------------- 3b. no box-shaped colliders on moving objects
# MuJoCo's box-box routine produced a bogus 0.6 m overlap once (see above). Every box collider on a moving object becomes an 8-corner
# convex mesh, which goes through the general convex routine. Where the collection code reads a box's size or orientation
# (finger pads, collar walls, heel), the box stays as a non-colliding marker with the same name and the mesh is called <name>m.
def box_to_mesh(par, g, marker):
    gp = np.array([float(x) for x in g.get("pos", "0 0 0").split()]); gs = np.array([float(x) for x in g.get("size").split()]); Rg = q2R([float(x) for x in g.get("quat", "1 0 0 0").split()])
    C = (np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * gs) @ Rg.T + gp; nm = g.get("name"); ex = {k: g.get(k) for k in ("mass", "solref", "solimp", "condim") if g.get(k) is not None}
    if "mass" not in ex: ex["mass"] = "0.001"
    if marker:
        g.set("contype", "0"); g.set("conaffinity", "0"); g.set("group", "4"); g.set("mass", "0"); g.set("rgba", "0 1 0 0.2")
    else: par.remove(g)
    add_hull(par, C, nm + "m" if marker else nm, g.get("friction", FRICTION["metal"]), dict(ex, rgba="0.2 0.8 1 0.3")).attrib.pop("density")
NBM = 0
for par in list(root.iter("body")):
    for g in list(par.findall("geom")):
        nm = g.get("name") or ""
        if g.get("type") != "box" or g.get("contype") == "0": continue
        if nm.endswith("_pad"): box_to_mesh(par, g, True); NBM += 1
        elif "sneaker" in nm and re.search(r"_(w\d+[pn]|heel(_[pn])?)$", nm): box_to_mesh(par, g, True); NBM += 1
        elif re.search(r"(box|lid)[a-z0-9_]*_w[0-4]$", nm) or nm.endswith("_col") and "flap" in nm: box_to_mesh(par, g, False); NBM += 1
REPORT["boxes_converted_to_meshes"] = NBM
# ---------------------------------------------------------------- 4. write, then rebuild the home keyframe by joint name
keys = KEYS
OUT = os.path.join(A.out, "scene.xml"); ET.indent(tree, "  "); tree.write(OUT)
m1 = mujoco.MjModel.from_xml_path(OUT)
# flaps keep their modelled pose under their own weight: the crease spring is pre-loaded by the gravity torque at rest
d1 = mujoco.MjData(m1); mujoco.mj_forward(m1, d1)
for j in root.iter("joint"):
    if "flap" in (j.get("name") or ""):
        jid = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_JOINT, j.get("name")); ref = d1.qfrc_bias[m1.jnt_dofadr[jid]] / FLAP["stiffness"]; j.set("springref", "%.5f" % ref)
ET.indent(tree, "  "); tree.write(OUT); m1 = mujoco.MjModel.from_xml_path(OUT)
if keys:
    kf = ET.SubElement(root, "keyframe")
    for ki, kn in enumerate(keys):
        q = m1.qpos0.copy()
        m0k = m_orig
        for j in range(m0k.njnt):
            jn = mujoco.mj_id2name(m0k, mujoco.mjtObj.mjOBJ_JOINT, j); j1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_JOINT, jn) if jn else -1
            if j1 < 0: j1 = [x for x in range(m1.njnt) if m1.jnt_bodyid[x] == mujoco.mj_name2id(m1, OB, mujoco.mj_id2name(m0k, OB, m0k.jnt_bodyid[j]))][0]
            w = {0: 7, 1: 4, 2: 1, 3: 1}[int(m0k.jnt_type[j])]; q[m1.jnt_qposadr[j1]:m1.jnt_qposadr[j1] + w] = m0k.key_qpos[ki][m0k.jnt_qposadr[j]:m0k.jnt_qposadr[j] + w]
        ET.SubElement(kf, "key", name=kn, qpos=F(q, 6), ctrl=F(m0k.key_ctrl[ki], 6))
    ET.indent(tree, "  "); tree.write(OUT); m1 = mujoco.MjModel.from_xml_path(OUT)
# the renderer's recolouring reads scene.json and mjcf/<name>.obj / .png next to the scene: link the baked files, and the base mesh for every scaled variant
_bake = os.path.normpath(os.path.join(SRC_DIR, "..", "..", "build", "room_dr_final"))
def _link(src, dst):
    if os.path.exists(src) and not os.path.lexists(dst): os.symlink(src, dst)
_link(os.path.join(_bake, "scene.json"), os.path.join(A.out, "scene.json"))
for f_ in os.listdir(os.path.join(_bake, "mjcf")): _link(os.path.join(_bake, "mjcf", f_), os.path.join(A.out, "mjcf", f_))
for vid, bsuf, sc in EXTRA_SHOES:
    for side in ("L", "R"): _link(os.path.join(_bake, "mjcf", "dyn_umi_sneaker_%s%s.obj" % (side, bsuf)), os.path.join(A.out, "mjcf", "dyn_umi_sneaker_%s_%s.obj" % (side, vid)))
for new_, base_, sc in EXTRA_BOXES: _link(os.path.join(_bake, "mjcf", "dyn_%s.obj" % base_), os.path.join(A.out, "mjcf", "dyn_%s.obj" % new_))
REPORT["extra_variants"] = EXTRA
REPORT["model"] = dict(nq=int(m1.nq), nv=int(m1.nv), nu=int(m1.nu), nbody=int(m1.nbody), ngeom=int(m1.ngeom), src_nq=int(m0.nq))
json.dump(REPORT, open(os.path.join(A.out, "build_report.json"), "w"), indent=1)
print("wrote", OUT, REPORT["model"])
for f in REPORT["flaps"]: print("  flap", f)
for k, v in REPORT["shoes"].items(): print("  shoe", k, v)
for k, v in REPORT["robot"].items(): print("  robot", k, v)
